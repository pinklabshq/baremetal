// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/poly.h>

static int g_fails = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

#define REQUIRE(cond, ...)                                                     \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
            return;                                                            \
        }                                                                      \
    } while (0)

static inline uint64_t rng_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n > 0u ? n : 1u);
    if (p == NULL) {
        fprintf(stderr, "test_poly: out of memory (%zu)\n", n);
        exit(2);
    }
    return p;
}

static void *xcalloc(size_t cnt, size_t sz)
{
    void *p = calloc(cnt > 0u ? cnt : 1u, sz > 0u ? sz : 1u);
    if (p == NULL) {
        fprintf(stderr, "test_poly: out of memory (%zu x %zu)\n", cnt, sz);
        exit(2);
    }
    return p;
}

// ---------------------------------------------------------------------------
// Independent Exact 128-Bit Reference Arithmetic (Zero Shared Engine Code)
// ---------------------------------------------------------------------------

static inline uint64_t ref_add(uint64_t a, uint64_t b, uint64_t p)
{
    __uint128_t s = (__uint128_t)(a % p) + (b % p);
    return (uint64_t)(s % p);
}

static inline uint64_t ref_sub(uint64_t a, uint64_t b, uint64_t p)
{
    uint64_t am = a % p, bm = b % p;
    return am >= bm ? (am - bm) : (am + p - bm);
}

static inline uint64_t ref_mul(uint64_t a, uint64_t b, uint64_t p)
{
    return (uint64_t)(((__uint128_t)(a % p) * (b % p)) % p);
}

static uint64_t ref_pow(uint64_t a, uint64_t e, uint64_t p)
{
    uint64_t r = 1ull % p;
    a %= p;
    while (e > 0ull) {
        if ((e & 1ull) != 0ull) r = ref_mul(r, a, p);
        a = ref_mul(a, a, p);
        e >>= 1;
    }
    return r;
}

static uint64_t ref_inv(uint64_t a, uint64_t p)
{
    return ref_pow(a, p - 2ull, p);
}

static void ref_poly_mul(const uint64_t *a, uint32_t la, const uint64_t *b,
                         uint32_t lb, uint64_t *out, uint64_t p)
{
    const uint32_t lo = la + lb - 1u;
    for (uint32_t k = 0u; k < lo; k++) out[k] = 0ull;
    for (uint32_t i = 0u; i < la; i++) {
        uint64_t ai = a[i] % p;
        for (uint32_t j = 0u; j < lb; j++) {
            uint64_t pr = ref_mul(ai, b[j], p);
            out[i + j] = ref_add(out[i + j], pr, p);
        }
    }
}

static uint64_t ref_horner(const uint64_t *poly, uint32_t len, uint64_t x,
                           uint64_t p)
{
    uint64_t xm = x % p;
    uint64_t acc = 0ull;
    for (int64_t i = (int64_t)len - 1; i >= 0; i--) {
        acc = ref_add(ref_mul(acc, xm, p), poly[i], p);
    }
    return acc;
}

static void ref_poly_divrem(const uint64_t *a, uint32_t la, const uint64_t *b,
                            uint32_t lb, uint64_t *q, uint64_t *r, uint64_t p)
{
    memset(q, 0, (size_t)la * sizeof(uint64_t));
    memset(r, 0, (size_t)lb * sizeof(uint64_t));
    int64_t db = (int64_t)lb - 1;
    while (db >= 0 && (b[db] % p) == 0ull) db--;
    int64_t da = (int64_t)la - 1;
    while (da >= 0 && (a[da] % p) == 0ull) da--;
    if (db < 0 || da < 0) return;
    if (da < db) {
        for (int64_t i = 0; i <= da; i++) r[i] = a[i] % p;
        return;
    }
    uint64_t *rem = (uint64_t *)xmalloc((size_t)(da + 1) * sizeof(uint64_t));
    for (int64_t i = 0; i <= da; i++) rem[i] = a[i] % p;
    uint64_t inv_lc = ref_inv(b[db], p);
    for (int64_t i = da - db; i >= 0; i--) {
        uint64_t qi = ref_mul(rem[i + db], inv_lc, p);
        q[i] = qi;
        if (qi == 0ull) continue;
        for (int64_t j = 0; j <= db; j++) {
            rem[i + j] = ref_sub(rem[i + j], ref_mul(qi, b[j], p), p);
        }
    }
    for (int64_t i = 0; i < db; i++) r[i] = rem[i];
    free(rem);
}

static int cmp_root_f32(const void *pa, const void *pb)
{
    const float *a = (const float *)pa;
    const float *b = (const float *)pb;
    if (a[0] < b[0]) return -1;
    if (a[0] > b[0]) return 1;
    if (a[1] < b[1]) return -1;
    if (a[1] > b[1]) return 1;
    return 0;
}

// Computes exact complex polynomial coefficients from a list of roots (re, im)
// in double precision: P(z) = lead * prod_{k=0}^{d-1} (z - r_k).
static void build_poly_from_roots_cpx(const double *roots_re,
                                      const double *roots_im, uint32_t deg,
                                      double lead_re, double lead_im,
                                      float *coeffs_out, int real_only)
{
    double *cr = (double *)xcalloc(deg + 1u, sizeof(double));
    double *ci = (double *)xcalloc(deg + 1u, sizeof(double));
    cr[0] = lead_re;
    ci[0] = lead_im;
    for (uint32_t k = 0u; k < deg; k++) {
        const double rr = roots_re[k], ri = roots_im[k];
        for (int64_t j = (int64_t)k + 1; j >= 1; j--) {
            // new[j] = old[j - 1] - r * old[j]
            double pr = rr * cr[j] - ri * ci[j];
            double pi = rr * ci[j] + ri * cr[j];
            cr[j] = cr[j - 1] - pr;
            ci[j] = ci[j - 1] - pi;
        }
        double pr = rr * cr[0] - ri * ci[0];
        double pi = rr * ci[0] + ri * cr[0];
        cr[0] = -pr;
        ci[0] = -pi;
    }
    for (uint32_t k = 0u; k <= deg; k++) {
        if (real_only) {
            coeffs_out[k] = (float)cr[k];
        } else {
            coeffs_out[2u * k] = (float)cr[k];
            coeffs_out[2u * k + 1u] = (float)ci[k];
        }
    }
    free(cr);
    free(ci);
}

// Hungarian-free greedy minimum-distance root-set Hausdorff matching error
static double root_set_max_dist(const float *a, const float *b, uint32_t deg)
{
    uint8_t *used = (uint8_t *)xcalloc(deg, 1u);
    double worst = 0.0;
    for (uint32_t i = 0u; i < deg; i++) {
        double best = 1e300;
        uint32_t best_j = 0u;
        for (uint32_t j = 0u; j < deg; j++) {
            if (used[j]) continue;
            double dr = (double)a[2u * i] - (double)b[2u * j];
            double di = (double)a[2u * i + 1u] - (double)b[2u * j + 1u];
            double d = hypot(dr, di);
            if (d < best) {
                best = d;
                best_j = j;
            }
        }
        used[best_j] = 1u;
        if (best > worst) worst = best;
    }
    free(used);
    return worst;
}

static void check_vieta_f32(const float *coeffs, const float *roots,
                            uint32_t deg, int real_only, double sum_tol,
                            double prod_rel_tol, const char *tag)
{
    double lr = real_only ? (double)coeffs[deg] : (double)coeffs[2u * deg];
    double li = real_only ? 0.0 : (double)coeffs[2u * deg + 1u];
    double lden = lr * lr + li * li;
    double sr = 0.0, si = 0.0;
    double pr = 1.0, pi = 0.0;
    for (uint32_t k = 0u; k < deg; k++) {
        double xr = (double)roots[2u * k];
        double xi = (double)roots[2u * k + 1u];
        CHECK(isfinite(xr) && isfinite(xi), "%s root %u nonfinite", tag, k);
        sr += xr;
        si += xi;
        double npr = pr * xr - pi * xi;
        double npi = pr * xi + pi * xr;
        pr = npr;
        pi = npi;
    }
    // Expected sum = -a_{d-1} / a_d
    double a1r =
        real_only ? (double)coeffs[deg - 1u] : (double)coeffs[2u * (deg - 1u)];
    double a1i = real_only ? 0.0 : (double)coeffs[2u * (deg - 1u) + 1u];
    double esr = -(a1r * lr + a1i * li) / lden;
    double esi = -(a1i * lr - a1r * li) / lden;
    double sum_err = hypot(sr - esr, si - esi);
    CHECK(sum_err < sum_tol, "%s Vieta sum_err=%.3e >= %.3e", tag, sum_err,
          sum_tol);

    // Expected prod = (-1)^d * a_0 / a_d
    double a0r = real_only ? (double)coeffs[0] : (double)coeffs[0];
    double a0i = real_only ? 0.0 : (double)coeffs[1];
    double sgn = (deg & 1u) != 0u ? -1.0 : 1.0;
    double epr = sgn * (a0r * lr + a0i * li) / lden;
    double epi = sgn * (a0i * lr - a0r * li) / lden;
    double denom = fmax(1.0, hypot(epr, epi));
    double prod_err = hypot(pr - epr, pi - epi) / denom;
    CHECK(prod_err < prod_rel_tol, "%s Vieta prod_rel=%.3e >= %.3e", tag,
          prod_err, prod_rel_tol);
}

// Companion-matrix eigenvalues via Accelerate $NEWLAPACK cgeev_ for cross-check
static int apple_companion_roots_f32(const float *coeffs, uint32_t deg,
                                     int real_only, float *roots_out)
{
    double lr = real_only ? (double)coeffs[deg] : (double)coeffs[2u * deg];
    double li = real_only ? 0.0 : (double)coeffs[2u * deg + 1u];
    double lden = lr * lr + li * li;
    if (lden == 0.0) return 0;
    const size_t nn = (size_t)deg * deg;
    __LAPACK_float_complex *A =
        (__LAPACK_float_complex *)xcalloc(nn, sizeof(__LAPACK_float_complex));
    __LAPACK_float_complex *W =
        (__LAPACK_float_complex *)xcalloc(deg, sizeof(__LAPACK_float_complex));
    // Column-major companion matrix: subdiagonal 1s, last column -a_k / a_d
    for (uint32_t j = 0u; j + 1u < deg; j++) {
        A[(size_t)j * deg + (j + 1u)] = (__LAPACK_float_complex){1.0f, 0.0f};
    }
    for (uint32_t i = 0u; i < deg; i++) {
        double ar = real_only ? (double)coeffs[i] : (double)coeffs[2u * i];
        double ai = real_only ? 0.0 : (double)coeffs[2u * i + 1u];
        float rr = (float)(-(ar * lr + ai * li) / lden);
        float ri = (float)(-(ai * lr - ar * li) / lden);
        A[(size_t)(deg - 1u) * deg + i] = (__LAPACK_float_complex){rr, ri};
    }
    char jobvl = 'N', jobvr = 'N';
    __LAPACK_int N = (__LAPACK_int)deg, lda = N, ldvl = 1, ldvr = 1;
    __LAPACK_int lwork = -1, info = 0;
    __LAPACK_float_complex wkq = {0.0f, 0.0f};
    float *rwork = (float *)xmalloc((size_t)2u * deg * sizeof(float));
    cgeev_(&jobvl, &jobvr, &N, A, &lda, W, NULL, &ldvl, NULL, &ldvr, &wkq,
           &lwork, rwork, &info);
    lwork = (__LAPACK_int)crealf(wkq) + 1;
    if (lwork < 2 * N) lwork = 2 * N;
    __LAPACK_float_complex *work = (__LAPACK_float_complex *)xmalloc(
        (size_t)lwork * sizeof(__LAPACK_float_complex));
    cgeev_(&jobvl, &jobvr, &N, A, &lda, W, NULL, &ldvl, NULL, &ldvr, work,
           &lwork, rwork, &info);
    int ok = (info == 0);
    if (ok) {
        for (uint32_t k = 0u; k < deg; k++) {
            float re = crealf(W[k]), im = cimagf(W[k]);
            roots_out[2u * k] = (re == 0.0f) ? 0.0f : re;
            roots_out[2u * k + 1u] = (im == 0.0f) ? 0.0f : im;
        }
        qsort(roots_out, deg, 2u * sizeof(float), cmp_root_f32);
    }
    free(A);
    free(W);
    free(work);
    free(rwork);
    return ok;
}

// ---------------------------------------------------------------------------
// Non-HW Tests (Pure CPU)
// ---------------------------------------------------------------------------

static void test_primes_and_validation(void)
{
    CHECK(bm_poly_is_prime_u64(0ull) == 0, "0 not prime");
    CHECK(bm_poly_is_prime_u64(1ull) == 0, "1 not prime");
    CHECK(bm_poly_is_prime_u64(2ull) == 1, "2 prime");
    CHECK(bm_poly_is_prime_u64(17ull) == 1, "17 prime");
    CHECK(bm_poly_is_prime_u64(561ull) == 0, "561 Carmichael");
    CHECK(bm_poly_is_prime_u64(341550071728321ull) == 0, "strong pseudoprime");
    CHECK(bm_poly_is_prime_u64(998244353ull) == 1, "998244353 prime");
    CHECK(bm_poly_is_prime_u64(2013265921ull) == 1, "2013265921 prime");
    CHECK(bm_poly_is_prime_u64(469762049ull) == 1, "469762049 prime");
    CHECK(bm_poly_is_prime_u64(1152921504598720513ull) == 1, "60-bit prime");
    CHECK(bm_poly_is_prime_u64((1ull << 60) - 1ull) == 0, "2^60-1 comp");

    CHECK(bm_poly_validate_prime(998244353ull, 1u << 22) == BM_OK, "val 998");
    CHECK(bm_poly_validate_prime(469762049ull, 1u << 22) == BM_OK, "val 469");
    CHECK(bm_poly_validate_prime(2013265921ull, 1u << 22) == BM_OK, "val 2013");
    CHECK(bm_poly_validate_prime(1152921504598720513ull, 1u << 18) == BM_OK,
          "val 60b");
    CHECK(bm_poly_validate_prime(15ull, 0u) == BM_ERR_RANGE, "val < 17");
    CHECK(bm_poly_validate_prime(1ull << 60, 0u) == BM_ERR_RANGE, "val >= 2^60");
    CHECK(bm_poly_validate_prime(998244355ull, 64u) == BM_ERR_RANGE, "val comp");
    CHECK(bm_poly_validate_prime(998244353ull, 96u) == BM_ERR_ARG, "val !pow2");
    CHECK(bm_poly_validate_prime(17ull, 64u) == BM_ERR_RANGE, "val ntt div");

    uint64_t p60 = 0ull, p30 = 0ull;
    CHECK(bm_poly_generate_prime(60u, 1u << 22, &p60) == BM_OK, "gen 60b");
    CHECK(p60 > (1ull << 59) && p60 < (1ull << 60), "p60 bounds");
    CHECK(bm_poly_validate_prime(p60, 1u << 22) == BM_OK, "p60 valid");
    CHECK(bm_poly_generate_prime(30u, 1u << 20, &p30) == BM_OK, "gen 30b");
    CHECK(bm_poly_validate_prime(p30, 1u << 20) == BM_OK, "p30 valid");
    CHECK(bm_poly_generate_prime(60u, 1u << 22, NULL) == BM_ERR_ARG, "gen null");
    CHECK(bm_poly_generate_prime(61u, 64u, &p60) == BM_ERR_RANGE, "gen 61b");
    CHECK(bm_poly_generate_prime(30u, 48u, &p60) == BM_ERR_ARG, "gen !pow2");

    bm_poly_context *ctx = NULL;
    char msg[128] = "";
    CHECK(bm_poly_context_create(998244353ull, 1u << 16, &ctx, msg, sizeof msg) ==
              BM_OK,
          "ctx create: %s", msg);
    REQUIRE(ctx != NULL, "ctx non-null");
    CHECK(bm_poly_context_prime(ctx) == 998244353ull, "ctx prime");
    CHECK(bm_poly_context_max_ntt_len(ctx) == (1u << 16), "ctx max_ntt");
    CHECK(bm_poly_context_primitive_root(ctx) == 3ull, "ctx prim root 3");

    CHECK(bm_poly_mul_out_len(0u, 5u) == 0u, "mul_out_len 0");
    CHECK(bm_poly_mul_out_len(10u, 20u) == 29u, "mul_out_len 29");
    CHECK(bm_poly_gcd_out_len(10u, 20u) == 20u, "gcd_out_len 20");

    bm_poly_params bad_th = {BM_POLY_MAX_THREADS + 1u, 0u, 0u, 0.0f};
    bm_poly_params bad_fl = {0u, 8u, 0u, 0.0f};
    bm_poly_params bad_nan = {0u, 0u, 0u, NAN};
    bm_poly_params bad_tol = {0u, 0u, 0u, -1e-4f};
    CHECK(bm_poly_params_check(&bad_th, 0u, 0) == BM_ERR_RANGE, "bad_th");
    CHECK(bm_poly_params_check(&bad_fl, 0u, 0) == BM_ERR_ARG, "bad_fl");
    CHECK(bm_poly_params_check(&bad_nan, BM_POLY_FLAG_REAL_COEFFS, 1) ==
              BM_ERR_NONFINITE,
          "bad_nan");
    CHECK(bm_poly_params_check(&bad_tol, BM_POLY_FLAG_REAL_COEFFS, 1) ==
              BM_ERR_RANGE,
          "bad_tol");

    uint64_t buf[64] = {1ull, 2ull, 3ull, 4ull};
    float fbuf[32] = {1.0f, 0.0f, 1.0f, 0.0f};
    CHECK(bm_cpu_poly_mul_mod_u64(NULL, buf, 4u, buf, 4u, buf + 16, 1u, NULL,
                                  NULL) == BM_ERR_ARG,
          "mul null ctx");
    CHECK(bm_cpu_poly_mul_mod_u64(ctx, buf, 4u, buf, 4u, buf + 2, 1u, NULL,
                                  NULL) == BM_ERR_ARG,
          "mul overlap");
    CHECK(bm_cpu_poly_inv_mod_u64(ctx, buf, 4u, 4u, buf, 1u, NULL, NULL) ==
              BM_ERR_ARG,
          "inv overlap");
    CHECK(bm_cpu_poly_divrem_mod_u64(ctx, buf, 4u, buf + 4, 4u, buf + 16,
                                     buf + 16, 1u, NULL, NULL) == BM_ERR_ARG,
          "divrem q/r overlap");
    CHECK(bm_cpu_poly_eval_mod_u64(ctx, buf, 4u, buf + 4, 4u, buf, 1u, NULL,
                                   NULL) == BM_ERR_ARG,
          "eval overlap");
    CHECK(bm_cpu_poly_interp_mod_u64(ctx, buf, buf + 4, 4u, buf, 1u, NULL,
                                     NULL) == BM_ERR_ARG,
          "interp overlap");
    CHECK(bm_cpu_poly_gcd_mod_u64(ctx, buf, 4u, buf + 4, 4u, buf + 16,
                                  buf + 16, NULL, 1u, NULL, NULL) == BM_ERR_ARG,
          "gcd g/u overlap");
    CHECK(bm_cpu_poly_roots_f32(fbuf, 1u, 1u, fbuf, NULL, NULL) == BM_ERR_ARG,
          "roots overlap");
    CHECK(bm_cpu_poly_roots_f32(fbuf, BM_POLY_MAX_ROOTS_DEG + 1u, 1u, fbuf + 8,
                                NULL, NULL) == BM_ERR_RANGE,
          "roots deg range");

    bm_poly_context_free(ctx);
}

static void test_cpu_mul_and_inv(uint64_t prime, uint32_t max_ntt)
{
    bm_poly_context *ctx = NULL;
    char msg[128] = "";
    REQUIRE(bm_poly_context_create(prime, max_ntt, &ctx, msg, sizeof msg) ==
                BM_OK,
            "ctx create p=%llu: %s", (unsigned long long)prime, msg);
    uint64_t rng = 0x1601001ull ^ prime;

    // 1. Exact schoolbook parity across tiny, boundary, odd, and medium degrees
    const uint32_t cases[][2] = {
        {1u, 1u},     {1u, 37u},   {31u, 33u},  {32u, 32u},  {33u, 33u},
        {64u, 65u},   {127u, 257u}, {513u, 389u}, {1024u, 1025u}
    };
    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const uint32_t la = cases[ci][0], lb = cases[ci][1];
        const uint32_t lo = la + lb - 1u;
        const uint32_t batch = (lo <= 512u) ? 7u : 3u;
        uint64_t *a = (uint64_t *)xmalloc((size_t)batch * la * 8u);
        uint64_t *b = (uint64_t *)xmalloc((size_t)batch * lb * 8u);
        uint64_t *o1 = (uint64_t *)xmalloc((size_t)batch * lo * 8u);
        uint64_t *o10 = (uint64_t *)xmalloc((size_t)batch * lo * 8u);
        uint64_t *ref = (uint64_t *)xmalloc((size_t)batch * lo * 8u);
        for (size_t i = 0u; i < (size_t)batch * la; i++) {
            // Mix canonical, unreduced > p, and extreme UINT64_MAX inputs
            a[i] = (i % 19u == 0u) ? UINT64_MAX
                 : (i % 17u == 0u) ? (prime - 1ull)
                                   : rng_next(&rng);
        }
        for (size_t i = 0u; i < (size_t)batch * lb; i++) {
            b[i] = (i % 23u == 0u) ? (prime - 1ull) : rng_next(&rng);
        }
        bm_poly_params p1 = {1u, 0u, 0u, 0.0f};
        bm_poly_params p10 = {10u, 0u, 0u, 0.0f};
        CHECK(bm_cpu_poly_mul_mod_u64(ctx, a, la, b, lb, o1, batch, &p1, NULL) ==
                  BM_OK,
              "mul 1T %ux%u", la, lb);
        CHECK(bm_cpu_poly_mul_mod_u64(ctx, a, la, b, lb, o10, batch, &p10, NULL) ==
                  BM_OK,
              "mul 10T %ux%u", la, lb);
        CHECK(memcmp(o1, o10, (size_t)batch * lo * 8u) == 0,
              "mul 1T==10T %ux%u", la, lb);
        for (uint32_t bi = 0u; bi < batch; bi++) {
            ref_poly_mul(a + (size_t)bi * la, la, b + (size_t)bi * lb, lb,
                         ref + (size_t)bi * lo, prime);
        }
        CHECK(memcmp(o1, ref, (size_t)batch * lo * 8u) == 0,
              "mul schoolbook %ux%u p=%llu", la, lb, (unsigned long long)prime);

        // Self-squaring check when la == lb
        if (la == lb) {
            CHECK(bm_cpu_poly_mul_mod_u64(ctx, a, la, a, la, o1, batch, &p10,
                                          NULL) == BM_OK,
                  "sq %u", la);
            for (uint32_t bi = 0u; bi < batch; bi++) {
                ref_poly_mul(a + (size_t)bi * la, la, a + (size_t)bi * la, la,
                             ref + (size_t)bi * lo, prime);
            }
            CHECK(memcmp(o1, ref, (size_t)batch * lo * 8u) == 0,
                  "sq schoolbook %u", la);
        }
        free(a);
        free(b);
        free(o1);
        free(o10);
        free(ref);
    }

    // 2. Giant single-polynomial mul crossing POLY_TW_CAP (N = 262144)
    if (max_ntt >= 262144u) {
        const uint32_t L = 70000u;
        const uint32_t lo = 2u * L - 1u;
        uint64_t *a = (uint64_t *)xmalloc((size_t)L * 8u);
        uint64_t *b = (uint64_t *)xmalloc((size_t)L * 8u);
        uint64_t *o1 = (uint64_t *)xmalloc((size_t)lo * 8u);
        uint64_t *o10 = (uint64_t *)xmalloc((size_t)lo * 8u);
        for (uint32_t i = 0u; i < L; i++) {
            a[i] = rng_next(&rng) % prime;
            b[i] = rng_next(&rng) % prime;
        }
        bm_poly_params p1 = {1u, 0u, 0u, 0.0f};
        bm_poly_params p10 = {10u, 0u, 0u, 0.0f};
        CHECK(bm_cpu_poly_mul_mod_u64(ctx, a, L, b, L, o1, 1u, &p1, NULL) ==
                  BM_OK,
              "giant mul 1T");
        CHECK(bm_cpu_poly_mul_mod_u64(ctx, a, L, b, L, o10, 1u, &p10, NULL) ==
                  BM_OK,
              "giant mul 10T");
        CHECK(memcmp(o1, o10, (size_t)lo * 8u) == 0, "giant mul 1T==10T");
        // Verify Schwarz-Zippel exact identity C(r) == A(r) * B(r) at 16 points
        for (int t = 0; t < 16; t++) {
            uint64_t r = rng_next(&rng) % prime;
            uint64_t ar = ref_horner(a, L, r, prime);
            uint64_t br = ref_horner(b, L, r, prime);
            uint64_t cr = ref_horner(o10, lo, r, prime);
            CHECK(cr == ref_mul(ar, br, prime), "giant mul point %d", t);
        }
        free(a);
        free(b);
        free(o1);
        free(o10);
    }

    // 3. Newton power-series inversion: exact A * A^-1 == 1 mod (x^n, p)
    const uint32_t inv_ns[] = {1u, 2u, 17u, 31u, 32u, 33u, 64u, 129u, 513u,
                               1024u, 1025u, 4096u, 16385u};
    for (size_t ii = 0u; ii < sizeof(inv_ns) / sizeof(inv_ns[0]); ii++) {
        const uint32_t n = inv_ns[ii];
        if (n * 2u > max_ntt) continue;
        const uint32_t la = (ii % 3u == 0u) ? (n / 2u + 1u)
                          : (ii % 3u == 1u) ? n
                                            : (n + 17u);
        const uint32_t batch = (n <= 1025u) ? 5u : 2u;
        uint64_t *a = (uint64_t *)xmalloc((size_t)batch * la * 8u);
        uint64_t *inv1 = (uint64_t *)xmalloc((size_t)batch * n * 8u);
        uint64_t *inv10 = (uint64_t *)xmalloc((size_t)batch * n * 8u);
        uint64_t *prod = (uint64_t *)xmalloc((size_t)(la + n) * 8u);
        for (uint32_t bi = 0u; bi < batch; bi++) {
            for (uint32_t i = 0u; i < la; i++) {
                a[(size_t)bi * la + i] = rng_next(&rng) % prime;
            }
            if (a[(size_t)bi * la] == 0ull) a[(size_t)bi * la] = 1ull;
        }
        bm_poly_params p1 = {1u, 0u, 0u, 0.0f};
        bm_poly_params p10 = {10u, 0u, 0u, 0.0f};
        CHECK(bm_cpu_poly_inv_mod_u64(ctx, a, la, n, inv1, batch, &p1, NULL) ==
                  BM_OK,
              "inv 1T n=%u", n);
        CHECK(bm_cpu_poly_inv_mod_u64(ctx, a, la, n, inv10, batch, &p10, NULL) ==
                  BM_OK,
              "inv 10T n=%u", n);
        CHECK(memcmp(inv1, inv10, (size_t)batch * n * 8u) == 0,
              "inv 1T==10T n=%u", n);
        for (uint32_t bi = 0u; bi < batch; bi++) {
            CHECK(bm_cpu_poly_mul_mod_u64(ctx, a + (size_t)bi * la, la,
                                          inv10 + (size_t)bi * n, n, prod, 1u,
                                          &p10, NULL) == BM_OK,
                  "inv verify mul n=%u", n);
            int ok = (prod[0] == 1ull);
            for (uint32_t k = 1u; k < n && ok; k++) {
                if (prod[k] != 0ull) ok = 0;
            }
            CHECK(ok, "A * A^-1 == 1 mod x^%u (b=%u, p=%llu)", n, bi,
                  (unsigned long long)prime);
        }
        // Zero constant term rejection (including multiple of p)
        a[(size_t)(batch - 1u) * la] = prime;
        CHECK(bm_cpu_poly_inv_mod_u64(ctx, a, la, n, inv1, batch, &p10, NULL) ==
                  BM_ERR_RANGE,
              "inv a0==0 mod p rejected n=%u", n);
        free(a);
        free(inv1);
        free(inv10);
        free(prod);
    }

    bm_poly_context_free(ctx);
}

static void test_cpu_divrem(uint64_t prime, uint32_t max_ntt)
{
    bm_poly_context *ctx = NULL;
    REQUIRE(bm_poly_context_create(prime, max_ntt, &ctx, NULL, 0u) == BM_OK,
            "divrem ctx");
    uint64_t rng = 0x1602002ull ^ prime;
    bm_poly_params p1 = {1u, 0u, 0u, 0.0f};
    bm_poly_params p10 = {10u, 0u, 0u, 0.0f};

    // Exact schoolbook parity across deg A < deg B, deg B == 0, non-monic,
    // leading-zero trimming, and Newton crossover
    const uint32_t shapes[][2] = {
        {1u, 1u},     {5u, 1u},     {10u, 25u},   {32u, 32u},
        {80u, 35u},   {257u, 111u}, {1025u, 333u}, {4097u, 1501u}
    };
    for (size_t si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        const uint32_t la = shapes[si][0], lb = shapes[si][1];
        const uint32_t batch = (la <= 1025u) ? 5u : 2u;
        uint64_t *a = (uint64_t *)xmalloc((size_t)batch * la * 8u);
        uint64_t *b = (uint64_t *)xmalloc((size_t)batch * lb * 8u);
        uint64_t *q1 = (uint64_t *)xmalloc((size_t)batch * la * 8u);
        uint64_t *r1 = (uint64_t *)xmalloc((size_t)batch * lb * 8u);
        uint64_t *q10 = (uint64_t *)xmalloc((size_t)batch * la * 8u);
        uint64_t *r10 = (uint64_t *)xmalloc((size_t)batch * lb * 8u);
        uint64_t *rq = (uint64_t *)xmalloc((size_t)la * 8u);
        uint64_t *rr = (uint64_t *)xmalloc((size_t)lb * 8u);

        for (uint32_t bi = 0u; bi < batch; bi++) {
            for (uint32_t i = 0u; i < la; i++) a[(size_t)bi * la + i] = rng_next(&rng) % prime;
            for (uint32_t i = 0u; i < lb; i++) b[(size_t)bi * lb + i] = rng_next(&rng) % prime;
            // Item 1: zero leading coeffs on A and B (leading-zero trimming)
            if (bi == 1u && la > 5u && lb > 4u) {
                a[(size_t)bi * la + la - 1u] = 0ull;
                a[(size_t)bi * la + la - 2u] = 0ull;
                b[(size_t)bi * lb + lb - 1u] = 0ull;
                b[(size_t)bi * lb + lb - 2u] = 0ull;
            }
            // Item 2: A == 0
            if (bi == 2u) {
                memset(a + (size_t)bi * la, 0, (size_t)la * 8u);
            }
            // Ensure divisor non-zero
            int nz = 0;
            for (uint32_t i = 0u; i < lb; i++) {
                if (b[(size_t)bi * lb + i] != 0ull) nz = 1;
            }
            if (!nz) b[(size_t)bi * lb] = 7ull;
        }
        CHECK(bm_cpu_poly_divrem_mod_u64(ctx, a, la, b, lb, q1, r1, batch, &p1,
                                         NULL) == BM_OK,
              "divrem 1T %u/%u", la, lb);
        CHECK(bm_cpu_poly_divrem_mod_u64(ctx, a, la, b, lb, q10, r10, batch,
                                         &p10, NULL) == BM_OK,
              "divrem 10T %u/%u", la, lb);
        CHECK(memcmp(q1, q10, (size_t)batch * la * 8u) == 0 &&
                  memcmp(r1, r10, (size_t)batch * lb * 8u) == 0,
              "divrem 1T==10T %u/%u", la, lb);

        for (uint32_t bi = 0u; bi < batch; bi++) {
            if (la <= 1025u) {
                ref_poly_divrem(a + (size_t)bi * la, la, b + (size_t)bi * lb, lb,
                                rq, rr, prime);
                CHECK(memcmp(q10 + (size_t)bi * la, rq, (size_t)la * 8u) == 0,
                      "divrem q ref %u/%u b=%u", la, lb, bi);
                CHECK(memcmp(r10 + (size_t)bi * lb, rr, (size_t)lb * 8u) == 0,
                      "divrem r ref %u/%u b=%u", la, lb, bi);
            } else {
                // Exact algebraic identity A == Q*B + R and deg(R) < deg(B)
                uint64_t *qb = (uint64_t *)xmalloc((size_t)(la + lb) * 8u);
                CHECK(bm_cpu_poly_mul_mod_u64(ctx, q10 + (size_t)bi * la, la,
                                              b + (size_t)bi * lb, lb, qb, 1u,
                                              &p10, NULL) == BM_OK,
                      "divrem check mul");
                int64_t db = (int64_t)lb - 1;
                while (db >= 0 && b[(size_t)bi * lb + db] == 0ull) db--;
                int64_t dr = (int64_t)lb - 1;
                while (dr >= 0 && r10[(size_t)bi * lb + dr] == 0ull) dr--;
                CHECK(dr < db, "divrem deg(R)=%lld < deg(B)=%lld",
                      (long long)dr, (long long)db);
                int ok = 1;
                for (uint32_t k = 0u; k < la + lb - 1u && ok; k++) {
                    uint64_t lhs = k < la ? a[(size_t)bi * la + k] : 0ull;
                    uint64_t rhs =
                        ref_add(qb[k], k < lb ? r10[(size_t)bi * lb + k] : 0ull,
                                prime);
                    if (lhs != rhs) ok = 0;
                }
                CHECK(ok, "divrem A == Q*B + R (%u/%u)", la, lb);
                free(qb);
            }
        }

        // Zero divisor rejection
        memset(b + (size_t)(batch - 1u) * lb, 0, (size_t)lb * 8u);
        b[(size_t)(batch - 1u) * lb] = prime; // 0 mod p
        CHECK(bm_cpu_poly_divrem_mod_u64(ctx, a, la, b, lb, q1, r1, batch, &p10,
                                         NULL) == BM_ERR_RANGE,
              "divrem zero divisor rejected %u/%u", la, lb);
        free(a);
        free(b);
        free(q1);
        free(r1);
        free(q10);
        free(r10);
        free(rq);
        free(rr);
    }

    // Large single divrem (65536 / 25001)
    if (max_ntt >= 262144u) {
        const uint32_t la = 65536u, lb = 25001u;
        uint64_t *a = (uint64_t *)xmalloc((size_t)la * 8u);
        uint64_t *b = (uint64_t *)xmalloc((size_t)lb * 8u);
        uint64_t *q = (uint64_t *)xmalloc((size_t)la * 8u);
        uint64_t *r = (uint64_t *)xmalloc((size_t)lb * 8u);
        uint64_t *qb = (uint64_t *)xmalloc((size_t)(la + lb) * 8u);
        for (uint32_t i = 0u; i < la; i++) a[i] = rng_next(&rng) % prime;
        for (uint32_t i = 0u; i < lb; i++) b[i] = rng_next(&rng) % prime;
        b[lb - 1u] = (b[lb - 1u] == 0ull) ? 3ull : b[lb - 1u];
        CHECK(bm_cpu_poly_divrem_mod_u64(ctx, a, la, b, lb, q, r, 1u, &p10,
                                         NULL) == BM_OK,
              "large divrem 65536/25001");
        CHECK(r[lb - 1u] == 0ull, "large divrem deg(R) < deg(B)");
        CHECK(bm_cpu_poly_mul_mod_u64(ctx, q, la, b, lb, qb, 1u, &p10, NULL) ==
                  BM_OK,
              "large divrem verify mul");
        int ok = 1;
        for (uint32_t k = 0u; k < la + lb - 1u && ok; k++) {
            uint64_t lhs = k < la ? a[k] : 0ull;
            uint64_t rhs = ref_add(qb[k], k < lb ? r[k] : 0ull, prime);
            if (lhs != rhs) ok = 0;
        }
        CHECK(ok, "large divrem exact A == Q*B + R");
        free(a);
        free(b);
        free(q);
        free(r);
        free(qb);
    }

    bm_poly_context_free(ctx);
}

static void test_cpu_eval_and_interp(uint64_t prime, uint32_t max_ntt)
{
    bm_poly_context *ctx = NULL;
    REQUIRE(bm_poly_context_create(prime, max_ntt, &ctx, NULL, 0u) == BM_OK,
            "eval ctx");
    uint64_t rng = 0x1603003ull ^ prime;
    bm_poly_params p1 = {1u, 0u, 0u, 0.0f};
    bm_poly_params p10 = {10u, 0u, 0u, 0.0f};

    // 1. Subproduct-tree multipoint evaluation vs exact Horner
    const uint32_t eval_cases[][2] = {
        {1u, 1u},     {17u, 23u},   {32u, 33u},  {33u, 32u},  {65u, 64u},
        {100u, 100u}, {513u, 257u}, {257u, 513u}, {1025u, 300u}, {300u, 1025u}
    };
    for (size_t ci = 0u; ci < sizeof(eval_cases) / sizeof(eval_cases[0]); ci++) {
        const uint32_t np = eval_cases[ci][0], m = eval_cases[ci][1];
        const uint32_t batch = (m <= 513u) ? 5u : 2u;
        uint64_t *poly = (uint64_t *)xmalloc((size_t)batch * np * 8u);
        uint64_t *pts = (uint64_t *)xmalloc((size_t)batch * m * 8u);
        uint64_t *o1 = (uint64_t *)xmalloc((size_t)batch * m * 8u);
        uint64_t *o10 = (uint64_t *)xmalloc((size_t)batch * m * 8u);
        uint64_t *ref = (uint64_t *)xmalloc((size_t)batch * m * 8u);
        for (uint32_t bi = 0u; bi < batch; bi++) {
            for (uint32_t i = 0u; i < np; i++) {
                poly[(size_t)bi * np + i] = rng_next(&rng);
            }
            for (uint32_t j = 0u; j < m; j++) {
                uint64_t x = rng_next(&rng) % prime;
                if (j == 0u) x = 0ull;
                else if (j == 1u) x = prime - 1ull;
                else if (bi == 1u && j % 7u == 0u) x = pts[(size_t)bi * m]; // duplicates
                pts[(size_t)bi * m + j] = x;
            }
        }
        CHECK(bm_cpu_poly_eval_mod_u64(ctx, poly, np, pts, m, o1, batch, &p1,
                                       NULL) == BM_OK,
              "eval 1T %ux%u", np, m);
        CHECK(bm_cpu_poly_eval_mod_u64(ctx, poly, np, pts, m, o10, batch, &p10,
                                       NULL) == BM_OK,
              "eval 10T %ux%u", np, m);
        CHECK(memcmp(o1, o10, (size_t)batch * m * 8u) == 0,
              "eval 1T==10T %ux%u", np, m);
        for (uint32_t bi = 0u; bi < batch; bi++) {
            for (uint32_t j = 0u; j < m; j++) {
                ref[(size_t)bi * m + j] = ref_horner(
                    poly + (size_t)bi * np, np, pts[(size_t)bi * m + j], prime);
            }
        }
        CHECK(memcmp(o10, ref, (size_t)batch * m * 8u) == 0,
              "eval horner parity %ux%u p=%llu", np, m,
              (unsigned long long)prime);
        free(poly);
        free(pts);
        free(o1);
        free(o10);
        free(ref);
    }

    // 2. Fast O(N log^2 N) Lagrange interpolation: point recovery + uniqueness
    //    + duplicate-node rejection
    const uint32_t interp_ns[] = {1u, 2u, 17u, 32u, 33u, 64u, 65u, 129u, 513u,
                                  1024u, 2049u};
    for (size_t ii = 0u; ii < sizeof(interp_ns) / sizeof(interp_ns[0]); ii++) {
        const uint32_t n = interp_ns[ii];
        const uint32_t batch = (n <= 513u) ? 4u : 2u;
        uint64_t *truth = (uint64_t *)xmalloc((size_t)batch * n * 8u);
        uint64_t *xs = (uint64_t *)xmalloc((size_t)batch * n * 8u);
        uint64_t *ys = (uint64_t *)xmalloc((size_t)batch * n * 8u);
        uint64_t *o1 = (uint64_t *)xmalloc((size_t)batch * n * 8u);
        uint64_t *o10 = (uint64_t *)xmalloc((size_t)batch * n * 8u);
        for (uint32_t bi = 0u; bi < batch; bi++) {
            for (uint32_t i = 0u; i < n; i++) {
                truth[(size_t)bi * n + i] = rng_next(&rng) % prime;
                // Distinct nodes via affine permutation coprime to p
                xs[(size_t)bi * n + i] =
                    (13ull + (uint64_t)bi * 97ull + (uint64_t)i * 1000003ull) %
                    prime;
            }
        }
        // Compute exact ys = truth(xs) using eval (already proven vs Horner!)
        CHECK(bm_cpu_poly_eval_mod_u64(ctx, truth, n, xs, n, ys, batch, &p10,
                                       NULL) == BM_OK,
              "interp ground eval n=%u", n);
        CHECK(bm_cpu_poly_interp_mod_u64(ctx, xs, ys, n, o1, batch, &p1,
                                         NULL) == BM_OK,
              "interp 1T n=%u", n);
        CHECK(bm_cpu_poly_interp_mod_u64(ctx, xs, ys, n, o10, batch, &p10,
                                         NULL) == BM_OK,
              "interp 10T n=%u", n);
        CHECK(memcmp(o1, o10, (size_t)batch * n * 8u) == 0,
              "interp 1T==10T n=%u", n);
        // Exact coefficient uniqueness recovery
        CHECK(memcmp(o10, truth, (size_t)batch * n * 8u) == 0,
              "interp exact uniqueness n=%u p=%llu", n,
              (unsigned long long)prime);
        // Direct point recovery check on subset (all for n <= 513)
        if (n <= 513u) {
            int ok = 1;
            for (uint32_t bi = 0u; bi < batch && ok; bi++) {
                for (uint32_t j = 0u; j < n && ok; j++) {
                    if (ref_horner(o10 + (size_t)bi * n, n,
                                   xs[(size_t)bi * n + j], prime) !=
                        ys[(size_t)bi * n + j]) {
                        ok = 0;
                    }
                }
            }
            CHECK(ok, "interp exact point recovery n=%u", n);
        }
        // Duplicate-node rejection (including x_j = x_i + p)
        if (n >= 2u) {
            xs[(size_t)(batch - 1u) * n + (n - 1u)] =
                xs[(size_t)(batch - 1u) * n + 0u] + prime;
            CHECK(bm_cpu_poly_interp_mod_u64(ctx, xs, ys, n, o10, batch, &p10,
                                             NULL) == BM_ERR_RANGE,
                  "interp duplicate node rejected n=%u", n);
        }
        free(truth);
        free(xs);
        free(ys);
        free(o1);
        free(o10);
    }

    bm_poly_context_free(ctx);
}

static void verify_gcd_algebraic(const bm_poly_context *ctx, const uint64_t *a,
                                 uint32_t la, const uint64_t *b, uint32_t lb,
                                 const uint64_t *g, const uint64_t *u,
                                 const uint64_t *v, const char *tag)
{
    const uint64_t p = bm_poly_context_prime(ctx);
    const uint32_t lg = la > lb ? la : lb;
    int64_t da = (int64_t)la - 1;
    while (da >= 0 && (a[da] % p) == 0ull) da--;
    int64_t db = (int64_t)lb - 1;
    while (db >= 0 && (b[db] % p) == 0ull) db--;
    int64_t dg = (int64_t)lg - 1;
    while (dg >= 0 && g[dg] == 0ull) dg--;

    if (da < 0 && db < 0) {
        CHECK(dg < 0, "%s A=B=0 => G=0", tag);
        return;
    }
    CHECK(dg >= 0 && g[dg] == 1ull, "%s G monic (dg=%lld lc=%llu)", tag,
          (long long)dg, dg >= 0 ? (unsigned long long)g[dg] : 0ull);

    // 1. Exact divisibility: A % G == 0, B % G == 0
    uint64_t *qa = (uint64_t *)xmalloc((size_t)la * 8u);
    uint64_t *ra = (uint64_t *)xmalloc((size_t)lg * 8u);
    uint64_t *qb = (uint64_t *)xmalloc((size_t)lb * 8u);
    uint64_t *rb = (uint64_t *)xmalloc((size_t)lg * 8u);
    CHECK(bm_cpu_poly_divrem_mod_u64(ctx, a, la, g, lg, qa, ra, 1u, NULL,
                                     NULL) == BM_OK,
          "%s A/G", tag);
    CHECK(bm_cpu_poly_divrem_mod_u64(ctx, b, lb, g, lg, qb, rb, 1u, NULL,
                                     NULL) == BM_OK,
          "%s B/G", tag);
    int r_zero = 1;
    for (uint32_t i = 0u; i < lg; i++) {
        if (ra[i] != 0ull || rb[i] != 0ull) r_zero = 0;
    }
    CHECK(r_zero, "%s A%%G==0 && B%%G==0", tag);

    // 2. Exact Bezout identity: U*A + V*B == G
    if (u != NULL && v != NULL) {
        const uint32_t lp = la + lb - 1u;
        uint64_t *ua = (uint64_t *)xmalloc((size_t)lp * 8u);
        uint64_t *vb = (uint64_t *)xmalloc((size_t)lp * 8u);
        CHECK(bm_cpu_poly_mul_mod_u64(ctx, u, lb, a, la, ua, 1u, NULL, NULL) ==
                  BM_OK,
              "%s U*A", tag);
        CHECK(bm_cpu_poly_mul_mod_u64(ctx, v, la, b, lb, vb, 1u, NULL, NULL) ==
                  BM_OK,
              "%s V*B", tag);
        int bez_ok = 1;
        for (uint32_t i = 0u; i < lp; i++) {
            uint64_t s = ref_add(ua[i], vb[i], p);
            uint64_t gi = i < lg ? g[i] : 0ull;
            if (s != gi) bez_ok = 0;
        }
        CHECK(bez_ok, "%s U*A + V*B == G", tag);

        // Modular inverse check when coprime (G == 1) and deg(B) >= 1
        if (dg == 0 && db >= 1) {
            uint64_t *iq = (uint64_t *)xmalloc((size_t)lp * 8u);
            uint64_t *ir = (uint64_t *)xmalloc((size_t)lb * 8u);
            CHECK(bm_cpu_poly_divrem_mod_u64(ctx, ua, lp, b, lb, iq, ir, 1u,
                                             NULL, NULL) == BM_OK,
                  "%s inv mod B", tag);
            int inv_ok = (ir[0] == 1ull);
            for (uint32_t i = 1u; i < lb; i++) {
                if (ir[i] != 0ull) inv_ok = 0;
            }
            CHECK(inv_ok, "%s U*A == 1 mod B", tag);
            free(iq);
            free(ir);
        }
        free(ua);
        free(vb);
    }

    // 3. Coprimality of cofactors: gcd(A/G, B/G) == 1
    uint64_t *g2 = (uint64_t *)xmalloc((size_t)lg * 8u);
    CHECK(bm_cpu_poly_gcd_mod_u64(ctx, qa, la, qb, lb, g2, NULL, NULL, 1u, NULL,
                                  NULL) == BM_OK,
          "%s gcd(A/G,B/G)", tag);
    int coprime = (g2[0] == 1ull);
    for (uint32_t i = 1u; i < lg; i++) {
        if (g2[i] != 0ull) coprime = 0;
    }
    CHECK(coprime, "%s gcd(A/G, B/G) == 1", tag);

    free(qa);
    free(ra);
    free(qb);
    free(rb);
    free(g2);
}

static void test_cpu_gcd(uint64_t prime, uint32_t max_ntt)
{
    bm_poly_context *ctx = NULL;
    REQUIRE(bm_poly_context_create(prime, max_ntt, &ctx, NULL, 0u) == BM_OK,
            "gcd ctx");
    uint64_t rng = 0x1605005ull ^ prime;
    bm_poly_params p1 = {1u, 0u, 0u, 0.0f};
    bm_poly_params p10 = {10u, 0u, 0u, 0.0f};

    // Small Euclid (<= 256) and Half-GCD (> 256: 300, 513, 1025, 2049)
    const uint32_t degs[][2] = {
        {1u, 1u},     {16u, 12u},    {64u, 64u},    {129u, 97u},
        {256u, 256u}, {300u, 290u},  {513u, 513u},  {1025u, 777u},
        {2049u, 2049u}
    };
    for (size_t di = 0u; di < sizeof(degs) / sizeof(degs[0]); di++) {
        const uint32_t la = degs[di][0], lb = degs[di][1];
        const uint32_t lg = la > lb ? la : lb;
        // Batch of 6 distinct edge cases:
        // 0: coprime random, 1: shared high-degree factor, 2: A=0, 3: B=0,
        // 4: A=B=0, 5: A = 7*B (identical up to scalar)
        const uint32_t batch = (lg <= 513u) ? 6u : 2u;
        uint64_t *a = (uint64_t *)xcalloc((size_t)batch * la, 8u);
        uint64_t *b = (uint64_t *)xcalloc((size_t)batch * lb, 8u);
        uint64_t *g1 = (uint64_t *)xcalloc((size_t)batch * lg, 8u);
        uint64_t *u1 = (uint64_t *)xcalloc((size_t)batch * lb, 8u);
        uint64_t *v1 = (uint64_t *)xcalloc((size_t)batch * la, 8u);
        uint64_t *g10 = (uint64_t *)xcalloc((size_t)batch * lg, 8u);
        uint64_t *u10 = (uint64_t *)xcalloc((size_t)batch * lb, 8u);
        uint64_t *v10 = (uint64_t *)xcalloc((size_t)batch * la, 8u);

        // Item 0: random (typically coprime)
        for (uint32_t i = 0u; i < la; i++) a[i] = rng_next(&rng) % prime;
        for (uint32_t i = 0u; i < lb; i++) b[i] = rng_next(&rng) % prime;
        // Item 1: planted shared factor D of degree min(la,lb)/3
        if (batch >= 2u) {
            const uint32_t ld = (la < lb ? la : lb) / 3u + 1u;
            const uint32_t lfa = la - ld + 1u;
            const uint32_t lfb = lb - ld + 1u;
            uint64_t *D = (uint64_t *)xmalloc((size_t)ld * 8u);
            uint64_t *fa = (uint64_t *)xmalloc((size_t)lfa * 8u);
            uint64_t *fb = (uint64_t *)xmalloc((size_t)lfb * 8u);
            for (uint32_t i = 0u; i < ld; i++) D[i] = rng_next(&rng) % prime;
            D[ld - 1u] = 1ull;
            for (uint32_t i = 0u; i < lfa; i++) fa[i] = rng_next(&rng) % prime;
            for (uint32_t i = 0u; i < lfb; i++) fb[i] = rng_next(&rng) % prime;
            fa[lfa - 1u] = 3ull;
            fb[lfb - 1u] = 5ull;
            CHECK(bm_cpu_poly_mul_mod_u64(ctx, D, ld, fa, lfa, a + la, 1u, &p10,
                                          NULL) == BM_OK,
                  "plant A");
            CHECK(bm_cpu_poly_mul_mod_u64(ctx, D, ld, fb, lfb, b + lb, 1u, &p10,
                                          NULL) == BM_OK,
                  "plant B");
            free(D);
            free(fa);
            free(fb);
        }
        if (batch >= 6u) {
            // Item 2: A == 0, B != 0
            for (uint32_t i = 0u; i < lb; i++) b[2u * lb + i] = rng_next(&rng) % prime;
            b[2u * lb] |= 1ull;
            // Item 3: A != 0, B == 0
            for (uint32_t i = 0u; i < la; i++) a[3u * la + i] = rng_next(&rng) % prime;
            a[3u * la] |= 1ull;
            // Item 4: A == 0, B == 0 (already zeroed)
            // Item 5: A == 7 * B (over min(la, lb))
            const uint32_t lm = la < lb ? la : lb;
            for (uint32_t i = 0u; i < lm; i++) {
                uint64_t x = rng_next(&rng) % prime;
                b[5u * lb + i] = x;
                a[5u * la + i] = ref_mul(7ull, x, prime);
            }
            b[5u * lb] |= 1ull;
            a[5u * la] = ref_mul(7ull, b[5u * lb], prime);
        }

        CHECK(bm_cpu_poly_gcd_mod_u64(ctx, a, la, b, lb, g1, u1, v1, batch, &p1,
                                      NULL) == BM_OK,
              "gcd 1T %ux%u", la, lb);
        CHECK(bm_cpu_poly_gcd_mod_u64(ctx, a, la, b, lb, g10, u10, v10, batch,
                                      &p10, NULL) == BM_OK,
              "gcd 10T %ux%u", la, lb);
        CHECK(memcmp(g1, g10, (size_t)batch * lg * 8u) == 0 &&
                  memcmp(u1, u10, (size_t)batch * lb * 8u) == 0 &&
                  memcmp(v1, v10, (size_t)batch * la * 8u) == 0,
              "gcd 1T==10T %ux%u", la, lb);

        for (uint32_t bi = 0u; bi < batch; bi++) {
            char tag[64];
            snprintf(tag, sizeof tag, "gcd_%ux%u_b%u", la, lb, bi);
            verify_gcd_algebraic(ctx, a + (size_t)bi * la, la,
                                 b + (size_t)bi * lb, lb, g10 + (size_t)bi * lg,
                                 u10 + (size_t)bi * lb, v10 + (size_t)bi * la,
                                 tag);
        }
        // Optional u_out / v_out NULL combinations
        CHECK(bm_cpu_poly_gcd_mod_u64(ctx, a, la, b, lb, g1, NULL, NULL, batch,
                                      &p10, NULL) == BM_OK,
              "gcd no uv");
        CHECK(memcmp(g1, g10, (size_t)batch * lg * 8u) == 0, "gcd no uv eq");
        CHECK(bm_cpu_poly_gcd_mod_u64(ctx, a, la, b, lb, g1, u1, NULL, batch,
                                      &p10, NULL) == BM_OK,
              "gcd u only");
        CHECK(memcmp(u1, u10, (size_t)batch * lb * 8u) == 0, "gcd u only eq");
        CHECK(bm_cpu_poly_gcd_mod_u64(ctx, a, la, b, lb, g1, NULL, v1, batch,
                                      &p10, NULL) == BM_OK,
              "gcd v only");
        CHECK(memcmp(v1, v10, (size_t)batch * la * 8u) == 0, "gcd v only eq");

        free(a);
        free(b);
        free(g1);
        free(u1);
        free(v1);
        free(g10);
        free(u10);
        free(v10);
    }

    bm_poly_context_free(ctx);
}

static void test_cpu_roots(void)
{
    bm_poly_params real_p1 = {1u, BM_POLY_FLAG_REAL_COEFFS, 256u, 1e-6f};
    bm_poly_params real_p10 = {10u, BM_POLY_FLAG_REAL_COEFFS, 256u, 1e-6f};
    bm_poly_params cpx_p10 = {10u, 0u, 256u, 1e-6f};

    // 1. Roots of unity z^d - 1 = 0 across d = 1, 2, 7, 16, 64, 256, 512
    const uint32_t unity_ds[] = {1u, 2u, 7u, 16u, 64u, 256u, 512u};
    for (size_t ui = 0u; ui < sizeof(unity_ds) / sizeof(unity_ds[0]); ui++) {
        const uint32_t d = unity_ds[ui];
        float *c = (float *)xcalloc(d + 1u, sizeof(float));
        float *r1 = (float *)xmalloc((size_t)2u * d * sizeof(float));
        float *r10 = (float *)xmalloc((size_t)2u * d * sizeof(float));
        float *exp_r = (float *)xmalloc((size_t)2u * d * sizeof(float));
        c[0] = -1.0f;
        c[d] = 1.0f;
        CHECK(bm_cpu_poly_roots_f32(c, d, 1u, r1, &real_p1, NULL) == BM_OK,
              "unity 1T d=%u", d);
        CHECK(bm_cpu_poly_roots_f32(c, d, 1u, r10, &real_p10, NULL) == BM_OK,
              "unity 10T d=%u", d);
        CHECK(memcmp(r1, r10, (size_t)2u * d * sizeof(float)) == 0,
              "unity 1T==10T d=%u", d);
        for (uint32_t k = 0u; k < d; k++) {
            double ang = (2.0 * M_PI * (double)k) / (double)d;
            exp_r[2u * k] = (float)cos(ang);
            exp_r[2u * k + 1u] = (float)sin(ang);
        }
        double dist = root_set_max_dist(r10, exp_r, d);
        CHECK(dist < 5e-6, "unity d=%u max_dist=%.3e", d, dist);
        check_vieta_f32(c, r10, d, 1, 1e-4, 1e-3, "unity");
        free(c);
        free(r1);
        free(r10);
        free(exp_r);
    }

    // 2. Chebyshev T_d(x) (d = 8, 12, 16, 18 exact in float32; d = 32 backward-error check)
    const uint32_t cheb_ds[] = {8u, 12u, 16u, 18u, 32u};
    for (size_t ci = 0u; ci < sizeof(cheb_ds) / sizeof(cheb_ds[0]); ci++) {
        const uint32_t d = cheb_ds[ci];
        double *t0 = (double *)xcalloc(d + 1u, sizeof(double));
        double *t1 = (double *)xcalloc(d + 1u, sizeof(double));
        double *t2 = (double *)xcalloc(d + 1u, sizeof(double));
        t0[0] = 1.0;
        t1[1] = 1.0;
        for (uint32_t n = 2u; n <= d; n++) {
            memset(t2, 0, (size_t)(d + 1u) * sizeof(double));
            for (uint32_t k = 0u; k < n; k++) t2[k + 1u] += 2.0 * t1[k];
            for (uint32_t k = 0u; k < n - 1u; k++) t2[k] -= t0[k];
            memcpy(t0, t1, (size_t)(d + 1u) * sizeof(double));
            memcpy(t1, t2, (size_t)(d + 1u) * sizeof(double));
        }
        float *cf = (float *)xmalloc((size_t)(d + 1u) * sizeof(float));
        for (uint32_t k = 0u; k <= d; k++) cf[k] = (float)t1[k];
        float *rf = (float *)xmalloc((size_t)2u * d * sizeof(float));
        float *exp_r = (float *)xmalloc((size_t)2u * d * sizeof(float));
        bm_poly_info rinfo;
        CHECK(bm_cpu_poly_roots_f32(cf, d, 1u, rf, &real_p10, &rinfo) == BM_OK,
              "cheb d=%u", d);
        if (d <= 18u) {
            for (uint32_t k = 0u; k < d; k++) {
                exp_r[2u * k] = (float)cos(((2.0 * k + 1.0) * M_PI) / (2.0 * d));
                exp_r[2u * k + 1u] = 0.0f;
            }
            double dist = root_set_max_dist(rf, exp_r, d);
            CHECK(dist < 5e-5, "cheb T_%u max_dist=%.3e", d, dist);
        } else {
            CHECK(rinfo.max_err < 1e-6, "cheb T_%u berr=%.3e", d, rinfo.max_err);
        }
        check_vieta_f32(cf, rf, d, 1, 1e-4, 1e-3, "cheb");
        free(t0);
        free(t1);
        free(t2);
        free(cf);
        free(rf);
        free(exp_r);
    }

    // 3. Factored complex + real + extreme radius (1e-6 & 1e6) + zero deflation
    {
        const double rr[8] = {0.0, 0.0, -3.5, 2.25, 1.0, 1.0, 1e-6, 1e6};
        const double ri[8] = {0.0, 0.0, 0.0, 0.0, 1.75, -1.75, 0.0, 0.0};
        // Note: 1e-6 and 1e6 in one poly spans 1e12 -> test extreme radii separately
        // as well so float32 coefficient quantization doesn't wipe out 1e-6!
        const double rr_a[6] = {0.0, 0.0, -3.5, 2.25, 1.0, 1.0};
        const double ri_a[6] = {0.0, 0.0, 0.0, 0.0, 1.75, -1.75};
        float ca[7], ra[12], expa[12];
        build_poly_from_roots_cpx(rr_a, ri_a, 6u, 1.0, 0.0, ca, 1);
        CHECK(bm_cpu_poly_roots_f32(ca, 6u, 1u, ra, &real_p10, NULL) == BM_OK,
              "factored real+cpx+zero");
        for (uint32_t k = 0u; k < 6u; k++) {
            expa[2u * k] = (float)rr_a[k];
            expa[2u * k + 1u] = (float)ri_a[k];
        }
        double dist = root_set_max_dist(ra, expa, 6u);
        CHECK(dist < 5e-6, "factored dist=%.3e", dist);
        check_vieta_f32(ca, ra, 6u, 1, 1e-4, 1e-3, "factored");

        // Extreme radius 1e-6 and 1e6 quadratic/quartic: (z - 1e-6)(z + 1e-6) and (z - 1e6)(z + 1e6)
        float c_tiny[3] = {-1e-12f, 0.0f, 1.0f};
        float r_tiny[4];
        CHECK(bm_cpu_poly_roots_f32(c_tiny, 2u, 1u, r_tiny, &real_p10, NULL) ==
                  BM_OK,
              "radius 1e-6");
        CHECK(fabsf(r_tiny[0] + 1e-6f) < 1e-11f &&
                  fabsf(r_tiny[2] - 1e-6f) < 1e-11f,
              "radius 1e-6 exact");

        float c_huge[3] = {-1e12f, 0.0f, 1.0f};
        float r_huge[4];
        CHECK(bm_cpu_poly_roots_f32(c_huge, 2u, 1u, r_huge, &real_p10, NULL) ==
                  BM_OK,
              "radius 1e6");
        CHECK(fabsf(r_huge[0] + 1e6f) < 1.0f && fabsf(r_huge[2] - 1e6f) < 1.0f,
              "radius 1e6 exact");
        (void)rr;
        (void)ri;
    }

    // 4. Multiplicity-2 and multiplicity-3 roots: (z - 1)^3 * (z + 2)^2
    {
        const double rr[5] = {1.0, 1.0, 1.0, -2.0, -2.0};
        const double ri[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        float c[6], r[10], exp_r[10];
        build_poly_from_roots_cpx(rr, ri, 5u, 1.0, 0.0, c, 1);
        bm_poly_params pm = {10u, BM_POLY_FLAG_REAL_COEFFS, 512u, 1e-6f};
        CHECK(bm_cpu_poly_roots_f32(c, 5u, 1u, r, &pm, NULL) == BM_OK,
              "mult-2/3");
        for (uint32_t k = 0u; k < 5u; k++) {
            exp_r[2u * k] = (float)rr[k];
            exp_r[2u * k + 1u] = 0.0f;
        }
        double dist = root_set_max_dist(r, exp_r, 5u);
        CHECK(dist < 1e-3, "mult-2/3 dist=%.3e", dist);
        check_vieta_f32(c, r, 5u, 1, 1e-4, 1e-3, "mult-2/3");
    }

    // 5. Extreme coefficient scaling 1e-30f and 1e30f + complex coefficients
    {
        const double rr[6] = {-1.5, 0.25, 2.0, -0.5, 1.25, -2.5};
        const double ri[6] = {0.75, -1.25, 0.5, 2.0, -0.25, -1.0};
        float c0[14], c_lo[14], c_hi[14], r0[12], r_lo[12], r_hi[12];
        build_poly_from_roots_cpx(rr, ri, 6u, 1.5, -0.5, c0, 0);
        for (uint32_t i = 0u; i < 14u; i++) {
            c_lo[i] = c0[i] * 1e-30f;
            c_hi[i] = c0[i] * 1e30f;
        }
        CHECK(bm_cpu_poly_roots_f32(c0, 6u, 1u, r0, &cpx_p10, NULL) == BM_OK,
              "scale 1");
        CHECK(bm_cpu_poly_roots_f32(c_lo, 6u, 1u, r_lo, &cpx_p10, NULL) == BM_OK,
              "scale 1e-30");
        CHECK(bm_cpu_poly_roots_f32(c_hi, 6u, 1u, r_hi, &cpx_p10, NULL) == BM_OK,
              "scale 1e30");
        CHECK(root_set_max_dist(r0, r_lo, 6u) < 1e-5, "scale 1e-30 parity");
        CHECK(root_set_max_dist(r0, r_hi, 6u) < 1e-5, "scale 1e30 parity");
        check_vieta_f32(c0, r0, 6u, 0, 1e-4, 1e-3, "cpx");
    }

    // 6. Status priority: NONFINITE > RANGE (even across batch items)
    {
        float cb[2 * 4] = {1.0f, 2.0f, 3.0f, 0.0f, // item 0: zero lead (RANGE)
                           1.0f, NAN,  3.0f, 1.0f}; // item 1: NaN (NONFINITE)
        float rb[2 * 6];
        CHECK(bm_cpu_poly_roots_f32(cb, 3u, 2u, rb, &real_p10, NULL) ==
                  BM_ERR_NONFINITE,
              "roots NONFINITE > RANGE");
        cb[5] = 2.0f;
        CHECK(bm_cpu_poly_roots_f32(cb, 3u, 2u, rb, &real_p10, NULL) ==
                  BM_ERR_RANGE,
              "roots zero lead RANGE");
    }
}

typedef struct cpu_tsan_arg {
    const bm_poly_context *ctx;
    uint32_t tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    const uint64_t p = bm_poly_context_prime(a->ctx);
    uint64_t rng = 0x1609000ull + (uint64_t)a->tid * 1337ull;
    bm_poly_params prm = {2u, 0u, 0u, 0.0f};
    bm_poly_params rprm = {2u, BM_POLY_FLAG_REAL_COEFFS, 128u, 1e-6f};

    uint64_t pa[128], pb[128], pmul[255], pinv[128], pq[128], pr[128];
    uint64_t xs[96], ys[96], interp[96], g[128], u[128], v[128];
    for (int iter = 0; iter < 6; iter++) {
        for (uint32_t i = 0u; i < 128u; i++) {
            pa[i] = rng_next(&rng) % p;
            pb[i] = rng_next(&rng) % p;
        }
        pa[0] |= 1ull;
        pb[127] |= 1ull;
        for (uint32_t i = 0u; i < 96u; i++) {
            xs[i] = (5ull + (uint64_t)a->tid * 1000u + (uint64_t)i * 17u) % p;
        }
        if (bm_cpu_poly_mul_mod_u64(a->ctx, pa, 128u, pb, 128u, pmul, 1u, &prm,
                                    NULL) != BM_OK) a->fails++;
        if (bm_cpu_poly_inv_mod_u64(a->ctx, pa, 128u, 128u, pinv, 1u, &prm,
                                    NULL) != BM_OK) a->fails++;
        if (bm_cpu_poly_divrem_mod_u64(a->ctx, pa, 128u, pb, 64u, pq, pr, 1u,
                                       &prm, NULL) != BM_OK) a->fails++;
        if (bm_cpu_poly_eval_mod_u64(a->ctx, pa, 96u, xs, 96u, ys, 1u, &prm,
                                     NULL) != BM_OK) a->fails++;
        if (bm_cpu_poly_interp_mod_u64(a->ctx, xs, ys, 96u, interp, 1u, &prm,
                                       NULL) != BM_OK) a->fails++;
        if (memcmp(interp, pa, 96u * 8u) != 0) a->fails++;
        if (bm_cpu_poly_gcd_mod_u64(a->ctx, pa, 128u, pb, 96u, g, u, v, 1u,
                                    &prm, NULL) != BM_OK) a->fails++;
        float rc[9] = {-1.0f, 0, 0, 0, 0, 0, 0, 0, 1.0f};
        float rr[16];
        if (bm_cpu_poly_roots_f32(rc, 8u, 1u, rr, &rprm, NULL) != BM_OK) {
            a->fails++;
        }
    }
    return NULL;
}

static void test_cpu_tsan(void)
{
    bm_poly_context *ctx = NULL;
    REQUIRE(bm_poly_context_create(998244353ull, 4096u, &ctx, NULL, 0u) == BM_OK,
            "cpu tsan ctx");
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].ctx = ctx;
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan thread %u fails=%d", i,
              args[i].fails);
    }
    bm_poly_context_free(ctx);
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, HETERO, Private Matrix, Single-CB _encode, & TSan Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                const void *src, size_t bytes)
{
    size_t len = bytes > 0u ? bytes : 64u;
    id<MTLBuffer> priv = [dev newBufferWithLength:len
                                          options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg = [dev newBufferWithBytes:src
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg sourceOffset:0u toBuffer:priv destinationOffset:0u size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return priv;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0u toBuffer:stg destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static bm_poly_buf mb(id<MTLBuffer> b, size_t off)
{
    bm_poly_buf r = {(__bridge void *)b, off};
    return r;
}

static void test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_poly *g_cpu = NULL, *g_gpu = NULL, *g_auto = NULL, *g_het = NULL;
    char msg[256] = "";
    REQUIRE(bm_gpu_poly_create((__bridge void *)dev, (__bridge void *)q,
                               BM_POLY_CPU, &g_cpu, msg, sizeof msg) == BM_OK,
            "create CPU: %s", msg);
    REQUIRE(bm_gpu_poly_create((__bridge void *)dev, (__bridge void *)q,
                               BM_POLY_GPU, &g_gpu, msg, sizeof msg) == BM_OK,
            "create GPU: %s", msg);
    REQUIRE(bm_gpu_poly_create((__bridge void *)dev, (__bridge void *)q,
                               BM_POLY_AUTO, &g_auto, msg, sizeof msg) == BM_OK,
            "create AUTO: %s", msg);
    REQUIRE(bm_gpu_poly_create((__bridge void *)dev, (__bridge void *)q,
                               BM_POLY_HETERO, &g_het, msg, sizeof msg) == BM_OK,
            "create HETERO: %s", msg);

    uint64_t p60 = 0ull;
    REQUIRE(bm_poly_generate_prime(60u, 1u << 22, &p60) == BM_OK, "p60");
    const uint64_t primes[2] = {998244353ull, p60};
    bm_gpu_poly *engs[4] = {g_cpu, g_gpu, g_auto, g_het};
    const char *enames[4] = {"CPU", "GPU", "AUTO", "HETERO"};

    for (int pi = 0; pi < 2; pi++) {
        const uint64_t p = primes[pi];
        bm_poly_context *pctx = NULL;
        REQUIRE(bm_poly_context_create(p, 1u << 19, &pctx, msg, sizeof msg) ==
                    BM_OK,
                "pctx %llu: %s", (unsigned long long)p, msg);
        uint64_t rng = 0x160A000ull + (uint64_t)pi * 99991ull;

        // 1A. Mul parity across 1-pass (<=2048), 2-pass (4096..65536), 3-pass (131072, 262144)
        const uint32_t mul_shapes[][3] = {
            {64u, 64u, 16u},     {513u, 389u, 9u},
            {4096u, 4096u, 4u},  {16385u, 16385u, 2u},
            {70000u, 70000u, 1u} // 3-pass N = 262144!
        };
        for (size_t si = 0u; si < sizeof(mul_shapes) / sizeof(mul_shapes[0]); si++) {
            const uint32_t la = mul_shapes[si][0], lb = mul_shapes[si][1];
            const uint32_t B = mul_shapes[si][2], lo = la + lb - 1u;
            id<MTLBuffer> ba = mk_shared(dev, (size_t)B * la * 8u);
            id<MTLBuffer> bb = mk_shared(dev, (size_t)B * lb * 8u);
            id<MTLBuffer> bo = mk_shared(dev, (size_t)B * lo * 8u);
            uint64_t *ref = (uint64_t *)xmalloc((size_t)B * lo * 8u);
            uint64_t *pa = (uint64_t *)ba.contents;
            uint64_t *pb = (uint64_t *)bb.contents;
            for (size_t i = 0u; i < (size_t)B * la; i++) pa[i] = rng_next(&rng);
            for (size_t i = 0u; i < (size_t)B * lb; i++) pb[i] = rng_next(&rng);
            CHECK(bm_cpu_poly_mul_mod_u64(pctx, pa, la, pb, lb, ref, B, NULL,
                                          NULL) == BM_OK,
                  "hw mul cpu ref");
            for (int ei = 0; ei < 4; ei++) {
                memset(bo.contents, 0xCC, (size_t)B * lo * 8u);
                CHECK(bm_gpu_poly_mul_mod_u64(engs[ei], pctx, mb(ba, 0u), la,
                                              mb(bb, 0u), lb, mb(bo, 0u), B,
                                              NULL, NULL) == BM_OK,
                      "hw mul %s %ux%u x%u", enames[ei], la, lb, B);
                CHECK(memcmp(bo.contents, ref, (size_t)B * lo * 8u) == 0,
                      "hw mul parity %s %ux%u x%u p=%d", enames[ei], la, lb, B,
                      pi);
            }
            free(ref);
        }

        // 1B. Inv parity (<= 1024 single-TG and > 1024 multi-step Newton) + a0=0
        const uint32_t inv_shapes[][2] = {{33u, 8u}, {1024u, 4u}, {4097u, 2u}};
        for (size_t si = 0u; si < sizeof(inv_shapes) / sizeof(inv_shapes[0]); si++) {
            const uint32_t n = inv_shapes[si][0], B = inv_shapes[si][1];
            id<MTLBuffer> ba = mk_shared(dev, (size_t)B * n * 8u);
            id<MTLBuffer> bo = mk_shared(dev, (size_t)B * n * 8u);
            uint64_t *ref = (uint64_t *)xmalloc((size_t)B * n * 8u);
            uint64_t *pa = (uint64_t *)ba.contents;
            for (uint32_t bi = 0u; bi < B; bi++) {
                for (uint32_t i = 0u; i < n; i++) pa[(size_t)bi * n + i] = rng_next(&rng) % p;
                pa[(size_t)bi * n] |= 1ull;
            }
            CHECK(bm_cpu_poly_inv_mod_u64(pctx, pa, n, n, ref, B, NULL, NULL) ==
                      BM_OK,
                  "hw inv cpu ref");
            for (int ei = 0; ei < 4; ei++) {
                memset(bo.contents, 0xCC, (size_t)B * n * 8u);
                CHECK(bm_gpu_poly_inv_mod_u64(engs[ei], pctx, mb(ba, 0u), n, n,
                                              mb(bo, 0u), B, NULL, NULL) ==
                          BM_OK,
                      "hw inv %s n=%u", enames[ei], n);
                CHECK(memcmp(bo.contents, ref, (size_t)B * n * 8u) == 0,
                      "hw inv parity %s n=%u", enames[ei], n);
            }
            pa[(size_t)(B - 1u) * n] = p;
            for (int ei = 0; ei < 4; ei++) {
                CHECK(bm_gpu_poly_inv_mod_u64(engs[ei], pctx, mb(ba, 0u), n, n,
                                              mb(bo, 0u), B, NULL, NULL) ==
                          BM_ERR_RANGE,
                      "hw inv a0==0 %s", enames[ei]);
            }
            free(ref);
        }

        // 2. DivRem parity (including trailing zeros, degA < degB, & zero divisor)
        const uint32_t div_shapes[][3] = {
            {64u, 33u, 8u}, {513u, 257u, 4u}, {8193u, 3001u, 2u}
        };
        for (size_t si = 0u; si < sizeof(div_shapes) / sizeof(div_shapes[0]); si++) {
            const uint32_t la = div_shapes[si][0], lb = div_shapes[si][1];
            const uint32_t B = div_shapes[si][2];
            id<MTLBuffer> ba = mk_shared(dev, (size_t)B * la * 8u);
            id<MTLBuffer> bb = mk_shared(dev, (size_t)B * lb * 8u);
            id<MTLBuffer> bq = mk_shared(dev, (size_t)B * la * 8u);
            id<MTLBuffer> br = mk_shared(dev, (size_t)B * lb * 8u);
            uint64_t *rq = (uint64_t *)xmalloc((size_t)B * la * 8u);
            uint64_t *rr = (uint64_t *)xmalloc((size_t)B * lb * 8u);
            uint64_t *pa = (uint64_t *)ba.contents;
            uint64_t *pb = (uint64_t *)bb.contents;
            for (uint32_t bi = 0u; bi < B; bi++) {
                for (uint32_t i = 0u; i < la; i++) pa[(size_t)bi * la + i] = rng_next(&rng) % p;
                for (uint32_t i = 0u; i < lb; i++) pb[(size_t)bi * lb + i] = rng_next(&rng) % p;
                if (bi == 1u) {
                    pb[(size_t)bi * lb + lb - 1u] = 0ull;
                    pb[(size_t)bi * lb + lb - 2u] = 0ull;
                }
                pb[(size_t)bi * lb] |= 1ull;
            }
            CHECK(bm_cpu_poly_divrem_mod_u64(pctx, pa, la, pb, lb, rq, rr, B,
                                             NULL, NULL) == BM_OK,
                  "hw divrem cpu ref");
            for (int ei = 0; ei < 4; ei++) {
                memset(bq.contents, 0xCC, (size_t)B * la * 8u);
                memset(br.contents, 0xCC, (size_t)B * lb * 8u);
                CHECK(bm_gpu_poly_divrem_mod_u64(engs[ei], pctx, mb(ba, 0u), la,
                                                 mb(bb, 0u), lb, mb(bq, 0u),
                                                 mb(br, 0u), B, NULL, NULL) ==
                          BM_OK,
                      "hw divrem %s %u/%u", enames[ei], la, lb);
                CHECK(memcmp(bq.contents, rq, (size_t)B * la * 8u) == 0 &&
                          memcmp(br.contents, rr, (size_t)B * lb * 8u) == 0,
                      "hw divrem parity %s %u/%u", enames[ei], la, lb);
            }
            memset(pb + (size_t)(B - 1u) * lb, 0, (size_t)lb * 8u);
            for (int ei = 0; ei < 4; ei++) {
                CHECK(bm_gpu_poly_divrem_mod_u64(engs[ei], pctx, mb(ba, 0u), la,
                                                 mb(bb, 0u), lb, mb(bq, 0u),
                                                 mb(br, 0u), B, NULL, NULL) ==
                          BM_ERR_RANGE,
                      "hw divrem zero divisor %s", enames[ei]);
            }
            free(rq);
            free(rr);
        }

        // 3. Eval parity (Horner <= 32, subproduct tree N<M, N==M, N>M)
        const uint32_t ev_shapes[][3] = {
            {20u, 25u, 8u}, {513u, 257u, 4u}, {257u, 513u, 4u}, {2049u, 2049u, 2u}
        };
        for (size_t si = 0u; si < sizeof(ev_shapes) / sizeof(ev_shapes[0]); si++) {
            const uint32_t np = ev_shapes[si][0], m = ev_shapes[si][1];
            const uint32_t B = ev_shapes[si][2];
            id<MTLBuffer> bp = mk_shared(dev, (size_t)B * np * 8u);
            id<MTLBuffer> bx = mk_shared(dev, (size_t)B * m * 8u);
            id<MTLBuffer> bo = mk_shared(dev, (size_t)B * m * 8u);
            uint64_t *ref = (uint64_t *)xmalloc((size_t)B * m * 8u);
            uint64_t *pp = (uint64_t *)bp.contents;
            uint64_t *px = (uint64_t *)bx.contents;
            for (size_t i = 0u; i < (size_t)B * np; i++) pp[i] = rng_next(&rng) % p;
            for (size_t i = 0u; i < (size_t)B * m; i++) px[i] = rng_next(&rng) % p;
            CHECK(bm_cpu_poly_eval_mod_u64(pctx, pp, np, px, m, ref, B, NULL,
                                           NULL) == BM_OK,
                  "hw eval cpu ref");
            for (int ei = 0; ei < 4; ei++) {
                memset(bo.contents, 0xCC, (size_t)B * m * 8u);
                CHECK(bm_gpu_poly_eval_mod_u64(engs[ei], pctx, mb(bp, 0u), np,
                                               mb(bx, 0u), m, mb(bo, 0u), B,
                                               NULL, NULL) == BM_OK,
                      "hw eval %s %ux%u", enames[ei], np, m);
                CHECK(memcmp(bo.contents, ref, (size_t)B * m * 8u) == 0,
                      "hw eval parity %s %ux%u", enames[ei], np, m);
            }
            free(ref);
        }

        // 4. Interp parity (small <= 32 & tree > 32) + duplicate rejection
        const uint32_t in_shapes[][2] = {{17u, 8u}, {100u, 4u}, {1025u, 2u}};
        for (size_t si = 0u; si < sizeof(in_shapes) / sizeof(in_shapes[0]); si++) {
            const uint32_t n = in_shapes[si][0], B = in_shapes[si][1];
            id<MTLBuffer> bx = mk_shared(dev, (size_t)B * n * 8u);
            id<MTLBuffer> by = mk_shared(dev, (size_t)B * n * 8u);
            id<MTLBuffer> bo = mk_shared(dev, (size_t)B * n * 8u);
            uint64_t *ref = (uint64_t *)xmalloc((size_t)B * n * 8u);
            uint64_t *px = (uint64_t *)bx.contents;
            uint64_t *py = (uint64_t *)by.contents;
            for (uint32_t bi = 0u; bi < B; bi++) {
                for (uint32_t i = 0u; i < n; i++) {
                    px[(size_t)bi * n + i] =
                        (29ull + (uint64_t)bi * 53ull + (uint64_t)i * 100003ull) %
                        p;
                    py[(size_t)bi * n + i] = rng_next(&rng) % p;
                }
            }
            CHECK(bm_cpu_poly_interp_mod_u64(pctx, px, py, n, ref, B, NULL,
                                             NULL) == BM_OK,
                  "hw interp cpu ref");
            for (int ei = 0; ei < 4; ei++) {
                memset(bo.contents, 0xCC, (size_t)B * n * 8u);
                CHECK(bm_gpu_poly_interp_mod_u64(engs[ei], pctx, mb(bx, 0u),
                                                 mb(by, 0u), n, mb(bo, 0u), B,
                                                 NULL, NULL) == BM_OK,
                      "hw interp %s n=%u", enames[ei], n);
                CHECK(memcmp(bo.contents, ref, (size_t)B * n * 8u) == 0,
                      "hw interp parity %s n=%u", enames[ei], n);
            }
            // Duplicate node rejection on all 4 modes
            px[(size_t)(B - 1u) * n + n - 1u] = px[(size_t)(B - 1u) * n];
            for (int ei = 0; ei < 4; ei++) {
                CHECK(bm_gpu_poly_interp_mod_u64(engs[ei], pctx, mb(bx, 0u),
                                                 mb(by, 0u), n, mb(bo, 0u), B,
                                                 NULL, NULL) == BM_ERR_RANGE,
                      "hw interp dup %s n=%u", enames[ei], n);
            }
            free(ref);
        }

        // 5. GCD parity across ALL 3 GPU tiers (sg32 <= 256, tg <= 680, dev > 680)
        const uint32_t gcd_shapes[][3] = {
            {64u, 48u, 16u}, {256u, 256u, 8u}, {512u, 512u, 4u}, {1025u, 1025u, 4u}
        };
        for (size_t si = 0u; si < sizeof(gcd_shapes) / sizeof(gcd_shapes[0]); si++) {
            const uint32_t la = gcd_shapes[si][0], lb = gcd_shapes[si][1];
            const uint32_t B = gcd_shapes[si][2], lg = la > lb ? la : lb;
            id<MTLBuffer> ba = mk_shared(dev, (size_t)B * la * 8u);
            id<MTLBuffer> bb = mk_shared(dev, (size_t)B * lb * 8u);
            id<MTLBuffer> bg = mk_shared(dev, (size_t)B * lg * 8u);
            id<MTLBuffer> bu = mk_shared(dev, (size_t)B * lb * 8u);
            id<MTLBuffer> bv = mk_shared(dev, (size_t)B * la * 8u);
            uint64_t *rg = (uint64_t *)xmalloc((size_t)B * lg * 8u);
            uint64_t *ru = (uint64_t *)xmalloc((size_t)B * lb * 8u);
            uint64_t *rv = (uint64_t *)xmalloc((size_t)B * la * 8u);
            uint64_t *pa = (uint64_t *)ba.contents;
            uint64_t *pb = (uint64_t *)bb.contents;
            for (uint32_t bi = 0u; bi < B; bi++) {
                for (uint32_t i = 0u; i < la; i++) pa[(size_t)bi * la + i] = rng_next(&rng) % p;
                for (uint32_t i = 0u; i < lb; i++) pb[(size_t)bi * lb + i] = rng_next(&rng) % p;
            }
            // Plant shared factor on item 1
            if (B >= 2u && lb >= 32u) {
                const uint32_t ld = 17u;
                uint64_t D[17];
                for (uint32_t i = 0u; i < ld; i++) D[i] = rng_next(&rng) % p;
                D[ld - 1u] = 1ull;
                uint64_t *fa = (uint64_t *)xmalloc((size_t)(la - ld + 1u) * 8u);
                uint64_t *fb = (uint64_t *)xmalloc((size_t)(lb - ld + 1u) * 8u);
                for (uint32_t i = 0u; i < la - ld + 1u; i++) fa[i] = rng_next(&rng) % p;
                for (uint32_t i = 0u; i < lb - ld + 1u; i++) fb[i] = rng_next(&rng) % p;
                fa[la - ld] = 1ull;
                fb[lb - ld] = 1ull;
                bm_cpu_poly_mul_mod_u64(pctx, D, ld, fa, la - ld + 1u, pa + la,
                                        1u, NULL, NULL);
                bm_cpu_poly_mul_mod_u64(pctx, D, ld, fb, lb - ld + 1u, pb + lb,
                                        1u, NULL, NULL);
                free(fa);
                free(fb);
            }
            CHECK(bm_cpu_poly_gcd_mod_u64(pctx, pa, la, pb, lb, rg, ru, rv, B,
                                          NULL, NULL) == BM_OK,
                  "hw gcd cpu ref");
            for (int ei = 0; ei < 4; ei++) {
                memset(bg.contents, 0xCC, (size_t)B * lg * 8u);
                memset(bu.contents, 0xCC, (size_t)B * lb * 8u);
                memset(bv.contents, 0xCC, (size_t)B * la * 8u);
                CHECK(bm_gpu_poly_gcd_mod_u64(engs[ei], pctx, mb(ba, 0u), la,
                                              mb(bb, 0u), lb, mb(bg, 0u),
                                              mb(bu, 0u), mb(bv, 0u), B, NULL,
                                              NULL) == BM_OK,
                      "hw gcd %s %ux%u", enames[ei], la, lb);
                CHECK(memcmp(bg.contents, rg, (size_t)B * lg * 8u) == 0 &&
                          memcmp(bu.contents, ru, (size_t)B * lb * 8u) == 0 &&
                          memcmp(bv.contents, rv, (size_t)B * la * 8u) == 0,
                      "hw gcd parity %s %ux%u p=%d", enames[ei], la, lb, pi);
            }
            free(rg);
            free(ru);
            free(rv);
        }

        bm_poly_context_free(pctx);
    }

    // 6. Roots parity across CPU/GPU/AUTO/HETERO + Accelerate $NEWLAPACK cgeev_
    {
        const uint32_t degs[5] = {8u, 32u, 64u, 256u, 512u};
        const uint32_t bs[5] = {16u, 8u, 8u, 4u, 2u};
        uint64_t rng = 0x160B00Bull;
        for (int di = 0; di < 5; di++) {
            const uint32_t d = degs[di], B = bs[di];
            const int real_only = (di % 2 == 0);
            const uint32_t sin = real_only ? (d + 1u) : (2u * (d + 1u));
            id<MTLBuffer> bc = mk_shared(dev, (size_t)B * sin * 4u);
            id<MTLBuffer> br = mk_shared(dev, (size_t)B * 2u * d * 4u);
            float *ref = (float *)xmalloc((size_t)B * 2u * d * 4u);
            float *pc = (float *)bc.contents;
            for (uint32_t bi = 0u; bi < B; bi++) {
                float *p = pc + (size_t)bi * sin;
                if (bi == 0u) {
                    // Roots of unity z^d - 1
                    memset(p, 0, (size_t)sin * 4u);
                    if (real_only) { p[0] = -1.0f; p[d] = 1.0f; }
                    else { p[0] = -1.0f; p[2u * d] = 1.0f; }
                } else {
                    float scale = (bi == 1u) ? 1e-30f : ((bi == 2u) ? 1e30f : 1.0f);
                    for (uint32_t k = 0u; k < sin; k++) {
                        float v = ((float)(rng_next(&rng) & 0xFFFFu) / 32768.0f - 1.0f);
                        p[k] = v * scale;
                    }
                    if (real_only) p[d] = 1.5f * scale;
                    else { p[2u * d] = 1.5f * scale; p[2u * d + 1u] = -0.25f * scale; }
                }
            }
            bm_poly_params prm = {0u, real_only ? BM_POLY_FLAG_REAL_COEFFS : 0u,
                                  256u, 1e-6f};
            CHECK(bm_cpu_poly_roots_f32(pc, d, B, ref, &prm, NULL) == BM_OK,
                  "hw roots cpu d=%u", d);
            for (int ei = 0; ei < 4; ei++) {
                memset(br.contents, 0xCC, (size_t)B * 2u * d * 4u);
                CHECK(bm_gpu_poly_roots_f32(engs[ei], mb(bc, 0u), d, B,
                                            mb(br, 0u), &prm, NULL) == BM_OK,
                      "hw roots %s d=%u", enames[ei], d);
                double worst = 0.0;
                for (uint32_t bi = 0u; bi < B; bi++) {
                    double dist = root_set_max_dist(
                        (const float *)br.contents + (size_t)bi * 2u * d,
                        ref + (size_t)bi * 2u * d, d);
                    if (dist > worst) worst = dist;
                }
                CHECK(worst < 2e-4, "hw roots parity %s d=%u worst=%.3e",
                      enames[ei], d, worst);
            }
            // Cross-check against Accelerate $NEWLAPACK cgeev_ for d <= 64
            if (d <= 64u) {
                float *lap_r = (float *)xmalloc((size_t)2u * d * 4u);
                CHECK(apple_companion_roots_f32(pc + (size_t)3u * sin, d,
                                                real_only, lap_r),
                      "cgeev_ d=%u", d);
                double dist = root_set_max_dist(
                    (const float *)br.contents + (size_t)3u * 2u * d, lap_r, d);
                CHECK(dist < 1e-4, "cgeev_ parity d=%u dist=%.3e", d, dist);
                free(lap_r);
            }
            free(ref);
        }

        // GPU/HETERO NONFINITE > RANGE priority check
        id<MTLBuffer> bc = mk_shared(dev, 8u * 4u);
        id<MTLBuffer> br = mk_shared(dev, 12u * 4u);
        float *pc = (float *)bc.contents;
        pc[0] = 1.0f; pc[1] = 2.0f; pc[2] = 3.0f; pc[3] = 0.0f;
        pc[4] = 1.0f; pc[5] = NAN;  pc[6] = 3.0f; pc[7] = 1.0f;
        bm_poly_params prm = {0u, BM_POLY_FLAG_REAL_COEFFS, 64u, 1e-6f};
        for (int ei = 0; ei < 4; ei++) {
            CHECK(bm_gpu_poly_roots_f32(engs[ei], mb(bc, 0u), 3u, 2u, mb(br, 0u),
                                        &prm, NULL) == BM_ERR_NONFINITE,
                  "hw roots NONFINITE>RANGE %s", enames[ei]);
        }
        pc[5] = 2.0f;
        for (int ei = 0; ei < 4; ei++) {
            CHECK(bm_gpu_poly_roots_f32(engs[ei], mb(bc, 0u), 3u, 2u, mb(br, 0u),
                                        &prm, NULL) == BM_ERR_RANGE,
                  "hw roots RANGE %s", enames[ei]);
        }
    }

    bm_gpu_poly_free(g_cpu);
    bm_gpu_poly_free(g_gpu);
    bm_gpu_poly_free(g_auto);
    bm_gpu_poly_free(g_het);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_poly_context *pctx = NULL;
    REQUIRE(bm_poly_context_create(998244353ull, 4096u, &pctx, NULL, 0u) ==
                BM_OK,
            "priv pctx");
    bm_gpu_poly *engs[4] = {NULL};
    bm_poly_mode modes[4] = {BM_POLY_CPU, BM_POLY_HETERO, BM_POLY_GPU,
                             BM_POLY_AUTO};
    for (int i = 0; i < 4; i++) {
        REQUIRE(bm_gpu_poly_create((__bridge void *)dev, (__bridge void *)q,
                                   modes[i], &engs[i], NULL, 0u) == BM_OK,
                "priv create %d", i);
    }

    const uint32_t N = 64u;
    uint64_t ha[64], hb[64], hx[64], hy[64], ref[128], ref2[64], out[128];
    for (uint32_t i = 0u; i < N; i++) {
        ha[i] = (i * 13ull + 5ull) % 998244353ull;
        hb[i] = (i * 7ull + 3ull) % 998244353ull;
        hx[i] = (100ull + i * 19ull) % 998244353ull;
        hy[i] = (i * 23ull + 11ull) % 998244353ull;
    }
    ha[0] = 5ull;
    hb[N - 1u] = 9ull;

    id<MTLBuffer> sa = mk_shared(dev, N * 8u); memcpy(sa.contents, ha, N * 8u);
    id<MTLBuffer> sb = mk_shared(dev, N * 8u); memcpy(sb.contents, hb, N * 8u);
    id<MTLBuffer> sx = mk_shared(dev, N * 8u); memcpy(sx.contents, hx, N * 8u);
    id<MTLBuffer> sy = mk_shared(dev, N * 8u); memcpy(sy.contents, hy, N * 8u);
    id<MTLBuffer> so = mk_shared(dev, 2u * N * 8u);
    id<MTLBuffer> so2 = mk_shared(dev, N * 8u);
    id<MTLBuffer> so3 = mk_shared(dev, N * 8u);

    id<MTLBuffer> pa = mk_private(dev, q, ha, N * 8u);
    id<MTLBuffer> pb = mk_private(dev, q, hb, N * 8u);
    id<MTLBuffer> px = mk_private(dev, q, hx, N * 8u);
    id<MTLBuffer> py = mk_private(dev, q, hy, N * 8u);
    id<MTLBuffer> po = mk_private(dev, q, NULL, 2u * N * 8u);
    id<MTLBuffer> po2 = mk_private(dev, q, NULL, N * 8u);
    id<MTLBuffer> po3 = mk_private(dev, q, NULL, N * 8u);

    // 1A. Mul: test each of 3 slots private
    bm_cpu_poly_mul_mod_u64(pctx, ha, N, hb, N, ref, 1u, NULL, NULL);
    for (int slot = 0; slot < 3; slot++) {
        bm_poly_buf A = mb(slot == 0 ? pa : sa, 0u);
        bm_poly_buf B = mb(slot == 1 ? pb : sb, 0u);
        bm_poly_buf O = mb(slot == 2 ? po : so, 0u);
        CHECK(bm_gpu_poly_mul_mod_u64(engs[0], pctx, A, N, B, N, O, 1u, NULL, NULL) == BM_ERR_ARG, "priv mul CPU s%d", slot);
        CHECK(bm_gpu_poly_mul_mod_u64(engs[1], pctx, A, N, B, N, O, 1u, NULL, NULL) == BM_ERR_ARG, "priv mul HET s%d", slot);
        for (int m = 2; m < 4; m++) {
            CHECK(bm_gpu_poly_mul_mod_u64(engs[m], pctx, A, N, B, N, O, 1u, NULL, NULL) == BM_OK, "priv mul ok m%d s%d", m, slot);
            if (slot == 2) read_private(dev, q, po, out, (2u * N - 1u) * 8u);
            else memcpy(out, so.contents, (2u * N - 1u) * 8u);
            CHECK(memcmp(out, ref, (2u * N - 1u) * 8u) == 0, "priv mul eq m%d s%d", m, slot);
        }
    }

    // 1B. Inv: 2 slots
    bm_cpu_poly_inv_mod_u64(pctx, ha, N, N, ref, 1u, NULL, NULL);
    for (int slot = 0; slot < 2; slot++) {
        bm_poly_buf A = mb(slot == 0 ? pa : sa, 0u);
        bm_poly_buf O = mb(slot == 1 ? po : so, 0u);
        CHECK(bm_gpu_poly_inv_mod_u64(engs[0], pctx, A, N, N, O, 1u, NULL, NULL) == BM_ERR_ARG, "priv inv CPU s%d", slot);
        CHECK(bm_gpu_poly_inv_mod_u64(engs[1], pctx, A, N, N, O, 1u, NULL, NULL) == BM_ERR_ARG, "priv inv HET s%d", slot);
        for (int m = 2; m < 4; m++) {
            CHECK(bm_gpu_poly_inv_mod_u64(engs[m], pctx, A, N, N, O, 1u, NULL, NULL) == BM_OK, "priv inv ok m%d s%d", m, slot);
            if (slot == 1) read_private(dev, q, po, out, N * 8u);
            else memcpy(out, so.contents, N * 8u);
            CHECK(memcmp(out, ref, N * 8u) == 0, "priv inv eq m%d s%d", m, slot);
        }
    }

    // 2. DivRem: 4 slots
    bm_cpu_poly_divrem_mod_u64(pctx, ha, N, hb, 32u, ref, ref2, 1u, NULL, NULL);
    for (int slot = 0; slot < 4; slot++) {
        bm_poly_buf A = mb(slot == 0 ? pa : sa, 0u);
        bm_poly_buf B = mb(slot == 1 ? pb : sb, 0u);
        bm_poly_buf Q = mb(slot == 2 ? po : so, 0u);
        bm_poly_buf R = mb(slot == 3 ? po2 : so2, 0u);
        CHECK(bm_gpu_poly_divrem_mod_u64(engs[0], pctx, A, N, B, 32u, Q, R, 1u, NULL, NULL) == BM_ERR_ARG, "priv div CPU s%d", slot);
        CHECK(bm_gpu_poly_divrem_mod_u64(engs[1], pctx, A, N, B, 32u, Q, R, 1u, NULL, NULL) == BM_ERR_ARG, "priv div HET s%d", slot);
        for (int m = 2; m < 4; m++) {
            CHECK(bm_gpu_poly_divrem_mod_u64(engs[m], pctx, A, N, B, 32u, Q, R, 1u, NULL, NULL) == BM_OK, "priv div ok m%d s%d", m, slot);
            if (slot == 2) read_private(dev, q, po, out, N * 8u);
            else memcpy(out, so.contents, N * 8u);
            CHECK(memcmp(out, ref, N * 8u) == 0, "priv div q eq m%d s%d", m, slot);
        }
    }

    // 3. Eval: 3 slots
    bm_cpu_poly_eval_mod_u64(pctx, ha, N, hx, N, ref, 1u, NULL, NULL);
    for (int slot = 0; slot < 3; slot++) {
        bm_poly_buf P = mb(slot == 0 ? pa : sa, 0u);
        bm_poly_buf X = mb(slot == 1 ? px : sx, 0u);
        bm_poly_buf O = mb(slot == 2 ? po : so, 0u);
        CHECK(bm_gpu_poly_eval_mod_u64(engs[0], pctx, P, N, X, N, O, 1u, NULL, NULL) == BM_ERR_ARG, "priv eval CPU s%d", slot);
        CHECK(bm_gpu_poly_eval_mod_u64(engs[1], pctx, P, N, X, N, O, 1u, NULL, NULL) == BM_ERR_ARG, "priv eval HET s%d", slot);
        for (int m = 2; m < 4; m++) {
            CHECK(bm_gpu_poly_eval_mod_u64(engs[m], pctx, P, N, X, N, O, 1u, NULL, NULL) == BM_OK, "priv eval ok m%d s%d", m, slot);
            if (slot == 2) read_private(dev, q, po, out, N * 8u);
            else memcpy(out, so.contents, N * 8u);
            CHECK(memcmp(out, ref, N * 8u) == 0, "priv eval eq m%d s%d", m, slot);
        }
    }

    // 4. Interp: 3 slots
    bm_cpu_poly_interp_mod_u64(pctx, hx, hy, N, ref, 1u, NULL, NULL);
    for (int slot = 0; slot < 3; slot++) {
        bm_poly_buf X = mb(slot == 0 ? px : sx, 0u);
        bm_poly_buf Y = mb(slot == 1 ? py : sy, 0u);
        bm_poly_buf O = mb(slot == 2 ? po : so, 0u);
        CHECK(bm_gpu_poly_interp_mod_u64(engs[0], pctx, X, Y, N, O, 1u, NULL, NULL) == BM_ERR_ARG, "priv interp CPU s%d", slot);
        CHECK(bm_gpu_poly_interp_mod_u64(engs[1], pctx, X, Y, N, O, 1u, NULL, NULL) == BM_ERR_ARG, "priv interp HET s%d", slot);
        for (int m = 2; m < 4; m++) {
            CHECK(bm_gpu_poly_interp_mod_u64(engs[m], pctx, X, Y, N, O, 1u, NULL, NULL) == BM_OK, "priv interp ok m%d s%d", m, slot);
            if (slot == 2) read_private(dev, q, po, out, N * 8u);
            else memcpy(out, so.contents, N * 8u);
            CHECK(memcmp(out, ref, N * 8u) == 0, "priv interp eq m%d s%d", m, slot);
        }
    }

    // 5. GCD: 5 slots (a, b, g, u, v)
    bm_cpu_poly_gcd_mod_u64(pctx, ha, N, hb, N, ref, ref2, NULL, 1u, NULL, NULL);
    for (int slot = 0; slot < 5; slot++) {
        bm_poly_buf A = mb(slot == 0 ? pa : sa, 0u);
        bm_poly_buf B = mb(slot == 1 ? pb : sb, 0u);
        bm_poly_buf G = mb(slot == 2 ? po : so, 0u);
        bm_poly_buf U = mb(slot == 3 ? po2 : so2, 0u);
        bm_poly_buf V = mb(slot == 4 ? po3 : so3, 0u);
        CHECK(bm_gpu_poly_gcd_mod_u64(engs[0], pctx, A, N, B, N, G, U, V, 1u, NULL, NULL) == BM_ERR_ARG, "priv gcd CPU s%d", slot);
        CHECK(bm_gpu_poly_gcd_mod_u64(engs[1], pctx, A, N, B, N, G, U, V, 1u, NULL, NULL) == BM_ERR_ARG, "priv gcd HET s%d", slot);
        for (int m = 2; m < 4; m++) {
            CHECK(bm_gpu_poly_gcd_mod_u64(engs[m], pctx, A, N, B, N, G, U, V, 1u, NULL, NULL) == BM_OK, "priv gcd ok m%d s%d", m, slot);
            if (slot == 2) read_private(dev, q, po, out, N * 8u);
            else memcpy(out, so.contents, N * 8u);
            CHECK(memcmp(out, ref, N * 8u) == 0, "priv gcd eq m%d s%d", m, slot);
        }
    }

    // 6. Roots: 2 slots
    float hc[9] = {-1.0f, 0, 0, 0, 0, 0, 0, 0, 1.0f};
    float rref[16], rout[16];
    bm_poly_params rprm = {0u, BM_POLY_FLAG_REAL_COEFFS, 128u, 1e-6f};
    bm_cpu_poly_roots_f32(hc, 8u, 1u, rref, &rprm, NULL);
    id<MTLBuffer> sc = mk_shared(dev, sizeof hc); memcpy(sc.contents, hc, sizeof hc);
    id<MTLBuffer> pc = mk_private(dev, q, hc, sizeof hc);
    id<MTLBuffer> sr = mk_shared(dev, sizeof rout);
    id<MTLBuffer> pr = mk_private(dev, q, NULL, sizeof rout);
    for (int slot = 0; slot < 2; slot++) {
        bm_poly_buf C = mb(slot == 0 ? pc : sc, 0u);
        bm_poly_buf R = mb(slot == 1 ? pr : sr, 0u);
        CHECK(bm_gpu_poly_roots_f32(engs[0], C, 8u, 1u, R, &rprm, NULL) == BM_ERR_ARG, "priv roots CPU s%d", slot);
        CHECK(bm_gpu_poly_roots_f32(engs[1], C, 8u, 1u, R, &rprm, NULL) == BM_ERR_ARG, "priv roots HET s%d", slot);
        for (int m = 2; m < 4; m++) {
            CHECK(bm_gpu_poly_roots_f32(engs[m], C, 8u, 1u, R, &rprm, NULL) == BM_OK, "priv roots ok m%d s%d", m, slot);
            if (slot == 1) read_private(dev, q, pr, rout, sizeof rout);
            else memcpy(rout, sr.contents, sizeof rout);
            CHECK(root_set_max_dist(rout, rref, 8u) < 1e-5, "priv roots eq m%d s%d", m, slot);
        }
    }

    for (int i = 0; i < 4; i++) bm_gpu_poly_free(engs[i]);
    bm_poly_context_free(pctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_poly_context *pctx = NULL;
    bm_gpu_poly *het = NULL;
    REQUIRE(bm_poly_context_create(998244353ull, 8192u, &pctx, NULL, 0u) ==
                BM_OK,
            "het pctx");
    REQUIRE(bm_gpu_poly_create((__bridge void *)dev, (__bridge void *)q,
                               BM_POLY_HETERO, &het, NULL, 0u) == BM_OK,
            "het create");

    // set_split validation
    CHECK(bm_gpu_poly_set_split(NULL, 0.5f) == BM_ERR_ARG, "split null");
    CHECK(bm_gpu_poly_set_split(het, NAN) == BM_ERR_NONFINITE, "split nan");
    CHECK(bm_gpu_poly_set_split(het, -0.1f) == BM_ERR_RANGE, "split <0");
    CHECK(bm_gpu_poly_set_split(het, 1.0f) == BM_ERR_RANGE, "split >=1");

    const uint32_t B = 64u, la = 128u, lb = 128u, lo = la + lb - 1u;
    uint64_t rng = 0x160C00Cull;
    id<MTLBuffer> ba = mk_shared(dev, (size_t)B * la * 8u);
    id<MTLBuffer> bb = mk_shared(dev, (size_t)B * lb * 8u);
    id<MTLBuffer> bo = mk_shared(dev, (size_t)B * lo * 8u);
    id<MTLBuffer> bu = mk_shared(dev, (size_t)B * lb * 8u);
    id<MTLBuffer> bv = mk_shared(dev, (size_t)B * la * 8u);
    uint64_t *pa = (uint64_t *)ba.contents, *pb = (uint64_t *)bb.contents;
    for (size_t i = 0u; i < (size_t)B * la; i++) pa[i] = rng_next(&rng) % 998244353ull;
    for (size_t i = 0u; i < (size_t)B * lb; i++) pb[i] = rng_next(&rng) % 998244353ull;
    uint64_t *ref_mul = (uint64_t *)xmalloc((size_t)B * lo * 8u);
    uint64_t *ref_g = (uint64_t *)xmalloc((size_t)B * la * 8u);
    uint64_t *ref_u = (uint64_t *)xmalloc((size_t)B * lb * 8u);
    uint64_t *ref_v = (uint64_t *)xmalloc((size_t)B * la * 8u);
    bm_cpu_poly_mul_mod_u64(pctx, pa, la, pb, lb, ref_mul, B, NULL, NULL);
    bm_cpu_poly_gcd_mod_u64(pctx, pa, la, pb, lb, ref_g, ref_u, ref_v, B, NULL,
                            NULL);

    // Extreme fixed splits 0.01, 0.50, 0.99 on odd row size (lo = 255 -> 2040B,
    // step = 16 items for 128B alignment) and 3-output GCD
    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_poly_set_split(het, splits[si]) == BM_OK, "set_split");
        bm_poly_info info;
        memset(bo.contents, 0xCC, (size_t)B * lo * 8u);
        CHECK(bm_gpu_poly_mul_mod_u64(het, pctx, mb(ba, 0u), la, mb(bb, 0u), lb,
                                      mb(bo, 0u), B, NULL, &info) == BM_OK,
              "het mul split %.2f", splits[si]);
        CHECK(info.gpu_items > 0u && info.cpu_items > 0u &&
                  info.gpu_items + info.cpu_items == B,
              "het mul split active g=%u c=%u", info.gpu_items, info.cpu_items);
        CHECK(((size_t)info.gpu_items * lo * 8u) % 128u == 0u,
              "het mul 128B cache-line disjoint");
        CHECK(memcmp(bo.contents, ref_mul, (size_t)B * lo * 8u) == 0,
              "het mul split parity %.2f", splits[si]);

        memset(bo.contents, 0xCC, (size_t)B * la * 8u);
        memset(bu.contents, 0xCC, (size_t)B * lb * 8u);
        memset(bv.contents, 0xCC, (size_t)B * la * 8u);
        CHECK(bm_gpu_poly_gcd_mod_u64(het, pctx, mb(ba, 0u), la, mb(bb, 0u), lb,
                                      mb(bo, 0u), mb(bu, 0u), mb(bv, 0u), B,
                                      NULL, &info) == BM_OK,
              "het gcd split %.2f", splits[si]);
        CHECK(info.gpu_items > 0u && info.cpu_items > 0u, "het gcd active");
        CHECK(memcmp(bo.contents, ref_g, (size_t)B * la * 8u) == 0 &&
                  memcmp(bu.contents, ref_u, (size_t)B * lb * 8u) == 0 &&
                  memcmp(bv.contents, ref_v, (size_t)B * la * 8u) == 0,
              "het gcd split parity %.2f", splits[si]);
    }

    // Restore adaptive split & run true 66 consecutive calls with info == NULL
    // (covers 8 cal calls -> steady MTLSharedEvent spin -> call-64 recalibration)
    CHECK(bm_gpu_poly_set_split(het, 0.0f) == BM_OK, "restore adaptive split");
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_poly_mul_mod_u64(het, pctx, mb(ba, 0u), la, mb(bb, 0u), lb,
                                      mb(bo, 0u), B, NULL, NULL) == BM_OK,
              "het 66-call mul %d", call);
    }
    CHECK(memcmp(bo.contents, ref_mul, (size_t)B * lo * 8u) == 0,
          "het 66-call parity");

    // Batch == 1 clean fallback (no aligned split exists)
    CHECK(bm_gpu_poly_mul_mod_u64(het, pctx, mb(ba, 0u), la, mb(bb, 0u), lb,
                                  mb(bo, 0u), 1u, NULL, NULL) == BM_OK,
          "het batch=1");
    CHECK(memcmp(bo.contents, ref_mul, (size_t)lo * 8u) == 0,
          "het batch=1 parity");

    free(ref_mul);
    free(ref_g);
    free(ref_u);
    free(ref_v);
    bm_gpu_poly_free(het);
    bm_poly_context_free(pctx);
}

static int check_canary(const uint8_t *buf, size_t off, size_t len, size_t total)
{
    for (size_t i = 0u; i < off; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    for (size_t i = off + len; i < total; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_encode_single_cb(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_poly_context *pctx = NULL;
    bm_gpu_poly *gpu = NULL;
    REQUIRE(bm_poly_context_create(998244353ull, 4096u, &pctx, NULL, 0u) ==
                BM_OK,
            "enc pctx");
    REQUIRE(bm_gpu_poly_create((__bridge void *)dev, (__bridge void *)q,
                               BM_POLY_GPU, &gpu, NULL, 0u) == BM_OK,
            "enc gpu");

    const size_t off4 = 4u;
    const size_t pad = 64u;
    const uint32_t N = 64u, B = 4u;
    const uint64_t p = 998244353ull;
    uint64_t rng = 0x160E00Eull;

    // Prepare inputs at off4 = 4u inside 0xA5-filled buffers
    id<MTLBuffer> ba = mk_shared(dev, (size_t)B * N * 8u + pad);
    id<MTLBuffer> bb = mk_shared(dev, (size_t)B * N * 8u + pad);
    id<MTLBuffer> bx = mk_shared(dev, (size_t)B * N * 8u + pad);
    id<MTLBuffer> by = mk_shared(dev, (size_t)B * N * 8u + pad);
    id<MTLBuffer> brc = mk_shared(dev, (size_t)B * 9u * 4u + pad);
    memset(ba.contents, 0xA5, ba.length);
    memset(bb.contents, 0xA5, bb.length);
    memset(bx.contents, 0xA5, bx.length);
    memset(by.contents, 0xA5, by.length);
    memset(brc.contents, 0xA5, brc.length);

    uint64_t *ha = (uint64_t *)xmalloc((size_t)B * N * 8u);
    uint64_t *hb = (uint64_t *)xmalloc((size_t)B * N * 8u);
    uint64_t *hx = (uint64_t *)xmalloc((size_t)B * N * 8u);
    uint64_t *hy = (uint64_t *)xmalloc((size_t)B * N * 8u);
    float hrc[4 * 9];
    for (uint32_t bi = 0u; bi < B; bi++) {
        for (uint32_t i = 0u; i < N; i++) {
            ha[(size_t)bi * N + i] = rng_next(&rng) % p;
            hb[(size_t)bi * N + i] = rng_next(&rng) % p;
            hx[(size_t)bi * N + i] = (17ull + bi * 101ull + i * 73ull) % p;
            hy[(size_t)bi * N + i] = rng_next(&rng) % p;
        }
        ha[(size_t)bi * N] |= 1ull;
        hb[(size_t)bi * N + N - 1u] |= 1ull;
        memset(hrc + bi * 9u, 0, 9u * 4u);
        hrc[bi * 9u + 0u] = -1.0f;
        hrc[bi * 9u + 8u] = 1.0f;
    }
    memcpy((uint8_t *)ba.contents + off4, ha, (size_t)B * N * 8u);
    memcpy((uint8_t *)bb.contents + off4, hb, (size_t)B * N * 8u);
    memcpy((uint8_t *)bx.contents + off4, hx, (size_t)B * N * 8u);
    memcpy((uint8_t *)by.contents + off4, hy, (size_t)B * N * 8u);
    memcpy((uint8_t *)brc.contents + off4, hrc, sizeof hrc);

    // Output & summary buffers (all at off4 = 4u, surrounded by 0xA5 canaries)
    const size_t sz_mul = (size_t)B * (2u * N - 1u) * 8u;
    const size_t sz_n = (size_t)B * N * 8u;
    const size_t sz_r = (size_t)B * 16u * 4u;
    const size_t sz_s = (size_t)BM_POLY_SUMMARY_WORDS * 4u;
    id<MTLBuffer> omul = mk_shared(dev, sz_mul + pad);
    id<MTLBuffer> oinv = mk_shared(dev, sz_n + pad);
    id<MTLBuffer> oq = mk_shared(dev, sz_n + pad);
    id<MTLBuffer> or_b = mk_shared(dev, sz_n + pad);
    id<MTLBuffer> oev = mk_shared(dev, sz_n + pad);
    id<MTLBuffer> oint = mk_shared(dev, sz_n + pad);
    id<MTLBuffer> og = mk_shared(dev, sz_n + pad);
    id<MTLBuffer> ou = mk_shared(dev, sz_n + pad);
    id<MTLBuffer> ov = mk_shared(dev, sz_n + pad);
    id<MTLBuffer> oroot = mk_shared(dev, sz_r + pad);
    id<MTLBuffer> sums[7];
    id<MTLBuffer> all_o[10] = {omul, oinv, oq, or_b, oev, oint, og, ou, ov, oroot};
    for (int i = 0; i < 10; i++) memset(all_o[i].contents, 0xA5, all_o[i].length);
    for (int i = 0; i < 7; i++) {
        sums[i] = mk_shared(dev, sz_s + pad);
        memset(sums[i].contents, 0xA5, sums[i].length);
    }

    // Chain ALL 7 _encode APIs into ONE SINGLE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    void *cbv = (__bridge void *)cb;
    CHECK(bm_gpu_poly_mul_mod_u64_encode(gpu, cbv, pctx, mb(ba, off4), N,
                                         mb(bb, off4), N, mb(omul, off4), B,
                                         mb(sums[0], off4)) == BM_OK,
          "enc mul");
    CHECK(bm_gpu_poly_inv_mod_u64_encode(gpu, cbv, pctx, mb(ba, off4), N, N,
                                         mb(oinv, off4), B,
                                         mb(sums[1], off4)) == BM_OK,
          "enc inv");
    CHECK(bm_gpu_poly_divrem_mod_u64_encode(gpu, cbv, pctx, mb(ba, off4), N,
                                            mb(bb, off4), 32u, mb(oq, off4),
                                            mb(or_b, off4), B,
                                            mb(sums[2], off4)) == BM_OK,
          "enc divrem");
    CHECK(bm_gpu_poly_eval_mod_u64_encode(gpu, cbv, pctx, mb(ba, off4), N,
                                          mb(bx, off4), N, mb(oev, off4), B,
                                          mb(sums[3], off4)) == BM_OK,
          "enc eval");
    CHECK(bm_gpu_poly_interp_mod_u64_encode(gpu, cbv, pctx, mb(bx, off4),
                                            mb(by, off4), N, mb(oint, off4), B,
                                            mb(sums[4], off4)) == BM_OK,
          "enc interp");
    CHECK(bm_gpu_poly_gcd_mod_u64_encode(gpu, cbv, pctx, mb(ba, off4), N,
                                         mb(bb, off4), N, mb(og, off4),
                                         mb(ou, off4), mb(ov, off4), B,
                                         mb(sums[5], off4)) == BM_OK,
          "enc gcd");
    CHECK(bm_gpu_poly_roots_f32_encode(gpu, cbv, mb(brc, off4), 8u, B,
                                       mb(oroot, off4),
                                       BM_POLY_FLAG_REAL_COEFFS, 128u, 1e-6f,
                                       mb(sums[6], off4)) == BM_OK,
          "enc roots");

    // Pre-encoder error atomicity: bad call on same CB leaves CB valid & committable
    CHECK(bm_gpu_poly_mul_mod_u64_encode(gpu, cbv, pctx, mb(ba, 2u), N,
                                         mb(bb, off4), N, mb(omul, off4), B,
                                         mb(sums[0], off4)) == BM_ERR_ARG,
          "enc misaligned offset rejected before encoder");
    CHECK(bm_gpu_poly_roots_f32_encode(gpu, cbv, mb(brc, off4), 8u, B,
                                       mb(oroot, off4), 0u, 128u, NAN,
                                       mb(sums[6], off4)) == BM_ERR_NONFINITE,
          "enc NaN tol rejected before encoder");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    // Verify all outputs bit-exact against CPU & all 0xA5 canaries intact!
    uint64_t *ref_m = (uint64_t *)xmalloc(sz_mul);
    uint64_t *ref_1 = (uint64_t *)xmalloc(sz_n);
    uint64_t *ref_2 = (uint64_t *)xmalloc(sz_n);
    uint64_t *ref_3 = (uint64_t *)xmalloc(sz_n);
    bm_cpu_poly_mul_mod_u64(pctx, ha, N, hb, N, ref_m, B, NULL, NULL);
    CHECK(memcmp((uint8_t *)omul.contents + off4, ref_m, sz_mul) == 0, "enc mul eq");
    CHECK(check_canary((const uint8_t *)omul.contents, off4, sz_mul, omul.length), "enc mul canary");

    bm_cpu_poly_inv_mod_u64(pctx, ha, N, N, ref_1, B, NULL, NULL);
    CHECK(memcmp((uint8_t *)oinv.contents + off4, ref_1, sz_n) == 0, "enc inv eq");
    CHECK(check_canary((const uint8_t *)oinv.contents, off4, sz_n, oinv.length), "enc inv canary");

    bm_cpu_poly_divrem_mod_u64(pctx, ha, N, hb, 32u, ref_1, ref_2, B, NULL, NULL);
    CHECK(memcmp((uint8_t *)oq.contents + off4, ref_1, sz_n) == 0, "enc div q eq");
    CHECK(memcmp((uint8_t *)or_b.contents + off4, ref_2, (size_t)B * 32u * 8u) == 0, "enc div r eq");
    CHECK(check_canary((const uint8_t *)oq.contents, off4, sz_n, oq.length), "enc div q canary");
    CHECK(check_canary((const uint8_t *)or_b.contents, off4, (size_t)B * 32u * 8u, or_b.length), "enc div r canary");

    bm_cpu_poly_eval_mod_u64(pctx, ha, N, hx, N, ref_1, B, NULL, NULL);
    CHECK(memcmp((uint8_t *)oev.contents + off4, ref_1, sz_n) == 0, "enc eval eq");
    CHECK(check_canary((const uint8_t *)oev.contents, off4, sz_n, oev.length), "enc eval canary");

    bm_cpu_poly_interp_mod_u64(pctx, hx, hy, N, ref_1, B, NULL, NULL);
    CHECK(memcmp((uint8_t *)oint.contents + off4, ref_1, sz_n) == 0, "enc interp eq");
    CHECK(check_canary((const uint8_t *)oint.contents, off4, sz_n, oint.length), "enc interp canary");

    bm_cpu_poly_gcd_mod_u64(pctx, ha, N, hb, N, ref_1, ref_2, ref_3, B, NULL, NULL);
    CHECK(memcmp((uint8_t *)og.contents + off4, ref_1, sz_n) == 0, "enc gcd g eq");
    CHECK(memcmp((uint8_t *)ou.contents + off4, ref_2, sz_n) == 0, "enc gcd u eq");
    CHECK(memcmp((uint8_t *)ov.contents + off4, ref_3, sz_n) == 0, "enc gcd v eq");
    CHECK(check_canary((const uint8_t *)og.contents, off4, sz_n, og.length), "enc gcd g canary");
    CHECK(check_canary((const uint8_t *)ou.contents, off4, sz_n, ou.length), "enc gcd u canary");
    CHECK(check_canary((const uint8_t *)ov.contents, off4, sz_n, ov.length), "enc gcd v canary");

    float rref[4 * 16];
    bm_poly_params rprm = {0u, BM_POLY_FLAG_REAL_COEFFS, 128u, 1e-6f};
    bm_cpu_poly_roots_f32(hrc, 8u, B, rref, &rprm, NULL);
    float rout[4 * 16];
    memcpy(rout, (uint8_t *)oroot.contents + off4, sz_r);
    for (uint32_t bi = 0u; bi < B; bi++) {
        CHECK(root_set_max_dist(rout + bi * 16u, rref + bi * 16u, 8u) < 1e-5,
              "enc roots eq b=%u", bi);
    }
    CHECK(check_canary((const uint8_t *)oroot.contents, off4, sz_r, oroot.length), "enc roots canary");

    for (int i = 0; i < 7; i++) {
        uint32_t sw[BM_POLY_SUMMARY_WORDS];
        memcpy(sw, (uint8_t *)sums[i].contents + off4, sz_s);
        CHECK(sw[0] == B && sw[2] == 0u, "enc sum[%d] items=%u code=%u", i,
              sw[0], sw[2]);
        CHECK(check_canary((const uint8_t *)sums[i].contents, off4, sz_s,
                           sums[i].length),
              "enc sum[%d] canary", i);
    }

    // 12 command buffers in flight concurrently on the MTLSharedEvent pool
    id<MTLCommandBuffer> inflight[12];
    id<MTLBuffer> out_if[12];
    for (int k = 0; k < 12; k++) {
        out_if[k] = mk_shared(dev, sz_mul);
        inflight[k] = [q commandBuffer];
        CHECK(bm_gpu_poly_mul_mod_u64_encode(
                  gpu, (__bridge void *)inflight[k], pctx, mb(ba, off4), N,
                  mb(bb, off4), N, mb(out_if[k], 0u), B, (bm_poly_buf){NULL, 0u}) ==
                  BM_OK,
              "inflight enc %d", k);
        [inflight[k] commit];
    }
    for (int k = 0; k < 12; k++) {
        [inflight[k] waitUntilCompleted];
        CHECK(memcmp(out_if[k].contents, ref_m, sz_mul) == 0,
              "inflight eq %d", k);
    }

    free(ha);
    free(hb);
    free(hx);
    free(hy);
    free(ref_m);
    free(ref_1);
    free(ref_2);
    free(ref_3);
    bm_gpu_poly_free(gpu);
    bm_poly_context_free(pctx);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    const bm_poly_context *pctx;
    bm_gpu_poly *gpu;
    bm_gpu_poly *het;
    uint32_t tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *v)
{
    hw_tsan_arg *a = (hw_tsan_arg *)v;
    @autoreleasepool {
        const uint32_t N = 64u, B = 8u;
        const uint64_t p = bm_poly_context_prime(a->pctx);
        uint64_t rng = 0x160F000ull + (uint64_t)a->tid * 7919ull;
        id<MTLBuffer> ba = mk_shared(a->dev, (size_t)B * N * 8u);
        id<MTLBuffer> bb = mk_shared(a->dev, (size_t)B * N * 8u);
        id<MTLBuffer> bo = mk_shared(a->dev, (size_t)B * (2u * N - 1u) * 8u);
        id<MTLBuffer> bu = mk_shared(a->dev, (size_t)B * N * 8u);
        id<MTLBuffer> bv = mk_shared(a->dev, (size_t)B * N * 8u);
        uint64_t *pa = (uint64_t *)ba.contents, *pb = (uint64_t *)bb.contents;
        for (size_t i = 0u; i < (size_t)B * N; i++) {
            pa[i] = rng_next(&rng) % p;
            pb[i] = rng_next(&rng) % p;
        }
        uint64_t *ref = (uint64_t *)xmalloc((size_t)B * (2u * N - 1u) * 8u);
        bm_cpu_poly_mul_mod_u64(a->pctx, pa, N, pb, N, ref, B, NULL, NULL);
        for (int it = 0; it < 6; it++) {
            bm_gpu_poly *eng = (it & 1) ? a->het : a->gpu;
            if (bm_gpu_poly_mul_mod_u64(eng, a->pctx, mb(ba, 0u), N, mb(bb, 0u),
                                        N, mb(bo, 0u), B, NULL, NULL) != BM_OK) {
                a->fails++;
            } else if (memcmp(bo.contents, ref, (size_t)B * (2u * N - 1u) * 8u) != 0) {
                a->fails++;
            }
            if (bm_gpu_poly_gcd_mod_u64(eng, a->pctx, mb(ba, 0u), N, mb(bb, 0u),
                                        N, mb(bo, 0u), mb(bu, 0u), mb(bv, 0u),
                                        B, NULL, NULL) != BM_OK) {
                a->fails++;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_poly_mul_mod_u64_encode(
                    a->gpu, (__bridge void *)cb, a->pctx, mb(ba, 0u), N,
                    mb(bb, 0u), N, mb(bo, 0u), B, (bm_poly_buf){NULL, 0u}) !=
                BM_OK) {
                a->fails++;
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
        free(ref);
    }
    return NULL;
}

static void test_hw_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_poly_context *pctx = NULL;
    bm_gpu_poly *gpu = NULL, *het = NULL;
    REQUIRE(bm_poly_context_create(998244353ull, 4096u, &pctx, NULL, 0u) ==
                BM_OK,
            "hw tsan pctx");
    REQUIRE(bm_gpu_poly_create((__bridge void *)dev, (__bridge void *)q,
                               BM_POLY_GPU, &gpu, NULL, 0u) == BM_OK,
            "hw tsan gpu");
    REQUIRE(bm_gpu_poly_create((__bridge void *)dev, (__bridge void *)q,
                               BM_POLY_HETERO, &het, NULL, 0u) == BM_OK,
            "hw tsan het");
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].pctx = pctx;
        args[i].gpu = gpu;
        args[i].het = het;
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "hw tsan thread %u fails=%d", i,
              args[i].fails);
    }
    bm_gpu_poly_free(gpu);
    bm_gpu_poly_free(het);
    bm_poly_context_free(pctx);
}

static void test_cpu_hardening(void)
{
    // 1. Small max_ntt_len GCD (len=400 with max_ntt_len=512 falls back cleanly
    //    to division-free Euclid instead of rejecting) and small divrem (len=40
    //    with max_ntt_len=64).
    bm_poly_context *p512 = NULL, *p64 = NULL;
    REQUIRE(bm_poly_context_create(998244353ull, 512u, &p512, NULL, 0u) ==
                BM_OK,
            "hardening p512");
    REQUIRE(bm_poly_context_create(998244353ull, 64u, &p64, NULL, 0u) == BM_OK,
            "hardening p64");
    const uint64_t p = 998244353ull;
    uint64_t rng = 0x160DEAD1ull;
    uint64_t a[400], b[400], g[400], u[400], v[400];
    for (uint32_t i = 0u; i < 400u; i++) {
        a[i] = rng_next(&rng) % p;
        b[i] = rng_next(&rng) % p;
    }
    a[399] |= 1ull;
    b[399] |= 1ull;
    CHECK(bm_cpu_poly_gcd_mod_u64(p512, a, 400u, b, 400u, g, u, v, 1u, NULL,
                                  NULL) == BM_OK,
          "cpu gcd len=400 max_ntt=512");
    // Verify Bezout identity U*A + V*B == G at random point x
    const uint64_t x = 1234567ull;
    uint64_t ea = ref_horner(a, 400u, x, p);
    uint64_t eb = ref_horner(b, 400u, x, p);
    uint64_t eg = ref_horner(g, 400u, x, p);
    uint64_t eu = ref_horner(u, 400u, x, p);
    uint64_t ev = ref_horner(v, 400u, x, p);
    CHECK(ref_add(ref_mul(eu, ea, p), ref_mul(ev, eb, p), p) == eg,
          "cpu gcd small max_ntt Bezout");

    uint64_t q40[40], r40[40];
    CHECK(bm_cpu_poly_divrem_mod_u64(p64, a, 40u, b, 40u, q40, r40, 1u, NULL,
                                     NULL) == BM_OK,
          "cpu divrem len=40 max_ntt=64");
    bm_poly_context_free(p512);
    bm_poly_context_free(p64);

    // 2. Wide coefficient-ratio roots: 1e-20*x^2 - 1e20 = 0 (roots +-1e20),
    //    1e20*x^2 - 1e-20 = 0 (roots +-1e-20), and overflow 1e-35*x + 1e35 = 0
    bm_poly_params rprm = {0u, BM_POLY_FLAG_REAL_COEFFS, 256u, 1e-6f};
    float c_hi[3] = {-1e20f, 0.0f, 1e-20f};
    float r_hi[4] = {0};
    CHECK(bm_cpu_poly_roots_f32(c_hi, 2u, 1u, r_hi, &rprm, NULL) == BM_OK,
          "cpu roots 1e-20*x^2 - 1e20");
    CHECK(fabsf(r_hi[0] + 1e20f) < 1e15f && fabsf(r_hi[1]) < 1e14f &&
              fabsf(r_hi[2] - 1e20f) < 1e15f && fabsf(r_hi[3]) < 1e14f,
          "cpu roots +-1e20 got (%.3e,%.3e) (%.3e,%.3e)", r_hi[0], r_hi[1],
          r_hi[2], r_hi[3]);

    float c_lo[3] = {-1e-20f, 0.0f, 1e20f};
    float r_lo[4] = {0};
    CHECK(bm_cpu_poly_roots_f32(c_lo, 2u, 1u, r_lo, &rprm, NULL) == BM_OK,
          "cpu roots 1e20*x^2 - 1e-20");
    CHECK(fabsf(r_lo[0] + 1e-20f) < 1e-25f && fabsf(r_lo[2] - 1e-20f) < 1e-25f,
          "cpu roots +-1e-20 got %.3e %.3e", r_lo[0], r_lo[2]);

    float c_ov1[2] = {1e35f, 1e-35f};
    float r_ov1[2] = {0};
    CHECK(bm_cpu_poly_roots_f32(c_ov1, 1u, 1u, r_ov1, &rprm, NULL) ==
              BM_ERR_NONFINITE,
          "cpu roots 1e-35*x + 1e35 overflow -> NONFINITE");

    float c_ov34[35];
    memset(c_ov34, 0, sizeof c_ov34);
    c_ov34[32] = 1e35f;
    c_ov34[33] = 1e35f;
    c_ov34[34] = 1e-35f;
    float r_ov34[68];
    CHECK(bm_cpu_poly_roots_f32(c_ov34, 34u, 1u, r_ov34, &rprm, NULL) ==
              BM_ERR_NONFINITE,
          "cpu roots deg=34 extreme overflow -> NONFINITE");
}

static void test_hw_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_poly *engs[4] = {NULL};
    bm_poly_mode modes[4] = {BM_POLY_CPU, BM_POLY_GPU, BM_POLY_AUTO,
                             BM_POLY_HETERO};
    const char *names[4] = {"CPU", "GPU", "AUTO", "HETERO"};
    for (int i = 0; i < 4; i++) {
        REQUIRE(bm_gpu_poly_create((__bridge void *)dev, (__bridge void *)q,
                                   modes[i], &engs[i], NULL, 0u) == BM_OK,
                "hw hardening create %s", names[i]);
    }

    // 1. Wide coefficient-ratio roots across BOTH sg32 (deg <= 32) and TG-SRAM
    //    (deg > 32) kernels across all 4 modes
    bm_poly_params rprm = {0u, BM_POLY_FLAG_REAL_COEFFS, 256u, 1e-6f};
    {
        // sg32: 1e-20*x^2 - 1e20 -> +-1e20
        id<MTLBuffer> bc = mk_shared(dev, 3u * sizeof(float));
        id<MTLBuffer> br = mk_shared(dev, 4u * sizeof(float));
        float *pc = (float *)bc.contents;
        pc[0] = -1e20f; pc[1] = 0.0f; pc[2] = 1e-20f;
        for (int i = 0; i < 4; i++) {
            memset(br.contents, 0xCC, 4u * sizeof(float));
            CHECK(bm_gpu_poly_roots_f32(engs[i], mb(bc, 0u), 2u, 1u, mb(br, 0u),
                                        &rprm, NULL) == BM_OK,
                  "hw roots +-1e20 sg32 %s", names[i]);
            const float *r = (const float *)br.contents;
            CHECK(fabsf(r[0] + 1e20f) < 1e15f && fabsf(r[1]) < 1e14f &&
                      fabsf(r[2] - 1e20f) < 1e15f && fabsf(r[3]) < 1e14f,
                  "hw roots +-1e20 sg32 %s got (%.3e,%.3e) (%.3e,%.3e)",
                  names[i], r[0], r[1], r[2], r[3]);
        }

        // sg32: 1e20*x^2 - 1e-20 -> +-1e-20
        pc[0] = -1e-20f; pc[1] = 0.0f; pc[2] = 1e20f;
        for (int i = 0; i < 4; i++) {
            memset(br.contents, 0xCC, 4u * sizeof(float));
            CHECK(bm_gpu_poly_roots_f32(engs[i], mb(bc, 0u), 2u, 1u, mb(br, 0u),
                                        &rprm, NULL) == BM_OK,
                  "hw roots +-1e-20 sg32 %s", names[i]);
            const float *r = (const float *)br.contents;
            CHECK(fabsf(r[0] + 1e-20f) < 1e-25f &&
                      fabsf(r[2] - 1e-20f) < 1e-25f,
                  "hw roots +-1e-20 sg32 %s got %.3e %.3e", names[i], r[0],
                  r[2]);
        }

        // sg32: 1e-35*x + 1e35 -> BM_ERR_NONFINITE (true root -1e70 overflows)
        pc[0] = 1e35f; pc[1] = 1e-35f;
        for (int i = 0; i < 4; i++) {
            CHECK(bm_gpu_poly_roots_f32(engs[i], mb(bc, 0u), 1u, 1u, mb(br, 0u),
                                        &rprm, NULL) == BM_ERR_NONFINITE,
                  "hw roots 1e-35*x+1e35 sg32 %s", names[i]);
        }

        // TG-SRAM (deg = 34): 1e-20*x^34 - 1e20*x^32 = 0 (32 zeros + +-1e20)
        id<MTLBuffer> bc34 = mk_shared(dev, 35u * sizeof(float));
        id<MTLBuffer> br34 = mk_shared(dev, 68u * sizeof(float));
        float *pc34 = (float *)bc34.contents;
        memset(pc34, 0, 35u * sizeof(float));
        pc34[32] = -1e20f; pc34[34] = 1e-20f;
        for (int i = 0; i < 4; i++) {
            memset(br34.contents, 0xCC, 68u * sizeof(float));
            CHECK(bm_gpu_poly_roots_f32(engs[i], mb(bc34, 0u), 34u, 1u,
                                        mb(br34, 0u), &rprm, NULL) == BM_OK,
                  "hw roots deg=34 +-1e20 %s", names[i]);
            const float *r = (const float *)br34.contents;
            CHECK(fabsf(r[0] + 1e20f) < 1e15f &&
                      fabsf(r[66] - 1e20f) < 1e15f && r[2] == 0.0f &&
                      r[64] == 0.0f,
                  "hw roots deg=34 +-1e20 %s got [0]=%.3e [33]=%.3e", names[i],
                  r[0], r[66]);
        }

        // TG-SRAM (deg = 34): 1e-35*x^34 + 1e35*x^33 + 1e35*x^32 -> NONFINITE
        memset(pc34, 0, 35u * sizeof(float));
        pc34[32] = 1e35f; pc34[33] = 1e35f; pc34[34] = 1e-35f;
        for (int i = 0; i < 4; i++) {
            CHECK(bm_gpu_poly_roots_f32(engs[i], mb(bc34, 0u), 34u, 1u,
                                        mb(br34, 0u), &rprm, NULL) ==
                      BM_ERR_NONFINITE,
                  "hw roots deg=34 extreme overflow %s", names[i]);
        }
    }

    // 2. Small max_ntt_len GCD parity across ALL 4 modes (len=400, max_ntt=512)
    //    and CPU divrem parity (len=40, max_ntt=64)
    {
        bm_poly_context *p512 = NULL, *p64 = NULL;
        REQUIRE(bm_poly_context_create(998244353ull, 512u, &p512, NULL, 0u) ==
                    BM_OK,
                "hw hardening p512");
        REQUIRE(bm_poly_context_create(998244353ull, 64u, &p64, NULL, 0u) ==
                    BM_OK,
                "hw hardening p64");
        const uint64_t p = 998244353ull;
        const uint32_t N = 400u, B = 4u;
        id<MTLBuffer> ba = mk_shared(dev, (size_t)B * N * 8u);
        id<MTLBuffer> bb = mk_shared(dev, (size_t)B * N * 8u);
        id<MTLBuffer> bg = mk_shared(dev, (size_t)B * N * 8u);
        id<MTLBuffer> bu = mk_shared(dev, (size_t)B * N * 8u);
        id<MTLBuffer> bv = mk_shared(dev, (size_t)B * N * 8u);
        uint64_t rng = 0x160BEEF2ull;
        uint64_t *pa = (uint64_t *)ba.contents, *pb = (uint64_t *)bb.contents;
        for (size_t i = 0u; i < (size_t)B * N; i++) {
            pa[i] = rng_next(&rng) % p;
            pb[i] = rng_next(&rng) % p;
        }
        uint64_t *rg = (uint64_t *)xmalloc((size_t)B * N * 8u);
        uint64_t *ru = (uint64_t *)xmalloc((size_t)B * N * 8u);
        uint64_t *rv = (uint64_t *)xmalloc((size_t)B * N * 8u);
        CHECK(bm_cpu_poly_gcd_mod_u64(p512, pa, N, pb, N, rg, ru, rv, B, NULL,
                                      NULL) == BM_OK,
              "hw hardening gcd cpu ref");
        for (int i = 0; i < 4; i++) {
            memset(bg.contents, 0xCC, (size_t)B * N * 8u);
            memset(bu.contents, 0xCC, (size_t)B * N * 8u);
            memset(bv.contents, 0xCC, (size_t)B * N * 8u);
            CHECK(bm_gpu_poly_gcd_mod_u64(engs[i], p512, mb(ba, 0u), N,
                                          mb(bb, 0u), N, mb(bg, 0u), mb(bu, 0u),
                                          mb(bv, 0u), B, NULL, NULL) == BM_OK,
                  "hw hardening gcd len=400 max_ntt=512 %s", names[i]);
            CHECK(memcmp(bg.contents, rg, (size_t)B * N * 8u) == 0 &&
                      memcmp(bu.contents, ru, (size_t)B * N * 8u) == 0 &&
                      memcmp(bv.contents, rv, (size_t)B * N * 8u) == 0,
                  "hw hardening gcd parity %s", names[i]);
        }
        free(rg);
        free(ru);
        free(rv);

        // divrem len=40 with max_ntt=64 succeeds in CPU mode & rejects in GPU mode
        uint64_t rq[40], rr[40];
        pb[39] |= 1ull;
        CHECK(bm_cpu_poly_divrem_mod_u64(p64, pa, 40u, pb, 40u, rq, rr, 1u,
                                         NULL, NULL) == BM_OK,
              "hw hardening divrem cpu ref");
        CHECK(bm_gpu_poly_divrem_mod_u64(engs[0], p64, mb(ba, 0u), 40u,
                                         mb(bb, 0u), 40u, mb(bg, 0u),
                                         mb(bu, 0u), 1u, NULL, NULL) == BM_OK,
              "hw hardening divrem BM_POLY_CPU len=40 max_ntt=64");
        CHECK(memcmp(bg.contents, rq, 40u * 8u) == 0 &&
                  memcmp(bu.contents, rr, 40u * 8u) == 0,
              "hw hardening divrem BM_POLY_CPU parity");
        CHECK(bm_gpu_poly_divrem_mod_u64(engs[1], p64, mb(ba, 0u), 40u,
                                         mb(bb, 0u), 40u, mb(bg, 0u),
                                         mb(bu, 0u), 1u, NULL, NULL) ==
                  BM_ERR_RANGE,
              "hw hardening divrem BM_POLY_GPU len=40 max_ntt=64 -> RANGE");
        bm_poly_context_free(p512);
        bm_poly_context_free(p64);
    }

    // 3. Composable _encode error summary codes: code == 2 (RANGE) for
    //    inv(a0=0), divrem(b=0), interp(dup), roots(lead=0); code == 1
    //    (NONFINITE) for roots(NaN) and roots(1e-35*x + 1e35)
    {
        bm_poly_context *pctx = NULL;
        REQUIRE(bm_poly_context_create(998244353ull, 1024u, &pctx, NULL, 0u) ==
                    BM_OK,
                "enc err pctx");
        id<MTLBuffer> bz = mk_shared(dev, 64u * 8u);
        memset(bz.contents, 0, 64u * 8u);
        id<MTLBuffer> bo = mk_shared(dev, 64u * 8u);
        id<MTLBuffer> bo2 = mk_shared(dev, 64u * 8u);
        id<MTLBuffer> bx_dup = mk_shared(dev, 64u * 8u);
        uint64_t *px = (uint64_t *)bx_dup.contents;
        for (uint32_t i = 0u; i < 64u; i++) px[i] = i + 1ull;
        px[63] = px[0]; // duplicate node
        id<MTLBuffer> bc_lead0 = mk_shared(dev, 4u * 4u);
        ((float *)bc_lead0.contents)[0] = 1.0f;
        ((float *)bc_lead0.contents)[1] = 2.0f;
        ((float *)bc_lead0.contents)[2] = 0.0f;
        id<MTLBuffer> bc_nan = mk_shared(dev, 4u * 4u);
        ((float *)bc_nan.contents)[0] = NAN;
        ((float *)bc_nan.contents)[1] = 1.0f;
        ((float *)bc_nan.contents)[2] = 1.0f;
        id<MTLBuffer> bc_ovf = mk_shared(dev, 4u * 4u);
        ((float *)bc_ovf.contents)[0] = 1e35f;
        ((float *)bc_ovf.contents)[1] = 1e-35f;
        id<MTLBuffer> bro = mk_shared(dev, 8u * 4u);
        id<MTLBuffer> sm[6];
        for (int i = 0; i < 6; i++) {
            sm[i] = mk_shared(dev, BM_POLY_SUMMARY_WORDS * 4u);
            memset(sm[i].contents, 0xCC, BM_POLY_SUMMARY_WORDS * 4u);
        }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        void *cbv = (__bridge void *)cb;
        CHECK(bm_gpu_poly_inv_mod_u64_encode(engs[1], cbv, pctx, mb(bz, 0u),
                                             16u, 16u, mb(bo, 0u), 1u,
                                             mb(sm[0], 0u)) == BM_OK,
              "enc err inv");
        CHECK(bm_gpu_poly_divrem_mod_u64_encode(engs[1], cbv, pctx, mb(bz, 0u),
                                                16u, mb(bz, 0u), 8u, mb(bo, 0u),
                                                mb(bo2, 0u), 1u,
                                                mb(sm[1], 0u)) == BM_OK,
              "enc err divrem");
        CHECK(bm_gpu_poly_interp_mod_u64_encode(engs[1], cbv, pctx,
                                                mb(bx_dup, 0u), mb(bz, 0u), 64u,
                                                mb(bo, 0u), 1u,
                                                mb(sm[2], 0u)) == BM_OK,
              "enc err interp");
        CHECK(bm_gpu_poly_roots_f32_encode(engs[1], cbv, mb(bc_lead0, 0u), 2u,
                                           1u, mb(bro, 0u),
                                           BM_POLY_FLAG_REAL_COEFFS, 64u, 1e-6f,
                                           mb(sm[3], 0u)) == BM_OK,
              "enc err roots lead0");
        CHECK(bm_gpu_poly_roots_f32_encode(engs[1], cbv, mb(bc_nan, 0u), 2u, 1u,
                                           mb(bro, 0u),
                                           BM_POLY_FLAG_REAL_COEFFS, 64u, 1e-6f,
                                           mb(sm[4], 0u)) == BM_OK,
              "enc err roots nan");
        CHECK(bm_gpu_poly_roots_f32_encode(engs[1], cbv, mb(bc_ovf, 0u), 1u, 1u,
                                           mb(bro, 0u),
                                           BM_POLY_FLAG_REAL_COEFFS, 64u, 1e-6f,
                                           mb(sm[5], 0u)) == BM_OK,
              "enc err roots ovf");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "enc err cb ok");
        const uint32_t exp_code[6] = {2u, 2u, 2u, 2u, 1u, 1u};
        for (int i = 0; i < 6; i++) {
            uint32_t code = ((const uint32_t *)sm[i].contents)[2];
            CHECK(code == exp_code[i], "enc err summary[%d] got=%u exp=%u", i,
                  code, exp_code[i]);
        }
        bm_poly_context_free(pctx);
    }

    for (int i = 0; i < 4; i++) bm_gpu_poly_free(engs[i]);
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        uint64_t p60 = 0ull;
        test_primes_and_validation();
        CHECK(bm_poly_generate_prime(60u, 1u << 22, &p60) == BM_OK, "gen p60");
        test_cpu_mul_and_inv(998244353ull, 1u << 18);
        test_cpu_mul_and_inv(2013265921ull, 1u << 16);
        test_cpu_mul_and_inv(p60, 1u << 18);
        test_cpu_divrem(998244353ull, 1u << 18);
        test_cpu_divrem(p60, 1u << 16);
        test_cpu_eval_and_interp(998244353ull, 1u << 16);
        test_cpu_eval_and_interp(p60, 1u << 16);
        test_cpu_gcd(998244353ull, 1u << 16);
        test_cpu_gcd(p60, 1u << 16);
        test_cpu_roots();
        test_cpu_hardening();
        test_cpu_tsan();
        if (g_fails != 0) {
            fprintf(stderr, "test_poly: %d failure(s)\n", g_fails);
            return 1;
        }
        printf("test_poly: PASS\n");
        return 0;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "test_poly hw: no Metal device\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            fprintf(stderr, "test_poly hw: no command queue\n");
            return 1;
        }
        test_hw_parity(dev, q);
        test_hw_private_matrix(dev, q);
        test_hw_hetero_splits_and_recal(dev, q);
        test_hw_encode_single_cb(dev, q);
        test_hw_hardening(dev, q);
        test_hw_tsan(dev, q);
    }
    if (g_fails != 0) {
        fprintf(stderr, "test_poly hw: %d failure(s)\n", g_fails);
        return 1;
    }
    printf("test_poly hw: PASS\n");
    return 0;
}
