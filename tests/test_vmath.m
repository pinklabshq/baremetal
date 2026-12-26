// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

static int g_failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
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

static float rng_f32(uint64_t *s, double lo, double hi)
{
    return (float)(lo + (hi - lo) * rng_u01(s));
}

static double rng_f64(uint64_t *s, double lo, double hi)
{
    return lo + (hi - lo) * rng_u01(s);
}

static float f32_from_bits(uint32_t u)
{
    float v;
    memcpy(&v, &u, sizeof v);
    return v;
}

static uint64_t ulp_f32(float got, float ref)
{
    if (isnan(got) && isnan(ref)) {
        return 0u;
    }
    if (isnan(got) || isnan(ref)) {
        return UINT64_MAX;
    }
    uint32_t a, b;
    memcpy(&a, &got, sizeof a);
    memcpy(&b, &ref, sizeof b);
    if (a == b) {
        return 0u;
    }
    if (((a | b) & 0x7fffffffu) == 0u) {
        return UINT64_MAX;
    }
    if (isinf(got) || isinf(ref)) {
        return UINT64_MAX;
    }
    uint32_t oa = (a & 0x80000000u) ? ~a : (a | 0x80000000u);
    uint32_t ob = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return oa >= ob ? (uint64_t)(oa - ob) : (uint64_t)(ob - oa);
}

static uint64_t ulp_f64(double got, double ref)
{
    if (isnan(got) && isnan(ref)) {
        return 0u;
    }
    if (isnan(got) || isnan(ref)) {
        return UINT64_MAX;
    }
    uint64_t a, b;
    memcpy(&a, &got, sizeof a);
    memcpy(&b, &ref, sizeof b);
    if (a == b) {
        return 0u;
    }
    if (((a | b) & 0x7fffffffffffffffull) == 0ull) {
        return UINT64_MAX;
    }
    if (isinf(got) || isinf(ref)) {
        return UINT64_MAX;
    }
    uint64_t oa =
        (a & 0x8000000000000000ull) ? ~a : (a | 0x8000000000000000ull);
    uint64_t ob =
        (b & 0x8000000000000000ull) ? ~b : (b | 0x8000000000000000ull);
    return oa >= ob ? (oa - ob) : (ob - oa);
}

// ---------------------------------------------------------------------------
// 106-bit double-double erf(double) reference (independent of libm erf drift)
// ---------------------------------------------------------------------------

typedef struct dd {
    double hi;
    double lo;
} dd;

static inline dd dd_add(dd a, dd b)
{
    double s = a.hi + b.hi;
    double v = s - a.hi;
    double t = (a.hi - (s - v)) + (b.hi - v) + a.lo + b.lo;
    double h = s + t;
    return (dd){h, t - (h - s)};
}

static inline dd dd_mul(dd a, dd b)
{
    double p = a.hi * b.hi;
    double e = fma(a.hi, b.hi, -p) + a.hi * b.lo + a.lo * b.hi;
    double h = p + e;
    return (dd){h, e - (h - p)};
}

static dd dd_inv_int(int d)
{
    double bd = (double)d;
    double q1 = 1.0 / bd;
    double p = q1 * bd;
    double e = fma(q1, bd, -p);
    double r = (1.0 - p) - e;
    double q2 = r / bd;
    double h = q1 + q2;
    return (dd){h, q2 - (h - q1)};
}

static dd g_inv_k[72];
static dd g_inv_2k1[72];
static pthread_once_t g_erf_tables_once = PTHREAD_ONCE_INIT;

static void init_erf_dd_tables(void)
{
    for (int k = 1; k < 72; k++) {
        g_inv_k[k] = dd_inv_int(k);
        g_inv_2k1[k] = dd_inv_int(2 * k + 1);
    }
}

static double ref_erf_f64(double x)
{
    pthread_once(&g_erf_tables_once, init_erf_dd_tables);
    if (isnan(x) || x == 0.0) {
        return x;
    }
    double a = fabs(x);
    if (a >= 6.0) {
        return copysign(1.0, x);
    }
    if (a <= 3.5) {
        dd ad = {a, 0.0};
        dd x2 = dd_mul(ad, ad);
        dd term = ad;
        dd sum = ad;
        for (int k = 1; k < 72; k++) {
            term = dd_mul(dd_mul((dd){-term.hi, -term.lo}, x2), g_inv_k[k]);
            dd add = dd_mul(term, g_inv_2k1[k]);
            sum = dd_add(sum, add);
            if (fabs(add.hi) < 1e-26 * fabs(sum.hi)) {
                break;
            }
        }
        dd c = {0x1.20dd750429b6dp+0, 0x1.1ae3a914fed80p-56};
        dd res = dd_mul(sum, c);
        return copysign(res.hi, x);
    }
    return erf(x);
}

static float ref_unary_f32(bm_vmath_op op, float x)
{
    double d = (double)x;
    switch (op) {
    case BM_VMATH_EXP: return (float)exp(d);
    case BM_VMATH_EXP2: return (float)exp2(d);
    case BM_VMATH_LOG: return (float)log(d);
    case BM_VMATH_LOG2: return (float)log2(d);
    case BM_VMATH_SIN: return (float)sin(d);
    case BM_VMATH_COS: return (float)cos(d);
    case BM_VMATH_TANH: return (float)tanh(d);
    case BM_VMATH_ERF: return (float)erf(d);
    case BM_VMATH_CBRT: return (float)cbrt(d);
    default: return NAN;
    }
}

static double ref_unary_f64(bm_vmath_op op, double x)
{
    switch (op) {
    case BM_VMATH_EXP: return exp(x);
    case BM_VMATH_EXP2: return exp2(x);
    case BM_VMATH_LOG: return log(x);
    case BM_VMATH_LOG2: return log2(x);
    case BM_VMATH_SIN: return sin(x);
    case BM_VMATH_COS: return cos(x);
    case BM_VMATH_TANH: return tanh(x);
    case BM_VMATH_ERF: return ref_erf_f64(x);
    case BM_VMATH_CBRT: return cbrt(x);
    default: return NAN;
    }
}

static uint64_t op_ulp_limit(bm_vmath_op op)
{
    return (op == BM_VMATH_ERF || op == BM_VMATH_POW) ? 2u : 1u;
}

static const bm_vmath_op k_unary_ops[9] = {
    BM_VMATH_EXP, BM_VMATH_EXP2, BM_VMATH_LOG, BM_VMATH_LOG2, BM_VMATH_SIN,
    BM_VMATH_COS, BM_VMATH_TANH, BM_VMATH_ERF, BM_VMATH_CBRT,
};

static const char *const k_op_names[11] = {
    "exp", "exp2", "log", "log2", "sin", "cos",
    "sincos", "tanh", "erf", "cbrt", "pow",
};

// ---------------------------------------------------------------------------
// Stratified random & IEEE-754 special-value input generators
// ---------------------------------------------------------------------------

static void fill_unary_f32(bm_vmath_op op, float *x, size_t n, uint64_t *rng)
{
    const float specials[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, -2.0f,
        INFINITY, -INFINITY, NAN,
        FLT_TRUE_MIN, -FLT_TRUE_MIN, FLT_MIN, -FLT_MIN, FLT_MAX, -FLT_MAX,
        0x1.0p-126f, -0x1.0p-126f, 0x1.0p-127f, -0x1.0p-127f, 0x1.fffffep-127f,
        88.7228317f, 88.7228394f, -87.336548f, -103.972076f, -103.972084f,
        127.99999f, 128.0f, -126.0f, -149.0f, -150.0f,
        1.0f + FLT_EPSILON, 1.0f - FLT_EPSILON * 0.5f,
        (float)(M_PI * 0.5), (float)M_PI, (float)(-M_PI * 0.5),
        8191.9f, 8192.0f, 8192.5f, 1e6f, -1e6f, 1e7f, -1e7f, 1e9f, -1e9f,
        1e20f, -1e30f, 3.4e38f, -3.4e38f,
        0.699f, 0.701f, 0.919f, 0.921f, 3.99f, 4.01f, 9.01f, 9.03f,
    };
    size_t ns = sizeof specials / sizeof specials[0];
    for (size_t i = 0u; i < ns && i < n; i++) {
        x[i] = specials[i];
    }
    for (size_t i = ns; i < n; i++) {
        uint64_t r = splitmix64(rng);
        int b = (int)(r % 10u);
        if (op == BM_VMATH_LOG || op == BM_VMATH_LOG2) {
            if (b == 0) {
                x[i] = f32_from_bits((uint32_t)(1u + (r >> 8) % 0x007fffffu));
            } else if (b == 1) {
                x[i] = 1.0f + rng_f32(rng, -1e-3, 1e-3);
            } else if (b == 2) {
                x[i] = rng_f32(rng, 0.5, 2.0);
            } else if (b < 8) {
                x[i] = f32_from_bits(
                    (uint32_t)(0x00800000u + (r >> 8) % 0x7f000000u));
            } else if (b == 8) {
                x[i] = rng_f32(rng, -10.0, 0.0);
            } else {
                x[i] = rng_f32(rng, 1e-30, 1e-6);
            }
        } else if (op == BM_VMATH_EXP) {
            if (b < 4) {
                x[i] = rng_f32(rng, -10.0, 10.0);
            } else if (b < 7) {
                x[i] = rng_f32(rng, -88.0, 88.72);
            } else if (b == 7) {
                x[i] = rng_f32(rng, -104.5, -87.0);
            } else if (b == 8) {
                x[i] = rng_f32(rng, -1e-4, 1e-4);
            } else {
                x[i] = rng_f32(rng, -200.0, 200.0);
            }
        } else if (op == BM_VMATH_EXP2) {
            if (b < 4) {
                x[i] = rng_f32(rng, -10.0, 10.0);
            } else if (b < 7) {
                x[i] = rng_f32(rng, -126.0, 127.99);
            } else if (b == 7) {
                x[i] = rng_f32(rng, -151.0, -125.0);
            } else if (b == 8) {
                x[i] = rng_f32(rng, -1e-4, 1e-4);
            } else {
                x[i] = rng_f32(rng, -200.0, 200.0);
            }
        } else if (op == BM_VMATH_SIN || op == BM_VMATH_COS ||
                   op == BM_VMATH_SINCOS) {
            if (b < 4) {
                x[i] = rng_f32(rng, -10.0, 10.0);
            } else if (b < 6) {
                x[i] = rng_f32(rng, -8192.0, 8192.0);
            } else if (b == 6) {
                x[i] = rng_f32(rng, -1e6, 1e6);
            } else if (b == 7) {
                x[i] = rng_f32(rng, -1e9, 1e9);
            } else if (b == 8) {
                uint32_t bits =
                    (uint32_t)((0x46000000u + (r >> 8) % 0x39000000u) |
                               ((r & 1u) << 31));
                x[i] = f32_from_bits(bits);
            } else {
                x[i] = rng_f32(rng, -1e-4, 1e-4);
            }
        } else if (op == BM_VMATH_TANH) {
            if (b < 4) {
                x[i] = rng_f32(rng, -0.75, 0.75);
            } else if (b < 8) {
                x[i] = rng_f32(rng, -10.0, 10.0);
            } else if (b == 8) {
                x[i] = rng_f32(rng, -1e-5, 1e-5);
            } else {
                x[i] = rng_f32(rng, -50.0, 50.0);
            }
        } else if (op == BM_VMATH_ERF) {
            if (b < 4) {
                x[i] = rng_f32(rng, -0.95, 0.95);
            } else if (b < 8) {
                x[i] = rng_f32(rng, -4.2, 4.2);
            } else if (b == 8) {
                x[i] = rng_f32(rng, -1e-5, 1e-5);
            } else {
                x[i] = rng_f32(rng, -10.0, 10.0);
            }
        } else {
            if (b == 0) {
                uint32_t bits =
                    (uint32_t)((1u + (r >> 8) % 0x007fffffu) | ((r & 1u) << 31));
                x[i] = f32_from_bits(bits);
            } else if (b < 5) {
                x[i] = rng_f32(rng, -10.0, 10.0);
            } else {
                uint32_t bits =
                    (uint32_t)((0x00800000u + (r >> 8) % 0x7f000000u) |
                               ((r & 1u) << 31));
                x[i] = f32_from_bits(bits);
            }
        }
    }
}

static void fill_unary_f64(bm_vmath_op op, double *x, size_t n, uint64_t *rng)
{
    const double specials[] = {
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0,
        INFINITY, -INFINITY, NAN,
        DBL_TRUE_MIN, -DBL_TRUE_MIN, DBL_MIN, -DBL_MIN, DBL_MAX, -DBL_MAX,
        709.78271289338397, 709.7827128933841, -708.3964185322641,
        -745.1332191019412, -746.0,
        1023.9999999, 1024.0, -1022.0, -1074.0, -1075.0,
        1.0 + DBL_EPSILON, 1.0 - DBL_EPSILON * 0.5,
        M_PI * 0.5, M_PI, -M_PI * 0.5,
        1e6, -1e6, 1e7, -1e7, 1e9, -1e9,
        0.46906707666003378, 0.849, 0.851, 2.249, 2.251, 5.99, 6.01,
        19.09, 19.11,
    };
    size_t ns = sizeof specials / sizeof specials[0];
    for (size_t i = 0u; i < ns && i < n; i++) {
        x[i] = specials[i];
    }
    for (size_t i = ns; i < n; i++) {
        uint64_t r = splitmix64(rng);
        int b = (int)(r % 10u);
        if (op == BM_VMATH_EXP) {
            if (b < 2) {
                x[i] = rng_f64(rng, -1e-7, 1e-7);
            } else if (b < 6) {
                x[i] = rng_f64(rng, -10.0, 10.0);
            } else if (b < 9) {
                x[i] = rng_f64(rng, -708.0, 709.0);
            } else {
                x[i] = rng_f64(rng, -750.0, 720.0);
            }
        } else if (op == BM_VMATH_EXP2) {
            if (b < 4) {
                x[i] = rng_f64(rng, -10.0, 10.0);
            } else if (b < 9) {
                x[i] = rng_f64(rng, -1021.0, 1023.0);
            } else {
                x[i] = rng_f64(rng, -1080.0, 1030.0);
            }
        } else if (op == BM_VMATH_LOG || op == BM_VMATH_LOG2) {
            if (b == 0) {
                x[i] = 1.0 + rng_f64(rng, -1e-6, 1e-6);
            } else if (b == 1) {
                x[i] = 1.0 + rng_f64(rng, -1e-14, 1e-14);
            } else if (b < 5) {
                x[i] = exp(rng_f64(rng, -10.0, 10.0));
            } else if (b < 8) {
                x[i] = exp(rng_f64(rng, -700.0, 700.0));
            } else if (b == 8) {
                x[i] = DBL_TRUE_MIN * (1.0 + rng_u01(rng) * 1e6);
            } else {
                x[i] = rng_f64(rng, -10.0, 0.0);
            }
        } else if (op == BM_VMATH_SIN || op == BM_VMATH_COS ||
                   op == BM_VMATH_SINCOS) {
            if (b < 3) {
                x[i] = rng_f64(rng, -10.0, 10.0);
            } else if (b < 6) {
                x[i] = rng_f64(rng, -1e6, 1e6);
            } else if (b < 8) {
                int mult = (int)(r % 201u) - 100;
                x[i] = (double)mult * (M_PI * 0.5) + rng_f64(rng, -1e-7, 1e-7);
            } else if (b == 8) {
                x[i] = rng_f64(rng, -1e9, 1e9);
            } else {
                x[i] = rng_f64(rng, -1e-7, 1e-7);
            }
        } else if (op == BM_VMATH_TANH) {
            if (b < 4) {
                x[i] = rng_f64(rng, -0.6, 0.6);
            } else if (b < 8) {
                x[i] = rng_f64(rng, -20.0, 20.0);
            } else if (b == 8) {
                x[i] = rng_f64(rng, -1e-8, 1e-8);
            } else {
                x[i] = rng_f64(rng, -100.0, 100.0);
            }
        } else if (op == BM_VMATH_ERF) {
            if (b < 3) {
                x[i] = rng_f64(rng, -0.9, 0.9);
            } else if (b < 6) {
                x[i] = rng_f64(rng, -2.5, 2.5);
            } else if (b < 9) {
                x[i] = rng_f64(rng, -6.2, 6.2);
            } else {
                x[i] = rng_f64(rng, -1e-8, 1e-8);
            }
        } else {
            double sgn = (r & 1u) ? -1.0 : 1.0;
            if (b == 0) {
                x[i] = sgn * DBL_TRUE_MIN * (1.0 + rng_u01(rng) * 1e6);
            } else if (b < 5) {
                x[i] = sgn * exp(rng_f64(rng, -10.0, 10.0));
            } else {
                x[i] = sgn * exp(rng_f64(rng, -700.0, 700.0));
            }
        }
    }
}

static void fill_pow_f32(float *x, float *y, size_t n, uint64_t *rng)
{
    const float pv[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 2.0f, -2.0f, 0.5f, -0.5f,
        3.0f, -3.0f, 4.0f, -4.0f, 1.5f, -1.5f, 16777216.0f, 16777215.0f,
        INFINITY, -INFINITY, NAN, FLT_TRUE_MIN, FLT_MIN, FLT_MAX,
    };
    const size_t npv = sizeof pv / sizeof pv[0];
    size_t idx = 0u;
    for (size_t a = 0u; a < npv && idx < n; a++) {
        for (size_t b = 0u; b < npv && idx < n; b++) {
            x[idx] = pv[a];
            y[idx] = pv[b];
            idx++;
        }
    }
    if (idx + 3u <= n) {
        x[idx] = 2.0f; y[idx] = 127.999992f; idx++;
        x[idx] = 1.9999999f; y[idx] = 128.0f; idx++;
        x[idx] = 1.9999999f; y[idx] = -150.0f; idx++;
    }
    for (; idx < n; idx++) {
        uint64_t r = splitmix64(rng);
        int b = (int)(r % 10u);
        if (b < 4) {
            x[idx] = rng_f32(rng, 0.01, 10.0);
            y[idx] = rng_f32(rng, -5.0, 5.0);
        } else if (b < 6) {
            x[idx] = rng_f32(rng, 0.5, 2.0);
            y[idx] = rng_f32(rng, -120.0, 120.0);
        } else if (b == 6) {
            x[idx] = 1.0f + rng_f32(rng, -1e-4, 1e-4);
            y[idx] = rng_f32(rng, -1e5, 1e5);
        } else if (b == 7) {
            x[idx] = -rng_f32(rng, 0.1, 10.0);
            y[idx] = (float)((int)((r >> 16) % 21u) - 10);
        } else if (b == 8) {
            x[idx] = f32_from_bits((uint32_t)(1u + (r >> 8) % 0x007fffffu));
            y[idx] = rng_f32(rng, -0.8, 0.8);
        } else {
            x[idx] = rng_f32(rng, 1e-20, 1e20);
            y[idx] = rng_f32(rng, -2.0, 2.0);
        }
    }
}

static void fill_pow_f64(double *x, double *y, size_t n, uint64_t *rng)
{
    const double pv[] = {
        0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5,
        3.0, -3.0, 4.0, -4.0, 1.5, -1.5, 9007199254740992.0, 9007199254740991.0,
        INFINITY, -INFINITY, NAN, DBL_TRUE_MIN, DBL_MIN, DBL_MAX,
    };
    const size_t npv = sizeof pv / sizeof pv[0];
    size_t idx = 0u;
    for (size_t a = 0u; a < npv && idx < n; a++) {
        for (size_t b = 0u; b < npv && idx < n; b++) {
            x[idx] = pv[a];
            y[idx] = pv[b];
            idx++;
        }
    }
    for (; idx < n; idx++) {
        uint64_t r = splitmix64(rng);
        int b = (int)(r % 10u);
        if (b < 4) {
            x[idx] = exp(rng_f64(rng, -5.0, 5.0));
            y[idx] = rng_f64(rng, -6.0, 6.0);
        } else if (b < 6) {
            x[idx] = rng_f64(rng, 0.5, 2.0);
            y[idx] = rng_f64(rng, -900.0, 900.0);
        } else if (b == 6) {
            x[idx] = 1.0 + rng_f64(rng, -1e-6, 1e-6);
            y[idx] = rng_f64(rng, -1e6, 1e6);
        } else if (b == 7) {
            x[idx] = -rng_f64(rng, 0.1, 10.0);
            y[idx] = (double)((int)((r >> 16) % 21u) - 10);
        } else if (b == 8) {
            x[idx] = DBL_TRUE_MIN * (1.0 + rng_u01(rng) * 1e6);
            y[idx] = rng_f64(rng, -0.5, 0.5);
        } else {
            x[idx] = exp(rng_f64(rng, -200.0, 200.0));
            y[idx] = rng_f64(rng, -3.0, 3.0);
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU tests
// ---------------------------------------------------------------------------

static void test_supports_and_cpu_validation(void)
{
    for (int op = BM_VMATH_EXP; op <= BM_VMATH_POW; op++) {
        for (int dt = BM_VMATH_F32; dt <= BM_VMATH_F64; dt++) {
            for (int m = BM_VMATH_AUTO; m <= BM_VMATH_HETERO; m++) {
                bm_status st = bm_vmath_supports((bm_vmath_op)op,
                                                 (bm_vmath_dtype)dt,
                                                 (bm_vmath_mode)m);
                if (dt == BM_VMATH_F64 &&
                    (m == BM_VMATH_GPU || m == BM_VMATH_HETERO)) {
                    CHECK(st == BM_ERR_UNSUPPORTED);
                } else {
                    CHECK(st == BM_OK);
                }
            }
        }
    }
    CHECK(bm_vmath_supports((bm_vmath_op)-1, BM_VMATH_F32, BM_VMATH_CPU) ==
          BM_ERR_ARG);
    CHECK(bm_vmath_supports((bm_vmath_op)99, BM_VMATH_F32, BM_VMATH_CPU) ==
          BM_ERR_ARG);
    CHECK(bm_vmath_supports(BM_VMATH_EXP, (bm_vmath_dtype)5, BM_VMATH_CPU) ==
          BM_ERR_ARG);
    CHECK(bm_vmath_supports(BM_VMATH_EXP, BM_VMATH_F32, (bm_vmath_mode)9) ==
          BM_ERR_ARG);

    float fx[8] = {1.0f};
    double dx[8] = {1.0};
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_SINCOS, 4u, fx, fx, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_POW, 4u, fx, fx, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f32((bm_vmath_op)99, 4u, fx, fx, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_SINCOS, 4u, dx, dx, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_POW, 4u, dx, dx, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_EXP, 4u, NULL, fx, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_EXP, 4u, fx, NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_EXP, 4u, NULL, dx, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_EXP, 4u, dx, NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_EXP, SIZE_MAX, fx, fx, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_EXP, SIZE_MAX, dx, dx, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_EXP, 0u, NULL, NULL, 0u) == BM_OK);
    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_EXP, 0u, NULL, NULL, 0u) == BM_OK);

    // Partial overlap rejection
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_EXP, 4u, fx, fx + 1, 0u) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_EXP, 4u, dx, dx + 1, 0u) ==
          BM_ERR_ARG);

    // sincos validation: reject s == c and partial overlaps
    CHECK(bm_cpu_vmath_sincos_f32(4u, fx, fx, fx, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_sincos_f64(4u, dx, dx, dx, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_sincos_f32(0u, fx, fx, fx, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_sincos_f32(4u, fx, fx + 1, fx + 4, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_sincos_f32(4u, fx, fx + 2, fx + 4, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_sincos_f32(4u, NULL, fx, fx + 4, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_sincos_f32(SIZE_MAX, fx, fx, fx + 4, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_sincos_f32(0u, NULL, NULL, NULL, 0u) == BM_OK);
    CHECK(bm_cpu_vmath_sincos_f64(0u, NULL, NULL, NULL, 0u) == BM_OK);

    // pow validation
    CHECK(bm_cpu_vmath_pow_f32(4u, NULL, fx, fx, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_pow_f32(4u, fx, NULL, fx, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_pow_f32(4u, fx, fx, NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_pow_f32(4u, fx, fx, fx + 1, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_pow_f64(4u, dx, dx, dx + 1, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_pow_f32(SIZE_MAX, fx, fx, fx, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_pow_f64(SIZE_MAX, dx, dx, dx, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_vmath_pow_f32(0u, NULL, NULL, NULL, 0u) == BM_OK);
    CHECK(bm_cpu_vmath_pow_f64(0u, NULL, NULL, NULL, 0u) == BM_OK);
}

static void check_cpu_all_ops_size(size_t n, uint32_t threads, uint64_t *rng)
{
    size_t alloc_n = n > 0u ? n : 1u;
    float *fx = (float *)malloc(alloc_n * sizeof *fx);
    float *fy = (float *)malloc(alloc_n * sizeof *fy);
    float *fo0 = (float *)malloc(alloc_n * sizeof *fo0);
    float *fo1 = (float *)malloc(alloc_n * sizeof *fo1);
    double *dx = (double *)malloc(alloc_n * sizeof *dx);
    double *dy = (double *)malloc(alloc_n * sizeof *dy);
    double *do0 = (double *)malloc(alloc_n * sizeof *do0);
    double *do1 = (double *)malloc(alloc_n * sizeof *do1);
    CHECK(fx && fy && fo0 && fo1 && dx && dy && do0 && do1);
    if (!fx || !fy || !fo0 || !fo1 || !dx || !dy || !do0 || !do1) {
        goto done;
    }

    for (size_t oi = 0u; oi < 9u; oi++) {
        bm_vmath_op op = k_unary_ops[oi];
        uint64_t lim = op_ulp_limit(op);
        fill_unary_f32(op, fx, n, rng);
        fill_unary_f64(op, dx, n, rng);
        CHECK(bm_cpu_vmath_unary_f32(op, n, fx, fo0, threads) == BM_OK);
        CHECK(bm_cpu_vmath_unary_f64(op, n, dx, do0, threads) == BM_OK);
        uint64_t max32 = 0u, max64 = 0u;
        for (size_t i = 0u; i < n; i++) {
            uint64_t u32 = ulp_f32(fo0[i], ref_unary_f32(op, fx[i]));
            uint64_t u64 = ulp_f64(do0[i], ref_unary_f64(op, dx[i]));
            if (u32 > max32) {
                max32 = u32;
            }
            if (u64 > max64) {
                max64 = u64;
            }
        }
        if (max32 > lim || max64 > lim) {
            fprintf(stderr,
                    "CPU unary %s n=%zu th=%u FAIL: f32_ulp=%llu f64_ulp=%llu "
                    "(lim=%llu)\n",
                    k_op_names[op], n, threads, (unsigned long long)max32,
                    (unsigned long long)max64, (unsigned long long)lim);
            g_failures++;
        }
    }

    fill_unary_f32(BM_VMATH_SINCOS, fx, n, rng);
    fill_unary_f64(BM_VMATH_SINCOS, dx, n, rng);
    CHECK(bm_cpu_vmath_sincos_f32(n, fx, fo0, fo1, threads) == BM_OK);
    CHECK(bm_cpu_vmath_sincos_f64(n, dx, do0, do1, threads) == BM_OK);
    uint64_t maxs32 = 0u, maxc32 = 0u, maxs64 = 0u, maxc64 = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint64_t us32 = ulp_f32(fo0[i], (float)sin((double)fx[i]));
        uint64_t uc32 = ulp_f32(fo1[i], (float)cos((double)fx[i]));
        double rs, rc;
        __sincos(dx[i], &rs, &rc);
        uint64_t us64 = ulp_f64(do0[i], rs);
        uint64_t uc64 = ulp_f64(do1[i], rc);
        if (us32 > maxs32) maxs32 = us32;
        if (uc32 > maxc32) maxc32 = uc32;
        if (us64 > maxs64) maxs64 = us64;
        if (uc64 > maxc64) maxc64 = uc64;
    }
    if (maxs32 > 1u || maxc32 > 1u || maxs64 > 1u || maxc64 > 1u) {
        fprintf(stderr,
                "CPU sincos n=%zu th=%u FAIL: f32=(%llu,%llu) f64=(%llu,%llu)\n",
                n, threads, (unsigned long long)maxs32,
                (unsigned long long)maxc32, (unsigned long long)maxs64,
                (unsigned long long)maxc64);
        g_failures++;
    }

    fill_pow_f32(fx, fy, n, rng);
    fill_pow_f64(dx, dy, n, rng);
    CHECK(bm_cpu_vmath_pow_f32(n, fx, fy, fo0, threads) == BM_OK);
    CHECK(bm_cpu_vmath_pow_f64(n, dx, dy, do0, threads) == BM_OK);
    uint64_t maxp32 = 0u, maxp64 = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint64_t up32 = ulp_f32(fo0[i], (float)pow((double)fx[i], (double)fy[i]));
        uint64_t up64 = ulp_f64(do0[i], pow(dx[i], dy[i]));
        if (up32 > maxp32) maxp32 = up32;
        if (up64 > maxp64) maxp64 = up64;
    }
    if (maxp32 > 2u || maxp64 > 2u) {
        fprintf(stderr,
                "CPU pow n=%zu th=%u FAIL: f32=%llu f64=%llu (lim=2)\n",
                n, threads, (unsigned long long)maxp32,
                (unsigned long long)maxp64);
        g_failures++;
    }

done:
    free(fx);
    free(fy);
    free(fo0);
    free(fo1);
    free(dx);
    free(dy);
    free(do0);
    free(do1);
}

static void test_cpu_odd_sizes_and_1m_ulp(void)
{
    uint64_t rng = 0x123456789abcdef1ull;
    const size_t sizes[] = {
        0u, 1u, 2u, 3u, 4u, 5u, 7u, 15u, 16u, 17u,
        31u, 63u, 257u, 1025u, 65537u, 262145u,
    };
    for (size_t i = 0u; i < sizeof sizes / sizeof sizes[0]; i++) {
        check_cpu_all_ops_size(sizes[i], 0u, &rng);
        if (sizes[i] <= 1025u) {
            check_cpu_all_ops_size(sizes[i], 1u, &rng);
        }
    }
    // Exhaustive 1,000,000 stratified random + special-value ULP verification
    check_cpu_all_ops_size(1000000u, 0u, &rng);
}

static void test_cpu_aliasing(void)
{
    uint64_t rng = 0x55aa33cc11ee7799ull;
    const size_t sizes[2] = {257u, 65537u};
    for (size_t si = 0u; si < 2u; si++) {
        size_t n = sizes[si];
        float *fx = (float *)malloc(n * sizeof *fx);
        float *fy = (float *)malloc(n * sizeof *fy);
        float *fa = (float *)malloc(n * sizeof *fa);
        float *fb = (float *)malloc(n * sizeof *fb);
        float *fc = (float *)malloc(n * sizeof *fc);
        double *dx = (double *)malloc(n * sizeof *dx);
        double *dy = (double *)malloc(n * sizeof *dy);
        double *da = (double *)malloc(n * sizeof *da);
        double *db = (double *)malloc(n * sizeof *db);
        double *dc = (double *)malloc(n * sizeof *dc);
        CHECK(fx && fy && fa && fb && fc && dx && dy && da && db && dc);
        if (!fx || !fy || !fa || !fb || !fc || !dx || !dy || !da || !db || !dc) {
            free(fx); free(fy); free(fa); free(fb); free(fc);
            free(dx); free(dy); free(da); free(db); free(dc);
            return;
        }

        for (size_t oi = 0u; oi < 9u; oi++) {
            bm_vmath_op op = k_unary_ops[oi];
            fill_unary_f32(op, fx, n, &rng);
            memcpy(fa, fx, n * sizeof *fx);
            CHECK(bm_cpu_vmath_unary_f32(op, n, fx, fb, 0u) == BM_OK);
            CHECK(bm_cpu_vmath_unary_f32(op, n, fa, fa, 0u) == BM_OK);
            CHECK(memcmp(fa, fb, n * sizeof *fx) == 0);

            fill_unary_f64(op, dx, n, &rng);
            memcpy(da, dx, n * sizeof *dx);
            CHECK(bm_cpu_vmath_unary_f64(op, n, dx, db, 0u) == BM_OK);
            CHECK(bm_cpu_vmath_unary_f64(op, n, da, da, 0u) == BM_OK);
            CHECK(memcmp(da, db, n * sizeof *dx) == 0);
        }

        // sincos: sin_out == x and cos_out == x
        fill_unary_f32(BM_VMATH_SINCOS, fx, n, &rng);
        CHECK(bm_cpu_vmath_sincos_f32(n, fx, fb, fc, 0u) == BM_OK);
        memcpy(fa, fx, n * sizeof *fx);
        CHECK(bm_cpu_vmath_sincos_f32(n, fa, fa, fy, 0u) == BM_OK);
        CHECK(memcmp(fa, fb, n * sizeof *fx) == 0);
        CHECK(memcmp(fy, fc, n * sizeof *fx) == 0);
        memcpy(fa, fx, n * sizeof *fx);
        CHECK(bm_cpu_vmath_sincos_f32(n, fa, fy, fa, 0u) == BM_OK);
        CHECK(memcmp(fy, fb, n * sizeof *fx) == 0);
        CHECK(memcmp(fa, fc, n * sizeof *fx) == 0);

        fill_unary_f64(BM_VMATH_SINCOS, dx, n, &rng);
        CHECK(bm_cpu_vmath_sincos_f64(n, dx, db, dc, 0u) == BM_OK);
        memcpy(da, dx, n * sizeof *dx);
        CHECK(bm_cpu_vmath_sincos_f64(n, da, da, dy, 0u) == BM_OK);
        CHECK(memcmp(da, db, n * sizeof *dx) == 0);
        CHECK(memcmp(dy, dc, n * sizeof *dx) == 0);
        memcpy(da, dx, n * sizeof *dx);
        CHECK(bm_cpu_vmath_sincos_f64(n, da, dy, da, 0u) == BM_OK);
        CHECK(memcmp(dy, db, n * sizeof *dx) == 0);
        CHECK(memcmp(da, dc, n * sizeof *dx) == 0);

        // pow: z == x and z == y
        fill_pow_f32(fx, fy, n, &rng);
        CHECK(bm_cpu_vmath_pow_f32(n, fx, fy, fb, 0u) == BM_OK);
        memcpy(fa, fx, n * sizeof *fx);
        CHECK(bm_cpu_vmath_pow_f32(n, fa, fy, fa, 0u) == BM_OK);
        CHECK(memcmp(fa, fb, n * sizeof *fx) == 0);
        memcpy(fa, fy, n * sizeof *fy);
        CHECK(bm_cpu_vmath_pow_f32(n, fx, fa, fa, 0u) == BM_OK);
        CHECK(memcmp(fa, fb, n * sizeof *fx) == 0);

        fill_pow_f64(dx, dy, n, &rng);
        CHECK(bm_cpu_vmath_pow_f64(n, dx, dy, db, 0u) == BM_OK);
        memcpy(da, dx, n * sizeof *dx);
        CHECK(bm_cpu_vmath_pow_f64(n, da, dy, da, 0u) == BM_OK);
        CHECK(memcmp(da, db, n * sizeof *dx) == 0);
        memcpy(da, dy, n * sizeof *dy);
        CHECK(bm_cpu_vmath_pow_f64(n, dx, da, da, 0u) == BM_OK);
        CHECK(memcmp(da, db, n * sizeof *dx) == 0);

        free(fx); free(fy); free(fa); free(fb); free(fc);
        free(dx); free(dy); free(da); free(db); free(dc);
    }
}

static void test_cpu_vforce_parity(void)
{
    const int ni = 8192;
    const size_t n = (size_t)ni;
    uint64_t rng = 0xfeedface00112233ull;
    float *fx = (float *)malloc(n * sizeof *fx);
    float *fy = (float *)malloc(n * sizeof *fy);
    float *fo0 = (float *)malloc(n * sizeof *fo0);
    float *fo1 = (float *)malloc(n * sizeof *fo1);
    float *fv0 = (float *)malloc(n * sizeof *fv0);
    float *fv1 = (float *)malloc(n * sizeof *fv1);
    double *dx = (double *)malloc(n * sizeof *dx);
    double *dy = (double *)malloc(n * sizeof *dy);
    double *do0 = (double *)malloc(n * sizeof *do0);
    double *do1 = (double *)malloc(n * sizeof *do1);
    double *dv0 = (double *)malloc(n * sizeof *dv0);
    double *dv1 = (double *)malloc(n * sizeof *dv1);
    CHECK(fx && fy && fo0 && fo1 && fv0 && fv1 && dx && dy && do0 && do1 &&
          dv0 && dv1);
    if (!fx || !fy || !fo0 || !fo1 || !fv0 || !fv1 || !dx || !dy || !do0 ||
        !do1 || !dv0 || !dv1) {
        goto cleanup;
    }

    for (size_t i = 0u; i < n; i++) {
        dx[i] = rng_f64(&rng, -10.0, 10.0);
        fx[i] = (float)dx[i];
    }

    // exp, exp2, sin, cos, tanh, cbrt
    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_EXP, n, dx, do0, 0u) == BM_OK);
    vvexp(dv0, dx, &ni);
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_EXP, n, fx, fo0, 0u) == BM_OK);
    vvexpf(fv0, fx, &ni);
    for (size_t i = 0u; i < n; i++) {
        CHECK(ulp_f64(do0[i], dv0[i]) <= 3u);
        CHECK(ulp_f32(fo0[i], fv0[i]) <= 3u);
    }

    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_EXP2, n, dx, do0, 0u) == BM_OK);
    vvexp2(dv0, dx, &ni);
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_EXP2, n, fx, fo0, 0u) == BM_OK);
    vvexp2f(fv0, fx, &ni);
    for (size_t i = 0u; i < n; i++) {
        CHECK(ulp_f64(do0[i], dv0[i]) <= 3u);
        CHECK(ulp_f32(fo0[i], fv0[i]) <= 3u);
    }

    CHECK(bm_cpu_vmath_sincos_f64(n, dx, do0, do1, 0u) == BM_OK);
    vvsincos(dv0, dv1, dx, &ni);
    CHECK(bm_cpu_vmath_sincos_f32(n, fx, fo0, fo1, 0u) == BM_OK);
    vvsincosf(fv0, fv1, fx, &ni);
    for (size_t i = 0u; i < n; i++) {
        CHECK(ulp_f64(do0[i], dv0[i]) <= 4u);
        CHECK(ulp_f64(do1[i], dv1[i]) <= 4u);
        CHECK(ulp_f32(fo0[i], fv0[i]) <= 4u);
        CHECK(ulp_f32(fo1[i], fv1[i]) <= 4u);
    }

    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_TANH, n, dx, do0, 0u) == BM_OK);
    vvtanh(dv0, dx, &ni);
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_TANH, n, fx, fo0, 0u) == BM_OK);
    vvtanhf(fv0, fx, &ni);
    for (size_t i = 0u; i < n; i++) {
        CHECK(ulp_f64(do0[i], dv0[i]) <= 4u);
        CHECK(ulp_f32(fo0[i], fv0[i]) <= 4u);
    }

    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_CBRT, n, dx, do0, 0u) == BM_OK);
    vvcbrt(dv0, dx, &ni);
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_CBRT, n, fx, fo0, 0u) == BM_OK);
    vvcbrtf(fv0, fx, &ni);
    for (size_t i = 0u; i < n; i++) {
        CHECK(ulp_f64(do0[i], dv0[i]) <= 3u);
        CHECK(ulp_f32(fo0[i], fv0[i]) <= 3u);
    }

    // Positive inputs for log, log2, pow (vForce vvpow takes exponent y SECOND!)
    for (size_t i = 0u; i < n; i++) {
        dx[i] = exp(rng_f64(&rng, -8.0, 8.0));
        dy[i] = rng_f64(&rng, -3.0, 3.0);
        fx[i] = (float)dx[i];
        fy[i] = (float)dy[i];
    }
    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_LOG, n, dx, do0, 0u) == BM_OK);
    vvlog(dv0, dx, &ni);
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_LOG, n, fx, fo0, 0u) == BM_OK);
    vvlogf(fv0, fx, &ni);
    for (size_t i = 0u; i < n; i++) {
        CHECK(ulp_f64(do0[i], dv0[i]) <= 4u);
        CHECK(ulp_f32(fo0[i], fv0[i]) <= 4u);
    }

    CHECK(bm_cpu_vmath_unary_f64(BM_VMATH_LOG2, n, dx, do0, 0u) == BM_OK);
    vvlog2(dv0, dx, &ni);
    CHECK(bm_cpu_vmath_unary_f32(BM_VMATH_LOG2, n, fx, fo0, 0u) == BM_OK);
    vvlog2f(fv0, fx, &ni);
    for (size_t i = 0u; i < n; i++) {
        CHECK(ulp_f64(do0[i], dv0[i]) <= 4u);
        CHECK(ulp_f32(fo0[i], fv0[i]) <= 4u);
    }

    CHECK(bm_cpu_vmath_pow_f64(n, dx, dy, do0, 0u) == BM_OK);
    vvpow(dv0, dy, dx, &ni);
    CHECK(bm_cpu_vmath_pow_f32(n, fx, fy, fo0, 0u) == BM_OK);
    vvpowf(fv0, fy, fx, &ni);
    for (size_t i = 0u; i < n; i++) {
        CHECK(ulp_f64(do0[i], dv0[i]) <= 3u);
        CHECK(ulp_f32(fo0[i], fv0[i]) <= 3u);
    }

cleanup:
    free(fx); free(fy); free(fo0); free(fo1); free(fv0); free(fv1);
    free(dx); free(dy); free(do0); free(do1); free(dv0); free(dv1);
}

typedef struct cpu_tsan_ctx {
    uint32_t tid;
    int bad;
} cpu_tsan_ctx;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_ctx *ctx = (cpu_tsan_ctx *)arg;
    const size_t n = 16385u;
    uint64_t rng = 0xa5a50000ull + ctx->tid * 997ull;
    float *fx = (float *)malloc(n * sizeof *fx);
    float *fy = (float *)malloc(n * sizeof *fy);
    float *fo0 = (float *)malloc(n * sizeof *fo0);
    float *fo1 = (float *)malloc(n * sizeof *fo1);
    double *dx = (double *)malloc(n * sizeof *dx);
    double *dy = (double *)malloc(n * sizeof *dy);
    double *do0 = (double *)malloc(n * sizeof *do0);
    double *do1 = (double *)malloc(n * sizeof *do1);
    if (!fx || !fy || !fo0 || !fo1 || !dx || !dy || !do0 || !do1) {
        ctx->bad = 1;
        goto out;
    }

    for (int iter = 0; iter < 4; iter++) {
        uint32_t th = (iter & 1) ? 0u : 2u;
        bm_vmath_op uop = k_unary_ops[(ctx->tid + (uint32_t)iter) % 9u];
        uint64_t lim = op_ulp_limit(uop);
        fill_unary_f32(uop, fx, n, &rng);
        fill_unary_f64(uop, dx, n, &rng);
        if (bm_cpu_vmath_unary_f32(uop, n, fx, fo0, th) != BM_OK ||
            bm_cpu_vmath_unary_f64(uop, n, dx, do0, th) != BM_OK) {
            ctx->bad = 1;
            break;
        }
        for (size_t i = 0u; i < n; i += 64u) {
            if (ulp_f32(fo0[i], ref_unary_f32(uop, fx[i])) > lim ||
                ulp_f64(do0[i], ref_unary_f64(uop, dx[i])) > lim) {
                ctx->bad = 1;
                break;
            }
        }
        fill_unary_f32(BM_VMATH_SINCOS, fx, n, &rng);
        if (bm_cpu_vmath_sincos_f32(n, fx, fo0, fo1, th) != BM_OK) {
            ctx->bad = 1;
            break;
        }
        fill_pow_f64(dx, dy, n, &rng);
        if (bm_cpu_vmath_pow_f64(n, dx, dy, do0, th) != BM_OK) {
            ctx->bad = 1;
            break;
        }
        for (size_t i = 0u; i < n; i += 64u) {
            if (ulp_f32(fo0[i], (float)sin((double)fx[i])) > 1u ||
                ulp_f32(fo1[i], (float)cos((double)fx[i])) > 1u ||
                ulp_f64(do0[i], pow(dx[i], dy[i])) > 2u) {
                ctx->bad = 1;
                break;
            }
        }
    }

out:
    free(fx); free(fy); free(fo0); free(fo1);
    free(dx); free(dy); free(do0); free(do1);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_ctx ctx[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        ctx[i].tid = i;
        ctx[i].bad = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &ctx[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(ctx[i].bad == 0);
    }
}

// ---------------------------------------------------------------------------
// HW Metal GPU & Whole-Machine tests
// ---------------------------------------------------------------------------

static void test_gpu_validation(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_vmath *eng = NULL;
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_GPU, NULL, msg, sizeof msg) ==
          BM_ERR_ARG);
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              (bm_vmath_mode)7, &eng, msg, sizeof msg) ==
          BM_ERR_ARG);
    CHECK(eng == NULL);

    // NULL device + NULL queue and NULL device + valid queue
    CHECK(bm_gpu_vmath_create(NULL, NULL, BM_VMATH_AUTO, &eng, msg,
                              sizeof msg) == BM_OK);
    CHECK(eng != NULL);
    bm_gpu_vmath_free(eng);
    eng = NULL;

    CHECK(bm_gpu_vmath_create(NULL, (__bridge void *)q, BM_VMATH_GPU, &eng, msg,
                              sizeof msg) == BM_OK);
    CHECK(eng != NULL);

    // set_split validation
    CHECK(bm_gpu_vmath_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_set_split(eng, -0.01f) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_set_split(eng, 1.01f) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_set_split(eng, NAN) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_set_split(eng, INFINITY) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_set_split(eng, 0.5f) == BM_OK);
    CHECK(bm_gpu_vmath_set_split(eng, 1.0f) == BM_OK);
    CHECK(bm_gpu_vmath_set_split(eng, 0.0f) == BM_OK);

    id<MTLBuffer> bx = [dev newBufferWithLength:64
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:64
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bz = [dev newBufferWithLength:64
                                        options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];

    // Unaligned offsets
    CHECK(bm_gpu_vmath_unary(eng, BM_VMATH_EXP, 4u, (__bridge void *)bx, 2u,
                             (__bridge void *)by, 0u, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_unary(eng, BM_VMATH_EXP, 4u, (__bridge void *)bx, 0u,
                             (__bridge void *)by, 1u, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_sincos(eng, 4u, (__bridge void *)bx, 0u,
                              (__bridge void *)by, 3u, (__bridge void *)bz, 0u,
                              NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_pow(eng, 4u, (__bridge void *)bx, 0u,
                           (__bridge void *)by, 0u, (__bridge void *)bz, 5u,
                           NULL) == BM_ERR_ARG);

    // Undersized buffer & n overflow
    CHECK(bm_gpu_vmath_unary(eng, BM_VMATH_EXP, 17u, (__bridge void *)bx, 0u,
                             (__bridge void *)by, 0u, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_unary(eng, BM_VMATH_EXP, 4u, (__bridge void *)bx, 52u,
                             (__bridge void *)by, 0u, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_unary(eng, BM_VMATH_EXP, ((size_t)1u << 30) + 1u,
                             (__bridge void *)bx, 0u, (__bridge void *)by, 0u,
                             NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_sincos(eng, 17u, (__bridge void *)bx, 0u,
                              (__bridge void *)by, 0u, (__bridge void *)bz, 0u,
                              NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_pow(eng, 17u, (__bridge void *)bx, 0u,
                           (__bridge void *)by, 0u, (__bridge void *)bz, 0u,
                           NULL) == BM_ERR_ARG);

    // Invalid ops, NULL handles, partial overlaps, sincos s == c
    CHECK(bm_gpu_vmath_unary(eng, BM_VMATH_SINCOS, 4u, (__bridge void *)bx, 0u,
                             (__bridge void *)by, 0u, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_unary(eng, BM_VMATH_POW, 4u, (__bridge void *)bx, 0u,
                             (__bridge void *)by, 0u, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_unary_encode(eng, NULL, BM_VMATH_EXP, 4u,
                                    (__bridge void *)bx, 0u,
                                    (__bridge void *)by, 0u) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_sincos_encode(eng, NULL, 4u, (__bridge void *)bx, 0u,
                                     (__bridge void *)by, 0u,
                                     (__bridge void *)bz, 0u) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_pow_encode(eng, NULL, 4u, (__bridge void *)bx, 0u,
                                  (__bridge void *)by, 0u, (__bridge void *)bz,
                                  0u) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_unary(eng, BM_VMATH_EXP, 4u, (__bridge void *)bx, 0u,
                             (__bridge void *)bx, 4u, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_sincos(eng, 4u, (__bridge void *)bx, 0u,
                              (__bridge void *)by, 0u, (__bridge void *)by, 0u,
                              NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_sincos(eng, 4u, (__bridge void *)bx, 0u,
                              (__bridge void *)by, 0u, (__bridge void *)by, 8u,
                              NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_pow(eng, 4u, (__bridge void *)bx, 0u,
                           (__bridge void *)by, 0u, (__bridge void *)bx, 4u,
                           NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_vmath_unary_encode(eng, (__bridge void *)cb, BM_VMATH_EXP, 0u,
                                    NULL, 0u, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_vmath_sincos_encode(eng, (__bridge void *)cb, 0u, NULL, 0u,
                                     NULL, 0u, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_vmath_pow_encode(eng, (__bridge void *)cb, 0u, NULL, 0u, NULL,
                                  0u, NULL, 0u) == BM_OK);

    bm_gpu_vmath_free(eng);
    bm_gpu_vmath_free(NULL);
}

static void test_gpu_private_buffers(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const size_t n = 1024u;
    const size_t bytes = n * sizeof(float);
    id<MTLBuffer> sx = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> sy = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> sz = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> px = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModePrivate];
    id<MTLBuffer> py = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pz = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModePrivate];
    float *xp = (float *)sx.contents;
    float *yp = (float *)sy.contents;
    for (size_t i = 0u; i < n; i++) {
        xp[i] = 0.5f + 0.002f * (float)i;
        yp[i] = -1.5f + 0.003f * (float)i;
    }

    // Upload to private buffers
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:sx sourceOffset:0 toBuffer:px destinationOffset:0 size:bytes];
        [bl copyFromBuffer:sy sourceOffset:0 toBuffer:py destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    bm_gpu_vmath *egpu = NULL, *eauto = NULL, *ecpu = NULL, *ehet = NULL;
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_GPU, &egpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_AUTO, &eauto, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_CPU, &ecpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_HETERO, &ehet, NULL, 0u) == BM_OK);

    // Accepted on GPU and AUTO (verify values via blit back to sz)
    bm_gpu_vmath *accept_engs[2] = {egpu, eauto};
    for (int ei = 0; ei < 2; ei++) {
        CHECK(bm_gpu_vmath_unary(accept_engs[ei], BM_VMATH_EXP, n,
                                 (__bridge void *)px, 0u, (__bridge void *)pz,
                                 0u, NULL) == BM_OK);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:pz sourceOffset:0 toBuffer:sz destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const float *zp = (const float *)sz.contents;
        for (size_t i = 0u; i < n; i++) {
            CHECK(ulp_f32(zp[i], (float)exp((double)xp[i])) <= 1u);
        }

        CHECK(bm_gpu_vmath_sincos(accept_engs[ei], n, (__bridge void *)px, 0u,
                                  (__bridge void *)py, 0u, (__bridge void *)pz,
                                  0u, NULL) == BM_OK);
        CHECK(bm_gpu_vmath_pow(accept_engs[ei], n, (__bridge void *)px, 0u,
                               (__bridge void *)sy, 0u, (__bridge void *)pz, 0u,
                               NULL) == BM_OK);
    }

    // Strictly rejected on EVERY active buffer slot for CPU and HETERO
    bm_gpu_vmath *reject_engs[2] = {ecpu, ehet};
    for (int ei = 0; ei < 2; ei++) {
        bm_gpu_vmath *e = reject_engs[ei];
        CHECK(bm_gpu_vmath_unary(e, BM_VMATH_EXP, n, (__bridge void *)px, 0u,
                                 (__bridge void *)sz, 0u, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_vmath_unary(e, BM_VMATH_EXP, n, (__bridge void *)sx, 0u,
                                 (__bridge void *)pz, 0u, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_vmath_sincos(e, n, (__bridge void *)px, 0u,
                                  (__bridge void *)sy, 0u, (__bridge void *)sz,
                                  0u, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_vmath_sincos(e, n, (__bridge void *)sx, 0u,
                                  (__bridge void *)py, 0u, (__bridge void *)sz,
                                  0u, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_vmath_sincos(e, n, (__bridge void *)sx, 0u,
                                  (__bridge void *)sy, 0u, (__bridge void *)pz,
                                  0u, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_vmath_pow(e, n, (__bridge void *)px, 0u,
                               (__bridge void *)sy, 0u, (__bridge void *)sz, 0u,
                               NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_vmath_pow(e, n, (__bridge void *)sx, 0u,
                               (__bridge void *)py, 0u, (__bridge void *)sz, 0u,
                               NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_vmath_pow(e, n, (__bridge void *)sx, 0u,
                               (__bridge void *)sy, 0u, (__bridge void *)pz, 0u,
                               NULL) == BM_ERR_ARG);
    }

    bm_gpu_vmath_free(egpu);
    bm_gpu_vmath_free(eauto);
    bm_gpu_vmath_free(ecpu);
    bm_gpu_vmath_free(ehet);
}

static void check_gpu_all_ops(bm_gpu_vmath *eng, id<MTLBuffer> bx,
                              id<MTLBuffer> by, id<MTLBuffer> bz, size_t off,
                              size_t n, uint64_t *rng, const char *tag)
{
    float *xp = (float *)((uint8_t *)bx.contents + off);
    float *yp = (float *)((uint8_t *)by.contents + off);
    float *zp = (float *)((uint8_t *)bz.contents + off);

    for (size_t oi = 0u; oi < 9u; oi++) {
        bm_vmath_op op = k_unary_ops[oi];
        uint64_t lim = op_ulp_limit(op);
        fill_unary_f32(op, xp, n, rng);
        CHECK(bm_gpu_vmath_unary(eng, op, n, (__bridge void *)bx, off,
                                 (__bridge void *)by, off, NULL) == BM_OK);
        uint64_t maxu = 0u;
        for (size_t i = 0u; i < n; i++) {
            uint64_t u = ulp_f32(yp[i], ref_unary_f32(op, xp[i]));
            if (u > maxu) {
                maxu = u;
            }
        }
        if (maxu > lim) {
            fprintf(stderr, "%s %s n=%zu off=%zu FAIL maxULP=%llu (lim=%llu)\n",
                    tag, k_op_names[op], n, off, (unsigned long long)maxu,
                    (unsigned long long)lim);
            g_failures++;
        }
    }

    fill_unary_f32(BM_VMATH_SINCOS, xp, n, rng);
    CHECK(bm_gpu_vmath_sincos(eng, n, (__bridge void *)bx, off,
                              (__bridge void *)by, off, (__bridge void *)bz,
                              off, NULL) == BM_OK);
    uint64_t maxs = 0u, maxc = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint64_t us = ulp_f32(yp[i], (float)sin((double)xp[i]));
        uint64_t uc = ulp_f32(zp[i], (float)cos((double)xp[i]));
        if (us > maxs) maxs = us;
        if (uc > maxc) maxc = uc;
    }
    if (maxs > 1u || maxc > 1u) {
        fprintf(stderr, "%s sincos n=%zu off=%zu FAIL (%llu, %llu)\n", tag, n,
                off, (unsigned long long)maxs, (unsigned long long)maxc);
        g_failures++;
    }

    fill_pow_f32(xp, yp, n, rng);
    CHECK(bm_gpu_vmath_pow(eng, n, (__bridge void *)bx, off,
                           (__bridge void *)by, off, (__bridge void *)bz, off,
                           NULL) == BM_OK);
    uint64_t maxp = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint64_t u = ulp_f32(zp[i], (float)pow((double)xp[i], (double)yp[i]));
        if (u > maxp) maxp = u;
    }
    if (maxp > 2u) {
        fprintf(stderr, "%s pow n=%zu off=%zu FAIL maxULP=%llu (lim=2)\n", tag,
                n, off, (unsigned long long)maxp);
        g_failures++;
    }
}

static void test_gpu_sizes_modes_and_1m_ulp(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_vmath *egpu = NULL, *ehet = NULL, *eauto = NULL, *ecpu = NULL;
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_GPU, &egpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_HETERO, &ehet, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_AUTO, &eauto, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_CPU, &ecpu, NULL, 0u) == BM_OK);

    const size_t max_n = 1000003u;
    const size_t buf_bytes = (max_n + 16u) * sizeof(float);
    id<MTLBuffer> bx = [dev newBufferWithLength:buf_bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:buf_bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bz = [dev newBufferWithLength:buf_bytes
                                        options:MTLResourceStorageModeShared];
    uint64_t rng = 0x7777aaaa1111ccccull;

    const size_t sizes[] = {
        0u, 1u, 2u, 3u, 4u, 5u, 7u, 15u, 16u, 17u,
        31u, 63u, 257u, 1025u, 65537u, 262145u,
    };
    for (size_t i = 0u; i < sizeof sizes / sizeof sizes[0]; i++) {
        check_gpu_all_ops(egpu, bx, by, bz, 0u, sizes[i], &rng, "GPU");
        check_gpu_all_ops(ehet, bx, by, bz, 0u, sizes[i], &rng, "HETERO");
        if (sizes[i] <= 65537u) {
            check_gpu_all_ops(eauto, bx, by, bz, 0u, sizes[i], &rng, "AUTO");
            check_gpu_all_ops(ecpu, bx, by, bz, 0u, sizes[i], &rng, "CPU_H");
        }
    }

    // Explicit split sweep on HETERO
    const float splits[4] = {0.25f, 0.50f, 0.80f, 1.0f};
    for (int si = 0; si < 4; si++) {
        CHECK(bm_gpu_vmath_set_split(ehet, splits[si]) == BM_OK);
        check_gpu_all_ops(ehet, bx, by, bz, 0u, 4099u, &rng, "HETERO_SPLIT");
    }
    CHECK(bm_gpu_vmath_set_split(ehet, 0.0f) == BM_OK);

    // Check gpu_ns_out reporting
    double gpu_ns = 0.0;
    CHECK(bm_gpu_vmath_unary(egpu, BM_VMATH_EXP, 65536u, (__bridge void *)bx,
                             0u, (__bridge void *)by, 0u, &gpu_ns) == BM_OK);
    CHECK(gpu_ns > 0.0);
    gpu_ns = 0.0;
    CHECK(bm_gpu_vmath_pow(ehet, 65536u, (__bridge void *)bx, 0u,
                           (__bridge void *)by, 0u, (__bridge void *)bz, 0u,
                           &gpu_ns) == BM_OK);
    CHECK(gpu_ns > 0.0);

    // Exhaustive 1,000,003 stratified + IEEE-754 special values on GPU f4, GPU f1, and HETERO
    check_gpu_all_ops(egpu, bx, by, bz, 0u, max_n, &rng, "GPU_1M_f4");
    check_gpu_all_ops(egpu, bx, by, bz, 4u, max_n, &rng, "GPU_1M_f1");
    check_gpu_all_ops(ehet, bx, by, bz, 0u, max_n, &rng, "HETERO_1M");

    bm_gpu_vmath_free(egpu);
    bm_gpu_vmath_free(ehet);
    bm_gpu_vmath_free(eauto);
    bm_gpu_vmath_free(ecpu);
}

static void test_gpu_aliasing(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_vmath *egpu = NULL, *ehet = NULL;
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_GPU, &egpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_HETERO, &ehet, NULL, 0u) == BM_OK);
    // Freeze split during bit-exact in-place vs out-of-place comparison
    CHECK(bm_gpu_vmath_set_split(ehet, 0.5f) == BM_OK);

    const size_t n = 16387u;
    const size_t bytes = n * sizeof(float);
    id<MTLBuffer> bx = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> ba = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bc = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    uint64_t rng = 0x33339999aaaabbbbull;

    bm_gpu_vmath *engs[2] = {egpu, ehet};
    for (int ei = 0; ei < 2; ei++) {
        bm_gpu_vmath *eng = engs[ei];
        for (size_t oi = 0u; oi < 9u; oi++) {
            bm_vmath_op op = k_unary_ops[oi];
            fill_unary_f32(op, (float *)bx.contents, n, &rng);
            memcpy(ba.contents, bx.contents, bytes);
            CHECK(bm_gpu_vmath_unary(eng, op, n, (__bridge void *)bx, 0u,
                                     (__bridge void *)bb, 0u, NULL) == BM_OK);
            CHECK(bm_gpu_vmath_unary(eng, op, n, (__bridge void *)ba, 0u,
                                     (__bridge void *)ba, 0u, NULL) == BM_OK);
            const float *p0 = (const float *)ba.contents;
            const float *p1 = (const float *)bb.contents;
            for (size_t i = 0u; i < n; i++) {
                CHECK(ulp_f32(p0[i], p1[i]) == 0u);
            }
        }

        fill_unary_f32(BM_VMATH_SINCOS, (float *)bx.contents, n, &rng);
        CHECK(bm_gpu_vmath_sincos(eng, n, (__bridge void *)bx, 0u,
                                  (__bridge void *)bb, 0u, (__bridge void *)bc,
                                  0u, NULL) == BM_OK);
        memcpy(ba.contents, bx.contents, bytes);
        CHECK(bm_gpu_vmath_sincos(eng, n, (__bridge void *)ba, 0u,
                                  (__bridge void *)ba, 0u, (__bridge void *)by,
                                  0u, NULL) == BM_OK);
        for (size_t i = 0u; i < n; i++) {
            CHECK(ulp_f32(((const float *)ba.contents)[i],
                          ((const float *)bb.contents)[i]) == 0u);
            CHECK(ulp_f32(((const float *)by.contents)[i],
                          ((const float *)bc.contents)[i]) == 0u);
        }
        memcpy(ba.contents, bx.contents, bytes);
        CHECK(bm_gpu_vmath_sincos(eng, n, (__bridge void *)ba, 0u,
                                  (__bridge void *)by, 0u, (__bridge void *)ba,
                                  0u, NULL) == BM_OK);
        for (size_t i = 0u; i < n; i++) {
            CHECK(ulp_f32(((const float *)by.contents)[i],
                          ((const float *)bb.contents)[i]) == 0u);
            CHECK(ulp_f32(((const float *)ba.contents)[i],
                          ((const float *)bc.contents)[i]) == 0u);
        }

        fill_pow_f32((float *)bx.contents, (float *)by.contents, n, &rng);
        CHECK(bm_gpu_vmath_pow(eng, n, (__bridge void *)bx, 0u,
                               (__bridge void *)by, 0u, (__bridge void *)bb, 0u,
                               NULL) == BM_OK);
        memcpy(ba.contents, bx.contents, bytes);
        CHECK(bm_gpu_vmath_pow(eng, n, (__bridge void *)ba, 0u,
                               (__bridge void *)by, 0u, (__bridge void *)ba, 0u,
                               NULL) == BM_OK);
        for (size_t i = 0u; i < n; i++) {
            CHECK(ulp_f32(((const float *)ba.contents)[i],
                          ((const float *)bb.contents)[i]) == 0u);
        }
        memcpy(ba.contents, by.contents, bytes);
        CHECK(bm_gpu_vmath_pow(eng, n, (__bridge void *)bx, 0u,
                               (__bridge void *)ba, 0u, (__bridge void *)ba, 0u,
                               NULL) == BM_OK);
        for (size_t i = 0u; i < n; i++) {
            CHECK(ulp_f32(((const float *)ba.contents)[i],
                          ((const float *)bb.contents)[i]) == 0u);
        }
    }

    bm_gpu_vmath_free(egpu);
    bm_gpu_vmath_free(ehet);
}

static int check_canary(const uint8_t *buf, size_t total, size_t off,
                        size_t slice_bytes)
{
    for (size_t i = 0u; i < off; i++) {
        if (buf[i] != 0xA5u) {
            return 0;
        }
    }
    for (size_t i = off + slice_bytes; i < total; i++) {
        if (buf[i] != 0xA5u) {
            return 0;
        }
    }
    return 1;
}

static void test_gpu_offsets_canaries_and_chaining(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    bm_gpu_vmath *egpu = NULL, *ehet = NULL;
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_GPU, &egpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_HETERO, &ehet, NULL, 0u) == BM_OK);

    const size_t n = 4099u;
    const size_t slice = n * sizeof(float);
    const size_t total = slice + 512u;
    const size_t offs[4] = {4u, 16u, 64u, 256u};
    id<MTLBuffer> bx = [dev newBufferWithLength:total
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:total
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bz = [dev newBufferWithLength:total
                                        options:MTLResourceStorageModeShared];
    uint64_t rng = 0xcafebabe91910001ull;

    for (int oi = 0; oi < 4; oi++) {
        size_t off = offs[oi];
        memset(bx.contents, 0xA5, total);
        memset(by.contents, 0xA5, total);
        memset(bz.contents, 0xA5, total);
        fill_unary_f32(BM_VMATH_ERF, (float *)((uint8_t *)bx.contents + off), n,
                       &rng);
        CHECK(bm_gpu_vmath_unary(egpu, BM_VMATH_ERF, n, (__bridge void *)bx,
                                 off, (__bridge void *)by, off, NULL) == BM_OK);
        CHECK(check_canary((const uint8_t *)bx.contents, total, off, slice));
        CHECK(check_canary((const uint8_t *)by.contents, total, off, slice));
        const float *xp = (const float *)((const uint8_t *)bx.contents + off);
        const float *yp = (const float *)((const uint8_t *)by.contents + off);
        for (size_t i = 0u; i < n; i++) {
            CHECK(ulp_f32(yp[i], (float)erf((double)xp[i])) <= 2u);
        }

        memset(by.contents, 0xA5, total);
        memset(bz.contents, 0xA5, total);
        fill_unary_f32(BM_VMATH_SINCOS, (float *)((uint8_t *)bx.contents + off),
                       n, &rng);
        CHECK(bm_gpu_vmath_sincos(ehet, n, (__bridge void *)bx, off,
                                  (__bridge void *)by, off, (__bridge void *)bz,
                                  off, NULL) == BM_OK);
        CHECK(check_canary((const uint8_t *)by.contents, total, off, slice));
        CHECK(check_canary((const uint8_t *)bz.contents, total, off, slice));

        memset(bz.contents, 0xA5, total);
        fill_pow_f32((float *)((uint8_t *)bx.contents + off),
                     (float *)((uint8_t *)by.contents + off), n, &rng);
        CHECK(bm_gpu_vmath_pow(ehet, n, (__bridge void *)bx, off,
                               (__bridge void *)by, off, (__bridge void *)bz,
                               off, NULL) == BM_OK);
        CHECK(check_canary((const uint8_t *)bz.contents, total, off, slice));
    }

    // Single-CB composable *_encode chaining: exp -> log -> sincos -> pow
    id<MTLBuffer> bt0 = [dev newBufferWithLength:total
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bt1 = [dev newBufferWithLength:total
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs = [dev newBufferWithLength:total
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bc = [dev newBufferWithLength:total
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:total
                                        options:MTLResourceStorageModeShared];
    const size_t chain_off = 64u;
    memset(bx.contents, 0xA5, total);
    memset(bt0.contents, 0xA5, total);
    memset(bt1.contents, 0xA5, total);
    memset(bs.contents, 0xA5, total);
    memset(bc.contents, 0xA5, total);
    memset(bo.contents, 0xA5, total);
    float *cx = (float *)((uint8_t *)bx.contents + chain_off);
    for (size_t i = 0u; i < n; i++) {
        cx[i] = rng_f32(&rng, 0.25, 1.25); // sin(x) > 0.24, cos(x) > 0.31
    }

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_vmath_unary_encode(egpu, (__bridge void *)cb, BM_VMATH_EXP, n,
                                    (__bridge void *)bx, chain_off,
                                    (__bridge void *)bt0, chain_off) == BM_OK);
    CHECK(bm_gpu_vmath_unary_encode(egpu, (__bridge void *)cb, BM_VMATH_LOG, n,
                                    (__bridge void *)bt0, chain_off,
                                    (__bridge void *)bt1, chain_off) == BM_OK);
    CHECK(bm_gpu_vmath_sincos_encode(egpu, (__bridge void *)cb, n,
                                     (__bridge void *)bt1, chain_off,
                                     (__bridge void *)bs, chain_off,
                                     (__bridge void *)bc, chain_off) == BM_OK);
    CHECK(bm_gpu_vmath_pow_encode(egpu, (__bridge void *)cb, n,
                                  (__bridge void *)bs, chain_off,
                                  (__bridge void *)bc, chain_off,
                                  (__bridge void *)bo, chain_off) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
    CHECK(check_canary((const uint8_t *)bt0.contents, total, chain_off, slice));
    CHECK(check_canary((const uint8_t *)bt1.contents, total, chain_off, slice));
    CHECK(check_canary((const uint8_t *)bs.contents, total, chain_off, slice));
    CHECK(check_canary((const uint8_t *)bc.contents, total, chain_off, slice));
    CHECK(check_canary((const uint8_t *)bo.contents, total, chain_off, slice));

    const float *outp = (const float *)((const uint8_t *)bo.contents + chain_off);
    uint64_t max_chain = 0u;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)cx[i];
        double r = pow(sin(log(exp(d))), cos(log(exp(d))));
        uint64_t u = ulp_f32(outp[i], (float)r);
        if (u > max_chain) {
            max_chain = u;
        }
    }
    CHECK(max_chain <= 6u);

    bm_gpu_vmath_free(egpu);
    bm_gpu_vmath_free(ehet);
}

static void test_gpu_mpsgraph_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_vmath *egpu = NULL;
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_GPU, &egpu, NULL, 0u) == BM_OK);

    const NSUInteger n = 4096u;
    const size_t bytes = (size_t)n * sizeof(float);
    NSArray<NSNumber *> *shape = @[ @(n) ];
    id<MTLBuffer> bx = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo0 = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo1 = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bm0 = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bm1 = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];

    uint64_t rng = 0x1020304050607080ull;
    float *xp = (float *)bx.contents;
    float *yp = (float *)by.contents;
    for (NSUInteger i = 0u; i < n; i++) {
        xp[i] = rng_f32(&rng, 0.1, 4.0);
        yp[i] = rng_f32(&rng, -2.5, 2.5);
    }

    MPSGraphTensorData *tdx =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:bx
                                                shape:shape
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdy =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:by
                                                shape:shape
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdm0 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:bm0
                                                shape:shape
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdm1 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:bm1
                                                shape:shape
                                             dataType:MPSDataTypeFloat32];

    const bm_vmath_op mps_uops[] = {
        BM_VMATH_EXP, BM_VMATH_EXP2, BM_VMATH_LOG, BM_VMATH_LOG2,
        BM_VMATH_TANH, BM_VMATH_ERF,
    };
    for (size_t oi = 0u; oi < sizeof mps_uops / sizeof mps_uops[0]; oi++) {
        bm_vmath_op op = mps_uops[oi];
        CHECK(bm_gpu_vmath_unary(egpu, op, (size_t)n, (__bridge void *)bx, 0u,
                                 (__bridge void *)bo0, 0u, NULL) == BM_OK);
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:shape
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        MPSGraphTensor *ty = nil;
        switch (op) {
        case BM_VMATH_EXP: ty = [g exponentWithTensor:tx name:nil]; break;
        case BM_VMATH_EXP2: ty = [g exponentBase2WithTensor:tx name:nil]; break;
        case BM_VMATH_LOG: ty = [g logarithmWithTensor:tx name:nil]; break;
        case BM_VMATH_LOG2: ty = [g logarithmBase2WithTensor:tx name:nil]; break;
        case BM_VMATH_TANH: ty = [g tanhWithTensor:tx name:nil]; break;
        case BM_VMATH_ERF: ty = [g erfWithTensor:tx name:nil]; break;
        default: break;
        }
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
        [g encodeToCommandBuffer:mcb
                           feeds:@{tx : tdx}
                targetOperations:nil
               resultsDictionary:@{ty : tdm0}
             executionDescriptor:nil];
        [mcb commit];
        [mcb waitUntilCompleted];
        const float *optr = (const float *)bo0.contents;
        const float *mptr = (const float *)bm0.contents;
        for (NSUInteger i = 0u; i < n; i++) {
            CHECK(ulp_f32(optr[i], mptr[i]) <= 6u);
        }
    }

    // sincos vs MPSGraph sin + cos
    CHECK(bm_gpu_vmath_sincos(egpu, (size_t)n, (__bridge void *)bx, 0u,
                              (__bridge void *)bo0, 0u, (__bridge void *)bo1,
                              0u, NULL) == BM_OK);
    {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:shape
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        MPSGraphTensor *ts = [g sinWithTensor:tx name:nil];
        MPSGraphTensor *tc = [g cosWithTensor:tx name:nil];
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
        [g encodeToCommandBuffer:mcb
                           feeds:@{tx : tdx}
                targetOperations:nil
               resultsDictionary:@{ts : tdm0, tc : tdm1}
             executionDescriptor:nil];
        [mcb commit];
        [mcb waitUntilCompleted];
        for (NSUInteger i = 0u; i < n; i++) {
            CHECK(ulp_f32(((const float *)bo0.contents)[i],
                          ((const float *)bm0.contents)[i]) <= 5u);
            CHECK(ulp_f32(((const float *)bo1.contents)[i],
                          ((const float *)bm1.contents)[i]) <= 5u);
        }
    }

    // pow vs MPSGraph powerWithPrimaryTensor
    CHECK(bm_gpu_vmath_pow(egpu, (size_t)n, (__bridge void *)bx, 0u,
                           (__bridge void *)by, 0u, (__bridge void *)bo0, 0u,
                           NULL) == BM_OK);
    {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:shape
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        MPSGraphTensor *ty = [g placeholderWithShape:shape
                                            dataType:MPSDataTypeFloat32
                                                name:@"y"];
        MPSGraphTensor *tz = [g powerWithPrimaryTensor:tx
                                       secondaryTensor:ty
                                                  name:nil];
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
        [g encodeToCommandBuffer:mcb
                           feeds:@{tx : tdx, ty : tdy}
                targetOperations:nil
               resultsDictionary:@{tz : tdm0}
             executionDescriptor:nil];
        [mcb commit];
        [mcb waitUntilCompleted];
        for (NSUInteger i = 0u; i < n; i++) {
            CHECK(ulp_f32(((const float *)bo0.contents)[i],
                          ((const float *)bm0.contents)[i]) <= 4u);
        }
    }

    bm_gpu_vmath_free(egpu);
}

typedef struct gpu_tsan_ctx {
    id<MTLDevice> dev;
    bm_gpu_vmath *shared_eng;
    bm_gpu_vmath *mode_eng;
    uint32_t tid;
    int bad;
} gpu_tsan_ctx;

static void *gpu_tsan_worker(void *arg)
{
    @autoreleasepool {
        gpu_tsan_ctx *ctx = (gpu_tsan_ctx *)arg;
        const size_t n = 8195u;
        const size_t bytes = n * sizeof(float);
        id<MTLBuffer> bx =
            [ctx->dev newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> by =
            [ctx->dev newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> bz =
            [ctx->dev newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
        uint64_t rng = 0x998877660000ull + ctx->tid * 1337ull;

        for (int iter = 0; iter < 4; iter++) {
            bm_gpu_vmath *e = (iter & 1) ? ctx->shared_eng : ctx->mode_eng;
            if (ctx->tid == 0u && iter == 1) {
                (void)bm_gpu_vmath_set_split(ctx->shared_eng, 0.65f);
            } else if (ctx->tid == 1u && iter == 2) {
                (void)bm_gpu_vmath_set_split(ctx->shared_eng, 0.0f);
            }
            bm_vmath_op uop = k_unary_ops[(ctx->tid + (uint32_t)iter) % 9u];
            uint64_t lim = op_ulp_limit(uop);
            fill_unary_f32(uop, (float *)bx.contents, n, &rng);
            if (bm_gpu_vmath_unary(e, uop, n, (__bridge void *)bx, 0u,
                                   (__bridge void *)by, 0u, NULL) != BM_OK) {
                ctx->bad = 1;
                break;
            }
            const float *xp = (const float *)bx.contents;
            const float *yp = (const float *)by.contents;
            for (size_t i = 0u; i < n; i += 32u) {
                if (ulp_f32(yp[i], ref_unary_f32(uop, xp[i])) > lim) {
                    ctx->bad = 1;
                    break;
                }
            }
            fill_unary_f32(BM_VMATH_SINCOS, (float *)bx.contents, n, &rng);
            if (bm_gpu_vmath_sincos(e, n, (__bridge void *)bx, 0u,
                                    (__bridge void *)by, 0u,
                                    (__bridge void *)bz, 0u, NULL) != BM_OK) {
                ctx->bad = 1;
                break;
            }
            fill_pow_f32((float *)bx.contents, (float *)by.contents, n, &rng);
            if (bm_gpu_vmath_pow(e, n, (__bridge void *)bx, 0u,
                                 (__bridge void *)by, 0u, (__bridge void *)bz,
                                 0u, NULL) != BM_OK) {
                ctx->bad = 1;
                break;
            }
            const float *zp = (const float *)bz.contents;
            for (size_t i = 0u; i < n; i += 32u) {
                if (ulp_f32(zp[i], (float)pow((double)xp[i], (double)yp[i])) >
                    2u) {
                    ctx->bad = 1;
                    break;
                }
            }
        }
        return NULL;
    }
}

static void test_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_vmath *shared_het = NULL;
    bm_gpu_vmath *mode_engs[4] = {NULL, NULL, NULL, NULL};
    const bm_vmath_mode modes[4] = {
        BM_VMATH_GPU, BM_VMATH_CPU, BM_VMATH_HETERO, BM_VMATH_AUTO,
    };
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_HETERO, &shared_het, NULL, 0u) == BM_OK);
    for (int i = 0; i < 4; i++) {
        CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                                  modes[i], &mode_engs[i], NULL, 0u) == BM_OK);
    }

    pthread_t th[4];
    gpu_tsan_ctx ctx[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        ctx[i].dev = dev;
        ctx[i].shared_eng = shared_het;
        ctx[i].mode_eng = mode_engs[i];
        ctx[i].tid = i;
        ctx[i].bad = 0;
        CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker, &ctx[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(ctx[i].bad == 0);
    }

    for (int i = 0; i < 4; i++) {
        bm_gpu_vmath_free(mode_engs[i]);
    }
    bm_gpu_vmath_free(shared_het);
}

#define UW_THREADS 8u
#define UW_ROUNDS 250u

typedef struct uw_ctx {
    id<MTLDevice> dev;
    bm_gpu_vmath *eng;
    uint32_t tid;
    size_t n;
    size_t stride;
    const float *gold;
    int bad;
} uw_ctx;

static uint64_t uw_seed(uint32_t tid, uint32_t round, uint32_t slot)
{
    uint64_t s = 0x6a09e667f3bcc909ull;
    s ^= (uint64_t)tid * 0x9e3779b97f4a7c15ull;
    s ^= (uint64_t)round * 0xc2b2ae3d27d4eb4full;
    s ^= (uint64_t)slot * 0x165667b19e3779f9ull;
    s ^= s >> 29;
    s *= 0x94d049bb133111ebull;
    s ^= s >> 32;
    return s;
}

static bm_vmath_op uw_unary_op(uint32_t tid, uint32_t round)
{
    return k_unary_ops[(size_t)((tid + round) % 9u)];
}

static void uw_fill(uint32_t tid, uint32_t round, size_t n, float *xu,
                    float *xs, float *xp, float *yp)
{
    uint64_t r = uw_seed(tid, round, 0u);
    fill_unary_f32(uw_unary_op(tid, round), xu, n, &r);
    r = uw_seed(tid, round, 1u);
    fill_unary_f32(BM_VMATH_SINCOS, xs, n, &r);
    r = uw_seed(tid, round, 2u);
    fill_pow_f32(xp, yp, n, &r);
}

// Alternates the timestamped and the shared-event wait paths across rounds so
// both submission shapes a caller can request are exercised concurrently.
static int uw_run(bm_gpu_vmath *eng, uint32_t tid, uint32_t round, size_t n,
                  void *xu, void *xs, void *xp, void *yp, void *uo, void *so,
                  void *co, void *po)
{
    double tu = 0.0;
    double ts = 0.0;
    double tp = 0.0;
    if (bm_gpu_vmath_unary(eng, uw_unary_op(tid, round), n, xu, 0u, uo, 0u,
                           (round & 1u) ? NULL : &tu) != BM_OK) {
        return 1;
    }
    if (bm_gpu_vmath_sincos(eng, n, xs, 0u, so, 0u, co, 0u,
                            (round & 2u) ? &ts : NULL) != BM_OK) {
        return 1;
    }
    if (bm_gpu_vmath_pow(eng, n, xp, 0u, yp, 0u, po, 0u,
                         (round & 1u) ? &tp : NULL) != BM_OK) {
        return 1;
    }
    return 0;
}

static int uw_differs(const char *what, uint32_t tid, uint32_t round,
                      const float *got, const float *want, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (ulp_f32(got[i], want[i]) != 0u) {
            fprintf(stderr,
                    "shared-engine %s mismatch: caller %u round %u index %zu "
                    "got %.9g serial %.9g\n",
                    what, tid, round, i, (double)got[i], (double)want[i]);
            return 1;
        }
    }
    return 0;
}

static void *uw_worker(void *arg)
{
    @autoreleasepool {
        uw_ctx *c = (uw_ctx *)arg;
        const size_t bytes = c->n * sizeof(float);
        const MTLResourceOptions opt = MTLResourceStorageModeShared;
        id<MTLBuffer> xu = [c->dev newBufferWithLength:bytes options:opt];
        id<MTLBuffer> xs = [c->dev newBufferWithLength:bytes options:opt];
        id<MTLBuffer> xp = [c->dev newBufferWithLength:bytes options:opt];
        id<MTLBuffer> yp = [c->dev newBufferWithLength:bytes options:opt];
        id<MTLBuffer> uo = [c->dev newBufferWithLength:bytes options:opt];
        id<MTLBuffer> so = [c->dev newBufferWithLength:bytes options:opt];
        id<MTLBuffer> co = [c->dev newBufferWithLength:bytes options:opt];
        id<MTLBuffer> po = [c->dev newBufferWithLength:bytes options:opt];
        if (xu == nil || xs == nil || xp == nil || yp == nil || uo == nil ||
            so == nil || co == nil || po == nil) {
            c->bad = 1;
            return NULL;
        }
        for (uint32_t round = 0u; round < UW_ROUNDS; round++) {
            uw_fill(c->tid, round, c->n, (float *)xu.contents,
                    (float *)xs.contents, (float *)xp.contents,
                    (float *)yp.contents);
            if (uw_run(c->eng, c->tid, round, c->n, (__bridge void *)xu,
                       (__bridge void *)xs, (__bridge void *)xp,
                       (__bridge void *)yp, (__bridge void *)uo,
                       (__bridge void *)so, (__bridge void *)co,
                       (__bridge void *)po) != 0) {
                c->bad = 1;
                return NULL;
            }
            const float *g = c->gold + (size_t)round * 4u * c->stride;
            if (uw_differs("unary", c->tid, round, (const float *)uo.contents,
                           g, c->n) ||
                uw_differs("sin", c->tid, round, (const float *)so.contents,
                           g + c->stride, c->n) ||
                uw_differs("cos", c->tid, round, (const float *)co.contents,
                           g + 2u * c->stride, c->n) ||
                uw_differs("pow", c->tid, round, (const float *)po.contents,
                           g + 3u * c->stride, c->n)) {
                c->bad = 1;
                return NULL;
            }
        }
        return NULL;
    }
}

// Every caller on one BM_VMATH_GPU engine must see exactly the result the same
// engine produces when the calls are made one at a time: same inputs, same
// pipeline, so same bits.
static void test_gpu_shared_engine_concurrency(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    const uint32_t threads = UW_THREADS;
    const uint32_t rounds = UW_ROUNDS;
    const size_t max_n = 1024u + 128u * (size_t)(threads - 1u);
    const size_t max_bytes = max_n * sizeof(float);
    const MTLResourceOptions opt = MTLResourceStorageModeShared;

    bm_gpu_vmath *eng = NULL;
    CHECK(bm_gpu_vmath_create((__bridge void *)dev, (__bridge void *)q,
                              BM_VMATH_GPU, &eng, NULL, 0u) == BM_OK);
    if (eng == NULL) {
        return;
    }

    float *gold = (float *)calloc(
        (size_t)threads * (size_t)rounds * 4u * max_n, sizeof(float));
    CHECK(gold != NULL);
    if (gold == NULL) {
        bm_gpu_vmath_free(eng);
        return;
    }

    id<MTLBuffer> gx = nil;
    id<MTLBuffer> gs_in = nil;
    id<MTLBuffer> gp = nil;
    id<MTLBuffer> gq = nil;
    id<MTLBuffer> gu = nil;
    id<MTLBuffer> gs = nil;
    id<MTLBuffer> gc = nil;
    id<MTLBuffer> go = nil;

    @autoreleasepool {
        gx = [dev newBufferWithLength:max_bytes options:opt];
        gs_in = [dev newBufferWithLength:max_bytes options:opt];
        gp = [dev newBufferWithLength:max_bytes options:opt];
        gq = [dev newBufferWithLength:max_bytes options:opt];
        gu = [dev newBufferWithLength:max_bytes options:opt];
        gs = [dev newBufferWithLength:max_bytes options:opt];
        gc = [dev newBufferWithLength:max_bytes options:opt];
        go = [dev newBufferWithLength:max_bytes options:opt];
        CHECK(gx != nil && gs_in != nil && gp != nil && gq != nil &&
              gu != nil && gs != nil && gc != nil && go != nil);
        if (gx == nil || gs_in == nil || gp == nil || gq == nil || gu == nil ||
            gs == nil || gc == nil || go == nil) {
            free(gold);
            bm_gpu_vmath_free(eng);
            return;
        }

        for (uint32_t t = 0u; t < threads; t++) {
            const size_t n = 1024u + 128u * (size_t)t;
            float *g = gold + (size_t)t * (size_t)rounds * 4u * max_n;
            for (uint32_t r = 0u; r < rounds; r++) {
                uw_fill(t, r, n, (float *)gx.contents,
                        (float *)gs_in.contents, (float *)gp.contents,
                        (float *)gq.contents);
                CHECK(uw_run(eng, t, r, n, (__bridge void *)gx,
                             (__bridge void *)gs_in, (__bridge void *)gp,
                             (__bridge void *)gq, (__bridge void *)gu,
                             (__bridge void *)gs, (__bridge void *)gc,
                             (__bridge void *)go) == 0);
                float *dst = g + (size_t)r * 4u * max_n;
                memcpy(dst, gu.contents, n * sizeof(float));
                memcpy(dst + max_n, gs.contents, n * sizeof(float));
                memcpy(dst + 2u * max_n, gc.contents, n * sizeof(float));
                memcpy(dst + 3u * max_n, go.contents, n * sizeof(float));
            }
        }

        pthread_t th[UW_THREADS];
        uw_ctx ctx[UW_THREADS];
        int created[UW_THREADS];
        uint32_t started = 0u;
        for (uint32_t t = 0u; t < threads; t++) {
            ctx[t].dev = dev;
            ctx[t].eng = eng;
            ctx[t].tid = t;
            ctx[t].n = 1024u + 128u * (size_t)t;
            ctx[t].stride = max_n;
            ctx[t].gold = gold + (size_t)t * (size_t)rounds * 4u * max_n;
            ctx[t].bad = 0;
            created[t] = (pthread_create(&th[t], NULL, uw_worker, &ctx[t]) == 0);
            CHECK(created[t]);
            if (created[t]) {
                started++;
            }
        }
        for (uint32_t t = 0u; t < threads; t++) {
            if (!created[t]) {
                continue;
            }
            CHECK(pthread_join(th[t], NULL) == 0);
            CHECK(ctx[t].bad == 0);
        }
        CHECK(started == threads);
        printf("shared-engine concurrency: %u callers x %u rounds x 3 ops = "
               "%u calls on one engine, every element matched the serial "
               "result\n",
               (unsigned)threads, (unsigned)rounds,
               (unsigned)(threads * rounds * 3u));
    }

    free(gold);
    bm_gpu_vmath_free(eng);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            test_supports_and_cpu_validation();
            test_cpu_odd_sizes_and_1m_ulp();
            test_cpu_aliasing();
            test_cpu_vforce_parity();
            test_cpu_tsan_stress();
        } else {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            CHECK(dev != nil);
            if (dev != nil) {
                id<MTLCommandQueue> q = [dev newCommandQueue];
                CHECK(q != nil);
                if (q != nil) {
                    test_gpu_validation(dev, q);
                    test_gpu_private_buffers(dev, q);
                    test_gpu_sizes_modes_and_1m_ulp(dev, q);
                    test_gpu_aliasing(dev, q);
                    test_gpu_offsets_canaries_and_chaining(dev, q);
                    test_gpu_mpsgraph_parity(dev, q);
                    test_gpu_tsan_stress(dev, q);
                    test_gpu_shared_engine_concurrency(dev, q);
                }
            }
        }
        if (g_failures != 0) {
            fprintf(stderr, "test_vmath (%s): %d failure(s)\n",
                    run_hw ? "hw" : "cpu", g_failures);
            return 1;
        }
        printf("test_vmath (%s): OK\n", run_hw ? "hw" : "cpu");
        return 0;
    }
}
