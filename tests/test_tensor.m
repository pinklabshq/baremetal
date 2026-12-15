// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/tensor.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_sym(uint64_t *s)
{
    return ((double)(splitmix64(s) >> 11) * 0x1.0p-53) * 2.0 - 1.0;
}

static inline float f16_to_f32(uint16_t h)
{
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
}

static inline uint16_t f32_to_f16(float f)
{
    return vget_lane_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(f))), 0);
}

static void fill_f32(float *p, size_t n, uint64_t seed)
{
    uint64_t s = seed | 1ull;
    for (size_t i = 0u; i < n; i++) {
        p[i] = (float)(rng_sym(&s) * 1.5);
    }
}

static void fill_f16(uint16_t *p, size_t n, uint64_t seed)
{
    uint64_t s = seed | 1ull;
    for (size_t i = 0u; i < n; i++) {
        p[i] = f32_to_f16((float)(rng_sym(&s) * 1.25));
    }
}

static void fill_f64(double *p, size_t n, uint64_t seed)
{
    uint64_t s = seed | 1ull;
    for (size_t i = 0u; i < n; i++) {
        p[i] = rng_sym(&s) * 1.5;
    }
}

// ---------------------------------------------------------------------------
// Pure-Double Reference Implementations
// ---------------------------------------------------------------------------

static void ref_permute_bytes(const bm_tensor_permute_desc *d,
                              const uint8_t *in, uint8_t *out, size_t eb)
{
    const uint32_t nd = d->ndim;
    int has_in = 0, has_out = 0;
    for (uint32_t i = 0u; i < nd; i++) {
        if (d->in_strides[i] != 0ull) {
            has_in = 1;
        }
        if (d->out_strides[i] != 0ull) {
            has_out = 1;
        }
    }
    uint64_t is[8], os[8];
    uint32_t oshp[8];
    if (!has_in) {
        uint64_t s = 1ull;
        for (uint32_t i = nd; i > 0u; i--) {
            is[i - 1u] = s;
            s *= d->shape[i - 1u];
        }
    } else {
        for (uint32_t i = 0u; i < nd; i++) {
            is[i] = d->in_strides[i];
        }
    }
    uint64_t total = 1ull;
    for (uint32_t i = 0u; i < nd; i++) {
        oshp[i] = d->shape[d->perm[i]];
        total *= oshp[i];
    }
    if (!has_out) {
        uint64_t s = 1ull;
        for (uint32_t i = nd; i > 0u; i--) {
            os[i - 1u] = s;
            s *= oshp[i - 1u];
        }
    } else {
        for (uint32_t i = 0u; i < nd; i++) {
            os[i] = d->out_strides[i];
        }
    }
    for (uint64_t idx = 0ull; idx < total; idx++) {
        uint64_t rem = idx, io = 0ull, oo = 0ull;
        for (int ax = (int)nd - 1; ax >= 0; ax--) {
            uint64_t c = rem % oshp[ax];
            rem /= oshp[ax];
            io += c * is[d->perm[ax]];
            oo += c * os[ax];
        }
        memcpy(out + (size_t)oo * eb, in + (size_t)io * eb, eb);
    }
}

static int check_bmm_ref_f32(const bm_tensor_bmm_desc *d, const float *a,
                             const float *b, const float *c_init,
                             const float *got)
{
    const uint32_t ta = d->trans_a != 0u;
    const uint32_t tb = d->trans_b != 0u;
    const uint32_t lda = d->lda ? d->lda : (ta ? d->m : d->k);
    const uint32_t ldb = d->ldb ? d->ldb : (tb ? d->k : d->n);
    const uint32_t ldc = d->ldc ? d->ldc : d->n;
    const uint64_t sc =
        (d->batch > 1u && d->stride_c == 0ull) ? (uint64_t)d->m * ldc : d->stride_c;
    const double u_acc = ldexp(1.0, -24);
    for (uint32_t bi = 0u; bi < d->batch; bi++) {
        const float *ab = a + bi * d->stride_a;
        const float *bb = b + bi * d->stride_b;
        const float *c0 = c_init ? (c_init + bi * sc) : NULL;
        const float *gb = got + bi * sc;
        for (uint32_t i = 0u; i < d->m; i++) {
            for (uint32_t j = 0u; j < d->n; j++) {
                double sum = 0.0, abssum = 0.0;
                for (uint32_t p = 0u; p < d->k; p++) {
                    double av = ta ? (double)ab[(size_t)p * lda + i]
                                   : (double)ab[(size_t)i * lda + p];
                    double bv = tb ? (double)bb[(size_t)j * ldb + p]
                                   : (double)bb[(size_t)p * ldb + j];
                    double pr = av * bv;
                    sum += pr;
                    abssum += fabs(pr);
                }
                double ci = (d->beta != 0.0 && c0 != NULL)
                                ? (double)c0[(size_t)i * ldc + j]
                                : 0.0;
                double ref = d->alpha * sum + d->beta * ci;
                double tol = ((double)d->k + 3.0) * u_acc *
                                 (fabs(d->alpha) * abssum + fabs(d->beta * ci)) +
                             2.0 * u_acc * fabs(ref) + 1e-6;
                float gv = gb[(size_t)i * ldc + j];
                if (!isfinite(gv) || fabs((double)gv - ref) > tol) {
                    fprintf(stderr,
                            "bmm_f32 mismatch b=%u (%u,%u): got=%.8g ref=%.8g "
                            "err=%.3e tol=%.3e\n",
                            bi, i, j, gv, ref, fabs((double)gv - ref), tol);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int check_bmm_ref_f16(const bm_tensor_bmm_desc *d, const uint16_t *a,
                             const uint16_t *b, const uint16_t *c_init,
                             const uint16_t *got)
{
    const uint32_t ta = d->trans_a != 0u;
    const uint32_t tb = d->trans_b != 0u;
    const uint32_t lda = d->lda ? d->lda : (ta ? d->m : d->k);
    const uint32_t ldb = d->ldb ? d->ldb : (tb ? d->k : d->n);
    const uint32_t ldc = d->ldc ? d->ldc : d->n;
    const uint64_t sc =
        (d->batch > 1u && d->stride_c == 0ull) ? (uint64_t)d->m * ldc : d->stride_c;
    const double u_acc = ldexp(1.0, -24);
    const double u_out = ldexp(1.0, -11);
    for (uint32_t bi = 0u; bi < d->batch; bi++) {
        const uint16_t *ab = a + bi * d->stride_a;
        const uint16_t *bb = b + bi * d->stride_b;
        const uint16_t *c0 = c_init ? (c_init + bi * sc) : NULL;
        const uint16_t *gb = got + bi * sc;
        for (uint32_t i = 0u; i < d->m; i++) {
            for (uint32_t j = 0u; j < d->n; j++) {
                double sum = 0.0, abssum = 0.0;
                for (uint32_t p = 0u; p < d->k; p++) {
                    double av = f16_to_f32(ta ? ab[(size_t)p * lda + i]
                                              : ab[(size_t)i * lda + p]);
                    double bv = f16_to_f32(tb ? bb[(size_t)j * ldb + p]
                                              : bb[(size_t)p * ldb + j]);
                    double pr = av * bv;
                    sum += pr;
                    abssum += fabs(pr);
                }
                double ci = (d->beta != 0.0 && c0 != NULL)
                                ? (double)f16_to_f32(c0[(size_t)i * ldc + j])
                                : 0.0;
                double ref = d->alpha * sum + d->beta * ci;
                double tol = ((double)d->k + 3.0) * u_acc *
                                 (fabs(d->alpha) * abssum + fabs(d->beta * ci)) +
                             u_out * fabs(ref) + ldexp(1.0, -24);
                float gv = f16_to_f32(gb[(size_t)i * ldc + j]);
                if (!isfinite(gv) || fabs((double)gv - ref) > tol) {
                    fprintf(stderr,
                            "bmm_f16 mismatch b=%u (%u,%u): got=%.8g ref=%.8g "
                            "err=%.3e tol=%.3e\n",
                            bi, i, j, gv, ref, fabs((double)gv - ref), tol);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int check_bmm_ref_f64(const bm_tensor_bmm_desc *d, const double *a,
                             const double *b, const double *c_init,
                             const double *got)
{
    const uint32_t ta = d->trans_a != 0u;
    const uint32_t tb = d->trans_b != 0u;
    const uint32_t lda = d->lda ? d->lda : (ta ? d->m : d->k);
    const uint32_t ldb = d->ldb ? d->ldb : (tb ? d->k : d->n);
    const uint32_t ldc = d->ldc ? d->ldc : d->n;
    const uint64_t sc =
        (d->batch > 1u && d->stride_c == 0ull) ? (uint64_t)d->m * ldc : d->stride_c;
    const double u_acc = ldexp(1.0, -53);
    for (uint32_t bi = 0u; bi < d->batch; bi++) {
        const double *ab = a + bi * d->stride_a;
        const double *bb = b + bi * d->stride_b;
        const double *c0 = c_init ? (c_init + bi * sc) : NULL;
        const double *gb = got + bi * sc;
        for (uint32_t i = 0u; i < d->m; i++) {
            for (uint32_t j = 0u; j < d->n; j++) {
                double sum = 0.0, abssum = 0.0;
                for (uint32_t p = 0u; p < d->k; p++) {
                    double av = ta ? ab[(size_t)p * lda + i]
                                   : ab[(size_t)i * lda + p];
                    double bv = tb ? bb[(size_t)j * ldb + p]
                                   : bb[(size_t)p * ldb + j];
                    double pr = av * bv;
                    sum += pr;
                    abssum += fabs(pr);
                }
                double ci = (d->beta != 0.0 && c0 != NULL)
                                ? c0[(size_t)i * ldc + j]
                                : 0.0;
                double ref = d->alpha * sum + d->beta * ci;
                double tol = ((double)d->k + 4.0) * 2.0 * u_acc *
                                 (fabs(d->alpha) * abssum + fabs(d->beta * ci)) +
                             4.0 * u_acc * fabs(ref) + 1e-13;
                double gv = gb[(size_t)i * ldc + j];
                if (!isfinite(gv) || fabs(gv - ref) > tol) {
                    fprintf(stderr,
                            "bmm_f64 mismatch b=%u (%u,%u): got=%.15g ref=%.15g "
                            "err=%.3e tol=%.3e\n",
                            bi, i, j, gv, ref, fabs(gv - ref), tol);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int check_contract_ref(const bm_tensor_contract_desc *d, int is_f64,
                              const void *a, const void *b, const void *c_init,
                              const void *got)
{
    uint32_t u_lbl[24], u_ext[24];
    uint32_t nu = 0u;
    int a_map[8], b_map[8], c_map[8];
    for (uint32_t i = 0u; i < d->ndim_a; i++) {
        u_lbl[nu] = d->axes_a[i];
        u_ext[nu] = d->shape_a[i];
        a_map[i] = (int)nu++;
    }
    for (uint32_t j = 0u; j < d->ndim_b; j++) {
        int found = -1;
        for (uint32_t u = 0u; u < nu; u++) {
            if (u_lbl[u] == d->axes_b[j]) {
                found = (int)u;
                break;
            }
        }
        if (found < 0) {
            found = (int)nu;
            u_lbl[nu] = d->axes_b[j];
            u_ext[nu] = d->shape_b[j];
            nu++;
        }
        b_map[j] = found;
    }
    uint32_t c_shp[8] = {0};
    uint64_t c_tot = 1ull;
    uint8_t in_c[24] = {0};
    for (uint32_t l = 0u; l < d->ndim_c; l++) {
        int found = -1;
        for (uint32_t u = 0u; u < nu; u++) {
            if (u_lbl[u] == d->axes_c[l]) {
                found = (int)u;
                break;
            }
        }
        c_map[l] = found;
        in_c[found] = 1u;
        c_shp[l] = u_ext[found];
        c_tot *= c_shp[l];
    }
    uint32_t k_u[24], nk = 0u;
    uint64_t k_tot = 1ull;
    for (uint32_t u = 0u; u < nu; u++) {
        if (!in_c[u]) {
            k_u[nk++] = u;
            k_tot *= u_ext[u];
        }
    }
    uint64_t as[8], bs[8];
    uint64_t st = 1ull;
    for (uint32_t i = d->ndim_a; i > 0u; i--) {
        as[i - 1u] = st;
        st *= d->shape_a[i - 1u];
    }
    st = 1ull;
    for (uint32_t j = d->ndim_b; j > 0u; j--) {
        bs[j - 1u] = st;
        st *= d->shape_b[j - 1u];
    }

    const double u_acc = is_f64 ? ldexp(1.0, -53) : ldexp(1.0, -24);
    for (uint64_t ci = 0ull; ci < c_tot; ci++) {
        uint32_t coord[24] = {0};
        uint64_t rem = ci;
        for (int l = (int)d->ndim_c - 1; l >= 0; l--) {
            coord[c_map[l]] = (uint32_t)(rem % c_shp[l]);
            rem /= c_shp[l];
        }
        double sum = 0.0, abssum = 0.0;
        for (uint64_t ki = 0ull; ki < k_tot; ki++) {
            uint64_t kr = ki;
            for (int t = (int)nk - 1; t >= 0; t--) {
                coord[k_u[t]] = (uint32_t)(kr % u_ext[k_u[t]]);
                kr /= u_ext[k_u[t]];
            }
            uint64_t ao = 0ull, bo = 0ull;
            for (uint32_t i = 0u; i < d->ndim_a; i++) {
                ao += (uint64_t)coord[a_map[i]] * as[i];
            }
            for (uint32_t j = 0u; j < d->ndim_b; j++) {
                bo += (uint64_t)coord[b_map[j]] * bs[j];
            }
            double av = is_f64 ? ((const double *)a)[ao]
                               : (double)((const float *)a)[ao];
            double bv = is_f64 ? ((const double *)b)[bo]
                               : (double)((const float *)b)[bo];
            sum += av * bv;
            abssum += fabs(av * bv);
        }
        double c0 = 0.0;
        if (d->beta != 0.0 && c_init != NULL) {
            c0 = is_f64 ? ((const double *)c_init)[ci]
                        : (double)((const float *)c_init)[ci];
        }
        double ref = d->alpha * sum + d->beta * c0;
        double gv = is_f64 ? ((const double *)got)[ci]
                           : (double)((const float *)got)[ci];
        double tol = ((double)k_tot + 4.0) * 2.0 * u_acc *
                         (fabs(d->alpha) * abssum + fabs(d->beta * c0)) +
                     4.0 * u_acc * fabs(ref) + (is_f64 ? 1e-13 : 1e-6);
        if (!isfinite(gv) || fabs(gv - ref) > tol) {
            fprintf(stderr,
                    "contract mismatch idx=%llu: got=%.12g ref=%.12g "
                    "err=%.3e tol=%.3e\n",
                    (unsigned long long)ci, gv, ref, fabs(gv - ref), tol);
            return 0;
        }
    }
    return 1;
}

static int check_ttm_ref_f32(const bm_tensor_ttm_desc *d, const float *x,
                             const float *u, const float *got)
{
    uint64_t outer = 1ull, inner = 1ull;
    for (uint32_t i = 0u; i < d->ndim; i++) {
        if (i < d->mode) {
            outer *= d->shape[i];
        } else if (i > d->mode) {
            inner *= d->shape[i];
        }
    }
    const uint32_t K = d->shape[d->mode];
    const uint32_t R = d->rank;
    const double u_acc = ldexp(1.0, -24);
    for (uint64_t o = 0ull; o < outer; o++) {
        for (uint32_t r = 0u; r < R; r++) {
            for (uint64_t j = 0ull; j < inner; j++) {
                double sum = 0.0, abssum = 0.0;
                for (uint32_t k = 0u; k < K; k++) {
                    double pr = (double)u[(size_t)r * K + k] *
                                (double)x[(o * K + k) * inner + j];
                    sum += pr;
                    abssum += fabs(pr);
                }
                float gv = got[(o * R + r) * inner + j];
                double tol = ((double)K + 3.0) * u_acc * abssum +
                             2.0 * u_acc * fabs(sum) + 1e-6;
                if (!isfinite(gv) || fabs((double)gv - sum) > tol) {
                    fprintf(stderr,
                            "ttm mismatch (%llu,%u,%llu): got=%.8g ref=%.8g "
                            "err=%.3e tol=%.3e\n",
                            (unsigned long long)o, r, (unsigned long long)j, gv,
                            sum, fabs((double)gv - sum), tol);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int check_mttkrp_ref_f32(const bm_tensor_mttkrp_desc *d, const float *x,
                                const float *f1, const float *f2,
                                const float *got)
{
    const uint32_t d0 = d->dim0, d1 = d->dim1, d2 = d->dim2, R = d->rank;
    const double u_acc = ldexp(1.0, -24);
    if (d->mode == 0u) {
        for (uint32_t i = 0u; i < d0; i++) {
            for (uint32_t r = 0u; r < R; r++) {
                double sum = 0.0, abssum = 0.0;
                for (uint32_t j = 0u; j < d1; j++) {
                    double bj = f1[(size_t)j * R + r];
                    for (uint32_t k = 0u; k < d2; k++) {
                        double pr = (double)x[((size_t)i * d1 + j) * d2 + k] *
                                    bj * (double)f2[(size_t)k * R + r];
                        sum += pr;
                        abssum += fabs(pr);
                    }
                }
                double tol = ((double)d1 + (double)d2 + 6.0) * u_acc * abssum +
                             4.0 * u_acc * fabs(sum) + 1e-5;
                float gv = got[(size_t)i * R + r];
                if (!isfinite(gv) || fabs((double)gv - sum) > tol) {
                    fprintf(stderr,
                            "mttkrp m0 mismatch (%u,%u): got=%.8g ref=%.8g "
                            "err=%.3e tol=%.3e\n",
                            i, r, gv, sum, fabs((double)gv - sum), tol);
                    return 0;
                }
            }
        }
    } else if (d->mode == 1u) {
        for (uint32_t j = 0u; j < d1; j++) {
            for (uint32_t r = 0u; r < R; r++) {
                double sum = 0.0, abssum = 0.0;
                for (uint32_t i = 0u; i < d0; i++) {
                    double ai = f1[(size_t)i * R + r];
                    for (uint32_t k = 0u; k < d2; k++) {
                        double pr = (double)x[((size_t)i * d1 + j) * d2 + k] *
                                    ai * (double)f2[(size_t)k * R + r];
                        sum += pr;
                        abssum += fabs(pr);
                    }
                }
                double tol = ((double)d0 + (double)d2 + 6.0) * u_acc * abssum +
                             4.0 * u_acc * fabs(sum) + 1e-5;
                float gv = got[(size_t)j * R + r];
                if (!isfinite(gv) || fabs((double)gv - sum) > tol) {
                    fprintf(stderr,
                            "mttkrp m1 mismatch (%u,%u): got=%.8g ref=%.8g "
                            "err=%.3e tol=%.3e\n",
                            j, r, gv, sum, fabs((double)gv - sum), tol);
                    return 0;
                }
            }
        }
    } else {
        for (uint32_t k = 0u; k < d2; k++) {
            for (uint32_t r = 0u; r < R; r++) {
                double sum = 0.0, abssum = 0.0;
                for (uint32_t i = 0u; i < d0; i++) {
                    double ai = f1[(size_t)i * R + r];
                    for (uint32_t j = 0u; j < d1; j++) {
                        double pr = (double)x[((size_t)i * d1 + j) * d2 + k] *
                                    ai * (double)f2[(size_t)j * R + r];
                        sum += pr;
                        abssum += fabs(pr);
                    }
                }
                double tol = ((double)d0 + (double)d1 + 6.0) * u_acc * abssum +
                             4.0 * u_acc * fabs(sum) + 1e-5;
                float gv = got[(size_t)k * R + r];
                if (!isfinite(gv) || fabs((double)gv - sum) > tol) {
                    fprintf(stderr,
                            "mttkrp m2 mismatch (%u,%u): got=%.8g ref=%.8g "
                            "err=%.3e tol=%.3e\n",
                            k, r, gv, sum, fabs((double)gv - sum), tol);
                    return 0;
                }
            }
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Non-HW Tests (Validation, CPU Engines, & 4-Thread CPU TSan Stress)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_tensor_permute_desc_check(NULL) == BM_ERR_ARG);
    bm_tensor_permute_desc pd = {0};
    CHECK(bm_tensor_permute_desc_check(&pd) == BM_ERR_ARG);
    pd.ndim = 9u;
    CHECK(bm_tensor_permute_desc_check(&pd) == BM_ERR_ARG);
    pd.ndim = 2u;
    pd.shape[0] = 3u;
    pd.shape[1] = 4u;
    pd.perm[0] = 0u;
    pd.perm[1] = 0u; // duplicate perm
    CHECK(bm_tensor_permute_desc_check(&pd) == BM_ERR_ARG);
    pd.perm[1] = 2u; // out of range
    CHECK(bm_tensor_permute_desc_check(&pd) == BM_ERR_ARG);
    pd.perm[0] = 1u;
    pd.perm[1] = 0u;
    CHECK(bm_tensor_permute_desc_check(&pd) == BM_OK);
    // Non-injective output strides: shape [4,3], strides [2,4] aliases (2,0)==(0,1)
    pd.out_strides[0] = 2u;
    pd.out_strides[1] = 4u;
    CHECK(bm_tensor_permute_desc_check(&pd) == BM_ERR_ARG);
    pd.out_strides[0] = 0u;
    pd.out_strides[1] = 0u;

    float dummy[32] = {0};
    CHECK(bm_cpu_tensor_permute_f32(&pd, NULL, dummy, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_tensor_permute_f32(&pd, dummy, dummy, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_tensor_permute_f32(&pd, dummy, dummy + 16,
                                    BM_TENSOR_MAX_THREADS + 1u) == BM_ERR_RANGE);

    bm_tensor_bmm_desc bd = {0};
    CHECK(bm_tensor_bmm_desc_check(&bd) == BM_ERR_ARG);
    bd.batch = 2u;
    bd.m = 4u;
    bd.n = 4u;
    bd.k = 4u;
    bd.alpha = NAN;
    CHECK(bm_tensor_bmm_desc_check(&bd) == BM_ERR_ARG);
    bd.alpha = 1.0;
    bd.lda = 2u; // < k
    CHECK(bm_tensor_bmm_desc_check(&bd) == BM_ERR_ARG);
    bd.lda = 0u;
    bd.stride_c = 8u; // < m*ldc overlap
    CHECK(bm_tensor_bmm_desc_check(&bd) == BM_ERR_ARG);
    bd.stride_c = 16u;
    CHECK(bm_tensor_bmm_desc_check(&bd) == BM_OK);

    bm_tensor_contract_desc cd = {0};
    cd.ndim_a = 2u;
    cd.ndim_b = 2u;
    cd.ndim_c = 2u;
    cd.shape_a[0] = 4u;
    cd.shape_a[1] = 5u;
    cd.shape_b[0] = 6u; // mismatch on j!
    cd.shape_b[1] = 7u;
    cd.axes_a[0] = 'i';
    cd.axes_a[1] = 'j';
    cd.axes_b[0] = 'j';
    cd.axes_b[1] = 'k';
    cd.axes_c[0] = 'i';
    cd.axes_c[1] = 'k';
    cd.alpha = 1.0;
    CHECK(bm_tensor_contract_desc_check(&cd) == BM_ERR_ARG);
    cd.shape_b[0] = 5u;
    cd.contract_axes = 2u; // wrong explicit count
    CHECK(bm_tensor_contract_desc_check(&cd) == BM_ERR_ARG);
    cd.contract_axes = 1u;
    CHECK(bm_tensor_contract_desc_check(&cd) == BM_OK);

    bm_tensor_ttm_desc td = {.ndim = 3u, .shape = {4u, 5u, 6u}, .mode = 3u, .rank = 2u};
    CHECK(bm_tensor_ttm_desc_check(&td) == BM_ERR_ARG);
    td.mode = 1u;
    CHECK(bm_tensor_ttm_desc_check(&td) == BM_OK);

    bm_tensor_mttkrp_desc md = {4u, 5u, 6u, 3u, 3u};
    CHECK(bm_tensor_mttkrp_desc_check(&md) == BM_ERR_ARG);
    md.mode = 2u;
    CHECK(bm_tensor_mttkrp_desc_check(&md) == BM_OK);
}

static void check_one_permute(const bm_tensor_permute_desc *d, uint64_t seed)
{
    uint64_t in_e = 0ull, out_e = 0ull;
    CHECK(bm_tensor_permute_spans(d, &in_e, &out_e) == BM_OK);

    // FP32
    float *in32 = (float *)malloc((size_t)in_e * 4u);
    float *out32 = (float *)malloc((size_t)out_e * 4u);
    float *ref32 = (float *)malloc((size_t)out_e * 4u);
    fill_f32(in32, (size_t)in_e, seed);
    memset(out32, 0xA5, (size_t)out_e * 4u);
    memset(ref32, 0xA5, (size_t)out_e * 4u);
    CHECK(bm_cpu_tensor_permute_f32(d, in32, out32, 0u) == BM_OK);
    ref_permute_bytes(d, (const uint8_t *)in32, (uint8_t *)ref32, 4u);
    CHECK(memcmp(out32, ref32, (size_t)out_e * 4u) == 0);

    // Inverse bijection check when tightly packed
    int packed = 1;
    for (uint32_t i = 0u; i < d->ndim; i++) {
        if (d->in_strides[i] != 0ull || d->out_strides[i] != 0ull) {
            packed = 0;
        }
    }
    if (packed) {
        bm_tensor_permute_desc inv = {0};
        inv.ndim = d->ndim;
        for (uint32_t i = 0u; i < d->ndim; i++) {
            inv.shape[i] = d->shape[d->perm[i]];
            inv.perm[d->perm[i]] = i;
        }
        float *back32 = (float *)malloc((size_t)in_e * 4u);
        CHECK(bm_cpu_tensor_permute_f32(&inv, out32, back32, 0u) == BM_OK);
        CHECK(memcmp(back32, in32, (size_t)in_e * 4u) == 0);
        free(back32);
    }
    free(in32);
    free(out32);
    free(ref32);

    // FP16 (with special bit patterns: -0.0, subnormal, NaN)
    uint16_t *in16 = (uint16_t *)malloc((size_t)in_e * 2u);
    uint16_t *out16 = (uint16_t *)malloc((size_t)out_e * 2u);
    uint16_t *ref16 = (uint16_t *)malloc((size_t)out_e * 2u);
    fill_f16(in16, (size_t)in_e, seed + 17ull);
    if (in_e >= 4u) {
        in16[0] = 0x8000u; // -0.0
        in16[1] = 0x0001u; // min subnormal
        in16[2] = 0x7E01u; // quiet NaN payload
        in16[3] = 0xFC00u; // -Inf
    }
    memset(out16, 0xA5, (size_t)out_e * 2u);
    memset(ref16, 0xA5, (size_t)out_e * 2u);
    CHECK(bm_cpu_tensor_permute_f16(d, in16, out16, 0u) == BM_OK);
    ref_permute_bytes(d, (const uint8_t *)in16, (uint8_t *)ref16, 2u);
    CHECK(memcmp(out16, ref16, (size_t)out_e * 2u) == 0);
    free(in16);
    free(out16);
    free(ref16);

    // FP64
    double *in64 = (double *)malloc((size_t)in_e * 8u);
    double *out64 = (double *)malloc((size_t)out_e * 8u);
    double *ref64 = (double *)malloc((size_t)out_e * 8u);
    fill_f64(in64, (size_t)in_e, seed + 31ull);
    memset(out64, 0xA5, (size_t)out_e * 8u);
    memset(ref64, 0xA5, (size_t)out_e * 8u);
    CHECK(bm_cpu_tensor_permute_f64(d, in64, out64, 0u) == BM_OK);
    ref_permute_bytes(d, (const uint8_t *)in64, (uint8_t *)ref64, 8u);
    CHECK(memcmp(out64, ref64, (size_t)out_e * 8u) == 0);
    free(in64);
    free(out64);
    free(ref64);
}

static void test_cpu_permute(void)
{
    // 1D..8D permutations
    const bm_tensor_permute_desc cases[] = {
        {.ndim = 1u, .shape = {1025u}, .perm = {0u}},
        {.ndim = 2u, .shape = {37u, 53u}, .perm = {1u, 0u}},
        {.ndim = 2u, .shape = {129u, 131u}, .perm = {1u, 0u}},
        {.ndim = 3u, .shape = {5u, 17u, 23u}, .perm = {2u, 0u, 1u}},
        // NHWC -> NCHW & NCHW -> NHWC (axis collapse!)
        {.ndim = 4u, .shape = {4u, 17u, 19u, 33u}, .perm = {0u, 3u, 1u, 2u}},
        {.ndim = 4u, .shape = {4u, 33u, 17u, 19u}, .perm = {0u, 2u, 3u, 1u}},
        // [B,H,T,D] -> [B,T,H,D] aligned and odd
        {.ndim = 4u, .shape = {4u, 8u, 24u, 64u}, .perm = {0u, 2u, 1u, 3u}},
        {.ndim = 4u, .shape = {3u, 9u, 13u, 37u}, .perm = {0u, 2u, 1u, 3u}},
        // 5D scientific
        {.ndim = 5u, .shape = {2u, 3u, 5u, 7u, 11u}, .perm = {3u, 1u, 4u, 0u, 2u}},
        // 6D, 7D, 8D
        {.ndim = 6u, .shape = {2u, 3u, 2u, 4u, 3u, 2u}, .perm = {5u, 2u, 0u, 4u, 1u, 3u}},
        {.ndim = 7u, .shape = {2u, 2u, 3u, 2u, 2u, 3u, 2u}, .perm = {6u, 4u, 2u, 0u, 5u, 3u, 1u}},
        {.ndim = 8u, .shape = {2u, 2u, 2u, 2u, 2u, 2u, 2u, 3u}, .perm = {7u, 5u, 3u, 1u, 6u, 4u, 2u, 0u}},
        // Custom broadcast in_stride (axis 1 stride == 0) + padded out_strides
        {.ndim = 3u,
         .shape = {4u, 5u, 7u},
         .perm = {2u, 0u, 1u},
         .in_strides = {11u, 0u, 1u},
         .out_strides = {48u, 9u, 1u}},
    };
    for (size_t i = 0u; i < sizeof cases / sizeof cases[0]; i++) {
        check_one_permute(&cases[i], 1000ull + i * 97ull);
    }
}

static void test_cpu_bmm(void)
{
    const bm_tensor_bmm_desc cases[] = {
        {1u, 1u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1ull, 1ull, 1ull, 1.0, 0.0},
        {3u, 7u, 13u, 19u, 0u, 0u, 0u, 0u, 0u, 133ull, 247ull, 91ull, 1.0, 0.0},
        {5u, 33u, 35u, 37u, 0u, 1u, 0u, 0u, 0u, 33ull * 37u, 35ull * 37u, 33ull * 35u, -1.25, 0.5},
        {4u, 35u, 33u, 39u, 1u, 0u, 0u, 0u, 0u, 39ull * 35u, 39ull * 33u, 35ull * 33u, 0.75, -0.25},
        {4u, 19u, 23u, 29u, 1u, 1u, 0u, 0u, 0u, 29ull * 19u, 23ull * 29u, 19ull * 23u, 1.0, 0.0},
        // Broadcast stride_a == 0 and broadcast stride_b == 0
        {7u, 33u, 37u, 41u, 0u, 0u, 0u, 0u, 0u, 0ull, 41ull * 37u, 0ull, 1.0, 0.0},
        {7u, 33u, 37u, 41u, 0u, 0u, 0u, 0u, 0u, 33ull * 41u, 0ull, 0ull, 1.5, 0.0},
        // Padded lda/ldb/ldc/stride_c
        {3u, 17u, 19u, 23u, 0u, 0u, 29u, 25u, 27u, 600ull, 700ull, 550ull, 1.0, 0.25},
        // Multi-pass k > 512 with alpha != 1, beta != 0
        {2u, 35u, 37u, 533u, 0u, 0u, 0u, 0u, 0u, 35ull * 533u, 533ull * 37u, 35ull * 37u, 0.8, 0.4},
        // Large batch dynamic dual-SME2 path
        {17u, 64u, 64u, 64u, 0u, 0u, 0u, 0u, 0u, 4096ull, 4096ull, 4096ull, 1.0, 0.0},
    };
    for (size_t i = 0u; i < sizeof cases / sizeof cases[0]; i++) {
        const bm_tensor_bmm_desc *d = &cases[i];
        uint64_t ae = 0ull, be = 0ull, ce = 0ull;
        CHECK(bm_tensor_bmm_spans(d, &ae, &be, &ce) == BM_OK);

        // FP32
        float *a32 = (float *)malloc((size_t)ae * 4u);
        float *b32 = (float *)malloc((size_t)be * 4u);
        float *c0_32 = (float *)malloc((size_t)ce * 4u);
        float *c32 = (float *)malloc((size_t)ce * 4u);
        fill_f32(a32, (size_t)ae, 2000ull + i * 31u);
        fill_f32(b32, (size_t)be, 2100ull + i * 31u);
        if (d->beta == 0.0) {
            // NaN-poison C when beta == 0 to prove C is never read!
            for (size_t t = 0u; t < (size_t)ce; t++) {
                c32[t] = NAN;
                c0_32[t] = NAN;
            }
        } else {
            fill_f32(c0_32, (size_t)ce, 2200ull + i * 31u);
            memcpy(c32, c0_32, (size_t)ce * 4u);
        }
        CHECK(bm_cpu_tensor_bmm_f32(d, a32, b32, c32, 0u) == BM_OK);
        CHECK(check_bmm_ref_f32(d, a32, b32, c0_32, c32));
        free(a32);
        free(b32);
        free(c0_32);
        free(c32);

        // FP16
        uint16_t *a16 = (uint16_t *)malloc((size_t)ae * 2u);
        uint16_t *b16 = (uint16_t *)malloc((size_t)be * 2u);
        uint16_t *c0_16 = (uint16_t *)malloc((size_t)ce * 2u);
        uint16_t *c16 = (uint16_t *)malloc((size_t)ce * 2u);
        fill_f16(a16, (size_t)ae, 3000ull + i * 31u);
        fill_f16(b16, (size_t)be, 3100ull + i * 31u);
        if (d->beta == 0.0) {
            for (size_t t = 0u; t < (size_t)ce; t++) {
                c16[t] = 0x7E00u;
                c0_16[t] = 0x7E00u;
            }
        } else {
            fill_f16(c0_16, (size_t)ce, 3200ull + i * 31u);
            memcpy(c16, c0_16, (size_t)ce * 2u);
        }
        CHECK(bm_cpu_tensor_bmm_f16(d, a16, b16, c16, 0u) == BM_OK);
        CHECK(check_bmm_ref_f16(d, a16, b16, c0_16, c16));
        free(a16);
        free(b16);
        free(c0_16);
        free(c16);

        // FP64
        double *a64 = (double *)malloc((size_t)ae * 8u);
        double *b64 = (double *)malloc((size_t)be * 8u);
        double *c0_64 = (double *)malloc((size_t)ce * 8u);
        double *c64 = (double *)malloc((size_t)ce * 8u);
        fill_f64(a64, (size_t)ae, 4000ull + i * 31u);
        fill_f64(b64, (size_t)be, 4100ull + i * 31u);
        if (d->beta == 0.0) {
            for (size_t t = 0u; t < (size_t)ce; t++) {
                c64[t] = NAN;
                c0_64[t] = NAN;
            }
        } else {
            fill_f64(c0_64, (size_t)ce, 4200ull + i * 31u);
            memcpy(c64, c0_64, (size_t)ce * 8u);
        }
        CHECK(bm_cpu_tensor_bmm_f64(d, a64, b64, c64, 0u) == BM_OK);
        CHECK(check_bmm_ref_f64(d, a64, b64, c0_64, c64));
        free(a64);
        free(b64);
        free(c0_64);
        free(c64);
    }

    // Strict FP32 accumulation canceling-sum trap for FP16 BMM across k > 512:
    // Half of k contributes +1.0, half contributes -1.0, plus 1 term of +0.25.
    // Intermediate FP16 truncation at k=512 loses precision; strict FP32 gives exact 0.25.
    {
        bm_tensor_bmm_desc d = {
            2u, 17u, 19u, 1025u, 0u, 0u, 0u, 0u, 0u,
            17ull * 1025u, 1025ull * 19u, 17ull * 19u, 1.0, 0.0};
        uint16_t *a = (uint16_t *)malloc((size_t)(2u * 17u * 1025u) * 2u);
        uint16_t *b = (uint16_t *)malloc((size_t)(2u * 1025u * 19u) * 2u);
        uint16_t *c = (uint16_t *)malloc((size_t)(2u * 17u * 19u) * 2u);
        uint16_t h1 = f32_to_f16(1.0f);
        uint16_t hm1 = f32_to_f16(-1.0f);
        uint16_t hq = f32_to_f16(0.25f);
        for (size_t t = 0u; t < 2u * 17u * 1025u; t++) {
            a[t] = h1;
        }
        for (uint32_t bi = 0u; bi < 2u; bi++) {
            for (uint32_t p = 0u; p < 1025u; p++) {
                uint16_t v = (p < 512u) ? h1 : ((p < 1024u) ? hm1 : hq);
                for (uint32_t j = 0u; j < 19u; j++) {
                    b[bi * 1025u * 19u + p * 19u + j] = v;
                }
            }
        }
        CHECK(bm_cpu_tensor_bmm_f16(&d, a, b, c, 0u) == BM_OK);
        for (size_t t = 0u; t < 2u * 17u * 19u; t++) {
            CHECK(fabsf(f16_to_f32(c[t]) - 0.25f) <= 1e-3f);
        }
        free(a);
        free(b);
        free(c);
    }
}

static void test_cpu_contract(void)
{
    const bm_tensor_contract_desc cases[] = {
        // bij,bjk->bik (direct BMM)
        {.ndim_a = 3u, .ndim_b = 3u, .ndim_c = 3u,
         .shape_a = {3u, 11u, 13u}, .shape_b = {3u, 13u, 17u},
         .axes_a = {'b', 'i', 'j'}, .axes_b = {'b', 'j', 'k'},
         .axes_c = {'b', 'i', 'k'}, .alpha = 1.0, .beta = 0.0},
        // bhqd,bhkd->bhqk (zero-copy attention scores, trans_b=1)
        {.ndim_a = 4u, .ndim_b = 4u, .ndim_c = 4u,
         .shape_a = {2u, 3u, 9u, 16u}, .shape_b = {2u, 3u, 11u, 16u},
         .axes_a = {'b', 'h', 'q', 'd'}, .axes_b = {'b', 'h', 'k', 'd'},
         .axes_c = {'b', 'h', 'q', 'k'}, .alpha = 0.25, .beta = 0.5},
        // ijkl,klmn->ijmn (multi-axis collapse)
        {.ndim_a = 4u, .ndim_b = 4u, .ndim_c = 4u,
         .shape_a = {3u, 4u, 5u, 6u}, .shape_b = {5u, 6u, 7u, 2u},
         .axes_a = {'i', 'j', 'k', 'l'}, .axes_b = {'k', 'l', 'm', 'n'},
         .axes_c = {'i', 'j', 'm', 'n'}, .alpha = 1.0, .beta = 0.0},
        // ij,jk->ki (swapped zero-copy)
        {.ndim_a = 2u, .ndim_b = 2u, .ndim_c = 2u,
         .shape_a = {13u, 17u}, .shape_b = {17u, 11u},
         .axes_a = {'i', 'j'}, .axes_b = {'j', 'k'},
         .axes_c = {'k', 'i'}, .alpha = 1.2, .beta = -0.3},
        // bijk,bjl->bilk (semi-batch zero-copy!)
        {.ndim_a = 4u, .ndim_b = 3u, .ndim_c = 4u,
         .shape_a = {2u, 5u, 7u, 9u}, .shape_b = {2u, 7u, 6u},
         .axes_a = {'b', 'i', 'j', 'k'}, .axes_b = {'b', 'j', 'l'},
         .axes_c = {'b', 'i', 'l', 'k'}, .alpha = 1.0, .beta = 0.0},
        // General non-canonical interleaved contraction with beta == 0 and != 0
        {.ndim_a = 4u, .ndim_b = 4u, .ndim_c = 4u,
         .shape_a = {2u, 3u, 4u, 5u}, .shape_b = {4u, 5u, 3u, 6u},
         .axes_a = {'a', 'i', 'b', 'j'}, .axes_b = {'b', 'j', 'c', 'k'},
         .axes_c = {'a', 'c', 'i', 'k'}, .alpha = 1.0, .beta = 0.0},
        {.ndim_a = 4u, .ndim_b = 4u, .ndim_c = 4u,
         .shape_a = {2u, 3u, 4u, 5u}, .shape_b = {4u, 5u, 3u, 6u},
         .axes_a = {'a', 'i', 'b', 'j'}, .axes_b = {'b', 'j', 'c', 'k'},
         .axes_c = {'c', 'a', 'k', 'i'}, .alpha = 0.75, .beta = 0.5},
        // Scalar inner product ij,ij-> (ndim_c == 0)
        {.ndim_a = 2u, .ndim_b = 2u, .ndim_c = 0u,
         .shape_a = {7u, 11u}, .shape_b = {7u, 11u},
         .axes_a = {'i', 'j'}, .axes_b = {'i', 'j'},
         .alpha = 1.0, .beta = 0.0},
        // Outer product bi,bj->bij (contract_axes == 0)
        {.ndim_a = 2u, .ndim_b = 2u, .ndim_c = 3u,
         .shape_a = {3u, 7u}, .shape_b = {3u, 9u},
         .axes_a = {'b', 'i'}, .axes_b = {'b', 'j'},
         .axes_c = {'b', 'i', 'j'}, .alpha = 1.0, .beta = 0.0},
    };
    for (size_t i = 0u; i < sizeof cases / sizeof cases[0]; i++) {
        const bm_tensor_contract_desc *d = &cases[i];
        uint64_t ae = 0ull, be = 0ull, ce = 0ull;
        uint32_t sc[8] = {0};
        CHECK(bm_tensor_contract_spans(d, &ae, &be, &ce, sc) == BM_OK);

        float *a32 = (float *)malloc((size_t)ae * 4u);
        float *b32 = (float *)malloc((size_t)be * 4u);
        float *c0_32 = (float *)malloc((size_t)ce * 4u);
        float *c32 = (float *)malloc((size_t)ce * 4u);
        fill_f32(a32, (size_t)ae, 5000ull + i * 43u);
        fill_f32(b32, (size_t)be, 5100ull + i * 43u);
        fill_f32(c0_32, (size_t)ce, 5200ull + i * 43u);
        memcpy(c32, c0_32, (size_t)ce * 4u);
        CHECK(bm_cpu_tensor_contract_f32(d, a32, b32, c32, 0u) == BM_OK);
        CHECK(check_contract_ref(d, 0, a32, b32, c0_32, c32));
        free(a32);
        free(b32);
        free(c0_32);
        free(c32);

        double *a64 = (double *)malloc((size_t)ae * 8u);
        double *b64 = (double *)malloc((size_t)be * 8u);
        double *c0_64 = (double *)malloc((size_t)ce * 8u);
        double *c64 = (double *)malloc((size_t)ce * 8u);
        fill_f64(a64, (size_t)ae, 6000ull + i * 43u);
        fill_f64(b64, (size_t)be, 6100ull + i * 43u);
        fill_f64(c0_64, (size_t)ce, 6200ull + i * 43u);
        memcpy(c64, c0_64, (size_t)ce * 8u);
        CHECK(bm_cpu_tensor_contract_f64(d, a64, b64, c64, 0u) == BM_OK);
        CHECK(check_contract_ref(d, 1, a64, b64, c0_64, c64));
        free(a64);
        free(b64);
        free(c0_64);
        free(c64);
    }
}

static void test_cpu_ttm_mttkrp(void)
{
    const bm_tensor_ttm_desc tcases[] = {
        {.ndim = 3u, .shape = {7u, 13u, 19u}, .mode = 0u, .rank = 11u},
        {.ndim = 3u, .shape = {7u, 13u, 19u}, .mode = 1u, .rank = 11u},
        {.ndim = 3u, .shape = {7u, 13u, 19u}, .mode = 2u, .rank = 11u},
        {.ndim = 3u, .shape = {16u, 37u, 41u}, .mode = 1u, .rank = 35u},
        {.ndim = 4u, .shape = {2u, 5u, 7u, 11u}, .mode = 0u, .rank = 6u},
        {.ndim = 4u, .shape = {2u, 5u, 7u, 11u}, .mode = 1u, .rank = 6u},
        {.ndim = 4u, .shape = {2u, 5u, 7u, 11u}, .mode = 2u, .rank = 6u},
        {.ndim = 4u, .shape = {2u, 5u, 7u, 11u}, .mode = 3u, .rank = 6u},
    };
    for (size_t i = 0u; i < sizeof tcases / sizeof tcases[0]; i++) {
        uint64_t xe = 0ull, ue = 0ull, ye = 0ull;
        CHECK(bm_tensor_ttm_spans(&tcases[i], &xe, &ue, &ye) == BM_OK);
        float *x = (float *)malloc((size_t)xe * 4u);
        float *u = (float *)malloc((size_t)ue * 4u);
        float *y = (float *)malloc((size_t)ye * 4u);
        fill_f32(x, (size_t)xe, 7000ull + i * 29u);
        fill_f32(u, (size_t)ue, 7100ull + i * 29u);
        CHECK(bm_cpu_tensor_ttm_f32(&tcases[i], x, u, y, 0u) == BM_OK);
        CHECK(check_ttm_ref_f32(&tcases[i], x, u, y));
        free(x);
        free(u);
        free(y);
    }

    const bm_tensor_mttkrp_desc mcases[] = {
        {7u, 13u, 19u, 11u, 0u},
        {7u, 13u, 19u, 11u, 1u},
        {7u, 13u, 19u, 11u, 2u},
        {17u, 67u, 37u, 33u, 0u},
        {17u, 67u, 37u, 33u, 1u},
        {17u, 67u, 37u, 33u, 2u},
        {5u, 9u, 520u, 17u, 0u},
    };
    for (size_t i = 0u; i < sizeof mcases / sizeof mcases[0]; i++) {
        uint64_t xe = 0ull, f1e = 0ull, f2e = 0ull, oe = 0ull;
        CHECK(bm_tensor_mttkrp_spans(&mcases[i], &xe, &f1e, &f2e, &oe) == BM_OK);
        float *x = (float *)malloc((size_t)xe * 4u);
        float *f1 = (float *)malloc((size_t)f1e * 4u);
        float *f2 = (float *)malloc((size_t)f2e * 4u);
        float *out = (float *)malloc((size_t)oe * 4u);
        fill_f32(x, (size_t)xe, 8000ull + i * 53u);
        fill_f32(f1, (size_t)f1e, 8100ull + i * 53u);
        fill_f32(f2, (size_t)f2e, 8200ull + i * 53u);
        CHECK(bm_cpu_tensor_mttkrp_f32(&mcases[i], x, f1, f2, out, 0u) == BM_OK);
        CHECK(check_mttkrp_ref_f32(&mcases[i], x, f1, f2, out));
        free(x);
        free(f1);
        free(f2);
        free(out);
    }
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int ok;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *p)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)p;
    a->ok = 1;
    const uint64_t seed = 9000ull + a->tid * 131ull;

    bm_tensor_permute_desc pd = {
        .ndim = 4u, .shape = {4u, 8u, 16u, 32u}, .perm = {0u, 2u, 1u, 3u}};
    float *pin = (float *)malloc(4u * 8u * 16u * 32u * 4u);
    float *pout = (float *)malloc(4u * 8u * 16u * 32u * 4u);
    float *pref = (float *)malloc(4u * 8u * 16u * 32u * 4u);
    fill_f32(pin, 4u * 8u * 16u * 32u, seed);
    ref_permute_bytes(&pd, (const uint8_t *)pin, (uint8_t *)pref, 4u);

    bm_tensor_bmm_desc bd = {4u, 33u, 35u, 37u, 0u, 0u, 0u, 0u, 0u,
                             33ull * 37u, 37ull * 35u, 33ull * 35u, 1.0, 0.0};
    double *ba = (double *)malloc(4u * 33u * 37u * 8u);
    double *bb = (double *)malloc(4u * 37u * 35u * 8u);
    double *bc = (double *)malloc(4u * 33u * 35u * 8u);
    fill_f64(ba, 4u * 33u * 37u, seed + 1u);
    fill_f64(bb, 4u * 37u * 35u, seed + 2u);

    bm_tensor_ttm_desc td = {
        .ndim = 3u, .shape = {6u, 19u, 23u}, .mode = 1u, .rank = 17u};
    float *tx = (float *)malloc(6u * 19u * 23u * 4u);
    float *tu = (float *)malloc(17u * 19u * 4u);
    float *ty = (float *)malloc(6u * 17u * 23u * 4u);
    fill_f32(tx, 6u * 19u * 23u, seed + 3u);
    fill_f32(tu, 17u * 19u, seed + 4u);

    bm_tensor_mttkrp_desc md = {9u, 17u, 19u, 15u, a->tid % 3u};
    uint64_t mxe, mf1e, mf2e, moe;
    bm_tensor_mttkrp_spans(&md, &mxe, &mf1e, &mf2e, &moe);
    float *mx = (float *)malloc((size_t)mxe * 4u);
    float *mf1 = (float *)malloc((size_t)mf1e * 4u);
    float *mf2 = (float *)malloc((size_t)mf2e * 4u);
    float *mo = (float *)malloc((size_t)moe * 4u);
    fill_f32(mx, (size_t)mxe, seed + 5u);
    fill_f32(mf1, (size_t)mf1e, seed + 6u);
    fill_f32(mf2, (size_t)mf2e, seed + 7u);

    for (int it = 0; it < 3; it++) {
        if (bm_cpu_tensor_permute_f32(&pd, pin, pout, 0u) != BM_OK ||
            memcmp(pout, pref, 4u * 8u * 16u * 32u * 4u) != 0) {
            a->ok = 0;
        }
        if (bm_cpu_tensor_bmm_f64(&bd, ba, bb, bc, 0u) != BM_OK ||
            !check_bmm_ref_f64(&bd, ba, bb, NULL, bc)) {
            a->ok = 0;
        }
        if (bm_cpu_tensor_ttm_f32(&td, tx, tu, ty, 0u) != BM_OK ||
            !check_ttm_ref_f32(&td, tx, tu, ty)) {
            a->ok = 0;
        }
        if (bm_cpu_tensor_mttkrp_f32(&md, mx, mf1, mf2, mo, 0u) != BM_OK ||
            !check_mttkrp_ref_f32(&md, mx, mf1, mf2, mo)) {
            a->ok = 0;
        }
    }
    free(pin);
    free(pout);
    free(pref);
    free(ba);
    free(bb);
    free(bc);
    free(tx);
    free(tu);
    free(ty);
    free(mx);
    free(mf1);
    free(mf2);
    free(mo);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].ok = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(args[i].ok == 1);
    }
}

// ---------------------------------------------------------------------------
// HW Tests (Metal GPU, Single-CB 0xA5 Canaries, Extreme Hetero, Private
// Buffer Matrix, Apple Parity, & 4-Caller GPU/HETERO TSan Stress)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 0u ? bytes : 16u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 0u ? bytes : 16u)
                            options:MTLResourceStorageModePrivate];
}

static int check_canaries(const uint8_t *base, size_t off, size_t doc_bytes,
                          size_t total_len)
{
    for (size_t i = 0u; i < off; i++) {
        if (base[i] != 0xA5u) {
            fprintf(stderr, "pre-canary corrupted at byte %zu (off=%zu)\n", i,
                    off);
            return 0;
        }
    }
    for (size_t i = off + doc_bytes; i < total_len; i++) {
        if (base[i] != 0xA5u) {
            fprintf(stderr,
                    "post-canary corrupted at byte %zu (end=%zu, total=%zu)\n",
                    i, off + doc_bytes, total_len);
            return 0;
        }
    }
    return 1;
}

static void test_hw_validation(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_tensor *eng = NULL;
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               (bm_tensor_mode)99, &eng, msg,
                               sizeof msg) == BM_ERR_ARG);
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_GPU, NULL, msg,
                               sizeof msg) == BM_ERR_ARG);
    bm_status cst = bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                                         BM_TENSOR_HETERO, &eng, msg,
                                         sizeof msg);
    if (cst != BM_OK) {
        fprintf(stderr, "bm_gpu_tensor_create failed (%d): %s\n", (int)cst, msg);
    }
    CHECK(cst == BM_OK);
    if (cst != BM_OK) {
        return;
    }
    CHECK(bm_gpu_tensor_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_tensor_set_split(eng, -0.01f) == BM_ERR_ARG);
    CHECK(bm_gpu_tensor_set_split(eng, 1.0f) == BM_ERR_ARG);
    CHECK(bm_gpu_tensor_set_split(eng, 1.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_tensor_set_split(eng, NAN) == BM_ERR_ARG);
    CHECK(bm_gpu_tensor_set_split(eng, INFINITY) == BM_ERR_ARG);
    CHECK(bm_gpu_tensor_set_split(eng, 0.01f) == BM_OK);
    CHECK(bm_gpu_tensor_set_split(eng, 0.99f) == BM_OK);
    CHECK(bm_gpu_tensor_set_split(eng, 0.0f) == BM_OK);
    bm_gpu_tensor_free(eng);
    bm_gpu_tensor_free(NULL);
}

static void test_hw_gpu_ops(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_tensor *gpu = NULL;
    bm_gpu_tensor *cpu_eng = NULL;
    bm_gpu_tensor *auto_eng = NULL;
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_GPU, &gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_CPU, &cpu_eng, msg,
                               sizeof msg) == BM_OK);
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_AUTO, &auto_eng, msg,
                               sizeof msg) == BM_OK);

    // 1. Permute FP32/FP16/FP64 across all GPU paths
    const bm_tensor_permute_desc pcases[] = {
        {.ndim = 1u, .shape = {2053u}, .perm = {0u}},
        {.ndim = 2u, .shape = {67u, 99u}, .perm = {1u, 0u}},
        {.ndim = 4u, .shape = {4u, 8u, 24u, 64u}, .perm = {0u, 2u, 1u, 3u}},
        {.ndim = 4u, .shape = {3u, 7u, 13u, 37u}, .perm = {0u, 2u, 1u, 3u}},
        {.ndim = 4u, .shape = {4u, 19u, 23u, 37u}, .perm = {0u, 3u, 1u, 2u}},
        {.ndim = 5u, .shape = {2u, 3u, 5u, 7u, 11u}, .perm = {3u, 1u, 4u, 0u, 2u}},
        {.ndim = 8u,
         .shape = {2u, 2u, 2u, 2u, 2u, 2u, 2u, 3u},
         .perm = {7u, 5u, 3u, 1u, 6u, 4u, 2u, 0u}},
        {.ndim = 3u,
         .shape = {4u, 5u, 7u},
         .perm = {2u, 0u, 1u},
         .in_strides = {11u, 0u, 1u},
         .out_strides = {48u, 9u, 1u}},
    };
    for (size_t i = 0u; i < sizeof pcases / sizeof pcases[0]; i++) {
        uint64_t ie = 0ull, oe = 0ull;
        CHECK(bm_tensor_permute_spans(&pcases[i], &ie, &oe) == BM_OK);

        // FP32
        id<MTLBuffer> bi = make_shared(dev, (size_t)ie * 4u);
        id<MTLBuffer> bo = make_shared(dev, (size_t)oe * 4u);
        float *ref = (float *)malloc((size_t)oe * 4u);
        fill_f32((float *)bi.contents, (size_t)ie, 10000ull + i * 19u);
        memset(bo.contents, 0xA5, (size_t)oe * 4u);
        memset(ref, 0xA5, (size_t)oe * 4u);
        double gns = 0.0;
        CHECK(bm_gpu_tensor_permute_f32(gpu, &pcases[i], (__bridge void *)bi,
                                        (__bridge void *)bo, &gns) == BM_OK);
        CHECK(gns > 0.0);
        ref_permute_bytes(&pcases[i], (const uint8_t *)bi.contents,
                          (uint8_t *)ref, 4u);
        CHECK(memcmp(bo.contents, ref, (size_t)oe * 4u) == 0);
        free(ref);

        // FP16
        id<MTLBuffer> bi16 = make_shared(dev, (size_t)ie * 2u);
        id<MTLBuffer> bo16 = make_shared(dev, (size_t)oe * 2u);
        uint16_t *ref16 = (uint16_t *)malloc((size_t)oe * 2u);
        fill_f16((uint16_t *)bi16.contents, (size_t)ie, 11000ull + i * 19u);
        memset(bo16.contents, 0xA5, (size_t)oe * 2u);
        memset(ref16, 0xA5, (size_t)oe * 2u);
        CHECK(bm_gpu_tensor_permute_f16(gpu, &pcases[i], (__bridge void *)bi16,
                                        (__bridge void *)bo16, NULL) == BM_OK);
        ref_permute_bytes(&pcases[i], (const uint8_t *)bi16.contents,
                          (uint8_t *)ref16, 2u);
        CHECK(memcmp(bo16.contents, ref16, (size_t)oe * 2u) == 0);
        free(ref16);

        // FP64 (64-bit uint2 native GPU data movement)
        id<MTLBuffer> bi64 = make_shared(dev, (size_t)ie * 8u);
        id<MTLBuffer> bo64 = make_shared(dev, (size_t)oe * 8u);
        double *ref64 = (double *)malloc((size_t)oe * 8u);
        fill_f64((double *)bi64.contents, (size_t)ie, 12000ull + i * 19u);
        memset(bo64.contents, 0xA5, (size_t)oe * 8u);
        memset(ref64, 0xA5, (size_t)oe * 8u);
        CHECK(bm_gpu_tensor_permute_f64(gpu, &pcases[i], (__bridge void *)bi64,
                                        (__bridge void *)bo64, NULL) == BM_OK);
        ref_permute_bytes(&pcases[i], (const uint8_t *)bi64.contents,
                          (uint8_t *)ref64, 8u);
        CHECK(memcmp(bo64.contents, ref64, (size_t)oe * 8u) == 0);
        free(ref64);
    }

    // 2. BMM FP32 & FP16 (32x32 and 64x64 tiers, NN/NT/TN/TT, broadcast, alpha/beta)
    const bm_tensor_bmm_desc bcases[] = {
        {3u, 17u, 19u, 23u, 0u, 0u, 0u, 0u, 0u, 17ull * 23u, 23ull * 19u, 17ull * 19u, 1.0, 0.0},
        {8u, 70u, 67u, 53u, 0u, 1u, 0u, 0u, 0u, 70ull * 53u, 67ull * 53u, 70ull * 67u, -0.75, 0.5},
        {8u, 67u, 70u, 55u, 1u, 0u, 0u, 0u, 0u, 55ull * 67u, 55ull * 70u, 67ull * 70u, 1.25, 0.0},
        {6u, 64u, 64u, 64u, 1u, 1u, 0u, 0u, 0u, 4096ull, 4096ull, 4096ull, 1.0, 0.25},
        // Broadcast A and broadcast B
        {12u, 64u, 64u, 48u, 0u, 0u, 0u, 0u, 0u, 0ull, 48ull * 64u, 0ull, 1.0, 0.0},
        {12u, 64u, 64u, 48u, 0u, 0u, 0u, 0u, 0u, 64ull * 48u, 0ull, 0ull, 1.0, 0.0},
    };
    for (size_t i = 0u; i < sizeof bcases / sizeof bcases[0]; i++) {
        const bm_tensor_bmm_desc *d = &bcases[i];
        uint64_t ae = 0ull, be = 0ull, ce = 0ull;
        CHECK(bm_tensor_bmm_spans(d, &ae, &be, &ce) == BM_OK);

        id<MTLBuffer> ba = make_shared(dev, (size_t)ae * 4u);
        id<MTLBuffer> bb = make_shared(dev, (size_t)be * 4u);
        id<MTLBuffer> bc = make_shared(dev, (size_t)ce * 4u);
        float *c0 = (float *)malloc((size_t)ce * 4u);
        fill_f32((float *)ba.contents, (size_t)ae, 13000ull + i * 23u);
        fill_f32((float *)bb.contents, (size_t)be, 13100ull + i * 23u);
        if (d->beta == 0.0) {
            for (size_t t = 0u; t < (size_t)ce; t++) {
                ((float *)bc.contents)[t] = NAN;
                c0[t] = NAN;
            }
        } else {
            fill_f32(c0, (size_t)ce, 13200ull + i * 23u);
            memcpy(bc.contents, c0, (size_t)ce * 4u);
        }
        CHECK(bm_gpu_tensor_bmm_f32(gpu, d, (__bridge void *)ba,
                                    (__bridge void *)bb, (__bridge void *)bc,
                                    NULL) == BM_OK);
        CHECK(check_bmm_ref_f32(d, (const float *)ba.contents,
                                (const float *)bb.contents, c0,
                                (const float *)bc.contents));
        free(c0);

        id<MTLBuffer> ba16 = make_shared(dev, (size_t)ae * 2u);
        id<MTLBuffer> bb16 = make_shared(dev, (size_t)be * 2u);
        id<MTLBuffer> bc16 = make_shared(dev, (size_t)ce * 2u);
        uint16_t *c016 = (uint16_t *)malloc((size_t)ce * 2u);
        fill_f16((uint16_t *)ba16.contents, (size_t)ae, 14000ull + i * 23u);
        fill_f16((uint16_t *)bb16.contents, (size_t)be, 14100ull + i * 23u);
        if (d->beta == 0.0) {
            for (size_t t = 0u; t < (size_t)ce; t++) {
                ((uint16_t *)bc16.contents)[t] = 0x7E00u;
                c016[t] = 0x7E00u;
            }
        } else {
            fill_f16(c016, (size_t)ce, 14200ull + i * 23u);
            memcpy(bc16.contents, c016, (size_t)ce * 2u);
        }
        CHECK(bm_gpu_tensor_bmm_f16(gpu, d, (__bridge void *)ba16,
                                    (__bridge void *)bb16,
                                    (__bridge void *)bc16, NULL) == BM_OK);
        CHECK(check_bmm_ref_f16(d, (const uint16_t *)ba16.contents,
                                (const uint16_t *)bb16.contents, c016,
                                (const uint16_t *)bc16.contents));
        free(c016);
    }

    // 3. FP64 BMM & Contract via MTLBuffer (CPU/AUTO pass; GPU/HETERO unsupported)
    {
        bm_tensor_bmm_desc bd64 = {4u, 33u, 35u, 37u, 0u, 0u, 0u, 0u, 0u,
                                   33ull * 37u, 37ull * 35u, 33ull * 35u, 1.0,
                                   0.0};
        id<MTLBuffer> a64 = make_shared(dev, 4u * 33u * 37u * 8u);
        id<MTLBuffer> b64 = make_shared(dev, 4u * 37u * 35u * 8u);
        id<MTLBuffer> c64 = make_shared(dev, 4u * 33u * 35u * 8u);
        fill_f64((double *)a64.contents, 4u * 33u * 37u, 15001ull);
        fill_f64((double *)b64.contents, 4u * 37u * 35u, 15002ull);
        CHECK(bm_gpu_tensor_bmm_f64(gpu, &bd64, (__bridge void *)a64,
                                    (__bridge void *)b64, (__bridge void *)c64,
                                    NULL) == BM_ERR_UNSUPPORTED);
        CHECK(bm_gpu_tensor_bmm_f64(cpu_eng, &bd64, (__bridge void *)a64,
                                    (__bridge void *)b64, (__bridge void *)c64,
                                    NULL) == BM_OK);
        CHECK(check_bmm_ref_f64(&bd64, (const double *)a64.contents,
                                (const double *)b64.contents, NULL,
                                (const double *)c64.contents));
        memset(c64.contents, 0, 4u * 33u * 35u * 8u);
        CHECK(bm_gpu_tensor_bmm_f64(auto_eng, &bd64, (__bridge void *)a64,
                                    (__bridge void *)b64, (__bridge void *)c64,
                                    NULL) == BM_OK);
        CHECK(check_bmm_ref_f64(&bd64, (const double *)a64.contents,
                                (const double *)b64.contents, NULL,
                                (const double *)c64.contents));
    }

    // 4. GPU Contract (direct, swapped, semi-batch bijk,bjl->bilk, general beta=0 & !=0)
    const bm_tensor_contract_desc ccases[] = {
        {.ndim_a = 4u, .ndim_b = 4u, .ndim_c = 4u,
         .shape_a = {2u, 3u, 11u, 16u}, .shape_b = {2u, 3u, 13u, 16u},
         .axes_a = {'b', 'h', 'q', 'd'}, .axes_b = {'b', 'h', 'k', 'd'},
         .axes_c = {'b', 'h', 'q', 'k'}, .alpha = 1.0, .beta = 0.0},
        {.ndim_a = 4u, .ndim_b = 3u, .ndim_c = 4u,
         .shape_a = {2u, 5u, 9u, 11u}, .shape_b = {2u, 9u, 7u},
         .axes_a = {'b', 'i', 'j', 'k'}, .axes_b = {'b', 'j', 'l'},
         .axes_c = {'b', 'i', 'l', 'k'}, .alpha = 1.0, .beta = 0.0},
        {.ndim_a = 4u, .ndim_b = 4u, .ndim_c = 4u,
         .shape_a = {2u, 3u, 4u, 5u}, .shape_b = {4u, 5u, 3u, 6u},
         .axes_a = {'a', 'i', 'b', 'j'}, .axes_b = {'b', 'j', 'c', 'k'},
         .axes_c = {'c', 'a', 'k', 'i'}, .alpha = 0.75, .beta = 0.5},
    };
    for (size_t i = 0u; i < sizeof ccases / sizeof ccases[0]; i++) {
        uint64_t ae = 0ull, be = 0ull, ce = 0ull;
        CHECK(bm_tensor_contract_spans(&ccases[i], &ae, &be, &ce, NULL) == BM_OK);
        id<MTLBuffer> ba = make_shared(dev, (size_t)ae * 4u);
        id<MTLBuffer> bb = make_shared(dev, (size_t)be * 4u);
        id<MTLBuffer> bc = make_shared(dev, (size_t)ce * 4u);
        float *c0 = (float *)malloc((size_t)ce * 4u);
        fill_f32((float *)ba.contents, (size_t)ae, 16000ull + i * 37u);
        fill_f32((float *)bb.contents, (size_t)be, 16100ull + i * 37u);
        fill_f32(c0, (size_t)ce, 16200ull + i * 37u);
        memcpy(bc.contents, c0, (size_t)ce * 4u);
        CHECK(bm_gpu_tensor_contract_f32(gpu, &ccases[i], (__bridge void *)ba,
                                         (__bridge void *)bb,
                                         (__bridge void *)bc, NULL) == BM_OK);
        CHECK(check_contract_ref(&ccases[i], 0, ba.contents, bb.contents, c0,
                                 bc.contents));
        free(c0);
    }

    // 5. GPU TTM (modes 0, 1, 2) & MTTKRP (modes 0, 1, 2; R<=32, R>32, and j_splits>1)
    for (uint32_t mode = 0u; mode < 3u; mode++) {
        bm_tensor_ttm_desc td = {
            .ndim = 3u, .shape = {17u, 35u, 37u}, .mode = mode, .rank = 29u};
        uint64_t xe = 0ull, ue = 0ull, ye = 0ull;
        CHECK(bm_tensor_ttm_spans(&td, &xe, &ue, &ye) == BM_OK);
        id<MTLBuffer> bx = make_shared(dev, (size_t)xe * 4u);
        id<MTLBuffer> bu = make_shared(dev, (size_t)ue * 4u);
        id<MTLBuffer> by = make_shared(dev, (size_t)ye * 4u);
        fill_f32((float *)bx.contents, (size_t)xe, 17000ull + mode * 17u);
        fill_f32((float *)bu.contents, (size_t)ue, 17100ull + mode * 17u);
        CHECK(bm_gpu_tensor_ttm_f32(gpu, &td, (__bridge void *)bx,
                                    (__bridge void *)bu, (__bridge void *)by,
                                    NULL) == BM_OK);
        CHECK(check_ttm_ref_f32(&td, (const float *)bx.contents,
                                (const float *)bu.contents,
                                (const float *)by.contents));
    }

    const bm_tensor_mttkrp_desc mcases[] = {
        {17u, 67u, 37u, 29u, 0u},  // R <= 32 (64x32 kernel)
        {17u, 67u, 37u, 67u, 0u},  // R > 32 (64x64 kernel)
        {3u, 257u, 35u, 33u, 0u},  // small I -> j_splits > 1 + mttkrp_reduce!
        {17u, 35u, 37u, 29u, 1u},
        {17u, 35u, 37u, 29u, 2u},
    };
    for (size_t i = 0u; i < sizeof mcases / sizeof mcases[0]; i++) {
        uint64_t xe = 0ull, f1e = 0ull, f2e = 0ull, oe = 0ull;
        CHECK(bm_tensor_mttkrp_spans(&mcases[i], &xe, &f1e, &f2e, &oe) == BM_OK);
        id<MTLBuffer> bx = make_shared(dev, (size_t)xe * 4u);
        id<MTLBuffer> bf1 = make_shared(dev, (size_t)f1e * 4u);
        id<MTLBuffer> bf2 = make_shared(dev, (size_t)f2e * 4u);
        id<MTLBuffer> bo = make_shared(dev, (size_t)oe * 4u);
        fill_f32((float *)bx.contents, (size_t)xe, 18000ull + i * 29u);
        fill_f32((float *)bf1.contents, (size_t)f1e, 18100ull + i * 29u);
        fill_f32((float *)bf2.contents, (size_t)f2e, 18200ull + i * 29u);
        CHECK(bm_gpu_tensor_mttkrp_f32(gpu, &mcases[i], (__bridge void *)bx,
                                       (__bridge void *)bf1,
                                       (__bridge void *)bf2,
                                       (__bridge void *)bo, NULL) == BM_OK);
        CHECK(check_mttkrp_ref_f32(&mcases[i], (const float *)bx.contents,
                                   (const float *)bf1.contents,
                                   (const float *)bf2.contents,
                                   (const float *)bo.contents));
    }

    bm_gpu_tensor_free(gpu);
    bm_gpu_tensor_free(cpu_eng);
    bm_gpu_tensor_free(auto_eng);
}

// Tests ALL 8 public _encode APIs chained inside ONE MTLCommandBuffer with
// non-zero offsets and 0xA5 guard canaries placed immediately at
// [0, off) and [off + documented_bytes, len).
static void test_hw_encode_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_tensor *eng = NULL;
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_GPU, &eng, msg, sizeof msg) == BM_OK);

    // 1. permute_f32 (off = 4 B — non-16B aligned!)
    bm_tensor_permute_desc pd32 = {
        .ndim = 4u, .shape = {3u, 5u, 7u, 11u}, .perm = {0u, 2u, 1u, 3u}};
    const size_t p32_off = 4u, p32_sz = 3u * 5u * 7u * 11u * 4u;
    id<MTLBuffer> p32_in = make_shared(dev, p32_off + p32_sz + 64u);
    id<MTLBuffer> p32_out = make_shared(dev, p32_off + p32_sz + 64u);
    memset(p32_out.contents, 0xA5, p32_out.length);
    fill_f32((float *)((uint8_t *)p32_in.contents + p32_off), p32_sz / 4u, 20001ull);

    // 2. permute_f16 (off = 2 B — non-4B aligned!)
    bm_tensor_permute_desc pd16 = {
        .ndim = 2u, .shape = {35u, 37u}, .perm = {1u, 0u}};
    const size_t p16_off = 2u, p16_sz = 35u * 37u * 2u;
    id<MTLBuffer> p16_in = make_shared(dev, p16_off + p16_sz + 64u);
    id<MTLBuffer> p16_out = make_shared(dev, p16_off + p16_sz + 64u);
    memset(p16_out.contents, 0xA5, p16_out.length);
    fill_f16((uint16_t *)((uint8_t *)p16_in.contents + p16_off), p16_sz / 2u, 20002ull);

    // 3. permute_f64 (off = 8 B)
    bm_tensor_permute_desc pd64 = {
        .ndim = 3u, .shape = {3u, 17u, 19u}, .perm = {0u, 2u, 1u}};
    const size_t p64_off = 8u, p64_sz = 3u * 17u * 19u * 8u;
    id<MTLBuffer> p64_in = make_shared(dev, p64_off + p64_sz + 64u);
    id<MTLBuffer> p64_out = make_shared(dev, p64_off + p64_sz + 64u);
    memset(p64_out.contents, 0xA5, p64_out.length);
    fill_f64((double *)((uint8_t *)p64_in.contents + p64_off), p64_sz / 8u, 20003ull);

    // 4. bmm_f32 (off = 12 B)
    bm_tensor_bmm_desc bd32 = {3u, 19u, 21u, 23u, 0u, 0u, 0u, 0u, 0u,
                               19ull * 23u, 23ull * 21u, 19ull * 21u, 1.0, 0.0};
    const size_t b32_off = 12u;
    id<MTLBuffer> b32_a = make_shared(dev, b32_off + 3u * 19u * 23u * 4u + 64u);
    id<MTLBuffer> b32_b = make_shared(dev, b32_off + 3u * 23u * 21u * 4u + 64u);
    id<MTLBuffer> b32_c = make_shared(dev, b32_off + 3u * 19u * 21u * 4u + 64u);
    memset(b32_c.contents, 0xA5, b32_c.length);
    fill_f32((float *)((uint8_t *)b32_a.contents + b32_off), 3u * 19u * 23u, 20004ull);
    fill_f32((float *)((uint8_t *)b32_b.contents + b32_off), 3u * 23u * 21u, 20005ull);

    // 5. bmm_f16 (off = 6 B)
    bm_tensor_bmm_desc bd16 = {3u, 17u, 19u, 21u, 0u, 0u, 0u, 0u, 0u,
                               17ull * 21u, 21ull * 19u, 17ull * 19u, 1.0, 0.0};
    const size_t b16_off = 6u;
    id<MTLBuffer> b16_a = make_shared(dev, b16_off + 3u * 17u * 21u * 2u + 64u);
    id<MTLBuffer> b16_b = make_shared(dev, b16_off + 3u * 21u * 19u * 2u + 64u);
    id<MTLBuffer> b16_c = make_shared(dev, b16_off + 3u * 17u * 19u * 2u + 64u);
    memset(b16_c.contents, 0xA5, b16_c.length);
    fill_f16((uint16_t *)((uint8_t *)b16_a.contents + b16_off), 3u * 17u * 21u, 20006ull);
    fill_f16((uint16_t *)((uint8_t *)b16_b.contents + b16_off), 3u * 21u * 19u, 20007ull);

    // 6. contract_f32 (general non-canonical using scratch pool, off = 20 B)
    bm_tensor_contract_desc cd32 = {
        .ndim_a = 4u, .ndim_b = 4u, .ndim_c = 4u,
        .shape_a = {2u, 3u, 4u, 5u}, .shape_b = {4u, 5u, 3u, 6u},
        .axes_a = {'a', 'i', 'b', 'j'}, .axes_b = {'b', 'j', 'c', 'k'},
        .axes_c = {'c', 'a', 'k', 'i'}, .alpha = 1.0, .beta = 0.0};
    const size_t c32_off = 20u;
    const size_t ca_sz = 120u * 4u, cb_sz = 360u * 4u, cc_sz = 108u * 4u;
    id<MTLBuffer> c32_a = make_shared(dev, c32_off + ca_sz + 64u);
    id<MTLBuffer> c32_b = make_shared(dev, c32_off + cb_sz + 64u);
    id<MTLBuffer> c32_c = make_shared(dev, c32_off + cc_sz + 64u);
    memset(c32_c.contents, 0xA5, c32_c.length);
    fill_f32((float *)((uint8_t *)c32_a.contents + c32_off), 120u, 20008ull);
    fill_f32((float *)((uint8_t *)c32_b.contents + c32_off), 360u, 20009ull);

    // 7. ttm_f32 (off = 28 B)
    bm_tensor_ttm_desc td32 = {
        .ndim = 3u, .shape = {5u, 11u, 13u}, .mode = 1u, .rank = 9u};
    const size_t t32_off = 28u;
    id<MTLBuffer> t32_x = make_shared(dev, t32_off + 5u * 11u * 13u * 4u + 64u);
    id<MTLBuffer> t32_u = make_shared(dev, t32_off + 9u * 11u * 4u + 64u);
    id<MTLBuffer> t32_y = make_shared(dev, t32_off + 5u * 9u * 13u * 4u + 64u);
    memset(t32_y.contents, 0xA5, t32_y.length);
    fill_f32((float *)((uint8_t *)t32_x.contents + t32_off), 5u * 11u * 13u, 20010ull);
    fill_f32((float *)((uint8_t *)t32_u.contents + t32_off), 9u * 11u, 20011ull);

    // 8. mttkrp_f32 (small I triggering j_splits>1 scratch pool, off = 36 B)
    bm_tensor_mttkrp_desc md32 = {3u, 257u, 19u, 17u, 0u};
    const size_t m32_off = 36u;
    id<MTLBuffer> m32_x = make_shared(dev, m32_off + 3u * 257u * 19u * 4u + 64u);
    id<MTLBuffer> m32_f1 = make_shared(dev, m32_off + 257u * 17u * 4u + 64u);
    id<MTLBuffer> m32_f2 = make_shared(dev, m32_off + 19u * 17u * 4u + 64u);
    id<MTLBuffer> m32_o = make_shared(dev, m32_off + 3u * 17u * 4u + 64u);
    memset(m32_o.contents, 0xA5, m32_o.length);
    fill_f32((float *)((uint8_t *)m32_x.contents + m32_off), 3u * 257u * 19u, 20012ull);
    fill_f32((float *)((uint8_t *)m32_f1.contents + m32_off), 257u * 17u, 20013ull);
    fill_f32((float *)((uint8_t *)m32_f2.contents + m32_off), 19u * 17u, 20014ull);

    // Encode ALL 8 operations inside ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(cb != nil);
    CHECK(bm_gpu_tensor_permute_f32_encode(
              eng, (__bridge void *)cb, &pd32, (__bridge void *)p32_in, p32_off,
              (__bridge void *)p32_out, p32_off) == BM_OK);
    CHECK(bm_gpu_tensor_permute_f16_encode(
              eng, (__bridge void *)cb, &pd16, (__bridge void *)p16_in, p16_off,
              (__bridge void *)p16_out, p16_off) == BM_OK);
    CHECK(bm_gpu_tensor_permute_f64_encode(
              eng, (__bridge void *)cb, &pd64, (__bridge void *)p64_in, p64_off,
              (__bridge void *)p64_out, p64_off) == BM_OK);
    CHECK(bm_gpu_tensor_bmm_f32_encode(
              eng, (__bridge void *)cb, &bd32, (__bridge void *)b32_a, b32_off,
              (__bridge void *)b32_b, b32_off, (__bridge void *)b32_c,
              b32_off) == BM_OK);
    CHECK(bm_gpu_tensor_bmm_f16_encode(
              eng, (__bridge void *)cb, &bd16, (__bridge void *)b16_a, b16_off,
              (__bridge void *)b16_b, b16_off, (__bridge void *)b16_c,
              b16_off) == BM_OK);
    CHECK(bm_gpu_tensor_contract_f32_encode(
              eng, (__bridge void *)cb, &cd32, (__bridge void *)c32_a, c32_off,
              (__bridge void *)c32_b, c32_off, (__bridge void *)c32_c,
              c32_off) == BM_OK);
    CHECK(bm_gpu_tensor_ttm_f32_encode(
              eng, (__bridge void *)cb, &td32, (__bridge void *)t32_x, t32_off,
              (__bridge void *)t32_u, t32_off, (__bridge void *)t32_y,
              t32_off) == BM_OK);
    CHECK(bm_gpu_tensor_mttkrp_f32_encode(
              eng, (__bridge void *)cb, &md32, (__bridge void *)m32_x, m32_off,
              (__bridge void *)m32_f1, m32_off, (__bridge void *)m32_f2, m32_off,
              (__bridge void *)m32_o, m32_off) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify ALL 8 outputs AND ALL 16 pre/post 0xA5 canary regions!
    CHECK(check_canaries((const uint8_t *)p32_out.contents, p32_off, p32_sz,
                         p32_out.length));
    CHECK(check_canaries((const uint8_t *)p16_out.contents, p16_off, p16_sz,
                         p16_out.length));
    CHECK(check_canaries((const uint8_t *)p64_out.contents, p64_off, p64_sz,
                         p64_out.length));
    CHECK(check_canaries((const uint8_t *)b32_c.contents, b32_off,
                         3u * 19u * 21u * 4u, b32_c.length));
    CHECK(check_canaries((const uint8_t *)b16_c.contents, b16_off,
                         3u * 17u * 19u * 2u, b16_c.length));
    CHECK(check_canaries((const uint8_t *)c32_c.contents, c32_off, cc_sz,
                         c32_c.length));
    CHECK(check_canaries((const uint8_t *)t32_y.contents, t32_off,
                         5u * 9u * 13u * 4u, t32_y.length));
    CHECK(check_canaries((const uint8_t *)m32_o.contents, m32_off,
                         3u * 17u * 4u, m32_o.length));

    uint8_t *rp32 = (uint8_t *)malloc(p32_sz);
    ref_permute_bytes(&pd32, (const uint8_t *)p32_in.contents + p32_off, rp32, 4u);
    CHECK(memcmp((const uint8_t *)p32_out.contents + p32_off, rp32, p32_sz) == 0);
    free(rp32);

    uint8_t *rp16 = (uint8_t *)malloc(p16_sz);
    ref_permute_bytes(&pd16, (const uint8_t *)p16_in.contents + p16_off, rp16, 2u);
    CHECK(memcmp((const uint8_t *)p16_out.contents + p16_off, rp16, p16_sz) == 0);
    free(rp16);

    uint8_t *rp64 = (uint8_t *)malloc(p64_sz);
    ref_permute_bytes(&pd64, (const uint8_t *)p64_in.contents + p64_off, rp64, 8u);
    CHECK(memcmp((const uint8_t *)p64_out.contents + p64_off, rp64, p64_sz) == 0);
    free(rp64);

    CHECK(check_bmm_ref_f32(&bd32,
                            (const float *)((const uint8_t *)b32_a.contents + b32_off),
                            (const float *)((const uint8_t *)b32_b.contents + b32_off),
                            NULL,
                            (const float *)((const uint8_t *)b32_c.contents + b32_off)));
    CHECK(check_bmm_ref_f16(&bd16,
                            (const uint16_t *)((const uint8_t *)b16_a.contents + b16_off),
                            (const uint16_t *)((const uint8_t *)b16_b.contents + b16_off),
                            NULL,
                            (const uint16_t *)((const uint8_t *)b16_c.contents + b16_off)));
    CHECK(check_contract_ref(&cd32, 0,
                             (const uint8_t *)c32_a.contents + c32_off,
                             (const uint8_t *)c32_b.contents + c32_off, NULL,
                             (const uint8_t *)c32_c.contents + c32_off));
    CHECK(check_ttm_ref_f32(&td32,
                            (const float *)((const uint8_t *)t32_x.contents + t32_off),
                            (const float *)((const uint8_t *)t32_u.contents + t32_off),
                            (const float *)((const uint8_t *)t32_y.contents + t32_off)));
    CHECK(check_mttkrp_ref_f32(&md32,
                               (const float *)((const uint8_t *)m32_x.contents + m32_off),
                               (const float *)((const uint8_t *)m32_f1.contents + m32_off),
                               (const float *)((const uint8_t *)m32_f2.contents + m32_off),
                               (const float *)((const uint8_t *)m32_o.contents + m32_off)));

    bm_gpu_tensor_free(eng);
}

// Tests extreme 0.01/0.99 splits and 8-call adaptive steady-state + shape-switch
// recalibration across odd ragged dimensions where slice_bytes % 128 != 0.
static void test_hw_hetero_extremes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_tensor *het = NULL;
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_HETERO, &het, msg,
                               sizeof msg) == BM_OK);
    const float splits[] = {0.01f, 0.99f, 0.0f};

    // 1. Odd ragged permute (slice_bytes = 5*7*13*4 = 1820 B -> step = 32!)
    bm_tensor_permute_desc pd = {
        .ndim = 4u, .shape = {67u, 5u, 7u, 13u}, .perm = {0u, 2u, 1u, 3u}};
    const size_t pe = 67u * 5u * 7u * 13u;
    id<MTLBuffer> pi = make_shared(dev, pe * 4u);
    id<MTLBuffer> po = make_shared(dev, pe * 4u);
    float *pref = (float *)malloc(pe * 4u);
    fill_f32((float *)pi.contents, pe, 21001ull);
    ref_permute_bytes(&pd, (const uint8_t *)pi.contents, (uint8_t *)pref, 4u);

    // 2. Odd ragged batched BMM (batch = 67, m = 17, n = 19, k = 23 -> step = 32!)
    //    AND single-batch odd row-split BMM (batch = 1, m = 131, ldc = 23!)
    bm_tensor_bmm_desc bd_b = {67u, 17u, 19u, 23u, 0u, 0u, 0u, 0u, 0u,
                               17ull * 23u, 23ull * 19u, 17ull * 19u, 1.0, 0.0};
    id<MTLBuffer> ba = make_shared(dev, 67u * 17u * 23u * 4u);
    id<MTLBuffer> bb = make_shared(dev, 67u * 23u * 19u * 4u);
    id<MTLBuffer> bc = make_shared(dev, 67u * 17u * 19u * 4u);
    fill_f32((float *)ba.contents, 67u * 17u * 23u, 21002ull);
    fill_f32((float *)bb.contents, 67u * 23u * 19u, 21003ull);

    bm_tensor_bmm_desc bd_r = {1u, 131u, 19u, 37u, 0u, 0u, 0u, 0u, 23u,
                               0ull, 0ull, 0ull, 1.0, 0.0};
    id<MTLBuffer> ra = make_shared(dev, 131u * 37u * 4u);
    id<MTLBuffer> rb = make_shared(dev, 37u * 19u * 4u);
    id<MTLBuffer> rc = make_shared(dev, 131u * 23u * 4u);
    fill_f32((float *)ra.contents, 131u * 37u, 21004ull);
    fill_f32((float *)rb.contents, 37u * 19u, 21005ull);

    // 3. Odd ragged TTM mode 1 (outer = 67, R = 13, inner = 19 -> step = 32!)
    bm_tensor_ttm_desc td = {
        .ndim = 3u, .shape = {67u, 17u, 19u}, .mode = 1u, .rank = 13u};
    id<MTLBuffer> tx = make_shared(dev, 67u * 17u * 19u * 4u);
    id<MTLBuffer> tu = make_shared(dev, 13u * 17u * 4u);
    id<MTLBuffer> ty = make_shared(dev, 67u * 13u * 19u * 4u);
    fill_f32((float *)tx.contents, 67u * 17u * 19u, 21006ull);
    fill_f32((float *)tu.contents, 13u * 17u, 21007ull);

    // 4. Odd ragged MTTKRP modes 0, 1, 2 (R = 13 -> row_bytes = 52 B -> step = 32!)
    bm_tensor_mttkrp_desc md0 = {67u, 19u, 17u, 13u, 0u};
    id<MTLBuffer> mx = make_shared(dev, 67u * 19u * 17u * 4u);
    id<MTLBuffer> mf1 = make_shared(dev, 19u * 13u * 4u);
    id<MTLBuffer> mf2 = make_shared(dev, 17u * 13u * 4u);
    id<MTLBuffer> mo = make_shared(dev, 67u * 13u * 4u);
    fill_f32((float *)mx.contents, 67u * 19u * 17u, 21008ull);
    fill_f32((float *)mf1.contents, 19u * 13u, 21009ull);
    fill_f32((float *)mf2.contents, 17u * 13u, 21010ull);

    for (size_t s = 0u; s < 3u; s++) {
        CHECK(bm_gpu_tensor_set_split(het, splits[s]) == BM_OK);
        const int reps = (splits[s] == 0.0f) ? 8 : 2;
        for (int r = 0; r < reps; r++) {
            memset(po.contents, 0, pe * 4u);
            CHECK(bm_gpu_tensor_permute_f32(het, &pd, (__bridge void *)pi,
                                            (__bridge void *)po, NULL) == BM_OK);
            CHECK(memcmp(po.contents, pref, pe * 4u) == 0);

            memset(bc.contents, 0, 67u * 17u * 19u * 4u);
            CHECK(bm_gpu_tensor_bmm_f32(het, &bd_b, (__bridge void *)ba,
                                        (__bridge void *)bb,
                                        (__bridge void *)bc, NULL) == BM_OK);
            CHECK(check_bmm_ref_f32(&bd_b, (const float *)ba.contents,
                                    (const float *)bb.contents, NULL,
                                    (const float *)bc.contents));

            memset(rc.contents, 0, 131u * 23u * 4u);
            CHECK(bm_gpu_tensor_bmm_f32(het, &bd_r, (__bridge void *)ra,
                                        (__bridge void *)rb,
                                        (__bridge void *)rc, NULL) == BM_OK);
            CHECK(check_bmm_ref_f32(&bd_r, (const float *)ra.contents,
                                    (const float *)rb.contents, NULL,
                                    (const float *)rc.contents));

            memset(ty.contents, 0, 67u * 13u * 19u * 4u);
            CHECK(bm_gpu_tensor_ttm_f32(het, &td, (__bridge void *)tx,
                                        (__bridge void *)tu,
                                        (__bridge void *)ty, NULL) == BM_OK);
            CHECK(check_ttm_ref_f32(&td, (const float *)tx.contents,
                                    (const float *)tu.contents,
                                    (const float *)ty.contents));

            memset(mo.contents, 0, 67u * 13u * 4u);
            CHECK(bm_gpu_tensor_mttkrp_f32(het, &md0, (__bridge void *)mx,
                                           (__bridge void *)mf1,
                                           (__bridge void *)mf2,
                                           (__bridge void *)mo, NULL) == BM_OK);
            CHECK(check_mttkrp_ref_f32(&md0, (const float *)mx.contents,
                                       (const float *)mf1.contents,
                                       (const float *)mf2.contents,
                                       (const float *)mo.contents));
        }
    }

    // Shape-switch recalibration check on same handle
    bm_tensor_bmm_desc bd_b2 = {16u, 64u, 64u, 64u, 0u, 0u, 0u, 0u, 0u,
                                4096ull, 4096ull, 4096ull, 1.0, 0.0};
    id<MTLBuffer> a2 = make_shared(dev, 16u * 4096u * 4u);
    id<MTLBuffer> b2 = make_shared(dev, 16u * 4096u * 4u);
    id<MTLBuffer> c2 = make_shared(dev, 16u * 4096u * 4u);
    fill_f32((float *)a2.contents, 16u * 4096u, 21020ull);
    fill_f32((float *)b2.contents, 16u * 4096u, 21021ull);
    for (int r = 0; r < 6; r++) {
        CHECK(bm_gpu_tensor_bmm_f32(het, &bd_b2, (__bridge void *)a2,
                                    (__bridge void *)b2, (__bridge void *)c2,
                                    NULL) == BM_OK);
        CHECK(check_bmm_ref_f32(&bd_b2, (const float *)a2.contents,
                                (const float *)b2.contents, NULL,
                                (const float *)c2.contents));
    }

    free(pref);
    bm_gpu_tensor_free(het);
}

// Verifies every active buffer slot individually set to MTLStorageModePrivate:
//   CPU / HETERO -> BM_ERR_ARG
//   GPU / AUTO   -> BM_OK (BM_ERR_UNSUPPORTED for FP64 arithmetic)
//   _encode      -> BM_OK on all-private buffers
static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_tensor *e_cpu = NULL, *e_het = NULL, *e_gpu = NULL, *e_auto = NULL;
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_CPU, &e_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_HETERO, &e_het, msg,
                               sizeof msg) == BM_OK);
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_GPU, &e_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_AUTO, &e_auto, msg,
                               sizeof msg) == BM_OK);

    // Permute (2 slots) across f32, f16, f64
    bm_tensor_permute_desc pd = {
        .ndim = 2u, .shape = {16u, 16u}, .perm = {1u, 0u}};
    id<MTLBuffer> sh = make_shared(dev, 256u * 8u);
    id<MTLBuffer> sh2 = make_shared(dev, 256u * 8u);
    id<MTLBuffer> pr = make_private(dev, 256u * 8u);
    for (int slot = 0; slot < 2; slot++) {
        void *b0 = (__bridge void *)(slot == 0 ? pr : sh);
        void *b1 = (__bridge void *)(slot == 1 ? pr : sh2);
        CHECK(bm_gpu_tensor_permute_f32(e_cpu, &pd, b0, b1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_permute_f32(e_het, &pd, b0, b1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_permute_f32(e_gpu, &pd, b0, b1, NULL) == BM_OK);
        CHECK(bm_gpu_tensor_permute_f32(e_auto, &pd, b0, b1, NULL) == BM_OK);

        CHECK(bm_gpu_tensor_permute_f16(e_cpu, &pd, b0, b1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_permute_f16(e_het, &pd, b0, b1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_permute_f16(e_gpu, &pd, b0, b1, NULL) == BM_OK);
        CHECK(bm_gpu_tensor_permute_f16(e_auto, &pd, b0, b1, NULL) == BM_OK);

        CHECK(bm_gpu_tensor_permute_f64(e_cpu, &pd, b0, b1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_permute_f64(e_het, &pd, b0, b1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_permute_f64(e_gpu, &pd, b0, b1, NULL) == BM_OK);
        CHECK(bm_gpu_tensor_permute_f64(e_auto, &pd, b0, b1, NULL) == BM_OK);
    }

    // BMM (3 slots) across f32, f16, f64
    bm_tensor_bmm_desc bd = {2u, 16u, 16u, 16u, 0u, 0u, 0u, 0u, 0u,
                             256ull, 256ull, 256ull, 1.0, 0.0};
    id<MTLBuffer> sA = make_shared(dev, 512u * 8u);
    id<MTLBuffer> sB = make_shared(dev, 512u * 8u);
    id<MTLBuffer> sC = make_shared(dev, 512u * 8u);
    id<MTLBuffer> pX = make_private(dev, 512u * 8u);
    for (int slot = 0; slot < 3; slot++) {
        void *a = (__bridge void *)(slot == 0 ? pX : sA);
        void *b = (__bridge void *)(slot == 1 ? pX : sB);
        void *c = (__bridge void *)(slot == 2 ? pX : sC);
        CHECK(bm_gpu_tensor_bmm_f32(e_cpu, &bd, a, b, c, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_bmm_f32(e_het, &bd, a, b, c, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_bmm_f32(e_gpu, &bd, a, b, c, NULL) == BM_OK);
        CHECK(bm_gpu_tensor_bmm_f32(e_auto, &bd, a, b, c, NULL) == BM_OK);

        CHECK(bm_gpu_tensor_bmm_f16(e_cpu, &bd, a, b, c, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_bmm_f16(e_het, &bd, a, b, c, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_bmm_f16(e_gpu, &bd, a, b, c, NULL) == BM_OK);
        CHECK(bm_gpu_tensor_bmm_f16(e_auto, &bd, a, b, c, NULL) == BM_OK);

        CHECK(bm_gpu_tensor_bmm_f64(e_cpu, &bd, a, b, c, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_bmm_f64(e_het, &bd, a, b, c, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_bmm_f64(e_gpu, &bd, a, b, c, NULL) == BM_ERR_UNSUPPORTED);
        CHECK(bm_gpu_tensor_bmm_f64(e_auto, &bd, a, b, c, NULL) == BM_ERR_UNSUPPORTED);
    }

    // Contract (3 slots) f32 & f64
    bm_tensor_contract_desc cd = {
        .ndim_a = 3u, .ndim_b = 3u, .ndim_c = 3u,
        .shape_a = {2u, 16u, 16u}, .shape_b = {2u, 16u, 16u},
        .axes_a = {'b', 'i', 'j'}, .axes_b = {'b', 'j', 'k'},
        .axes_c = {'b', 'i', 'k'}, .alpha = 1.0, .beta = 0.0};
    for (int slot = 0; slot < 3; slot++) {
        void *a = (__bridge void *)(slot == 0 ? pX : sA);
        void *b = (__bridge void *)(slot == 1 ? pX : sB);
        void *c = (__bridge void *)(slot == 2 ? pX : sC);
        CHECK(bm_gpu_tensor_contract_f32(e_cpu, &cd, a, b, c, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_contract_f32(e_het, &cd, a, b, c, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_contract_f32(e_gpu, &cd, a, b, c, NULL) == BM_OK);
        CHECK(bm_gpu_tensor_contract_f32(e_auto, &cd, a, b, c, NULL) == BM_OK);

        CHECK(bm_gpu_tensor_contract_f64(e_cpu, &cd, a, b, c, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_contract_f64(e_het, &cd, a, b, c, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_contract_f64(e_gpu, &cd, a, b, c, NULL) == BM_ERR_UNSUPPORTED);
        CHECK(bm_gpu_tensor_contract_f64(e_auto, &cd, a, b, c, NULL) == BM_ERR_UNSUPPORTED);
    }

    // TTM (3 slots)
    bm_tensor_ttm_desc td = {
        .ndim = 3u, .shape = {4u, 8u, 8u}, .mode = 1u, .rank = 8u};
    for (int slot = 0; slot < 3; slot++) {
        void *x = (__bridge void *)(slot == 0 ? pX : sA);
        void *u = (__bridge void *)(slot == 1 ? pX : sB);
        void *y = (__bridge void *)(slot == 2 ? pX : sC);
        CHECK(bm_gpu_tensor_ttm_f32(e_cpu, &td, x, u, y, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_ttm_f32(e_het, &td, x, u, y, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_ttm_f32(e_gpu, &td, x, u, y, NULL) == BM_OK);
        CHECK(bm_gpu_tensor_ttm_f32(e_auto, &td, x, u, y, NULL) == BM_OK);
    }

    // MTTKRP (4 slots)
    bm_tensor_mttkrp_desc md = {8u, 8u, 8u, 8u, 0u};
    id<MTLBuffer> sD = make_shared(dev, 512u * 4u);
    for (int slot = 0; slot < 4; slot++) {
        void *x = (__bridge void *)(slot == 0 ? pX : sA);
        void *f1 = (__bridge void *)(slot == 1 ? pX : sB);
        void *f2 = (__bridge void *)(slot == 2 ? pX : sC);
        void *o = (__bridge void *)(slot == 3 ? pX : sD);
        CHECK(bm_gpu_tensor_mttkrp_f32(e_cpu, &md, x, f1, f2, o, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_mttkrp_f32(e_het, &md, x, f1, f2, o, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tensor_mttkrp_f32(e_gpu, &md, x, f1, f2, o, NULL) == BM_OK);
        CHECK(bm_gpu_tensor_mttkrp_f32(e_auto, &md, x, f1, f2, o, NULL) == BM_OK);
    }

    // All-private _encode blit transfer
    {
        id<MTLBuffer> pr_a = make_private(dev, 512u * 4u);
        id<MTLBuffer> pr_b = make_private(dev, 512u * 4u);
        id<MTLBuffer> pr_c = make_private(dev, 512u * 4u);
        fill_f32((float *)sA.contents, 512u, 22001ull);
        fill_f32((float *)sB.contents, 512u, 22002ull);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:sA sourceOffset:0 toBuffer:pr_a destinationOffset:0 size:512u * 4u];
        [bl copyFromBuffer:sB sourceOffset:0 toBuffer:pr_b destinationOffset:0 size:512u * 4u];
        [bl endEncoding];
        CHECK(bm_gpu_tensor_bmm_f32_encode(e_gpu, (__bridge void *)cb, &bd,
                                           (__bridge void *)pr_a, 0u,
                                           (__bridge void *)pr_b, 0u,
                                           (__bridge void *)pr_c, 0u) == BM_OK);
        id<MTLBlitCommandEncoder> bl2 = [cb blitCommandEncoder];
        [bl2 copyFromBuffer:pr_c sourceOffset:0 toBuffer:sC destinationOffset:0 size:512u * 4u];
        [bl2 endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        CHECK(check_bmm_ref_f32(&bd, (const float *)sA.contents,
                                (const float *)sB.contents, NULL,
                                (const float *)sC.contents));
    }

    bm_gpu_tensor_free(e_cpu);
    bm_gpu_tensor_free(e_het);
    bm_gpu_tensor_free(e_gpu);
    bm_gpu_tensor_free(e_auto);
}

static void test_hw_apple_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_tensor *gpu = NULL;
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_GPU, &gpu, msg, sizeof msg) == BM_OK);

    // 1. 4D Permute parity vs MPSGraph transposeTensor
    {
        bm_tensor_permute_desc pd = {
            .ndim = 4u, .shape = {4u, 8u, 16u, 32u}, .perm = {0u, 2u, 1u, 3u}};
        const size_t n = 4u * 8u * 16u * 32u;
        id<MTLBuffer> bi = make_shared(dev, n * 4u);
        id<MTLBuffer> bo = make_shared(dev, n * 4u);
        id<MTLBuffer> ba = make_shared(dev, n * 4u);
        fill_f32((float *)bi.contents, n, 23001ull);
        CHECK(bm_gpu_tensor_permute_f32(gpu, &pd, (__bridge void *)bi,
                                        (__bridge void *)bo, NULL) == BM_OK);
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *x = [g placeholderWithShape:@[@4, @8, @16, @32]
                                           dataType:MPSDataTypeFloat32
                                               name:@"x"];
        MPSGraphTensor *y = [g transposeTensor:x dimension:1 withDimension:2 name:nil];
        MPSGraphTensorData *xd = [[MPSGraphTensorData alloc] initWithMTLBuffer:bi
                                                                         shape:@[@4, @8, @16, @32]
                                                                      dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *yd = [[MPSGraphTensorData alloc] initWithMTLBuffer:ba
                                                                         shape:@[@4, @16, @8, @32]
                                                                      dataType:MPSDataTypeFloat32];
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
        [g encodeToCommandBuffer:mcb
                           feeds:@{x : xd}
                targetOperations:nil
               resultsDictionary:@{y : yd}
             executionDescriptor:nil];
        [mcb commit];
        [mcb waitUntilCompleted];
        CHECK(memcmp(bo.contents, ba.contents, n * 4u) == 0);
    }

    // 2. Batched FP32 GEMM parity vs MPSMatrixMultiplication + Accelerate cblas_sgemm
    {
        const uint32_t B = 8u, M = 64u, N = 64u, K = 64u;
        bm_tensor_bmm_desc bd = {B, M, N, K, 0u, 0u, 0u, 0u, 0u,
                                 M * K, K * N, M * N, 1.0, 0.0};
        id<MTLBuffer> ba = make_shared(dev, B * M * K * 4u);
        id<MTLBuffer> bb = make_shared(dev, B * K * N * 4u);
        id<MTLBuffer> bc = make_shared(dev, B * M * N * 4u);
        id<MTLBuffer> bmps = make_shared(dev, B * M * N * 4u);
        fill_f32((float *)ba.contents, B * M * K, 23002ull);
        fill_f32((float *)bb.contents, B * K * N, 23003ull);
        CHECK(bm_gpu_tensor_bmm_f32(gpu, &bd, (__bridge void *)ba,
                                    (__bridge void *)bb, (__bridge void *)bc,
                                    NULL) == BM_OK);

        MPSMatrixDescriptor *da = [MPSMatrixDescriptor
            matrixDescriptorWithRows:M columns:K matrices:B rowBytes:K * 4u
                         matrixBytes:M * K * 4u dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *db = [MPSMatrixDescriptor
            matrixDescriptorWithRows:K columns:N matrices:B rowBytes:N * 4u
                         matrixBytes:K * N * 4u dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor
            matrixDescriptorWithRows:M columns:N matrices:B rowBytes:N * 4u
                         matrixBytes:M * N * 4u dataType:MPSDataTypeFloat32];
        MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:ba descriptor:da];
        MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:bb descriptor:db];
        MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:bmps descriptor:dc];
        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:dev transposeLeft:NO transposeRight:NO
                resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
        mm.batchSize = B;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
        [cb commit];
        [cb waitUntilCompleted];

        const float *ours = (const float *)bc.contents;
        const float *ref = (const float *)bmps.contents;
        float max_diff = 0.0f;
        for (size_t i = 0u; i < B * M * N; i++) {
            float d = fabsf(ours[i] - ref[i]);
            if (d > max_diff) {
                max_diff = d;
            }
        }
        CHECK(max_diff < 1e-4f);

        // Also check Accelerate cblas_dgemm parity for FP64 BMM
        double *da64 = (double *)malloc(B * M * K * 8u);
        double *db64 = (double *)malloc(B * K * N * 8u);
        double *dc_ours = (double *)malloc(B * M * N * 8u);
        double *dc_acc = (double *)malloc(B * M * N * 8u);
        fill_f64(da64, B * M * K, 23004ull);
        fill_f64(db64, B * K * N, 23005ull);
        CHECK(bm_cpu_tensor_bmm_f64(&bd, da64, db64, dc_ours, 0u) == BM_OK);
        for (uint32_t bi = 0u; bi < B; bi++) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M,
                        (int)N, (int)K, 1.0, da64 + bi * M * K, (int)K,
                        db64 + bi * K * N, (int)N, 0.0, dc_acc + bi * M * N,
                        (int)N);
        }
        double max_d64 = 0.0;
        for (size_t i = 0u; i < B * M * N; i++) {
            double d = fabs(dc_ours[i] - dc_acc[i]);
            if (d > max_d64) {
                max_d64 = d;
            }
        }
        CHECK(max_d64 < 1e-11);
        free(da64);
        free(db64);
        free(dc_ours);
        free(dc_acc);
    }

    bm_gpu_tensor_free(gpu);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_tensor *gpu;
    bm_gpu_tensor *het;
    uint32_t tid;
    int ok;
} hw_tsan_arg;

static void *hw_tsan_worker(void *p)
{
    hw_tsan_arg *a = (hw_tsan_arg *)p;
    a->ok = 1;
    @autoreleasepool {
        const uint64_t seed = 25000ull + a->tid * 97ull;
        bm_tensor_bmm_desc bd = {16u, 33u, 35u, 37u, 0u, 0u, 0u, 0u, 0u,
                                 33ull * 37u, 37ull * 35u, 33ull * 35u, 1.0, 0.0};
        id<MTLBuffer> ba = make_shared(a->dev, 16u * 33u * 37u * 4u);
        id<MTLBuffer> bb = make_shared(a->dev, 16u * 37u * 35u * 4u);
        id<MTLBuffer> bc = make_shared(a->dev, 16u * 33u * 35u * 4u);
        fill_f32((float *)ba.contents, 16u * 33u * 37u, seed);
        fill_f32((float *)bb.contents, 16u * 37u * 35u, seed + 1u);

        // Non-canonical contract exercising BmTensorScratchPool concurrently
        bm_tensor_contract_desc cd = {
            .ndim_a = 4u, .ndim_b = 4u, .ndim_c = 4u,
            .shape_a = {2u, 3u, 4u, 5u}, .shape_b = {4u, 5u, 3u, 6u},
            .axes_a = {'a', 'i', 'b', 'j'}, .axes_b = {'b', 'j', 'c', 'k'},
            .axes_c = {'c', 'a', 'k', 'i'}, .alpha = 1.0, .beta = 0.0};
        id<MTLBuffer> ca = make_shared(a->dev, 120u * 4u);
        id<MTLBuffer> cb_b = make_shared(a->dev, 360u * 4u);
        id<MTLBuffer> cc = make_shared(a->dev, 108u * 4u);
        fill_f32((float *)ca.contents, 120u, seed + 2u);
        fill_f32((float *)cb_b.contents, 360u, seed + 3u);

        for (int it = 0; it < 3; it++) {
            if (bm_gpu_tensor_bmm_f32(a->gpu, &bd, (__bridge void *)ba,
                                      (__bridge void *)bb, (__bridge void *)bc,
                                      NULL) != BM_OK ||
                !check_bmm_ref_f32(&bd, (const float *)ba.contents,
                                   (const float *)bb.contents, NULL,
                                   (const float *)bc.contents)) {
                a->ok = 0;
            }
            if (bm_gpu_tensor_bmm_f32(a->het, &bd, (__bridge void *)ba,
                                      (__bridge void *)bb, (__bridge void *)bc,
                                      NULL) != BM_OK ||
                !check_bmm_ref_f32(&bd, (const float *)ba.contents,
                                   (const float *)bb.contents, NULL,
                                   (const float *)bc.contents)) {
                a->ok = 0;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_tensor_contract_f32_encode(
                    a->gpu, (__bridge void *)cb, &cd, (__bridge void *)ca, 0u,
                    (__bridge void *)cb_b, 0u, (__bridge void *)cc, 0u) != BM_OK) {
                a->ok = 0;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted ||
                !check_contract_ref(&cd, 0, ca.contents, cb_b.contents, NULL,
                                    cc.contents)) {
                a->ok = 0;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_tensor *gpu = NULL, *het = NULL;
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_GPU, &gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_tensor_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TENSOR_HETERO, &het, msg,
                               sizeof msg) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].gpu = gpu;
        args[i].het = het;
        args[i].tid = i;
        args[i].ok = 0;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(args[i].ok == 1);
    }
    bm_gpu_tensor_free(gpu);
    bm_gpu_tensor_free(het);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (q != nil) {
                test_hw_validation(dev, q);
                test_hw_gpu_ops(dev, q);
                test_hw_encode_canaries(dev, q);
                test_hw_hetero_extremes(dev, q);
                test_hw_private_matrix(dev, q);
                test_hw_apple_parity(dev, q);
                test_hw_tsan_stress(dev, q);
            }
        } else {
            test_validation();
            test_cpu_permute();
            test_cpu_bmm();
            test_cpu_contract();
            test_cpu_ttm_mttkrp();
            test_cpu_tsan_stress();
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
