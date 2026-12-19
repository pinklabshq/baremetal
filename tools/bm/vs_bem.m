// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/bem.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define BVS_THREADS 10u
#define BVS_MAX_RAM_BYTES (6ull << 30)
#define BVS_MATRIX_BUDGET (4ull << 30)
#define BVS_PI 3.14159265358979323846
#define BVS_K 4.0f
#define BVS_TORUS_R 1.0f
#define BVS_TORUS_A 0.4f
#define BVS_CHECK_ROWS 256u
#define BVS_TRIAL_SAMPLES 3
#define BVS_TRIAL_WARM_NS 15000000ull
#define BVS_SPIN_TIMEOUT_NS 60000000000ull
#define BVS_MPSG_TILE_ELEMS (1u << 22)
#define BVS_MPSG_MAX_TILES 1024u
#define BVS_MAX_CANDS 8
#define BVS_RESTART 30u

typedef enum bvs_kind {
    BK_ASM = 0,
    BK_MV = 1,
    BK_FMM_LAP = 2,
    BK_FMM_HELM = 3,
    BK_SOLVE = 4,
    BK_EVAL = 5,
} bvs_kind;

typedef enum bvs_cand {
    BC_GCD = 0,
    BC_VFORCE = 1,
    BC_GEMV = 2,
    BC_LAPACK = 3,
    BC_GMRES = 4,
    BC_MPSG_EX_L1 = 5,
    BC_MPSG_EX_L0 = 6,
    BC_MPSG_L1 = 7,
    BC_MPSG_L0 = 8,
} bvs_cand;

static id<MTLDevice> g_bvs_dev;
static id<MTLCommandQueue> g_bvs_q;
static id<MTLSharedEvent> g_bvs_ev;
static uint64_t g_bvs_sig;

static bm_status bvs_open_metal(char *message, size_t message_size)
{
    if (g_bvs_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size,
                 "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_bvs_dev = dev;
    g_bvs_q = q;
    g_bvs_ev = ev;
    return BM_OK;
}

static inline int is_mpsg(bvs_cand c)
{
    return c >= BC_MPSG_EX_L1 && c <= BC_MPSG_L0;
}

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    return [g_bvs_dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_bvs_sig;
    [mcb encodeSignalEvent:g_bvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_bvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > BVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// Torus shape for N panels: N = 2 n_u n_v with n_v the largest divisor of
// N / 2 at most sqrt(N / 4), so the panels stay close to equilateral.
static int torus_shape(uint64_t n, uint32_t *nu, uint32_t *nv)
{
    if (n < 18u || (n & 1u) != 0u || n > BM_BEM_MAX_PANELS) return 0;
    const uint64_t half = n / 2u;
    uint64_t best = 0u;
    for (uint64_t d = 3u; d * d * 2u <= half; d++) {
        if (half % d == 0u) best = d;
    }
    if (best < 3u || half / best < 3u || half / best > 65535u) return 0;
    *nv = (uint32_t)best;
    *nu = (uint32_t)(half / best);
    return 1;
}

// ---------------------------------------------------------------------------
// Baseline panel rule in float (same tiers as the engine: exact self and
// near integrals, 7-point remainders, 3-point and centroid rules)
// ---------------------------------------------------------------------------

typedef struct bvs_geo {
    uint32_t n;
    const float *v;
    float *cx, *cy, *cz;
    float *nx, *ny, *nz;
    float *area, *near2, *far2;
} bvs_geo;

static void geo_free(bvs_geo *g)
{
    free(g->cx);
    free(g->cy);
    free(g->cz);
    free(g->nx);
    free(g->ny);
    free(g->nz);
    free(g->area);
    free(g->near2);
    free(g->far2);
    memset(g, 0, sizeof *g);
}

static int geo_build(bvs_geo *g, const float *v, uint32_t n)
{
    g->n = n;
    g->v = v;
    float **arr[9] = {&g->cx, &g->cy, &g->cz, &g->nx, &g->ny,
                      &g->nz, &g->area, &g->near2, &g->far2};
    for (int i = 0; i < 9; i++) {
        *arr[i] = (float *)malloc(sizeof(float) * n);
        if (*arr[i] == NULL) return 0;
    }
    for (uint32_t j = 0u; j < n; j++) {
        const float *p = v + (size_t)9u * j;
        const float e1[3] = {p[3] - p[0], p[4] - p[1], p[5] - p[2]};
        const float e2[3] = {p[6] - p[0], p[7] - p[1], p[8] - p[2]};
        const float e3[3] = {p[6] - p[3], p[7] - p[4], p[8] - p[5]};
        const float cr[3] = {e1[1] * e2[2] - e1[2] * e2[1],
                             e1[2] * e2[0] - e1[0] * e2[2],
                             e1[0] * e2[1] - e1[1] * e2[0]};
        const float l = sqrtf(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
        g->cx[j] = (p[0] + p[3] + p[6]) / 3.0f;
        g->cy[j] = (p[1] + p[4] + p[7]) / 3.0f;
        g->cz[j] = (p[2] + p[5] + p[8]) / 3.0f;
        g->nx[j] = cr[0] / l;
        g->ny[j] = cr[1] / l;
        g->nz[j] = cr[2] / l;
        g->area[j] = 0.5f * l;
        float h2 = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2];
        h2 = fmaxf(h2, e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]);
        h2 = fmaxf(h2, e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
        g->near2[j] = BM_BEM_DEFAULT_NEAR_RATIO * BM_BEM_DEFAULT_NEAR_RATIO * h2;
        g->far2[j] = BM_BEM_DEFAULT_FAR_RATIO * BM_BEM_DEFAULT_FAR_RATIO * h2;
    }
    return 1;
}

static const float k_b3[3][3] = {{2.0f / 3.0f, 1.0f / 6.0f, 1.0f / 6.0f},
                                 {1.0f / 6.0f, 2.0f / 3.0f, 1.0f / 6.0f},
                                 {1.0f / 6.0f, 1.0f / 6.0f, 2.0f / 3.0f}};
static const double k_dun_b[7][3] = {
    {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0},
    {0.059715871789770, 0.470142064105115, 0.470142064105115},
    {0.470142064105115, 0.059715871789770, 0.470142064105115},
    {0.470142064105115, 0.470142064105115, 0.059715871789770},
    {0.797426985353087, 0.101286507323456, 0.101286507323456},
    {0.101286507323456, 0.797426985353087, 0.101286507323456},
    {0.101286507323456, 0.101286507323456, 0.797426985353087}};
static const double k_dun_w[7] = {0.225,
                                  0.132394152788506,
                                  0.132394152788506,
                                  0.132394152788506,
                                  0.125939180544827,
                                  0.125939180544827,
                                  0.125939180544827};
static const double k_gl8_x[8] = {
    -0.9602898564975363, -0.7966664774136267, -0.5255324099163290,
    -0.1834346424956498, 0.1834346424956498,  0.5255324099163290,
    0.7966664774136267,  0.9602898564975363};
static const double k_gl8_w[8] = {
    0.1012285362903763, 0.2223810344533745, 0.3137066458778873,
    0.3626837833783620, 0.3626837833783620, 0.3137066458778873,
    0.2223810344533745, 0.1012285362903763};

// Exact int_T 1/r and solid angle in float.
static void lap_exact_f(const float *v, const float *n, const float *x,
                        float *iv, float *om)
{
    float pr[3][3];
    for (int k = 0; k < 3; k++) {
        for (int a = 0; a < 3; a++) pr[k][a] = v[3 * k + a] - x[a];
    }
    const float hh = -(pr[0][0] * n[0] + pr[0][1] * n[1] + pr[0][2] * n[2]);
    const float ah = fabsf(hh);
    float acc = 0.0f;
    for (int e = 0; e < 3; e++) {
        const float *pa = pr[e], *pb = pr[(e + 1) % 3];
        float s[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        const float len = sqrtf(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
        for (int a = 0; a < 3; a++) s[a] /= len;
        const float m[3] = {s[1] * n[2] - s[2] * n[1], s[2] * n[0] - s[0] * n[2],
                            s[0] * n[1] - s[1] * n[0]};
        const float lp = pb[0] * s[0] + pb[1] * s[1] + pb[2] * s[2];
        const float lm = pa[0] * s[0] + pa[1] * s[1] + pa[2] * s[2];
        const float t0 = pa[0] * m[0] + pa[1] * m[1] + pa[2] * m[2];
        const float r02 = t0 * t0 + hh * hh;
        if (r02 < 1e-30f) continue;
        const float r0 = sqrtf(r02);
        const float rp = sqrtf(lp * lp + r02), rm = sqrtf(lm * lm + r02);
        acc += t0 * (asinhf(lp / r0) - asinhf(lm / r0)) -
               ah * (atanf(t0 * lp / (r02 + ah * rp)) -
                     atanf(t0 * lm / (r02 + ah * rm)));
    }
    *iv = acc;
    const float la = sqrtf(pr[0][0] * pr[0][0] + pr[0][1] * pr[0][1] + pr[0][2] * pr[0][2]);
    const float lb = sqrtf(pr[1][0] * pr[1][0] + pr[1][1] * pr[1][1] + pr[1][2] * pr[1][2]);
    const float lc = sqrtf(pr[2][0] * pr[2][0] + pr[2][1] * pr[2][1] + pr[2][2] * pr[2][2]);
    const float bc[3] = {pr[1][1] * pr[2][2] - pr[1][2] * pr[2][1],
                         pr[1][2] * pr[2][0] - pr[1][0] * pr[2][2],
                         pr[1][0] * pr[2][1] - pr[1][1] * pr[2][0]};
    const float num = pr[0][0] * bc[0] + pr[0][1] * bc[1] + pr[0][2] * bc[2];
    const float d01 = pr[0][0] * pr[1][0] + pr[0][1] * pr[1][1] + pr[0][2] * pr[1][2];
    const float d02 = pr[0][0] * pr[2][0] + pr[0][1] * pr[2][1] + pr[0][2] * pr[2][2];
    const float d12 = pr[1][0] * pr[2][0] + pr[1][1] * pr[2][1] + pr[1][2] * pr[2][2];
    *om = 2.0f * atan2f(num, la * lb * lc + d01 * lc + d02 * lb + d12 * la);
}

// S and D entries {re, im} of panel j at x (1/(4 pi) included). k = 0 for
// Laplace. self marks x as panel j's own centroid.
static void pair_f(const bvs_geo *g, uint32_t j, const float *x, int self,
                   float k, float *s, float *d)
{
    const float q4 = (float)(1.0 / (4.0 * BVS_PI));
    const float *v = g->v + (size_t)9u * j;
    const float n[3] = {g->nx[j], g->ny[j], g->nz[j]};
    const float rx = x[0] - g->cx[j], ry = x[1] - g->cy[j], rz = x[2] - g->cz[j];
    const float d2 = rx * rx + ry * ry + rz * rz;
    if (self || d2 < g->near2[j]) {
        float iv, om;
        lap_exact_f(v, n, x, &iv, &om);
        float sr = iv, si = 0.0f, dr = self ? 0.0f : -om, di = 0.0f;
        if (k > 0.0f && self) {
            for (int e = 0; e < 3; e++) {
                float pa[3], pb[3];
                for (int a = 0; a < 3; a++) {
                    pa[a] = v[3 * e + a] - x[a];
                    pb[a] = v[3 * ((e + 1) % 3) + a] - x[a];
                }
                float sv[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
                const float len = sqrtf(sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2]);
                for (int a = 0; a < 3; a++) sv[a] /= len;
                const float m[3] = {sv[1] * n[2] - sv[2] * n[1],
                                    sv[2] * n[0] - sv[0] * n[2],
                                    sv[0] * n[1] - sv[1] * n[0]};
                const float lp = pb[0] * sv[0] + pb[1] * sv[1] + pb[2] * sv[2];
                const float lm = pa[0] * sv[0] + pa[1] * sv[1] + pa[2] * sv[2];
                const float t0 = pa[0] * m[0] + pa[1] * m[1] + pa[2] * m[2];
                const float fp = atan2f(lp, t0), fm = atan2f(lm, t0);
                const float half = 0.5f * (fp - fm), mid = 0.5f * (fp + fm);
                for (int q = 0; q < 8; q++) {
                    const float rho = t0 / cosf(mid + half * (float)k_gl8_x[q]);
                    const float w = half * (float)k_gl8_w[q];
                    float sn, cs;
                    __sincosf(k * rho, &sn, &cs);
                    // ((exp(i k rho) - 1) / (i k)) - rho
                    sr += w * (sn / k - rho);
                    si += w * ((1.0f - cs) / k);
                }
            }
        } else if (k > 0.0f) {
            for (int q = 0; q < 7; q++) {
                float rq[3];
                for (int a = 0; a < 3; a++) {
                    rq[a] = x[a] - ((float)k_dun_b[q][0] * v[a] +
                                    (float)k_dun_b[q][1] * v[3 + a] +
                                    (float)k_dun_b[q][2] * v[6 + a]);
                }
                const float r = sqrtf(rq[0] * rq[0] + rq[1] * rq[1] + rq[2] * rq[2]);
                if (r == 0.0f) continue;
                float sn, cs;
                __sincosf(k * r, &sn, &cs);
                const float w = g->area[j] * (float)k_dun_w[q];
                sr += w * (cs - 1.0f) / r;
                si += w * sn / r;
                const float c = w * (rq[0] * n[0] + rq[1] * n[1] + rq[2] * n[2]) /
                                (r * r * r);
                // e (1 - i k r) - 1
                dr += c * (cs + k * r * sn - 1.0f);
                di += c * (sn - k * r * cs);
            }
        }
        s[0] = sr * q4;
        s[1] = si * q4;
        d[0] = dr * q4;
        d[1] = di * q4;
        return;
    }
    const int nq = d2 < g->far2[j] ? 3 : 1;
    const float w = g->area[j] / (float)nq;
    float sr = 0.0f, si = 0.0f, dr = 0.0f, di = 0.0f;
    for (int q = 0; q < nq; q++) {
        float r3[3];
        if (nq == 3) {
            for (int a = 0; a < 3; a++) {
                r3[a] = x[a] - (k_b3[q][0] * v[a] + k_b3[q][1] * v[3 + a] +
                                k_b3[q][2] * v[6 + a]);
            }
        } else {
            r3[0] = rx;
            r3[1] = ry;
            r3[2] = rz;
        }
        const float r = sqrtf(r3[0] * r3[0] + r3[1] * r3[1] + r3[2] * r3[2]);
        const float rn = r3[0] * n[0] + r3[1] * n[1] + r3[2] * n[2];
        float sn = 0.0f, cs = 1.0f;
        if (k > 0.0f) __sincosf(k * r, &sn, &cs);
        const float ir = 1.0f / r, c = w * rn * ir * ir * ir;
        sr += w * cs * ir;
        si += w * sn * ir;
        dr += c * (cs + k * r * sn);
        di += c * (sn - k * r * cs);
    }
    s[0] = sr * q4;
    s[1] = si * q4;
    d[0] = dr * q4;
    d[1] = di * q4;
}

// ---------------------------------------------------------------------------
// Pure-double reference of the same rule for spot checks of sampled rows
// ---------------------------------------------------------------------------

static void lap_exact_d(const double v[3][3], const double *n, const double *x,
                        double *iv, double *om)
{
    double pr[3][3];
    for (int k = 0; k < 3; k++) {
        for (int a = 0; a < 3; a++) pr[k][a] = v[k][a] - x[a];
    }
    const double hh = -(pr[0][0] * n[0] + pr[0][1] * n[1] + pr[0][2] * n[2]);
    const double ah = fabs(hh);
    double acc = 0.0;
    for (int e = 0; e < 3; e++) {
        const double *pa = pr[e], *pb = pr[(e + 1) % 3];
        double s[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        const double len = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
        for (int a = 0; a < 3; a++) s[a] /= len;
        const double m[3] = {s[1] * n[2] - s[2] * n[1], s[2] * n[0] - s[0] * n[2],
                             s[0] * n[1] - s[1] * n[0]};
        const double lp = pb[0] * s[0] + pb[1] * s[1] + pb[2] * s[2];
        const double lm = pa[0] * s[0] + pa[1] * s[1] + pa[2] * s[2];
        const double t0 = pa[0] * m[0] + pa[1] * m[1] + pa[2] * m[2];
        const double r02 = t0 * t0 + hh * hh;
        if (r02 < 1e-300) continue;
        const double r0 = sqrt(r02);
        const double rp = sqrt(lp * lp + r02), rm = sqrt(lm * lm + r02);
        acc += t0 * (asinh(lp / r0) - asinh(lm / r0)) -
               ah * (atan(t0 * lp / (r02 + ah * rp)) -
                     atan(t0 * lm / (r02 + ah * rm)));
    }
    *iv = acc;
    double l[3], dd[3];
    for (int k = 0; k < 3; k++) {
        l[k] = sqrt(pr[k][0] * pr[k][0] + pr[k][1] * pr[k][1] + pr[k][2] * pr[k][2]);
    }
    const double bc[3] = {pr[1][1] * pr[2][2] - pr[1][2] * pr[2][1],
                          pr[1][2] * pr[2][0] - pr[1][0] * pr[2][2],
                          pr[1][0] * pr[2][1] - pr[1][1] * pr[2][0]};
    const double num = pr[0][0] * bc[0] + pr[0][1] * bc[1] + pr[0][2] * bc[2];
    dd[0] = pr[0][0] * pr[1][0] + pr[0][1] * pr[1][1] + pr[0][2] * pr[1][2];
    dd[1] = pr[0][0] * pr[2][0] + pr[0][1] * pr[2][1] + pr[0][2] * pr[2][2];
    dd[2] = pr[1][0] * pr[2][0] + pr[1][1] * pr[2][1] + pr[1][2] * pr[2][2];
    *om = 2.0 * atan2(num, l[0] * l[1] * l[2] + dd[0] * l[2] + dd[1] * l[1] +
                               dd[2] * l[0]);
}

static void pair_d(const float *vf, const double *x, int self, double k,
                   double *s, double *d)
{
    const double q4 = 1.0 / (4.0 * BVS_PI);
    double v[3][3], c[3], n[3];
    for (int i = 0; i < 3; i++) {
        for (int a = 0; a < 3; a++) v[i][a] = vf[3 * i + a];
    }
    double e1[3], e2[3], e3[3];
    for (int a = 0; a < 3; a++) {
        e1[a] = v[1][a] - v[0][a];
        e2[a] = v[2][a] - v[0][a];
        e3[a] = v[2][a] - v[1][a];
        c[a] = (v[0][a] + v[1][a] + v[2][a]) / 3.0;
    }
    const double cr[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                          e1[0] * e2[1] - e1[1] * e2[0]};
    const double l = sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    const double area = 0.5 * l;
    for (int a = 0; a < 3; a++) n[a] = cr[a] / l;
    double h2 = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2];
    h2 = fmax(h2, e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]);
    h2 = fmax(h2, e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
    const double rr[3] = {x[0] - c[0], x[1] - c[1], x[2] - c[2]};
    const double d2 = rr[0] * rr[0] + rr[1] * rr[1] + rr[2] * rr[2];
    const double nr = BM_BEM_DEFAULT_NEAR_RATIO, fr = BM_BEM_DEFAULT_FAR_RATIO;
    if (self || d2 < nr * nr * h2) {
        double iv, om;
        lap_exact_d(v, n, x, &iv, &om);
        double sr = iv, si = 0.0, dr = self ? 0.0 : -om, di = 0.0;
        if (k > 0.0 && self) {
            for (int e = 0; e < 3; e++) {
                double pa[3], pb[3];
                for (int a = 0; a < 3; a++) {
                    pa[a] = v[e][a] - x[a];
                    pb[a] = v[(e + 1) % 3][a] - x[a];
                }
                double sv[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
                const double len = sqrt(sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2]);
                for (int a = 0; a < 3; a++) sv[a] /= len;
                const double m[3] = {sv[1] * n[2] - sv[2] * n[1],
                                     sv[2] * n[0] - sv[0] * n[2],
                                     sv[0] * n[1] - sv[1] * n[0]};
                const double lp = pb[0] * sv[0] + pb[1] * sv[1] + pb[2] * sv[2];
                const double lm = pa[0] * sv[0] + pa[1] * sv[1] + pa[2] * sv[2];
                const double t0 = pa[0] * m[0] + pa[1] * m[1] + pa[2] * m[2];
                const double fp = atan2(lp, t0), fm = atan2(lm, t0);
                const double half = 0.5 * (fp - fm), mid = 0.5 * (fp + fm);
                for (int q = 0; q < 8; q++) {
                    const double rho = t0 / cos(mid + half * k_gl8_x[q]);
                    const double w = half * k_gl8_w[q];
                    sr += w * (sin(k * rho) / k - rho);
                    si += w * ((1.0 - cos(k * rho)) / k);
                }
            }
        } else if (k > 0.0) {
            for (int q = 0; q < 7; q++) {
                double rq[3];
                for (int a = 0; a < 3; a++) {
                    rq[a] = x[a] - (k_dun_b[q][0] * v[0][a] + k_dun_b[q][1] * v[1][a] +
                                    k_dun_b[q][2] * v[2][a]);
                }
                const double r = sqrt(rq[0] * rq[0] + rq[1] * rq[1] + rq[2] * rq[2]);
                if (r == 0.0) continue;
                const double sn = sin(k * r), cs = cos(k * r);
                const double w = area * k_dun_w[q];
                sr += w * (cs - 1.0) / r;
                si += w * sn / r;
                const double cc = w * (rq[0] * n[0] + rq[1] * n[1] + rq[2] * n[2]) /
                                  (r * r * r);
                dr += cc * (cs + k * r * sn - 1.0);
                di += cc * (sn - k * r * cs);
            }
        }
        s[0] = sr * q4;
        s[1] = si * q4;
        d[0] = dr * q4;
        d[1] = di * q4;
        return;
    }
    const int nq = d2 < fr * fr * h2 ? 3 : 1;
    const double w = area / nq;
    double sr = 0.0, si = 0.0, dr = 0.0, di = 0.0;
    for (int q = 0; q < nq; q++) {
        double r3[3];
        for (int a = 0; a < 3; a++) {
            r3[a] = nq == 3 ? x[a] - (k_b3[q][0] * v[0][a] + k_b3[q][1] * v[1][a] +
                                      k_b3[q][2] * v[2][a])
                            : rr[a];
        }
        const double r = sqrt(r3[0] * r3[0] + r3[1] * r3[1] + r3[2] * r3[2]);
        const double rn = r3[0] * n[0] + r3[1] * n[1] + r3[2] * n[2];
        const double sn = k > 0.0 ? sin(k * r) : 0.0, cs = k > 0.0 ? cos(k * r) : 1.0;
        const double cc = w * rn / (r * r * r);
        sr += w * cs / r;
        si += w * sn / r;
        dr += cc * (cs + k * r * sn);
        di += cc * (sn - k * r * cs);
    }
    s[0] = sr * q4;
    s[1] = si * q4;
    d[0] = dr * q4;
    d[1] = di * q4;
}

// ---------------------------------------------------------------------------
// Benchmark state
// ---------------------------------------------------------------------------

typedef struct bvs_state {
    bvs_kind kind;
    bvs_cand base;
    uint32_t n, m, iters, e;
    int helm;
    float k;
    float alpha[2], beta[2], gamma[2];
    float *panels;
    bvs_geo geo;
    float *targets;
    float *x;
    bm_gpu_bem *ctx;
    bm_bem_assemble_params ap;
    bm_bem_matvec_params mp;
    bm_bem_fmm_params fp;
    bm_bem_solve_params sp;
    bm_bem_eval_params ep;

    id<MTLBuffer> o_pan, o_x, o_y, o_s, o_d, o_tg;

    float *b_s, *b_d, *b_y;
    float *scratch;
    float *amat;
    float *lu;
    __LAPACK_int *ipiv;
    float *gm_v, *gm_w, *gm_z, *gm_r, *gm_dinv;
    uint32_t base_iters;

    int has_mpsg;
    uint32_t tile, tiles;
    MPSGraph *mg;
    MPSGraphTensor *mg_tg, *mg_src, *mg_out;
    MPSGraphExecutionDescriptor *mg_ed1, *mg_ed0;
    MPSGraphExecutable *mg_ex1, *mg_ex0;
    id<MTLBuffer> mg_src_buf;
    NSMutableArray<id<MTLBuffer>> *mg_tg_bufs;
    NSMutableArray<id<MTLBuffer>> *mg_out_bufs;
    NSMutableArray<NSDictionary *> *mg_feeds;
    NSMutableArray<NSDictionary *> *mg_results;
    NSMutableArray<NSArray<MPSGraphTensorData *> *> *mg_ex_in;
    NSMutableArray<NSArray<MPSGraphTensorData *> *> *mg_ex_out;
} bvs_state;

static void bvs_release(void *vstate)
{
    bvs_state *st = (bvs_state *)vstate;
    if (st == NULL) return;
    if (st->ctx != NULL) bm_gpu_bem_free(st->ctx);
    free(st->panels);
    geo_free(&st->geo);
    free(st->targets);
    free(st->x);
    free(st->b_s);
    free(st->b_d);
    free(st->b_y);
    free(st->scratch);
    free(st->amat);
    free(st->lu);
    free(st->ipiv);
    free(st->gm_v);
    free(st->gm_w);
    free(st->gm_z);
    free(st->gm_r);
    free(st->gm_dinv);
    st->o_pan = nil;
    st->o_x = nil;
    st->o_y = nil;
    st->o_s = nil;
    st->o_d = nil;
    st->o_tg = nil;
    st->mg = nil;
    st->mg_tg = nil;
    st->mg_src = nil;
    st->mg_out = nil;
    st->mg_ed1 = nil;
    st->mg_ed0 = nil;
    st->mg_ex1 = nil;
    st->mg_ex0 = nil;
    st->mg_src_buf = nil;
    st->mg_tg_bufs = nil;
    st->mg_out_bufs = nil;
    st->mg_feeds = nil;
    st->mg_results = nil;
    st->mg_ex_in = nil;
    st->mg_ex_out = nil;
    free(st);
}

static inline uint32_t row_count(const bvs_state *st)
{
    return st->kind == BK_EVAL ? st->m : st->n;
}

// ---------------------------------------------------------------------------
// Zero-malloc 10-core GCD and vForce baselines
// ---------------------------------------------------------------------------

static inline void cmac(double *ar, double *ai, const float *coef_s,
                        const float *coef_d, const float *s, const float *d,
                        float wr, float wi)
{
    const float cr = (coef_s[0] * s[0] - coef_s[1] * s[1]) +
                     (coef_d[0] * d[0] - coef_d[1] * d[1]);
    const float ci = (coef_s[0] * s[1] + coef_s[1] * s[0]) +
                     (coef_d[0] * d[1] + coef_d[1] * d[0]);
    *ar += (double)(cr * wr - ci * wi);
    *ai += (double)(cr * wi + ci * wr);
}

// sum_j (beta S_j(x) + gamma D_j(x)) w_j with the scalar rule per pair.
static void row_gcd(const bvs_state *st, const float *x, int64_t self,
                    const float *w, double *ar, double *ai)
{
    const bvs_geo *g = &st->geo;
    double sr = 0.0, si = 0.0;
    for (uint32_t j = 0u; j < g->n; j++) {
        float s[2], d[2];
        pair_f(g, j, x, (int64_t)j == self, st->k, s, d);
        const float wr = st->helm ? w[2u * j] : w[j];
        const float wi = st->helm ? w[2u * j + 1u] : 0.0f;
        cmac(&sr, &si, st->beta, st->gamma, s, d, wr, wi);
    }
    *ar = sr;
    *ai = si;
}

// Same sum with the centroid tier vectorized through vForce.
static void row_vforce(const bvs_state *st, const float *x, int64_t self,
                       const float *w, float *scr, double *ar, double *ai)
{
    const bvs_geo *g = &st->geo;
    const uint32_t n = g->n;
    float *r2 = scr, *ir = scr + n, *kr = scr + 2u * n, *sn = scr + 3u * n,
          *cs = scr + 4u * n;
    for (uint32_t j = 0u; j < n; j++) {
        const float dx = x[0] - g->cx[j], dy = x[1] - g->cy[j],
                    dz = x[2] - g->cz[j];
        r2[j] = dx * dx + dy * dy + dz * dz;
    }
    const int nn = (int)n;
    vvrsqrtf(ir, r2, &nn);
    if (st->helm) {
        for (uint32_t j = 0u; j < n; j++) kr[j] = st->k * r2[j] * ir[j];
        vvsincosf(sn, cs, kr, &nn);
    }
    const float q4 = (float)(1.0 / (4.0 * BVS_PI));
    double sr = 0.0, si = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        float s[2], d[2];
        if ((int64_t)j != self && r2[j] >= g->far2[j]) {
            const float dx = x[0] - g->cx[j], dy = x[1] - g->cy[j],
                        dz = x[2] - g->cz[j];
            const float rn = dx * g->nx[j] + dy * g->ny[j] + dz * g->nz[j];
            const float a = g->area[j] * q4, ij = ir[j];
            const float c = st->helm ? cs[j] : 1.0f, sv = st->helm ? sn[j] : 0.0f;
            const float krr = st->helm ? kr[j] : 0.0f;
            const float q = a * rn * ij * ij * ij;
            s[0] = a * c * ij;
            s[1] = a * sv * ij;
            d[0] = q * (c + krr * sv);
            d[1] = q * (sv - krr * c);
        } else {
            pair_f(g, j, x, (int64_t)j == self, st->k, s, d);
        }
        const float wr = st->helm ? w[2u * j] : w[j];
        const float wi = st->helm ? w[2u * j + 1u] : 0.0f;
        cmac(&sr, &si, st->beta, st->gamma, s, d, wr, wi);
    }
    *ar = sr;
    *ai = si;
}

static void target_of(const bvs_state *st, uint32_t i, float *x, int64_t *self)
{
    if (st->kind == BK_EVAL) {
        memcpy(x, st->targets + 3u * (size_t)i, 12u);
        *self = -1;
    } else {
        x[0] = st->geo.cx[i];
        x[1] = st->geo.cy[i];
        x[2] = st->geo.cz[i];
        *self = (int64_t)i;
    }
}

static void base_rows(bvs_state *st, int vf)
{
    const uint32_t rows = row_count(st), n = st->n;
    const int asm_kind = st->kind == BK_ASM;
    dispatch_apply(BVS_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t t) {
        const uint32_t lo = (uint32_t)((uint64_t)rows * t / BVS_THREADS);
        const uint32_t hi = (uint32_t)((uint64_t)rows * (t + 1u) / BVS_THREADS);
        float *scr = st->scratch + (size_t)t * 5u * n;
        for (uint32_t i = lo; i < hi; i++) {
            float x[3];
            int64_t self;
            target_of(st, i, x, &self);
            if (asm_kind) {
                float *srow = st->b_s + (size_t)i * n * 2u;
                float *drow = st->b_d + (size_t)i * n * 2u;
                if (!vf) {
                    for (uint32_t j = 0u; j < n; j++) {
                        pair_f(&st->geo, j, x, j == i, st->k, srow + 2u * j,
                               drow + 2u * j);
                    }
                    continue;
                }
                const bvs_geo *g = &st->geo;
                float *r2 = scr, *ir = scr + n, *kr = scr + 2u * n,
                      *sn = scr + 3u * n, *cs = scr + 4u * n;
                for (uint32_t j = 0u; j < n; j++) {
                    const float dx = x[0] - g->cx[j], dy = x[1] - g->cy[j],
                                dz = x[2] - g->cz[j];
                    r2[j] = dx * dx + dy * dy + dz * dz;
                }
                const int nn = (int)n;
                vvrsqrtf(ir, r2, &nn);
                for (uint32_t j = 0u; j < n; j++) kr[j] = st->k * r2[j] * ir[j];
                vvsincosf(sn, cs, kr, &nn);
                const float q4 = (float)(1.0 / (4.0 * BVS_PI));
                for (uint32_t j = 0u; j < n; j++) {
                    if (j != i && r2[j] >= g->far2[j]) {
                        const float dx = x[0] - g->cx[j], dy = x[1] - g->cy[j],
                                    dz = x[2] - g->cz[j];
                        const float rn = dx * g->nx[j] + dy * g->ny[j] + dz * g->nz[j];
                        const float a = g->area[j] * q4, ij = ir[j];
                        const float q = a * rn * ij * ij * ij;
                        srow[2u * j] = a * cs[j] * ij;
                        srow[2u * j + 1u] = a * sn[j] * ij;
                        drow[2u * j] = q * (cs[j] + kr[j] * sn[j]);
                        drow[2u * j + 1u] = q * (sn[j] - kr[j] * cs[j]);
                    } else {
                        pair_f(g, j, x, j == i, st->k, srow + 2u * j, drow + 2u * j);
                    }
                }
                continue;
            }
            double ar, ai;
            if (vf) {
                row_vforce(st, x, self, st->x, scr, &ar, &ai);
            } else {
                row_gcd(st, x, self, st->x, &ar, &ai);
            }
            if (st->kind != BK_EVAL) {
                const float xr = st->helm ? st->x[2u * i] : st->x[i];
                const float xi = st->helm ? st->x[2u * i + 1u] : 0.0f;
                ar += (double)(st->alpha[0] * xr - st->alpha[1] * xi);
                ai += (double)(st->alpha[0] * xi + st->alpha[1] * xr);
            }
            if (st->helm) {
                st->b_y[2u * i] = (float)ar;
                st->b_y[2u * i + 1u] = (float)ai;
            } else {
                st->b_y[i] = (float)ar;
            }
        }
    });
}

// Column-major operator (rows x n): alpha I + beta S + gamma D, or the
// evaluation kernel beta S + gamma D at the targets.
static void build_matrix(bvs_state *st)
{
    const uint32_t rows = row_count(st), n = st->n, e = st->e;
    float *a = st->amat;
    dispatch_apply(BVS_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t t) {
        const uint32_t lo = (uint32_t)((uint64_t)rows * t / BVS_THREADS);
        const uint32_t hi = (uint32_t)((uint64_t)rows * (t + 1u) / BVS_THREADS);
        for (uint32_t i = lo; i < hi; i++) {
            float x[3];
            int64_t self;
            target_of(st, i, x, &self);
            for (uint32_t j = 0u; j < n; j++) {
                float s[2], d[2];
                pair_f(&st->geo, j, x, (int64_t)j == self, st->k, s, d);
                float cr = (st->beta[0] * s[0] - st->beta[1] * s[1]) +
                           (st->gamma[0] * d[0] - st->gamma[1] * d[1]);
                float ci = (st->beta[0] * s[1] + st->beta[1] * s[0]) +
                           (st->gamma[0] * d[1] + st->gamma[1] * d[0]);
                if ((int64_t)j == self) {
                    cr += st->alpha[0];
                    ci += st->alpha[1];
                }
                const size_t idx = (size_t)j * rows + i;
                if (e == 2u) {
                    a[2u * idx] = cr;
                    a[2u * idx + 1u] = ci;
                } else {
                    a[idx] = cr;
                }
            }
        }
    });
}

static void base_gemv(bvs_state *st, const float *xin, float *yout)
{
    const __LAPACK_int rows = (__LAPACK_int)row_count(st), n = (__LAPACK_int)st->n;
    if (st->e == 1u) {
        cblas_sgemv(CblasColMajor, CblasNoTrans, rows, n, 1.0f, st->amat, rows,
                    xin, 1, 0.0f, yout, 1);
        return;
    }
    const float one[2] = {1.0f, 0.0f}, zero[2] = {0.0f, 0.0f};
    cblas_cgemv(CblasColMajor, CblasNoTrans, rows, n,
                (const __LAPACK_float_complex *)one,
                (const __LAPACK_float_complex *)st->amat, rows,
                (const __LAPACK_float_complex *)xin, 1,
                (const __LAPACK_float_complex *)zero,
                (__LAPACK_float_complex *)yout, 1);
}

static bm_status base_lapack(bvs_state *st)
{
    const __LAPACK_int n = (__LAPACK_int)st->n, one = 1;
    memcpy(st->lu, st->amat, (size_t)st->n * st->n * 8u);
    memcpy(st->b_y, st->x, (size_t)st->n * 8u);
    __LAPACK_int info = 0;
    cgesv_(&n, &one, (__LAPACK_float_complex *)st->lu, &n, st->ipiv,
           (__LAPACK_float_complex *)st->b_y, &n, &info);
    return info == 0 ? BM_OK : BM_ERR_RANGE;
}

static double cnorm(const float *v, uint32_t n)
{
    return (double)cblas_scnrm2((__LAPACK_int)n, (const __LAPACK_float_complex *)v, 1);
}

// Restarted GMRES(30) on the assembled operator through cblas_cgemv, with
// the same diagonal right preconditioner as ours.
static bm_status base_gmres(bvs_state *st)
{
    const uint32_t n = st->n, m = BVS_RESTART < st->iters ? BVS_RESTART : st->iters;
    const __LAPACK_int ln = (__LAPACK_int)n;
    const float one[2] = {1.0f, 0.0f}, zero[2] = {0.0f, 0.0f}, mone[2] = {-1.0f, 0.0f};
    float *v = st->gm_v, *w = st->gm_w, *z = st->gm_z, *r = st->gm_r;
    float *xo = st->b_y;
    const double bn = cnorm(st->x, n);
    const double tol = (double)st->sp.rtol * bn;
    double h[33][32][2], g[33][2], cs[32][2], sn[32][2], y[32][2];
    float hv[2 * 33];
    memset(xo, 0, (size_t)n * 8u);
    memcpy(r, st->x, (size_t)n * 8u);
    double rn = bn;
    uint32_t it = 0u;
    while (it < st->iters && rn > tol) {
        for (uint32_t i = 0u; i < 2u * n; i++) v[i] = (float)(r[i] / rn);
        memset(g, 0, sizeof g);
        g[0][0] = rn;
        uint32_t kk = 0u;
        for (; kk < m && it < st->iters; kk++) {
            const float *vk = v + (size_t)kk * 2u * n;
            for (uint32_t i = 0u; i < n; i++) {
                const float dr = st->gm_dinv[2u * i], di = st->gm_dinv[2u * i + 1u];
                z[2u * i] = vk[2u * i] * dr - vk[2u * i + 1u] * di;
                z[2u * i + 1u] = vk[2u * i] * di + vk[2u * i + 1u] * dr;
            }
            base_gemv(st, z, w);
            for (uint32_t l = 0u; l <= kk; l++) h[l][kk][0] = h[l][kk][1] = 0.0;
            for (int pass = 0; pass < 2; pass++) {
                cblas_cgemv(CblasColMajor, CblasConjTrans, ln, (__LAPACK_int)(kk + 1u),
                            (const __LAPACK_float_complex *)one,
                            (const __LAPACK_float_complex *)v, ln,
                            (const __LAPACK_float_complex *)w, 1,
                            (const __LAPACK_float_complex *)zero,
                            (__LAPACK_float_complex *)hv, 1);
                cblas_cgemv(CblasColMajor, CblasNoTrans, ln, (__LAPACK_int)(kk + 1u),
                            (const __LAPACK_float_complex *)mone,
                            (const __LAPACK_float_complex *)v, ln,
                            (const __LAPACK_float_complex *)hv, 1,
                            (const __LAPACK_float_complex *)one,
                            (__LAPACK_float_complex *)w, 1);
                for (uint32_t l = 0u; l <= kk; l++) {
                    h[l][kk][0] += hv[2u * l];
                    h[l][kk][1] += hv[2u * l + 1u];
                }
            }
            const double wn = cnorm(w, n);
            h[kk + 1u][kk][0] = wn;
            h[kk + 1u][kk][1] = 0.0;
            float *vn = v + (size_t)(kk + 1u) * 2u * n;
            const float inv = wn > 0.0 ? (float)(1.0 / wn) : 0.0f;
            for (uint32_t i = 0u; i < 2u * n; i++) vn[i] = w[i] * inv;
            for (uint32_t l = 0u; l < kk; l++) {
                const double ar = h[l][kk][0], ai = h[l][kk][1];
                const double br = h[l + 1u][kk][0], bi = h[l + 1u][kk][1];
                // [c* s*; -s c] applied to (a, b)
                h[l][kk][0] = cs[l][0] * ar + cs[l][1] * ai + sn[l][0] * br + sn[l][1] * bi;
                h[l][kk][1] = cs[l][0] * ai - cs[l][1] * ar + sn[l][0] * bi - sn[l][1] * br;
                h[l + 1u][kk][0] = -(sn[l][0] * ar - sn[l][1] * ai) + cs[l][0] * br - cs[l][1] * bi;
                h[l + 1u][kk][1] = -(sn[l][0] * ai + sn[l][1] * ar) + cs[l][0] * bi + cs[l][1] * br;
            }
            const double ar = h[kk][kk][0], ai = h[kk][kk][1];
            const double br = h[kk + 1u][kk][0], bi = h[kk + 1u][kk][1];
            const double rr = sqrt(ar * ar + ai * ai + br * br + bi * bi);
            cs[kk][0] = ar / rr;
            cs[kk][1] = ai / rr;
            sn[kk][0] = br / rr;
            sn[kk][1] = bi / rr;
            h[kk][kk][0] = rr;
            h[kk][kk][1] = 0.0;
            h[kk + 1u][kk][0] = h[kk + 1u][kk][1] = 0.0;
            const double gr = g[kk][0], gi = g[kk][1];
            g[kk + 1u][0] = -(sn[kk][0] * gr - sn[kk][1] * gi);
            g[kk + 1u][1] = -(sn[kk][0] * gi + sn[kk][1] * gr);
            g[kk][0] = cs[kk][0] * gr + cs[kk][1] * gi;
            g[kk][1] = cs[kk][0] * gi - cs[kk][1] * gr;
            it++;
            if (hypot(g[kk + 1u][0], g[kk + 1u][1]) <= tol || wn == 0.0) {
                kk++;
                break;
            }
        }
        for (int l = (int)kk - 1; l >= 0; l--) {
            double accr = g[l][0], acci = g[l][1];
            for (uint32_t c = (uint32_t)l + 1u; c < kk; c++) {
                accr -= h[l][c][0] * y[c][0] - h[l][c][1] * y[c][1];
                acci -= h[l][c][0] * y[c][1] + h[l][c][1] * y[c][0];
            }
            const double dr = h[l][l][0];
            y[l][0] = accr / dr;
            y[l][1] = acci / dr;
        }
        for (uint32_t l = 0u; l < kk; l++) {
            hv[2u * l] = (float)y[l][0];
            hv[2u * l + 1u] = (float)y[l][1];
        }
        cblas_cgemv(CblasColMajor, CblasNoTrans, ln, (__LAPACK_int)kk,
                    (const __LAPACK_float_complex *)one,
                    (const __LAPACK_float_complex *)v, ln,
                    (const __LAPACK_float_complex *)hv, 1,
                    (const __LAPACK_float_complex *)zero,
                    (__LAPACK_float_complex *)z, 1);
        for (uint32_t i = 0u; i < n; i++) {
            const float dr = st->gm_dinv[2u * i], di = st->gm_dinv[2u * i + 1u];
            xo[2u * i] += z[2u * i] * dr - z[2u * i + 1u] * di;
            xo[2u * i + 1u] += z[2u * i] * di + z[2u * i + 1u] * dr;
        }
        base_gemv(st, xo, w);
        for (uint32_t i = 0u; i < 2u * n; i++) r[i] = st->x[i] - w[i];
        rn = cnorm(r, n);
    }
    st->base_iters = it;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph far-field evaluator: tiles of targets against all panels
// ---------------------------------------------------------------------------

static int build_mpsg_eval(bvs_state *st)
{
    const uint32_t n = st->n, m = st->m;
    uint32_t tile = BVS_MPSG_TILE_ELEMS / n;
    if (tile < 16u) tile = 16u;
    if (tile > m) tile = m;
    const uint32_t tiles = (m + tile - 1u) / tile;
    if (tiles > BVS_MPSG_MAX_TILES) return 0;
    st->tile = tile;
    st->tiles = tiles;
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *tg = [g placeholderWithShape:@[ @(tile), @3 ]
                                        dataType:MPSDataTypeFloat32
                                            name:nil];
    MPSGraphTensor *src = [g placeholderWithShape:@[ @8, @(n) ]
                                         dataType:MPSDataTypeFloat32
                                             name:nil];
    MPSGraphTensor *t3[3], *s8[8];
    for (int a = 0; a < 3; a++) {
        t3[a] = [g sliceTensor:tg dimension:1 start:a length:1 name:nil];
    }
    for (int a = 0; a < 8; a++) {
        s8[a] = [g sliceTensor:src dimension:0 start:a length:1 name:nil];
    }
    MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:t3[0] secondaryTensor:s8[0] name:nil];
    MPSGraphTensor *dy = [g subtractionWithPrimaryTensor:t3[1] secondaryTensor:s8[1] name:nil];
    MPSGraphTensor *dz = [g subtractionWithPrimaryTensor:t3[2] secondaryTensor:s8[2] name:nil];
    MPSGraphTensor *r2 = [g additionWithPrimaryTensor:
                                [g additionWithPrimaryTensor:[g squareWithTensor:dx name:nil]
                                             secondaryTensor:[g squareWithTensor:dy name:nil]
                                                        name:nil]
                                      secondaryTensor:[g squareWithTensor:dz name:nil]
                                                 name:nil];
    MPSGraphTensor *ir = [g reciprocalSquareRootWithTensor:r2 name:nil];
    MPSGraphTensor *kr = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:r2
                                                                               secondaryTensor:ir
                                                                                          name:nil]
                                            secondaryTensor:[g constantWithScalar:st->k
                                                                         dataType:MPSDataTypeFloat32]
                                                       name:nil];
    MPSGraphTensor *c = [g cosWithTensor:kr name:nil];
    MPSGraphTensor *s = [g sinWithTensor:kr name:nil];
    MPSGraphTensor *rn = [g additionWithPrimaryTensor:
                                [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:s8[3] name:nil]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:dy secondaryTensor:s8[4] name:nil]
                                                        name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:dz secondaryTensor:s8[5] name:nil]
                                                 name:nil];
    MPSGraphTensor *ir3 = [g multiplicationWithPrimaryTensor:[g squareWithTensor:ir name:nil]
                                             secondaryTensor:ir
                                                        name:nil];
    MPSGraphTensor *q = [g multiplicationWithPrimaryTensor:rn secondaryTensor:ir3 name:nil];
    MPSGraphTensor *(^cst)(float) = ^(float v) {
        return [g constantWithScalar:v dataType:MPSDataTypeFloat32];
    };
    MPSGraphTensor *(^mul)(MPSGraphTensor *, MPSGraphTensor *) =
        ^(MPSGraphTensor *a, MPSGraphTensor *b) {
            return [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
        };
    MPSGraphTensor *(^add)(MPSGraphTensor *, MPSGraphTensor *) =
        ^(MPSGraphTensor *a, MPSGraphTensor *b) {
            return [g additionWithPrimaryTensor:a secondaryTensor:b name:nil];
        };
    MPSGraphTensor *(^sub)(MPSGraphTensor *, MPSGraphTensor *) =
        ^(MPSGraphTensor *a, MPSGraphTensor *b) {
            return [g subtractionWithPrimaryTensor:a secondaryTensor:b name:nil];
        };
    // a = beta / r + gamma (1 - i k r) (R.n) / r^3
    MPSGraphTensor *krq = mul(kr, q);
    MPSGraphTensor *a_r = add(add(mul(cst(st->beta[0]), ir), mul(cst(st->gamma[0]), q)),
                              mul(cst(st->gamma[1]), krq));
    MPSGraphTensor *a_i = sub(add(mul(cst(st->beta[1]), ir), mul(cst(st->gamma[1]), q)),
                              mul(cst(st->gamma[0]), krq));
    MPSGraphTensor *p_r = sub(mul(c, a_r), mul(s, a_i));
    MPSGraphTensor *p_i = add(mul(s, a_r), mul(c, a_i));
    MPSGraphTensor *ur = [g reductionSumWithTensor:sub(mul(p_r, s8[6]), mul(p_i, s8[7]))
                                              axis:1
                                              name:nil];
    MPSGraphTensor *ui = [g reductionSumWithTensor:add(mul(p_r, s8[7]), mul(p_i, s8[6]))
                                              axis:1
                                              name:nil];
    MPSGraphTensor *out = [g concatTensor:ur withTensor:ui dimension:1 name:nil];
    st->mg = g;
    st->mg_tg = tg;
    st->mg_src = src;
    st->mg_out = out;

    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->mg_ed1 = [[MPSGraphExecutionDescriptor alloc] init];
    st->mg_ed1.compilationDescriptor = cd1;
    st->mg_ed0 = [[MPSGraphExecutionDescriptor alloc] init];
    st->mg_ed0.compilationDescriptor = cd0;
    MPSGraphShapedType *tt = [[MPSGraphShapedType alloc] initWithShape:@[ @(tile), @3 ]
                                                              dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *stt = [[MPSGraphShapedType alloc] initWithShape:@[ @8, @(n) ]
                                                               dataType:MPSDataTypeFloat32];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_bvs_dev];
    NSDictionary *fd = @{tg : tt, src : stt};
    st->mg_ex1 = [g compileWithDevice:mdev feeds:fd targetTensors:@[ out ]
                     targetOperations:nil compilationDescriptor:cd1];
    st->mg_ex0 = [g compileWithDevice:mdev feeds:fd targetTensors:@[ out ]
                     targetOperations:nil compilationDescriptor:cd0];

    // Panel data: centroids, normals, and w = A_j mu_j / (4 pi).
    st->mg_src_buf = alloc_shared((size_t)8u * n * 4u);
    if (st->mg_src_buf == nil) return 0;
    float *sb = (float *)st->mg_src_buf.contents;
    const float q4 = (float)(1.0 / (4.0 * BVS_PI));
    const bvs_geo *ge = &st->geo;
    for (uint32_t j = 0u; j < n; j++) {
        sb[j] = ge->cx[j];
        sb[n + j] = ge->cy[j];
        sb[2u * n + j] = ge->cz[j];
        sb[3u * n + j] = ge->nx[j];
        sb[4u * n + j] = ge->ny[j];
        sb[5u * n + j] = ge->nz[j];
        sb[6u * n + j] = ge->area[j] * q4 * st->x[2u * j];
        sb[7u * n + j] = ge->area[j] * q4 * st->x[2u * j + 1u];
    }
    MPSGraphTensorData *src_d = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_src_buf
                                                                         shape:@[ @8, @(n) ]
                                                                      dataType:MPSDataTypeFloat32];
    st->mg_tg_bufs = [NSMutableArray arrayWithCapacity:tiles];
    st->mg_out_bufs = [NSMutableArray arrayWithCapacity:tiles];
    st->mg_feeds = [NSMutableArray arrayWithCapacity:tiles];
    st->mg_results = [NSMutableArray arrayWithCapacity:tiles];
    st->mg_ex_in = [NSMutableArray arrayWithCapacity:tiles];
    st->mg_ex_out = [NSMutableArray arrayWithCapacity:tiles];
    for (uint32_t t = 0u; t < tiles; t++) {
        id<MTLBuffer> tb = alloc_shared((size_t)tile * 12u);
        id<MTLBuffer> ob = alloc_shared((size_t)tile * 8u);
        if (tb == nil || ob == nil) return 0;
        float *tp = (float *)tb.contents;
        for (uint32_t i = 0u; i < tile; i++) {
            uint32_t gi = t * tile + i;
            if (gi >= m) gi = m - 1u;
            memcpy(tp + 3u * i, st->targets + 3u * (size_t)gi, 12u);
        }
        MPSGraphTensorData *td = [[MPSGraphTensorData alloc] initWithMTLBuffer:tb
                                                                          shape:@[ @(tile), @3 ]
                                                                       dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *od = [[MPSGraphTensorData alloc] initWithMTLBuffer:ob
                                                                          shape:@[ @(tile), @2 ]
                                                                       dataType:MPSDataTypeFloat32];
        [st->mg_tg_bufs addObject:tb];
        [st->mg_out_bufs addObject:ob];
        [st->mg_feeds addObject:@{tg : td, src : src_d}];
        [st->mg_results addObject:@{out : od}];
        NSMutableArray *ins = [NSMutableArray array];
        for (MPSGraphTensor *ft in st->mg_ex1.feedTensors) {
            [ins addObject:(ft == tg ? td : src_d)];
        }
        [st->mg_ex_in addObject:ins];
        [st->mg_ex_out addObject:@[ od ]];
    }
    return st->mg_ex1 != nil && st->mg_ex0 != nil;
}

static bm_status base_mpsg(bvs_state *st, bvs_cand c)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_bvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        for (uint32_t t = 0u; t < st->tiles; t++) {
            if (c == BC_MPSG_L1 || c == BC_MPSG_L0) {
                [st->mg encodeToCommandBuffer:mcb
                                        feeds:st->mg_feeds[t]
                             targetOperations:nil
                            resultsDictionary:st->mg_results[t]
                          executionDescriptor:c == BC_MPSG_L1 ? st->mg_ed1 : st->mg_ed0];
            } else {
                MPSGraphExecutable *ex = c == BC_MPSG_EX_L1 ? st->mg_ex1 : st->mg_ex0;
                [ex encodeToCommandBuffer:mcb
                              inputsArray:st->mg_ex_in[t]
                             resultsArray:st->mg_ex_out[t]
                      executionDescriptor:nil];
            }
        }
        return wait_mps_cb(mcb);
    }
}

static void gather_mpsg(const bvs_state *st, float *dst)
{
    for (uint32_t t = 0u; t < st->tiles; t++) {
        const float *ob = (const float *)st->mg_out_bufs[t].contents;
        for (uint32_t i = 0u; i < st->tile; i++) {
            const uint32_t gi = t * st->tile + i;
            if (gi >= st->m) break;
            dst[2u * gi] = ob[2u * i];
            dst[2u * gi + 1u] = ob[2u * i + 1u];
        }
    }
}

// ---------------------------------------------------------------------------
// Runs and timed samples (info = NULL in every timed call)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(bvs_state *st)
{
    switch (st->kind) {
    case BK_ASM:
        return bm_gpu_bem_assemble_f32(st->ctx, (__bridge void *)st->o_pan,
                                       (__bridge void *)st->o_s,
                                       (__bridge void *)st->o_d, &st->ap, NULL);
    case BK_MV:
        return bm_gpu_bem_matvec_f32(st->ctx, (__bridge void *)st->o_pan,
                                     (__bridge void *)st->o_x,
                                     (__bridge void *)st->o_y, &st->mp, NULL);
    case BK_FMM_LAP:
    case BK_FMM_HELM:
        return bm_gpu_bem_fmm_f32(st->ctx, (__bridge void *)st->o_pan,
                                  (__bridge void *)st->o_x,
                                  (__bridge void *)st->o_y, &st->fp, NULL);
    case BK_SOLVE:
        return bm_gpu_bem_solve_f32(st->ctx, (__bridge void *)st->o_pan,
                                    (__bridge void *)st->o_x,
                                    (__bridge void *)st->o_y, &st->sp, NULL);
    case BK_EVAL:
        return bm_gpu_bem_eval_field_f32(
            st->ctx, (__bridge void *)st->o_pan, (__bridge void *)st->o_x,
            (__bridge void *)st->o_x, (__bridge void *)st->o_tg,
            (__bridge void *)st->o_y, NULL, &st->ep, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base(bvs_state *st, bvs_cand c)
{
    switch (c) {
    case BC_GCD:
        base_rows(st, 0);
        return BM_OK;
    case BC_VFORCE:
        base_rows(st, 1);
        return BM_OK;
    case BC_GEMV:
        base_gemv(st, st->x, st->b_y);
        return BM_OK;
    case BC_LAPACK:
        return base_lapack(st);
    case BC_GMRES:
        return base_gmres(st);
    default:
        return base_mpsg(st, c);
    }
}

static bm_status bvs_sample(void *vstate, int side, uint32_t calls,
                            uint64_t *ns)
{
    bvs_state *st = (bvs_state *)vstate;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = side == VS_OURS ? run_ours_once(st) : run_base(st, st->base);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static const char *cand_name(bvs_cand c, int helm)
{
    switch (c) {
    case BC_GCD: return "GCD.10c";
    case BC_VFORCE: return "vForce.10c";
    case BC_GEMV: return helm ? "cblas_cgemv" : "cblas_sgemv";
    case BC_LAPACK: return "NEWLAPACK.cgesv";
    case BC_GMRES: return "GMRES30.cgemv";
    case BC_MPSG_EX_L1: return "MPSG.exL1.ev";
    case BC_MPSG_EX_L0: return "MPSG.exL0.ev";
    case BC_MPSG_L1: return "MPSG.L1.ev";
    case BC_MPSG_L0: return "MPSG.L0.ev";
    }
    return "base";
}

// ---------------------------------------------------------------------------
// Checks against the pure-double rule on sampled rows
// ---------------------------------------------------------------------------

typedef struct bvs_ref {
    uint32_t count;
    uint32_t *rows;
    double *val;  // [count][2] operator or evaluation rows
    double *mat;  // assembly: [count][n][4] S re, S im, D re, D im
} bvs_ref;

static void ref_free(bvs_ref *r)
{
    free(r->rows);
    free(r->val);
    free(r->mat);
    memset(r, 0, sizeof *r);
}

static int ref_build(const bvs_state *st, bvs_ref *r)
{
    const uint32_t rows = row_count(st), n = st->n;
    r->count = rows < BVS_CHECK_ROWS ? rows : BVS_CHECK_ROWS;
    r->rows = (uint32_t *)malloc(sizeof(uint32_t) * r->count);
    if (st->kind == BK_ASM) {
        r->mat = (double *)malloc(sizeof(double) * 4u * n * r->count);
    } else {
        r->val = (double *)malloc(sizeof(double) * 2u * r->count);
    }
    if (r->rows == NULL || (r->mat == NULL && r->val == NULL)) return 0;
    for (uint32_t s = 0u; s < r->count; s++) {
        r->rows[s] = (uint32_t)(((uint64_t)s * rows + rows / 3u) / r->count) % rows;
    }
    const double k = st->k;
    dispatch_apply(r->count, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t s) {
        const uint32_t i = r->rows[s];
        double x[3];
        int64_t self;
        if (st->kind == BK_EVAL) {
            for (int a = 0; a < 3; a++) x[a] = st->targets[3u * (size_t)i + a];
            self = -1;
        } else {
            const float *v = st->panels + (size_t)9u * i;
            for (int a = 0; a < 3; a++) x[a] = ((double)v[a] + v[3 + a] + v[6 + a]) / 3.0;
            self = (int64_t)i;
        }
        double ar = 0.0, ai = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            double sv[2], dv[2];
            pair_d(st->panels + (size_t)9u * j, x, (int64_t)j == self, k, sv, dv);
            if (st->kind == BK_ASM) {
                double *o = r->mat + ((size_t)s * n + j) * 4u;
                o[0] = sv[0];
                o[1] = sv[1];
                o[2] = dv[0];
                o[3] = dv[1];
                continue;
            }
            const double cr = (st->beta[0] * sv[0] - st->beta[1] * sv[1]) +
                              (st->gamma[0] * dv[0] - st->gamma[1] * dv[1]);
            const double ci = (st->beta[0] * sv[1] + st->beta[1] * sv[0]) +
                              (st->gamma[0] * dv[1] + st->gamma[1] * dv[0]);
            const double wr = st->helm ? st->x[2u * j] : st->x[j];
            const double wi = st->helm ? st->x[2u * j + 1u] : 0.0;
            ar += cr * wr - ci * wi;
            ai += cr * wi + ci * wr;
        }
        if (st->kind != BK_ASM) {
            if (st->kind != BK_EVAL) {
                const double xr = st->helm ? st->x[2u * i] : st->x[i];
                const double xi = st->helm ? st->x[2u * i + 1u] : 0.0;
                ar += st->alpha[0] * xr - st->alpha[1] * xi;
                ai += st->alpha[0] * xi + st->alpha[1] * xr;
            }
            r->val[2u * s] = ar;
            r->val[2u * s + 1u] = ai;
        }
    });
    return 1;
}

// Relative residual |A x - b| / |b| of a solve, summed in double through the
// scalar rule (independent of both sides' operator code).
static double solve_residual(const bvs_state *st, const float *xs)
{
    const uint32_t n = st->n;
    double *acc = (double *)calloc(2u * BVS_THREADS, sizeof(double));
    if (acc == NULL) return INFINITY;
    dispatch_apply(BVS_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t t) {
        const uint32_t lo = (uint32_t)((uint64_t)n * t / BVS_THREADS);
        const uint32_t hi = (uint32_t)((uint64_t)n * (t + 1u) / BVS_THREADS);
        double e2 = 0.0, b2 = 0.0;
        for (uint32_t i = lo; i < hi; i++) {
            float x[3];
            int64_t self;
            target_of(st, i, x, &self);
            double ar, ai;
            row_gcd(st, x, self, xs, &ar, &ai);
            ar += st->alpha[0] * xs[2u * i] - st->alpha[1] * xs[2u * i + 1u];
            ai += st->alpha[0] * xs[2u * i + 1u] + st->alpha[1] * xs[2u * i];
            const double dr = ar - st->x[2u * i], di = ai - st->x[2u * i + 1u];
            e2 += dr * dr + di * di;
            b2 += (double)st->x[2u * i] * st->x[2u * i] +
                  (double)st->x[2u * i + 1u] * st->x[2u * i + 1u];
        }
        acc[2u * t] = e2;
        acc[2u * t + 1u] = b2;
    });
    double e2 = 0.0, b2 = 0.0;
    for (uint32_t t = 0u; t < BVS_THREADS; t++) {
        e2 += acc[2u * t];
        b2 += acc[2u * t + 1u];
    }
    free(acc);
    return sqrt(e2 / b2);
}

static double check_tol(const bvs_state *st)
{
    if (st->kind == BK_FMM_LAP || st->kind == BK_FMM_HELM) return 2.0e-3;
    return 1.0e-4;
}

static void verify(const bvs_state *st, const bvs_ref *r, const float *s_out,
                   const float *d_out, const float *y, int *pass, char *msg,
                   size_t msg_size)
{
    double e2 = 0.0, n2 = 0.0;
    int finite = 1;
    if (st->kind == BK_SOLVE) {
        for (size_t i = 0u; i < 2u * (size_t)st->n; i++) finite &= isfinite(y[i]) != 0;
        const double res = finite ? solve_residual(st, y) : INFINITY;
        *pass = finite && res < check_tol(st);
        snprintf(msg, msg_size, "residual=%.2e", res);
        return;
    }
    const uint32_t n = st->n;
    // Accuracy is sampled, but a non-finite value anywhere fails the check.
    if (st->kind == BK_ASM) {
        for (size_t i = 0u; i < 2u * (size_t)n * n; i++) {
            finite &= isfinite(s_out[i]) && isfinite(d_out[i]);
        }
    } else {
        for (size_t i = 0u; i < (size_t)row_count(st) * st->e; i++) {
            finite &= isfinite(y[i]) != 0;
        }
    }
    for (uint32_t s = 0u; s < r->count; s++) {
        const uint32_t i = r->rows[s];
        if (st->kind == BK_ASM) {
            for (uint32_t j = 0u; j < n; j++) {
                const double *o = r->mat + ((size_t)s * n + j) * 4u;
                const float *gs = s_out + ((size_t)i * n + j) * 2u;
                const float *gd = d_out + ((size_t)i * n + j) * 2u;
                const double g4[4] = {gs[0], gs[1], gd[0], gd[1]};
                for (int c = 0; c < 4; c++) {
                    finite &= isfinite(g4[c]) != 0;
                    e2 += (g4[c] - o[c]) * (g4[c] - o[c]);
                    n2 += o[c] * o[c];
                }
            }
            continue;
        }
        const double gr = st->helm ? y[2u * i] : y[i];
        const double gi = st->helm ? y[2u * i + 1u] : 0.0;
        finite &= isfinite(gr) && isfinite(gi);
        e2 += (gr - r->val[2u * s]) * (gr - r->val[2u * s]) +
              (gi - r->val[2u * s + 1u]) * (gi - r->val[2u * s + 1u]);
        n2 += r->val[2u * s] * r->val[2u * s] + r->val[2u * s + 1u] * r->val[2u * s + 1u];
    }
    const double rel = finite ? sqrt(e2 / n2) : INFINITY;
    *pass = finite && rel < check_tol(st);
    snprintf(msg, msg_size, "rel=%.2e rows=%u", rel, r->count);
}

// ---------------------------------------------------------------------------
// vs_bem_prepare
// ---------------------------------------------------------------------------

bm_status vs_bem_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    @autoreleasepool {
        memset(pair, 0, sizeof *pair);
        bvs_kind kind;
        int want_dims = 1;
        if (strcmp(request->name, "bem.hetero.assemble_helmholtz.f32") == 0) {
            kind = BK_ASM;
        } else if (strcmp(request->name, "bem.hetero.matvec_helmholtz.f32") == 0) {
            kind = BK_MV;
        } else if (strcmp(request->name, "gpu.bem.fmm_laplace.f32") == 0) {
            kind = BK_FMM_LAP;
        } else if (strcmp(request->name, "gpu.bem.fmm_helmholtz.f32") == 0) {
            kind = BK_FMM_HELM;
        } else if (strcmp(request->name, "gpu.bem.solve_helmholtz.f32") == 0) {
            kind = BK_SOLVE;
            want_dims = 2;
        } else if (strcmp(request->name, "bem.hetero.eval_field.f32") == 0) {
            kind = BK_EVAL;
            want_dims = 2;
        } else {
            snprintf(message, message_size, "unknown bem case '%s'", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dimension%s",
                     request->name, want_dims, want_dims > 1 ? "s" : "");
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
                snprintf(message, message_size, "dimension %d out of range", i);
                return BM_ERR_RANGE;
            }
        }
        uint32_t nu = 0u, nv = 0u;
        if (!torus_shape(request->dims[0], &nu, &nv)) {
            snprintf(message, message_size,
                     "panels must be an even N <= %u with N/2 = n_u n_v, "
                     "both in [3, 65535]",
                     BM_BEM_MAX_PANELS);
            return BM_ERR_RANGE;
        }
        const uint32_t n = (uint32_t)request->dims[0];
        uint32_t m = 0u, iters = 0u;
        if (kind == BK_SOLVE) {
            if (request->dims[1] > BM_BEM_MAX_ITERS) {
                snprintf(message, message_size, "iterations must be in [1, %u]",
                         BM_BEM_MAX_ITERS);
                return BM_ERR_RANGE;
            }
            iters = (uint32_t)request->dims[1];
        } else if (kind == BK_EVAL) {
            if (request->dims[1] > BM_BEM_MAX_TARGETS) {
                snprintf(message, message_size, "targets must be in [1, %u]",
                         BM_BEM_MAX_TARGETS);
                return BM_ERR_RANGE;
            }
            m = (uint32_t)request->dims[1];
        }
        const int helm = kind != BK_FMM_LAP;
        const uint64_t e = helm ? 2u : 1u;
        const uint64_t rows = kind == BK_EVAL ? m : n;
        const uint64_t mat_bytes = rows * (uint64_t)n * e * 4u;
        // Ours plus the smallest baseline that can run: both assemblies hold
        // S and D; the solve needs the operator for its baselines, and the
        // GPU solve assembles its own copy when that fits in 2 GiB.
        uint64_t est = (uint64_t)n * 36u * 3u + rows * 64u + (uint64_t)n * 64u +
                       (uint64_t)BVS_THREADS * 5u * n * 4u;
        if (kind == BK_ASM) est += 4u * (uint64_t)n * n * 8u;
        if (kind == BK_SOLVE) {
            const uint64_t dense = (uint64_t)n * ((n + 3u) & ~3u) * e * 4u;
            est += mat_bytes + (dense <= (2ull << 30) ? dense : 0u);
        }
        if (est > BVS_MAX_RAM_BYTES || (kind == BK_SOLVE && mat_bytes > BVS_MATRIX_BUDGET)) {
            snprintf(message, message_size,
                     "size exceeds 6 GiB memory budget (est %.2f GiB)",
                     (double)est / (double)(1ull << 30));
            return BM_ERR_MEMORY;
        }
        bm_status ms = bvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;
        bvs_state *st = (bvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->n = n;
        st->m = m;
        st->iters = iters;
        st->e = (uint32_t)e;
        st->helm = helm;
        st->k = helm ? BVS_K : 0.0f;
        // Combined-field (Burton-Miller) operator 1/2 I + D - i k S; the
        // treecode Laplace case runs 1/2 I + S + D; evaluation is the
        // combined-field potential D[mu] - i k S[mu].
        st->alpha[0] = kind == BK_EVAL || kind == BK_ASM ? 0.0f : 0.5f;
        st->beta[0] = helm ? 0.0f : 1.0f;
        st->beta[1] = helm ? -BVS_K : 0.0f;
        st->gamma[0] = 1.0f;
        const bm_bem_kernel kern = helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE;
        st->ap = (bm_bem_assemble_params){n, kern, st->k, 0.0f, 0.0f, 0u, 0u};
        st->mp = (bm_bem_matvec_params){n, kern, st->k,
                                        {st->alpha[0], 0.0f},
                                        {st->beta[0], st->beta[1]},
                                        {st->gamma[0], 0.0f}, 0.0f, 0.0f, 0u, 0u};
        st->fp = (bm_bem_fmm_params){n, kern, st->k,
                                     {st->alpha[0], 0.0f},
                                     {st->beta[0], st->beta[1]},
                                     {st->gamma[0], 0.0f}, 0.0f, 0.0f, 0.0f,
                                     0u, 0u, 0u};
        st->sp = (bm_bem_solve_params){n, kern, st->k,
                                       {st->alpha[0], 0.0f},
                                       {st->beta[0], st->beta[1]},
                                       {st->gamma[0], 0.0f}, 0.0f, 0.0f,
                                       iters < BVS_RESTART ? iters : BVS_RESTART,
                                       iters > 0u ? iters : 1u, 1.0e-6f, 0u, 0u};
        st->ep = (bm_bem_eval_params){n, m > 0u ? m : 1u, kern, st->k,
                                      {st->beta[0], st->beta[1]},
                                      {st->gamma[0], 0.0f}, 0.0f, 0.0f, 0u, 0u};

        st->panels = (float *)malloc((size_t)n * 36u);
        st->x = (float *)malloc((size_t)n * e * 4u);
        st->scratch = (float *)malloc((size_t)BVS_THREADS * 5u * n * 4u);
        if (st->panels == NULL || st->x == NULL || st->scratch == NULL) {
            bvs_release(st);
            return BM_ERR_MEMORY;
        }
        ms = bm_bem_gen_torus_f32(st->panels, nu, nv, BVS_TORUS_R, BVS_TORUS_A);
        if (ms != BM_OK || !geo_build(&st->geo, st->panels, n)) {
            snprintf(message, message_size, "torus mesh failed");
            bvs_release(st);
            return ms != BM_OK ? ms : BM_ERR_MEMORY;
        }
        for (uint32_t j = 0u; j < n; j++) {
            const float cx = st->geo.cx[j], cy = st->geo.cy[j], cz = st->geo.cz[j];
            if (kind == BK_SOLVE) {
                // Plane wave along x: b = -u_inc on the surface.
                st->x[2u * j] = -cosf(BVS_K * cx);
                st->x[2u * j + 1u] = -sinf(BVS_K * cx);
            } else if (helm) {
                st->x[2u * j] = cosf(1.3f * cx + 0.2f * cz);
                st->x[2u * j + 1u] = sinf(0.7f * cy - cz);
            } else {
                st->x[j] = 1.0f + cx * cx - 0.5f * cy + 0.25f * cz;
            }
        }
        if (kind == BK_EVAL) {
            st->targets = (float *)malloc((size_t)m * 12u);
            if (st->targets == NULL) {
                bvs_release(st);
                return BM_ERR_MEMORY;
            }
            // A shell r in [2, 4] around the torus (outer radius 1.4): every
            // panel is past ten edge lengths, so every pair is centroid-rule.
            uint64_t seed = 0xB0E5147ull ^ ((uint64_t)n << 20) ^ m;
            for (uint32_t i = 0u; i < m; i++) {
                const double u = rng_u01(&seed), v = rng_u01(&seed);
                const double r = 2.0 + 2.0 * rng_u01(&seed);
                const double th = acos(2.0 * u - 1.0), ph = 2.0 * BVS_PI * v;
                st->targets[3u * i] = (float)(r * sin(th) * cos(ph));
                st->targets[3u * i + 1u] = (float)(r * sin(th) * sin(ph));
                st->targets[3u * i + 2u] = (float)(r * cos(th));
            }
        }

        const bm_bem_mode mode = (kind == BK_ASM || kind == BK_MV || kind == BK_EVAL)
                                     ? BM_BEM_HETERO
                                     : BM_BEM_GPU;
        ms = bm_gpu_bem_create((__bridge void *)g_bvs_dev, (__bridge void *)g_bvs_q,
                               mode, &st->ctx, message, message_size);
        if (ms != BM_OK) {
            bvs_release(st);
            return ms;
        }
        st->o_pan = alloc_shared((size_t)n * 36u);
        st->o_x = alloc_shared((size_t)n * e * 4u);
        st->o_y = alloc_shared((size_t)rows * e * 4u);
        if (kind == BK_ASM) {
            st->o_s = alloc_shared((size_t)n * n * 8u);
            st->o_d = alloc_shared((size_t)n * n * 8u);
            st->b_s = (float *)malloc((size_t)n * n * 8u);
            st->b_d = (float *)malloc((size_t)n * n * 8u);
        }
        if (kind == BK_EVAL) st->o_tg = alloc_shared((size_t)m * 12u);
        st->b_y = (float *)malloc((size_t)rows * e * 4u);
        if (st->o_pan == nil || st->o_x == nil || st->o_y == nil || st->b_y == NULL ||
            (kind == BK_ASM && (st->o_s == nil || st->o_d == nil || st->b_s == NULL ||
                                st->b_d == NULL)) ||
            (kind == BK_EVAL && st->o_tg == nil)) {
            bvs_release(st);
            return BM_ERR_MEMORY;
        }
        memcpy(st->o_pan.contents, st->panels, (size_t)n * 36u);
        memcpy(st->o_x.contents, st->x, (size_t)n * e * 4u);
        if (kind == BK_EVAL) memcpy(st->o_tg.contents, st->targets, (size_t)m * 12u);

        // Candidates: the scalar and vForce rules everywhere except the solve;
        // a pre-assembled operator for gemv, LU, and GMRES while it fits;
        // MPSGraph for the centroid-rule evaluation.
        bvs_cand cands[BVS_MAX_CANDS];
        int nc = 0;
        const int fits = mat_bytes <= BVS_MATRIX_BUDGET;
        if (kind == BK_EVAL) {
            cands[nc++] = BC_MPSG_EX_L1;
            cands[nc++] = BC_MPSG_EX_L0;
            cands[nc++] = BC_MPSG_L1;
            cands[nc++] = BC_MPSG_L0;
        }
        if (kind == BK_SOLVE) {
            if (2u * mat_bytes <= BVS_MATRIX_BUDGET) cands[nc++] = BC_LAPACK;
            cands[nc++] = BC_GMRES;
        } else {
            if (kind != BK_ASM && fits) cands[nc++] = BC_GEMV;
            cands[nc++] = BC_VFORCE;
            // The scalar rule is the slow reference baseline: past 2^32
            // pairs it only adds minutes to prepare.
            if (rows * (uint64_t)n <= (1ull << 32)) cands[nc++] = BC_GCD;
        }
        int has_matrix = 0;
        for (int i = 0; i < nc; i++) {
            has_matrix |= cands[i] == BC_GEMV || cands[i] == BC_LAPACK || cands[i] == BC_GMRES;
        }
        if (has_matrix) {
            st->amat = (float *)malloc((size_t)mat_bytes);
            if (st->amat == NULL) {
                bvs_release(st);
                return BM_ERR_MEMORY;
            }
            build_matrix(st);
        }
        if (kind == BK_SOLVE) {
            st->gm_v = (float *)malloc((size_t)(BVS_RESTART + 1u) * n * 8u);
            st->gm_w = (float *)malloc((size_t)n * 8u);
            st->gm_z = (float *)malloc((size_t)n * 8u);
            st->gm_r = (float *)malloc((size_t)n * 8u);
            st->gm_dinv = (float *)malloc((size_t)n * 8u);
            if (2u * mat_bytes <= BVS_MATRIX_BUDGET) {
                st->lu = (float *)malloc((size_t)mat_bytes);
                st->ipiv = (__LAPACK_int *)malloc(sizeof(__LAPACK_int) * n);
            }
            if (st->gm_v == NULL || st->gm_w == NULL || st->gm_z == NULL ||
                st->gm_r == NULL || st->gm_dinv == NULL ||
                (2u * mat_bytes <= BVS_MATRIX_BUDGET && (st->lu == NULL || st->ipiv == NULL))) {
                bvs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < n; i++) {
                const float dr = st->amat[2u * ((size_t)i * n + i)];
                const float di = st->amat[2u * ((size_t)i * n + i) + 1u];
                const float d2 = dr * dr + di * di;
                st->gm_dinv[2u * i] = d2 > 0.0f ? dr / d2 : 1.0f;
                st->gm_dinv[2u * i + 1u] = d2 > 0.0f ? -di / d2 : 0.0f;
            }
        }
        if (kind == BK_EVAL) st->has_mpsg = build_mpsg_eval(st);

        bvs_ref ref;
        memset(&ref, 0, sizeof ref);
        if (kind != BK_SOLVE && !ref_build(st, &ref)) {
            ref_free(&ref);
            bvs_release(st);
            return BM_ERR_MEMORY;
        }

        // Ours once, checked, with diagnostics for the honest work count.
        bm_bem_info info;
        memset(&info, 0, sizeof info);
        if (kind == BK_FMM_LAP || kind == BK_FMM_HELM) {
            ms = bm_gpu_bem_fmm_f32(st->ctx, (__bridge void *)st->o_pan,
                                    (__bridge void *)st->o_x,
                                    (__bridge void *)st->o_y, &st->fp, &info);
        } else if (kind == BK_SOLVE) {
            ms = bm_gpu_bem_solve_f32(st->ctx, (__bridge void *)st->o_pan,
                                      (__bridge void *)st->o_x,
                                      (__bridge void *)st->o_y, &st->sp, &info);
        } else {
            ms = run_ours_once(st);
        }
        if (ms != BM_OK) {
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            ref_free(&ref);
            bvs_release(st);
            return ms;
        }
        float *oy = (float *)st->o_y.contents;
        float *os = kind == BK_ASM ? (float *)st->o_s.contents : NULL;
        if (request->corrupt == VS_OURS) {
            if (os != NULL) os[0] = NAN;
            oy[0] = NAN;
        }
        verify(st, &ref, os, kind == BK_ASM ? (float *)st->o_d.contents : NULL, oy,
               &pair->check_pass[VS_OURS], pair->check[VS_OURS],
               sizeof pair->check[VS_OURS]);
        if (kind == BK_SOLVE) {
            const size_t used = strlen(pair->check[VS_OURS]);
            snprintf(pair->check[VS_OURS] + used, sizeof pair->check[VS_OURS] - used,
                     " iters=%u", info.iters_used);
        }

        double best_shown = INFINITY;
        int best = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < nc; ci++) {
            const bvs_cand c = cands[ci];
            if (is_mpsg(c) && !st->has_mpsg) continue;
            const uint64_t v0 = bm_cpu_now_ns();
            bm_status bs = run_base(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - v0;
            int cp = 0;
            char cc[160] = "failed";
            if (bs == BM_OK) {
                float *by = st->b_y;
                if (is_mpsg(c)) gather_mpsg(st, by);
                if (request->corrupt == VS_BASE) {
                    by[0] = NAN;
                    if (st->b_s != NULL) st->b_s[0] = NAN;
                }
                verify(st, &ref, st->b_s, st->b_d, by, &cp, cc, sizeof cc);
                if (c == BC_GMRES) {
                    const size_t used = strlen(cc);
                    snprintf(cc + used, sizeof cc - used, " iters=%u", st->base_iters);
                }
            }
            double med = INFINITY;
            if (bs == BM_OK && (cp || request->corrupt == VS_BASE)) {
                if (verify_ns >= 1000000000ull) {
                    med = (double)verify_ns;
                } else {
                    const uint64_t w0 = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 || (bm_cpu_now_ns() - w0 < BVS_TRIAL_WARM_NS && wr < 3)) {
                        if (run_base(st, c) != BM_OK) break;
                        wr++;
                    }
                    double smp[BVS_TRIAL_SAMPLES];
                    int ok = 1;
                    for (int r = 0; r < BVS_TRIAL_SAMPLES; r++) {
                        const uint64_t t0 = bm_cpu_now_ns();
                        if (run_base(st, c) != BM_OK) {
                            ok = 0;
                            break;
                        }
                        smp[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok) {
                        qsort(smp, BVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
                        med = smp[BVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            if (tpos + 32u < sizeof pair->trials) {
                const int nw = snprintf(pair->trials + tpos, sizeof pair->trials - tpos,
                                        "%s%s=%.4g", tpos > 0u ? " " : "",
                                        cand_name(c, helm), med);
                if (nw > 0) {
                    const size_t avail = sizeof pair->trials - 1u - tpos;
                    tpos += (size_t)nw < avail ? (size_t)nw : avail;
                }
            }
            const double sh = isfinite(med) ? shown_4g(med) : INFINITY;
            if ((cp && (!best_pass || sh < best_shown)) || best < 0) {
                best_shown = sh;
                best = ci;
                best_pass = cp;
                snprintf(best_chk, sizeof best_chk, "%s", cc);
            }
        }
        ref_free(&ref);
        if (best < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            bvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base = cands[best];
        snprintf(pair->base_call, sizeof pair->base_call, "%s", cand_name(st->base, helm));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Ideal traffic and arithmetic. A pair of the combined Helmholtz
        // rule is ~60 flops (rsqrt, sincos, complex S and D); Laplace ~30.
        const double dn = (double)n, de = (double)e, pf = helm ? 60.0 : 30.0;
        switch (kind) {
        case BK_ASM:
            pair->bytes = dn * 36.0 + 2.0 * dn * dn * 8.0;
            pair->flops = pf * dn * dn;
            break;
        case BK_MV:
            pair->bytes = dn * 36.0 + 2.0 * dn * de * 4.0;
            pair->flops = pf * dn * dn;
            break;
        case BK_FMM_LAP:
        case BK_FMM_HELM:
            // Ours' own work: direct pairs plus order-4 expansions (35 terms).
            pair->bytes = dn * 36.0 + 2.0 * dn * de * 4.0;
            pair->flops = dn * (info.mean_direct_pairs * pf +
                                info.mean_expansions * 35.0 * (helm ? 8.0 : 2.0));
            break;
        case BK_SOLVE:
            pair->bytes = dn * 36.0 + 2.0 * dn * 8.0;
            pair->flops = (double)(info.iters_used + 1u) * pf * dn * dn;
            break;
        case BK_EVAL:
            pair->bytes = dn * 36.0 + dn * 8.0 + (double)m * (12.0 + 8.0);
            pair->flops = pf * dn * (double)m;
            break;
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = bvs_sample;
        pair->release = bvs_release;
        return BM_OK;
    }
}
