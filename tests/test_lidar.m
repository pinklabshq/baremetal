// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/lidar.h>
#include <baremetal/status.h>

static _Atomic int g_failures = 0;
static _Atomic int g_checks = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        atomic_fetch_add_explicit(&g_checks, 1, memory_order_relaxed);         \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            atomic_fetch_add_explicit(&g_failures, 1, memory_order_relaxed);   \
        }                                                                      \
    } while (0)

static double max_abs_diff(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static double max_rel_diff(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]) / (1.0 + fabs((double)b[i]));
        if (d > mx) mx = d;
    }
    return mx;
}

static int rel_close(double a, double b, double tol)
{
    return fabs(a - b) <= tol * (1.0 + fabs(b));
}

static uint32_t xorshift32(uint32_t *st)
{
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float rand_u(uint32_t *st)
{
    return (float)(xorshift32(st) & 0x00FFFFFFu) / (float)0x01000000u;
}

static float rand_n(uint32_t *st)
{
    float a = rand_u(st), b = rand_u(st);
    if (a < 1.0e-7f) a = 1.0e-7f;
    return sqrtf(-2.0f * logf(a)) * cosf(6.2831853f * b);
}

// Row-major rotation exp([w]x) in double.
static void rodrigues(const double *w, double *R)
{
    double th = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (th < 1.0e-15) {
        memset(R, 0, 9u * sizeof(double));
        R[0] = R[4] = R[8] = 1.0;
        return;
    }
    double k[3] = {w[0] / th, w[1] / th, w[2] / th};
    double c = cos(th), s = sin(th), v = 1.0 - c;
    R[0] = c + k[0] * k[0] * v;
    R[1] = k[0] * k[1] * v - k[2] * s;
    R[2] = k[0] * k[2] * v + k[1] * s;
    R[3] = k[1] * k[0] * v + k[2] * s;
    R[4] = c + k[1] * k[1] * v;
    R[5] = k[1] * k[2] * v - k[0] * s;
    R[6] = k[2] * k[0] * v - k[1] * s;
    R[7] = k[2] * k[1] * v + k[0] * s;
    R[8] = c + k[2] * k[2] * v;
}

static void apply_rt(const double *R, const double *t, const float *in, float *out)
{
    double x = in[0], y = in[1], z = in[2];
    for (int a = 0; a < 3; a++) {
        out[a] = (float)(R[a * 3] * x + R[a * 3 + 1] * y + R[a * 3 + 2] * z + t[a]);
    }
}

static double pose_err(const float *pose, const double *R, const double *t)
{
    double e = 0.0;
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) e = fmax(e, fabs((double)pose[a * 4 + b] - R[a * 3 + b]));
        e = fmax(e, fabs((double)pose[a * 4 + 3] - t[a]));
    }
    return e;
}

static double ortho_err(const float *pose)
{
    double e = 0.0;
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            double s = 0.0;
            for (int k = 0; k < 3; k++) s += (double)pose[k * 4 + a] * (double)pose[k * 4 + b];
            e = fmax(e, fabs(s - (a == b ? 1.0 : 0.0)));
        }
    }
    double r[9];
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) r[a * 3 + b] = pose[a * 4 + b];
    }
    double det = r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6]) +
                 r[2] * (r[3] * r[7] - r[4] * r[6]);
    return fmax(e, fabs(det - 1.0));
}

// Cyclic Jacobi eigen-decomposition of a symmetric n x n double matrix
// (row-major); eigenvectors in columns of V.
static void jacobi_sym(double *A, double *V, int n)
{
    for (int i = 0; i < n * n; i++) V[i] = (i % (n + 1)) == 0 ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 64; sweep++) {
        double off = 0.0;
        for (int a = 0; a < n; a++) {
            for (int b = a + 1; b < n; b++) off += A[a * n + b] * A[a * n + b];
        }
        if (off < 1.0e-60) break;
        for (int pp = 0; pp < n; pp++) {
            for (int qq = pp + 1; qq < n; qq++) {
                double apq = A[pp * n + qq];
                if (apq == 0.0) continue;
                double th = (A[qq * n + qq] - A[pp * n + pp]) / (2.0 * apq);
                double t = (th >= 0.0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < n; k++) {
                    double akp = A[k * n + pp], akq = A[k * n + qq];
                    A[k * n + pp] = c * akp - s * akq;
                    A[k * n + qq] = s * akp + c * akq;
                }
                for (int k = 0; k < n; k++) {
                    double apk = A[pp * n + k], aqk = A[qq * n + k];
                    A[pp * n + k] = c * apk - s * aqk;
                    A[qq * n + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < n; k++) {
                    double vkp = V[k * n + pp], vkq = V[k * n + qq];
                    V[k * n + pp] = c * vkp - s * vkq;
                    V[k * n + qq] = s * vkp + c * vkq;
                }
            }
        }
    }
}

// Least-squares plane (normalized, n_z >= 0) of selected points.
static void ref_plane_f64(const float *P, const uint8_t *sel, uint32_t n, double *pl)
{
    double m[3] = {0.0, 0.0, 0.0};
    uint32_t c = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (sel && !sel[i]) continue;
        for (int a = 0; a < 3; a++) m[a] += P[i * 4u + a];
        c++;
    }
    for (int a = 0; a < 3; a++) m[a] /= (double)c;
    double C[9] = {0.0};
    for (uint32_t i = 0u; i < n; i++) {
        if (sel && !sel[i]) continue;
        double d[3] = {P[i * 4u] - m[0], P[i * 4u + 1u] - m[1], P[i * 4u + 2u] - m[2]};
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) C[a * 3 + b] += d[a] * d[b];
        }
    }
    double V[9];
    jacobi_sym(C, V, 3);
    int k = 0;
    for (int a = 1; a < 3; a++) {
        if (C[a * 4] < C[k * 4]) k = a;
    }
    double nx = V[0 * 3 + k], ny = V[1 * 3 + k], nz = V[2 * 3 + k];
    double l = sqrt(nx * nx + ny * ny + nz * nz);
    nx /= l;
    ny /= l;
    nz /= l;
    if (nz < 0.0) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }
    pl[0] = nx;
    pl[1] = ny;
    pl[2] = nz;
    pl[3] = -(nx * m[0] + ny * m[1] + nz * m[2]);
}

// ---------------------------------------------------------------------------
// Scene generators shared by CPU and GPU checks
// ---------------------------------------------------------------------------

// Tilted ground z = a x + b y + c with 60% ground points (noise within
// +-tau/4) and 40% obstacles 1..3 m above it. truth[s*4] = normalized plane.
static void gen_ground(uint32_t ns, uint32_t np, uint32_t seed, float tau,
                       float *P, uint8_t *is_ground, double *truth)
{
    uint32_t rs = seed;
    for (uint32_t s = 0u; s < ns; s++) {
        double a = 0.2 * (rand_u(&rs) - 0.5), b = 0.2 * (rand_u(&rs) - 0.5);
        double c = 0.5 * (rand_u(&rs) - 0.5);
        double L = sqrt(a * a + b * b + 1.0);
        if (truth) {
            truth[s * 4 + 0] = -a / L;
            truth[s * 4 + 1] = -b / L;
            truth[s * 4 + 2] = 1.0 / L;
            truth[s * 4 + 3] = -c / L;
        }
        for (uint32_t i = 0u; i < np; i++) {
            float x = 40.0f * rand_u(&rs) - 20.0f, y = 40.0f * rand_u(&rs) - 20.0f;
            double z = a * x + b * y + c;
            int g = (i % 5u) >= 2u;
            if (g) z += (double)(0.25f * tau) * (double)(2.0f * rand_u(&rs) - 1.0f);
            else z += 1.0 + 2.0 * rand_u(&rs);
            float *q = P + ((size_t)s * np + i) * 4u;
            q[0] = x;
            q[1] = y;
            q[2] = (float)z;
            q[3] = rand_u(&rs);
            if (is_ground) is_ground[(size_t)s * np + i] = (uint8_t)g;
        }
    }
}

// Points on a noisy ellipsoidal shell plus brute-force k nearest neighbours
// (the point itself excluded).
static void gen_fpfh(uint32_t n, uint32_t K, uint32_t seed, float *P, uint32_t *nbr)
{
    uint32_t rs = seed;
    for (uint32_t i = 0u; i < n; i++) {
        float u = rand_u(&rs) * 6.2831853f, v = acosf(2.0f * rand_u(&rs) - 1.0f);
        float r = 1.0f + 0.05f * rand_n(&rs);
        P[i * 4u] = 2.0f * r * sinf(v) * cosf(u) + 3.0f;
        P[i * 4u + 1u] = 1.5f * r * sinf(v) * sinf(u) - 1.0f;
        P[i * 4u + 2u] = r * cosf(v) + 0.5f;
        P[i * 4u + 3u] = 0.0f;
    }
    float *d = (float *)malloc((size_t)n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            float dx = P[j * 4u] - P[i * 4u], dy = P[j * 4u + 1u] - P[i * 4u + 1u],
                  dz = P[j * 4u + 2u] - P[i * 4u + 2u];
            d[j] = (j == i) ? INFINITY : dx * dx + dy * dy + dz * dz;
        }
        for (uint32_t k = 0u; k < K; k++) {
            uint32_t best = 0u;
            for (uint32_t j = 1u; j < n; j++) {
                if (d[j] < d[best]) best = j;
            }
            nbr[i * K + k] = best;
            d[best] = INFINITY;
        }
    }
    free(d);
}

// NDT scene: a wavy surface sampled into a map, voxels built by the library;
// sources are the valid voxel means seen from pose (Rt, tt)^-1.
typedef struct ndt_scene {
    bm_lidar_ndt_params p;
    float *vox;
    float *src;
    double R[9], t[3];
} ndt_scene;

static int gen_ndt(ndt_scene *sc, uint32_t ns, uint32_t np, uint32_t seed,
                   double rot_scale, double tr_scale)
{
    memset(sc, 0, sizeof *sc);
    sc->p = bm_lidar_ndt_params_default(ns, np, 24u);
    sc->p.grid_x = 32u;
    sc->p.grid_y = 32u;
    sc->p.grid_z = 8u;
    sc->p.voxel_size = 1.0f;
    sc->p.origin_x = -16.0f;
    sc->p.origin_y = -16.0f;
    sc->p.origin_z = -4.0f;
    const uint32_t nm = 120000u;
    float *mp = (float *)malloc((size_t)nm * 16u);
    uint32_t rs = seed;
    for (uint32_t i = 0u; i < nm; i++) {
        float x = 32.0f * rand_u(&rs) - 16.0f, y = 32.0f * rand_u(&rs) - 16.0f;
        float z = 0.8f * sinf(0.35f * x) + 0.6f * cosf(0.3f * y);
        if (i % 4u == 0u) z += 1.5f * rand_u(&rs);
        else z += 0.05f * rand_n(&rs);
        mp[i * 4u] = x;
        mp[i * 4u + 1u] = y;
        mp[i * 4u + 2u] = z;
        mp[i * 4u + 3u] = 0.0f;
    }
    size_t nv = (size_t)sc->p.grid_x * sc->p.grid_y * sc->p.grid_z;
    sc->vox = (float *)malloc(nv * 48u);
    bm_status st = bm_cpu_lidar_ndt_build_map_f32(mp, nm, &sc->p, 6u, 0.01f, sc->vox);
    free(mp);
    if (st != BM_OK) return 0;
    uint32_t valid = 0u;
    for (size_t v = 0u; v < nv; v++) valid += sc->vox[v * 12u + 3u] == 1.0f;
    if (valid < np) return 0;
    sc->src = (float *)malloc((size_t)ns * np * 16u);
    for (uint32_t s = 0u; s < ns; s++) {
        double w[3] = {rot_scale * (rand_u(&rs) - 0.5), rot_scale * (rand_u(&rs) - 0.5),
                       rot_scale * (rand_u(&rs) - 0.5)};
        double R[9], t[3] = {tr_scale * (rand_u(&rs) - 0.5), tr_scale * (rand_u(&rs) - 0.5),
                             tr_scale * (rand_u(&rs) - 0.5)};
        rodrigues(w, R);
        if (s == 0u) {
            memcpy(sc->R, R, sizeof R);
            memcpy(sc->t, t, sizeof t);
        }
        uint32_t k = 0u;
        for (size_t v = 0u; v < nv && k < np; v++) {
            if (sc->vox[v * 12u + 3u] != 1.0f) continue;
            const float *mu = sc->vox + v * 12u;
            double d[3] = {mu[0] - t[0], mu[1] - t[1], mu[2] - t[2]};
            float *q = sc->src + ((size_t)s * np + k) * 4u;
            for (int a = 0; a < 3; a++) {
                q[a] = (float)(R[a] * d[0] + R[3 + a] * d[1] + R[6 + a] * d[2]);
            }
            q[3] = 0.0f;
            k++;
        }
    }
    return 1;
}

static void free_ndt(ndt_scene *sc)
{
    free(sc->vox);
    free(sc->src);
}

// GICP correspondences: tgt = R src + t, optional random SPD covariances.
static void gen_gicp(uint32_t ns, uint32_t np, uint32_t seed, float *src, float *tgt,
                     float *ca, float *cb, double *R0, double *t0, float outlier_frac)
{
    uint32_t rs = seed;
    for (uint32_t s = 0u; s < ns; s++) {
        double w[3] = {0.2 * (rand_u(&rs) - 0.5), 0.2 * (rand_u(&rs) - 0.5),
                       0.2 * (rand_u(&rs) - 0.5)};
        double R[9], t[3] = {rand_u(&rs) - 0.5, rand_u(&rs) - 0.5, 0.4 * (rand_u(&rs) - 0.5)};
        rodrigues(w, R);
        if (s == 0u) {
            memcpy(R0, R, sizeof R);
            memcpy(t0, t, sizeof t);
        }
        for (uint32_t i = 0u; i < np; i++) {
            size_t j = (size_t)s * np + i;
            float *ps = src + j * 4u, *pt = tgt + j * 4u;
            ps[0] = 20.0f * rand_u(&rs) - 10.0f;
            ps[1] = 20.0f * rand_u(&rs) - 10.0f;
            ps[2] = 4.0f * rand_u(&rs) - 2.0f;
            ps[3] = 0.0f;
            apply_rt(R, t, ps, pt);
            pt[3] = 0.0f;
            if (outlier_frac > 0.0f && rand_u(&rs) < outlier_frac) {
                float ox = rand_n(&rs), oy = rand_n(&rs), oz = rand_n(&rs);
                float ol = sqrtf(ox * ox + oy * oy + oz * oz) + 1.0e-6f;
                float mag = 5.0f + 10.0f * rand_u(&rs);
                pt[0] += mag * ox / ol;
                pt[1] += mag * oy / ol;
                pt[2] += mag * oz / ol;
            }
            if (ca) {
                float e = 0.01f + 0.05f * rand_u(&rs);
                float *c = ca + j * 6u;
                c[0] = 0.05f + e; c[1] = 0.01f; c[2] = 0.0f; c[3] = 0.04f + e; c[4] = 0.005f; c[5] = 0.002f + e;
            }
            if (cb) {
                float e = 0.01f + 0.05f * rand_u(&rs);
                float *c = cb + j * 6u;
                c[0] = 0.03f + e; c[1] = -0.01f; c[2] = 0.002f; c[3] = 0.05f + e; c[4] = 0.0f; c[5] = 0.003f + e;
            }
        }
    }
}

static void gen_pillar(uint32_t ns, uint32_t np, uint32_t C, uint32_t seed, float *P,
                       float *W, float *bn)
{
    uint32_t rs = seed;
    for (size_t i = 0u; i < (size_t)ns * np; i++) {
        P[i * 4u] = 90.0f * rand_u(&rs) - 45.0f;
        P[i * 4u + 1u] = 90.0f * rand_u(&rs) - 45.0f;
        P[i * 4u + 2u] = 8.0f * rand_u(&rs) - 4.0f;
        P[i * 4u + 3u] = rand_u(&rs);
    }
    for (uint32_t i = 0u; i < C * 9u; i++) W[i] = 0.6f * rand_u(&rs) - 0.3f;
    for (uint32_t c = 0u; c < C; c++) {
        bn[c * 5u + 0u] = 0.2f * rand_u(&rs) - 0.1f;
        bn[c * 5u + 1u] = 0.5f + rand_u(&rs);
        bn[c * 5u + 2u] = 0.2f * rand_u(&rs);
        bn[c * 5u + 3u] = 0.1f * rand_u(&rs);
        bn[c * 5u + 4u] = 0.5f + rand_u(&rs);
    }
}

// Pulses with K Gaussian echoes; truth[i*(1+3K)] holds the generating
// parameters (echoes sorted by mu).
static void gen_wave(uint32_t n, uint32_t S, uint32_t K, uint32_t seed, float *Y,
                     float *truth)
{
    uint32_t rs = seed;
    const uint32_t npar = 1u + 3u * K;
    for (uint32_t i = 0u; i < n; i++) {
        float th[13];
        th[0] = 0.2f + 0.3f * rand_u(&rs);
        float span = 0.6f * (float)S / (float)K;
        for (uint32_t k = 0u; k < K; k++) {
            th[1u + 3u * k] = 1.0f + 4.0f * rand_u(&rs);
            th[2u + 3u * k] = 0.2f * (float)S + span * ((float)k + 0.2f + 0.6f * rand_u(&rs));
            th[3u + 3u * k] = 1.5f + 1.5f * rand_u(&rs);
        }
        for (uint32_t t = 0u; t < S; t++) {
            double m = th[0];
            for (uint32_t k = 0u; k < K; k++) {
                double u = ((double)t - th[2u + 3u * k]) / th[3u + 3u * k];
                m += th[1u + 3u * k] * exp(-0.5 * u * u);
            }
            Y[(size_t)i * S + t] = (float)m;
        }
        if (truth) memcpy(truth + (size_t)i * npar, th, npar * sizeof(float));
    }
}

// ---------------------------------------------------------------------------
// Validation order: ARG > NONFINITE > RANGE
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    printf("  [cpu] ARG > NONFINITE > RANGE validation across all six pillars...\n");
    bm_lidar_ground_params gp = bm_lidar_ground_params_default(2u, 64u, 32u);
    CHECK(bm_lidar_ground_params_check(&gp) == BM_OK);
    CHECK(bm_lidar_ground_params_check(NULL) == BM_ERR_ARG);
    gp.n_points = 2u;
    CHECK(bm_lidar_ground_params_check(&gp) == BM_ERR_ARG);
    gp.n_points = 64u;
    gp.flags = 1u;
    gp.dist_thresh = NAN;
    CHECK(bm_lidar_ground_params_check(&gp) == BM_ERR_ARG);
    gp.flags = 0u;
    CHECK(bm_lidar_ground_params_check(&gp) == BM_ERR_NONFINITE);
    gp.dist_thresh = -1.0f;
    CHECK(bm_lidar_ground_params_check(&gp) == BM_ERR_RANGE);
    gp.dist_thresh = 1.0e-40f;
    CHECK(bm_lidar_ground_params_check(&gp) == BM_ERR_RANGE);
    gp.dist_thresh = 0.1f;
    gp.min_nz = 1.5f;
    CHECK(bm_lidar_ground_params_check(&gp) == BM_ERR_RANGE);
    gp.min_nz = 0.8f;

    float *P = (float *)calloc(2u * 64u * 4u, sizeof(float));
    float plane[8];
    gen_ground(2u, 64u, 11u, 0.1f, P, NULL, NULL);
    CHECK(bm_cpu_lidar_ground_f32(NULL, plane, NULL, NULL, NULL, &gp, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_lidar_ground_f32(P, (float *)P, NULL, NULL, NULL, &gp, NULL) == BM_ERR_ARG);
    gp.dist_thresh = NAN;
    CHECK(bm_cpu_lidar_ground_f32(P, NULL, NULL, NULL, NULL, &gp, NULL) == BM_ERR_ARG);
    gp.dist_thresh = 0.1f;
    P[5] = INFINITY;
    CHECK(bm_cpu_lidar_ground_f32(P, plane, NULL, NULL, NULL, &gp, NULL) == BM_ERR_NONFINITE);
    P[5] = 0.0f;
    // All points collinear: every hypothesis is degenerate -> RANGE.
    float *L = (float *)calloc(64u * 4u, sizeof(float));
    for (uint32_t i = 0u; i < 64u; i++) L[i * 4u] = (float)i;
    bm_lidar_ground_params gl = bm_lidar_ground_params_default(1u, 64u, 16u);
    CHECK(bm_cpu_lidar_ground_f32(L, plane, NULL, NULL, NULL, &gl, NULL) == BM_ERR_RANGE);
    free(L);

    bm_lidar_fpfh_params fp = bm_lidar_fpfh_params_default(16u, 4u);
    CHECK(bm_lidar_fpfh_params_check(&fp) == BM_OK);
    fp.k = 65u;
    CHECK(bm_lidar_fpfh_params_check(&fp) == BM_ERR_ARG);
    fp.k = 4u;
    fp.view_y = NAN;
    CHECK(bm_lidar_fpfh_params_check(&fp) == BM_ERR_NONFINITE);
    fp.view_y = 0.0f;
    float fpts[64];
    uint32_t nbr[64];
    float no[64], fh[16 * 33];
    gen_fpfh(16u, 4u, 5u, fpts, nbr);
    nbr[7] = 99u;
    CHECK(bm_cpu_lidar_fpfh_f32(fpts, nbr, no, fh, NULL, &fp, NULL) == BM_ERR_RANGE);
    fpts[13] = NAN;
    CHECK(bm_cpu_lidar_fpfh_f32(fpts, nbr, no, fh, NULL, &fp, NULL) == BM_ERR_NONFINITE);
    CHECK(bm_cpu_lidar_fpfh_f32(fpts, nbr, fpts, fh, NULL, &fp, NULL) == BM_ERR_ARG);

    bm_lidar_ndt_params np = bm_lidar_ndt_params_default(1u, 8u, 4u);
    CHECK(bm_lidar_ndt_params_check(&np) == BM_OK);
    np.grid_x = 0u;
    CHECK(bm_lidar_ndt_params_check(&np) == BM_ERR_ARG);
    np.grid_x = 64u;
    np.d2 = -1.0f;
    CHECK(bm_lidar_ndt_params_check(&np) == BM_ERR_RANGE);
    np.voxel_size = NAN;
    CHECK(bm_lidar_ndt_params_check(&np) == BM_ERR_NONFINITE);
    np.voxel_size = 1.0f;
    np.d2 = 1.0f;
    np.voxel_size = 1.0e37f;
    CHECK(bm_lidar_ndt_params_check(&np) == BM_ERR_RANGE);
    np.voxel_size = 1.0f;
    np.grid_x = 4u;
    np.grid_y = 4u;
    np.grid_z = 4u;
    np.origin_x = np.origin_y = np.origin_z = -2.0f;
    float vox[64 * 12];
    memset(vox, 0, sizeof vox);
    float npts[32], pose[12];
    memset(npts, 0, sizeof npts);
    vox[3] = 0.5f;
    CHECK(bm_cpu_lidar_ndt_f32(npts, vox, NULL, pose, NULL, &np, NULL) == BM_ERR_RANGE);
    npts[2] = NAN;
    CHECK(bm_cpu_lidar_ndt_f32(npts, vox, NULL, pose, NULL, &np, NULL) == BM_ERR_NONFINITE);

    bm_lidar_gicp_params gq = bm_lidar_gicp_params_default(1u, 8u, 4u);
    CHECK(bm_lidar_gicp_params_check(&gq) == BM_OK);
    gq.robust = 3u;
    CHECK(bm_lidar_gicp_params_check(&gq) == BM_ERR_ARG);
    gq.robust = BM_LIDAR_ROBUST_HUBER;
    gq.robust_k = -2.0f;
    CHECK(bm_lidar_gicp_params_check(&gq) == BM_ERR_RANGE);
    gq.robust_k = INFINITY;
    CHECK(bm_lidar_gicp_params_check(&gq) == BM_ERR_NONFINITE);
    gq.robust_k = 1.0f;

    bm_lidar_pillar_params pp = bm_lidar_pillar_params_default(1u, 64u, 4u);
    CHECK(bm_lidar_pillar_params_check(&pp) == BM_OK);
    pp.grid_w = 2048u;
    CHECK(bm_lidar_pillar_params_check(&pp) == BM_ERR_ARG);
    pp.grid_w = 128u;
    pp.z_max = -10.0f;
    CHECK(bm_lidar_pillar_params_check(&pp) == BM_ERR_RANGE);
    pp.z_max = 3.0f;
    float pts[256], W[36], bn[20];
    gen_pillar(1u, 64u, 4u, 9u, pts, W, bn);
    float *bev = (float *)malloc(4u * 128u * 128u * 4u);
    bn[9] = -1.0f;
    CHECK(bm_cpu_lidar_pillar_f32(pts, W, bn, bev, NULL, NULL, &pp, NULL) == BM_ERR_RANGE);
    W[3] = NAN;
    CHECK(bm_cpu_lidar_pillar_f32(pts, W, bn, bev, NULL, NULL, &pp, NULL) == BM_ERR_NONFINITE);
    free(bev);

    bm_lidar_waveform_params wp = bm_lidar_waveform_params_default(2u, 32u, 2u);
    CHECK(bm_lidar_waveform_params_check(&wp) == BM_OK);
    wp.n_echoes = 5u;
    CHECK(bm_lidar_waveform_params_check(&wp) == BM_ERR_ARG);
    wp.n_echoes = 2u;
    wp.sigma_min = 5.0f;
    CHECK(bm_lidar_waveform_params_check(&wp) == BM_ERR_RANGE);
    wp.sigma_min = 0.25f;
    float Y[64], init[14], out[14];
    gen_wave(2u, 32u, 2u, 3u, Y, init);
    init[1] = -1.0f;
    CHECK(bm_cpu_lidar_waveform_f32(Y, init, out, NULL, &wp, NULL) == BM_ERR_RANGE);
    Y[40] = NAN;
    CHECK(bm_cpu_lidar_waveform_f32(Y, init, out, NULL, &wp, NULL) == BM_ERR_NONFINITE);
    CHECK(bm_cpu_lidar_waveform_f32(Y, init, Y, NULL, &wp, NULL) == BM_ERR_ARG);
    free(P);
}

// ---------------------------------------------------------------------------
// Pillar 1: ground plane proofs
// ---------------------------------------------------------------------------

static void test_cpu_ground(void)
{
    printf("  [cpu] ground: tilted recovery, |n| = 1, equivariance, PCA parity, 1T==10T...\n");
    const uint32_t ns = 4u, np = 8192u;
    const float tau = 0.1f;
    float *P = (float *)malloc((size_t)ns * np * 16u);
    uint8_t *g = (uint8_t *)malloc((size_t)ns * np);
    double truth[16];
    gen_ground(ns, np, 0x2040u, tau, P, g, truth);
    bm_lidar_ground_params gp = bm_lidar_ground_params_default(ns, np, 256u);
    gp.dist_thresh = tau;
    gp.n_refine = 3u;
    float plane[16], diag[16];
    float *h = (float *)malloc((size_t)ns * np * 4u);
    uint32_t *lab = (uint32_t *)malloc((size_t)ns * np * 4u);
    bm_lidar_info info;
    CHECK(bm_cpu_lidar_ground_f32(P, plane, h, lab, diag, &gp, &info) == BM_OK);
    uint32_t bad = 0u;
    for (uint32_t s = 0u; s < ns; s++) {
        double ref[4];
        ref_plane_f64(P + (size_t)s * np * 4u, g + (size_t)s * np, np, ref);
        double e = 0.0, et = 0.0;
        for (int k = 0; k < 4; k++) {
            e = fmax(e, fabs(plane[s * 4 + k] - ref[k]));
            et = fmax(et, fabs(plane[s * 4 + k] - truth[s * 4 + k]));
        }
        CHECK(e < 1.0e-5);
        CHECK(et < 1.0e-3);
        double nn = sqrt((double)plane[s * 4] * plane[s * 4] + (double)plane[s * 4 + 1] * plane[s * 4 + 1] +
                         (double)plane[s * 4 + 2] * plane[s * 4 + 2]);
        CHECK(fabs(nn - 1.0) < 1.0e-6);
        CHECK(plane[s * 4 + 2] > 0.0f);
        for (uint32_t i = 0u; i < np; i++) bad += lab[(size_t)s * np + i] != g[(size_t)s * np + i];
        CHECK(diag[s * 4 + 0] >= 0.59f * np && diag[s * 4 + 0] <= 0.61f * np);
        CHECK(diag[s * 4 + 3] < 1.0e-3f);
    }
    CHECK(bad == 0u);
    CHECK(info.cpu_items == ns && info.output_rms > 0.0 && info.output_peak > 1.0);

    // Rigid transform equivariance (rotation keeps the normal inside the prior).
    double w[3] = {0.05, -0.03, 0.4}, R[9], t[3] = {3.0, -2.0, 0.5};
    rodrigues(w, R);
    float *Q = (float *)malloc((size_t)ns * np * 16u);
    for (size_t i = 0u; i < (size_t)ns * np; i++) {
        apply_rt(R, t, P + i * 4u, Q + i * 4u);
        Q[i * 4u + 3u] = P[i * 4u + 3u];
    }
    float plane2[16];
    CHECK(bm_cpu_lidar_ground_f32(Q, plane2, NULL, NULL, NULL, &gp, NULL) == BM_OK);
    for (uint32_t s = 0u; s < ns; s++) {
        double n2[3], e = 0.0;
        for (int a = 0; a < 3; a++) {
            n2[a] = R[a * 3] * plane[s * 4] + R[a * 3 + 1] * plane[s * 4 + 1] + R[a * 3 + 2] * plane[s * 4 + 2];
            e = fmax(e, fabs(n2[a] - plane2[s * 4 + a]));
        }
        double d2 = plane[s * 4 + 3] - (n2[0] * t[0] + n2[1] * t[1] + n2[2] * t[2]);
        CHECK(e < 1.0e-5);
        CHECK(fabs(d2 - plane2[s * 4 + 3]) < 1.0e-5);
    }

    // Zero-outlier PCA parity: every point within the band.
    float *Z = (float *)malloc((size_t)np * 16u);
    uint32_t rs = 77u;
    for (uint32_t i = 0u; i < np; i++) {
        float x = 30.0f * rand_u(&rs) - 15.0f, y = 30.0f * rand_u(&rs) - 15.0f;
        Z[i * 4u] = x;
        Z[i * 4u + 1u] = y;
        Z[i * 4u + 2u] = 0.05f * x + 0.02f * y + 1.0f + 0.01f * (2.0f * rand_u(&rs) - 1.0f);
        Z[i * 4u + 3u] = 0.0f;
    }
    bm_lidar_ground_params gz = bm_lidar_ground_params_default(1u, np, 64u);
    gz.dist_thresh = 0.5f;
    float pz[4];
    CHECK(bm_cpu_lidar_ground_f32(Z, pz, NULL, NULL, NULL, &gz, NULL) == BM_OK);
    double rz[4];
    ref_plane_f64(Z, NULL, np, rz);
    for (int k = 0; k < 4; k++) CHECK(fabs(pz[k] - rz[k]) < 1.0e-5);

    // 1T == 10T bit-identical.
    float plane1[16];
    float *h1 = (float *)malloc((size_t)ns * np * 4u);
    gp.threads = 1u;
    CHECK(bm_cpu_lidar_ground_f32(P, plane1, h1, NULL, NULL, &gp, NULL) == BM_OK);
    CHECK(memcmp(plane1, plane, sizeof plane1) == 0);
    CHECK(memcmp(h1, h, (size_t)ns * np * 4u) == 0);
    free(h1);
    free(Z);
    free(Q);
    free(lab);
    free(h);
    free(g);
    free(P);
}

// ---------------------------------------------------------------------------
// Pillar 2: normals + FPFH proofs (double reference)
// ---------------------------------------------------------------------------

static void ref_normal_f64(const float *P, const uint32_t *nbr, uint32_t K, uint32_t i,
                           const float *view, double *nv, double *curv)
{
    uint32_t ix[65];
    ix[0] = i;
    for (uint32_t k = 0u; k < K; k++) {
        uint32_t v = nbr[i * K + k], m2 = k + 1u;
        while (m2 > 0u && ix[m2 - 1u] > v) {
            ix[m2] = ix[m2 - 1u];
            m2--;
        }
        ix[m2] = v;
    }
    double m[3] = {0.0, 0.0, 0.0};
    for (uint32_t k = 0u; k <= K; k++) {
        for (int a = 0; a < 3; a++) m[a] += P[ix[k] * 4u + a];
    }
    for (int a = 0; a < 3; a++) m[a] /= (double)(K + 1u);
    double C[9] = {0.0};
    for (uint32_t k = 0u; k <= K; k++) {
        uint32_t j = ix[k];
        double d[3] = {P[j * 4u] - m[0], P[j * 4u + 1u] - m[1], P[j * 4u + 2u] - m[2]};
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) C[a * 3 + b] += d[a] * d[b] / (double)(K + 1u);
        }
    }
    double V[9];
    jacobi_sym(C, V, 3);
    double l[3] = {C[0], C[4], C[8]};
    int k0 = 0;
    for (int a = 1; a < 3; a++) {
        if (l[a] < l[k0]) k0 = a;
    }
    for (int a = 0; a < 3; a++) nv[a] = V[a * 3 + k0];
    double vd = nv[0] * (view[0] - P[i * 4u]) + nv[1] * (view[1] - P[i * 4u + 1u]) +
                nv[2] * (view[2] - P[i * 4u + 2u]);
    if (vd < 0.0) {
        for (int a = 0; a < 3; a++) nv[a] = -nv[a];
    }
    double s = fmax(l[0], 0.0) + fmax(l[1], 0.0) + fmax(l[2], 0.0);
    *curv = s > 0.0 ? fmax(l[k0], 0.0) / s : 0.0;
}

// Pure-double FPFH. *margin receives the smallest distance of any pair
// feature to an interior bin edge or of |a1| to |a2| (the source swap).
static void ref_fpfh_f64(const float *P, const uint32_t *nbr, uint32_t n, uint32_t K,
                         const float *view, double *out, double *margin)
{
    double *nv = (double *)malloc(n * 3u * sizeof(double));
    double *sp = (double *)calloc((size_t)n * 33u, sizeof(double));
    double mg = INFINITY;
    for (uint32_t i = 0u; i < n; i++) {
        double c;
        ref_normal_f64(P, nbr, K, i, view, nv + i * 3u, &c);
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t hist[33] = {0}, valid = 0u;
        for (uint32_t k = 0u; k < K; k++) {
            uint32_t j = nbr[i * K + k];
            if (j == i) continue;
            double d[3] = {P[j * 4u] - (double)P[i * 4u], P[j * 4u + 1u] - (double)P[i * 4u + 1u],
                           P[j * 4u + 2u] - (double)P[i * 4u + 2u]};
            double f4 = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if (!(f4 > 0.0)) continue;
            const double *n1 = nv + i * 3u, *n2 = nv + j * 3u;
            double a1 = (n1[0] * d[0] + n1[1] * d[1] + n1[2] * d[2]) / f4;
            double a2 = (n2[0] * d[0] + n2[1] * d[1] + n2[2] * d[2]) / f4;
            if (fabs(a1) != fabs(a2)) mg = fmin(mg, fabs(fabs(a1) - fabs(a2)));
            const double *sn = n1, *tn = n2;
            double f3 = a1;
            if (fabs(a1) < fabs(a2)) {
                sn = n2;
                tn = n1;
                for (int a = 0; a < 3; a++) d[a] = -d[a];
                f3 = -a2;
            }
            double v[3] = {d[1] * sn[2] - d[2] * sn[1], d[2] * sn[0] - d[0] * sn[2], d[0] * sn[1] - d[1] * sn[0]};
            double vn = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            if (!(vn > 0.0)) continue;
            for (int a = 0; a < 3; a++) v[a] /= vn;
            double w[3] = {sn[1] * v[2] - sn[2] * v[1], sn[2] * v[0] - sn[0] * v[2], sn[0] * v[1] - sn[1] * v[0]};
            double f2 = v[0] * tn[0] + v[1] * tn[1] + v[2] * tn[2];
            double f1 = atan2(w[0] * tn[0] + w[1] * tn[1] + w[2] * tn[2], sn[0] * tn[0] + sn[1] * tn[1] + sn[2] * tn[2]);
            double tv[3] = {(f1 + M_PI) / (2.0 * M_PI) * 11.0, (f2 + 1.0) * 0.5 * 11.0, (f3 + 1.0) * 0.5 * 11.0};
            for (int a = 0; a < 3; a++) {
                double fr = tv[a] - floor(tv[a]);
                if (tv[a] > 0.5 && tv[a] < 10.5) mg = fmin(mg, fmin(fr, 1.0 - fr));
                int b = (int)floor(tv[a]);
                b = b < 0 ? 0 : (b > 10 ? 10 : b);
                hist[a * 11 + b]++;
            }
            valid++;
        }
        for (int b = 0; b < 33; b++) sp[i * 33u + (uint32_t)b] = valid ? hist[b] * (100.0 / valid) : 0.0;
    }
    for (uint32_t i = 0u; i < n; i++) {
        double h[33] = {0};
        uint32_t valid = 0u;
        for (uint32_t k = 0u; k < K; k++) {
            uint32_t j = nbr[i * K + k];
            if (j == i) continue;
            double dx = P[j * 4u] - (double)P[i * 4u], dy = P[j * 4u + 1u] - (double)P[i * 4u + 1u],
                   dz = P[j * 4u + 2u] - (double)P[i * 4u + 2u];
            double d = sqrt(dx * dx + dy * dy + dz * dz);
            if (!(d > 0.0)) continue;
            for (int b = 0; b < 33; b++) h[b] += sp[j * 33u + (uint32_t)b] / d;
            valid++;
        }
        for (int b = 0; b < 33; b++) h[b] = sp[i * 33u + (uint32_t)b] + (valid ? h[b] / valid : 0.0);
        for (int g = 0; g < 3; g++) {
            double t = 0.0;
            for (int b = 0; b < 11; b++) t += h[g * 11 + b];
            for (int b = 0; b < 11; b++) out[i * 33u + (uint32_t)(g * 11 + b)] = t > 0.0 ? h[g * 11 + b] / t * 100.0 : h[g * 11 + b];
        }
    }
    *margin = mg;
    free(sp);
    free(nv);
}

static void test_cpu_fpfh(void)
{
    printf("  [cpu] fpfh: planar normals, sphere alignment, SE(3) invariance, sums, double parity...\n");
    // Planar grid: normals = +-n_plane, curvature 0.
    const uint32_t gw = 24u, n0 = gw * gw, K0 = 8u;
    float *P = (float *)malloc(n0 * 16u);
    uint32_t *nb = (uint32_t *)malloc(n0 * K0 * 4u);
    const double pn[3] = {-0.2 / sqrt(1.05), -0.1 / sqrt(1.05), 1.0 / sqrt(1.05)};
    uint32_t rs = 5u;
    for (uint32_t i = 0u; i < n0; i++) {
        float x = (float)(i % gw) * 0.1f + 0.02f * rand_u(&rs);
        float y = (float)(i / gw) * 0.1f + 0.02f * rand_u(&rs);
        P[i * 4u] = x;
        P[i * 4u + 1u] = y;
        P[i * 4u + 2u] = 0.2f * x + 0.1f * y + 1.0f;
        P[i * 4u + 3u] = 0.0f;
    }
    for (uint32_t i = 0u; i < n0; i++) {
        int gx = (int)(i % gw), gy = (int)(i / gw), c = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                int x = gx + dx, y = gy + dy;
                if (x < 0 || x >= (int)gw) x = gx - dx;
                if (y < 0 || y >= (int)gw) y = gy - dy;
                nb[i * K0 + (uint32_t)c++] = (uint32_t)(y * (int)gw + x);
            }
        }
    }
    bm_lidar_fpfh_params fp = bm_lidar_fpfh_params_default(n0, K0);
    fp.view_z = 50.0f;
    float *no = (float *)malloc(n0 * 16u), *fh = (float *)malloc(n0 * 33u * 4u);
    bm_lidar_info info;
    CHECK(bm_cpu_lidar_fpfh_f32(P, nb, no, fh, NULL, &fp, &info) == BM_OK);
    double ne = 0.0, ce = 0.0, se = 0.0;
    for (uint32_t i = 0u; i < n0; i++) {
        for (int a = 0; a < 3; a++) ne = fmax(ne, fabs(no[i * 4u + a] - pn[a]));
        ce = fmax(ce, fabs(no[i * 4u + 3u]));
        for (int gsub = 0; gsub < 3; gsub++) {
            double s = 0.0;
            for (int b = 0; b < 11; b++) s += fh[i * 33u + (uint32_t)(gsub * 11 + b)];
            se = fmax(se, fabs(s - 100.0));
        }
    }
    CHECK(ne < 1.0e-6);
    CHECK(ce < 1.0e-6);
    CHECK(se < 1.0e-3);
    free(fh);
    free(no);
    free(nb);
    free(P);

    // Spherical shell: each centre has an evenly spaced ring of neighbours
    // on the sphere, so its PCA normal must be radial.
    const uint32_t nc = 64u, Kr = 8u, ns = nc * (Kr + 1u);
    P = (float *)malloc(ns * 16u);
    nb = (uint32_t *)malloc(ns * Kr * 4u);
    rs = 17u;
    const double cen[3] = {1.0, -2.0, 3.0}, rad = 5.0, alpha = 0.06;
    for (uint32_t c = 0u; c < nc; c++) {
        double z = 2.0 * rand_u(&rs) - 1.0, ph = 6.283185307179586 * rand_u(&rs);
        double r = sqrt(1.0 - z * z);
        double d[3] = {r * cos(ph), r * sin(ph), z};
        double a[3] = {fabs(d[0]) < 0.9 ? 1.0 : 0.0, fabs(d[0]) < 0.9 ? 0.0 : 1.0, 0.0};
        double e1[3] = {a[1] * d[2] - a[2] * d[1], a[2] * d[0] - a[0] * d[2], a[0] * d[1] - a[1] * d[0]};
        double l1 = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
        for (int k = 0; k < 3; k++) e1[k] /= l1;
        double e2[3] = {d[1] * e1[2] - d[2] * e1[1], d[2] * e1[0] - d[0] * e1[2], d[0] * e1[1] - d[1] * e1[0]};
        uint32_t base = c * (Kr + 1u);
        for (int k = 0; k < 3; k++) P[base * 4u + (uint32_t)k] = (float)(cen[k] + rad * d[k]);
        P[base * 4u + 3u] = 0.0f;
        for (uint32_t j = 0u; j < Kr; j++) {
            double ang = 6.283185307179586 * j / Kr;
            double dir[3];
            for (int k = 0; k < 3; k++) {
                dir[k] = cos(alpha) * d[k] + sin(alpha) * (cos(ang) * e1[k] + sin(ang) * e2[k]);
            }
            uint32_t idx = base + 1u + j;
            for (int k = 0; k < 3; k++) P[idx * 4u + (uint32_t)k] = (float)(cen[k] + rad * dir[k]);
            P[idx * 4u + 3u] = 0.0f;
            nb[base * Kr + j] = idx;
            nb[idx * Kr + 0u] = base;
            uint32_t q = 1u;
            for (uint32_t m = 0u; m < Kr && q < Kr; m++) {
                if (m != j) nb[idx * Kr + q++] = base + 1u + m;
            }
        }
    }
    fp = bm_lidar_fpfh_params_default(ns, Kr);
    fp.view_x = 1.0f;
    fp.view_y = -2.0f;
    fp.view_z = 3.0f;
    no = (float *)malloc(ns * 16u);
    fh = (float *)malloc(ns * 33u * 4u);
    CHECK(bm_cpu_lidar_fpfh_f32(P, nb, no, fh, NULL, &fp, NULL) == BM_OK);
    double ae = 0.0;
    for (uint32_t c = 0u; c < nc; c++) {
        uint32_t i = c * (Kr + 1u);
        double r[3] = {P[i * 4u] - cen[0], P[i * 4u + 1u] - cen[1], P[i * 4u + 2u] - cen[2]};
        double l = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        double dot = 0.0;
        for (int a = 0; a < 3; a++) dot += no[i * 4u + a] * r[a] / l;
        ae = fmax(ae, 1.0 - fabs(dot));
    }
    CHECK(ae < 1.0e-4);
    free(fh);
    free(no);
    free(nb);
    free(P);

    // SE(3) invariance, histogram sums, double parity of normals, 1T == 10T.
    // Seeds are drawn until every pair feature sits at least 2e-4 bin widths
    // from an edge, so float rounding of a rigidly moved cloud cannot flip a
    // bin.
    const uint32_t n = 160u, K = 8u;
    P = (float *)malloc(n * 16u);
    nb = (uint32_t *)malloc(n * K * 4u);
    const float view[3] = {3.0f, -1.0f, 0.5f};
    double *rfh = (double *)malloc(n * 33u * sizeof(double));
    double margin = 0.0;
    for (uint32_t seed = 0x204u; seed < 0x204u + 64u; seed++) {
        gen_fpfh(n, K, seed, P, nb);
        ref_fpfh_f64(P, nb, n, K, view, rfh, &margin);
        if (margin >= 2.0e-4) break;
    }
    CHECK(margin >= 2.0e-4);
    fp = bm_lidar_fpfh_params_default(n, K);
    fp.view_x = 3.0f;
    fp.view_y = -1.0f;
    fp.view_z = 0.5f;
    no = (float *)malloc(n * 16u);
    fh = (float *)malloc(n * 33u * 4u);
    float *dg = (float *)malloc(n * 16u);
    CHECK(bm_cpu_lidar_fpfh_f32(P, nb, no, fh, dg, &fp, &info) == BM_OK);
    double fe = 0.0;
    for (uint32_t i = 0u; i < n * 33u; i++) fe = fmax(fe, fabs(fh[i] - rfh[i]));
    CHECK(fe < 1.0e-5 * 100.0);
    double pe = 0.0, cue = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double rn[3], rc;
        ref_normal_f64(P, nb, K, i, view, rn, &rc);
        for (int a = 0; a < 3; a++) pe = fmax(pe, fabs(no[i * 4u + a] - rn[a]));
        cue = fmax(cue, fabs(no[i * 4u + 3u] - rc));
    }
    CHECK(pe < 1.0e-5);
    CHECK(cue < 1.0e-5);
    double w[3] = {0.3, -0.2, 0.7}, R[9], t[3] = {-4.0, 2.5, 1.0};
    rodrigues(w, R);
    float *Q = (float *)malloc(n * 16u);
    for (uint32_t i = 0u; i < n; i++) {
        apply_rt(R, t, P + i * 4u, Q + i * 4u);
        Q[i * 4u + 3u] = 0.0f;
    }
    float vq[4] = {view[0], view[1], view[2], 0.0f}, vr[4];
    apply_rt(R, t, vq, vr);
    bm_lidar_fpfh_params fq = fp;
    fq.view_x = vr[0];
    fq.view_y = vr[1];
    fq.view_z = vr[2];
    float *fh2 = (float *)malloc(n * 33u * 4u), *no2 = (float *)malloc(n * 16u);
    CHECK(bm_cpu_lidar_fpfh_f32(Q, nb, no2, fh2, NULL, &fq, NULL) == BM_OK);
    CHECK(max_abs_diff(fh, fh2, n * 33u) < 1.0e-5 * 100.0);
    double ninv = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        for (int a = 0; a < 3; a++) {
            double rn = R[a * 3] * no[i * 4u] + R[a * 3 + 1] * no[i * 4u + 1u] + R[a * 3 + 2] * no[i * 4u + 2u];
            ninv = fmax(ninv, fabs(rn - no2[i * 4u + a]));
        }
    }
    CHECK(ninv < 1.0e-5);
    double sum_err = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        for (int gsub = 0; gsub < 3; gsub++) {
            double s = 0.0;
            for (int b = 0; b < 11; b++) s += fh[i * 33u + (uint32_t)(gsub * 11 + b)];
            sum_err = fmax(sum_err, fabs(s - 100.0));
        }
        CHECK(dg[i * 4u + 3u] == (float)K);
    }
    CHECK(sum_err < 1.0e-3);
    CHECK(info.aux_count == 0u && info.output_rms > 0.0);
    fp.threads = 1u;
    float *fh1 = (float *)malloc(n * 33u * 4u), *no1 = (float *)malloc(n * 16u);
    CHECK(bm_cpu_lidar_fpfh_f32(P, nb, no1, fh1, NULL, &fp, NULL) == BM_OK);
    CHECK(memcmp(fh1, fh, n * 33u * 4u) == 0 && memcmp(no1, no, n * 16u) == 0);
    free(no1);
    free(fh1);
    free(no2);
    free(fh2);
    free(Q);
    free(rfh);
    free(dg);
    free(fh);
    free(no);
    free(nb);
    free(P);
}

// ---------------------------------------------------------------------------
// Pillars 3 & 4: NDT and GICP proofs
// ---------------------------------------------------------------------------

static void se3_exp_left(const double *xi, const double *R, const double *t, double *Rn,
                         double *tn)
{
    double E[9];
    rodrigues(xi, E);
    double th2 = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2], th = sqrt(th2);
    double B = th2 < 1.0e-12 ? 0.5 : (1.0 - cos(th)) / th2;
    double C = th2 < 1.0e-12 ? 1.0 / 6.0 : (th - sin(th)) / (th2 * th);
    double K[9] = {0.0, -xi[2], xi[1], xi[2], 0.0, -xi[0], -xi[1], xi[0], 0.0};
    double V[9];
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            double k2 = 0.0;
            for (int c = 0; c < 3; c++) k2 += K[a * 3 + c] * K[c * 3 + b];
            V[a * 3 + b] = (a == b ? 1.0 : 0.0) + B * K[a * 3 + b] + C * k2;
        }
    }
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            Rn[a * 3 + b] = E[a * 3] * R[b] + E[a * 3 + 1] * R[3 + b] + E[a * 3 + 2] * R[6 + b];
        }
        tn[a] = E[a * 3] * t[0] + E[a * 3 + 1] * t[1] + E[a * 3 + 2] * t[2] +
                V[a * 3] * xi[3] + V[a * 3 + 1] * xi[4] + V[a * 3 + 2] * xi[5];
    }
}

static double ndt_score_f64(const float *P, uint32_t n, const float *vox,
                            const bm_lidar_ndt_params *p, const double *R, const double *t)
{
    double sc = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double q[3];
        for (int a = 0; a < 3; a++) {
            q[a] = R[a * 3] * P[i * 4u] + R[a * 3 + 1] * P[i * 4u + 1u] + R[a * 3 + 2] * P[i * 4u + 2u] + t[a];
        }
        double fx = (q[0] - p->origin_x) / p->voxel_size, fy = (q[1] - p->origin_y) / p->voxel_size,
               fz = (q[2] - p->origin_z) / p->voxel_size;
        if (!(fx >= 0.0 && fx < p->grid_x && fy >= 0.0 && fy < p->grid_y && fz >= 0.0 && fz < p->grid_z)) continue;
        const float *v = vox + (((size_t)(uint32_t)fz * p->grid_y + (uint32_t)fy) * p->grid_x + (uint32_t)fx) * 12u;
        if (v[3] == 0.0f) continue;
        double r[3] = {q[0] - v[0], q[1] - v[1], q[2] - v[2]};
        double S[9] = {v[4], v[5], v[6], v[5], v[7], v[8], v[6], v[8], v[9]};
        double m = 0.0;
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) m += r[a] * S[a * 3 + b] * r[b];
        }
        double ex = -0.5 * m;
        if (ex < -87.0) continue;
        sc -= exp(ex);
    }
    return sc;
}

static void test_cpu_ndt(void)
{
    printf("  [cpu] ndt: SE(3) recovery, identity fixed point, FD gradient, SO(3), 1T==10T...\n");
    ndt_scene sc;
    CHECK(gen_ndt(&sc, 3u, 2048u, 0x204ADu, 0.02, 0.2));
    bm_lidar_ndt_params p = sc.p;
    p.n_iters = 30u;
    float pose[36], diag[12];
    bm_lidar_info info;
    CHECK(bm_cpu_lidar_ndt_f32(sc.src, sc.vox, NULL, pose, diag, &p, &info) == BM_OK);
    CHECK(pose_err(pose, sc.R, sc.t) < 1.0e-4);
    for (uint32_t s = 0u; s < 3u; s++) CHECK(ortho_err(pose + s * 12u) < 1.0e-6);
    CHECK(info.iters_used == 30u && info.output_rms > 0.0);

    // Identity fixed point: sources exactly at the voxel means.
    size_t nv = (size_t)p.grid_x * p.grid_y * p.grid_z;
    float *mu = (float *)malloc(2048u * 16u);
    uint32_t k = 0u;
    for (size_t v = 0u; v < nv && k < 2048u; v++) {
        if (sc.vox[v * 12u + 3u] != 1.0f) continue;
        memcpy(mu + k * 4u, sc.vox + v * 12u, 3u * sizeof(float));
        mu[k * 4u + 3u] = 0.0f;
        k++;
    }
    bm_lidar_ndt_params p1 = p;
    p1.n_scans = 1u;
    p1.n_iters = 1u;
    CHECK(bm_cpu_lidar_ndt_f32(mu, sc.vox, NULL, pose, diag, &p1, NULL) == BM_OK);
    const double I3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, Z3[3] = {0, 0, 0};
    CHECK(pose_err(pose, I3, Z3) < 1.0e-6);
    CHECK(diag[3] < 1.0e-6f);

    // Analytical gradient vs central differences of an independent double score.
    uint32_t rs = 99u;
    for (uint32_t i = 0u; i < k; i++) {
        for (int a = 0; a < 3; a++) mu[i * 4u + a] += 0.08f * (2.0f * rand_u(&rs) - 1.0f);
    }
    double w[3] = {0.004, -0.003, 0.002}, R[9], t[3] = {0.03, -0.02, 0.01};
    rodrigues(w, R);
    float pf[12];
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) pf[a * 4 + b] = (float)R[a * 3 + b];
        pf[a * 4 + 3] = (float)t[a];
    }
    double Rd[9], td[3];
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) Rd[a * 3 + b] = pf[a * 4 + b];
        td[a] = pf[a * 4 + 3];
    }
    double score, grad[6], hess[36];
    uint32_t matched = 0u;
    CHECK(bm_cpu_lidar_ndt_eval_f32(mu, sc.vox, pf, &p1, &score, grad, hess, &matched) == BM_OK);
    CHECK(fabs(score - ndt_score_f64(mu, k, sc.vox, &p1, Rd, td)) < 1.0e-9 * (1.0 + fabs(score)));
    double gmax = 0.0, gerr = 0.0;
    for (int e = 0; e < 6; e++) {
        double xi[6] = {0, 0, 0, 0, 0, 0}, Ra[9], ta[3], Rb[9], tb[3];
        const double hstep = 1.0e-6;
        xi[e] = hstep;
        se3_exp_left(xi, Rd, td, Ra, ta);
        xi[e] = -hstep;
        se3_exp_left(xi, Rd, td, Rb, tb);
        double fd = (ndt_score_f64(mu, k, sc.vox, &p1, Ra, ta) - ndt_score_f64(mu, k, sc.vox, &p1, Rb, tb)) /
                    (2.0 * hstep);
        gmax = fmax(gmax, fabs(grad[e]));
        gerr = fmax(gerr, fabs(fd - grad[e]));
    }
    CHECK(gmax > 1.0e-3);
    CHECK(gerr < 1.0e-4 * gmax);
    for (int a = 0; a < 6; a++) {
        for (int b = 0; b < 6; b++) CHECK(fabs(hess[a * 6 + b] - hess[b * 6 + a]) <= 1.0e-9 * (1.0 + fabs(hess[a * 6 + b])));
    }

    p.threads = 1u;
    float pose1[36];
    CHECK(bm_cpu_lidar_ndt_f32(sc.src, sc.vox, NULL, pose1, NULL, &p, NULL) == BM_OK);
    p.threads = 0u;
    CHECK(bm_cpu_lidar_ndt_f32(sc.src, sc.vox, NULL, pose, NULL, &p, NULL) == BM_OK);
    CHECK(memcmp(pose1, pose, sizeof pose) == 0);
    free(mu);
    free_ndt(&sc);
}

// Inverse of the twist convention: omega = log(R), translation copied.
static void pose_to_twist(const float *pose, float *tw)
{
    double c = 0.5 * ((double)pose[0] + pose[5] + pose[10] - 1.0);
    c = c > 1.0 ? 1.0 : (c < -1.0 ? -1.0 : c);
    double th = acos(c), f = th < 1.0e-9 ? 0.5 : th / (2.0 * sin(th));
    tw[0] = (float)(f * ((double)pose[9] - pose[6]));
    tw[1] = (float)(f * ((double)pose[2] - pose[8]));
    tw[2] = (float)(f * ((double)pose[4] - pose[1]));
    tw[3] = pose[3];
    tw[4] = pose[7];
    tw[5] = pose[11];
}

// Horn's closed-form rigid alignment q ~ R p + t (double).
static void kabsch_f64(const float *src, const float *tgt, uint32_t n, double *R, double *t)
{
    double ms[3] = {0, 0, 0}, mt[3] = {0, 0, 0};
    for (uint32_t i = 0u; i < n; i++) {
        for (int a = 0; a < 3; a++) {
            ms[a] += src[i * 4u + a];
            mt[a] += tgt[i * 4u + a];
        }
    }
    for (int a = 0; a < 3; a++) {
        ms[a] /= n;
        mt[a] /= n;
    }
    double S[9] = {0};
    for (uint32_t i = 0u; i < n; i++) {
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) S[a * 3 + b] += (src[i * 4u + a] - ms[a]) * (tgt[i * 4u + b] - mt[b]);
        }
    }
    double N[16] = {
        S[0] + S[4] + S[8], S[5] - S[7], S[6] - S[2], S[1] - S[3],
        S[5] - S[7], S[0] - S[4] - S[8], S[1] + S[3], S[6] + S[2],
        S[6] - S[2], S[1] + S[3], -S[0] + S[4] - S[8], S[5] + S[7],
        S[1] - S[3], S[6] + S[2], S[5] + S[7], -S[0] - S[4] + S[8]};
    double V[16];
    jacobi_sym(N, V, 4);
    int k = 0;
    for (int a = 1; a < 4; a++) {
        if (N[a * 5] > N[k * 5]) k = a;
    }
    double qw = V[0 * 4 + k], qx = V[1 * 4 + k], qy = V[2 * 4 + k], qz = V[3 * 4 + k];
    R[0] = qw * qw + qx * qx - qy * qy - qz * qz;
    R[1] = 2 * (qx * qy - qw * qz);
    R[2] = 2 * (qx * qz + qw * qy);
    R[3] = 2 * (qx * qy + qw * qz);
    R[4] = qw * qw - qx * qx + qy * qy - qz * qz;
    R[5] = 2 * (qy * qz - qw * qx);
    R[6] = 2 * (qx * qz - qw * qy);
    R[7] = 2 * (qy * qz + qw * qx);
    R[8] = qw * qw - qx * qx - qy * qy + qz * qz;
    for (int a = 0; a < 3; a++) t[a] = mt[a] - (R[a * 3] * ms[0] + R[a * 3 + 1] * ms[1] + R[a * 3 + 2] * ms[2]);
}

static void test_cpu_gicp(void)
{
    printf("  [cpu] gicp: plane-to-plane recovery, Kabsch collapse, Huber/Tukey outliers, SO(3)...\n");
    const uint32_t ns = 3u, np = 2048u;
    float *src = (float *)malloc(ns * np * 16u), *tgt = (float *)malloc(ns * np * 16u);
    float *ca = (float *)malloc(ns * np * 24u), *cb = (float *)malloc(ns * np * 24u);
    double R[9], t[3];
    gen_gicp(ns, np, 0x61C9u, src, tgt, ca, cb, R, t, 0.0f);
    bm_lidar_gicp_params gp = bm_lidar_gicp_params_default(ns, np, 30u);
    float pose[36], diag[12];
    bm_lidar_info info;
    CHECK(bm_cpu_lidar_gicp_f32(src, tgt, ca, cb, NULL, pose, diag, &gp, &info) == BM_OK);
    CHECK(pose_err(pose, R, t) < 1.0e-5);
    CHECK(diag[1] < 1.0e-5f);
    for (uint32_t s = 0u; s < ns; s++) CHECK(ortho_err(pose + s * 12u) < 1.0e-6);

    // Point-to-point collapse on noisy correspondences equals Kabsch.
    uint32_t rs = 4u;
    for (size_t i = 0u; i < (size_t)ns * np; i++) {
        for (int a = 0; a < 3; a++) tgt[i * 4u + a] += 0.02f * rand_n(&rs);
    }
    CHECK(bm_cpu_lidar_gicp_f32(src, tgt, NULL, NULL, NULL, pose, NULL, &gp, NULL) == BM_OK);
    double Rk[9], tk[3];
    kabsch_f64(src, tgt, np, Rk, tk);
    CHECK(pose_err(pose, Rk, tk) < 1.0e-5);

    // 20% gross outliers: Tukey recovers exactly, Huber stays close, plain
    // least squares does not.
    gen_gicp(1u, np, 0x0B5u, src, tgt, NULL, NULL, R, t, 0.2f);
    bm_lidar_gicp_params go = bm_lidar_gicp_params_default(1u, np, 40u);
    float pn[12], ph[12], pt[12];
    CHECK(bm_cpu_lidar_gicp_f32(src, tgt, NULL, NULL, NULL, pn, NULL, &go, NULL) == BM_OK);
    go.robust = BM_LIDAR_ROBUST_HUBER;
    go.robust_k = 0.1f;
    CHECK(bm_cpu_lidar_gicp_f32(src, tgt, NULL, NULL, NULL, ph, NULL, &go, NULL) == BM_OK);
    float init[6];
    pose_to_twist(ph, init);
    go.robust = BM_LIDAR_ROBUST_TUKEY;
    go.robust_k = 1.0f;
    CHECK(bm_cpu_lidar_gicp_f32(src, tgt, NULL, NULL, init, pt, NULL, &go, NULL) == BM_OK);
    double en = pose_err(pn, R, t), eh = pose_err(ph, R, t), et = pose_err(pt, R, t);
    CHECK(en > 1.0e-2);
    CHECK(eh < 0.05 * en && eh < 1.0e-2);
    CHECK(et < 1.0e-5);
    CHECK(ortho_err(pt) < 1.0e-6);

    gen_gicp(ns, np, 0x61C9u, src, tgt, ca, cb, R, t, 0.0f);
    float pose1[36];
    gp.threads = 1u;
    CHECK(bm_cpu_lidar_gicp_f32(src, tgt, ca, cb, NULL, pose1, NULL, &gp, NULL) == BM_OK);
    gp.threads = 0u;
    CHECK(bm_cpu_lidar_gicp_f32(src, tgt, ca, cb, NULL, pose, NULL, &gp, NULL) == BM_OK);
    CHECK(memcmp(pose1, pose, sizeof pose) == 0);
    free(cb);
    free(ca);
    free(tgt);
    free(src);
}

// ---------------------------------------------------------------------------
// Pillars 5 & 6: PointPillars and waveform proofs
// ---------------------------------------------------------------------------

static void ref_pillar_f64(const float *P, uint32_t np, const float *W, const float *bn,
                           const bm_lidar_pillar_params *p, double *bev)
{
    const uint32_t HW = p->grid_w * p->grid_h, C = p->n_channels;
    uint32_t *cnt = (uint32_t *)calloc(HW, 4u), *cell = (uint32_t *)malloc(np * 4u);
    double *sum = (double *)calloc((size_t)HW * 3u, sizeof(double));
    for (uint32_t i = 0u; i < np; i++) {
        const float *q = P + i * 4u;
        cell[i] = UINT32_MAX;
        if (!(q[2] >= p->z_min && q[2] <= p->z_max)) continue;
        float fx = (q[0] - p->x_min) / p->pillar_size, fy = (q[1] - p->y_min) / p->pillar_size;
        if (!(fx >= 0.0f && fx < (float)p->grid_w && fy >= 0.0f && fy < (float)p->grid_h)) continue;
        uint32_t c = (uint32_t)fy * p->grid_w + (uint32_t)fx;
        if (cnt[c] >= p->max_per_pillar) continue;
        cnt[c]++;
        for (int a = 0; a < 3; a++) sum[c * 3u + (uint32_t)a] += q[a];
        cell[i] = c;
    }
    memset(bev, 0, (size_t)C * HW * sizeof(double));
    for (uint32_t i = 0u; i < np; i++) {
        uint32_t c = cell[i];
        if (c == UINT32_MAX) continue;
        const float *q = P + i * 4u;
        double xp = p->x_min + ((double)(c % p->grid_w) + 0.5) * p->pillar_size;
        double yp = p->y_min + ((double)(c / p->grid_w) + 0.5) * p->pillar_size;
        double f[9] = {q[0], q[1], q[2], q[3], q[0] - sum[c * 3u] / cnt[c],
                       q[1] - sum[c * 3u + 1u] / cnt[c], q[2] - sum[c * 3u + 2u] / cnt[c],
                       q[0] - xp, q[1] - yp};
        for (uint32_t ch = 0u; ch < C; ch++) {
            const float *b = bn + ch * 5u;
            double sfac = b[1] / sqrt((double)b[4] + (p->bn_eps == 0.0f ? 1.0e-3 : p->bn_eps));
            double v = 0.0;
            for (int j = 0; j < 9; j++) v += (double)W[ch * 9u + (uint32_t)j] * f[j];
            v = (v + b[0] - b[3]) * sfac + b[2];
            if (v > bev[(size_t)ch * HW + c]) bev[(size_t)ch * HW + c] = v;
        }
    }
    free(sum);
    free(cell);
    free(cnt);
}

static void test_cpu_pillar(void)
{
    printf("  [cpu] pillar: centroid offsets, empty zero, permutation, clipping, cap, double parity...\n");
    const uint32_t np = 20000u, C = 16u;
    float *P = (float *)malloc(np * 16u), W[16 * 9], bn[16 * 5];
    gen_pillar(1u, np, C, 0xB11u, P, W, bn);
    bm_lidar_pillar_params pp = bm_lidar_pillar_params_default(1u, np, C);
    pp.max_per_pillar = 1024u;
    const uint32_t HW = pp.grid_w * pp.grid_h;
    float *bev = (float *)malloc((size_t)C * HW * 4u), *feat = (float *)malloc(np * 36u);
    uint32_t *cnt = (uint32_t *)malloc(HW * 4u);
    bm_lidar_info info;
    CHECK(bm_cpu_lidar_pillar_f32(P, W, bn, bev, cnt, feat, &pp, &info) == BM_OK);
    double *off = (double *)calloc((size_t)HW * 3u, sizeof(double));
    uint32_t kept = 0u, dropped = 0u;
    for (uint32_t h = 0u; h < HW; h++) kept += cnt[h];
    for (uint32_t i = 0u; i < np; i++) {
        const float *q = P + i * 4u;
        float fx = (q[0] - pp.x_min) / pp.pillar_size, fy = (q[1] - pp.y_min) / pp.pillar_size;
        int in = q[2] >= pp.z_min && q[2] <= pp.z_max && fx >= 0.0f && fx < 128.0f && fy >= 0.0f && fy < 128.0f;
        if (!in) {
            dropped++;
            int zero = 1;
            for (int j = 0; j < 9; j++) zero &= feat[i * 9u + (uint32_t)j] == 0.0f;
            CHECK(zero);
            continue;
        }
        uint32_t c = (uint32_t)fy * 128u + (uint32_t)fx;
        for (int a = 0; a < 3; a++) off[c * 3u + (uint32_t)a] += feat[i * 9u + 4u + (uint32_t)a];
    }
    CHECK(kept + dropped == np && info.aux_count == dropped && info.total_value == (double)kept);
    double oe = 0.0;
    for (uint32_t h = 0u; h < HW * 3u; h++) oe = fmax(oe, fabs(off[h]));
    CHECK(oe < 1.0e-4);
    uint32_t empty_bad = 0u;
    for (uint32_t h = 0u; h < HW; h++) {
        if (cnt[h] != 0u) continue;
        for (uint32_t ch = 0u; ch < C; ch++) empty_bad += bev[(size_t)ch * HW + h] != 0.0f;
    }
    CHECK(empty_bad == 0u);
    double *ref = (double *)malloc((size_t)C * HW * sizeof(double));
    ref_pillar_f64(P, np, W, bn, &pp, ref);
    double re = 0.0;
    for (size_t k = 0u; k < (size_t)C * HW; k++) re = fmax(re, fabs(bev[k] - ref[k]) / (1.0 + fabs(ref[k])));
    CHECK(re < 1.0e-5);

    // Point-order permutation invariance.
    float *Q = (float *)malloc(np * 16u), *bev2 = (float *)malloc((size_t)C * HW * 4u);
    memcpy(Q, P, np * 16u);
    uint32_t rs = 3u;
    for (uint32_t i = np - 1u; i > 0u; i--) {
        uint32_t j = xorshift32(&rs) % (i + 1u);
        float tmp[4];
        memcpy(tmp, Q + i * 4u, 16u);
        memcpy(Q + i * 4u, Q + j * 4u, 16u);
        memcpy(Q + j * 4u, tmp, 16u);
    }
    CHECK(bm_cpu_lidar_pillar_f32(Q, W, bn, bev2, NULL, NULL, &pp, NULL) == BM_OK);
    CHECK(max_rel_diff(bev2, bev, (size_t)C * HW) < 1.0e-5);

    // Cap determinism: 50 points in one pillar with cap 8 keep indices 0..7.
    float S[200];
    for (uint32_t i = 0u; i < 50u; i++) {
        S[i * 4u] = 0.1f + 0.001f * (float)i;
        S[i * 4u + 1u] = 0.2f;
        S[i * 4u + 2u] = 0.0f;
        S[i * 4u + 3u] = (float)i;
    }
    bm_lidar_pillar_params pc = bm_lidar_pillar_params_default(1u, 50u, C);
    pc.max_per_pillar = 8u;
    float sf[50 * 9];
    CHECK(bm_cpu_lidar_pillar_f32(S, W, bn, bev, cnt, sf, &pc, &info) == BM_OK);
    uint32_t cell = 64u * 128u + 64u;
    CHECK(cnt[cell] == 8u && info.aux_count == 42u);
    for (uint32_t i = 0u; i < 50u; i++) CHECK((sf[i * 9u + 3u] == (float)i) == (i < 8u));

    pp.threads = 1u;
    float *bev1 = (float *)malloc((size_t)C * HW * 4u);
    CHECK(bm_cpu_lidar_pillar_f32(P, W, bn, bev1, NULL, NULL, &pp, NULL) == BM_OK);
    pp.threads = 0u;
    CHECK(bm_cpu_lidar_pillar_f32(P, W, bn, bev2, NULL, NULL, &pp, NULL) == BM_OK);
    CHECK(memcmp(bev1, bev2, (size_t)C * HW * 4u) == 0);
    free(bev1);
    free(bev2);
    free(Q);
    free(ref);
    free(off);
    free(cnt);
    free(feat);
    free(bev);
    free(P);
}

static void test_cpu_waveform(void)
{
    printf("  [cpu] waveform: 2/3-echo recovery, FD Jacobian, area, positivity, 1T==10T...\n");
    for (uint32_t K = 2u; K <= 3u; K++) {
        const uint32_t n = 64u, S = 128u, npar = 1u + 3u * K;
        float *Y = (float *)malloc(n * S * 4u), *truth = (float *)malloc(n * npar * 4u);
        float *out = (float *)malloc(n * npar * 4u), *dg = (float *)malloc(n * 16u);
        gen_wave(n, S, K, 0xAA00u + K, Y, truth);
        bm_lidar_waveform_params wp = bm_lidar_waveform_params_default(n, S, K);
        wp.n_iters = 80u;
        bm_lidar_info info;
        CHECK(bm_cpu_lidar_waveform_f32(Y, NULL, out, dg, &wp, &info) == BM_OK);
        double e = 0.0, ae = 0.0;
        int pos = 1;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t a = 0u; a < npar; a++) {
                e = fmax(e, fabs(out[i * npar + a] - truth[i * npar + a]) / (1.0 + fabs(truth[i * npar + a])));
            }
            for (uint32_t k = 0u; k < K; k++) pos &= out[i * npar + 1u + 3u * k] > 0.0f && out[i * npar + 3u + 3u * k] > 0.0f;
            ae = fmax(ae, fabs(dg[i * 4u + 2u] - dg[i * 4u + 3u]) / (1.0 + fabs(dg[i * 4u + 3u])));
        }
        CHECK(e < 1.0e-4);
        CHECK(ae < 1.0e-4);
        CHECK(pos);
        float *out1 = (float *)malloc(n * npar * 4u);
        wp.threads = 1u;
        CHECK(bm_cpu_lidar_waveform_f32(Y, NULL, out1, NULL, &wp, NULL) == BM_OK);
        CHECK(memcmp(out1, out, n * npar * 4u) == 0);
        free(out1);
        free(dg);
        free(out);
        free(truth);
        free(Y);
    }
    // Analytical Jacobian vs central differences of the double model.
    float th[10] = {0.3f, 2.0f, 40.0f, 2.5f, 1.5f, 46.0f, 3.0f, 0.8f, 70.0f, 1.2f};
    float model[128], jac[128 * 10];
    CHECK(bm_cpu_lidar_waveform_eval_f32(th, 128u, 3u, model, jac) == BM_OK);
    double je = 0.0;
    for (uint32_t t = 0u; t < 128u; t++) {
        for (uint32_t a = 0u; a < 10u; a++) {
            double hp[10], hm[10];
            for (uint32_t b = 0u; b < 10u; b++) hp[b] = hm[b] = th[b];
            const double hstep = 1.0e-6;
            hp[a] += hstep;
            hm[a] -= hstep;
            double fp = hp[0], fm = hm[0];
            for (uint32_t k = 0u; k < 3u; k++) {
                double up = ((double)t - hp[2 + 3 * k]) / hp[3 + 3 * k];
                double um = ((double)t - hm[2 + 3 * k]) / hm[3 + 3 * k];
                fp += hp[1 + 3 * k] * exp(-0.5 * up * up);
                fm += hm[1 + 3 * k] * exp(-0.5 * um * um);
            }
            je = fmax(je, fabs((fp - fm) / (2.0 * hstep) - jac[t * 10u + a]));
        }
    }
    CHECK(je < 1.0e-5);
}

// ---------------------------------------------------------------------------
// Concurrent CPU callers and overflow hardening
// ---------------------------------------------------------------------------

typedef struct cpu_mt_ctx {
    uint32_t wid;
    int ok;
} cpu_mt_ctx;

static void *cpu_mt_thread(void *arg)
{
    cpu_mt_ctx *c = (cpu_mt_ctx *)arg;
    const uint32_t n = 32u, S = 64u, K = 2u, npar = 7u;
    float Y[32 * 64], out[32 * 7], ref[32 * 7];
    gen_wave(n, S, K, 0x700u + c->wid, Y, NULL);
    bm_lidar_waveform_params wp = bm_lidar_waveform_params_default(n, S, K);
    wp.threads = 2u;
    c->ok = 1;
    for (int it = 0; it < 4; it++) {
        if (bm_cpu_lidar_waveform_f32(Y, NULL, out, NULL, &wp, NULL) != BM_OK) c->ok = 0;
        if (it == 0) memcpy(ref, out, sizeof ref);
        else if (memcmp(ref, out, sizeof ref) != 0) c->ok = 0;
    }
    (void)npar;
    return NULL;
}

static void test_cpu_mt_and_hardening(void)
{
    printf("  [cpu] 4 concurrent callers + overflow hardening...\n");
    pthread_t th[4];
    cpu_mt_ctx cs[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        cs[t].wid = t;
        pthread_create(&th[t], NULL, cpu_mt_thread, &cs[t]);
    }
    for (uint32_t t = 0u; t < 4u; t++) {
        pthread_join(th[t], NULL);
        CHECK(cs[t].ok);
    }
    // Pillar features overflow float32 in the fused linear layer -> RANGE.
    float P[16] = {0.1f, 0.1f, 0.0f, 3.0e38f, 0.2f, 0.2f, 0.0f, 3.0e38f, 0, 0, 0, 0, 0, 0, 0, 0};
    float W[9] = {0, 0, 0, 3.0e38f, 0, 0, 0, 0, 0}, bn[5] = {0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    bm_lidar_pillar_params pp = bm_lidar_pillar_params_default(1u, 4u, 1u);
    float *bev = (float *)malloc(128u * 128u * 4u);
    CHECK(bm_cpu_lidar_pillar_f32(P, W, bn, bev, NULL, NULL, &pp, NULL) == BM_ERR_RANGE);
    free(bev);
    // Waveform amplitudes near FLT_MAX overflow the area diagnostic -> RANGE.
    float Y[64];
    for (int i = 0; i < 64; i++) Y[i] = (i > 28 && i < 36) ? 3.0e38f : 0.0f;
    bm_lidar_waveform_params wp = bm_lidar_waveform_params_default(1u, 64u, 1u);
    wp.n_iters = 2u;
    float out[4];
    bm_status st = bm_cpu_lidar_waveform_f32(Y, NULL, out, NULL, &wp, NULL);
    CHECK(st == BM_ERR_RANGE);
    // Ground coordinates whose covariance overflows float32 -> RANGE.
    float G[4 * 64];
    uint32_t rs = 1u;
    for (int i = 0; i < 64; i++) {
        G[i * 4] = 1.0e30f * (rand_u(&rs) - 0.5f);
        G[i * 4 + 1] = 1.0e30f * (rand_u(&rs) - 0.5f);
        G[i * 4 + 2] = 0.0f;
        G[i * 4 + 3] = 0.0f;
    }
    bm_lidar_ground_params gp = bm_lidar_ground_params_default(1u, 64u, 8u);
    gp.dist_thresh = 1.0f;
    float pl[4];
    CHECK(bm_cpu_lidar_ground_f32(G, pl, NULL, NULL, NULL, &gp, NULL) == BM_ERR_RANGE);
}

// ---------------------------------------------------------------------------
// Metal GPU / HETERO / AUTO checks
// ---------------------------------------------------------------------------

static id<MTLBuffer> sbuf(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 16u ? bytes : 16u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> pbuf_from(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLBuffer> src)
{
    id<MTLBuffer> d = [dev newBufferWithLength:src.length options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:0 toBuffer:d destinationOffset:0 size:src.length];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return d;
}

static inline bm_lidar_buf mk(id<MTLBuffer> b, size_t off)
{
    bm_lidar_buf r = {(__bridge void *)b, off};
    return r;
}

static inline bm_lidar_buf nob(void)
{
    bm_lidar_buf r = {NULL, 0u};
    return r;
}

static inline float *fptr(id<MTLBuffer> b, size_t off)
{
    return (float *)((uint8_t *)b.contents + off);
}

typedef struct hw_set {
    // ground
    bm_lidar_ground_params gp;
    id<MTLBuffer> g_pts, g_plane, g_h, g_lab, g_diag;
    float *g_ref_plane, *g_ref_h;
    uint32_t *g_ref_lab;
    bm_lidar_info g_info;
    // fpfh
    bm_lidar_fpfh_params fp;
    id<MTLBuffer> f_pts, f_nbr, f_no, f_fh;
    float *f_ref_no, *f_ref_fh;
    bm_lidar_info f_info;
    // ndt
    ndt_scene nd;
    id<MTLBuffer> n_pts, n_vox, n_pose, n_diag;
    float *n_ref;
    bm_lidar_info n_info;
    // gicp
    bm_lidar_gicp_params cp;
    id<MTLBuffer> c_src, c_tgt, c_ca, c_cb, c_pose;
    float *c_ref;
    bm_lidar_info c_info;
    // pillar
    bm_lidar_pillar_params pp;
    id<MTLBuffer> p_pts, p_w, p_bn, p_bev, p_cnt, p_feat;
    float *p_ref_bev, *p_ref_feat;
    bm_lidar_info p_info;
    // waveform
    bm_lidar_waveform_params wp;
    id<MTLBuffer> w_y, w_out, w_diag;
    float *w_ref;
    bm_lidar_info w_info;
} hw_set;

static void hw_set_build(id<MTLDevice> dev, hw_set *h)
{
    *h = (hw_set){0};
    const uint32_t gns = 16u, gnp = 2048u;
    h->gp = bm_lidar_ground_params_default(gns, gnp, 128u);
    h->gp.dist_thresh = 0.1f;
    h->g_pts = sbuf(dev, (size_t)gns * gnp * 16u);
    h->g_plane = sbuf(dev, gns * 16u);
    h->g_h = sbuf(dev, (size_t)gns * gnp * 4u);
    h->g_lab = sbuf(dev, (size_t)gns * gnp * 4u);
    h->g_diag = sbuf(dev, gns * 16u);
    gen_ground(gns, gnp, 0x1234u, 0.1f, fptr(h->g_pts, 0), NULL, NULL);
    h->g_ref_plane = (float *)malloc(gns * 16u);
    h->g_ref_h = (float *)malloc((size_t)gns * gnp * 4u);
    h->g_ref_lab = (uint32_t *)malloc((size_t)gns * gnp * 4u);
    CHECK(bm_cpu_lidar_ground_f32(fptr(h->g_pts, 0), h->g_ref_plane, h->g_ref_h, h->g_ref_lab,
                                  NULL, &h->gp, &h->g_info) == BM_OK);

    const uint32_t fn = 1024u, fk = 12u;
    h->fp = bm_lidar_fpfh_params_default(fn, fk);
    h->fp.view_x = 3.0f;
    h->fp.view_y = -1.0f;
    h->fp.view_z = 0.5f;
    h->f_pts = sbuf(dev, fn * 16u);
    h->f_nbr = sbuf(dev, fn * fk * 4u);
    h->f_no = sbuf(dev, fn * 16u);
    h->f_fh = sbuf(dev, fn * 33u * 4u);
    gen_fpfh(fn, fk, 0x4321u, fptr(h->f_pts, 0), (uint32_t *)h->f_nbr.contents);
    h->f_ref_no = (float *)malloc(fn * 16u);
    h->f_ref_fh = (float *)malloc(fn * 33u * 4u);
    CHECK(bm_cpu_lidar_fpfh_f32(fptr(h->f_pts, 0), (const uint32_t *)h->f_nbr.contents,
                                h->f_ref_no, h->f_ref_fh, NULL, &h->fp, &h->f_info) == BM_OK);

    CHECK(gen_ndt(&h->nd, 16u, 1024u, 0x77u, 0.02, 0.2));
    const size_t nv = (size_t)h->nd.p.grid_x * h->nd.p.grid_y * h->nd.p.grid_z;
    h->n_pts = sbuf(dev, 16u * 1024u * 16u);
    memcpy(h->n_pts.contents, h->nd.src, 16u * 1024u * 16u);
    h->n_vox = sbuf(dev, nv * 48u);
    memcpy(h->n_vox.contents, h->nd.vox, nv * 48u);
    h->n_pose = sbuf(dev, 16u * 48u);
    h->n_diag = sbuf(dev, 16u * 16u);
    h->n_ref = (float *)malloc(16u * 48u);
    CHECK(bm_cpu_lidar_ndt_f32(fptr(h->n_pts, 0), fptr(h->n_vox, 0), NULL, h->n_ref, NULL,
                               &h->nd.p, &h->n_info) == BM_OK);

    const uint32_t cns = 16u, cnp = 1024u;
    h->cp = bm_lidar_gicp_params_default(cns, cnp, 40u);
    h->cp.robust = BM_LIDAR_ROBUST_HUBER;
    h->cp.robust_k = 2.0f;
    h->c_src = sbuf(dev, cns * cnp * 16u);
    h->c_tgt = sbuf(dev, cns * cnp * 16u);
    h->c_ca = sbuf(dev, cns * cnp * 24u);
    h->c_cb = sbuf(dev, cns * cnp * 24u);
    h->c_pose = sbuf(dev, cns * 48u);
    double R[9], t[3];
    gen_gicp(cns, cnp, 0x9u, fptr(h->c_src, 0), fptr(h->c_tgt, 0), fptr(h->c_ca, 0),
             fptr(h->c_cb, 0), R, t, 0.05f);
    h->c_ref = (float *)malloc(cns * 48u);
    CHECK(bm_cpu_lidar_gicp_f32(fptr(h->c_src, 0), fptr(h->c_tgt, 0), fptr(h->c_ca, 0),
                                fptr(h->c_cb, 0), NULL, h->c_ref, NULL, &h->cp, &h->c_info) == BM_OK);

    const uint32_t pns = 4u, pnp = 8192u, C = 8u;
    h->pp = bm_lidar_pillar_params_default(pns, pnp, C);
    h->pp.grid_w = 64u;
    h->pp.grid_h = 64u;
    h->pp.pillar_size = 1.25f;
    h->pp.max_per_pillar = 6u;
    const size_t HW = 64u * 64u;
    h->p_pts = sbuf(dev, (size_t)pns * pnp * 16u);
    h->p_w = sbuf(dev, C * 36u);
    h->p_bn = sbuf(dev, C * 20u);
    h->p_bev = sbuf(dev, pns * C * HW * 4u);
    h->p_cnt = sbuf(dev, pns * HW * 4u);
    h->p_feat = sbuf(dev, (size_t)pns * pnp * 36u);
    gen_pillar(pns, pnp, C, 0x51u, fptr(h->p_pts, 0), fptr(h->p_w, 0), fptr(h->p_bn, 0));
    h->p_ref_bev = (float *)malloc(pns * C * HW * 4u);
    h->p_ref_feat = (float *)malloc((size_t)pns * pnp * 36u);
    CHECK(bm_cpu_lidar_pillar_f32(fptr(h->p_pts, 0), fptr(h->p_w, 0), fptr(h->p_bn, 0),
                                  h->p_ref_bev, NULL, h->p_ref_feat, &h->pp, &h->p_info) == BM_OK);

    const uint32_t wn = 128u, ws = 96u, wk = 2u;
    h->wp = bm_lidar_waveform_params_default(wn, ws, wk);
    h->wp.n_iters = 40u;
    h->w_y = sbuf(dev, wn * ws * 4u);
    h->w_out = sbuf(dev, wn * 7u * 4u);
    h->w_diag = sbuf(dev, wn * 16u);
    gen_wave(wn, ws, wk, 0x3u, fptr(h->w_y, 0), NULL);
    h->w_ref = (float *)malloc(wn * 7u * 4u);
    CHECK(bm_cpu_lidar_waveform_f32(fptr(h->w_y, 0), NULL, h->w_ref, NULL, &h->wp, &h->w_info) == BM_OK);
}

static void hw_set_free(hw_set *h)
{
    free(h->g_ref_plane);
    free(h->g_ref_h);
    free(h->g_ref_lab);
    free(h->f_ref_no);
    free(h->f_ref_fh);
    free_ndt(&h->nd);
    free(h->n_ref);
    free(h->c_ref);
    free(h->p_ref_bev);
    free(h->p_ref_feat);
    free(h->w_ref);
}

static int info_close(const bm_lidar_info *a, const bm_lidar_info *b, double tol)
{
    return rel_close(a->output_rms, b->output_rms, tol) &&
           rel_close(a->output_peak, b->output_peak, tol) &&
           rel_close(a->total_value, b->total_value, tol);
}

static void run_hw_set(bm_gpu_lidar *ctx, hw_set *h, int expect_split)
{
    bm_lidar_info gi;
    const uint32_t gns = h->gp.n_scans, gnp = h->gp.n_points;
    memset(h->g_plane.contents, 0, h->g_plane.length);
    CHECK(bm_gpu_lidar_ground_f32(ctx, mk(h->g_pts, 0), mk(h->g_plane, 0), mk(h->g_h, 0),
                                  mk(h->g_lab, 0), mk(h->g_diag, 0), &h->gp, &gi) == BM_OK);
    CHECK(max_abs_diff(fptr(h->g_plane, 0), h->g_ref_plane, gns * 4u) < 1.0e-5);
    CHECK(max_abs_diff(fptr(h->g_h, 0), h->g_ref_h, (size_t)gns * gnp) < 1.0e-4);
    CHECK(memcmp(h->g_lab.contents, h->g_ref_lab, (size_t)gns * gnp * 4u) == 0);
    CHECK(info_close(&gi, &h->g_info, 1.0e-5) && gi.aux_count == h->g_info.aux_count);
    if (expect_split) CHECK(gi.gpu_items > 0u && gi.cpu_items > 0u);

    const uint32_t fn = h->fp.n_points;
    CHECK(bm_gpu_lidar_fpfh_f32(ctx, mk(h->f_pts, 0), mk(h->f_nbr, 0), mk(h->f_no, 0),
                                mk(h->f_fh, 0), nob(), &h->fp, &gi) == BM_OK);
    CHECK(memcmp(h->f_no.contents, h->f_ref_no, fn * 16u) == 0);
    CHECK(memcmp(h->f_fh.contents, h->f_ref_fh, fn * 33u * 4u) == 0);
    CHECK(info_close(&gi, &h->f_info, 1.0e-5));
    if (expect_split) CHECK(gi.gpu_items > 0u && gi.cpu_items > 0u);

    CHECK(bm_gpu_lidar_ndt_f32(ctx, mk(h->n_pts, 0), mk(h->n_vox, 0), nob(), mk(h->n_pose, 0),
                               mk(h->n_diag, 0), &h->nd.p, &gi) == BM_OK);
    CHECK(max_abs_diff(fptr(h->n_pose, 0), h->n_ref, 16u * 12u) < 1.0e-5);
    CHECK(info_close(&gi, &h->n_info, 1.0e-4));
    if (expect_split) CHECK(gi.gpu_items > 0u && gi.cpu_items > 0u);

    CHECK(bm_gpu_lidar_gicp_f32(ctx, mk(h->c_src, 0), mk(h->c_tgt, 0), mk(h->c_ca, 0),
                                mk(h->c_cb, 0), nob(), mk(h->c_pose, 0), nob(), &h->cp, &gi) == BM_OK);
    CHECK(max_abs_diff(fptr(h->c_pose, 0), h->c_ref, 16u * 12u) < 1.0e-5);
    CHECK(rel_close(gi.output_rms, h->c_info.output_rms, 1.0e-5) &&
          rel_close(gi.output_peak, h->c_info.output_peak, 1.0e-5));
    if (expect_split) CHECK(gi.gpu_items > 0u && gi.cpu_items > 0u);

    const size_t bev_n = (size_t)h->pp.n_scans * h->pp.n_channels * 64u * 64u;
    CHECK(bm_gpu_lidar_pillar_f32(ctx, mk(h->p_pts, 0), mk(h->p_w, 0), mk(h->p_bn, 0),
                                  mk(h->p_bev, 0), mk(h->p_cnt, 0), mk(h->p_feat, 0), &h->pp,
                                  &gi) == BM_OK);
    CHECK(max_rel_diff(fptr(h->p_bev, 0), h->p_ref_bev, bev_n) < 1.0e-6);
    CHECK(max_abs_diff(fptr(h->p_feat, 0), h->p_ref_feat, (size_t)h->pp.n_scans * h->pp.n_points * 9u) < 1.0e-6);
    CHECK(info_close(&gi, &h->p_info, 1.0e-5) && gi.aux_count == h->p_info.aux_count);
    CHECK(memcmp(h->p_bev.contents, h->p_ref_bev, bev_n * 4u) == 0);
    if (expect_split) CHECK(gi.gpu_items > 0u && gi.cpu_items > 0u);

    const uint32_t wn = h->wp.n_pulses;
    CHECK(bm_gpu_lidar_waveform_f32(ctx, mk(h->w_y, 0), nob(), mk(h->w_out, 0), mk(h->w_diag, 0),
                                    &h->wp, &gi) == BM_OK);
    CHECK(max_rel_diff(fptr(h->w_out, 0), h->w_ref, wn * 7u) < 1.0e-4);
    CHECK(rel_close(gi.output_rms, h->w_info.output_rms, 1.0e-5) &&
          rel_close(gi.output_peak, h->w_info.output_peak, 1.0e-5));
    if (expect_split) CHECK(gi.gpu_items > 0u && gi.cpu_items > 0u);
}

static void test_hw_parity_all_modes(id<MTLDevice> dev, id<MTLCommandQueue> q, hw_set *h)
{
    printf("  [hw] CPU == GPU == HETERO == AUTO parity for all six pillars (outputs + info)...\n");
    const bm_lidar_mode modes[3] = {BM_LIDAR_GPU, BM_LIDAR_HETERO, BM_LIDAR_AUTO};
    for (int m = 0; m < 3; m++) {
        bm_gpu_lidar *ctx = NULL;
        char msg[256] = "";
        CHECK(bm_gpu_lidar_create((__bridge void *)dev, (__bridge void *)q, modes[m], &ctx, msg,
                                  sizeof msg) == BM_OK);
        if (ctx == NULL) {
            fprintf(stderr, "create failed: %s\n", msg);
            continue;
        }
        if (modes[m] == BM_LIDAR_HETERO) CHECK(bm_gpu_lidar_set_split(ctx, 0.5f) == BM_OK);
        run_hw_set(ctx, h, modes[m] == BM_LIDAR_HETERO);
        bm_gpu_lidar_free(ctx);
    }
}

static id<MTLBuffer> off4_copy(id<MTLDevice> dev, id<MTLBuffer> src, size_t len, size_t off4,
                               size_t guard)
{
    id<MTLBuffer> b = sbuf(dev, off4 + len + guard);
    memset(b.contents, 0xA5, b.length);
    if (src != nil) memcpy((uint8_t *)b.contents + off4, src.contents, len);
    return b;
}

static void check_canaries(id<MTLBuffer> buf, size_t off, size_t len)
{
    const uint8_t *raw = (const uint8_t *)buf.contents;
    int ok = 1;
    for (size_t i = 0u; i < off; i++) ok &= raw[i] == 0xA5u;
    for (size_t i = off + len; i < buf.length; i++) ok &= raw[i] == 0xA5u;
    CHECK(ok);
}

static void test_hw_encode_chain(id<MTLDevice> dev, id<MTLCommandQueue> q, hw_set *h)
{
    printf("  [hw] single-CB 6x _encode at off4=4u with 0xA5 canaries + concurrent CBs...\n");
    bm_gpu_lidar *ctx = NULL;
    CHECK(bm_gpu_lidar_create((__bridge void *)dev, (__bridge void *)q, BM_LIDAR_GPU, &ctx, NULL, 0) == BM_OK);
    if (ctx == NULL) return;
    const size_t off4 = 4u, gd = 64u, SB = BM_LIDAR_SUMMARY_WORDS * 4u;
    const uint32_t gns = h->gp.n_scans, gnp = h->gp.n_points;
    id<MTLBuffer> g_pts = off4_copy(dev, h->g_pts, (size_t)gns * gnp * 16u, off4, gd);
    id<MTLBuffer> g_pl = off4_copy(dev, nil, gns * 16u, off4, gd);
    id<MTLBuffer> g_h = off4_copy(dev, nil, (size_t)gns * gnp * 4u, off4, gd);
    id<MTLBuffer> g_s = off4_copy(dev, nil, SB, off4, gd);
    const uint32_t fn = h->fp.n_points, fk = h->fp.k;
    id<MTLBuffer> f_pts = off4_copy(dev, h->f_pts, fn * 16u, off4, gd);
    id<MTLBuffer> f_nbr = off4_copy(dev, h->f_nbr, fn * fk * 4u, off4, gd);
    id<MTLBuffer> f_no = off4_copy(dev, nil, fn * 16u, off4, gd);
    id<MTLBuffer> f_fh = off4_copy(dev, nil, fn * 33u * 4u, off4, gd);
    id<MTLBuffer> f_s = off4_copy(dev, nil, SB, off4, gd);
    const size_t nvb = (size_t)h->nd.p.grid_x * h->nd.p.grid_y * h->nd.p.grid_z * 48u;
    id<MTLBuffer> n_pts = off4_copy(dev, h->n_pts, 16u * 1024u * 16u, off4, gd);
    id<MTLBuffer> n_vox = off4_copy(dev, h->n_vox, nvb, off4, gd);
    id<MTLBuffer> n_pose = off4_copy(dev, nil, 16u * 48u, off4, gd);
    id<MTLBuffer> n_s = off4_copy(dev, nil, SB, off4, gd);
    const size_t cpn = (size_t)h->cp.n_scans * h->cp.n_pairs;
    id<MTLBuffer> c_src = off4_copy(dev, h->c_src, cpn * 16u, off4, gd);
    id<MTLBuffer> c_tgt = off4_copy(dev, h->c_tgt, cpn * 16u, off4, gd);
    id<MTLBuffer> c_ca = off4_copy(dev, h->c_ca, cpn * 24u, off4, gd);
    id<MTLBuffer> c_cb = off4_copy(dev, h->c_cb, cpn * 24u, off4, gd);
    id<MTLBuffer> c_pose = off4_copy(dev, nil, h->cp.n_scans * 48u, off4, gd);
    id<MTLBuffer> c_s = off4_copy(dev, nil, SB, off4, gd);
    const size_t pnp = (size_t)h->pp.n_scans * h->pp.n_points;
    const size_t bev_n = (size_t)h->pp.n_scans * h->pp.n_channels * 64u * 64u;
    id<MTLBuffer> p_pts = off4_copy(dev, h->p_pts, pnp * 16u, off4, gd);
    id<MTLBuffer> p_w = off4_copy(dev, h->p_w, h->pp.n_channels * 36u, off4, gd);
    id<MTLBuffer> p_bn = off4_copy(dev, h->p_bn, h->pp.n_channels * 20u, off4, gd);
    id<MTLBuffer> p_bev = off4_copy(dev, nil, bev_n * 4u, off4, gd);
    id<MTLBuffer> p_feat = off4_copy(dev, nil, pnp * 36u, off4, gd);
    id<MTLBuffer> p_s = off4_copy(dev, nil, SB, off4, gd);
    const uint32_t wn = h->wp.n_pulses, ws = h->wp.n_samples;
    id<MTLBuffer> w_y = off4_copy(dev, h->w_y, wn * ws * 4u, off4, gd);
    id<MTLBuffer> w_out = off4_copy(dev, nil, wn * 28u, off4, gd);
    id<MTLBuffer> w_s = off4_copy(dev, nil, SB, off4, gd);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    void *cbp = (__bridge void *)cb;
    // Overlapping outputs fail before any encoder opens.
    CHECK(bm_gpu_lidar_ground_f32_encode(ctx, cbp, mk(g_pts, off4), mk(g_pts, off4), nob(), nob(),
                                         nob(), nob(), &h->gp) == BM_ERR_ARG);
    CHECK(bm_gpu_lidar_ground_f32_encode(ctx, cbp, mk(g_pts, off4), mk(g_pl, off4), mk(g_h, off4),
                                         nob(), nob(), mk(g_s, off4), &h->gp) == BM_OK);
    CHECK(bm_gpu_lidar_fpfh_f32_encode(ctx, cbp, mk(f_pts, off4), mk(f_nbr, off4), mk(f_no, off4),
                                       mk(f_fh, off4), nob(), mk(f_s, off4), &h->fp) == BM_OK);
    CHECK(bm_gpu_lidar_ndt_f32_encode(ctx, cbp, mk(n_pts, off4), mk(n_vox, off4), nob(),
                                      mk(n_pose, off4), nob(), mk(n_s, off4), &h->nd.p) == BM_OK);
    CHECK(bm_gpu_lidar_gicp_f32_encode(ctx, cbp, mk(c_src, off4), mk(c_tgt, off4), mk(c_ca, off4),
                                       mk(c_cb, off4), nob(), mk(c_pose, off4), nob(), mk(c_s, off4),
                                       &h->cp) == BM_OK);
    CHECK(bm_gpu_lidar_pillar_f32_encode(ctx, cbp, mk(p_pts, off4), mk(p_w, off4), mk(p_bn, off4),
                                         mk(p_bev, off4), nob(), mk(p_feat, off4), mk(p_s, off4),
                                         &h->pp) == BM_OK);
    CHECK(bm_gpu_lidar_waveform_f32_encode(ctx, cbp, mk(w_y, off4), nob(), mk(w_out, off4), nob(),
                                           mk(w_s, off4), &h->wp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    check_canaries(g_pl, off4, gns * 16u);
    check_canaries(g_h, off4, (size_t)gns * gnp * 4u);
    check_canaries(f_no, off4, fn * 16u);
    check_canaries(f_fh, off4, fn * 33u * 4u);
    check_canaries(n_pose, off4, 16u * 48u);
    check_canaries(c_pose, off4, h->cp.n_scans * 48u);
    check_canaries(p_bev, off4, bev_n * 4u);
    check_canaries(p_feat, off4, pnp * 36u);
    check_canaries(w_out, off4, wn * 28u);
    id<MTLBuffer> sums[6] = {g_s, f_s, n_s, c_s, p_s, w_s};
    for (int i = 0; i < 6; i++) {
        check_canaries(sums[i], off4, SB);
        const float *sf = (const float *)((const uint8_t *)sums[i].contents + off4);
        const uint32_t *su = (const uint32_t *)((const uint8_t *)sums[i].contents + off4);
        CHECK(sf[3] == 0.0f && su[11] == 0u && su[4] >= 4u && sf[10] > 0.0f);
    }
    CHECK(max_abs_diff(fptr(g_pl, off4), h->g_ref_plane, gns * 4u) < 1.0e-5);
    CHECK(max_abs_diff(fptr(f_fh, off4), h->f_ref_fh, fn * 33u) < 1.0e-3);
    CHECK(max_abs_diff(fptr(n_pose, off4), h->n_ref, 16u * 12u) < 1.0e-5);
    CHECK(max_abs_diff(fptr(c_pose, off4), h->c_ref, h->cp.n_scans * 12u) < 1.0e-5);
    CHECK(max_rel_diff(fptr(p_bev, off4), h->p_ref_bev, bev_n) < 1.0e-6);
    CHECK(max_rel_diff(fptr(w_out, off4), h->w_ref, wn * 7u) < 1.0e-4);
    const float *gsum = (const float *)((const uint8_t *)g_s.contents + off4);
    CHECK(rel_close(gsum[10], h->g_info.output_rms, 1.0e-5) && rel_close(gsum[2], h->g_info.output_peak, 1.0e-5));

    // Eight concurrent in-flight command buffers sharing one context.
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:8];
    id<MTLBuffer> outs[8];
    for (int k = 0; k < 8; k++) {
        outs[k] = sbuf(dev, wn * 28u);
        id<MTLCommandBuffer> c2 = [q commandBuffer];
        CHECK(bm_gpu_lidar_waveform_f32_encode(ctx, (__bridge void *)c2, mk(w_y, off4), nob(),
                                               mk(outs[k], 0), nob(), nob(), &h->wp) == BM_OK);
        [c2 commit];
        [cbs addObject:c2];
    }
    for (int k = 0; k < 8; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
        CHECK(memcmp(outs[k].contents, fptr(w_out, off4), wn * 28u) == 0);
    }
    bm_gpu_lidar_free(ctx);
}

static void test_hw_private_and_validation(id<MTLDevice> dev, id<MTLCommandQueue> q, hw_set *h)
{
    printf("  [hw] private buffers, GPU-side ARG > NONFINITE > RANGE, summary status codes...\n");
    bm_gpu_lidar *g = NULL, *c = NULL, *het = NULL, *au = NULL;
    CHECK(bm_gpu_lidar_create((__bridge void *)dev, (__bridge void *)q, BM_LIDAR_GPU, &g, NULL, 0) == BM_OK);
    CHECK(bm_gpu_lidar_create((__bridge void *)dev, (__bridge void *)q, BM_LIDAR_CPU, &c, NULL, 0) == BM_OK);
    CHECK(bm_gpu_lidar_create((__bridge void *)dev, (__bridge void *)q, BM_LIDAR_HETERO, &het, NULL, 0) == BM_OK);
    CHECK(bm_gpu_lidar_create((__bridge void *)dev, (__bridge void *)q, BM_LIDAR_AUTO, &au, NULL, 0) == BM_OK);
    bm_gpu_lidar *bad = (bm_gpu_lidar *)(uintptr_t)1u;
    CHECK(bm_gpu_lidar_create((__bridge void *)dev, (__bridge void *)q, (bm_lidar_mode)7, &bad, NULL, 0) == BM_ERR_ARG);
    CHECK(bad == NULL);
    if (g == NULL || c == NULL || het == NULL || au == NULL) return;

    id<MTLBuffer> wpriv = pbuf_from(dev, q, h->w_y);
    id<MTLBuffer> wo = sbuf(dev, h->wp.n_pulses * 28u);
    CHECK(bm_gpu_lidar_waveform_f32(g, mk(wpriv, 0), nob(), mk(wo, 0), nob(), &h->wp, NULL) == BM_OK);
    CHECK(max_rel_diff(fptr(wo, 0), h->w_ref, h->wp.n_pulses * 7u) < 1.0e-4);
    CHECK(bm_gpu_lidar_waveform_f32(c, mk(wpriv, 0), nob(), mk(wo, 0), nob(), &h->wp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_lidar_waveform_f32(het, mk(wpriv, 0), nob(), mk(wo, 0), nob(), &h->wp, NULL) == BM_ERR_ARG);
    bm_lidar_info ai;
    CHECK(bm_gpu_lidar_waveform_f32(au, mk(wpriv, 0), nob(), mk(wo, 0), nob(), &h->wp, &ai) == BM_OK);
    CHECK(ai.gpu_items == h->wp.n_pulses && ai.cpu_items == 0u);
    id<MTLBuffer> gpriv = pbuf_from(dev, q, h->g_pts);
    CHECK(bm_gpu_lidar_ground_f32(g, mk(gpriv, 0), mk(h->g_plane, 0), nob(), nob(), nob(), &h->gp, NULL) == BM_OK);
    CHECK(max_abs_diff(fptr(h->g_plane, 0), h->g_ref_plane, h->gp.n_scans * 4u) < 1.0e-5);

    // ARG beats NONFINITE: misaligned offset with a NaN parameter.
    bm_lidar_waveform_params wbad = h->wp;
    wbad.tol = NAN;
    CHECK(bm_gpu_lidar_waveform_f32(g, mk(h->w_y, 2), nob(), mk(wo, 0), nob(), &wbad, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_lidar_waveform_f32(g, mk(h->w_y, 0), nob(), mk(wo, 0), nob(), &wbad, NULL) == BM_ERR_NONFINITE);
    // Buffer too short.
    id<MTLBuffer> tiny = sbuf(dev, 64u);
    CHECK(bm_gpu_lidar_waveform_f32(g, mk(tiny, 0), nob(), mk(wo, 0), nob(), &h->wp, NULL) == BM_ERR_ARG);

    // Data errors found on the GPU: NONFINITE beats RANGE.
    const uint32_t fn = h->fp.n_points, fk = h->fp.k;
    id<MTLBuffer> fpts = sbuf(dev, fn * 16u), fnbr = sbuf(dev, fn * fk * 4u);
    id<MTLBuffer> fno = sbuf(dev, fn * 16u), ffh = sbuf(dev, fn * 33u * 4u);
    memcpy(fpts.contents, h->f_pts.contents, fn * 16u);
    memcpy(fnbr.contents, h->f_nbr.contents, fn * fk * 4u);
    ((uint32_t *)fnbr.contents)[fk * 700u + 3u] = fn + 5u;
    CHECK(bm_gpu_lidar_fpfh_f32(g, mk(fpts, 0), mk(fnbr, 0), mk(fno, 0), mk(ffh, 0), nob(), &h->fp, NULL) == BM_ERR_RANGE);
    fptr(fpts, 0)[4u * 900u + 1u] = NAN;
    CHECK(bm_gpu_lidar_fpfh_f32(g, mk(fpts, 0), mk(fnbr, 0), mk(fno, 0), mk(ffh, 0), nob(), &h->fp, NULL) == BM_ERR_NONFINITE);
    id<MTLBuffer> fs = sbuf(dev, 64u);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_lidar_fpfh_f32_encode(g, (__bridge void *)cb, mk(fpts, 0), mk(fnbr, 0), mk(fno, 0),
                                       mk(ffh, 0), nob(), mk(fs, 0), &h->fp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(((const float *)fs.contents)[3] == 1.0f && (((const uint32_t *)fs.contents)[11] & 3u) == 3u);

    const size_t nvb = (size_t)h->nd.p.grid_x * h->nd.p.grid_y * h->nd.p.grid_z * 48u;
    id<MTLBuffer> vox = sbuf(dev, nvb), npts = sbuf(dev, 16u * 1024u * 16u), npose = sbuf(dev, 16u * 48u);
    memcpy(vox.contents, h->n_vox.contents, nvb);
    memcpy(npts.contents, h->n_pts.contents, 16u * 1024u * 16u);
    fptr(vox, 0)[12u * 5u + 3u] = 0.25f;
    CHECK(bm_gpu_lidar_ndt_f32(g, mk(npts, 0), mk(vox, 0), nob(), mk(npose, 0), nob(), &h->nd.p, NULL) == BM_ERR_RANGE);
    CHECK(bm_gpu_lidar_ndt_f32(c, mk(npts, 0), mk(vox, 0), nob(), mk(npose, 0), nob(), &h->nd.p, NULL) == BM_ERR_RANGE);
    fptr(npts, 0)[4u * 5000u] = INFINITY;
    CHECK(bm_gpu_lidar_ndt_f32(g, mk(npts, 0), mk(vox, 0), nob(), mk(npose, 0), nob(), &h->nd.p, NULL) == BM_ERR_NONFINITE);

    const uint32_t C = h->pp.n_channels;
    id<MTLBuffer> bn = sbuf(dev, C * 20u), w = sbuf(dev, C * 36u);
    memcpy(bn.contents, h->p_bn.contents, C * 20u);
    memcpy(w.contents, h->p_w.contents, C * 36u);
    fptr(bn, 0)[5u * 2u + 4u] = -0.5f;
    CHECK(bm_gpu_lidar_pillar_f32(g, mk(h->p_pts, 0), mk(w, 0), mk(bn, 0), mk(h->p_bev, 0), nob(), nob(), &h->pp, NULL) == BM_ERR_RANGE);
    CHECK(bm_gpu_lidar_pillar_f32(het, mk(h->p_pts, 0), mk(w, 0), mk(bn, 0), mk(h->p_bev, 0), nob(), nob(), &h->pp, NULL) == BM_ERR_RANGE);
    fptr(w, 0)[7] = NAN;
    CHECK(bm_gpu_lidar_pillar_f32(g, mk(h->p_pts, 0), mk(w, 0), mk(bn, 0), mk(h->p_bev, 0), nob(), nob(), &h->pp, NULL) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_lidar_pillar_f32(het, mk(h->p_pts, 0), mk(w, 0), mk(bn, 0), mk(h->p_bev, 0), nob(), nob(), &h->pp, NULL) == BM_ERR_NONFINITE);

    id<MTLBuffer> winit = sbuf(dev, h->wp.n_pulses * 28u);
    for (uint32_t i = 0u; i < h->wp.n_pulses * 7u; i++) fptr(winit, 0)[i] = 1.0f;
    fptr(winit, 0)[7u * 9u + 3u] = 0.0f;
    CHECK(bm_gpu_lidar_waveform_f32(g, mk(h->w_y, 0), mk(winit, 0), mk(wo, 0), nob(), &h->wp, NULL) == BM_ERR_RANGE);

    bm_gpu_lidar_free(au);
    bm_gpu_lidar_free(het);
    bm_gpu_lidar_free(c);
    bm_gpu_lidar_free(g);
}

static void test_hw_hetero_splits(id<MTLDevice> dev, id<MTLCommandQueue> q, hw_set *h)
{
    printf("  [hw] HETERO extreme splits, off=4 fallback, n=1 fallback, 66-call recalibration...\n");
    bm_gpu_lidar *ctx = NULL;
    CHECK(bm_gpu_lidar_create((__bridge void *)dev, (__bridge void *)q, BM_LIDAR_HETERO, &ctx, NULL, 0) == BM_OK);
    if (ctx == NULL) return;
    CHECK(bm_gpu_lidar_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_lidar_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_lidar_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_lidar_set_split(ctx, 1.0f) == BM_ERR_RANGE);
    const uint32_t wn = h->wp.n_pulses;
    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_lidar_set_split(ctx, splits[si]) == BM_OK);
        bm_lidar_info hi;
        CHECK(bm_gpu_lidar_waveform_f32(ctx, mk(h->w_y, 0), nob(), mk(h->w_out, 0), nob(), &h->wp, &hi) == BM_OK);
        CHECK(hi.gpu_items > 0u && hi.cpu_items > 0u && hi.gpu_items + hi.cpu_items == wn);
        CHECK(max_rel_diff(fptr(h->w_out, 0), h->w_ref, wn * 7u) < 1.0e-4);
        CHECK(rel_close(hi.output_rms, h->w_info.output_rms, 1.0e-5));
    }
    CHECK(bm_gpu_lidar_set_split(ctx, 0.5f) == BM_OK);
    id<MTLBuffer> wo = sbuf(dev, wn * 28u + 4u);
    bm_lidar_info ho;
    CHECK(bm_gpu_lidar_waveform_f32(ctx, mk(h->w_y, 0), nob(), mk(wo, 4), nob(), &h->wp, &ho) == BM_OK);
    CHECK(ho.gpu_items == wn && ho.cpu_items == 0u);
    CHECK(max_rel_diff(fptr(wo, 4), h->w_ref, wn * 7u) < 1.0e-4);
    bm_lidar_waveform_params w1 = h->wp;
    w1.n_pulses = 1u;
    CHECK(bm_gpu_lidar_waveform_f32(ctx, mk(h->w_y, 0), nob(), mk(h->w_out, 0), nob(), &w1, &ho) == BM_OK);
    CHECK(ho.gpu_items == 1u && ho.cpu_items == 0u);
    CHECK(bm_gpu_lidar_set_split(ctx, 0.0f) == BM_OK);
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_lidar_waveform_f32(ctx, mk(h->w_y, 0), nob(), mk(h->w_out, 0), nob(), &h->wp, NULL) == BM_OK);
        CHECK(bm_gpu_lidar_ground_f32(ctx, mk(h->g_pts, 0), mk(h->g_plane, 0), nob(), nob(), nob(), &h->gp, NULL) == BM_OK);
    }
    CHECK(max_rel_diff(fptr(h->w_out, 0), h->w_ref, wn * 7u) < 1.0e-4);
    CHECK(max_abs_diff(fptr(h->g_plane, 0), h->g_ref_plane, h->gp.n_scans * 4u) < 1.0e-5);
    bm_gpu_lidar_free(ctx);
}

typedef struct hw_tsan_ctx {
    bm_gpu_lidar *shared;
    id<MTLCommandQueue> q;
    hw_set *h;
    uint32_t wid;
    id<MTLBuffer> out;
} hw_tsan_ctx;

static void *hw_tsan_thread(void *arg)
{
    hw_tsan_ctx *c = (hw_tsan_ctx *)arg;
    @autoreleasepool {
        for (int it = 0; it < 6; it++) {
            if (c->wid == 3u) CHECK(bm_gpu_lidar_set_split(c->shared, (it & 1) ? 0.5f : 0.0f) == BM_OK);
            if ((c->wid & 1u) == 0u) {
                CHECK(bm_gpu_lidar_waveform_f32(c->shared, mk(c->h->w_y, 0), nob(), mk(c->out, 0), nob(),
                                                &c->h->wp, NULL) == BM_OK);
            } else {
                id<MTLCommandBuffer> cb = [c->q commandBuffer];
                CHECK(bm_gpu_lidar_waveform_f32_encode(c->shared, (__bridge void *)cb, mk(c->h->w_y, 0), nob(),
                                                       mk(c->out, 0), nob(), nob(), &c->h->wp) == BM_OK);
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted);
            }
            CHECK(max_rel_diff(fptr(c->out, 0), c->h->w_ref, c->h->wp.n_pulses * 7u) < 1.0e-4);
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q, hw_set *h)
{
    printf("  [hw] 4-caller shared-context GPU / HETERO / _encode / set_split stress...\n");
    bm_gpu_lidar *shared = NULL;
    CHECK(bm_gpu_lidar_create((__bridge void *)dev, (__bridge void *)q, BM_LIDAR_HETERO, &shared, NULL, 0) == BM_OK);
    if (shared == NULL) return;
    pthread_t th[4];
    hw_tsan_ctx cs[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        cs[t].shared = shared;
        cs[t].q = q;
        cs[t].h = h;
        cs[t].wid = t;
        cs[t].out = sbuf(dev, h->wp.n_pulses * 28u);
        pthread_create(&th[t], NULL, hw_tsan_thread, &cs[t]);
    }
    for (uint32_t t = 0u; t < 4u; t++) pthread_join(th[t], NULL);
    bm_gpu_lidar_free(shared);
}

static void test_cpu_audit_hardening(void)
{
    printf("  [cpu] audit hardening (ndt_eval voxels, pillar priority, extreme wave/tukey)...\n");
    // 1. bm_cpu_lidar_ndt_eval_f32 must validate voxels_in (NONFINITE before RANGE).
    {
        bm_lidar_ndt_params np = bm_lidar_ndt_params_default(1u, 6u, 1u);
        np.grid_x = 2u;
        np.grid_y = 2u;
        np.grid_z = 2u;
        np.origin_x = 0.0f;
        np.origin_y = 0.0f;
        np.origin_z = 0.0f;
        float pts[24] = {0};
        float vox[8 * BM_LIDAR_NDT_VOXEL_STRIDE] = {0};
        float pose[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
        double sc = 0.0, grad[6] = {0}, hess[36] = {0};
        uint32_t matched = 0u;
        vox[3] = 2.0f;
        CHECK(bm_cpu_lidar_ndt_eval_f32(pts, vox, pose, &np, &sc, grad, hess, &matched) ==
              BM_ERR_RANGE);
        vox[12] = NAN;
        CHECK(bm_cpu_lidar_ndt_eval_f32(pts, vox, pose, &np, &sc, grad, hess, &matched) ==
              BM_ERR_NONFINITE);
    }
    // 2. bm_cpu_lidar_pillar_f32 must report NONFINITE in points_in before RANGE in bn_in.
    {
        bm_lidar_pillar_params pp = bm_lidar_pillar_params_default(1u, 4u, 2u);
        pp.grid_w = 4u;
        pp.grid_h = 4u;
        float pts[16] = {0};
        pts[4] = NAN;
        float wt[18] = {0};
        float bn[10] = {0};
        bn[4] = -1.0f; // negative variance = RANGE
        float bev[32] = {0};
        CHECK(bm_cpu_lidar_pillar_f32(pts, wt, bn, bev, NULL, NULL, &pp, NULL) ==
              BM_ERR_NONFINITE);
    }
    // 3. Extreme finite waveform (y = 1e38f) and diag darea overflow must never produce Inf with BM_OK.
    {
        bm_lidar_waveform_params wp = bm_lidar_waveform_params_default(1u, 16u, 1u);
        wp.n_iters = 4u;
        float y[16], out[4], dg[4];
        for (int t = 0; t < 16; t++) y[t] = 1.0e38f;
        bm_status st = bm_cpu_lidar_waveform_f32(y, NULL, out, dg, &wp, NULL);
        CHECK(st == BM_OK || st == BM_ERR_RANGE);
        if (st == BM_OK) {
            for (int k = 0; k < 4; k++) CHECK(isfinite(out[k]) && isfinite(dg[k]));
        }
        // darea overflow with finite baseline 0 and peak 1e37f over 64 samples
        bm_lidar_waveform_params wp2 = bm_lidar_waveform_params_default(1u, 64u, 1u);
        wp2.n_iters = 2u;
        float y2[64], init2[4] = {0.0f, 1.0e37f, 32.0f, 10.0f};
        for (int t = 0; t < 64; t++) y2[t] = (t >= 4 && t < 60) ? 1.0e37f : 0.0f;
        CHECK(bm_cpu_lidar_waveform_f32(y2, init2, out, dg, &wp2, NULL) == BM_ERR_RANGE);
    }
    // 4. GICP Tukey with huge finite robust_k = 1e20f must stay finite and succeed.
    {
        bm_lidar_gicp_params cp = bm_lidar_gicp_params_default(1u, 8u, 4u);
        cp.robust = BM_LIDAR_ROBUST_TUKEY;
        cp.robust_k = 1.0e20f;
        float src[32], tgt[32], pose[12], dg[4];
        for (int i = 0; i < 8; i++) {
            float x = (float)(i & 1), y = (float)((i >> 1) & 1), z = (float)((i >> 2) & 1);
            src[i * 4 + 0] = x; src[i * 4 + 1] = y; src[i * 4 + 2] = z; src[i * 4 + 3] = 0.0f;
            tgt[i * 4 + 0] = x + 0.1f; tgt[i * 4 + 1] = y - 0.05f; tgt[i * 4 + 2] = z + 0.02f; tgt[i * 4 + 3] = 0.0f;
        }
        CHECK(bm_cpu_lidar_gicp_f32(src, tgt, NULL, NULL, NULL, pose, dg, &cp, NULL) == BM_OK);
        for (int k = 0; k < 12; k++) CHECK(isfinite(pose[k]));
        for (int k = 0; k < 4; k++) CHECK(isfinite(dg[k]));
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q, hw_set *h)
{
    printf("  [hw] audit hardening (Tukey 1e20, extreme wave OOB, ground RMS, 12x unretained _encode)...\n");
    bm_gpu_lidar *g = NULL;
    CHECK(bm_gpu_lidar_create((__bridge void *)dev, (__bridge void *)q, BM_LIDAR_GPU, &g, NULL, 0) == BM_OK);
    if (g == NULL) return;

    // 1. GICP Tukey with robust_k = 1e20f must match CPU with zero NaN.
    {
        bm_lidar_gicp_params cp = bm_lidar_gicp_params_default(1u, 8u, 4u);
        cp.robust = BM_LIDAR_ROBUST_TUKEY;
        cp.robust_k = 1.0e20f;
        id<MTLBuffer> sb = sbuf(dev, 32u * 4u), tb = sbuf(dev, 32u * 4u);
        id<MTLBuffer> pb = sbuf(dev, 12u * 4u), db = sbuf(dev, 4u * 4u);
        float *src = fptr(sb, 0), *tgt = fptr(tb, 0);
        for (int i = 0; i < 8; i++) {
            float x = (float)(i & 1), y = (float)((i >> 1) & 1), z = (float)((i >> 2) & 1);
            src[i * 4 + 0] = x; src[i * 4 + 1] = y; src[i * 4 + 2] = z; src[i * 4 + 3] = 0.0f;
            tgt[i * 4 + 0] = x + 0.1f; tgt[i * 4 + 1] = y - 0.05f; tgt[i * 4 + 2] = z + 0.02f; tgt[i * 4 + 3] = 0.0f;
        }
        float cpose[12], cdg[4];
        CHECK(bm_cpu_lidar_gicp_f32(src, tgt, NULL, NULL, NULL, cpose, cdg, &cp, NULL) == BM_OK);
        CHECK(bm_gpu_lidar_gicp_f32(g, mk(sb, 0), mk(tb, 0), nob(), nob(), nob(),
                                    mk(pb, 0), mk(db, 0), &cp, NULL) == BM_OK);
        CHECK(max_abs_diff(fptr(pb, 0), cpose, 12u) < 1.0e-4);
        for (int k = 0; k < 4; k++) CHECK(isfinite(fptr(db, 0)[k]));
    }

    // 2. Extreme finite waveform (y = 1e38f) must not fault GPU threadgroup memory, and darea overflow returns RANGE.
    {
        bm_lidar_waveform_params wp = bm_lidar_waveform_params_default(1u, 16u, 1u);
        wp.n_iters = 4u;
        id<MTLBuffer> yb = sbuf(dev, 16u * 4u), ob = sbuf(dev, 4u * 4u), db = sbuf(dev, 4u * 4u);
        for (int t = 0; t < 16; t++) fptr(yb, 0)[t] = 1.0e38f;
        bm_status gst = bm_gpu_lidar_waveform_f32(g, mk(yb, 0), nob(), mk(ob, 0), mk(db, 0), &wp, NULL);
        CHECK(gst == BM_OK || gst == BM_ERR_RANGE);
        if (gst == BM_OK) {
            for (int k = 0; k < 4; k++) CHECK(isfinite(fptr(ob, 0)[k]) && isfinite(fptr(db, 0)[k]));
        }
        bm_lidar_waveform_params wp2 = bm_lidar_waveform_params_default(1u, 64u, 1u);
        wp2.n_iters = 2u;
        id<MTLBuffer> yb2 = sbuf(dev, 64u * 4u), ib2 = sbuf(dev, 4u * 4u);
        for (int t = 0; t < 64; t++) fptr(yb2, 0)[t] = (t >= 4 && t < 60) ? 1.0e37f : 0.0f;
        float init2[4] = {0.0f, 1.0e37f, 32.0f, 10.0f};
        memcpy(fptr(ib2, 0), init2, sizeof init2);
        CHECK(bm_gpu_lidar_waveform_f32(g, mk(yb2, 0), mk(ib2, 0), mk(ob, 0), mk(db, 0), &wp2, NULL) ==
              BM_ERR_RANGE);
    }

    // 3. Ground inlier RMS with hv ~ 1e20f <= tau must not overflow to +Inf on GPU.
    {
        bm_lidar_ground_params gp = bm_lidar_ground_params_default(1u, 6u, 8u);
        gp.n_refine = 0u;
        gp.dist_thresh = 1.0e25f;
        gp.min_nz = 0.0f;
        id<MTLBuffer> pb = sbuf(dev, 6u * 16u), plb = sbuf(dev, 16u), db = sbuf(dev, 16u);
        float pts[24] = {
            0.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0e20f, 0.0f,
            1.0f, 1.0f, 1.0e20f, 0.0f,
            2.0f, 0.0f, -1.0e20f, 0.0f,
        };
        memcpy(fptr(pb, 0), pts, sizeof pts);
        float cpl[4], cdg[4];
        bm_lidar_info ci, gi;
        CHECK(bm_cpu_lidar_ground_f32(pts, cpl, NULL, NULL, cdg, &gp, &ci) == BM_OK);
        CHECK(bm_gpu_lidar_ground_f32(g, mk(pb, 0), mk(plb, 0), nob(), nob(), mk(db, 0), &gp, &gi) == BM_OK);
        CHECK(isfinite(fptr(db, 0)[2]) && isfinite(gi.aux_value));
        CHECK(rel_close(fptr(db, 0)[2], cdg[2], 1.0e-4));
    }

    // 4. 12 chained _encode ops (> LIDAR_POOL_KEEP=8) in one unretained CB must keep all scratch alive.
    {
        id<MTLBuffer> outs[12];
        for (int k = 0; k < 12; k++) outs[k] = sbuf(dev, h->wp.n_pulses * 28u);
        id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
        CHECK(cb != nil);
        for (int k = 0; k < 12; k++) {
            CHECK(bm_gpu_lidar_waveform_f32_encode(g, (__bridge void *)cb, mk(h->w_y, 0), nob(),
                                                   mk(outs[k], 0), nob(), nob(), &h->wp) == BM_OK);
        }
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        for (int k = 0; k < 12; k++) {
            CHECK(max_rel_diff(fptr(outs[k], 0), h->w_ref, h->wp.n_pulses * 7u) < 1.0e-4);
        }
    }

    bm_gpu_lidar_free(g);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = (argc >= 2 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            printf("test_lidar (CPU / non-hw)\n");
            test_cpu_validation();
            test_cpu_ground();
            test_cpu_fpfh();
            test_cpu_ndt();
            test_cpu_gicp();
            test_cpu_pillar();
            test_cpu_waveform();
            test_cpu_mt_and_hardening();
            test_cpu_audit_hardening();
        } else {
            printf("test_lidar hw (Metal GPU + HETERO)\n");
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            CHECK(dev != nil);
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (dev != nil && q != nil) {
                hw_set h;
                hw_set_build(dev, &h);
                test_hw_parity_all_modes(dev, q, &h);
                test_hw_encode_chain(dev, q, &h);
                test_hw_private_and_validation(dev, q, &h);
                test_hw_hetero_splits(dev, q, &h);
                test_hw_tsan_stress(dev, q, &h);
                test_hw_audit_hardening(dev, q, &h);
                hw_set_free(&h);
            }
        }
        int f = atomic_load(&g_failures);
        int c = atomic_load(&g_checks);
        printf("test_lidar%s: %d checks, %d failures\n", run_hw ? " hw" : "", c, f);
        return f == 0 ? 0 : 1;
    }
}
