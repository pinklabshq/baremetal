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

#include <baremetal/mesh.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define MESHVS_CPU_THREADS 10u
#define MESHVS_TRIAL_SAMPLES 3
#define MESHVS_TRIAL_WARM_NS 15000000ull
#define MESHVS_SPIN_TIMEOUT_NS 60000000000ull
#define MESHVS_MAX_CANDS 16
#define MESHVS_MAX_RAM_BYTES (6ull << 30)
#define MESHVS_MPSG_MAX_VERTS 1100000u
#define MESHVS_PI 3.14159265358979323846
#define MESHVS_TWO_PI 6.28318530717958647692
#define MESHVS_AREA_EPS 1.0e-30f

typedef enum meshvs_kind {
    MVS_HETERO_CURV = 0,
    MVS_HETERO_SPMV = 1,
    MVS_GPU_TAUBIN = 2,
    MVS_GPU_IMPLICIT = 3,
    MVS_GPU_GEODESIC = 4,
    MVS_GPU_ARAP = 5,
} meshvs_kind;

typedef enum meshvs_cand {
    MC_GCD_10C = 0,
    MC_MPSG_L1 = 1,
    MC_MPSG_L0 = 2,
    MC_MPSG_EX_L1 = 3,
    MC_MPSG_EX_L0 = 4,
    MC_MPSG_L1_EV = 5,
    MC_MPSG_L0_EV = 6,
    MC_MPSG_EX_L1_EV = 7,
    MC_MPSG_EX_L0_EV = 8,
    MC_ACC_SYM = 9,
    MC_ACC_ORD = 10,
} meshvs_cand;

static id<MTLDevice> g_mvs_dev;
static id<MTLCommandQueue> g_mvs_q;
static id<MTLSharedEvent> g_mvs_ev;
static uint64_t g_mvs_sig;

static bm_status mvs_open_metal(char *message, size_t message_size)
{
    if (g_mvs_dev != nil) {
        return BM_OK;
    }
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
    g_mvs_dev = dev;
    g_mvs_q = q;
    g_mvs_ev = ev;
    return BM_OK;
}

static void mvs_silent_sparse_err(const char *msg)
{
    (void)msg;
}

static inline uint64_t mvs_sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double mvs_rng_sym(uint64_t *s)
{
    return ((double)(mvs_sm64(s) >> 11) * 0x1.0p-53) * 2.0 - 1.0;
}

static int mvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double mvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> mvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_mvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status mvs_wait_mps_cb(MPSCommandBuffer *mcb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_mvs_sig;
        [mcb encodeSignalEvent:g_mvs_ev value:sig];
        [mcb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_mvs_ev.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > MESHVS_SPIN_TIMEOUT_NS) {
                [mcb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
        return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [mcb commit];
    [mcb waitUntilCompleted];
    return mcb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

static inline float mvs_clampf(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

// ---------------------------------------------------------------------------
// Fast O(V) Deterministic Surface Mesh Generators (Icosphere & Torus)
// ---------------------------------------------------------------------------

typedef struct edge_ht {
    uint64_t *keys;
    uint32_t *vals;
    uint32_t mask;
} edge_ht;

static int edge_ht_init(edge_ht *ht, uint32_t expected)
{
    uint32_t cap = 64u;
    while (cap < expected * 2u) {
        cap <<= 1u;
    }
    ht->keys = (uint64_t *)malloc((size_t)cap * sizeof(uint64_t));
    ht->vals = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    if (!ht->keys || !ht->vals) {
        free(ht->keys);
        free(ht->vals);
        ht->keys = NULL;
        ht->vals = NULL;
        return 0;
    }
    memset(ht->keys, 0xFF, (size_t)cap * sizeof(uint64_t));
    ht->mask = cap - 1u;
    return 1;
}

static void edge_ht_free(edge_ht *ht)
{
    free(ht->keys);
    free(ht->vals);
    ht->keys = NULL;
    ht->vals = NULL;
}

static inline uint32_t edge_ht_hash(uint64_t k, uint32_t mask)
{
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    return (uint32_t)k & mask;
}

static uint32_t ico_midpoint(edge_ht *ht, uint32_t a, uint32_t b, double *verts,
                             uint32_t *nv, double radius)
{
    uint64_t lo = a < b ? a : b;
    uint64_t hi = a < b ? b : a;
    uint64_t key = (lo << 32) | hi;
    uint32_t slot = edge_ht_hash(key, ht->mask);
    while (ht->keys[slot] != UINT64_MAX) {
        if (ht->keys[slot] == key) {
            return ht->vals[slot];
        }
        slot = (slot + 1u) & ht->mask;
    }
    uint32_t id = (*nv)++;
    double mx = 0.5 * (verts[3u * (size_t)a + 0u] + verts[3u * (size_t)b + 0u]);
    double my = 0.5 * (verts[3u * (size_t)a + 1u] + verts[3u * (size_t)b + 1u]);
    double mz = 0.5 * (verts[3u * (size_t)a + 2u] + verts[3u * (size_t)b + 2u]);
    double len = sqrt(mx * mx + my * my + mz * mz);
    double s = radius / len;
    verts[3u * (size_t)id + 0u] = mx * s;
    verts[3u * (size_t)id + 1u] = my * s;
    verts[3u * (size_t)id + 2u] = mz * s;
    ht->keys[slot] = key;
    ht->vals[slot] = id;
    return id;
}

static int find_ico_subdiv(uint32_t v)
{
    for (int sub = 1; sub <= 9; sub++) {
        uint64_t expected = 10ull * (1ull << (2 * sub)) + 2ull;
        if (expected == (uint64_t)v) {
            return sub;
        }
    }
    return -1;
}

static bm_status build_mesh_for_v(uint32_t target_v, float **verts_out,
                                  uint32_t **faces_out, uint32_t *nv_out,
                                  uint32_t *nf_out, int *is_sphere_out)
{
    if (target_v < 16u) {
        return BM_ERR_RANGE;
    }
    const int sub = find_ico_subdiv(target_v);
    if (sub >= 1) {
        const double radius = 2.0;
        const uint32_t final_nv = target_v;
        const uint32_t final_nf = 20u << (2 * sub);
        double *vd = (double *)malloc(3u * (size_t)final_nv * sizeof(double));
        uint32_t *f = (uint32_t *)malloc(3u * 20u * sizeof(uint32_t));
        if (!vd || !f) {
            free(vd);
            free(f);
            return BM_ERR_MEMORY;
        }
        const double phi = 0.5 * (1.0 + sqrt(5.0));
        const double iv[12][3] = {
            {-1, phi, 0},  {1, phi, 0},  {-1, -phi, 0}, {1, -phi, 0},
            {0, -1, phi},  {0, 1, phi},  {0, -1, -phi}, {0, 1, -phi},
            {phi, 0, -1},  {phi, 0, 1},  {-phi, 0, -1}, {-phi, 0, 1},
        };
        const uint32_t ifa[20][3] = {
            {0, 11, 5},  {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
            {1, 5, 9},   {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
            {3, 9, 4},   {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
            {4, 9, 5},   {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1},
        };
        for (uint32_t i = 0u; i < 12u; i++) {
            double l = sqrt(iv[i][0] * iv[i][0] + iv[i][1] * iv[i][1] +
                            iv[i][2] * iv[i][2]);
            vd[3u * i + 0u] = iv[i][0] * radius / l;
            vd[3u * i + 1u] = iv[i][1] * radius / l;
            vd[3u * i + 2u] = iv[i][2] * radius / l;
        }
        for (uint32_t i = 0u; i < 20u; i++) {
            f[3u * i + 0u] = ifa[i][0];
            f[3u * i + 1u] = ifa[i][1];
            f[3u * i + 2u] = ifa[i][2];
        }
        uint32_t nv = 12u;
        uint32_t nf = 20u;
        for (int s = 0; s < sub; s++) {
            edge_ht ht;
            if (!edge_ht_init(&ht, (3u * nf) / 2u + 16u)) {
                free(vd);
                free(f);
                return BM_ERR_MEMORY;
            }
            uint32_t *f2 =
                (uint32_t *)malloc(12u * (size_t)nf * sizeof(uint32_t));
            if (!f2) {
                edge_ht_free(&ht);
                free(vd);
                free(f);
                return BM_ERR_MEMORY;
            }
            for (uint32_t t = 0u; t < nf; t++) {
                uint32_t a = f[3u * (size_t)t + 0u];
                uint32_t b = f[3u * (size_t)t + 1u];
                uint32_t c = f[3u * (size_t)t + 2u];
                uint32_t ab = ico_midpoint(&ht, a, b, vd, &nv, radius);
                uint32_t bc = ico_midpoint(&ht, b, c, vd, &nv, radius);
                uint32_t ca = ico_midpoint(&ht, c, a, vd, &nv, radius);
                size_t o = 12u * (size_t)t;
                f2[o + 0u] = a;  f2[o + 1u] = ab; f2[o + 2u] = ca;
                f2[o + 3u] = b;  f2[o + 4u] = bc; f2[o + 5u] = ab;
                f2[o + 6u] = c;  f2[o + 7u] = ca; f2[o + 8u] = bc;
                f2[o + 9u] = ab; f2[o + 10u] = bc; f2[o + 11u] = ca;
            }
            edge_ht_free(&ht);
            free(f);
            f = f2;
            nf *= 4u;
        }
        float *vf = (float *)malloc(3u * (size_t)final_nv * sizeof(float));
        if (!vf) {
            free(vd);
            free(f);
            return BM_ERR_MEMORY;
        }
        for (size_t i = 0u; i < 3u * (size_t)final_nv; i++) {
            vf[i] = (float)vd[i];
        }
        free(vd);
        *verts_out = vf;
        *faces_out = f;
        *nv_out = final_nv;
        *nf_out = final_nf;
        *is_sphere_out = 1;
        return BM_OK;
    }

    // Closed genus-1 torus with nu * nv == target_v (or exact 1-to-3 face
    // splits for prime/non-factorable target_v).
    uint32_t nu = (uint32_t)floor(sqrt((double)target_v));
    uint32_t nv_g = 0u;
    for (uint32_t d = nu; d >= 4u; d--) {
        if (target_v % d == 0u && target_v / d >= 4u) {
            nu = d;
            nv_g = target_v / d;
            break;
        }
    }
    uint32_t extra = 0u;
    if (nv_g == 0u) {
        nu = (uint32_t)floor(sqrt((double)target_v));
        if (nu < 4u) nu = 4u;
        nv_g = target_v / nu;
        if (nv_g < 4u) nv_g = 4u;
        while (nu * nv_g > target_v) {
            if (nv_g > 4u) nv_g--;
            else nu--;
        }
        extra = target_v - nu * nv_g;
    }

    const uint32_t base_v = nu * nv_g;
    const uint32_t base_f = 2u * base_v;
    const uint32_t final_f = base_f + 2u * extra;
    float *vf = (float *)malloc(3u * (size_t)target_v * sizeof(float));
    uint32_t *f = (uint32_t *)malloc(3u * (size_t)final_f * sizeof(uint32_t));
    if (!vf || !f) {
        free(vf);
        free(f);
        return BM_ERR_MEMORY;
    }
    const double R = 2.0, r = 0.7;
    for (uint32_t j = 0u; j < nv_g; j++) {
        double v = MESHVS_TWO_PI * (double)j / (double)nv_g;
        double cv = cos(v), sv = sin(v);
        for (uint32_t i = 0u; i < nu; i++) {
            double u = MESHVS_TWO_PI * (double)i / (double)nu;
            uint32_t id = j * nu + i;
            vf[3u * (size_t)id + 0u] = (float)((R + r * cv) * cos(u));
            vf[3u * (size_t)id + 1u] = (float)((R + r * cv) * sin(u));
            vf[3u * (size_t)id + 2u] = (float)(r * sv);
        }
    }
    uint32_t q = 0u;
    for (uint32_t j = 0u; j < nv_g; j++) {
        uint32_t jn = (j + 1u) % nv_g;
        for (uint32_t i = 0u; i < nu; i++) {
            uint32_t in = (i + 1u) % nu;
            uint32_t a = j * nu + i;
            uint32_t b = j * nu + in;
            uint32_t c = jn * nu + i;
            uint32_t d = jn * nu + in;
            f[3u * (size_t)q + 0u] = a; f[3u * (size_t)q + 1u] = b; f[3u * (size_t)q + 2u] = d;
            q++;
            f[3u * (size_t)q + 0u] = a; f[3u * (size_t)q + 1u] = d; f[3u * (size_t)q + 2u] = c;
            q++;
        }
    }
    for (uint32_t e = 0u; e < extra; e++) {
        uint32_t fi = e % base_f;
        uint32_t a = f[3u * (size_t)fi + 0u];
        uint32_t b = f[3u * (size_t)fi + 1u];
        uint32_t c = f[3u * (size_t)fi + 2u];
        uint32_t nv_id = base_v + e;
        vf[3u * (size_t)nv_id + 0u] =
            (vf[3u * a + 0u] + vf[3u * b + 0u] + vf[3u * c + 0u]) / 3.0f;
        vf[3u * (size_t)nv_id + 1u] =
            (vf[3u * a + 1u] + vf[3u * b + 1u] + vf[3u * c + 1u]) / 3.0f;
        vf[3u * (size_t)nv_id + 2u] =
            (vf[3u * a + 2u] + vf[3u * b + 2u] + vf[3u * c + 2u]) / 3.0f;
        f[3u * (size_t)fi + 2u] = nv_id;
        f[3u * (size_t)q + 0u] = b; f[3u * (size_t)q + 1u] = c; f[3u * (size_t)q + 2u] = nv_id;
        q++;
        f[3u * (size_t)q + 0u] = c; f[3u * (size_t)q + 1u] = a; f[3u * (size_t)q + 2u] = nv_id;
        q++;
    }
    *verts_out = vf;
    *faces_out = f;
    *nv_out = target_v;
    *nf_out = final_f;
    *is_sphere_out = 0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Strict Pure-Double Verification Helpers (100% Elements, Strict &&)
// ---------------------------------------------------------------------------

static void mvs_check_vec_strict(const float *got, const double *ref, size_t n,
                                 double max_rel, double max_abs_tol, int *pass,
                                 double *rel_out, double *abs_out)
{
    int fin = 1;
    double num = 0.0, den = 0.0, mabs = 0.0;
    for (size_t i = 0u; i < n; i++) {
        float gv = got[i];
        if (!isfinite(gv)) {
            fin = 0;
            break;
        }
        double d = (double)gv - ref[i];
        double ad = fabs(d);
        if (ad > mabs) mabs = ad;
        num += d * d;
        den += ref[i] * ref[i];
    }
    double rel = fin ? (den > 0.0 ? sqrt(num / den) : sqrt(num)) : INFINITY;
    *rel_out = rel;
    *abs_out = fin ? mabs : INFINITY;
    *pass = fin && isfinite(rel) && (rel <= max_rel) && (mabs <= max_abs_tol);
}

static void mvs_ref_ddg_f64(const bm_mesh_topo *t, const float *verts,
                            double cot_clamp, double *ew_out, double *dg_out,
                            double *ar_out, double *nm_out, double *h_out,
                            double *k_out, double *lp_out, int *oom_flag)
{
    const uint32_t nv = t->n_verts;
    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            uint32_t v0 = (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
            uint32_t v1 =
                (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
            for (uint32_t i = v0; i < v1; i++) {
                double px = verts[3u * (size_t)i + 0u];
                double py = verts[3u * (size_t)i + 1u];
                double pz = verts[3u * (size_t)i + 2u];
                uint32_t e0 = t->adj_ptr[i], e1 = t->adj_ptr[i + 1u];
                uint32_t deg = e1 - e0;
                double wbuf[64];
                double *w = (deg <= 64u) ? wbuf : (double *)calloc(deg, sizeof(double));
                if (w == NULL) {
                    __atomic_store_n(oom_flag, 1, __ATOMIC_RELAXED);
                    return;
                }
                if (deg <= 64u) memset(w, 0, deg * sizeof(double));
                double area = 0.0, nx_a = 0.0, ny_a = 0.0, nz_a = 0.0, th = 0.0;
                for (uint32_t idx = t->vf_ptr[i]; idx < t->vf_ptr[i + 1u]; idx++) {
                    uint32_t fc = t->vf_fc[idx];
                    uint32_t f = fc >> 2, c = fc & 3u;
                    uint32_t j = t->faces[3u * (size_t)f + (c + 1u) % 3u];
                    uint32_t k = t->faces[3u * (size_t)f + (c + 2u) % 3u];
                    double e1x = (double)verts[3u * (size_t)j + 0u] - px;
                    double e1y = (double)verts[3u * (size_t)j + 1u] - py;
                    double e1z = (double)verts[3u * (size_t)j + 2u] - pz;
                    double e2x = (double)verts[3u * (size_t)k + 0u] - px;
                    double e2y = (double)verts[3u * (size_t)k + 1u] - py;
                    double e2z = (double)verts[3u * (size_t)k + 2u] - pz;
                    double e3x = (double)verts[3u * (size_t)k + 0u] -
                                 (double)verts[3u * (size_t)j + 0u];
                    double e3y = (double)verts[3u * (size_t)k + 1u] -
                                 (double)verts[3u * (size_t)j + 1u];
                    double e3z = (double)verts[3u * (size_t)k + 2u] -
                                 (double)verts[3u * (size_t)j + 2u];
                    double nfx = e1y * e2z - e1z * e2y;
                    double nfy = e1z * e2x - e1x * e2z;
                    double nfz = e1x * e2y - e1y * e2x;
                    double da = sqrt(nfx * nfx + nfy * nfy + nfz * nfz);
                    double di = e1x * e2x + e1y * e2y + e1z * e2z;
                    double dj = -(e1x * e3x + e1y * e3y + e1z * e3z);
                    double dk = e2x * e3x + e2y * e3y + e2z * e3z;
                    double cj = dj / da, ck = dk / da;
                    if (di >= 0.0 && dj >= 0.0 && dk >= 0.0) {
                        double l1 = e1x * e1x + e1y * e1y + e1z * e1z;
                        double l2 = e2x * e2x + e2y * e2y + e2z * e2z;
                        area += 0.125 * (l1 * ck + l2 * cj);
                    } else if (di < 0.0) {
                        area += 0.25 * da;
                    } else {
                        area += 0.125 * da;
                    }
                    nx_a += nfx; ny_a += nfy; nz_a += nfz;
                    th += atan2(da, di);
                    if (w != NULL) {
                        for (uint32_t r = 0u; r < deg; r++) {
                            if (t->adj_col[e0 + r] == j) w[r] += 0.5 * ck;
                            else if (t->adj_col[e0 + r] == k) w[r] += 0.5 * cj;
                        }
                    }
                }
                double dg = 0.0, lxx = 0.0, lxy = 0.0, lxz = 0.0;
                for (uint32_t r = 0u; r < deg; r++) {
                    double wr = w != NULL ? w[r] : 0.0;
                    if (wr < 0.0) wr = 0.0;
                    if (wr > cot_clamp) wr = cot_clamp;
                    if (ew_out != NULL) ew_out[e0 + r] = wr;
                    dg += wr;
                    uint32_t nb = t->adj_col[e0 + r];
                    lxx += wr * (px - (double)verts[3u * (size_t)nb + 0u]);
                    lxy += wr * (py - (double)verts[3u * (size_t)nb + 1u]);
                    lxz += wr * (pz - (double)verts[3u * (size_t)nb + 2u]);
                }
                if (w != wbuf) free(w);
                if (dg_out != NULL) dg_out[i] = dg;
                if (ar_out != NULL) ar_out[i] = area;
                if (nm_out != NULL) {
                    double nl = sqrt(nx_a * nx_a + ny_a * ny_a + nz_a * nz_a);
                    nm_out[3u * (size_t)i + 0u] = nl > 1e-30 ? nx_a / nl : 0.0;
                    nm_out[3u * (size_t)i + 1u] = nl > 1e-30 ? ny_a / nl : 0.0;
                    nm_out[3u * (size_t)i + 2u] = nl > 1e-30 ? nz_a / nl : 0.0;
                }
                if (h_out != NULL) {
                    h_out[i] = sqrt(lxx * lxx + lxy * lxy + lxz * lxz) / (2.0 * area);
                }
                if (k_out != NULL) {
                    k_out[i] = (MESHVS_TWO_PI - th) / area;
                }
                if (lp_out != NULL) {
                    lp_out[3u * (size_t)i + 0u] = lxx;
                    lp_out[3u * (size_t)i + 1u] = lxy;
                    lp_out[3u * (size_t)i + 2u] = lxz;
                }
            }
        });
}

// ---------------------------------------------------------------------------
// CSC Sparse Matrix Assembly for Apple Accelerate SparseMultiply / SparseSolve
// ---------------------------------------------------------------------------

typedef struct csc_entry {
    int row;
    float val;
} csc_entry;

static int cmp_csc_entry(const void *a, const void *b)
{
    int ra = ((const csc_entry *)a)->row;
    int rb = ((const csc_entry *)b)->row;
    return (ra > rb) - (ra < rb);
}

// Builds V x V symmetric-lower and ordinary CSC matrices for
//   A = alpha_m * M + beta_l * L
// with optional Dirichlet identity rows/cols on fixed[] or pin_vertex.
static bm_status build_scalar_csc(const bm_mesh_topo *t, const float *edge_w,
                                  const float *diag, const float *area,
                                  const uint8_t *fixed, uint32_t pin_vertex,
                                  float alpha_m, float beta_l,
                                  long **sym_cs_out, int **sym_ri_out,
                                  float **sym_val_out, long **ord_cs_out,
                                  int **ord_ri_out, float **ord_val_out)
{
    const uint32_t nv = t->n_verts;
    const size_t max_ord = (size_t)nv + (size_t)t->nnz_off;
    const size_t max_sym = (size_t)nv + (size_t)t->nnz_off / 2u + (size_t)nv;
    long *scs = (long *)malloc(((size_t)nv + 1u) * sizeof(long));
    int *sri = (int *)malloc(max_sym * sizeof(int));
    float *sval = (float *)malloc(max_sym * sizeof(float));
    long *ocs = (long *)malloc(((size_t)nv + 1u) * sizeof(long));
    int *ori = (int *)malloc(max_ord * sizeof(int));
    float *oval = (float *)malloc(max_ord * sizeof(float));
    if (!scs || !sri || !sval || !ocs || !ori || !oval) {
        free(scs); free(sri); free(sval);
        free(ocs); free(ori); free(oval);
        return BM_ERR_MEMORY;
    }

    long sp = 0, op = 0;
    csc_entry stack_e[64];
    for (uint32_t j = 0u; j < nv; j++) {
        scs[j] = sp;
        ocs[j] = op;
        const int j_fx = (j == pin_vertex) || (fixed != NULL && fixed[j] != 0u);
        if (j_fx) {
            sri[sp] = (int)j;
            sval[sp] = 1.0f;
            sp++;
            ori[op] = (int)j;
            oval[op] = 1.0f;
            op++;
            continue;
        }
        const uint32_t e0 = t->adj_ptr[j], e1 = t->adj_ptr[j + 1u];
        const uint32_t deg = e1 - e0;
        csc_entry *ent =
            (deg + 1u <= 64u)
                ? stack_e
                : (csc_entry *)malloc((size_t)(deg + 1u) * sizeof(csc_entry));
        if (!ent) {
            free(scs); free(sri); free(sval);
            free(ocs); free(ori); free(oval);
            return BM_ERR_MEMORY;
        }
        uint32_t cnt = 0u;
        float dval =
            ((alpha_m != 0.0f && area != NULL) ? alpha_m * area[j] : 0.0f) +
            beta_l * diag[j];
        ent[cnt++] = (csc_entry){.row = (int)j, .val = dval};
        for (uint32_t e = e0; e < e1; e++) {
            uint32_t i = t->adj_col[e];
            const int i_fx =
                (i == pin_vertex) || (fixed != NULL && fixed[i] != 0u);
            if (i_fx) continue;
            ent[cnt++] = (csc_entry){.row = (int)i, .val = -beta_l * edge_w[e]};
        }
        qsort(ent, cnt, sizeof(csc_entry), cmp_csc_entry);
        for (uint32_t k = 0u; k < cnt; k++) {
            ori[op] = ent[k].row;
            oval[op] = ent[k].val;
            op++;
            if (ent[k].row >= (int)j) {
                sri[sp] = ent[k].row;
                sval[sp] = ent[k].val;
                sp++;
            }
        }
        if (ent != stack_e) free(ent);
    }
    scs[nv] = sp;
    ocs[nv] = op;
    *sym_cs_out = scs;
    *sym_ri_out = sri;
    *sym_val_out = sval;
    *ord_cs_out = ocs;
    *ord_ri_out = ori;
    *ord_val_out = oval;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Zero-Malloc 10-Core GCD Baselines & Accelerate $NEWLAPACK / SparseSolve
// ---------------------------------------------------------------------------

typedef struct gcd_mesh_ws {
    float *tmp_v0;     // 3 * nv
    float *tmp_v1;     // 3 * nv
    float *r_buf;      // 3 * nv
    float *p_buf;      // 3 * nv
    float *q_buf;      // 3 * nv
    float *inv_d;      // nv
    float *rhs_buf;    // 3 * nv
    float *u_buf;      // nv
    float *fg_buf;     // 3 * nf
    float *rots_buf;   // 9 * nv
    float *col_x;      // 3 * nv (column-major V x 3 for Accelerate)
    float *col_b;      // 3 * nv (column-major V x 3 for Accelerate)
    float *col_y;      // 3 * nv (column-major V x 3 for Accelerate)
    float *svd_work;   // MESHVS_CPU_THREADS * 64 (for $NEWLAPACK sgesvd_)
} gcd_mesh_ws;

static void gcd_mesh_ws_free(gcd_mesh_ws *w)
{
    free(w->tmp_v0); free(w->tmp_v1);
    free(w->r_buf); free(w->p_buf); free(w->q_buf); free(w->inv_d);
    free(w->rhs_buf); free(w->u_buf); free(w->fg_buf); free(w->rots_buf);
    free(w->col_x); free(w->col_b); free(w->col_y); free(w->svd_work);
    memset(w, 0, sizeof *w);
}

static bm_status gcd_mesh_ws_init(gcd_mesh_ws *w, uint32_t nv, uint32_t nf,
                                  meshvs_kind kind)
{
    memset(w, 0, sizeof *w);
    const size_t v3 = (size_t)nv * 3u * sizeof(float);
    const size_t v1 = (size_t)nv * sizeof(float);
    if (kind == MVS_GPU_TAUBIN) {
        w->tmp_v0 = (float *)malloc(v3);
        w->tmp_v1 = (float *)malloc(v3);
        if (!w->tmp_v0 || !w->tmp_v1) {
            gcd_mesh_ws_free(w);
            return BM_ERR_MEMORY;
        }
    } else if (kind == MVS_HETERO_SPMV) {
        w->col_x = (float *)malloc(v3);
        w->col_y = (float *)malloc(v3);
        if (!w->col_x || !w->col_y) {
            gcd_mesh_ws_free(w);
            return BM_ERR_MEMORY;
        }
    } else if (kind == MVS_GPU_IMPLICIT) {
        w->r_buf = (float *)malloc(v3);
        w->p_buf = (float *)malloc(v3);
        w->q_buf = (float *)malloc(v3);
        w->inv_d = (float *)malloc(v1);
        w->rhs_buf = (float *)malloc(v3);
        w->col_x = (float *)malloc(v3);
        w->col_b = (float *)malloc(v3);
        if (!w->r_buf || !w->p_buf || !w->q_buf || !w->inv_d || !w->rhs_buf ||
            !w->col_x || !w->col_b) {
            gcd_mesh_ws_free(w);
            return BM_ERR_MEMORY;
        }
    } else if (kind == MVS_GPU_GEODESIC) {
        w->r_buf = (float *)malloc(v1);
        w->p_buf = (float *)malloc(v1);
        w->q_buf = (float *)malloc(v1);
        w->inv_d = (float *)malloc(v1);
        w->rhs_buf = (float *)malloc(v1);
        w->u_buf = (float *)malloc(v1);
        w->fg_buf = (float *)malloc((size_t)nf * 3u * sizeof(float));
        if (!w->r_buf || !w->p_buf || !w->q_buf || !w->inv_d || !w->rhs_buf ||
            !w->u_buf || !w->fg_buf) {
            gcd_mesh_ws_free(w);
            return BM_ERR_MEMORY;
        }
    } else if (kind == MVS_GPU_ARAP) {
        w->r_buf = (float *)malloc(v3);
        w->p_buf = (float *)malloc(v3);
        w->q_buf = (float *)malloc(v3);
        w->inv_d = (float *)malloc(v1);
        w->rhs_buf = (float *)malloc(v3);
        w->rots_buf = (float *)malloc((size_t)nv * 9u * sizeof(float));
        w->col_x = (float *)malloc(v3);
        w->col_b = (float *)malloc(v3);
        w->svd_work =
            (float *)malloc((size_t)MESHVS_CPU_THREADS * 64u * sizeof(float));
        if (!w->r_buf || !w->p_buf || !w->q_buf || !w->inv_d || !w->rhs_buf ||
            !w->rots_buf || !w->col_x || !w->col_b || !w->svd_work) {
            gcd_mesh_ws_free(w);
            return BM_ERR_MEMORY;
        }
    }
    return BM_OK;
}

static void gcd_curv_run(const bm_mesh_topo *t, const float *verts,
                         float cot_clamp, float *area_out, float *norm_out,
                         float *h_out, float *k_out, float *lap_out)
{
    const uint32_t nv = t->n_verts;
    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t v0 =
                (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
            const uint32_t v1 =
                (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
            const uint32_t *ap = t->adj_ptr;
            const uint32_t *ac = t->adj_col;
            for (uint32_t i = v0; i < v1; i++) {
                const float pix = verts[3u * (size_t)i + 0u];
                const float piy = verts[3u * (size_t)i + 1u];
                const float piz = verts[3u * (size_t)i + 2u];
                const uint32_t e0 = ap[i], e1 = ap[i + 1u];
                const uint32_t deg = e1 - e0;
                float area = 0.0f, nx = 0.0f, ny = 0.0f, nz = 0.0f;
                double th = 0.0;
                float lxx = 0.0f, lxy = 0.0f, lxz = 0.0f;
                const uint32_t v_first = ac[e0];
                const float pv0x = verts[3u * (size_t)v_first + 0u];
                const float pv0y = verts[3u * (size_t)v_first + 1u];
                const float pv0z = verts[3u * (size_t)v_first + 2u];
                float ppx = pv0x, ppy = pv0y, ppz = pv0z;
                float prev_r = 0.0f, first_l = 0.0f;
                for (uint32_t k = 0u; k < deg; k++) {
                    const uint32_t vn =
                        (k + 1u == deg) ? v_first : ac[e0 + k + 1u];
                    const float pnx = verts[3u * (size_t)vn + 0u];
                    const float pny = verts[3u * (size_t)vn + 1u];
                    const float pnz = verts[3u * (size_t)vn + 2u];
                    const float e1x = ppx - pix, e1y = ppy - piy, e1z = ppz - piz;
                    const float e2x = pnx - pix, e2y = pny - piy, e2z = pnz - piz;
                    const float e3x = pnx - ppx, e3y = pny - ppy, e3z = pnz - ppz;
                    const float cfx = fmaf(e1y, e2z, -e1z * e2y);
                    const float cfy = fmaf(e1z, e2x, -e1x * e2z);
                    const float cfz = fmaf(e1x, e2y, -e1y * e2x);
                    const float da = sqrtf(cfx * cfx + cfy * cfy + cfz * cfz);
                    const float inv_da = 1.0f / da;
                    const float di = e1x * e2x + e1y * e2y + e1z * e2z;
                    const float dj = -(e1x * e3x + e1y * e3y + e1z * e3z);
                    const float dk = e2x * e3x + e2y * e3y + e2z * e3z;
                    const float cj = dj * inv_da, ck = dk * inv_da;
                    if (di >= 0.0f && dj >= 0.0f && dk >= 0.0f) {
                        const float l1 = e1x * e1x + e1y * e1y + e1z * e1z;
                        const float l2 = e2x * e2x + e2y * e2y + e2z * e2z;
                        area += 0.125f * (l1 * ck + l2 * cj);
                    } else if (di < 0.0f) {
                        area += 0.25f * da;
                    } else {
                        area += 0.125f * da;
                    }
                    nx += cfx; ny += cfy; nz += cfz;
                    const double de1x = (double)ppx - (double)pix;
                    const double de1y = (double)ppy - (double)piy;
                    const double de1z = (double)ppz - (double)piz;
                    const double de2x = (double)pnx - (double)pix;
                    const double de2y = (double)pny - (double)piy;
                    const double de2z = (double)pnz - (double)piz;
                    const double dnx = de1y * de2z - de1z * de2y;
                    const double dny = de1z * de2x - de1x * de2z;
                    const double dnz = de1x * de2y - de1y * de2x;
                    th += atan2(sqrt(dnx * dnx + dny * dny + dnz * dnz),
                                de1x * de2x + de1y * de2y + de1z * de2z);
                    if (k == 0u) {
                        first_l = 0.5f * ck;
                    } else {
                        const float wt = mvs_clampf(prev_r + 0.5f * ck, 0.0f,
                                                    cot_clamp);
                        lxx = fmaf(wt, pix - ppx, lxx);
                        lxy = fmaf(wt, piy - ppy, lxy);
                        lxz = fmaf(wt, piz - ppz, lxz);
                    }
                    prev_r = 0.5f * cj;
                    ppx = pnx; ppy = pny; ppz = pnz;
                }
                const float w0 = mvs_clampf(prev_r + first_l, 0.0f, cot_clamp);
                lxx = fmaf(w0, pix - pv0x, lxx);
                lxy = fmaf(w0, piy - pv0y, lxy);
                lxz = fmaf(w0, piz - pv0z, lxz);
                const float nl = sqrtf(nx * nx + ny * ny + nz * nz);
                const float inv_n = nl > MESHVS_AREA_EPS ? (1.0f / nl) : 0.0f;
                area_out[i] = area;
                norm_out[3u * (size_t)i + 0u] = nx * inv_n;
                norm_out[3u * (size_t)i + 1u] = ny * inv_n;
                norm_out[3u * (size_t)i + 2u] = nz * inv_n;
                h_out[i] = sqrtf(lxx * lxx + lxy * lxy + lxz * lxz) / (2.0f * area);
                k_out[i] = (float)((MESHVS_TWO_PI - th) / (double)area);
                lap_out[3u * (size_t)i + 0u] = lxx;
                lap_out[3u * (size_t)i + 1u] = lxy;
                lap_out[3u * (size_t)i + 2u] = lxz;
            }
        });
}

static void gcd_spmv3_run(const bm_mesh_topo *t, const float *edge_w,
                          const float *diag, const float *x, float *y)
{
    const uint32_t nv = t->n_verts;
    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t v0 =
                (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
            const uint32_t v1 =
                (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
            const uint32_t *ap = t->adj_ptr;
            const uint32_t *ac = t->adj_col;
            for (uint32_t i = v0; i < v1; i++) {
                float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                for (uint32_t e = ap[i]; e < ap[i + 1u]; e++) {
                    const float w = edge_w[e];
                    const float *xj = x + 3u * (size_t)ac[e];
                    sx = fmaf(w, xj[0], sx);
                    sy = fmaf(w, xj[1], sy);
                    sz = fmaf(w, xj[2], sz);
                }
                const float d = diag[i];
                const float *xi = x + 3u * (size_t)i;
                float *yi = y + 3u * (size_t)i;
                yi[0] = fmaf(d, xi[0], -sx);
                yi[1] = fmaf(d, xi[1], -sy);
                yi[2] = fmaf(d, xi[2], -sz);
            }
        });
}

static void gcd_taubin_run(const bm_mesh_topo *t, const float *edge_w,
                           const float *diag, const float *x_in, uint32_t n_iters,
                           float lam, float mu, float *tmp0, float *tmp1,
                           float *x_out)
{
    const uint32_t nv = t->n_verts;
    for (uint32_t it = 0u; it < n_iters; it++) {
        const float *src0 = (it == 0u) ? x_in : tmp1;
        float *dst0 = tmp0;
        const float *src1 = tmp0;
        float *dst1 = (it + 1u == n_iters) ? x_out : tmp1;
        for (int half = 0; half < 2; half++) {
            const float *src = (half == 0) ? src0 : src1;
            float *dst = (half == 0) ? dst0 : dst1;
            const float step = (half == 0) ? lam : mu;
            dispatch_apply(
                MESHVS_CPU_THREADS,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                ^(size_t tid) {
                    const uint32_t v0 =
                        (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                    const uint32_t v1 =
                        (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                   MESHVS_CPU_THREADS);
                    const uint32_t *ap = t->adj_ptr;
                    const uint32_t *ac = t->adj_col;
                    for (uint32_t i = v0; i < v1; i++) {
                        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                        for (uint32_t e = ap[i]; e < ap[i + 1u]; e++) {
                            const float w = edge_w[e];
                            const float *xj = src + 3u * (size_t)ac[e];
                            sx = fmaf(w, xj[0], sx);
                            sy = fmaf(w, xj[1], sy);
                            sz = fmaf(w, xj[2], sz);
                        }
                        const float inv_d = 1.0f / diag[i];
                        const float *xi = src + 3u * (size_t)i;
                        float *xo = dst + 3u * (size_t)i;
                        xo[0] = fmaf(step, sx * inv_d - xi[0], xi[0]);
                        xo[1] = fmaf(step, sy * inv_d - xi[1], xi[1]);
                        xo[2] = fmaf(step, sz * inv_d - xi[2], xi[2]);
                    }
                });
        }
    }
}

static void gcd_pcg_run(const bm_mesh_topo *t, const float *edge_w,
                        const float *diag, const float *area,
                        const uint8_t *fixed, uint32_t channels, float alpha_m,
                        float beta_l, const float *rhs, float *x_io,
                        uint32_t max_iters, double rtol, float *r_buf,
                        float *p_buf, float *q_buf, float *inv_d)
{
    const uint32_t nv = t->n_verts;
    const int use_m = (alpha_m != 0.0f && area != NULL);
    double pb2_a[MESHVS_CPU_THREADS][3];
    double pr2_a[MESHVS_CPU_THREADS][3];
    double prz_a[MESHVS_CPU_THREADS][3];
    double ppq_a[MESHVS_CPU_THREADS][3];
    double (*pb2)[3] = pb2_a;
    double (*pr2)[3] = pr2_a;
    double (*prz)[3] = prz_a;
    double (*ppq)[3] = ppq_a;

    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t v0 =
                (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
            const uint32_t v1 =
                (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
            for (uint32_t i = v0; i < v1; i++) {
                const int fx = (fixed != NULL && fixed[i] != 0u);
                if (fx) {
                    inv_d[i] = 0.0f;
                    for (uint32_t c = 0u; c < channels; c++) {
                        p_buf[(size_t)i * channels + c] = 0.0f;
                    }
                } else {
                    float d =
                        (use_m ? alpha_m * area[i] : 0.0f) + beta_l * diag[i];
                    inv_d[i] = d > MESHVS_AREA_EPS ? (1.0f / d) : 0.0f;
                    for (uint32_t c = 0u; c < channels; c++) {
                        p_buf[(size_t)i * channels + c] =
                            x_io[(size_t)i * channels + c];
                    }
                }
            }
        });

    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t v0 =
                (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
            const uint32_t v1 =
                (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
            const uint32_t *ap = t->adj_ptr;
            const uint32_t *ac = t->adj_col;
            double lb[3] = {0}, lr[3] = {0}, lz[3] = {0};
            for (uint32_t i = v0; i < v1; i++) {
                const int fx = (fixed != NULL && fixed[i] != 0u);
                if (fx) {
                    for (uint32_t c = 0u; c < channels; c++) {
                        r_buf[(size_t)i * channels + c] = 0.0f;
                        q_buf[(size_t)i * channels + c] = 0.0f;
                    }
                    continue;
                }
                const float ma = use_m ? alpha_m * area[i] : 0.0f;
                const float di = diag[i];
                const float idi = inv_d[i];
                for (uint32_t c = 0u; c < channels; c++) {
                    float s = 0.0f;
                    for (uint32_t e = ap[i]; e < ap[i + 1u]; e++) {
                        s = fmaf(edge_w[e],
                                 p_buf[(size_t)ac[e] * channels + c], s);
                    }
                    const size_t idx = (size_t)i * channels + c;
                    const float xi = p_buf[idx];
                    const float qi =
                        fmaf(ma, xi, beta_l * fmaf(di, xi, -s));
                    const float bi = rhs[idx];
                    const float ri = bi - qi;
                    const float zi = idi * ri;
                    r_buf[idx] = ri;
                    q_buf[idx] = zi;
                    lb[c] += (double)bi * (double)bi;
                    lr[c] += (double)ri * (double)ri;
                    lz[c] += (double)ri * (double)zi;
                }
            }
            for (uint32_t c = 0u; c < 3u; c++) {
                pb2[tid][c] = lb[c];
                pr2[tid][c] = lr[c];
                prz[tid][c] = lz[c];
            }
        });
    memcpy(p_buf, q_buf, (size_t)nv * channels * sizeof(float));

    double b2[3] = {0}, r2[3] = {0}, rz[3] = {0}, tol2[3] = {0};
    int done[3] = {1, 1, 1};
    const double rt2 = rtol * rtol;
    for (uint32_t c = 0u; c < channels; c++) {
        for (uint32_t k = 0u; k < MESHVS_CPU_THREADS; k++) {
            b2[c] += pb2[k][c];
            r2[c] += pr2[k][c];
            rz[c] += prz[k][c];
        }
        tol2[c] = rt2 * (b2[c] > 0.0 ? b2[c] : 1.0);
        done[c] = (r2[c] <= tol2[c]);
    }
    if (done[0] && done[1] && done[2]) return;

    for (uint32_t it = 0u; it < max_iters; it++) {
        dispatch_apply(
            MESHVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                const uint32_t v0 =
                    (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                const uint32_t v1 =
                    (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
                const uint32_t *ap = t->adj_ptr;
                const uint32_t *ac = t->adj_col;
                double lpq[3] = {0};
                for (uint32_t i = v0; i < v1; i++) {
                    const int fx = (fixed != NULL && fixed[i] != 0u);
                    if (fx) {
                        for (uint32_t c = 0u; c < channels; c++) {
                            q_buf[(size_t)i * channels + c] = 0.0f;
                        }
                        continue;
                    }
                    const float ma = use_m ? alpha_m * area[i] : 0.0f;
                    const float di = diag[i];
                    for (uint32_t c = 0u; c < channels; c++) {
                        float s = 0.0f;
                        for (uint32_t e = ap[i]; e < ap[i + 1u]; e++) {
                            s = fmaf(edge_w[e],
                                     p_buf[(size_t)ac[e] * channels + c], s);
                        }
                        const size_t idx = (size_t)i * channels + c;
                        const float pi = p_buf[idx];
                        const float qi =
                            fmaf(ma, pi, beta_l * fmaf(di, pi, -s));
                        q_buf[idx] = qi;
                        lpq[c] += (double)pi * (double)qi;
                    }
                }
                for (uint32_t c = 0u; c < 3u; c++) ppq[tid][c] = lpq[c];
            });
        float alpha_v[3] = {0};
        for (uint32_t c = 0u; c < channels; c++) {
            double pq = 0.0;
            for (uint32_t k = 0u; k < MESHVS_CPU_THREADS; k++) pq += ppq[k][c];
            if (!done[c] && pq > 0.0) alpha_v[c] = (float)(rz[c] / pq);
        }
        const float a0 = alpha_v[0], a1 = alpha_v[1], a2 = alpha_v[2];
        dispatch_apply(
            MESHVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                const uint32_t v0 =
                    (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                const uint32_t v1 =
                    (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
                const float av[3] = {a0, a1, a2};
                double lr[3] = {0}, lz[3] = {0};
                for (uint32_t i = v0; i < v1; i++) {
                    const float idi = inv_d[i];
                    for (uint32_t c = 0u; c < channels; c++) {
                        const size_t idx = (size_t)i * channels + c;
                        x_io[idx] = fmaf(av[c], p_buf[idx], x_io[idx]);
                        const float ri = fmaf(-av[c], q_buf[idx], r_buf[idx]);
                        r_buf[idx] = ri;
                        lr[c] += (double)ri * (double)ri;
                        lz[c] += (double)ri * (double)ri * (double)idi;
                    }
                }
                for (uint32_t c = 0u; c < 3u; c++) {
                    pr2[tid][c] = lr[c];
                    prz[tid][c] = lz[c];
                }
            });
        float beta_v[3] = {0};
        int all_done = 1;
        for (uint32_t c = 0u; c < channels; c++) {
            double r2n = 0.0, rzn = 0.0;
            for (uint32_t k = 0u; k < MESHVS_CPU_THREADS; k++) {
                r2n += pr2[k][c];
                rzn += prz[k][c];
            }
            if (r2n <= tol2[c]) {
                done[c] = 1;
            } else {
                all_done = 0;
                if (rzn > 0.0 && rz[c] > 0.0) {
                    beta_v[c] = (float)(rzn / rz[c]);
                    rz[c] = rzn;
                }
            }
        }
        if (all_done) break;
        if (it + 1u < max_iters) {
            const float b0 = beta_v[0], b1 = beta_v[1], b2c = beta_v[2];
            dispatch_apply(
                MESHVS_CPU_THREADS,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                ^(size_t tid) {
                    const uint32_t v0 =
                        (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                    const uint32_t v1 =
                        (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                   MESHVS_CPU_THREADS);
                    const float bv[3] = {b0, b1, b2c};
                    for (uint32_t i = v0; i < v1; i++) {
                        const float idi = inv_d[i];
                        for (uint32_t c = 0u; c < channels; c++) {
                            const size_t idx = (size_t)i * channels + c;
                            p_buf[idx] = fmaf(bv[c], p_buf[idx], idi * r_buf[idx]);
                        }
                    }
                });
        }
    }
}

static void gcd_geo_stage2(const bm_mesh_topo *t, const float *verts,
                           const float *u, float cot_clamp, float *fg,
                           float *rhs_out)
{
    const uint32_t nf = t->n_faces, nv = t->n_verts;
    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t f0 =
                (uint32_t)(((uint64_t)nf * tid) / MESHVS_CPU_THREADS);
            const uint32_t f1 =
                (uint32_t)(((uint64_t)nf * (tid + 1u)) / MESHVS_CPU_THREADS);
            for (uint32_t f = f0; f < f1; f++) {
                uint32_t i0 = t->faces[3u * (size_t)f + 0u];
                uint32_t i1 = t->faces[3u * (size_t)f + 1u];
                uint32_t i2 = t->faces[3u * (size_t)f + 2u];
                const float *p0 = verts + 3u * (size_t)i0;
                const float *p1 = verts + 3u * (size_t)i1;
                const float *p2 = verts + 3u * (size_t)i2;
                float e01x = p1[0] - p0[0], e01y = p1[1] - p0[1], e01z = p1[2] - p0[2];
                float e02x = p2[0] - p0[0], e02y = p2[1] - p0[1], e02z = p2[2] - p0[2];
                float nx = e01y * e02z - e01z * e02y;
                float ny = e01z * e02x - e01x * e02z;
                float nz = e01x * e02y - e01y * e02x;
                float da = sqrtf(nx * nx + ny * ny + nz * nz);
                float *out = fg + 3u * (size_t)f;
                if (da <= MESHVS_AREA_EPS) {
                    out[0] = out[1] = out[2] = 0.0f;
                    continue;
                }
                float inv_da = 1.0f / da;
                nx *= inv_da; ny *= inv_da; nz *= inv_da;
                float du1 = u[i1] - u[i0], du2 = u[i2] - u[i0];
                float r1x = ny * (-e02z) - nz * (-e02y);
                float r1y = nz * (-e02x) - nx * (-e02z);
                float r1z = nx * (-e02y) - ny * (-e02x);
                float r2x = ny * e01z - nz * e01y;
                float r2y = nz * e01x - nx * e01z;
                float r2z = nx * e01y - ny * e01x;
                float gx = (du1 * r1x + du2 * r2x) * inv_da;
                float gy = (du1 * r1y + du2 * r2y) * inv_da;
                float gz = (du1 * r1z + du2 * r2z) * inv_da;
                float gn = sqrtf(gx * gx + gy * gy + gz * gz);
                if (gn > MESHVS_AREA_EPS) {
                    float ig = -1.0f / gn;
                    out[0] = gx * ig; out[1] = gy * ig; out[2] = gz * ig;
                } else {
                    out[0] = out[1] = out[2] = 0.0f;
                }
            }
        });
    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t v0 =
                (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
            const uint32_t v1 =
                (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
            for (uint32_t i = v0; i < v1; i++) {
                const float *pi = verts + 3u * (size_t)i;
                float dv = 0.0f;
                for (uint32_t idx = t->vf_ptr[i]; idx < t->vf_ptr[i + 1u]; idx++) {
                    uint32_t fc = t->vf_fc[idx], f = fc >> 2, c = fc & 3u;
                    const uint32_t *tri = t->faces + 3u * (size_t)f;
                    const float *pj = verts + 3u * (size_t)tri[(c + 1u) % 3u];
                    const float *pk = verts + 3u * (size_t)tri[(c + 2u) % 3u];
                    float e1x = pj[0] - pi[0], e1y = pj[1] - pi[1], e1z = pj[2] - pi[2];
                    float e2x = pk[0] - pi[0], e2y = pk[1] - pi[1], e2z = pk[2] - pi[2];
                    float e3x = pk[0] - pj[0], e3y = pk[1] - pj[1], e3z = pk[2] - pj[2];
                    float nx = e1y * e2z - e1z * e2y;
                    float ny = e1z * e2x - e1x * e2z;
                    float nz = e1x * e2y - e1y * e2x;
                    float da = sqrtf(nx * nx + ny * ny + nz * nz);
                    if (da <= MESHVS_AREA_EPS) continue;
                    float inv_da = 1.0f / da;
                    float cj = mvs_clampf(-(e1x * e3x + e1y * e3y + e1z * e3z) * inv_da,
                                          -cot_clamp, cot_clamp);
                    float ck = mvs_clampf((e2x * e3x + e2y * e3y + e2z * e3z) * inv_da,
                                          -cot_clamp, cot_clamp);
                    const float *xf = fg + 3u * (size_t)f;
                    dv = fmaf(0.5f,
                              fmaf(ck, e1x * xf[0] + e1y * xf[1] + e1z * xf[2],
                                   cj * (e2x * xf[0] + e2y * xf[1] + e2z * xf[2])),
                              dv);
                }
                rhs_out[i] = -dv;
            }
        });
}

static void gcd_polar_svd3_f32(const float S_in[9], float R_out[9])
{
    double sc = 0.0;
    for (int i = 0; i < 9; i++) if (fabs((double)S_in[i]) > sc) sc = fabs((double)S_in[i]);
    if (!(sc > 1.0e-30)) {
        R_out[0] = 1.0f; R_out[1] = 0.0f; R_out[2] = 0.0f;
        R_out[3] = 0.0f; R_out[4] = 1.0f; R_out[5] = 0.0f;
        R_out[6] = 0.0f; R_out[7] = 0.0f; R_out[8] = 1.0f;
        return;
    }
    double S[9];
    for (int i = 0; i < 9; i++) S[i] = (double)S_in[i] / sc;
    double a00 = S[0] * S[0] + S[3] * S[3] + S[6] * S[6];
    double a01 = S[0] * S[1] + S[3] * S[4] + S[6] * S[7];
    double a02 = S[0] * S[2] + S[3] * S[5] + S[6] * S[8];
    double a11 = S[1] * S[1] + S[4] * S[4] + S[7] * S[7];
    double a12 = S[1] * S[2] + S[4] * S[5] + S[7] * S[8];
    double a22 = S[2] * S[2] + S[5] * S[5] + S[8] * S[8];
    double V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sw = 0; sw < 8; sw++) {
        if (fabs(a01) > 1.0e-15) {
            double tau = (a11 - a00) / (2.0 * a01);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            double na00 = c * c * a00 - 2.0 * s * c * a01 + s * s * a11;
            double na11 = s * s * a00 + 2.0 * s * c * a01 + c * c * a11;
            double na02 = c * a02 - s * a12, na12 = s * a02 + c * a12;
            a00 = na00; a11 = na11; a01 = 0.0; a02 = na02; a12 = na12;
            for (int r = 0; r < 3; r++) {
                double v0 = V[0][r], v1 = V[1][r];
                V[0][r] = c * v0 - s * v1; V[1][r] = s * v0 + c * v1;
            }
        }
        if (fabs(a02) > 1.0e-15) {
            double tau = (a22 - a00) / (2.0 * a02);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            double na00 = c * c * a00 - 2.0 * s * c * a02 + s * s * a22;
            double na22 = s * s * a00 + 2.0 * s * c * a02 + c * c * a22;
            double na01 = c * a01 - s * a12, na12 = s * a01 + c * a12;
            a00 = na00; a22 = na22; a02 = 0.0; a01 = na01; a12 = na12;
            for (int r = 0; r < 3; r++) {
                double v0 = V[0][r], v2 = V[2][r];
                V[0][r] = c * v0 - s * v2; V[2][r] = s * v0 + c * v2;
            }
        }
        if (fabs(a12) > 1.0e-15) {
            double tau = (a22 - a11) / (2.0 * a12);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            double na11 = c * c * a11 - 2.0 * s * c * a12 + s * s * a22;
            double na22 = s * s * a11 + 2.0 * s * c * a12 + c * c * a22;
            double na01 = c * a01 - s * a02, na02 = s * a01 + c * a02;
            a11 = na11; a22 = na22; a12 = 0.0; a01 = na01; a02 = na02;
            for (int r = 0; r < 3; r++) {
                double v1 = V[1][r], v2 = V[2][r];
                V[1][r] = c * v1 - s * v2; V[2][r] = s * v1 + c * v2;
            }
        }
    }
    double ev[3] = {a00, a11, a22};
    for (int p = 0; p < 2; p++) {
        int b = p;
        for (int q = p + 1; q < 3; q++) if (ev[q] > ev[b]) b = q;
        if (b != p) {
            double te = ev[p]; ev[p] = ev[b]; ev[b] = te;
            for (int r = 0; r < 3; r++) {
                double tv = V[p][r]; V[p][r] = V[b][r]; V[b][r] = -tv;
            }
        }
    }
    double b0[3], b1[3];
    for (int r = 0; r < 3; r++) {
        b0[r] = S[r * 3 + 0] * V[0][0] + S[r * 3 + 1] * V[0][1] + S[r * 3 + 2] * V[0][2];
        b1[r] = S[r * 3 + 0] * V[1][0] + S[r * 3 + 1] * V[1][1] + S[r * 3 + 2] * V[1][2];
    }
    double n0 = sqrt(b0[0] * b0[0] + b0[1] * b0[1] + b0[2] * b0[2]);
    if (n0 <= 1.0e-15) {
        R_out[0] = 1.0f; R_out[1] = 0.0f; R_out[2] = 0.0f;
        R_out[3] = 0.0f; R_out[4] = 1.0f; R_out[5] = 0.0f;
        R_out[6] = 0.0f; R_out[7] = 0.0f; R_out[8] = 1.0f;
        return;
    }
    double u0[3] = {b0[0] / n0, b0[1] / n0, b0[2] / n0};
    double d01 = b1[0] * u0[0] + b1[1] * u0[1] + b1[2] * u0[2];
    b1[0] -= d01 * u0[0]; b1[1] -= d01 * u0[1]; b1[2] -= d01 * u0[2];
    double n1 = sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]);
    double u1[3];
    if (n1 > 1.0e-12) {
        u1[0] = b1[0] / n1; u1[1] = b1[1] / n1; u1[2] = b1[2] / n1;
    } else {
        double e[3] = {0, 0, 0};
        if (fabs(u0[0]) <= fabs(u0[1]) && fabs(u0[0]) <= fabs(u0[2])) e[0] = 1.0;
        else if (fabs(u0[1]) <= fabs(u0[2])) e[1] = 1.0;
        else e[2] = 1.0;
        u1[0] = u0[1] * e[2] - u0[2] * e[1];
        u1[1] = u0[2] * e[0] - u0[0] * e[2];
        u1[2] = u0[0] * e[1] - u0[1] * e[0];
        double nl = sqrt(u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]);
        u1[0] /= nl; u1[1] /= nl; u1[2] /= nl;
    }
    double u2[3] = {u0[1] * u1[2] - u0[2] * u1[1],
                    u0[2] * u1[0] - u0[0] * u1[2],
                    u0[0] * u1[1] - u0[1] * u1[0]};
    V[2][0] = V[0][1] * V[1][2] - V[0][2] * V[1][1];
    V[2][1] = V[0][2] * V[1][0] - V[0][0] * V[1][2];
    V[2][2] = V[0][0] * V[1][1] - V[0][1] * V[1][0];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            R_out[r * 3 + c] =
                (float)(V[0][r] * u0[c] + V[1][r] * u1[c] + V[2][r] * u2[c]);
        }
    }
}

// Accelerate $NEWLAPACK sgesvd_ 3x3 polar rotation (zero malloc, pre-alloc work)
static void lapack_polar_svd3_f32(const float S_row[9], float R_out[9],
                                  float *work64)
{
    // sgesvd_ takes column-major A = S_row: A[col*3 + row] = S_row[row*3 + col].
    float A[9];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            A[c * 3 + r] = S_row[r * 3 + c];
        }
    }
    char jobu = 'A', jobvt = 'A';
    __LAPACK_int m = 3, n = 3, lda = 3, ldu = 3, ldvt = 3, lwork = 64, info = 0;
    float s[3], U[9], VT[9];
    sgesvd_(&jobu, &jobvt, &m, &n, A, &lda, s, U, &ldu, VT, &ldvt, work64,
            &lwork, &info);
    if (info != 0 || s[0] <= 1.0e-30f) {
        R_out[0] = 1.0f; R_out[1] = 0.0f; R_out[2] = 0.0f;
        R_out[3] = 0.0f; R_out[4] = 1.0f; R_out[5] = 0.0f;
        R_out[6] = 0.0f; R_out[7] = 0.0f; R_out[8] = 1.0f;
        return;
    }
    // U is col-major: U_{i,k} = U[k*3+i]. VT is col-major: (V^T)_{k,j} = VT[j*3+k] => V_{j,k} = VT[j*3+k].
    // R = V * U^T => R_{r,c} = sum_k V_{r,k} * U_{c,k}.
    // det(V * U^T) = det(V) * det(U): flip last column of V if negative.
    float R0[9];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            R0[r * 3 + c] = VT[r * 3 + 0] * U[0 * 3 + c] +
                            VT[r * 3 + 1] * U[1 * 3 + c] +
                            VT[r * 3 + 2] * U[2 * 3 + c];
        }
    }
    float det = R0[0] * (R0[4] * R0[8] - R0[5] * R0[7]) -
                R0[1] * (R0[3] * R0[8] - R0[5] * R0[6]) +
                R0[2] * (R0[3] * R0[7] - R0[4] * R0[6]);
    if (det < 0.0f) {
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                R_out[r * 3 + c] = VT[r * 3 + 0] * U[0 * 3 + c] +
                                   VT[r * 3 + 1] * U[1 * 3 + c] -
                                   VT[r * 3 + 2] * U[2 * 3 + c];
            }
        }
    } else {
        memcpy(R_out, R0, sizeof R0);
    }
}

static void gcd_arap_local_rhs(const bm_mesh_topo *t, const float *v_rest,
                               const float *v_cur, const float *edge_w,
                               const uint8_t *fixed, const float *hpos,
                               int use_lapack, float *svd_work, float *rots,
                               float *rhs_out, float *col_b_out)
{
    const uint32_t nv = t->n_verts;
    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t v0 =
                (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
            const uint32_t v1 =
                (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
            float *tw = svd_work + (size_t)tid * 64u;
            for (uint32_t i = v0; i < v1; i++) {
                const float *pi = v_rest + 3u * (size_t)i;
                const float *qi = v_cur + 3u * (size_t)i;
                float S[9] = {0};
                for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                    const uint32_t j = t->adj_col[e];
                    const float w = edge_w[e];
                    const float *pj = v_rest + 3u * (size_t)j;
                    const float *qj = v_cur + 3u * (size_t)j;
                    const float dpx = pi[0] - pj[0], dpy = pi[1] - pj[1],
                                dpz = pi[2] - pj[2];
                    const float dqx = qi[0] - qj[0], dqy = qi[1] - qj[1],
                                dqz = qi[2] - qj[2];
                    S[0] = fmaf(w * dpx, dqx, S[0]);
                    S[1] = fmaf(w * dpx, dqy, S[1]);
                    S[2] = fmaf(w * dpx, dqz, S[2]);
                    S[3] = fmaf(w * dpy, dqx, S[3]);
                    S[4] = fmaf(w * dpy, dqy, S[4]);
                    S[5] = fmaf(w * dpy, dqz, S[5]);
                    S[6] = fmaf(w * dpz, dqx, S[6]);
                    S[7] = fmaf(w * dpz, dqy, S[7]);
                    S[8] = fmaf(w * dpz, dqz, S[8]);
                }
                if (use_lapack) {
                    lapack_polar_svd3_f32(S, rots + 9u * (size_t)i, tw);
                } else {
                    gcd_polar_svd3_f32(S, rots + 9u * (size_t)i);
                }
            }
        });
    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t v0 =
                (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
            const uint32_t v1 =
                (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
            for (uint32_t i = v0; i < v1; i++) {
                if (fixed[i] != 0u) {
                    if (rhs_out != NULL) {
                        rhs_out[3u * (size_t)i + 0u] = 0.0f;
                        rhs_out[3u * (size_t)i + 1u] = 0.0f;
                        rhs_out[3u * (size_t)i + 2u] = 0.0f;
                    }
                    if (col_b_out != NULL) {
                        col_b_out[0u * (size_t)nv + i] = hpos[3u * (size_t)i + 0u];
                        col_b_out[1u * (size_t)nv + i] = hpos[3u * (size_t)i + 1u];
                        col_b_out[2u * (size_t)nv + i] = hpos[3u * (size_t)i + 2u];
                    }
                    continue;
                }
                const float *pi = v_rest + 3u * (size_t)i;
                const float *Ri = rots + 9u * (size_t)i;
                float bx = 0.0f, by = 0.0f, bz = 0.0f;
                for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                    const uint32_t j = t->adj_col[e];
                    const float w = edge_w[e];
                    const float hw = 0.5f * w;
                    const float *pj = v_rest + 3u * (size_t)j;
                    const float *Rj = rots + 9u * (size_t)j;
                    const float dpx = pi[0] - pj[0], dpy = pi[1] - pj[1],
                                dpz = pi[2] - pj[2];
                    bx = fmaf(hw,
                              (Ri[0] + Rj[0]) * dpx + (Ri[1] + Rj[1]) * dpy +
                                  (Ri[2] + Rj[2]) * dpz,
                              bx);
                    by = fmaf(hw,
                              (Ri[3] + Rj[3]) * dpx + (Ri[4] + Rj[4]) * dpy +
                                  (Ri[5] + Rj[5]) * dpz,
                              by);
                    bz = fmaf(hw,
                              (Ri[6] + Rj[6]) * dpx + (Ri[7] + Rj[7]) * dpy +
                                  (Ri[8] + Rj[8]) * dpz,
                              bz);
                    if (fixed[j] != 0u) {
                        const float *hj = hpos + 3u * (size_t)j;
                        bx = fmaf(w, hj[0], bx);
                        by = fmaf(w, hj[1], by);
                        bz = fmaf(w, hj[2], bz);
                    }
                }
                if (rhs_out != NULL) {
                    rhs_out[3u * (size_t)i + 0u] = bx;
                    rhs_out[3u * (size_t)i + 1u] = by;
                    rhs_out[3u * (size_t)i + 2u] = bz;
                }
                if (col_b_out != NULL) {
                    col_b_out[0u * (size_t)nv + i] = bx;
                    col_b_out[1u * (size_t)nv + i] = by;
                    col_b_out[2u * (size_t)nv + i] = bz;
                }
            }
        });
}

// ---------------------------------------------------------------------------
// MPSGraph Baselines (L1/L0/exL1/exL0 + .ev) for Curvature, SpMV, & Taubin
// ---------------------------------------------------------------------------

typedef struct mvs_mps_bundle {
    MPSGraph *g;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
    id<MTLBuffer> in_buf;
    id<MTLBuffer> out_bufs[5];
    uint32_t n_outs;
} mvs_mps_bundle;

static void mvs_mps_release(mvs_mps_bundle *b)
{
    b->g = nil; b->ex_l1 = nil; b->ex_l0 = nil;
    b->ed_l1 = nil; b->ed_l0 = nil;
    b->feeds = nil; b->results = nil;
    b->ex_l1_in = nil; b->ex_l1_out = nil;
    b->ex_l0_in = nil; b->ex_l0_out = nil;
    b->in_buf = nil;
    for (int i = 0; i < 5; i++) b->out_bufs[i] = nil;
    b->n_outs = 0u;
}

static NSArray<MPSGraphTensorData *> *mvs_map_order(
    NSArray<MPSGraphTensor *> *want, NSArray<MPSGraphTensor *> *have,
    NSArray<MPSGraphTensorData *> *vals)
{
    NSMutableArray<MPSGraphTensorData *> *out =
        [NSMutableArray arrayWithCapacity:want.count];
    for (MPSGraphTensor *t in want) {
        MPSGraphTensorData *found = nil;
        for (NSUInteger j = 0u; j < have.count; j++) {
            if (have[j] == t) {
                found = vals[j];
                break;
            }
        }
        if (found == nil) return nil;
        [out addObject:found];
    }
    return out;
}

static int mvs_finalize_mps(mvs_mps_bundle *b, MPSGraph *g,
                            NSArray<MPSGraphTensor *> *feed_order,
                            NSArray<MPSGraphTensor *> *target_order,
                            NSArray<MPSGraphTensorData *> *in_vals,
                            NSArray<MPSGraphTensorData *> *out_vals,
                            NSArray<MPSGraphShapedType *> *feed_types)
{
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_mvs_dev];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
        [NSMutableDictionary dictionaryWithCapacity:feed_order.count];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:feed_order.count];
    for (NSUInteger i = 0u; i < feed_order.count; i++) {
        ft[feed_order[i]] = feed_types[i];
        fd[feed_order[i]] = in_vals[i];
    }
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:target_order.count];
    for (NSUInteger i = 0u; i < target_order.count; i++) {
        rd[target_order[i]] = out_vals[i];
    }
    MPSGraphCompilationDescriptor *cd1 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    MPSGraphExecutionDescriptor *ed1 = [[MPSGraphExecutionDescriptor alloc] init];
    ed1.compilationDescriptor = cd1;
    MPSGraphExecutionDescriptor *ed0 = [[MPSGraphExecutionDescriptor alloc] init];
    ed0.compilationDescriptor = cd0;

    b->g = g;
    b->ed_l1 = ed1;
    b->ed_l0 = ed0;
    b->feeds = fd;
    b->results = rd;
    b->ex_l1 = [g compileWithDevice:mdev
                              feeds:ft
                      targetTensors:target_order
                   targetOperations:nil
              compilationDescriptor:cd1];
    b->ex_l0 = [g compileWithDevice:mdev
                              feeds:ft
                      targetTensors:target_order
                   targetOperations:nil
              compilationDescriptor:cd0];
    b->ex_l1_in = b->ex_l1
                      ? mvs_map_order(b->ex_l1.feedTensors, feed_order, in_vals)
                      : nil;
    b->ex_l1_out =
        b->ex_l1 ? mvs_map_order(b->ex_l1.targetTensors, target_order, out_vals)
                 : nil;
    b->ex_l0_in = b->ex_l0
                      ? mvs_map_order(b->ex_l0.feedTensors, feed_order, in_vals)
                      : nil;
    b->ex_l0_out =
        b->ex_l0 ? mvs_map_order(b->ex_l0.targetTensors, target_order, out_vals)
                 : nil;
    return 1;
}

static bm_status mvs_run_mps(const mvs_mps_bundle *b, meshvs_cand c)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_mvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        int use_ev = (c == MC_MPSG_L1_EV || c == MC_MPSG_L0_EV ||
                      c == MC_MPSG_EX_L1_EV || c == MC_MPSG_EX_L0_EV);
        if (c == MC_MPSG_EX_L1 || c == MC_MPSG_EX_L1_EV) {
            if (!b->ex_l1 || !b->ex_l1_in || !b->ex_l1_out) {
                return BM_ERR_UNSUPPORTED;
            }
            [b->ex_l1 encodeToCommandBuffer:mcb
                                inputsArray:b->ex_l1_in
                               resultsArray:b->ex_l1_out
                        executionDescriptor:nil];
        } else if (c == MC_MPSG_EX_L0 || c == MC_MPSG_EX_L0_EV) {
            if (!b->ex_l0 || !b->ex_l0_in || !b->ex_l0_out) {
                return BM_ERR_UNSUPPORTED;
            }
            [b->ex_l0 encodeToCommandBuffer:mcb
                                inputsArray:b->ex_l0_in
                               resultsArray:b->ex_l0_out
                        executionDescriptor:nil];
        } else if (c == MC_MPSG_L1 || c == MC_MPSG_L1_EV) {
            [b->g encodeToCommandBuffer:mcb
                                  feeds:b->feeds
                       targetOperations:nil
                      resultsDictionary:b->results
                    executionDescriptor:b->ed_l1];
        } else {
            [b->g encodeToCommandBuffer:mcb
                                  feeds:b->feeds
                       targetOperations:nil
                      resultsDictionary:b->results
                    executionDescriptor:b->ed_l0];
        }
        return mvs_wait_mps_cb(mcb, use_ev);
    }
}

static MPSGraphTensor *mvs_mps_cross_ax2(MPSGraph *g, MPSGraphTensor *a,
                                         MPSGraphTensor *b)
{
    MPSGraphTensor *ax = [g sliceTensor:a dimension:2 start:0 length:1 name:nil];
    MPSGraphTensor *ay = [g sliceTensor:a dimension:2 start:1 length:1 name:nil];
    MPSGraphTensor *az = [g sliceTensor:a dimension:2 start:2 length:1 name:nil];
    MPSGraphTensor *bx = [g sliceTensor:b dimension:2 start:0 length:1 name:nil];
    MPSGraphTensor *by = [g sliceTensor:b dimension:2 start:1 length:1 name:nil];
    MPSGraphTensor *bz = [g sliceTensor:b dimension:2 start:2 length:1 name:nil];
    MPSGraphTensor *cx = [g subtractionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:ay secondaryTensor:bz name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:az secondaryTensor:by name:nil]
        name:nil];
    MPSGraphTensor *cy = [g subtractionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:az secondaryTensor:bx name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:ax secondaryTensor:bz name:nil]
        name:nil];
    MPSGraphTensor *cz = [g subtractionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:ax secondaryTensor:by name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:ay secondaryTensor:bx name:nil]
        name:nil];
    return [g concatTensors:@[ cx, cy, cz ] dimension:2 name:nil];
}

static uint32_t max_vertex_deg(const bm_mesh_topo *t)
{
    uint32_t mx = 0u;
    for (uint32_t i = 0u; i < t->n_verts; i++) {
        uint32_t d = t->adj_ptr[i + 1u] - t->adj_ptr[i];
        if (d > mx) mx = d;
    }
    return mx;
}

static int build_mpsg_curv(mvs_mps_bundle *b, const bm_mesh_topo *t,
                           const float *verts, float cot_clamp)
{
    mvs_mps_release(b);
    const uint32_t nv = t->n_verts;
    const uint32_t D = max_vertex_deg(t);
    if (nv > MESHVS_MPSG_MAX_VERTS || D == 0u || D > 12u) return 0;
    @autoreleasepool {
        const size_t vd = (size_t)nv * (size_t)D;
        int32_t *nbj = (int32_t *)malloc(vd * sizeof(int32_t));
        int32_t *nbk = (int32_t *)malloc(vd * sizeof(int32_t));
        int32_t *rprev = (int32_t *)malloc(vd * sizeof(int32_t));
        float *msk = (float *)calloc(vd, sizeof(float));
        if (!nbj || !nbk || !rprev || !msk) {
            free(nbj); free(nbk); free(rprev); free(msk);
            return 0;
        }
        for (uint32_t i = 0u; i < nv; i++) {
            const uint32_t e0 = t->adj_ptr[i], e1 = t->adj_ptr[i + 1u];
            const uint32_t d = e1 - e0;
            for (uint32_t k = 0u; k < D; k++) {
                size_t idx = (size_t)i * D + k;
                if (k < d) {
                    nbj[idx] = (int32_t)t->adj_col[e0 + k];
                    nbk[idx] = (int32_t)t->adj_col[e0 + ((k + 1u) % d)];
                    rprev[idx] = (int32_t)((size_t)i * D + ((k + d - 1u) % d));
                    msk[idx] = 1.0f;
                } else {
                    nbj[idx] = (int32_t)t->adj_col[e0];
                    nbk[idx] = (int32_t)t->adj_col[e0 + (d > 1u ? 1u : 0u)];
                    rprev[idx] = (int32_t)((size_t)i * D);
                    msk[idx] = 0.0f;
                }
            }
        }
        MPSGraph *g = [[MPSGraph alloc] init];
        if (!g) {
            free(nbj); free(nbk); free(rprev); free(msk);
            return 0;
        }
        NSNumber *nV = @(nv), *nD = @(D), *nVD = @(vd);
        MPSGraphTensor *tx = [g placeholderWithShape:@[ nV, @3 ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"verts"];
        MPSGraphTensor *tnj =
            [g constantWithData:[NSData dataWithBytes:nbj length:vd * 4u]
                          shape:@[ nVD ]
                       dataType:MPSDataTypeInt32];
        MPSGraphTensor *tnk =
            [g constantWithData:[NSData dataWithBytes:nbk length:vd * 4u]
                          shape:@[ nVD ]
                       dataType:MPSDataTypeInt32];
        MPSGraphTensor *trp =
            [g constantWithData:[NSData dataWithBytes:rprev length:vd * 4u]
                          shape:@[ nVD ]
                       dataType:MPSDataTypeInt32];
        MPSGraphTensor *tmsk =
            [g constantWithData:[NSData dataWithBytes:msk length:vd * 4u]
                          shape:@[ nV, nD ]
                       dataType:MPSDataTypeFloat32];
        free(nbj); free(nbk); free(rprev); free(msk);

        MPSGraphTensor *pi = [g reshapeTensor:tx withShape:@[ nV, @1, @3 ] name:nil];
        MPSGraphTensor *pj = [g reshapeTensor:
            [g gatherWithUpdatesTensor:tx indicesTensor:tnj axis:0 batchDimensions:0 name:nil]
            withShape:@[ nV, nD, @3 ] name:nil];
        MPSGraphTensor *pk = [g reshapeTensor:
            [g gatherWithUpdatesTensor:tx indicesTensor:tnk axis:0 batchDimensions:0 name:nil]
            withShape:@[ nV, nD, @3 ] name:nil];
        MPSGraphTensor *e1 = [g subtractionWithPrimaryTensor:pj secondaryTensor:pi name:nil];
        MPSGraphTensor *e2 = [g subtractionWithPrimaryTensor:pk secondaryTensor:pi name:nil];
        MPSGraphTensor *e3 = [g subtractionWithPrimaryTensor:pk secondaryTensor:pj name:nil];
        MPSGraphTensor *nf = mvs_mps_cross_ax2(g, e1, e2); // [V, D, 3]
        MPSGraphTensor *c_eps = [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_05 = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_0125 = [g constantWithScalar:0.125 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_025 = [g constantWithScalar:0.25 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_2pi = [g constantWithScalar:MESHVS_TWO_PI dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_cc = [g constantWithScalar:cot_clamp dataType:MPSDataTypeFloat32];

        MPSGraphTensor *da2 = [g reshapeTensor:
            [g reductionSumWithTensor:[g squareWithTensor:nf name:nil] axis:2 name:nil]
            withShape:@[ nV, nD ] name:nil];
        MPSGraphTensor *da = [g squareRootWithTensor:[g maximumWithPrimaryTensor:da2 secondaryTensor:c_eps name:nil] name:nil];
        MPSGraphTensor *dot_i = [g reshapeTensor:
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:e1 secondaryTensor:e2 name:nil] axis:2 name:nil]
            withShape:@[ nV, nD ] name:nil];
        MPSGraphTensor *dot_j = [g negativeWithTensor:[g reshapeTensor:
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:e1 secondaryTensor:e3 name:nil] axis:2 name:nil]
            withShape:@[ nV, nD ] name:nil] name:nil];
        MPSGraphTensor *dot_k = [g reshapeTensor:
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:e2 secondaryTensor:e3 name:nil] axis:2 name:nil]
            withShape:@[ nV, nD ] name:nil];
        MPSGraphTensor *cot_j = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:dot_j secondaryTensor:da name:nil] secondaryTensor:tmsk name:nil];
        MPSGraphTensor *cot_k = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:dot_k secondaryTensor:da name:nil] secondaryTensor:tmsk name:nil];
        MPSGraphTensor *l1sq = [g reshapeTensor:[g reductionSumWithTensor:[g squareWithTensor:e1 name:nil] axis:2 name:nil] withShape:@[ nV, nD ] name:nil];
        MPSGraphTensor *l2sq = [g reshapeTensor:[g reductionSumWithTensor:[g squareWithTensor:e2 name:nil] axis:2 name:nil] withShape:@[ nV, nD ] name:nil];
        MPSGraphTensor *a_vor = [g multiplicationWithPrimaryTensor:c_0125 secondaryTensor:
            [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:l1sq secondaryTensor:cot_k name:nil]
                         secondaryTensor:[g multiplicationWithPrimaryTensor:l2sq secondaryTensor:cot_j name:nil] name:nil] name:nil];
        MPSGraphTensor *a_obt_i = [g multiplicationWithPrimaryTensor:c_025 secondaryTensor:da name:nil];
        MPSGraphTensor *a_obt_o = [g multiplicationWithPrimaryTensor:c_0125 secondaryTensor:da name:nil];
        MPSGraphTensor *ac_i = [g greaterThanOrEqualToWithPrimaryTensor:dot_i secondaryTensor:c_0 name:nil];
        MPSGraphTensor *ac_j = [g greaterThanOrEqualToWithPrimaryTensor:dot_j secondaryTensor:c_0 name:nil];
        MPSGraphTensor *ac_k = [g greaterThanOrEqualToWithPrimaryTensor:dot_k secondaryTensor:c_0 name:nil];
        MPSGraphTensor *all_ac = [g logicalANDWithPrimaryTensor:[g logicalANDWithPrimaryTensor:ac_i secondaryTensor:ac_j name:nil] secondaryTensor:ac_k name:nil];
        MPSGraphTensor *obt_sel = [g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:dot_i secondaryTensor:c_0 name:nil]
                                           truePredicateTensor:a_obt_i
                                          falsePredicateTensor:a_obt_o name:nil];
        MPSGraphTensor *af = [g multiplicationWithPrimaryTensor:
            [g selectWithPredicateTensor:all_ac truePredicateTensor:a_vor falsePredicateTensor:obt_sel name:nil]
            secondaryTensor:tmsk name:nil];
        MPSGraphTensor *t_area = [g reshapeTensor:[g reductionSumWithTensor:af axis:1 name:nil] withShape:@[ nV ] name:@"area"];

        MPSGraphTensor *msk3 = [g reshapeTensor:tmsk withShape:@[ nV, nD, @1 ] name:nil];
        MPSGraphTensor *nsum = [g reshapeTensor:
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:nf secondaryTensor:msk3 name:nil] axis:1 name:nil]
            withShape:@[ nV, @3 ] name:nil];
        MPSGraphTensor *nlen = [g squareRootWithTensor:[g maximumWithPrimaryTensor:
            [g reductionSumWithTensor:[g squareWithTensor:nsum name:nil] axis:1 name:nil]
            secondaryTensor:c_eps name:nil] name:nil];
        MPSGraphTensor *t_norm = [g divisionWithPrimaryTensor:nsum secondaryTensor:nlen name:@"normals"];

        MPSGraphTensor *th = [g multiplicationWithPrimaryTensor:
            [g atan2WithPrimaryTensor:da secondaryTensor:dot_i name:nil]
            secondaryTensor:tmsk name:nil];
        MPSGraphTensor *th_sum = [g reshapeTensor:[g reductionSumWithTensor:th axis:1 name:nil] withShape:@[ nV ] name:nil];
        MPSGraphTensor *t_k = [g divisionWithPrimaryTensor:
            [g subtractionWithPrimaryTensor:c_2pi secondaryTensor:th_sum name:nil]
            secondaryTensor:t_area name:@"gauss_k"];

        MPSGraphTensor *cj_flat = [g reshapeTensor:cot_j withShape:@[ nVD ] name:nil];
        MPSGraphTensor *cj_prev = [g reshapeTensor:
            [g gatherWithUpdatesTensor:cj_flat indicesTensor:trp axis:0 batchDimensions:0 name:nil]
            withShape:@[ nV, nD ] name:nil];
        MPSGraphTensor *w = [g multiplicationWithPrimaryTensor:
            [g clampWithTensor:[g multiplicationWithPrimaryTensor:c_05
                                                  secondaryTensor:[g additionWithPrimaryTensor:cj_prev secondaryTensor:cot_k name:nil] name:nil]
                minValueTensor:c_0 maxValueTensor:c_cc name:nil]
            secondaryTensor:tmsk name:nil];
        MPSGraphTensor *w3 = [g reshapeTensor:w withShape:@[ nV, nD, @1 ] name:nil];
        MPSGraphTensor *t_lap = [g reshapeTensor:
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:w3
                                                         secondaryTensor:[g subtractionWithPrimaryTensor:pi secondaryTensor:pj name:nil] name:nil]
                                 axis:1 name:nil]
            withShape:@[ nV, @3 ] name:@"lap"];
        MPSGraphTensor *lxlen = [g reshapeTensor:[g squareRootWithTensor:
            [g reductionSumWithTensor:[g squareWithTensor:t_lap name:nil] axis:1 name:nil] name:nil]
            withShape:@[ nV ] name:nil];
        MPSGraphTensor *t_h = [g divisionWithPrimaryTensor:lxlen
            secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:t_area name:nil]
            name:@"mean_h"];

        b->in_buf = mvs_alloc_shared((size_t)nv * 3u * sizeof(float));
        b->out_bufs[0] = mvs_alloc_shared((size_t)nv * sizeof(float));
        b->out_bufs[1] = mvs_alloc_shared((size_t)nv * 3u * sizeof(float));
        b->out_bufs[2] = mvs_alloc_shared((size_t)nv * sizeof(float));
        b->out_bufs[3] = mvs_alloc_shared((size_t)nv * sizeof(float));
        b->out_bufs[4] = mvs_alloc_shared((size_t)nv * 3u * sizeof(float));
        b->n_outs = 5u;
        if (!b->in_buf || !b->out_bufs[0] || !b->out_bufs[1] || !b->out_bufs[2] ||
            !b->out_bufs[3] || !b->out_bufs[4]) {
            mvs_mps_release(b);
            return 0;
        }
        memcpy(b->in_buf.contents, verts, (size_t)nv * 3u * sizeof(float));

        MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->in_buf shape:@[ nV, @3 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_a = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->out_bufs[0] shape:@[ nV ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_n = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->out_bufs[1] shape:@[ nV, @3 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_h = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->out_bufs[2] shape:@[ nV ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_k = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->out_bufs[3] shape:@[ nV ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_l = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->out_bufs[4] shape:@[ nV, @3 ] dataType:MPSDataTypeFloat32];
        MPSGraphShapedType *st_in = [[MPSGraphShapedType alloc] initWithShape:@[ nV, @3 ] dataType:MPSDataTypeFloat32];

        return mvs_finalize_mps(b, g, @[ tx ],
                                @[ t_area, t_norm, t_h, t_k, t_lap ],
                                @[ td_in ],
                                @[ td_a, td_n, td_h, td_k, td_l ],
                                @[ st_in ]);
    }
}

static int build_mpsg_spmv(mvs_mps_bundle *b, const bm_mesh_topo *t,
                           const float *edge_w, const float *diag,
                           const float *x_in)
{
    mvs_mps_release(b);
    const uint32_t nv = t->n_verts;
    const uint32_t D = max_vertex_deg(t);
    if (nv > MESHVS_MPSG_MAX_VERTS || D == 0u || D > 12u) return 0;
    @autoreleasepool {
        const size_t vd = (size_t)nv * (size_t)D;
        int32_t *nbj = (int32_t *)malloc(vd * sizeof(int32_t));
        float *ew = (float *)calloc(vd, sizeof(float));
        if (!nbj || !ew) { free(nbj); free(ew); return 0; }
        for (uint32_t i = 0u; i < nv; i++) {
            const uint32_t e0 = t->adj_ptr[i], e1 = t->adj_ptr[i + 1u];
            const uint32_t d = e1 - e0;
            for (uint32_t k = 0u; k < D; k++) {
                size_t idx = (size_t)i * D + k;
                if (k < d) {
                    nbj[idx] = (int32_t)t->adj_col[e0 + k];
                    ew[idx] = edge_w[e0 + k];
                } else {
                    nbj[idx] = 0;
                    ew[idx] = 0.0f;
                }
            }
        }
        MPSGraph *g = [[MPSGraph alloc] init];
        if (!g) { free(nbj); free(ew); return 0; }
        NSNumber *nV = @(nv), *nD = @(D), *nVD = @(vd);
        MPSGraphTensor *tx = [g placeholderWithShape:@[ nV, @3 ] dataType:MPSDataTypeFloat32 name:@"x"];
        MPSGraphTensor *tnj = [g constantWithData:[NSData dataWithBytes:nbj length:vd * 4u] shape:@[ nVD ] dataType:MPSDataTypeInt32];
        MPSGraphTensor *tew = [g constantWithData:[NSData dataWithBytes:ew length:vd * 4u] shape:@[ nV, nD, @1 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tdg = [g constantWithData:[NSData dataWithBytes:diag length:(size_t)nv * 4u] shape:@[ nV, @1 ] dataType:MPSDataTypeFloat32];
        free(nbj); free(ew);

        MPSGraphTensor *xj = [g reshapeTensor:
            [g gatherWithUpdatesTensor:tx indicesTensor:tnj axis:0 batchDimensions:0 name:nil]
            withShape:@[ nV, nD, @3 ] name:nil];
        MPSGraphTensor *sw = [g reshapeTensor:
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:tew secondaryTensor:xj name:nil] axis:1 name:nil]
            withShape:@[ nV, @3 ] name:nil];
        MPSGraphTensor *ty = [g subtractionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:tdg secondaryTensor:tx name:nil]
            secondaryTensor:sw name:@"y"];

        b->in_buf = mvs_alloc_shared((size_t)nv * 3u * sizeof(float));
        b->out_bufs[0] = mvs_alloc_shared((size_t)nv * 3u * sizeof(float));
        b->n_outs = 1u;
        if (!b->in_buf || !b->out_bufs[0]) { mvs_mps_release(b); return 0; }
        memcpy(b->in_buf.contents, x_in, (size_t)nv * 3u * sizeof(float));
        MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->in_buf shape:@[ nV, @3 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->out_bufs[0] shape:@[ nV, @3 ] dataType:MPSDataTypeFloat32];
        MPSGraphShapedType *st_in = [[MPSGraphShapedType alloc] initWithShape:@[ nV, @3 ] dataType:MPSDataTypeFloat32];
        return mvs_finalize_mps(b, g, @[ tx ], @[ ty ], @[ td_in ], @[ td_out ], @[ st_in ]);
    }
}

static int build_mpsg_taubin(mvs_mps_bundle *b, const bm_mesh_topo *t,
                             const float *edge_w, const float *diag,
                             const float *x_in, uint32_t n_iters, float lam,
                             float mu)
{
    mvs_mps_release(b);
    const uint32_t nv = t->n_verts;
    const uint32_t D = max_vertex_deg(t);
    if (nv > MESHVS_MPSG_MAX_VERTS || D == 0u || D > 12u) return 0;
    @autoreleasepool {
        const size_t vd = (size_t)nv * (size_t)D;
        int32_t *nbj = (int32_t *)malloc(vd * sizeof(int32_t));
        float *wn = (float *)calloc(vd, sizeof(float));
        if (!nbj || !wn) { free(nbj); free(wn); return 0; }
        for (uint32_t i = 0u; i < nv; i++) {
            const uint32_t e0 = t->adj_ptr[i], e1 = t->adj_ptr[i + 1u];
            const uint32_t d = e1 - e0;
            const float inv_d = diag[i] > MESHVS_AREA_EPS ? (1.0f / diag[i]) : 0.0f;
            for (uint32_t k = 0u; k < D; k++) {
                size_t idx = (size_t)i * D + k;
                if (k < d) {
                    nbj[idx] = (int32_t)t->adj_col[e0 + k];
                    wn[idx] = edge_w[e0 + k] * inv_d;
                } else {
                    nbj[idx] = 0;
                    wn[idx] = 0.0f;
                }
            }
        }
        MPSGraph *g = [[MPSGraph alloc] init];
        if (!g) { free(nbj); free(wn); return 0; }
        NSNumber *nV = @(nv), *nD = @(D), *nVD = @(vd);
        MPSGraphTensor *tx = [g placeholderWithShape:@[ nV, @3 ] dataType:MPSDataTypeFloat32 name:@"x"];
        MPSGraphTensor *tnj = [g constantWithData:[NSData dataWithBytes:nbj length:vd * 4u] shape:@[ nVD ] dataType:MPSDataTypeInt32];
        MPSGraphTensor *twn = [g constantWithData:[NSData dataWithBytes:wn length:vd * 4u] shape:@[ nV, nD, @1 ] dataType:MPSDataTypeFloat32];
        free(nbj); free(wn);

        MPSGraphTensor *c_lam = [g constantWithScalar:lam dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_mu = [g constantWithScalar:mu dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_it = [g constantWithScalar:(double)n_iters dataType:MPSDataTypeInt32];
        NSArray<MPSGraphTensor *> *res = [g forLoopWithNumberOfIterations:c_it
            initialBodyArguments:@[ tx ]
            body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *idx, NSArray<MPSGraphTensor *> *ia) {
                (void)idx;
                MPSGraphTensor *x = ia[0];
                MPSGraphTensor *xj = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:x indicesTensor:tnj axis:0 batchDimensions:0 name:nil]
                    withShape:@[ nV, nD, @3 ] name:nil];
                MPSGraphTensor *avg = [g reshapeTensor:
                    [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:twn secondaryTensor:xj name:nil] axis:1 name:nil]
                    withShape:@[ nV, @3 ] name:nil];
                MPSGraphTensor *x1 = [g additionWithPrimaryTensor:x
                    secondaryTensor:[g multiplicationWithPrimaryTensor:c_lam
                        secondaryTensor:[g subtractionWithPrimaryTensor:avg secondaryTensor:x name:nil] name:nil] name:nil];
                MPSGraphTensor *xj1 = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:x1 indicesTensor:tnj axis:0 batchDimensions:0 name:nil]
                    withShape:@[ nV, nD, @3 ] name:nil];
                MPSGraphTensor *avg1 = [g reshapeTensor:
                    [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:twn secondaryTensor:xj1 name:nil] axis:1 name:nil]
                    withShape:@[ nV, @3 ] name:nil];
                MPSGraphTensor *x2 = [g additionWithPrimaryTensor:x1
                    secondaryTensor:[g multiplicationWithPrimaryTensor:c_mu
                        secondaryTensor:[g subtractionWithPrimaryTensor:avg1 secondaryTensor:x1 name:nil] name:nil] name:nil];
                return @[ x2 ];
            } name:nil];
        MPSGraphTensor *ty = [g identityWithTensor:res[0] name:@"y"];

        b->in_buf = mvs_alloc_shared((size_t)nv * 3u * sizeof(float));
        b->out_bufs[0] = mvs_alloc_shared((size_t)nv * 3u * sizeof(float));
        b->n_outs = 1u;
        if (!b->in_buf || !b->out_bufs[0]) { mvs_mps_release(b); return 0; }
        memcpy(b->in_buf.contents, x_in, (size_t)nv * 3u * sizeof(float));
        MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->in_buf shape:@[ nV, @3 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->out_bufs[0] shape:@[ nV, @3 ] dataType:MPSDataTypeFloat32];
        MPSGraphShapedType *st_in = [[MPSGraphShapedType alloc] initWithShape:@[ nV, @3 ] dataType:MPSDataTypeFloat32];
        return mvs_finalize_mps(b, g, @[ tx ], @[ ty ], @[ td_in ], @[ td_out ], @[ st_in ]);
    }
}

// ---------------------------------------------------------------------------
// State Struct, Pure-Double References, Runner, & Prepare
// ---------------------------------------------------------------------------

typedef struct meshvs_state {
    meshvs_kind kind;
    meshvs_cand base_cand;
    bm_gpu_mesh *ours_ctx;
    bm_gpu_mesh_topo *ours_topo;
    bm_mesh_topo host_topo;

    uint32_t nv;
    uint32_t nf;
    uint32_t n_iters;
    uint32_t max_pcg;
    uint32_t n_sources;
    uint32_t sources[1024];
    int is_sphere;

    float cot_clamp;
    float taubin_lam;
    float taubin_mu;
    float imp_dt;
    float geo_dt;
    float geo_reg;
    double pcg_rtol;

    // Measured actual iteration counts (captured once in prepare for honest bytes/flops)
    uint32_t meas_iters;
    uint32_t meas_aux_iters;

    // Host inputs & reference arrays
    float *verts_rest; // 3 * nv
    float *verts_in;   // 3 * nv (noisy or deformed input)
    float *edge_w;     // nnz_off
    float *diag;       // nv
    float *area;       // nv
    uint8_t *fixed;    // nv
    float *hpos;       // 3 * nv (pinned handle targets)

    // Metal buffers for OURS
    id<MTLBuffer> b_vrest;
    id<MTLBuffer> b_vin;
    id<MTLBuffer> b_ew;
    id<MTLBuffer> b_dg;
    id<MTLBuffer> b_ar;
    id<MTLBuffer> b_fx;
    id<MTLBuffer> b_hp;
    id<MTLBuffer> b_src;
    id<MTLBuffer> b_out0; // area / y / vout / dist
    id<MTLBuffer> b_out1; // normals / rots
    id<MTLBuffer> b_out2; // mean_h
    id<MTLBuffer> b_out3; // gauss_k
    id<MTLBuffer> b_out4; // lap

    // Host outputs for CPU/Accelerate BASE
    float *base_out0;
    float *base_out1;
    float *base_out2;
    float *base_out3;
    float *base_out4;

    gcd_mesh_ws gcd_ws;

    // MPSGraph baseline bundle
    mvs_mps_bundle mpsg;
    int has_mpsg;

    // Accelerate Sparse matrices & preconditioners
    long *sym_cs, *ord_cs;
    int *sym_ri, *ord_ri;
    float *sym_val, *ord_val;
    SparseMatrix_Float sp_sym, sp_ord;
    SparseOpaquePreconditioner_Float pre_sym, pre_ord;
    int has_sp, has_pre;

    // Second Accelerate Sparse matrix for Geodesic Stage 3 (Poisson)
    long *sym2_cs, *ord2_cs;
    int *sym2_ri, *ord2_ri;
    float *sym2_val, *ord2_val;
    SparseMatrix_Float sp2_sym, sp2_ord;
    SparseOpaquePreconditioner_Float pre2_sym, pre2_ord;
    int has_sp2, has_pre2;
} meshvs_state;

static bm_status run_ours_once(meshvs_state *st, bm_mesh_info *info)
{
    if (st->kind == MVS_HETERO_CURV) {
        bm_mesh_params p = {.cot_clamp = st->cot_clamp, .threads = 0u, .flags = 0u};
        return bm_gpu_mesh_curvature_f32(
            st->ours_ctx, st->ours_topo, (__bridge void *)st->b_vrest,
            (__bridge void *)st->b_out0, (__bridge void *)st->b_out1,
            (__bridge void *)st->b_out2, (__bridge void *)st->b_out3,
            (__bridge void *)st->b_out4, &p, info);
    }
    if (st->kind == MVS_HETERO_SPMV) {
        bm_mesh_spmv_params p = {
            .channels = 3u, .alpha = 0.0f, .beta = 1.0f, .threads = 0u, .flags = 0u};
        return bm_gpu_mesh_laplacian_spmv_f32(
            st->ours_ctx, st->ours_topo, (__bridge void *)st->b_ew,
            (__bridge void *)st->b_dg, NULL, (__bridge void *)st->b_vin,
            (__bridge void *)st->b_out0, &p, info);
    }
    if (st->kind == MVS_GPU_TAUBIN) {
        bm_mesh_smooth_params p = {0};
        p.method = BM_MESH_SMOOTH_TAUBIN;
        p.n_iters = st->n_iters;
        p.lambda = st->taubin_lam;
        p.mu = st->taubin_mu;
        p.cot_clamp = st->cot_clamp;
        return bm_gpu_mesh_smooth_f32(
            st->ours_ctx, st->ours_topo, (__bridge void *)st->b_vin,
            (__bridge void *)st->b_ew, (__bridge void *)st->b_dg, NULL, NULL,
            NULL, (__bridge void *)st->b_out0, &p, info);
    }
    if (st->kind == MVS_GPU_IMPLICIT) {
        bm_mesh_smooth_params p = {0};
        p.method = BM_MESH_SMOOTH_IMPLICIT;
        p.n_iters = 1u;
        p.dt = st->imp_dt;
        p.max_pcg_iters = st->max_pcg;
        p.pcg_rtol = st->pcg_rtol;
        p.cot_clamp = st->cot_clamp;
        return bm_gpu_mesh_smooth_f32(
            st->ours_ctx, st->ours_topo, (__bridge void *)st->b_vin,
            (__bridge void *)st->b_ew, (__bridge void *)st->b_dg,
            (__bridge void *)st->b_ar, (__bridge void *)st->b_fx,
            (__bridge void *)st->b_vin, (__bridge void *)st->b_out0, &p, info);
    }
    if (st->kind == MVS_GPU_GEODESIC) {
        bm_mesh_geodesic_params p = {0};
        p.time_scale = 1.0f;
        p.dt = st->geo_dt;
        p.poisson_reg = st->geo_reg;
        p.max_heat_iters = 120u;
        p.max_poisson_iters = 200u;
        p.rtol = st->pcg_rtol;
        p.cot_clamp = st->cot_clamp;
        return bm_gpu_mesh_geodesic_heat_f32(
            st->ours_ctx, st->ours_topo, (__bridge void *)st->b_vrest,
            (__bridge void *)st->b_ew, (__bridge void *)st->b_dg,
            (__bridge void *)st->b_ar, st->n_sources,
            (__bridge void *)st->b_src, (__bridge void *)st->b_out0, &p, info);
    }
    bm_mesh_arap_params p = {0};
    p.n_iters = st->n_iters;
    p.max_pcg_iters = st->max_pcg;
    p.pcg_rtol = st->pcg_rtol;
    p.energy_rtol = 0.0;
    p.cot_clamp = st->cot_clamp;
    return bm_gpu_mesh_arap_f32(
        st->ours_ctx, st->ours_topo, (__bridge void *)st->b_vrest, NULL,
        (__bridge void *)st->b_ew, (__bridge void *)st->b_dg,
        (__bridge void *)st->b_fx, (__bridge void *)st->b_hp,
        (__bridge void *)st->b_out0, (__bridge void *)st->b_out1, &p, info);
}

static bm_status run_base_cand(meshvs_state *st, meshvs_cand c)
{
    const uint32_t nv = st->nv;
    if (c >= MC_MPSG_L1 && c <= MC_MPSG_EX_L0_EV) {
        return mvs_run_mps(&st->mpsg, c);
    }
    if (st->kind == MVS_HETERO_CURV) {
        gcd_curv_run(&st->host_topo, st->verts_rest, st->cot_clamp,
                     st->base_out0, st->base_out1, st->base_out2, st->base_out3,
                     st->base_out4);
        return BM_OK;
    }
    if (st->kind == MVS_HETERO_SPMV) {
        if (c == MC_GCD_10C) {
            gcd_spmv3_run(&st->host_topo, st->edge_w, st->diag, st->verts_in,
                          st->base_out0);
            return BM_OK;
        }
        DenseMatrix_Float mx = {.rowCount = (int)nv,
                                .columnCount = 3,
                                .columnStride = (int)nv,
                                .attributes = {.transpose = false},
                                .data = st->gcd_ws.col_x};
        DenseMatrix_Float my = {.rowCount = (int)nv,
                                .columnCount = 3,
                                .columnStride = (int)nv,
                                .attributes = {.transpose = false},
                                .data = st->gcd_ws.col_y};
        if (c == MC_ACC_SYM) {
            SparseMultiply(st->sp_sym, mx, my);
        } else {
            SparseMultiply(st->sp_ord, mx, my);
        }
        return BM_OK;
    }
    if (st->kind == MVS_GPU_TAUBIN) {
        gcd_taubin_run(&st->host_topo, st->edge_w, st->diag, st->verts_in,
                       st->n_iters, st->taubin_lam, st->taubin_mu,
                       st->gcd_ws.tmp_v0, st->gcd_ws.tmp_v1, st->base_out0);
        return BM_OK;
    }
    if (st->kind == MVS_GPU_IMPLICIT) {
        if (c == MC_GCD_10C) {
            // Assemble RHS and warm-start x_io = verts_in
            const bm_mesh_topo *t = &st->host_topo;
            dispatch_apply(
                MESHVS_CPU_THREADS,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                ^(size_t tid) {
                    uint32_t v0 =
                        (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                    uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                             MESHVS_CPU_THREADS);
                    for (uint32_t i = v0; i < v1; i++) {
                        size_t o = 3u * (size_t)i;
                        st->base_out0[o + 0u] = st->verts_in[o + 0u];
                        st->base_out0[o + 1u] = st->verts_in[o + 1u];
                        st->base_out0[o + 2u] = st->verts_in[o + 2u];
                        if (st->fixed[i]) {
                            st->gcd_ws.rhs_buf[o + 0u] = 0.0f;
                            st->gcd_ws.rhs_buf[o + 1u] = 0.0f;
                            st->gcd_ws.rhs_buf[o + 2u] = 0.0f;
                            continue;
                        }
                        float ai = st->area[i];
                        float bx = ai * st->verts_in[o + 0u];
                        float by = ai * st->verts_in[o + 1u];
                        float bz = ai * st->verts_in[o + 2u];
                        for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                            uint32_t nb = t->adj_col[e];
                            if (st->fixed[nb]) {
                                float w = st->imp_dt * st->edge_w[e];
                                bx = fmaf(w, st->verts_in[3u * (size_t)nb + 0u], bx);
                                by = fmaf(w, st->verts_in[3u * (size_t)nb + 1u], by);
                                bz = fmaf(w, st->verts_in[3u * (size_t)nb + 2u], bz);
                            }
                        }
                        st->gcd_ws.rhs_buf[o + 0u] = bx;
                        st->gcd_ws.rhs_buf[o + 1u] = by;
                        st->gcd_ws.rhs_buf[o + 2u] = bz;
                    }
                });
            gcd_pcg_run(&st->host_topo, st->edge_w, st->diag, st->area,
                        st->fixed, 3u, 1.0f, st->imp_dt, st->gcd_ws.rhs_buf,
                        st->base_out0, st->max_pcg, st->pcg_rtol,
                        st->gcd_ws.r_buf, st->gcd_ws.p_buf, st->gcd_ws.q_buf,
                        st->gcd_ws.inv_d);
            return BM_OK;
        }
        // Accelerate SparseSolve (3 channels solved concurrently with CG + diag precond)
        const bm_mesh_topo *t = &st->host_topo;
        dispatch_apply(
            MESHVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                uint32_t v0 =
                    (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                         MESHVS_CPU_THREADS);
                for (uint32_t i = v0; i < v1; i++) {
                    size_t o = 3u * (size_t)i;
                    st->gcd_ws.col_x[0u * (size_t)nv + i] = st->verts_in[o + 0u];
                    st->gcd_ws.col_x[1u * (size_t)nv + i] = st->verts_in[o + 1u];
                    st->gcd_ws.col_x[2u * (size_t)nv + i] = st->verts_in[o + 2u];
                    if (st->fixed[i]) {
                        st->gcd_ws.col_b[0u * (size_t)nv + i] = st->verts_in[o + 0u];
                        st->gcd_ws.col_b[1u * (size_t)nv + i] = st->verts_in[o + 1u];
                        st->gcd_ws.col_b[2u * (size_t)nv + i] = st->verts_in[o + 2u];
                        continue;
                    }
                    float ai = st->area[i];
                    float bx = ai * st->verts_in[o + 0u];
                    float by = ai * st->verts_in[o + 1u];
                    float bz = ai * st->verts_in[o + 2u];
                    for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                        uint32_t nb = t->adj_col[e];
                        if (st->fixed[nb]) {
                            float w = st->imp_dt * st->edge_w[e];
                            bx = fmaf(w, st->verts_in[3u * (size_t)nb + 0u], bx);
                            by = fmaf(w, st->verts_in[3u * (size_t)nb + 1u], by);
                            bz = fmaf(w, st->verts_in[3u * (size_t)nb + 2u], bz);
                        }
                    }
                    st->gcd_ws.col_b[0u * (size_t)nv + i] = bx;
                    st->gcd_ws.col_b[1u * (size_t)nv + i] = by;
                    st->gcd_ws.col_b[2u * (size_t)nv + i] = bz;
                }
            });
        __block int any_fail = 0;
        const int use_sym = (c == MC_ACC_SYM);
        dispatch_apply(
            3u, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t ch) {
                SparseCGOptions opts;
                memset(&opts, 0, sizeof opts);
                opts.reportError = mvs_silent_sparse_err;
                opts.maxIterations = (int)st->max_pcg;
                opts.atol = 0.0;
                opts.rtol = st->pcg_rtol;
                SparseIterativeMethod meth = SparseConjugateGradient(opts);
                DenseVector_Float db = {.count = (int)nv,
                                        .data = st->gcd_ws.col_b + ch * (size_t)nv};
                DenseVector_Float dx = {.count = (int)nv,
                                        .data = st->gcd_ws.col_x + ch * (size_t)nv};
                SparseIterativeStatus_t ast =
                    use_sym ? SparseSolve(meth, st->sp_sym, db, dx, st->pre_sym)
                            : SparseSolve(meth, st->sp_ord, db, dx, st->pre_ord);
                if (ast != SparseIterativeConverged &&
                    ast != SparseIterativeMaxIterations) {
                    __atomic_store_n(&any_fail, 1, __ATOMIC_RELAXED);
                }
            });
        dispatch_apply(
            MESHVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                uint32_t v0 =
                    (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                         MESHVS_CPU_THREADS);
                for (uint32_t i = v0; i < v1; i++) {
                    st->base_out0[3u * (size_t)i + 0u] =
                        st->gcd_ws.col_x[0u * (size_t)nv + i];
                    st->base_out0[3u * (size_t)i + 1u] =
                        st->gcd_ws.col_x[1u * (size_t)nv + i];
                    st->base_out0[3u * (size_t)i + 2u] =
                        st->gcd_ws.col_x[2u * (size_t)nv + i];
                }
            });
        return any_fail ? BM_ERR_MISMATCH : BM_OK;
    }
    if (st->kind == MVS_GPU_GEODESIC) {
        memset(st->gcd_ws.u_buf, 0, (size_t)nv * sizeof(float));
        memset(st->gcd_ws.rhs_buf, 0, (size_t)nv * sizeof(float));
        for (uint32_t k = 0u; k < st->n_sources; k++) {
            st->gcd_ws.rhs_buf[st->sources[k]] = 1.0f;
        }
        if (c == MC_GCD_10C) {
            gcd_pcg_run(&st->host_topo, st->edge_w, st->diag, st->area, NULL,
                        1u, 1.0f, st->geo_dt, st->gcd_ws.rhs_buf,
                        st->gcd_ws.u_buf, 120u, st->pcg_rtol, st->gcd_ws.r_buf,
                        st->gcd_ws.p_buf, st->gcd_ws.q_buf, st->gcd_ws.inv_d);
            gcd_geo_stage2(&st->host_topo, st->verts_rest, st->gcd_ws.u_buf,
                           st->cot_clamp, st->gcd_ws.fg_buf, st->gcd_ws.rhs_buf);
            memset(st->base_out0, 0, (size_t)nv * sizeof(float));
            gcd_pcg_run(&st->host_topo, st->edge_w, st->diag, st->area, NULL,
                        1u, st->geo_reg, 1.0f, st->gcd_ws.rhs_buf,
                        st->base_out0, 200u, st->pcg_rtol, st->gcd_ws.r_buf,
                        st->gcd_ws.p_buf, st->gcd_ws.q_buf, st->gcd_ws.inv_d);
        } else {
            const int use_sym = (c == MC_ACC_SYM);
            SparseCGOptions opts1;
            memset(&opts1, 0, sizeof opts1);
            opts1.reportError = mvs_silent_sparse_err;
            opts1.maxIterations = 120;
            opts1.rtol = st->pcg_rtol;
            DenseVector_Float db1 = {.count = (int)nv, .data = st->gcd_ws.rhs_buf};
            DenseVector_Float du1 = {.count = (int)nv, .data = st->gcd_ws.u_buf};
            SparseIterativeStatus_t s1 =
                use_sym ? SparseSolve(SparseConjugateGradient(opts1),
                                      st->sp_sym, db1, du1, st->pre_sym)
                        : SparseSolve(SparseConjugateGradient(opts1),
                                      st->sp_ord, db1, du1, st->pre_ord);
            if (s1 != SparseIterativeConverged &&
                s1 != SparseIterativeMaxIterations) return BM_ERR_MISMATCH;
            gcd_geo_stage2(&st->host_topo, st->verts_rest, st->gcd_ws.u_buf,
                           st->cot_clamp, st->gcd_ws.fg_buf, st->gcd_ws.rhs_buf);
            memset(st->base_out0, 0, (size_t)nv * sizeof(float));
            SparseCGOptions opts2;
            memset(&opts2, 0, sizeof opts2);
            opts2.reportError = mvs_silent_sparse_err;
            opts2.maxIterations = 200;
            opts2.rtol = st->pcg_rtol;
            DenseVector_Float db2 = {.count = (int)nv, .data = st->gcd_ws.rhs_buf};
            DenseVector_Float du2 = {.count = (int)nv, .data = st->base_out0};
            SparseIterativeStatus_t s2 =
                use_sym ? SparseSolve(SparseConjugateGradient(opts2),
                                      st->sp2_sym, db2, du2, st->pre2_sym)
                        : SparseSolve(SparseConjugateGradient(opts2),
                                      st->sp2_ord, db2, du2, st->pre2_ord);
            if (s2 != SparseIterativeConverged &&
                s2 != SparseIterativeMaxIterations) return BM_ERR_MISMATCH;
        }
        float mins = st->base_out0[st->sources[0]];
        for (uint32_t k = 1u; k < st->n_sources; k++) {
            float v = st->base_out0[st->sources[k]];
            if (v < mins) mins = v;
        }
        for (uint32_t i = 0u; i < nv; i++) st->base_out0[i] -= mins;
        return BM_OK;
    }

    // MVS_GPU_ARAP
    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            uint32_t v0 = (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
            uint32_t v1 =
                (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
            for (uint32_t i = v0; i < v1; i++) {
                size_t o = 3u * (size_t)i;
                const float *src = st->fixed[i] ? st->hpos : st->verts_rest;
                st->base_out0[o + 0u] = src[o + 0u];
                st->base_out0[o + 1u] = src[o + 1u];
                st->base_out0[o + 2u] = src[o + 2u];
                if (c != MC_GCD_10C) {
                    st->gcd_ws.col_x[0u * (size_t)nv + i] = src[o + 0u];
                    st->gcd_ws.col_x[1u * (size_t)nv + i] = src[o + 1u];
                    st->gcd_ws.col_x[2u * (size_t)nv + i] = src[o + 2u];
                }
            }
        });
    for (uint32_t it = 0u; it < st->n_iters; it++) {
        if (c == MC_GCD_10C) {
            gcd_arap_local_rhs(&st->host_topo, st->verts_rest, st->base_out0,
                               st->edge_w, st->fixed, st->hpos, 0,
                               st->gcd_ws.svd_work, st->base_out1,
                               st->gcd_ws.rhs_buf, NULL);
            gcd_pcg_run(&st->host_topo, st->edge_w, st->diag, NULL, st->fixed,
                        3u, 0.0f, 1.0f, st->gcd_ws.rhs_buf, st->base_out0,
                        st->max_pcg, st->pcg_rtol, st->gcd_ws.r_buf,
                        st->gcd_ws.p_buf, st->gcd_ws.q_buf, st->gcd_ws.inv_d);
        } else {
            const int use_sym = (c == MC_ACC_SYM);
            gcd_arap_local_rhs(&st->host_topo, st->verts_rest, st->base_out0,
                               st->edge_w, st->fixed, st->hpos, 1,
                               st->gcd_ws.svd_work, st->base_out1, NULL,
                               st->gcd_ws.col_b);
            __block int any_fail = 0;
            dispatch_apply(
                3u, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                ^(size_t ch) {
                    SparseCGOptions opts;
                    memset(&opts, 0, sizeof opts);
                    opts.reportError = mvs_silent_sparse_err;
                    opts.maxIterations = (int)st->max_pcg;
                    opts.rtol = st->pcg_rtol;
                    DenseVector_Float db = {.count = (int)nv,
                                            .data = st->gcd_ws.col_b +
                                                    ch * (size_t)nv};
                    DenseVector_Float dx = {.count = (int)nv,
                                            .data = st->gcd_ws.col_x +
                                                    ch * (size_t)nv};
                    SparseIterativeStatus_t ast =
                        use_sym ? SparseSolve(SparseConjugateGradient(opts),
                                              st->sp_sym, db, dx, st->pre_sym)
                                : SparseSolve(SparseConjugateGradient(opts),
                                              st->sp_ord, db, dx, st->pre_ord);
                    if (ast != SparseIterativeConverged &&
                        ast != SparseIterativeMaxIterations) {
                        __atomic_store_n(&any_fail, 1, __ATOMIC_RELAXED);
                    }
                });
            if (any_fail) return BM_ERR_MISMATCH;
            dispatch_apply(
                MESHVS_CPU_THREADS,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                ^(size_t tid) {
                    uint32_t v0 =
                        (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                    uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                             MESHVS_CPU_THREADS);
                    for (uint32_t i = v0; i < v1; i++) {
                        st->base_out0[3u * (size_t)i + 0u] =
                            st->gcd_ws.col_x[0u * (size_t)nv + i];
                        st->base_out0[3u * (size_t)i + 1u] =
                            st->gcd_ws.col_x[1u * (size_t)nv + i];
                        st->base_out0[3u * (size_t)i + 2u] =
                            st->gcd_ws.col_x[2u * (size_t)nv + i];
                    }
                });
        }
    }
    return BM_OK;
}

static bm_status meshvs_sample(void *vstate, int side, uint32_t calls,
                               uint64_t *ns)
{
    meshvs_state *st = (meshvs_state *)vstate;
    uint64_t total = 0ull;
    for (uint32_t c = 0u; c < calls; c++) {
        if (side == VS_OURS) {
            const uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_ours_once(st, NULL);
            const uint64_t t1 = bm_cpu_now_ns();
            if (s != BM_OK) return s;
            total += (t1 - t0);
        } else {
            const uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_base_cand(st, st->base_cand);
            const uint64_t t1 = bm_cpu_now_ns();
            if (s != BM_OK) return s;
            total += (t1 - t0);
        }
    }
    *ns = total;
    return BM_OK;
}

static void meshvs_release(void *vstate)
{
    meshvs_state *st = (meshvs_state *)vstate;
    if (st == NULL) return;
    if (st->has_pre) {
        SparseCleanup(st->pre_sym);
        SparseCleanup(st->pre_ord);
    }
    if (st->has_pre2) {
        SparseCleanup(st->pre2_sym);
        SparseCleanup(st->pre2_ord);
    }
    bm_gpu_mesh_topo_free(st->ours_topo);
    bm_gpu_mesh_free(st->ours_ctx);
    bm_mesh_topo_free(&st->host_topo);
    mvs_mps_release(&st->mpsg);
    gcd_mesh_ws_free(&st->gcd_ws);
    st->b_vrest = nil; st->b_vin = nil; st->b_ew = nil; st->b_dg = nil;
    st->b_ar = nil; st->b_fx = nil; st->b_hp = nil; st->b_src = nil;
    st->b_out0 = nil; st->b_out1 = nil; st->b_out2 = nil; st->b_out3 = nil;
    st->b_out4 = nil;
    free(st->verts_rest); free(st->verts_in); free(st->edge_w); free(st->diag);
    free(st->area); free(st->fixed); free(st->hpos);
    free(st->base_out0); free(st->base_out1); free(st->base_out2);
    free(st->base_out3); free(st->base_out4);
    free(st->sym_cs); free(st->sym_ri); free(st->sym_val);
    free(st->ord_cs); free(st->ord_ri); free(st->ord_val);
    free(st->sym2_cs); free(st->sym2_ri); free(st->sym2_val);
    free(st->ord2_cs); free(st->ord2_ri); free(st->ord2_val);
    free(st);
}

static int parse_mesh_kind(const char *name, meshvs_kind *out)
{
    if (strcmp(name, "mesh.hetero.curvature.f32") == 0) {
        *out = MVS_HETERO_CURV; return 1;
    }
    if (strcmp(name, "mesh.hetero.laplacian_spmv.f32") == 0) {
        *out = MVS_HETERO_SPMV; return 1;
    }
    if (strcmp(name, "gpu.mesh.smooth_taubin.f32") == 0) {
        *out = MVS_GPU_TAUBIN; return 1;
    }
    if (strcmp(name, "gpu.mesh.smooth_implicit.f32") == 0) {
        *out = MVS_GPU_IMPLICIT; return 1;
    }
    if (strcmp(name, "gpu.mesh.geodesic_heat.f32") == 0) {
        *out = MVS_GPU_GEODESIC; return 1;
    }
    if (strcmp(name, "gpu.mesh.arap.f32") == 0) {
        *out = MVS_GPU_ARAP; return 1;
    }
    return 0;
}

static const char *mvs_cand_name(meshvs_kind k, meshvs_cand c)
{
    if (c == MC_GCD_10C) {
        if (k == MVS_HETERO_CURV) return "gcd.curv.10c";
        if (k == MVS_HETERO_SPMV) return "gcd.spmv.10c";
        if (k == MVS_GPU_TAUBIN) return "gcd.taubin.10c";
        if (k == MVS_GPU_IMPLICIT) return "gcd.pcg.10c";
        if (k == MVS_GPU_GEODESIC) return "gcd.geo.10c";
        return "gcd.arap.10c";
    }
    if (c == MC_MPSG_L1) return "mpsg.L1";
    if (c == MC_MPSG_L0) return "mpsg.L0";
    if (c == MC_MPSG_EX_L1) return "mpsg.exL1";
    if (c == MC_MPSG_EX_L0) return "mpsg.exL0";
    if (c == MC_MPSG_L1_EV) return "mpsg.L1.ev";
    if (c == MC_MPSG_L0_EV) return "mpsg.L0.ev";
    if (c == MC_MPSG_EX_L1_EV) return "mpsg.exL1.ev";
    if (c == MC_MPSG_EX_L0_EV) return "mpsg.exL0.ev";
    if (c == MC_ACC_SYM) {
        if (k == MVS_HETERO_SPMV) return "acc.spmv.sym";
        if (k == MVS_GPU_IMPLICIT) return "acc.cg.sym";
        if (k == MVS_GPU_GEODESIC) return "acc.geo.sym";
        return "acc.arap.sym";
    }
    if (k == MVS_HETERO_SPMV) return "acc.spmv.ord";
    if (k == MVS_GPU_IMPLICIT) return "acc.cg.ord";
    if (k == MVS_GPU_GEODESIC) return "acc.geo.ord";
    return "acc.arap.ord";
}

// Pure-double parallel Jacobi PCG for verification of Geodesic & ARAP references
static int mvs_ref_pcg_f64(const bm_mesh_topo *t, const double *ew,
                           const double *dg, const double *ar,
                           const uint8_t *fixed, uint32_t ch, double am,
                           double bl, const double *rhs, double *x,
                           uint32_t max_it, double rtol)
{
    const uint32_t nv = t->n_verts;
    const size_t n = (size_t)nv * ch;
    double *r = (double *)malloc(n * sizeof(double));
    double *p = (double *)malloc(n * sizeof(double));
    double *q = (double *)malloc(n * sizeof(double));
    double *id = (double *)malloc((size_t)nv * sizeof(double));
    if (!r || !p || !q || !id) {
        free(r); free(p); free(q); free(id);
        return 0;
    }
    const int use_m = (am != 0.0 && ar != NULL);
    for (uint32_t i = 0u; i < nv; i++) {
        int fx = (fixed != NULL && fixed[i] != 0u);
        if (fx) {
            id[i] = 0.0;
            for (uint32_t c = 0u; c < ch; c++) p[(size_t)i * ch + c] = 0.0;
        } else {
            double d = (use_m ? am * ar[i] : 0.0) + bl * dg[i];
            id[i] = d > 1e-30 ? (1.0 / d) : 0.0;
            for (uint32_t c = 0u; c < ch; c++) p[(size_t)i * ch + c] = x[(size_t)i * ch + c];
        }
    }
    double pb2_a[MESHVS_CPU_THREADS][3], pr2_a[MESHVS_CPU_THREADS][3],
        prz_a[MESHVS_CPU_THREADS][3], ppq_a[MESHVS_CPU_THREADS][3];
    double (*pb2)[3] = pb2_a;
    double (*pr2)[3] = pr2_a;
    double (*prz)[3] = prz_a;
    double (*ppq)[3] = ppq_a;
    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            uint32_t v0 = (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
            uint32_t v1 =
                (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
            double lb[3] = {0}, lr[3] = {0}, lz[3] = {0};
            for (uint32_t i = v0; i < v1; i++) {
                if (fixed != NULL && fixed[i]) {
                    for (uint32_t c = 0u; c < ch; c++) {
                        r[(size_t)i * ch + c] = 0.0;
                        q[(size_t)i * ch + c] = 0.0;
                    }
                    continue;
                }
                for (uint32_t c = 0u; c < ch; c++) {
                    double s = 0.0;
                    for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                        s += ew[e] * p[(size_t)t->adj_col[e] * ch + c];
                    }
                    size_t idx = (size_t)i * ch + c;
                    double qi = (use_m ? am * ar[i] * p[idx] : 0.0) +
                                bl * (dg[i] * p[idx] - s);
                    double ri = rhs[idx] - qi;
                    r[idx] = ri;
                    q[idx] = id[i] * ri;
                    lb[c] += rhs[idx] * rhs[idx];
                    lr[c] += ri * ri;
                    lz[c] += ri * q[idx];
                }
            }
            for (uint32_t c = 0u; c < 3u; c++) {
                pb2[tid][c] = lb[c]; pr2[tid][c] = lr[c]; prz[tid][c] = lz[c];
            }
        });
    memcpy(p, q, n * sizeof(double));
    double b2[3] = {0}, r2[3] = {0}, rz[3] = {0}, tol2[3] = {0};
    int done[3] = {1, 1, 1};
    for (uint32_t c = 0u; c < ch; c++) {
        for (uint32_t k = 0u; k < MESHVS_CPU_THREADS; k++) {
            b2[c] += pb2[k][c]; r2[c] += pr2[k][c]; rz[c] += prz[k][c];
        }
        tol2[c] = rtol * rtol * (b2[c] > 0.0 ? b2[c] : 1.0);
        done[c] = (r2[c] <= tol2[c]);
    }
    for (uint32_t it = 0u; it < max_it && !(done[0] && done[1] && done[2]); it++) {
        dispatch_apply(
            MESHVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                uint32_t v0 =
                    (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                         MESHVS_CPU_THREADS);
                double lpq[3] = {0};
                for (uint32_t i = v0; i < v1; i++) {
                    if (fixed != NULL && fixed[i]) {
                        for (uint32_t c = 0u; c < ch; c++) q[(size_t)i * ch + c] = 0.0;
                        continue;
                    }
                    for (uint32_t c = 0u; c < ch; c++) {
                        double s = 0.0;
                        for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                            s += ew[e] * p[(size_t)t->adj_col[e] * ch + c];
                        }
                        size_t idx = (size_t)i * ch + c;
                        double qi = (use_m ? am * ar[i] * p[idx] : 0.0) +
                                    bl * (dg[i] * p[idx] - s);
                        q[idx] = qi;
                        lpq[c] += p[idx] * qi;
                    }
                }
                for (uint32_t c = 0u; c < 3u; c++) ppq[tid][c] = lpq[c];
            });
        double av[3] = {0};
        for (uint32_t c = 0u; c < ch; c++) {
            double pq = 0.0;
            for (uint32_t k = 0u; k < MESHVS_CPU_THREADS; k++) pq += ppq[k][c];
            if (!done[c] && pq > 0.0) av[c] = rz[c] / pq;
        }
        const double a0 = av[0], a1 = av[1], a2 = av[2];
        dispatch_apply(
            MESHVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                uint32_t v0 =
                    (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                         MESHVS_CPU_THREADS);
                double a_[3] = {a0, a1, a2};
                double lr[3] = {0}, lz[3] = {0};
                for (uint32_t i = v0; i < v1; i++) {
                    for (uint32_t c = 0u; c < ch; c++) {
                        size_t idx = (size_t)i * ch + c;
                        x[idx] += a_[c] * p[idx];
                        r[idx] -= a_[c] * q[idx];
                        lr[c] += r[idx] * r[idx];
                        lz[c] += r[idx] * r[idx] * id[i];
                    }
                }
                for (uint32_t c = 0u; c < 3u; c++) {
                    pr2[tid][c] = lr[c]; prz[tid][c] = lz[c];
                }
            });
        double bv[3] = {0};
        for (uint32_t c = 0u; c < ch; c++) {
            double r2n = 0.0, rzn = 0.0;
            for (uint32_t k = 0u; k < MESHVS_CPU_THREADS; k++) {
                r2n += pr2[k][c]; rzn += prz[k][c];
            }
            if (r2n <= tol2[c]) {
                done[c] = 1;
            } else if (rzn > 0.0 && rz[c] > 0.0) {
                bv[c] = rzn / rz[c];
                rz[c] = rzn;
            }
        }
        if (done[0] && done[1] && done[2]) break;
        const double b0 = bv[0], b1 = bv[1], b2c = bv[2];
        dispatch_apply(
            MESHVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                uint32_t v0 =
                    (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                         MESHVS_CPU_THREADS);
                double b_[3] = {b0, b1, b2c};
                for (uint32_t i = v0; i < v1; i++) {
                    for (uint32_t c = 0u; c < ch; c++) {
                        size_t idx = (size_t)i * ch + c;
                        p[idx] = id[i] * r[idx] + b_[c] * p[idx];
                    }
                }
            });
    }
    free(r); free(p); free(q); free(id);
    return 1;
}

static void mvs_verify_implicit_f64(const meshvs_state *st, const float *got,
                                    int *pass_out, char *buf, size_t bsz)
{
    const uint32_t nv = st->nv;
    int fin = 1;
    for (size_t i = 0u; i < 3u * (size_t)nv; i++) {
        if (!isfinite(got[i])) { fin = 0; break; }
    }
    if (!fin) {
        *pass_out = 0;
        snprintf(buf, bsz, "nonfinite output");
        return;
    }
    double pr2_a[MESHVS_CPU_THREADS], pb2_a[MESHVS_CPU_THREADS],
        pbc_a[MESHVS_CPU_THREADS];
    double *pr2 = pr2_a, *pb2 = pb2_a, *pbc = pbc_a;
    const bm_mesh_topo *t = &st->host_topo;
    dispatch_apply(
        MESHVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            uint32_t v0 = (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
            uint32_t v1 =
                (uint32_t)(((uint64_t)nv * (tid + 1u)) / MESHVS_CPU_THREADS);
            double lr2 = 0.0, lb2 = 0.0, lbc = 0.0;
            for (uint32_t i = v0; i < v1; i++) {
                size_t o = 3u * (size_t)i;
                if (st->fixed[i]) {
                    for (int c = 0; c < 3; c++) {
                        double e = fabs((double)got[o + c] - (double)st->verts_in[o + c]);
                        if (e > lbc) lbc = e;
                    }
                    continue;
                }
                double ai = (double)st->area[i];
                double di = (double)st->diag[i];
                double dt = (double)st->imp_dt;
                for (int c = 0; c < 3; c++) {
                    double xi = (double)got[o + c];
                    double bi = ai * (double)st->verts_in[o + c];
                    double sw = 0.0;
                    for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                        uint32_t nb = t->adj_col[e];
                        double w = (double)st->edge_w[e];
                        if (st->fixed[nb]) {
                            bi += dt * w * (double)st->verts_in[3u * (size_t)nb + c];
                        } else {
                            sw += w * (double)got[3u * (size_t)nb + c];
                        }
                    }
                    double axi = ai * xi + dt * (di * xi - sw);
                    double ri = bi - axi;
                    lr2 += ri * ri;
                    lb2 += bi * bi;
                }
            }
            pr2[tid] = lr2; pb2[tid] = lb2; pbc[tid] = lbc;
        });
    double r2 = 0.0, b2 = 0.0, bc = 0.0;
    for (uint32_t k = 0u; k < MESHVS_CPU_THREADS; k++) {
        r2 += pr2[k]; b2 += pb2[k];
        if (pbc[k] > bc) bc = pbc[k];
    }
    double rel = b2 > 0.0 ? sqrt(r2 / b2) : sqrt(r2);
    *pass_out = isfinite(rel) && (rel <= 5e-4) && (bc <= 1e-6);
    snprintf(buf, bsz, "true_rel=%.2e bc_err=%.1e", rel, bc);
}

static void mvs_verify_arap_rots(const float *rots, uint32_t nv, int *pass_out,
                                 double *det_err_out, double *orth_err_out)
{
    int fin = 1;
    double mdet = 0.0, morth = 0.0;
    for (uint32_t i = 0u; i < nv; i++) {
        const float *R = rots + 9u * (size_t)i;
        for (int k = 0; k < 9; k++) {
            if (!isfinite(R[k])) { fin = 0; break; }
        }
        if (!fin) break;
        double det = (double)R[0] * ((double)R[4] * R[8] - (double)R[5] * R[7]) -
                     (double)R[1] * ((double)R[3] * R[8] - (double)R[5] * R[6]) +
                     (double)R[2] * ((double)R[3] * R[7] - (double)R[4] * R[6]);
        double de = fabs(det - 1.0);
        if (de > mdet) mdet = de;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                double s = (double)R[0 * 3 + r] * R[0 * 3 + c] +
                           (double)R[1 * 3 + r] * R[1 * 3 + c] +
                           (double)R[2 * 3 + r] * R[2 * 3 + c];
                double oe = fabs(s - (r == c ? 1.0 : 0.0));
                if (oe > morth) morth = oe;
            }
        }
    }
    *det_err_out = fin ? mdet : INFINITY;
    *orth_err_out = fin ? morth : INFINITY;
    *pass_out = fin && (mdet <= 1e-3) && (morth <= 1e-3);
}

bm_status vs_mesh_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    meshvs_kind kind;
    if (!parse_mesh_kind(request->name, &kind)) {
        snprintf(message, message_size, "unknown mesh case: %s", request->name);
        return BM_ERR_ARG;
    }
    const int want_dims =
        (kind == MVS_GPU_TAUBIN || kind == MVS_GPU_IMPLICIT ||
         kind == MVS_GPU_ARAP)
            ? 2
            : 1;
    if (request->dim_count != want_dims) {
        snprintf(message, message_size, "%s expects %d dimension(s)",
                 request->name, want_dims);
        return BM_ERR_ARG;
    }
    const uint64_t nv64 = request->dims[0];
    const uint64_t d1_64 = (want_dims == 2) ? request->dims[1] : 1ull;
    if (nv64 < 16ull || nv64 > 2097152ull || d1_64 < 1ull || d1_64 > 1000ull) {
        snprintf(message, message_size, "mesh dimensions out of range");
        return BM_ERR_RANGE;
    }
    // Enforce strict 6 GiB per-case memory cap on 24 GiB unified memory.
    const uint64_t est_ram = nv64 * 1600ull;
    if (est_ram > MESHVS_MAX_RAM_BYTES) {
        snprintf(message, message_size,
                 "mesh problem exceeds 6 GiB memory budget");
        return BM_ERR_RANGE;
    }

    bm_status stm = mvs_open_metal(message, message_size);
    if (stm != BM_OK) return stm;

    meshvs_state *st = (meshvs_state *)calloc(1u, sizeof(meshvs_state));
    if (!st) {
        snprintf(message, message_size, "out of memory allocating mesh state");
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->cot_clamp = BM_MESH_DEFAULT_COT_CLAMP;
    st->taubin_lam = 0.5f;
    st->taubin_mu = -0.53f;
    st->pcg_rtol = 1.0e-5;
    if (kind == MVS_GPU_TAUBIN) {
        st->n_iters = (uint32_t)d1_64;
    } else if (kind == MVS_GPU_IMPLICIT) {
        st->max_pcg = (uint32_t)d1_64;
    } else if (kind == MVS_GPU_ARAP) {
        st->n_iters = (uint32_t)d1_64;
        st->max_pcg = 250u;
    }

    uint32_t *faces = NULL;
    bm_status bs = build_mesh_for_v((uint32_t)nv64, &st->verts_rest, &faces,
                                    &st->nv, &st->nf, &st->is_sphere);
    if (bs != BM_OK) {
        snprintf(message, message_size, "mesh generator failed (%d)", (int)bs);
        meshvs_release(st);
        return bs;
    }
    bs = bm_mesh_topo_build(st->nv, st->nf, faces, &st->host_topo);
    free(faces);
    if (bs != BM_OK) {
        snprintf(message, message_size, "topo build failed (%d)", (int)bs);
        meshvs_release(st);
        return bs;
    }

    const uint32_t nv = st->nv;
    const size_t v3_b = (size_t)nv * 3u * sizeof(float);
    const size_t v1_b = (size_t)nv * sizeof(float);
    const size_t w_b = (size_t)st->host_topo.nnz_off * sizeof(float);
    const size_t r9_b = (size_t)nv * 9u * sizeof(float);

    st->verts_in = (float *)malloc(v3_b);
    st->edge_w = (float *)malloc(w_b);
    st->diag = (float *)malloc(v1_b);
    st->area = (float *)malloc(v1_b);
    st->fixed = (uint8_t *)calloc(nv, 1u);
    st->hpos = (float *)malloc(v3_b);
    if (!st->verts_in || !st->edge_w || !st->diag || !st->area || !st->fixed ||
        !st->hpos) {
        snprintf(message, message_size, "out of memory allocating mesh arrays");
        meshvs_release(st);
        return BM_ERR_MEMORY;
    }

    bs = bm_cpu_mesh_cotan_laplacian_f32(&st->host_topo, st->verts_rest,
                                         st->edge_w, st->diag, st->area, NULL,
                                         NULL);
    if (bs != BM_OK) {
        snprintf(message, message_size, "cotan prep failed (%d)", (int)bs);
        meshvs_release(st);
        return bs;
    }

    // Compute mean edge length for scale-invariant implicit dt.
    double esum = 0.0;
    for (uint32_t i = 0u; i < nv; i++) {
        for (uint32_t e = st->host_topo.adj_ptr[i];
             e < st->host_topo.adj_ptr[i + 1u]; e++) {
            uint32_t j = st->host_topo.adj_col[e];
            double dx = (double)st->verts_rest[3u * (size_t)j + 0u] -
                        (double)st->verts_rest[3u * (size_t)i + 0u];
            double dy = (double)st->verts_rest[3u * (size_t)j + 1u] -
                        (double)st->verts_rest[3u * (size_t)i + 1u];
            double dz = (double)st->verts_rest[3u * (size_t)j + 2u] -
                        (double)st->verts_rest[3u * (size_t)i + 2u];
            esum += sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    const double h_mean = esum / (double)st->host_topo.nnz_off;
    const double c_dt =
        (st->max_pcg <= 25u) ? 2.5 : ((st->max_pcg <= 60u) ? 6.0 : 25.0);
    st->imp_dt = (float)(c_dt * h_mean * h_mean);
    uint32_t ns = nv / 640u;
    if (ns < 1u) ns = 1u;
    if (ns > 1024u) ns = 1024u;
    st->n_sources = ns;
    if (ns == 1u) {
        st->sources[0] = 0u;
        st->geo_dt = 1.0f;
        st->geo_reg = 0.25f;
    } else {
        uint64_t srng = 0x53454544313331ull ^ ((uint64_t)nv << 4);
        const uint32_t stride = nv / ns;
        for (uint32_t k = 0u; k < ns; k++) {
            st->sources[k] = k * stride + (uint32_t)(mvs_sm64(&srng) % stride);
        }
        st->geo_dt = (float)(20.0 * h_mean * h_mean);
        st->geo_reg = (float)(0.002 / (h_mean * h_mean));
    }

    // Deterministic input field, pins, handles, and multi-source seeds.
    uint64_t rng = 0x4D455348313331ull ^ ((uint64_t)nv << 8);
    const double ang = 0.40; // ~23 deg twist for ARAP north cap
    const double ca = cos(ang), sa = sin(ang);
    for (uint32_t i = 0u; i < nv; i++) {
        double px = (double)st->verts_rest[3u * (size_t)i + 0u];
        double py = (double)st->verts_rest[3u * (size_t)i + 1u];
        double pz = (double)st->verts_rest[3u * (size_t)i + 2u];
        double s = 1.0 + 0.04 * mvs_rng_sym(&rng);
        st->verts_in[3u * (size_t)i + 0u] = (float)(px * s);
        st->verts_in[3u * (size_t)i + 1u] = (float)(py * s);
        st->verts_in[3u * (size_t)i + 2u] = (float)(pz * s);
        st->hpos[3u * (size_t)i + 0u] = (float)px;
        st->hpos[3u * (size_t)i + 1u] = (float)py;
        st->hpos[3u * (size_t)i + 2u] = (float)pz;
        if (kind == MVS_GPU_IMPLICIT) {
            if (i < 8u || i + 8u >= nv) st->fixed[i] = 1u;
        } else if (kind == MVS_GPU_ARAP) {
            if (st->is_sphere) {
                if (pz > 1.25) {
                    st->fixed[i] = 1u;
                    st->hpos[3u * (size_t)i + 0u] = (float)(ca * px - sa * py);
                    st->hpos[3u * (size_t)i + 1u] = (float)(sa * px + ca * py);
                    st->hpos[3u * (size_t)i + 2u] = (float)(pz + 0.25);
                } else if (pz < -1.25) {
                    st->fixed[i] = 1u;
                }
            } else {
                if (px > 1.8) {
                    st->fixed[i] = 1u;
                    st->hpos[3u * (size_t)i + 2u] = (float)(pz + 0.25);
                } else if (px < -1.8) {
                    st->fixed[i] = 1u;
                }
            }
        }
    }
    if (kind == MVS_GPU_ARAP) {
        // Guarantee at least 2 pinned vertices on any mesh shape.
        st->fixed[0] = 1u;
        st->fixed[nv - 1u] = 1u;
    }

    const bm_mesh_mode mode =
        (kind == MVS_HETERO_CURV || kind == MVS_HETERO_SPMV) ? BM_MESH_HETERO
                                                             : BM_MESH_GPU;
    bs = bm_gpu_mesh_create((__bridge void *)g_mvs_dev,
                            (__bridge void *)g_mvs_q, mode, &st->ours_ctx,
                            message, message_size);
    if (bs != BM_OK) {
        meshvs_release(st);
        return bs;
    }
    bs = bm_gpu_mesh_topo_create(st->ours_ctx, &st->host_topo, &st->ours_topo);
    if (bs != BM_OK) {
        snprintf(message, message_size, "gpu topo create failed (%d)", (int)bs);
        meshvs_release(st);
        return bs;
    }

    // Allocate shared Metal buffers for OURS & host outputs for BASE.
    st->b_vrest = mvs_alloc_shared(v3_b);
    st->b_vin = mvs_alloc_shared(v3_b);
    st->b_ew = mvs_alloc_shared(w_b);
    st->b_dg = mvs_alloc_shared(v1_b);
    st->b_ar = mvs_alloc_shared(v1_b);
    st->b_fx = mvs_alloc_shared(nv);
    st->b_hp = mvs_alloc_shared(v3_b);
    st->b_src = mvs_alloc_shared(sizeof st->sources);
    if (!st->b_vrest || !st->b_vin || !st->b_ew || !st->b_dg || !st->b_ar ||
        !st->b_fx || !st->b_hp || !st->b_src) {
        snprintf(message, message_size, "out of memory allocating Metal buffers");
        meshvs_release(st);
        return BM_ERR_MEMORY;
    }
    memcpy(st->b_vrest.contents, st->verts_rest, v3_b);
    memcpy(st->b_vin.contents, st->verts_in, v3_b);
    memcpy(st->b_ew.contents, st->edge_w, w_b);
    memcpy(st->b_dg.contents, st->diag, v1_b);
    memcpy(st->b_ar.contents, st->area, v1_b);
    memcpy(st->b_fx.contents, st->fixed, nv);
    memcpy(st->b_hp.contents, st->hpos, v3_b);
    memcpy(st->b_src.contents, st->sources, sizeof st->sources);

    if (kind == MVS_HETERO_CURV) {
        st->b_out0 = mvs_alloc_shared(v1_b);
        st->b_out1 = mvs_alloc_shared(v3_b);
        st->b_out2 = mvs_alloc_shared(v1_b);
        st->b_out3 = mvs_alloc_shared(v1_b);
        st->b_out4 = mvs_alloc_shared(v3_b);
        st->base_out0 = (float *)malloc(v1_b);
        st->base_out1 = (float *)malloc(v3_b);
        st->base_out2 = (float *)malloc(v1_b);
        st->base_out3 = (float *)malloc(v1_b);
        st->base_out4 = (float *)malloc(v3_b);
        if (!st->b_out0 || !st->b_out1 || !st->b_out2 || !st->b_out3 ||
            !st->b_out4 || !st->base_out0 || !st->base_out1 || !st->base_out2 ||
            !st->base_out3 || !st->base_out4) {
            meshvs_release(st);
            return BM_ERR_MEMORY;
        }
    } else if (kind == MVS_GPU_GEODESIC) {
        st->b_out0 = mvs_alloc_shared(v1_b);
        st->base_out0 = (float *)malloc(v1_b);
        if (!st->b_out0 || !st->base_out0) {
            meshvs_release(st);
            return BM_ERR_MEMORY;
        }
    } else if (kind == MVS_GPU_ARAP) {
        st->b_out0 = mvs_alloc_shared(v3_b);
        st->b_out1 = mvs_alloc_shared(r9_b);
        st->base_out0 = (float *)malloc(v3_b);
        st->base_out1 = (float *)malloc(r9_b);
        if (!st->b_out0 || !st->b_out1 || !st->base_out0 || !st->base_out1) {
            meshvs_release(st);
            return BM_ERR_MEMORY;
        }
    } else {
        st->b_out0 = mvs_alloc_shared(v3_b);
        st->base_out0 = (float *)malloc(v3_b);
        if (!st->b_out0 || !st->base_out0) {
            meshvs_release(st);
            return BM_ERR_MEMORY;
        }
    }

    if (gcd_mesh_ws_init(&st->gcd_ws, nv, st->nf, kind) != BM_OK) {
        meshvs_release(st);
        return BM_ERR_MEMORY;
    }
    if (kind == MVS_HETERO_SPMV) {
        for (uint32_t i = 0u; i < nv; i++) {
            st->gcd_ws.col_x[0u * (size_t)nv + i] = st->verts_in[3u * (size_t)i + 0u];
            st->gcd_ws.col_x[1u * (size_t)nv + i] = st->verts_in[3u * (size_t)i + 1u];
            st->gcd_ws.col_x[2u * (size_t)nv + i] = st->verts_in[3u * (size_t)i + 2u];
        }
    }

    // Build Accelerate Sparse matrices for SpMV, Implicit, Geodesic, & ARAP.
    if (kind == MVS_HETERO_SPMV || kind == MVS_GPU_IMPLICIT ||
        kind == MVS_GPU_GEODESIC || kind == MVS_GPU_ARAP) {
        const uint8_t *fx =
            (kind == MVS_GPU_IMPLICIT || kind == MVS_GPU_ARAP) ? st->fixed : NULL;
        float am = (kind == MVS_GPU_IMPLICIT || kind == MVS_GPU_GEODESIC) ? 1.0f : 0.0f;
        float bl = (kind == MVS_GPU_IMPLICIT)
                       ? st->imp_dt
                       : ((kind == MVS_GPU_GEODESIC) ? st->geo_dt : 1.0f);
        if (build_scalar_csc(&st->host_topo, st->edge_w, st->diag, st->area, fx,
                             UINT32_MAX, am, bl, &st->sym_cs, &st->sym_ri,
                             &st->sym_val, &st->ord_cs, &st->ord_ri,
                             &st->ord_val) == BM_OK) {
            SparseAttributes_t asy = {.kind = SparseSymmetric,
                                      .triangle = SparseLowerTriangle};
            SparseAttributes_t aor = {.kind = SparseOrdinary};
            st->sp_sym = (SparseMatrix_Float){
                .structure = {.rowCount = (int)nv, .columnCount = (int)nv,
                              .columnStarts = st->sym_cs, .rowIndices = st->sym_ri,
                              .attributes = asy, .blockSize = 1},
                .data = st->sym_val};
            st->sp_ord = (SparseMatrix_Float){
                .structure = {.rowCount = (int)nv, .columnCount = (int)nv,
                              .columnStarts = st->ord_cs, .rowIndices = st->ord_ri,
                              .attributes = aor, .blockSize = 1},
                .data = st->ord_val};
            st->has_sp = 1;
            if (kind != MVS_HETERO_SPMV) {
                st->pre_sym = SparseCreatePreconditioner(
                    SparsePreconditionerDiagonal, st->sp_sym);
                st->pre_ord = SparseCreatePreconditioner(
                    SparsePreconditionerDiagonal, st->sp_ord);
                st->has_pre = 1;
            }
        }
        if (kind == MVS_GPU_GEODESIC) {
            if (build_scalar_csc(&st->host_topo, st->edge_w, st->diag, st->area,
                                 NULL, UINT32_MAX, st->geo_reg, 1.0f,
                                 &st->sym2_cs, &st->sym2_ri, &st->sym2_val,
                                 &st->ord2_cs, &st->ord2_ri,
                                 &st->ord2_val) == BM_OK) {
                SparseAttributes_t asy = {.kind = SparseSymmetric,
                                          .triangle = SparseLowerTriangle};
                SparseAttributes_t aor = {.kind = SparseOrdinary};
                st->sp2_sym = (SparseMatrix_Float){
                    .structure = {.rowCount = (int)nv, .columnCount = (int)nv,
                                  .columnStarts = st->sym2_cs,
                                  .rowIndices = st->sym2_ri, .attributes = asy,
                                  .blockSize = 1},
                    .data = st->sym2_val};
                st->sp2_ord = (SparseMatrix_Float){
                    .structure = {.rowCount = (int)nv, .columnCount = (int)nv,
                                  .columnStarts = st->ord2_cs,
                                  .rowIndices = st->ord2_ri, .attributes = aor,
                                  .blockSize = 1},
                    .data = st->ord2_val};
                st->has_sp2 = 1;
                st->pre2_sym = SparseCreatePreconditioner(
                    SparsePreconditionerDiagonal, st->sp2_sym);
                st->pre2_ord = SparseCreatePreconditioner(
                    SparsePreconditionerDiagonal, st->sp2_ord);
                st->has_pre2 = 1;
            }
        }
    }

    // Build MPSGraph bundles for Curvature, SpMV, & Taubin.
    if (kind == MVS_HETERO_CURV) {
        st->has_mpsg =
            build_mpsg_curv(&st->mpsg, &st->host_topo, st->verts_rest,
                            st->cot_clamp);
    } else if (kind == MVS_HETERO_SPMV) {
        st->has_mpsg = build_mpsg_spmv(&st->mpsg, &st->host_topo, st->edge_w,
                                       st->diag, st->verts_in);
    } else if (kind == MVS_GPU_TAUBIN) {
        st->has_mpsg =
            build_mpsg_taubin(&st->mpsg, &st->host_topo, st->edge_w, st->diag,
                              st->verts_in, st->n_iters, st->taubin_lam,
                              st->taubin_mu);
    }

    // Compute 100%-element pure-double reference (with atomic ref_oom guard).
    double *ref0 = NULL, *ref1 = NULL, *ref2 = NULL, *ref3 = NULL, *ref4 = NULL;
    int ref_oom = 0;
    if (kind == MVS_HETERO_CURV) {
        ref0 = (double *)malloc((size_t)nv * sizeof(double));
        ref1 = (double *)malloc(3u * (size_t)nv * sizeof(double));
        ref2 = (double *)malloc((size_t)nv * sizeof(double));
        ref3 = (double *)malloc((size_t)nv * sizeof(double));
        ref4 = (double *)malloc(3u * (size_t)nv * sizeof(double));
        if (!ref0 || !ref1 || !ref2 || !ref3 || !ref4) {
            ref_oom = 1;
        } else {
            mvs_ref_ddg_f64(&st->host_topo, st->verts_rest, (double)st->cot_clamp,
                            NULL, NULL, ref0, ref1, ref2, ref3, ref4, &ref_oom);
        }
    } else if (kind == MVS_HETERO_SPMV) {
        ref0 = (double *)malloc(3u * (size_t)nv * sizeof(double));
        if (!ref0) {
            ref_oom = 1;
        } else {
            const bm_mesh_topo *t = &st->host_topo;
            dispatch_apply(
                MESHVS_CPU_THREADS,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                ^(size_t tid) {
                    uint32_t v0 =
                        (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                    uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                             MESHVS_CPU_THREADS);
                    for (uint32_t i = v0; i < v1; i++) {
                        double sx = 0.0, sy = 0.0, sz = 0.0;
                        for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                            double w = (double)st->edge_w[e];
                            uint32_t j = t->adj_col[e];
                            sx += w * (double)st->verts_in[3u * (size_t)j + 0u];
                            sy += w * (double)st->verts_in[3u * (size_t)j + 1u];
                            sz += w * (double)st->verts_in[3u * (size_t)j + 2u];
                        }
                        double d = (double)st->diag[i];
                        ref0[3u * (size_t)i + 0u] =
                            d * (double)st->verts_in[3u * (size_t)i + 0u] - sx;
                        ref0[3u * (size_t)i + 1u] =
                            d * (double)st->verts_in[3u * (size_t)i + 1u] - sy;
                        ref0[3u * (size_t)i + 2u] =
                            d * (double)st->verts_in[3u * (size_t)i + 2u] - sz;
                    }
                });
        }
    } else if (kind == MVS_GPU_TAUBIN) {
        ref0 = (double *)malloc(3u * (size_t)nv * sizeof(double));
        double *rtmp = (double *)malloc(3u * (size_t)nv * sizeof(double));
        if (!ref0 || !rtmp) {
            free(rtmp);
            ref_oom = 1;
        } else {
            for (size_t i = 0u; i < 3u * (size_t)nv; i++) {
                ref0[i] = (double)st->verts_in[i];
            }
            const bm_mesh_topo *t = &st->host_topo;
            for (uint32_t it = 0u; it < st->n_iters; it++) {
                const double steps[2] = {(double)st->taubin_lam,
                                         (double)st->taubin_mu};
                for (int h = 0; h < 2; h++) {
                    const double *src = (h == 0) ? ref0 : rtmp;
                    double *dst = (h == 0) ? rtmp : ref0;
                    const double s = steps[h];
                    dispatch_apply(
                        MESHVS_CPU_THREADS,
                        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                        ^(size_t tid) {
                            uint32_t v0 = (uint32_t)(((uint64_t)nv * tid) /
                                                     MESHVS_CPU_THREADS);
                            uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                                     MESHVS_CPU_THREADS);
                            for (uint32_t i = v0; i < v1; i++) {
                                double sx = 0.0, sy = 0.0, sz = 0.0;
                                for (uint32_t e = t->adj_ptr[i];
                                     e < t->adj_ptr[i + 1u]; e++) {
                                    double w = (double)st->edge_w[e];
                                    uint32_t j = t->adj_col[e];
                                    sx += w * src[3u * (size_t)j + 0u];
                                    sy += w * src[3u * (size_t)j + 1u];
                                    sz += w * src[3u * (size_t)j + 2u];
                                }
                                double inv_d = 1.0 / (double)st->diag[i];
                                size_t o = 3u * (size_t)i;
                                dst[o + 0u] = src[o + 0u] + s * (sx * inv_d - src[o + 0u]);
                                dst[o + 1u] = src[o + 1u] + s * (sy * inv_d - src[o + 1u]);
                                dst[o + 2u] = src[o + 2u] + s * (sz * inv_d - src[o + 2u]);
                            }
                        });
                }
            }
            free(rtmp);
        }
    } else if (kind == MVS_GPU_GEODESIC) {
        ref0 = (double *)calloc(nv, sizeof(double));
        double *ew64 = (double *)malloc((size_t)st->host_topo.nnz_off * sizeof(double));
        double *dg64 = (double *)malloc((size_t)nv * sizeof(double));
        double *ar64 = (double *)malloc((size_t)nv * sizeof(double));
        double *u64 = (double *)calloc(nv, sizeof(double));
        double *rhs64 = (double *)calloc(nv, sizeof(double));
        double *fg64 = (double *)calloc(3u * (size_t)st->nf, sizeof(double));
        if (!ref0 || !ew64 || !dg64 || !ar64 || !u64 || !rhs64 || !fg64) {
            ref_oom = 1;
        } else {
            for (uint32_t i = 0u; i < st->host_topo.nnz_off; i++) ew64[i] = st->edge_w[i];
            for (uint32_t i = 0u; i < nv; i++) { dg64[i] = st->diag[i]; ar64[i] = st->area[i]; }
            for (uint32_t k = 0u; k < st->n_sources; k++) rhs64[st->sources[k]] = 1.0;
            if (!mvs_ref_pcg_f64(&st->host_topo, ew64, dg64, ar64, NULL, 1u,
                                 1.0, (double)st->geo_dt, rhs64, u64, 500u,
                                 1.0e-10)) {
                ref_oom = 1;
            } else {
                const bm_mesh_topo *t = &st->host_topo;
                const uint32_t nf = st->nf;
                dispatch_apply(
                    MESHVS_CPU_THREADS,
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    ^(size_t tid) {
                        uint32_t f0 =
                            (uint32_t)(((uint64_t)nf * tid) / MESHVS_CPU_THREADS);
                        uint32_t f1 = (uint32_t)(((uint64_t)nf * (tid + 1u)) /
                                                 MESHVS_CPU_THREADS);
                        for (uint32_t f = f0; f < f1; f++) {
                            uint32_t i0 = t->faces[3u * (size_t)f + 0u];
                            uint32_t i1 = t->faces[3u * (size_t)f + 1u];
                            uint32_t i2 = t->faces[3u * (size_t)f + 2u];
                            double e01x = (double)st->verts_rest[3u * (size_t)i1 + 0u] - (double)st->verts_rest[3u * (size_t)i0 + 0u];
                            double e01y = (double)st->verts_rest[3u * (size_t)i1 + 1u] - (double)st->verts_rest[3u * (size_t)i0 + 1u];
                            double e01z = (double)st->verts_rest[3u * (size_t)i1 + 2u] - (double)st->verts_rest[3u * (size_t)i0 + 2u];
                            double e02x = (double)st->verts_rest[3u * (size_t)i2 + 0u] - (double)st->verts_rest[3u * (size_t)i0 + 0u];
                            double e02y = (double)st->verts_rest[3u * (size_t)i2 + 1u] - (double)st->verts_rest[3u * (size_t)i0 + 1u];
                            double e02z = (double)st->verts_rest[3u * (size_t)i2 + 2u] - (double)st->verts_rest[3u * (size_t)i0 + 2u];
                            double nx = e01y * e02z - e01z * e02y;
                            double ny = e01z * e02x - e01x * e02z;
                            double nz = e01x * e02y - e01y * e02x;
                            double da = sqrt(nx * nx + ny * ny + nz * nz);
                            if (da <= 1e-30) continue;
                            nx /= da; ny /= da; nz /= da;
                            double du1 = u64[i1] - u64[i0], du2 = u64[i2] - u64[i0];
                            double r1x = ny * (-e02z) - nz * (-e02y);
                            double r1y = nz * (-e02x) - nx * (-e02z);
                            double r1z = nx * (-e02y) - ny * (-e02x);
                            double r2x = ny * e01z - nz * e01y;
                            double r2y = nz * e01x - nx * e01z;
                            double r2z = nx * e01y - ny * e01x;
                            double gx = (du1 * r1x + du2 * r2x) / da;
                            double gy = (du1 * r1y + du2 * r2y) / da;
                            double gz = (du1 * r1z + du2 * r2z) / da;
                            double gn = sqrt(gx * gx + gy * gy + gz * gz);
                            if (gn > 1e-30) {
                                fg64[3u * (size_t)f + 0u] = -gx / gn;
                                fg64[3u * (size_t)f + 1u] = -gy / gn;
                                fg64[3u * (size_t)f + 2u] = -gz / gn;
                            }
                        }
                    });
                const double cc = (double)st->cot_clamp;
                dispatch_apply(
                    MESHVS_CPU_THREADS,
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    ^(size_t tid) {
                        uint32_t v0 =
                            (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                        uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                                 MESHVS_CPU_THREADS);
                        for (uint32_t i = v0; i < v1; i++) {
                            double pix = st->verts_rest[3u * (size_t)i + 0u];
                            double piy = st->verts_rest[3u * (size_t)i + 1u];
                            double piz = st->verts_rest[3u * (size_t)i + 2u];
                            double dv = 0.0;
                            for (uint32_t idx = t->vf_ptr[i]; idx < t->vf_ptr[i + 1u]; idx++) {
                                uint32_t fc = t->vf_fc[idx], f = fc >> 2, c = fc & 3u;
                                uint32_t j = t->faces[3u * (size_t)f + (c + 1u) % 3u];
                                uint32_t k = t->faces[3u * (size_t)f + (c + 2u) % 3u];
                                double e1x = (double)st->verts_rest[3u * (size_t)j + 0u] - pix;
                                double e1y = (double)st->verts_rest[3u * (size_t)j + 1u] - piy;
                                double e1z = (double)st->verts_rest[3u * (size_t)j + 2u] - piz;
                                double e2x = (double)st->verts_rest[3u * (size_t)k + 0u] - pix;
                                double e2y = (double)st->verts_rest[3u * (size_t)k + 1u] - piy;
                                double e2z = (double)st->verts_rest[3u * (size_t)k + 2u] - piz;
                                double e3x = e2x - e1x, e3y = e2y - e1y, e3z = e2z - e1z;
                                double nx = e1y * e2z - e1z * e2y;
                                double ny = e1z * e2x - e1x * e2z;
                                double nz = e1x * e2y - e1y * e2x;
                                double da = sqrt(nx * nx + ny * ny + nz * nz);
                                if (da <= 1e-30) continue;
                                double cj = -(e1x * e3x + e1y * e3y + e1z * e3z) / da;
                                double ck = (e2x * e3x + e2y * e3y + e2z * e3z) / da;
                                if (cj < -cc) cj = -cc; else if (cj > cc) cj = cc;
                                if (ck < -cc) ck = -cc; else if (ck > cc) ck = cc;
                                double xfx = fg64[3u * (size_t)f + 0u];
                                double xfy = fg64[3u * (size_t)f + 1u];
                                double xfz = fg64[3u * (size_t)f + 2u];
                                dv += 0.5 * (ck * (e1x * xfx + e1y * xfy + e1z * xfz) +
                                             cj * (e2x * xfx + e2y * xfy + e2z * xfz));
                            }
                            rhs64[i] = -dv;
                        }
                    });
                if (!mvs_ref_pcg_f64(&st->host_topo, ew64, dg64, ar64, NULL, 1u,
                                     (double)st->geo_reg, 1.0, rhs64, ref0,
                                     1000u, 1.0e-10)) {
                    ref_oom = 1;
                } else {
                    double mins = ref0[st->sources[0]];
                    for (uint32_t k = 1u; k < st->n_sources; k++) {
                        if (ref0[st->sources[k]] < mins) mins = ref0[st->sources[k]];
                    }
                    for (uint32_t i = 0u; i < nv; i++) ref0[i] -= mins;
                }
            }
        }
        free(ew64); free(dg64); free(ar64); free(u64); free(rhs64); free(fg64);
    } else if (kind == MVS_GPU_ARAP) {
        ref0 = (double *)malloc(3u * (size_t)nv * sizeof(double));
        double *ew64 = (double *)malloc((size_t)st->host_topo.nnz_off * sizeof(double));
        double *dg64 = (double *)malloc((size_t)nv * sizeof(double));
        double *rhs64 = (double *)calloc(3u * (size_t)nv, sizeof(double));
        double *rot64 = (double *)malloc(9u * (size_t)nv * sizeof(double));
        if (!ref0 || !ew64 || !dg64 || !rhs64 || !rot64) {
            ref_oom = 1;
        } else {
            for (uint32_t i = 0u; i < st->host_topo.nnz_off; i++) ew64[i] = st->edge_w[i];
            for (uint32_t i = 0u; i < nv; i++) {
                dg64[i] = st->diag[i];
                const float *src = st->fixed[i] ? st->hpos : st->verts_rest;
                ref0[3u * (size_t)i + 0u] = src[3u * (size_t)i + 0u];
                ref0[3u * (size_t)i + 1u] = src[3u * (size_t)i + 1u];
                ref0[3u * (size_t)i + 2u] = src[3u * (size_t)i + 2u];
            }
            const bm_mesh_topo *t = &st->host_topo;
            for (uint32_t it = 0u; it < st->n_iters; it++) {
                dispatch_apply(
                    MESHVS_CPU_THREADS,
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    ^(size_t tid) {
                        uint32_t v0 =
                            (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                        uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                                 MESHVS_CPU_THREADS);
                        for (uint32_t i = v0; i < v1; i++) {
                            float S[9] = {0};
                            for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                                uint32_t j = t->adj_col[e];
                                double w = ew64[e];
                                double dp[3] = {(double)st->verts_rest[3u * (size_t)i + 0u] - st->verts_rest[3u * (size_t)j + 0u],
                                                (double)st->verts_rest[3u * (size_t)i + 1u] - st->verts_rest[3u * (size_t)j + 1u],
                                                (double)st->verts_rest[3u * (size_t)i + 2u] - st->verts_rest[3u * (size_t)j + 2u]};
                                double dq[3] = {ref0[3u * (size_t)i + 0u] - ref0[3u * (size_t)j + 0u],
                                                ref0[3u * (size_t)i + 1u] - ref0[3u * (size_t)j + 1u],
                                                ref0[3u * (size_t)i + 2u] - ref0[3u * (size_t)j + 2u]};
                                for (int r = 0; r < 3; r++) {
                                    for (int c = 0; c < 3; c++) {
                                        S[r * 3 + c] += (float)(w * dp[r] * dq[c]);
                                    }
                                }
                            }
                            float Rf[9];
                            gcd_polar_svd3_f32(S, Rf);
                            for (int k = 0; k < 9; k++) rot64[9u * (size_t)i + k] = (double)Rf[k];
                        }
                    });
                dispatch_apply(
                    MESHVS_CPU_THREADS,
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    ^(size_t tid) {
                        uint32_t v0 =
                            (uint32_t)(((uint64_t)nv * tid) / MESHVS_CPU_THREADS);
                        uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) /
                                                 MESHVS_CPU_THREADS);
                        for (uint32_t i = v0; i < v1; i++) {
                            if (st->fixed[i]) {
                                rhs64[3u * (size_t)i + 0u] = 0.0;
                                rhs64[3u * (size_t)i + 1u] = 0.0;
                                rhs64[3u * (size_t)i + 2u] = 0.0;
                                continue;
                            }
                            const double *Ri = rot64 + 9u * (size_t)i;
                            double bx = 0.0, by = 0.0, bz = 0.0;
                            for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                                uint32_t j = t->adj_col[e];
                                double w = ew64[e], hw = 0.5 * w;
                                const double *Rj = rot64 + 9u * (size_t)j;
                                double dp[3] = {(double)st->verts_rest[3u * (size_t)i + 0u] - st->verts_rest[3u * (size_t)j + 0u],
                                                (double)st->verts_rest[3u * (size_t)i + 1u] - st->verts_rest[3u * (size_t)j + 1u],
                                                (double)st->verts_rest[3u * (size_t)i + 2u] - st->verts_rest[3u * (size_t)j + 2u]};
                                bx += hw * ((Ri[0] + Rj[0]) * dp[0] + (Ri[1] + Rj[1]) * dp[1] + (Ri[2] + Rj[2]) * dp[2]);
                                by += hw * ((Ri[3] + Rj[3]) * dp[0] + (Ri[4] + Rj[4]) * dp[1] + (Ri[5] + Rj[5]) * dp[2]);
                                bz += hw * ((Ri[6] + Rj[6]) * dp[0] + (Ri[7] + Rj[7]) * dp[1] + (Ri[8] + Rj[8]) * dp[2]);
                                if (st->fixed[j]) {
                                    bx += w * (double)st->hpos[3u * (size_t)j + 0u];
                                    by += w * (double)st->hpos[3u * (size_t)j + 1u];
                                    bz += w * (double)st->hpos[3u * (size_t)j + 2u];
                                }
                            }
                            rhs64[3u * (size_t)i + 0u] = bx;
                            rhs64[3u * (size_t)i + 1u] = by;
                            rhs64[3u * (size_t)i + 2u] = bz;
                        }
                    });
                if (!mvs_ref_pcg_f64(&st->host_topo, ew64, dg64, NULL, st->fixed,
                                     3u, 0.0, 1.0, rhs64, ref0, 500u, 1.0e-10)) {
                    ref_oom = 1;
                    break;
                }
            }
        }
        free(ew64); free(dg64); free(rhs64); free(rot64);
    }

    if (ref_oom) {
        free(ref0); free(ref1); free(ref2); free(ref3); free(ref4);
        snprintf(message, message_size, "out of memory computing reference");
        meshvs_release(st);
        return BM_ERR_MEMORY;
    }

    // Run OURS once (with info to capture honest measured iters) and verify 100%.
    bm_mesh_info oinfo;
    memset(&oinfo, 0, sizeof oinfo);
    bm_status os = run_ours_once(st, &oinfo);
    if (os != BM_OK) {
        free(ref0); free(ref1); free(ref2); free(ref3); free(ref4);
        snprintf(message, message_size, "ours execution failed (%d)", (int)os);
        meshvs_release(st);
        return os;
    }
    st->meas_iters = oinfo.iters > 0u ? oinfo.iters : 1u;
    st->meas_aux_iters = oinfo.aux_iters;

    float *op0 = (float *)st->b_out0.contents;
    if (request->corrupt == VS_OURS) {
        op0[0] = NAN;
    }
    if (kind == MVS_HETERO_CURV) {
        int p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0;
        double r0 = 0, a0 = 0, r1 = 0, a1 = 0, r2 = 0, a2 = 0, r3 = 0, a3 = 0,
               r4 = 0, a4 = 0;
        mvs_check_vec_strict(op0, ref0, nv, 1e-4, 1e-3, &p0, &r0, &a0);
        mvs_check_vec_strict((const float *)st->b_out1.contents, ref1, 3u * nv,
                             1e-4, 1e-3, &p1, &r1, &a1);
        mvs_check_vec_strict((const float *)st->b_out2.contents, ref2, nv, 1e-4,
                             1e-2, &p2, &r2, &a2);
        mvs_check_vec_strict((const float *)st->b_out3.contents, ref3, nv, 5e-2,
                             1.0, &p3, &r3, &a3);
        mvs_check_vec_strict((const float *)st->b_out4.contents, ref4, 3u * nv,
                             1e-4, 1e-2, &p4, &r4, &a4);
        pair->check_pass[VS_OURS] = p0 && p1 && p2 && p3 && p4;
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "A=%.1e N=%.1e H=%.1e K=%.1e L=%.1e", r0, r1, r2, r3, r4);
    } else if (kind == MVS_HETERO_SPMV || kind == MVS_GPU_TAUBIN) {
        int p = 0;
        double r = 0, a = 0;
        mvs_check_vec_strict(op0, ref0, 3u * nv, 1e-4, 1e-2, &p, &r, &a);
        pair->check_pass[VS_OURS] = p;
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "rel_l2=%.2e max_abs=%.2e", r, a);
    } else if (kind == MVS_GPU_IMPLICIT) {
        mvs_verify_implicit_f64(st, op0, &pair->check_pass[VS_OURS],
                                pair->check[VS_OURS],
                                sizeof pair->check[VS_OURS]);
    } else if (kind == MVS_GPU_GEODESIC) {
        int p = 0;
        double r = 0, a = 0;
        mvs_check_vec_strict(op0, ref0, nv, 5e-3, 5e-2, &p, &r, &a);
        pair->check_pass[VS_OURS] = p;
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "rel_l2=%.2e max_abs=%.2e", r, a);
    } else {
        int pv = 0, pr = 0;
        double rv = 0, av = 0, de = 0, oe = 0;
        mvs_check_vec_strict(op0, ref0, 3u * nv, 5e-3, 5e-2, &pv, &rv, &av);
        mvs_verify_arap_rots((const float *)st->b_out1.contents, nv, &pr, &de,
                             &oe);
        pair->check_pass[VS_OURS] = pv && pr;
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "v_rel=%.2e det=%.1e orth=%.1e", rv, de, oe);
    }

    // Enumerate, verify, and trial all base candidates; pick fastest passing.
    meshvs_cand cands[MESHVS_MAX_CANDS];
    int ncands = 0;
    cands[ncands++] = MC_GCD_10C;
    if (st->has_sp) {
        cands[ncands++] = MC_ACC_SYM;
        cands[ncands++] = MC_ACC_ORD;
    }
    if (st->has_mpsg) {
        cands[ncands++] = MC_MPSG_L1;
        cands[ncands++] = MC_MPSG_L0;
        cands[ncands++] = MC_MPSG_EX_L1;
        cands[ncands++] = MC_MPSG_EX_L0;
        cands[ncands++] = MC_MPSG_L1_EV;
        cands[ncands++] = MC_MPSG_L0_EV;
        cands[ncands++] = MC_MPSG_EX_L1_EV;
        cands[ncands++] = MC_MPSG_EX_L0_EV;
    }

    double best_shown = INFINITY;
    int best_idx = -1;
    int best_pass = 0;
    char best_chk[160] = "no passing baseline";
    size_t tpos = 0u;
    pair->trials[0] = '\0';

    for (int ci = 0; ci < ncands; ci++) {
        meshvs_cand c = cands[ci];
        bm_status cs = run_base_cand(st, c);
        int c_pass = 0;
        char c_chk[160] = "failed";
        if (cs == BM_OK) {
            const int is_mps = (c >= MC_MPSG_L1 && c <= MC_MPSG_EX_L0_EV);
            if (kind == MVS_HETERO_SPMV && !is_mps && c != MC_GCD_10C) {
                for (uint32_t i = 0u; i < nv; i++) {
                    st->base_out0[3u * (size_t)i + 0u] = st->gcd_ws.col_y[0u * (size_t)nv + i];
                    st->base_out0[3u * (size_t)i + 1u] = st->gcd_ws.col_y[1u * (size_t)nv + i];
                    st->base_out0[3u * (size_t)i + 2u] = st->gcd_ws.col_y[2u * (size_t)nv + i];
                }
            }
            float *bp0 = is_mps ? (float *)st->mpsg.out_bufs[0].contents : st->base_out0;
            if (request->corrupt == VS_BASE) {
                bp0[0] = NAN;
            }
            if (kind == MVS_HETERO_CURV) {
                const float *bp1 = is_mps ? (const float *)st->mpsg.out_bufs[1].contents : st->base_out1;
                const float *bp2 = is_mps ? (const float *)st->mpsg.out_bufs[2].contents : st->base_out2;
                const float *bp3 = is_mps ? (const float *)st->mpsg.out_bufs[3].contents : st->base_out3;
                const float *bp4 = is_mps ? (const float *)st->mpsg.out_bufs[4].contents : st->base_out4;
                int p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0;
                double r0 = 0, a0 = 0, r1 = 0, a1 = 0, r2 = 0, a2 = 0, r3 = 0, a3 = 0, r4 = 0, a4 = 0;
                mvs_check_vec_strict(bp0, ref0, nv, 1e-4, 1e-3, &p0, &r0, &a0);
                mvs_check_vec_strict(bp1, ref1, 3u * nv, 1e-4, 1e-3, &p1, &r1, &a1);
                mvs_check_vec_strict(bp2, ref2, nv, 1e-4, 1e-2, &p2, &r2, &a2);
                mvs_check_vec_strict(bp3, ref3, nv, 5e-2, 1.0, &p3, &r3, &a3);
                mvs_check_vec_strict(bp4, ref4, 3u * nv, 1e-4, 1e-2, &p4, &r4, &a4);
                c_pass = p0 && p1 && p2 && p3 && p4;
                snprintf(c_chk, sizeof c_chk, "A=%.1e N=%.1e H=%.1e K=%.1e L=%.1e", r0, r1, r2, r3, r4);
            } else if (kind == MVS_HETERO_SPMV || kind == MVS_GPU_TAUBIN) {
                double r = 0, a = 0;
                mvs_check_vec_strict(bp0, ref0, 3u * nv, 1e-4, 1e-2, &c_pass, &r, &a);
                snprintf(c_chk, sizeof c_chk, "rel_l2=%.2e max_abs=%.2e", r, a);
            } else if (kind == MVS_GPU_IMPLICIT) {
                mvs_verify_implicit_f64(st, bp0, &c_pass, c_chk, sizeof c_chk);
            } else if (kind == MVS_GPU_GEODESIC) {
                double r = 0, a = 0;
                mvs_check_vec_strict(bp0, ref0, nv, 5e-3, 5e-2, &c_pass, &r, &a);
                snprintf(c_chk, sizeof c_chk, "rel_l2=%.2e max_abs=%.2e", r, a);
            } else {
                int pv = 0, pr = 0;
                double rv = 0, av = 0, de = 0, oe = 0;
                mvs_check_vec_strict(bp0, ref0, 3u * nv, 5e-3, 5e-2, &pv, &rv, &av);
                mvs_verify_arap_rots(st->base_out1, nv, &pr, &de, &oe);
                c_pass = pv && pr;
                snprintf(c_chk, sizeof c_chk, "v_rel=%.2e det=%.1e orth=%.1e", rv, de, oe);
            }
        }

        double med_ns = INFINITY;
        if (cs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
            uint64_t w0 = bm_cpu_now_ns();
            int wr = 0;
            while (wr < 1 || (bm_cpu_now_ns() - w0 < MESHVS_TRIAL_WARM_NS && wr < 3)) {
                if (run_base_cand(st, c) != BM_OK) break;
                wr++;
            }
            double samples[MESHVS_TRIAL_SAMPLES];
            int ok_s = 1;
            for (int r = 0; r < MESHVS_TRIAL_SAMPLES; r++) {
                uint64_t t0 = bm_cpu_now_ns();
                if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                uint64_t t1 = bm_cpu_now_ns();
                samples[r] = (double)(t1 - t0);
            }
            if (ok_s) {
                qsort(samples, MESHVS_TRIAL_SAMPLES, sizeof(double), mvs_cmp_double);
                med_ns = samples[MESHVS_TRIAL_SAMPLES / 2];
            }
        }

        const char *cname = mvs_cand_name(kind, c);
        if (tpos + 24u < sizeof pair->trials) {
            int nw = snprintf(pair->trials + tpos, sizeof pair->trials - tpos,
                              "%s%s=%.4g", tpos > 0u ? " " : "", cname,
                              isfinite(med_ns) ? med_ns : INFINITY);
            if (nw > 0) tpos += (size_t)nw;
        }
        double sh = isfinite(med_ns) ? mvs_shown_4g(med_ns) : INFINITY;
        if (sh < best_shown || best_idx < 0) {
            best_shown = sh;
            best_idx = ci;
            best_pass = c_pass;
            snprintf(best_chk, sizeof best_chk, "%s", c_chk);
        }
    }

    free(ref0); free(ref1); free(ref2); free(ref3); free(ref4);

    if (best_idx < 0) {
        snprintf(message, message_size, "no baseline candidate succeeded");
        meshvs_release(st);
        return BM_ERR_UNSUPPORTED;
    }
    st->base_cand = cands[best_idx];
    snprintf(pair->base_call, sizeof pair->base_call, "%s",
             mvs_cand_name(kind, st->base_cand));
    pair->check_pass[VS_BASE] = best_pass;
    snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

    // Honest ideal bytes and FLOPs using exact measured iteration counts.
    const double dnv = (double)nv;
    const double dnnz = (double)st->host_topo.nnz_off;
    const double dnf = (double)st->nf;
    if (kind == MVS_HETERO_CURV) {
        // Read verts + adj_ptr/col + write area, normals, H, K, lap
        pair->bytes = dnv * 52.0 + dnnz * 4.0;
        pair->flops = dnnz * 48.0 + dnv * 24.0;
    } else if (kind == MVS_HETERO_SPMV) {
        // Read adj_ptr/col, edge_w, diag, x[3], write y[3]
        pair->bytes = dnv * 32.0 + dnnz * 8.0;
        pair->flops = dnnz * 6.0 + dnv * 6.0;
    } else if (kind == MVS_GPU_TAUBIN) {
        const double passes = 2.0 * (double)st->n_iters;
        pair->bytes = (dnv * 32.0 + dnnz * 8.0) * passes;
        pair->flops = (dnnz * 6.0 + dnv * 12.0) * passes;
    } else if (kind == MVS_GPU_IMPLICIT) {
        const double iters = (double)(st->meas_iters > 0u ? st->meas_iters : 1u);
        pair->bytes = (dnv * 80.0 + dnnz * 8.0) * iters;
        pair->flops = (dnnz * 6.0 + dnv * 24.0) * iters;
    } else if (kind == MVS_GPU_GEODESIC) {
        const double h_it = (double)(st->meas_aux_iters > 0u ? st->meas_aux_iters : 1u);
        const double p_it = (double)(st->meas_iters > 0u ? st->meas_iters : 1u);
        pair->bytes = (dnv * 36.0 + dnnz * 8.0) * (h_it + p_it) + dnf * 36.0;
        pair->flops = (dnnz * 2.0 + dnv * 12.0) * (h_it + p_it) + dnf * 40.0;
    } else {
        const double out_it = (double)st->n_iters;
        const double pcg_tot =
            (double)(st->meas_aux_iters > 0u ? st->meas_aux_iters : st->n_iters);
        pair->bytes = (dnv * 112.0 + dnnz * 8.0) * out_it +
                      (dnv * 76.0 + dnnz * 8.0) * pcg_tot;
        pair->flops = (dnnz * 32.0 + dnv * 450.0) * out_it +
                      (dnnz * 6.0 + dnv * 24.0) * pcg_tot;
    }
    pair->calls = 1u;
    pair->state = st;
    pair->sample = meshvs_sample;
    pair->release = meshvs_release;
    return BM_OK;
}
