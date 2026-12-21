// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/cad.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define CVS_PARTS 10u
#define CVS_TRIAL_SAMPLES 3
#define CVS_TRIAL_WARM_NS 8000000ull
#define CVS_SPIN_TIMEOUT_NS 60000000000ull
#define CVS_SETTLE_CALLS 6

typedef enum cvs_case {
    CVS_CURVE = 0,
    CVS_SURF = 1,
    CVS_TESS = 2,
    CVS_CLOSEST = 3,
    CVS_RAY = 4,
    CVS_CSG = 5,
} cvs_case;

typedef enum cvs_cand {
    CC_GCD10 = 0,
    CC_VFORCE_GCD10 = 1,
    CC_MPSG_EX_L1 = 2,
    CC_MPSG_EX_L1_EV = 3,
    CC_MPSG_EX_L0 = 4,
    CC_MPSG_EX_L0_EV = 5,
    CC_MPSG_L1 = 6,
    CC_MPSG_L1_EV = 7,
    CC_MPSG_L0 = 8,
    CC_MPSG_L0_EV = 9,
} cvs_cand;

static id<MTLDevice> g_cvs_dev;
static id<MTLCommandQueue> g_cvs_queue;
static id<MTLSharedEvent> g_cvs_ev;
static uint64_t g_cvs_sig;

static bm_status open_cvs_metal(char *message, size_t message_size)
{
    if (g_cvs_dev != nil) return BM_OK;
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
    g_cvs_dev = dev;
    g_cvs_queue = q;
    g_cvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_cvs_shared(uint64_t bytes)
{
    return [g_cvs_dev newBufferWithLength:(NSUInteger)(bytes > 0u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_cvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_cvs_sig;
        [cb encodeSignalEvent:g_cvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_cvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > CVS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

static int cvs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double cvs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), cvs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double cvs_shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static uint64_t cvs_rng(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ull;
}

static double cvs_u01(uint64_t *s)
{
    return (double)(cvs_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

static float cvs_sym(uint64_t *s) { return (float)(2.0 * cvs_u01(s) - 1.0); }

static void cvs_clamped_knots(uint32_t n_ctrl, uint32_t p, float *kn)
{
    const uint32_t n_int = n_ctrl - p;
    for (uint32_t i = 0u; i <= p; i++) kn[i] = 0.0f;
    for (uint32_t i = 1u; i < n_int; i++) {
        kn[p + i] = (float)i / (float)n_int;
    }
    for (uint32_t i = 0u; i <= p; i++) kn[n_ctrl + i] = 1.0f;
}

// ---------------------------------------------------------------------------
// Independent baseline CAD math (strict float32 for GCD baselines + pure double
// for checkers)
// ---------------------------------------------------------------------------

typedef struct bv3 {
    float x, y, z;
} bv3;

static inline bv3 b3(float x, float y, float z) { return (bv3){x, y, z}; }
static inline bv3 bsub(bv3 a, bv3 b) { return b3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline bv3 bsc(bv3 a, float s) { return b3(a.x * s, a.y * s, a.z * s); }
static inline float bdot(bv3 a, bv3 b)
{
    return fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x));
}
static inline bv3 bcross(bv3 a, bv3 b)
{
    return b3(fmaf(a.y, b.z, -(a.z * b.y)), fmaf(a.z, b.x, -(a.x * b.z)),
              fmaf(a.x, b.y, -(a.y * b.x)));
}
static inline float blen(bv3 a) { return sqrtf(bdot(a, a)); }
static inline float bclamp(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline uint32_t b_find_span(uint32_t nc, uint32_t p, float u,
                                   const float *U)
{
    if (u >= U[nc]) {
        uint32_t s = nc - 1u;
        while (s > p && U[s] >= U[nc]) s--;
        return s;
    }
    if (u <= U[p]) {
        uint32_t s = p;
        while (s + 1u < nc && U[s + 1u] <= U[p]) s++;
        return s;
    }
    uint32_t lo = p, hi = nc, mid = (lo + hi) >> 1;
    while (u < U[mid] || u >= U[mid + 1u]) {
        if (u < U[mid]) hi = mid;
        else lo = mid;
        mid = (lo + hi) >> 1;
    }
    return mid;
}

static inline void b_basis_ders(uint32_t sp, float u, uint32_t p, uint32_t md,
                                const float *U, float ders[4][8])
{
    float ndu[8][8], left[8], right[8];
    ndu[0][0] = 1.0f;
    for (uint32_t j = 1u; j <= p; j++) {
        left[j] = u - U[sp + 1u - j];
        right[j] = U[sp + j] - u;
        float saved = 0.0f;
        for (uint32_t r = 0u; r < j; r++) {
            ndu[j][r] = right[r + 1u] + left[j - r];
            const float temp = ndu[r][j - 1u] / ndu[j][r];
            ndu[r][j] = fmaf(right[r + 1u], temp, saved);
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }
    for (uint32_t j = 0u; j <= p; j++) ders[0][j] = ndu[j][p];
    const uint32_t nd = md < p ? md : p;
    for (uint32_t k = 1u; k <= md; k++)
        for (uint32_t j = 0u; j <= p; j++) ders[k][j] = 0.0f;
    if (nd == 0u) return;
    float a[2][4];
    for (uint32_t r = 0u; r <= p; r++) {
        uint32_t s1 = 0u, s2 = 1u;
        a[0][0] = 1.0f;
        for (uint32_t k = 1u; k <= nd; k++) {
            float d = 0.0f;
            const int rk = (int)r - (int)k;
            const int pk = (int)p - (int)k;
            if ((int)r >= (int)k) {
                a[s2][0] = a[s1][0] / ndu[pk + 1][rk];
                d = a[s2][0] * ndu[rk][pk];
            }
            const int j1 = (rk >= -1) ? 1 : -rk;
            const int j2 = ((int)r - 1 <= pk) ? (int)k - 1 : (int)p - (int)r;
            for (int j = j1; j <= j2; j++) {
                a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j];
                d = fmaf(a[s2][j], ndu[rk + j][pk], d);
            }
            if ((int)r <= pk) {
                a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
                d = fmaf(a[s2][k], ndu[r][pk], d);
            }
            ders[k][r] = d;
            const uint32_t t = s1;
            s1 = s2;
            s2 = t;
        }
    }
    float fac = (float)p;
    for (uint32_t k = 1u; k <= nd; k++) {
        for (uint32_t j = 0u; j <= p; j++) ders[k][j] *= fac;
        fac *= (float)(p - k);
    }
}

static inline void b_eval_surf(uint32_t nuc, uint32_t nvc, uint32_t pu,
                               uint32_t pv, const float *cp, const float *ku,
                               const float *kv, float u, float v, uint32_t md,
                               bv3 *pos, bv3 *du, bv3 *dv, bv3 *duu, bv3 *duv,
                               bv3 *dvv, bv3 *nrm, bm_cad_surf_ff *ff,
                               float *curv)
{
    const uint32_t su = b_find_span(nuc, pu, u, ku);
    const uint32_t sv = b_find_span(nvc, pv, v, kv);
    float bu[4][8], bv_d[4][8];
    b_basis_ders(su, u, pu, md, ku, bu);
    b_basis_ders(sv, v, pv, md, kv, bv_d);
    float H[3][3][4];
    memset(H, 0, sizeof H);
    for (uint32_t i = 0u; i <= pu; i++) {
        float tv[3][4];
        memset(tv, 0, sizeof tv);
        const float *row = cp + (size_t)((su - pu + i) * nvc + (sv - pv)) * 4u;
        for (uint32_t j = 0u; j <= pv; j++) {
            const float *q = row + (size_t)j * 4u;
            const float w = q[3];
            const float hx = q[0] * w, hy = q[1] * w, hz = q[2] * w;
            for (uint32_t l = 0u; l <= md; l++) {
                const float b = bv_d[l][j];
                tv[l][0] = fmaf(b, hx, tv[l][0]);
                tv[l][1] = fmaf(b, hy, tv[l][1]);
                tv[l][2] = fmaf(b, hz, tv[l][2]);
                tv[l][3] = fmaf(b, w, tv[l][3]);
            }
        }
        for (uint32_t k = 0u; k <= md; k++) {
            const float b = bu[k][i];
            for (uint32_t l = 0u; k + l <= md; l++) {
                for (int c = 0; c < 4; c++) {
                    H[k][l][c] = fmaf(b, tv[l][c], H[k][l][c]);
                }
            }
        }
    }
    const float w00 = H[0][0][3];
    const bv3 S = b3(H[0][0][0] / w00, H[0][0][1] / w00, H[0][0][2] / w00);
    *pos = S;
    if (md < 1u) return;
    const float w10 = H[1][0][3], w01 = H[0][1][3];
    const bv3 Su = b3(fmaf(-w10, S.x, H[1][0][0]) / w00,
                      fmaf(-w10, S.y, H[1][0][1]) / w00,
                      fmaf(-w10, S.z, H[1][0][2]) / w00);
    const bv3 Sv = b3(fmaf(-w01, S.x, H[0][1][0]) / w00,
                      fmaf(-w01, S.y, H[0][1][1]) / w00,
                      fmaf(-w01, S.z, H[0][1][2]) / w00);
    if (du) *du = Su;
    if (dv) *dv = Sv;
    const bv3 cr = bcross(Su, Sv);
    const float nl = blen(cr);
    const bv3 nh = nl > 0.0f ? b3(cr.x / nl, cr.y / nl, cr.z / nl) : b3(0, 0, 0);
    if (nrm) *nrm = nh;
    if (md < 2u) return;
    const float w20 = H[2][0][3], w11 = H[1][1][3], w02 = H[0][2][3];
    const bv3 Suu =
        b3(fmaf(-w20, S.x, fmaf(-2.0f * w10, Su.x, H[2][0][0])) / w00,
           fmaf(-w20, S.y, fmaf(-2.0f * w10, Su.y, H[2][0][1])) / w00,
           fmaf(-w20, S.z, fmaf(-2.0f * w10, Su.z, H[2][0][2])) / w00);
    const bv3 Suv =
        b3(fmaf(-w11, S.x, fmaf(-w01, Su.x, fmaf(-w10, Sv.x, H[1][1][0]))) / w00,
           fmaf(-w11, S.y, fmaf(-w01, Su.y, fmaf(-w10, Sv.y, H[1][1][1]))) / w00,
           fmaf(-w11, S.z, fmaf(-w01, Su.z, fmaf(-w10, Sv.z, H[1][1][2]))) / w00);
    const bv3 Svv =
        b3(fmaf(-w02, S.x, fmaf(-2.0f * w01, Sv.x, H[0][2][0])) / w00,
           fmaf(-w02, S.y, fmaf(-2.0f * w01, Sv.y, H[0][2][1])) / w00,
           fmaf(-w02, S.z, fmaf(-2.0f * w01, Sv.z, H[0][2][2])) / w00);
    if (duu) *duu = Suu;
    if (duv) *duv = Suv;
    if (dvv) *dvv = Svv;
    if (!ff && !curv) return;
    const float E = bdot(Su, Su), F = bdot(Su, Sv), G = bdot(Sv, Sv);
    const float L = bdot(Suu, nh), M = bdot(Suv, nh), N = bdot(Svv, nh);
    if (ff) {
        ff->E = E; ff->F = F; ff->G = G;
        ff->L = L; ff->M = M; ff->N = N;
        ff->pad0 = 0.0f; ff->pad1 = 0.0f;
    }
    if (curv) {
        const float det1 = nl * nl;
        float K = 0.0f, Hc = 0.0f, k1 = 0.0f, k2 = 0.0f;
        if (det1 > 0.0f) {
            K = fmaf(L, N, -(M * M)) / det1;
            Hc = fmaf(G, L, fmaf(-2.0f * F, M, E * N)) / (2.0f * det1);
            const float gl_fm = fmaf(G, L, -(F * M));
            const float en_fm = fmaf(E, N, -(F * M));
            const float hd = (gl_fm - en_fm) / (2.0f * det1);
            const float b0 = fmaf(G, M, -(F * N)) / det1;
            const float c0 = fmaf(E, M, -(F * L)) / det1;
            const float rd = sqrtf(fmaxf(0.0f, fmaf(hd, hd, b0 * c0)));
            k1 = Hc + rd;
            k2 = Hc - rd;
        }
        curv[0] = K; curv[1] = Hc; curv[2] = k1; curv[3] = k2;
    }
}

// ---------------------------------------------------------------------------
// Clean-room face-consistent 256-case Marching Cubes table (generated once for
// the GCD MC baseline so it matches the exact watertight topology)
// ---------------------------------------------------------------------------

static uint8_t g_bmc_cnt[256];
static uint8_t g_bmc_tbl[256][15];

static void bmc_init_tables(void)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        static const uint8_t ev[12][2] = {
            {0,1},{2,3},{4,5},{6,7},
            {0,2},{1,3},{4,6},{5,7},
            {0,4},{1,5},{2,6},{3,7}
        };
        static const uint8_t fe[6][4] = {
            {0,5,1,4}, {2,6,3,7}, {0,9,2,8},
            {1,10,3,11}, {4,10,6,8}, {5,9,7,11}
        };
        static const uint8_t fv[6][4] = {
            {0,2,3,1}, {4,5,7,6}, {0,1,5,4},
            {2,6,7,3}, {0,4,6,2}, {1,3,7,5}
        };
        static const uint8_t f_ec[6][4] = {
            {4,1,5,0}, {2,7,3,6}, {0,9,2,8},
            {10,3,11,1}, {8,6,10,4}, {5,11,7,9}
        };
        for (int m = 0; m < 256; m++) {
            uint8_t nxt[12];
            for (int e = 0; e < 12; e++) nxt[e] = 255u;
            for (int f = 0; f < 6; f++) {
                const int bits[4] = {
                    (m >> fv[f][0]) & 1, (m >> fv[f][1]) & 1,
                    (m >> fv[f][2]) & 1, (m >> fv[f][3]) & 1
                };
                uint8_t e_in[2], e_out[2];
                int nin = 0, nout = 0;
                for (int k = 0; k < 4; k++) {
                    const int a = bits[k], b = bits[(k + 1) & 3];
                    if (a == 0 && b == 1) e_in[nin++] = f_ec[f][k];
                    else if (a == 1 && b == 0) e_out[nout++] = f_ec[f][k];
                }
                if (nin == 1 && nout == 1) {
                    nxt[e_out[0]] = e_in[0];
                } else if (nin == 2 && nout == 2) {
                    if (bits[0] == 1) {
                        nxt[e_out[0]] = e_in[1];
                        nxt[e_out[1]] = e_in[0];
                    } else {
                        nxt[e_out[0]] = e_in[0];
                        nxt[e_out[1]] = e_in[1];
                    }
                }
            }
            uint8_t vis[12] = {0};
            uint8_t nt = 0u;
            for (int e = 0; e < 12; e++) {
                if (nxt[e] == 255u || vis[e]) continue;
                uint8_t loop[12];
                int len = 0;
                uint8_t cur = (uint8_t)e;
                while (cur != 255u && !vis[cur] && len < 12) {
                    vis[cur] = 1u;
                    loop[len++] = cur;
                    cur = nxt[cur];
                }
                for (int k = 1; k + 1 < len && nt < 5u; k++) {
                    g_bmc_tbl[m][nt * 3u + 0u] = loop[0];
                    g_bmc_tbl[m][nt * 3u + 1u] = loop[k + 1];
                    g_bmc_tbl[m][nt * 3u + 2u] = loop[k];
                    nt++;
                }
            }
            g_bmc_cnt[m] = nt;
        }
        (void)ev;
        (void)fe;
    });
}


// ---------------------------------------------------------------------------
// Independent CSG evaluation for baseline + checker
// ---------------------------------------------------------------------------

static inline float b_csg_smin(float a, float b, float k)
{
    const float h = fmaxf(k - fabsf(a - b), 0.0f) / k;
    return fminf(a, b) - h * h * k * 0.25f;
}

static inline float b_eval_csg(uint32_t n_ops, const bm_cad_csg_op *ops,
                               float px, float py, float pz)
{
    float vstack[32];
    float pstack[8][3];
    float sstack[8];
    int sp = 0, xp = 0;
    for (uint32_t i = 0u; i < n_ops; i++) {
        const uint32_t code = ops[i].opcode;
        const float *a = ops[i].params;
        if (code == BM_CAD_CSG_SPHERE) {
            const float dx = px - a[4], dy = py - a[5], dz = pz - a[6];
            vstack[sp++] = sqrtf(fmaf(dz, dz, fmaf(dy, dy, dx * dx))) - a[0];
        } else if (code == BM_CAD_CSG_ROUNDED_BOX) {
            const float dx = fabsf(px - a[4]) - a[0];
            const float dy = fabsf(py - a[5]) - a[1];
            const float dz = fabsf(pz - a[6]) - a[2];
            const float mx = fmaxf(dx, 0.0f), my = fmaxf(dy, 0.0f), mz = fmaxf(dz, 0.0f);
            vstack[sp++] = sqrtf(fmaf(mz, mz, fmaf(my, my, mx * mx))) +
                           fminf(fmaxf(dx, fmaxf(dy, dz)), 0.0f) - a[3];
        } else if (code == BM_CAD_CSG_CYLINDER) {
            const float qx = px - a[4], qy = py - a[5], qz = pz - a[6];
            const float dr = sqrtf(fmaf(qy, qy, qx * qx)) - a[0];
            const float dh = fabsf(qz) - a[1];
            const float m0 = fmaxf(dr, 0.0f), m1 = fmaxf(dh, 0.0f);
            vstack[sp++] = sqrtf(fmaf(m1, m1, m0 * m0)) + fminf(fmaxf(dr, dh), 0.0f);
        } else if (code == BM_CAD_CSG_DIFF) {
            const float b = vstack[--sp];
            vstack[sp - 1] = fmaxf(vstack[sp - 1], -b);
        } else if (code == BM_CAD_CSG_SMOOTH_UNION) {
            const float b = vstack[--sp];
            vstack[sp - 1] = b_csg_smin(vstack[sp - 1], b, a[0]);
        } else if (code == BM_CAD_CSG_PUSH_XFORM) {
            pstack[xp][0] = px; pstack[xp][1] = py; pstack[xp][2] = pz;
            sstack[xp] = a[12] > 0.0f ? a[12] : 1.0f;
            xp++;
            const float nx = fmaf(a[0], px, fmaf(a[1], py, fmaf(a[2], pz, a[3])));
            const float ny = fmaf(a[4], px, fmaf(a[5], py, fmaf(a[6], pz, a[7])));
            const float nz = fmaf(a[8], px, fmaf(a[9], py, fmaf(a[10], pz, a[11])));
            px = nx; py = ny; pz = nz;
        } else if (code == BM_CAD_CSG_POP_XFORM) {
            xp--;
            px = pstack[xp][0]; py = pstack[xp][1]; pz = pstack[xp][2];
            vstack[sp - 1] *= sstack[xp];
        }
    }
    return vstack[0];
}

// ---------------------------------------------------------------------------
// State struct & clean OOM teardown
// ---------------------------------------------------------------------------

typedef struct b_aabb {
    float bmin[3], pad0, bmax[3], pad1;
} b_aabb;

typedef struct b_seed {
    float x, y, z, u, v, pad;
} b_seed;

typedef struct b_subbox {
    float bmin[3], u_mid, bmax[3], v_mid;
} b_subbox;

typedef struct b_bvh_node {
    float lmin[3]; uint32_t left;
    float lmax[3]; uint32_t lcount;
    float rmin[3]; uint32_t right;
    float rmax[3]; uint32_t rcount;
} b_bvh_node;

typedef struct cad_vs_state {
    cvs_case kind;
    cvs_cand base_cand;
    bm_gpu_cad *ctx;
    dispatch_queue_t gcd_q;

    // Descriptors
    bm_cad_curve_desc curve_d;
    bm_cad_surf_desc surf_d;
    bm_cad_tess_desc tess_d;
    bm_cad_closest_desc cp_d;
    bm_cad_ray_desc ray_d;
    bm_cad_csg_desc csg_d;

    // Shared Metal buffers for ours (and shared inputs)
    id<MTLBuffer> ctrl_buf, ku_buf, kv_buf, u_buf, uv_buf, q_buf, rays_buf, ops_buf;
    id<MTLBuffer> o_pos, o_d1, o_d2, o_tan, o_kap, o_tau;
    id<MTLBuffer> o_nrm, o_ff, o_curv;
    id<MTLBuffer> o_verts, o_uvs, o_idx, o_pdivs, o_cnt;
    id<MTLBuffer> o_uv, o_pout, o_iters, o_hits, o_sdf;

    // Base own copies & outputs
    float *b_ctrl, *b_ku, *b_kv, *b_u, *b_uv_in, *b_q;
    bm_cad_ray *b_rays;
    bm_cad_csg_op *b_ops;
    float *b_pos, *b_d1, *b_d2, *b_tan, *b_kap, *b_tau;
    float *b_nrm, *b_curv, *b_verts, *b_uvs, *b_uv_out;
    bm_cad_surf_ff *b_ff;
    uint32_t *b_idx, *b_pdivs, *b_cnt, *b_pout, *b_iters;
    bm_cad_ray_hit *b_hits;

    // Zero-malloc preallocated baseline scratch
    float *vf_scratch; // for vForce Case 1
    uint32_t *tess_nu, *tess_nv, *tess_voff, *tess_toff;
    b_aabb *cp_aabbs;
    b_seed *cp_seeds;
    b_aabb *ray_pboxes;
    b_subbox *ray_sboxes;
    uint32_t *ray_order;
    b_bvh_node *ray_nodes;
    uint32_t *mc_cell_meta, *mc_blk_v, *mc_blk_t, *mc_blk_voff, *mc_blk_toff;
    id<MTLBuffer> b_sdf_buf;

    // MPSGraph handles (Case 2 surface & Case 6 CSG SDF)
    MPSGraph *mpsg_l1, *mpsg_l0;
    MPSGraphExecutable *mpsg_ex_l1, *mpsg_ex_l0;
    MPSGraphTensor *mt_in0, *mt_in1, *mt_in2;
    NSArray<MPSGraphTensor *> *mt_outs_l1, *mt_outs_l0;
    MPSGraphTensor *mt_in0_l0, *mt_in1_l0, *mt_in2_l0;
    MPSGraphDevice *mpsg_dev;
    id<MTLBuffer> m_ctrl_buf, m_uv_buf, m_x1d, m_y1d, m_z1d;
    id<MTLBuffer> m_out0, m_out1, m_out2, m_out3;
    MPSGraphTensorData *mtd_in0, *mtd_in1, *mtd_in2;
    MPSGraphTensorData *mtd_out0, *mtd_out1, *mtd_out2, *mtd_out3;
} cad_vs_state;

static void cad_vs_release(void *vp)
{
    if (vp == NULL) return;
    cad_vs_state *st = (cad_vs_state *)vp;
    if (st->ctx != NULL) bm_gpu_cad_free(st->ctx);
    free(st->b_ctrl); free(st->b_ku); free(st->b_kv); free(st->b_u);
    free(st->b_uv_in); free(st->b_q); free(st->b_rays); free(st->b_ops);
    free(st->b_pos); free(st->b_d1); free(st->b_d2); free(st->b_tan);
    free(st->b_kap); free(st->b_tau); free(st->b_nrm); free(st->b_curv);
    free(st->b_verts); free(st->b_uvs); free(st->b_uv_out); free(st->b_ff);
    free(st->b_idx); free(st->b_pdivs); free(st->b_cnt); free(st->b_pout);
    free(st->b_iters); free(st->b_hits);
    free(st->vf_scratch);
    free(st->tess_nu); free(st->tess_nv); free(st->tess_voff); free(st->tess_toff);
    free(st->cp_aabbs); free(st->cp_seeds);
    free(st->ray_pboxes); free(st->ray_sboxes); free(st->ray_order); free(st->ray_nodes);
    free(st->mc_cell_meta); free(st->mc_blk_v); free(st->mc_blk_t);
    free(st->mc_blk_voff); free(st->mc_blk_toff);
    // Clear ARC pointers explicitly before freeing C struct
    st->ctrl_buf = nil; st->ku_buf = nil; st->kv_buf = nil; st->u_buf = nil;
    st->uv_buf = nil; st->q_buf = nil; st->rays_buf = nil; st->ops_buf = nil;
    st->o_pos = nil; st->o_d1 = nil; st->o_d2 = nil; st->o_tan = nil;
    st->o_kap = nil; st->o_tau = nil; st->o_nrm = nil; st->o_ff = nil;
    st->o_curv = nil; st->o_verts = nil; st->o_uvs = nil; st->o_idx = nil;
    st->o_pdivs = nil; st->o_cnt = nil; st->o_uv = nil; st->o_pout = nil;
    st->o_iters = nil; st->o_hits = nil; st->o_sdf = nil;
    st->b_sdf_buf = nil;
    st->mpsg_l1 = nil; st->mpsg_l0 = nil;
    st->mpsg_ex_l1 = nil; st->mpsg_ex_l0 = nil;
    st->mt_in0 = nil; st->mt_in1 = nil; st->mt_in2 = nil;
    st->mt_outs_l1 = nil; st->mt_outs_l0 = nil;
    st->mt_in0_l0 = nil; st->mt_in1_l0 = nil; st->mt_in2_l0 = nil;
    st->mpsg_dev = nil;
    st->m_ctrl_buf = nil; st->m_uv_buf = nil;
    st->m_x1d = nil; st->m_y1d = nil; st->m_z1d = nil;
    st->m_out0 = nil; st->m_out1 = nil; st->m_out2 = nil; st->m_out3 = nil;
    st->mtd_in0 = nil; st->mtd_in1 = nil; st->mtd_in2 = nil;
    st->mtd_out0 = nil; st->mtd_out1 = nil; st->mtd_out2 = nil; st->mtd_out3 = nil;
    st->gcd_q = nil;
    free(st);
}

// ---------------------------------------------------------------------------
// Case 1 Baselines: Zero-malloc 10-core GCD & Accelerate vForce + GCD
// ---------------------------------------------------------------------------

static void base_curve_gcd(cad_vs_state *st, int use_vforce)
{
    const uint32_t ne = st->curve_d.n_eval;
    const uint32_t nc = st->curve_d.n_ctrl;
    const uint32_t p = st->curve_d.degree;
    const uint32_t ncurv = st->curve_d.n_curves;
    const uint32_t per = ne / ncurv;
    const float *ctrl = st->b_ctrl;
    const float *kn = st->b_ku;
    const float *u_arr = st->b_u;
    float *pos = st->b_pos, *d1 = st->b_d1, *d2 = st->b_d2;
    float *tanv = st->b_tan, *kap = st->b_kap, *tau = st->b_tau;
    float *vf = st->vf_scratch; // 10 workers * 256 * 4 floats

    dispatch_apply(CVS_PARTS, st->gcd_q, ^(size_t w) {
        const uint32_t lo = (uint32_t)((uint64_t)ne * w / CVS_PARTS);
        const uint32_t hi = (uint32_t)((uint64_t)ne * (w + 1u) / CVS_PARTS);
        if (!use_vforce) {
            for (uint32_t k = lo; k < hi; k++) {
                const uint32_t cid = k / per;
                const float *cp = ctrl + (size_t)cid * nc * 4u;
                const float u = u_arr[k];
                const uint32_t sp = b_find_span(nc, p, u, kn);
                float ders[4][8];
                b_basis_ders(sp, u, p, 3u, kn, ders);
                float A[4][4] = {{0}};
                for (uint32_t j = 0u; j <= p; j++) {
                    const float *q = cp + (size_t)(sp - p + j) * 4u;
                    const float ww = q[3];
                    const float hx = q[0] * ww, hy = q[1] * ww, hz = q[2] * ww;
                    for (uint32_t d = 0u; d < 4u; d++) {
                        const float b = ders[d][j];
                        A[d][0] = fmaf(b, hx, A[d][0]);
                        A[d][1] = fmaf(b, hy, A[d][1]);
                        A[d][2] = fmaf(b, hz, A[d][2]);
                        A[d][3] = fmaf(b, ww, A[d][3]);
                    }
                }
                const float w0 = A[0][3], w1 = A[1][3], w2 = A[2][3], w3 = A[3][3];
                const bv3 C0 = b3(A[0][0] / w0, A[0][1] / w0, A[0][2] / w0);
                const bv3 C1 = b3(fmaf(-w1, C0.x, A[1][0]) / w0,
                                  fmaf(-w1, C0.y, A[1][1]) / w0,
                                  fmaf(-w1, C0.z, A[1][2]) / w0);
                const bv3 C2 = b3(fmaf(-w2, C0.x, fmaf(-2.0f * w1, C1.x, A[2][0])) / w0,
                                  fmaf(-w2, C0.y, fmaf(-2.0f * w1, C1.y, A[2][1])) / w0,
                                  fmaf(-w2, C0.z, fmaf(-2.0f * w1, C1.z, A[2][2])) / w0);
                const bv3 C3 = b3(
                    fmaf(-w3, C0.x, fmaf(-3.0f * w2, C1.x, fmaf(-3.0f * w1, C2.x, A[3][0]))) / w0,
                    fmaf(-w3, C0.y, fmaf(-3.0f * w2, C1.y, fmaf(-3.0f * w1, C2.y, A[3][1]))) / w0,
                    fmaf(-w3, C0.z, fmaf(-3.0f * w2, C1.z, fmaf(-3.0f * w1, C2.z, A[3][2]))) / w0);
                const float sp1 = blen(C1);
                const bv3 cr = bcross(C1, C2);
                const float cl = blen(cr);
                float *po = pos + (size_t)k * 4u;
                po[0] = C0.x; po[1] = C0.y; po[2] = C0.z; po[3] = 0.0f;
                float *o1 = d1 + (size_t)k * 4u;
                o1[0] = C1.x; o1[1] = C1.y; o1[2] = C1.z; o1[3] = 0.0f;
                float *o2 = d2 + (size_t)k * 4u;
                o2[0] = C2.x; o2[1] = C2.y; o2[2] = C2.z; o2[3] = 0.0f;
                float *ot = tanv + (size_t)k * 4u;
                if (sp1 > 0.0f) {
                    ot[0] = C1.x / sp1; ot[1] = C1.y / sp1; ot[2] = C1.z / sp1;
                    kap[k] = cl / (sp1 * sp1 * sp1);
                } else {
                    ot[0] = ot[1] = ot[2] = 0.0f;
                    kap[k] = 0.0f;
                }
                ot[3] = 0.0f;
                tau[k] = cl > 0.0f ? (bdot(cr, C3) / (cl * cl)) : 0.0f;
            }
        } else {
            // Chunked Accelerate vForce vvrsqrtf + vvsqrtf batch curvature/tangent
            float *buf_sp2 = vf + w * 1024u;
            float *buf_rs = buf_sp2 + 256u;
            float *buf_cl2 = buf_sp2 + 512u;
            float *buf_cl = buf_sp2 + 768u;
            for (uint32_t b0 = lo; b0 < hi; b0 += 256u) {
                const uint32_t bn = (hi - b0 < 256u) ? (hi - b0) : 256u;
                for (uint32_t i = 0u; i < bn; i++) {
                    const uint32_t k = b0 + i;
                    const uint32_t cid = k / per;
                    const float *cp = ctrl + (size_t)cid * nc * 4u;
                    const float u = u_arr[k];
                    const uint32_t sp = b_find_span(nc, p, u, kn);
                    float ders[4][8];
                    b_basis_ders(sp, u, p, 3u, kn, ders);
                    float A[4][4] = {{0}};
                    for (uint32_t j = 0u; j <= p; j++) {
                        const float *q = cp + (size_t)(sp - p + j) * 4u;
                        const float ww = q[3];
                        const float hx = q[0] * ww, hy = q[1] * ww, hz = q[2] * ww;
                        for (uint32_t d = 0u; d < 4u; d++) {
                            const float b = ders[d][j];
                            A[d][0] = fmaf(b, hx, A[d][0]);
                            A[d][1] = fmaf(b, hy, A[d][1]);
                            A[d][2] = fmaf(b, hz, A[d][2]);
                            A[d][3] = fmaf(b, ww, A[d][3]);
                        }
                    }
                    const float w0 = A[0][3], w1 = A[1][3], w2 = A[2][3], w3 = A[3][3];
                    const bv3 C0 = b3(A[0][0] / w0, A[0][1] / w0, A[0][2] / w0);
                    const bv3 C1 = b3(fmaf(-w1, C0.x, A[1][0]) / w0,
                                      fmaf(-w1, C0.y, A[1][1]) / w0,
                                      fmaf(-w1, C0.z, A[1][2]) / w0);
                    const bv3 C2 = b3(fmaf(-w2, C0.x, fmaf(-2.0f * w1, C1.x, A[2][0])) / w0,
                                      fmaf(-w2, C0.y, fmaf(-2.0f * w1, C1.y, A[2][1])) / w0,
                                      fmaf(-w2, C0.z, fmaf(-2.0f * w1, C1.z, A[2][2])) / w0);
                    const bv3 C3 = b3(
                        fmaf(-w3, C0.x, fmaf(-3.0f * w2, C1.x, fmaf(-3.0f * w1, C2.x, A[3][0]))) / w0,
                        fmaf(-w3, C0.y, fmaf(-3.0f * w2, C1.y, fmaf(-3.0f * w1, C2.y, A[3][1]))) / w0,
                        fmaf(-w3, C0.z, fmaf(-3.0f * w2, C1.z, fmaf(-3.0f * w1, C2.z, A[3][2]))) / w0);
                    const bv3 cr = bcross(C1, C2);
                    const float c2 = bdot(cr, cr);
                    float *po = pos + (size_t)k * 4u;
                    po[0] = C0.x; po[1] = C0.y; po[2] = C0.z; po[3] = 0.0f;
                    float *o1 = d1 + (size_t)k * 4u;
                    o1[0] = C1.x; o1[1] = C1.y; o1[2] = C1.z; o1[3] = 0.0f;
                    float *o2 = d2 + (size_t)k * 4u;
                    o2[0] = C2.x; o2[1] = C2.y; o2[2] = C2.z; o2[3] = 0.0f;
                    buf_sp2[i] = fmaxf(bdot(C1, C1), 1.0e-30f);
                    buf_cl2[i] = c2;
                    tau[k] = c2 > 0.0f ? (bdot(cr, C3) / c2) : 0.0f;
                }
                int nn = (int)bn;
                vvrsqrtf(buf_rs, buf_sp2, &nn);
                vvsqrtf(buf_cl, buf_cl2, &nn);
                for (uint32_t i = 0u; i < bn; i++) {
                    const uint32_t k = b0 + i;
                    const float rs = buf_rs[i];
                    const float *o1 = d1 + (size_t)k * 4u;
                    float *ot = tanv + (size_t)k * 4u;
                    ot[0] = o1[0] * rs; ot[1] = o1[1] * rs; ot[2] = o1[2] * rs; ot[3] = 0.0f;
                    kap[k] = buf_cl[i] * rs * rs * rs;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Case 2 Baselines: Zero-malloc 10-core GCD & MPSGraph Tensor-Product NURBS
// ---------------------------------------------------------------------------

static void base_surf_gcd(cad_vs_state *st)
{
    const uint32_t ne = st->surf_d.n_eval;
    const uint32_t np = st->surf_d.n_patches;
    const uint32_t nuc = st->surf_d.nu_ctrl, nvc = st->surf_d.nv_ctrl;
    const uint32_t pu = st->surf_d.deg_u, pv = st->surf_d.deg_v;
    const uint32_t per = ne / np;
    const float *ctrl = st->b_ctrl, *ku = st->b_ku, *kv = st->b_kv, *uv = st->b_uv_in;
    float *pos = st->b_pos, *nrm = st->b_nrm, *curv = st->b_curv;
    bm_cad_surf_ff *ff = st->b_ff;

    dispatch_apply(CVS_PARTS, st->gcd_q, ^(size_t w) {
        const uint32_t lo = (uint32_t)((uint64_t)ne * w / CVS_PARTS);
        const uint32_t hi = (uint32_t)((uint64_t)ne * (w + 1u) / CVS_PARTS);
        for (uint32_t k = lo; k < hi; k++) {
            const uint32_t pid = k / per;
            const float *cp = ctrl + (size_t)pid * nuc * nvc * 4u;
            bv3 P, N;
            b_eval_surf(nuc, nvc, pu, pv, cp, ku, kv, uv[k * 2u], uv[k * 2u + 1u],
                        2u, &P, NULL, NULL, NULL, NULL, NULL, &N, ff + k,
                        curv + (size_t)k * 4u);
            float *po = pos + (size_t)k * 4u;
            po[0] = P.x; po[1] = P.y; po[2] = P.z; po[3] = 0.0f;
            float *no = nrm + (size_t)k * 4u;
            no[0] = N.x; no[1] = N.y; no[2] = N.z; no[3] = 0.0f;
        }
    });
}

static MPSGraphTensor *mpsg_bernstein_matrix(MPSGraph *g, MPSGraphTensor *t,
                                             uint32_t deg, int deriv)
{
    // Exact Bernstein basis B_{i,deg}(t) and 1st/2nd derivatives for single-span
    // clamped rational NURBS patches of degree deg (1..7).
    // t shape: [np, M, 1] -> output shape: [np, M, deg+1]
    static const double binom[8][8] = {
        {1},
        {1,1},
        {1,2,1},
        {1,3,3,1},
        {1,4,6,4,1},
        {1,5,10,10,5,1},
        {1,6,15,20,15,6,1},
        {1,7,21,35,35,21,7,1},
    };
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *om = [g subtractionWithPrimaryTensor:one secondaryTensor:t name:nil];
    MPSGraphTensor *zero = [g multiplicationWithPrimaryTensor:t
                                              secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32]
                                                         name:nil];
    // Precompute powers t^0..t^deg and (1-t)^0..(1-t)^deg
    NSMutableArray<MPSGraphTensor *> *pt = [NSMutableArray arrayWithCapacity:deg + 1u];
    NSMutableArray<MPSGraphTensor *> *po = [NSMutableArray arrayWithCapacity:deg + 1u];
    [pt addObject:[g additionWithPrimaryTensor:zero secondaryTensor:one name:nil]];
    [po addObject:[g additionWithPrimaryTensor:zero secondaryTensor:one name:nil]];
    for (uint32_t k = 1u; k <= deg; k++) {
        [pt addObject:[g multiplicationWithPrimaryTensor:pt[k - 1u] secondaryTensor:t name:nil]];
        [po addObject:[g multiplicationWithPrimaryTensor:po[k - 1u] secondaryTensor:om name:nil]];
    }
    NSMutableArray<MPSGraphTensor *> *cols = [NSMutableArray arrayWithCapacity:deg + 1u];
    if (deriv == 0) {
        for (uint32_t i = 0u; i <= deg; i++) {
            MPSGraphTensor *c = [g constantWithScalar:binom[deg][i] dataType:MPSDataTypeFloat32];
            MPSGraphTensor *v = [g multiplicationWithPrimaryTensor:c secondaryTensor:pt[i] name:nil];
            v = [g multiplicationWithPrimaryTensor:v secondaryTensor:po[deg - i] name:nil];
            [cols addObject:v];
        }
    } else if (deriv == 1) {
        const uint32_t d1 = deg - 1u;
        MPSGraphTensor *sc = [g constantWithScalar:(double)deg dataType:MPSDataTypeFloat32];
        for (uint32_t i = 0u; i <= deg; i++) {
            MPSGraphTensor *a = nil, *b = nil;
            if (i > 0u) {
                MPSGraphTensor *c = [g constantWithScalar:binom[d1][i - 1u] dataType:MPSDataTypeFloat32];
                a = [g multiplicationWithPrimaryTensor:c secondaryTensor:pt[i - 1u] name:nil];
                a = [g multiplicationWithPrimaryTensor:a secondaryTensor:po[d1 - (i - 1u)] name:nil];
            }
            if (i <= d1) {
                MPSGraphTensor *c = [g constantWithScalar:binom[d1][i] dataType:MPSDataTypeFloat32];
                b = [g multiplicationWithPrimaryTensor:c secondaryTensor:pt[i] name:nil];
                b = [g multiplicationWithPrimaryTensor:b secondaryTensor:po[d1 - i] name:nil];
            }
            MPSGraphTensor *v = (a && b) ? [g subtractionWithPrimaryTensor:a secondaryTensor:b name:nil]
                                         : (a ? a : [g negativeWithTensor:b name:nil]);
            [cols addObject:[g multiplicationWithPrimaryTensor:sc secondaryTensor:v name:nil]];
        }
    } else {
        if (deg < 2u) {
            for (uint32_t i = 0u; i <= deg; i++) [cols addObject:zero];
        } else {
            const uint32_t d2 = deg - 2u;
            MPSGraphTensor *sc = [g constantWithScalar:(double)(deg * (deg - 1u)) dataType:MPSDataTypeFloat32];
            for (uint32_t i = 0u; i <= deg; i++) {
                MPSGraphTensor *acc = nil;
                if (i >= 2u) {
                    MPSGraphTensor *c = [g constantWithScalar:binom[d2][i - 2u] dataType:MPSDataTypeFloat32];
                    MPSGraphTensor *v = [g multiplicationWithPrimaryTensor:c secondaryTensor:pt[i - 2u] name:nil];
                    v = [g multiplicationWithPrimaryTensor:v secondaryTensor:po[d2 - (i - 2u)] name:nil];
                    acc = v;
                }
                if (i >= 1u && i - 1u <= d2) {
                    MPSGraphTensor *c = [g constantWithScalar:-2.0 * binom[d2][i - 1u] dataType:MPSDataTypeFloat32];
                    MPSGraphTensor *v = [g multiplicationWithPrimaryTensor:c secondaryTensor:pt[i - 1u] name:nil];
                    v = [g multiplicationWithPrimaryTensor:v secondaryTensor:po[d2 - (i - 1u)] name:nil];
                    acc = acc ? [g additionWithPrimaryTensor:acc secondaryTensor:v name:nil] : v;
                }
                if (i <= d2) {
                    MPSGraphTensor *c = [g constantWithScalar:binom[d2][i] dataType:MPSDataTypeFloat32];
                    MPSGraphTensor *v = [g multiplicationWithPrimaryTensor:c secondaryTensor:pt[i] name:nil];
                    v = [g multiplicationWithPrimaryTensor:v secondaryTensor:po[d2 - i] name:nil];
                    acc = acc ? [g additionWithPrimaryTensor:acc secondaryTensor:v name:nil] : v;
                }
                [cols addObject:[g multiplicationWithPrimaryTensor:sc secondaryTensor:acc name:nil]];
            }
        }
    }
    return [g concatTensors:cols dimension:2 name:nil];
}

static MPSGraphTensor *mpsg_dot3(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    return [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]
                                axis:-1
                                name:nil];
}

static MPSGraphTensor *mpsg_cross3(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    MPSGraphTensor *ax = [g sliceTensor:a dimension:-1 start:0 length:1 name:nil];
    MPSGraphTensor *ay = [g sliceTensor:a dimension:-1 start:1 length:1 name:nil];
    MPSGraphTensor *az = [g sliceTensor:a dimension:-1 start:2 length:1 name:nil];
    MPSGraphTensor *bx = [g sliceTensor:b dimension:-1 start:0 length:1 name:nil];
    MPSGraphTensor *by = [g sliceTensor:b dimension:-1 start:1 length:1 name:nil];
    MPSGraphTensor *bz = [g sliceTensor:b dimension:-1 start:2 length:1 name:nil];
    MPSGraphTensor *cx = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ay secondaryTensor:bz name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:az secondaryTensor:by name:nil] name:nil];
    MPSGraphTensor *cy = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:az secondaryTensor:bx name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:ax secondaryTensor:bz name:nil] name:nil];
    MPSGraphTensor *cz = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ax secondaryTensor:by name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:ay secondaryTensor:bx name:nil] name:nil];
    return [g concatTensors:@[cx, cy, cz] dimension:-1 name:nil];
}

static void build_surf_mpsgraph(cad_vs_state *st, MPSGraph *g,
                                MPSGraphTensor * __strong *in_ctrl,
                                MPSGraphTensor * __strong *in_uv,
                                NSArray<MPSGraphTensor *> * __strong *outs)
{
    const uint32_t np = st->surf_d.n_patches;
    const uint32_t deg = st->surf_d.deg_u;
    const uint32_t P = deg + 1u;
    const uint32_t M = st->surf_d.n_eval / np;
    const uint32_t ne = st->surf_d.n_eval;

    MPSGraphTensor *ctrl = [g placeholderWithShape:@[@(np), @(P), @(P), @4]
                                          dataType:MPSDataTypeFloat32 name:@"ctrl"];
    MPSGraphTensor *uv = [g placeholderWithShape:@[@(np), @(M), @2]
                                        dataType:MPSDataTypeFloat32 name:@"uv"];
    // Convert (x, y, z, w) -> homogeneous (x*w, y*w, z*w, w)
    MPSGraphTensor *c_xyz = [g sliceTensor:ctrl dimension:-1 start:0 length:3 name:nil];
    MPSGraphTensor *c_w = [g sliceTensor:ctrl dimension:-1 start:3 length:1 name:nil];
    MPSGraphTensor *c_h = [g concatTensors:@[[g multiplicationWithPrimaryTensor:c_xyz secondaryTensor:c_w name:nil], c_w]
                                 dimension:-1 name:nil];
    MPSGraphTensor *c_mat = [g reshapeTensor:c_h withShape:@[@(np), @(P), @(P * 4u)] name:nil];

    MPSGraphTensor *u = [g sliceTensor:uv dimension:-1 start:0 length:1 name:nil];
    MPSGraphTensor *v = [g sliceTensor:uv dimension:-1 start:1 length:1 name:nil];
    MPSGraphTensor *Bu0 = mpsg_bernstein_matrix(g, u, deg, 0);
    MPSGraphTensor *Bu1 = mpsg_bernstein_matrix(g, u, deg, 1);
    MPSGraphTensor *Bu2 = mpsg_bernstein_matrix(g, u, deg, 2);
    MPSGraphTensor *Bv0 = [g reshapeTensor:mpsg_bernstein_matrix(g, v, deg, 0) withShape:@[@(np), @(M), @(P), @1] name:nil];
    MPSGraphTensor *Bv1 = [g reshapeTensor:mpsg_bernstein_matrix(g, v, deg, 1) withShape:@[@(np), @(M), @(P), @1] name:nil];
    MPSGraphTensor *Bv2 = [g reshapeTensor:mpsg_bernstein_matrix(g, v, deg, 2) withShape:@[@(np), @(M), @(P), @1] name:nil];

    MPSGraphTensor *T0 = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:Bu0 secondaryTensor:c_mat name:nil]
                                withShape:@[@(np), @(M), @(P), @4] name:nil];
    MPSGraphTensor *T1 = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:Bu1 secondaryTensor:c_mat name:nil]
                                withShape:@[@(np), @(M), @(P), @4] name:nil];
    MPSGraphTensor *T2 = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:Bu2 secondaryTensor:c_mat name:nil]
                                withShape:@[@(np), @(M), @(P), @4] name:nil];

    MPSGraphTensor *H00 = [g squeezeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:T0 secondaryTensor:Bv0 name:nil] axis:2 name:nil] axis:2 name:nil];
    MPSGraphTensor *H10 = [g squeezeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:T1 secondaryTensor:Bv0 name:nil] axis:2 name:nil] axis:2 name:nil];
    MPSGraphTensor *H01 = [g squeezeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:T0 secondaryTensor:Bv1 name:nil] axis:2 name:nil] axis:2 name:nil];
    MPSGraphTensor *H20 = [g squeezeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:T2 secondaryTensor:Bv0 name:nil] axis:2 name:nil] axis:2 name:nil];
    MPSGraphTensor *H11 = [g squeezeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:T1 secondaryTensor:Bv1 name:nil] axis:2 name:nil] axis:2 name:nil];
    MPSGraphTensor *H02 = [g squeezeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:T0 secondaryTensor:Bv2 name:nil] axis:2 name:nil] axis:2 name:nil];

    MPSGraphTensor *w00 = [g sliceTensor:H00 dimension:-1 start:3 length:1 name:nil];
    MPSGraphTensor *w10 = [g sliceTensor:H10 dimension:-1 start:3 length:1 name:nil];
    MPSGraphTensor *w01 = [g sliceTensor:H01 dimension:-1 start:3 length:1 name:nil];
    MPSGraphTensor *w20 = [g sliceTensor:H20 dimension:-1 start:3 length:1 name:nil];
    MPSGraphTensor *w11 = [g sliceTensor:H11 dimension:-1 start:3 length:1 name:nil];
    MPSGraphTensor *w02 = [g sliceTensor:H02 dimension:-1 start:3 length:1 name:nil];

    MPSGraphTensor *S = [g divisionWithPrimaryTensor:[g sliceTensor:H00 dimension:-1 start:0 length:3 name:nil] secondaryTensor:w00 name:nil];
    MPSGraphTensor *Su = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g sliceTensor:H10 dimension:-1 start:0 length:3 name:nil]
                                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:w10 secondaryTensor:S name:nil] name:nil]
                                      secondaryTensor:w00 name:nil];
    MPSGraphTensor *Sv = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g sliceTensor:H01 dimension:-1 start:0 length:3 name:nil]
                                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:w01 secondaryTensor:S name:nil] name:nil]
                                      secondaryTensor:w00 name:nil];
    MPSGraphTensor *two = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *Suu = [g divisionWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:
            [g subtractionWithPrimaryTensor:[g sliceTensor:H20 dimension:-1 start:0 length:3 name:nil]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:two secondaryTensor:w10 name:nil] secondaryTensor:Su name:nil] name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:w20 secondaryTensor:S name:nil] name:nil]
        secondaryTensor:w00 name:nil];
    MPSGraphTensor *Suv = [g divisionWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:
            [g subtractionWithPrimaryTensor:
                [g subtractionWithPrimaryTensor:[g sliceTensor:H11 dimension:-1 start:0 length:3 name:nil]
                                secondaryTensor:[g multiplicationWithPrimaryTensor:w10 secondaryTensor:Sv name:nil] name:nil]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:w01 secondaryTensor:Su name:nil] name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:w11 secondaryTensor:S name:nil] name:nil]
        secondaryTensor:w00 name:nil];
    MPSGraphTensor *Svv = [g divisionWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:
            [g subtractionWithPrimaryTensor:[g sliceTensor:H02 dimension:-1 start:0 length:3 name:nil]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:two secondaryTensor:w01 name:nil] secondaryTensor:Sv name:nil] name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:w02 secondaryTensor:S name:nil] name:nil]
        secondaryTensor:w00 name:nil];

    MPSGraphTensor *cr = mpsg_cross3(g, Su, Sv);
    MPSGraphTensor *det1 = mpsg_dot3(g, cr, cr);
    MPSGraphTensor *nlen = [g squareRootWithTensor:det1 name:nil];
    MPSGraphTensor *nhat = [g divisionWithPrimaryTensor:cr secondaryTensor:nlen name:nil];

    MPSGraphTensor *E = mpsg_dot3(g, Su, Su);
    MPSGraphTensor *F = mpsg_dot3(g, Su, Sv);
    MPSGraphTensor *G = mpsg_dot3(g, Sv, Sv);
    MPSGraphTensor *L = mpsg_dot3(g, Suu, nhat);
    MPSGraphTensor *M2 = mpsg_dot3(g, Suv, nhat);
    MPSGraphTensor *N = mpsg_dot3(g, Svv, nhat);

    MPSGraphTensor *K = [g divisionWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:L secondaryTensor:N name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:M2 secondaryTensor:M2 name:nil] name:nil]
        secondaryTensor:det1 name:nil];
    MPSGraphTensor *gl_fm = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:G secondaryTensor:L name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:F secondaryTensor:M2 name:nil] name:nil];
    MPSGraphTensor *en_fm = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:E secondaryTensor:N name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:F secondaryTensor:M2 name:nil] name:nil];
    MPSGraphTensor *two_det1 = [g multiplicationWithPrimaryTensor:two secondaryTensor:det1 name:nil];
    MPSGraphTensor *H = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:gl_fm secondaryTensor:en_fm name:nil]
                                     secondaryTensor:two_det1 name:nil];
    MPSGraphTensor *hdiff = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:gl_fm secondaryTensor:en_fm name:nil]
                                         secondaryTensor:two_det1 name:nil];
    MPSGraphTensor *b0 = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:G secondaryTensor:M2 name:nil]
                                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:F secondaryTensor:N name:nil] name:nil]
                                      secondaryTensor:det1 name:nil];
    MPSGraphTensor *c0 = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:E secondaryTensor:M2 name:nil]
                                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:F secondaryTensor:L name:nil] name:nil]
                                      secondaryTensor:det1 name:nil];
    MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *disc = [g maximumWithPrimaryTensor:zero
                                       secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hdiff secondaryTensor:hdiff name:nil]
                                                                    secondaryTensor:[g multiplicationWithPrimaryTensor:b0 secondaryTensor:c0 name:nil] name:nil]
                                                  name:nil];
    MPSGraphTensor *rd = [g squareRootWithTensor:disc name:nil];
    MPSGraphTensor *k1 = [g additionWithPrimaryTensor:H secondaryTensor:rd name:nil];
    MPSGraphTensor *k2 = [g subtractionWithPrimaryTensor:H secondaryTensor:rd name:nil];

    MPSGraphTensor *z1 = [g multiplicationWithPrimaryTensor:w00 secondaryTensor:zero name:nil];
    MPSGraphTensor *o_pos = [g reshapeTensor:[g concatTensors:@[S, z1] dimension:-1 name:nil] withShape:@[@(ne), @4] name:nil];
    MPSGraphTensor *o_nrm = [g reshapeTensor:[g concatTensors:@[nhat, z1] dimension:-1 name:nil] withShape:@[@(ne), @4] name:nil];
    MPSGraphTensor *o_ff = [g reshapeTensor:[g concatTensors:@[E, F, G, L, M2, N, z1, z1] dimension:-1 name:nil] withShape:@[@(ne), @8] name:nil];
    MPSGraphTensor *o_curv = [g reshapeTensor:[g concatTensors:@[K, H, k1, k2] dimension:-1 name:nil] withShape:@[@(ne), @4] name:nil];

    *in_ctrl = ctrl;
    *in_uv = uv;
    *outs = @[o_pos, o_nrm, o_ff, o_curv];
}

// ---------------------------------------------------------------------------
// Case 3 Baseline: Zero-malloc 10-core GCD Adaptive Surface Tessellation
// ---------------------------------------------------------------------------

static void base_tess_gcd(cad_vs_state *st)
{
    const bm_cad_tess_desc *d = &st->tess_d;
    const uint32_t np = d->n_patches, nuc = d->nu_ctrl, nvc = d->nv_ctrl;
    const uint32_t pu = d->deg_u, pv = d->deg_v;
    const float *ctrl = st->b_ctrl, *ku = st->b_ku, *kv = st->b_kv;
    const float tol = d->chord_tol;
    const uint32_t min_d = d->min_div, max_d = d->max_div;
    uint32_t *nu_a = st->tess_nu, *nv_a = st->tess_nv;
    uint32_t *voff = st->tess_voff, *toff = st->tess_toff;

    dispatch_apply(CVS_PARTS, st->gcd_q, ^(size_t w) {
        const uint32_t lo = (uint32_t)((uint64_t)np * w / CVS_PARTS);
        const uint32_t hi = (uint32_t)((uint64_t)np * (w + 1u) / CVS_PARTS);
        const float u0 = ku[pu], u1 = ku[nuc], du = u1 - u0;
        const float v0 = kv[pv], v1 = kv[nvc], dv = v1 - v0;
        for (uint32_t p = lo; p < hi; p++) {
            const float *cp = ctrl + (size_t)p * nuc * nvc * 4u;
            float max_uu = 0.0f, max_uv = 0.0f, max_vv = 0.0f;
            for (int iu = 0; iu < 9; iu++) {
                const float u = fmaf((float)iu * 0.125f, du, u0);
                for (int iv = 0; iv < 9; iv++) {
                    const float v = fmaf((float)iv * 0.125f, dv, v0);
                    bv3 pos, duu, duv, dvv;
                    b_eval_surf(nuc, nvc, pu, pv, cp, ku, kv, u, v, 2u, &pos,
                                NULL, NULL, &duu, &duv, &dvv, NULL, NULL, NULL);
                    max_uu = fmaxf(max_uu, blen(duu));
                    max_uv = fmaxf(max_uv, blen(duv));
                    max_vv = fmaxf(max_vv, blen(dvv));
                }
            }
            const float ru = du * sqrtf(fmaxf(0.0f, (max_uu + max_uv) / (3.2f * tol)));
            const float rv = dv * sqrtf(fmaxf(0.0f, (max_vv + max_uv) / (3.2f * tol)));
            uint32_t nu = (uint32_t)ceilf(ru);
            uint32_t nv = (uint32_t)ceilf(rv);
            if (nu < min_d) nu = min_d; if (nu > max_d) nu = max_d;
            if (nv < min_d) nv = min_d; if (nv > max_d) nv = max_d;
            nu_a[p] = nu; nv_a[p] = nv;
        }
    });
    uint32_t tv = 0u, tt = 0u;
    for (uint32_t p = 0u; p < np; p++) {
        voff[p] = tv; toff[p] = tt;
        st->b_pdivs[p * 2u] = nu_a[p];
        st->b_pdivs[p * 2u + 1u] = nv_a[p];
        tv += (nu_a[p] + 1u) * (nv_a[p] + 1u);
        tt += 2u * nu_a[p] * nv_a[p];
    }
    st->b_cnt[0] = tv; st->b_cnt[1] = tt;
    float *verts = st->b_verts, *nrms = st->b_nrm, *uvs = st->b_uvs;
    uint32_t *idx = st->b_idx;

    dispatch_apply(CVS_PARTS, st->gcd_q, ^(size_t w) {
        const uint32_t lo = (uint32_t)((uint64_t)np * w / CVS_PARTS);
        const uint32_t hi = (uint32_t)((uint64_t)np * (w + 1u) / CVS_PARTS);
        const float u0 = ku[pu], u1 = ku[nuc], du = u1 - u0;
        const float v0 = kv[pv], v1 = kv[nvc], dv = v1 - v0;
        for (uint32_t p = lo; p < hi; p++) {
            const float *cp = ctrl + (size_t)p * nuc * nvc * 4u;
            const uint32_t nu = nu_a[p], nv = nv_a[p];
            const uint32_t vb = voff[p], tb = toff[p];
            const uint32_t nv1 = nv + 1u;
            for (uint32_t iu = 0u; iu <= nu; iu++) {
                const float u = iu == nu ? u1 : fmaf((float)iu / (float)nu, du, u0);
                for (uint32_t iv = 0u; iv <= nv; iv++) {
                    const float v = iv == nv ? v1 : fmaf((float)iv / (float)nv, dv, v0);
                    bv3 P, N;
                    b_eval_surf(nuc, nvc, pu, pv, cp, ku, kv, u, v, 1u, &P,
                                NULL, NULL, NULL, NULL, NULL, &N, NULL, NULL);
                    const uint32_t vid = vb + iu * nv1 + iv;
                    verts[(size_t)vid * 4u + 0u] = P.x;
                    verts[(size_t)vid * 4u + 1u] = P.y;
                    verts[(size_t)vid * 4u + 2u] = P.z;
                    verts[(size_t)vid * 4u + 3u] = 0.0f;
                    nrms[(size_t)vid * 4u + 0u] = N.x;
                    nrms[(size_t)vid * 4u + 1u] = N.y;
                    nrms[(size_t)vid * 4u + 2u] = N.z;
                    nrms[(size_t)vid * 4u + 3u] = 0.0f;
                    uvs[(size_t)vid * 2u + 0u] = u;
                    uvs[(size_t)vid * 2u + 1u] = v;
                }
            }
            uint32_t ti = tb;
            for (uint32_t iu = 0u; iu < nu; iu++) {
                for (uint32_t iv = 0u; iv < nv; iv++) {
                    const uint32_t i00 = vb + iu * nv1 + iv;
                    const uint32_t i01 = i00 + 1u;
                    const uint32_t i10 = i00 + nv1;
                    const uint32_t i11 = i10 + 1u;
                    idx[(size_t)ti * 3u + 0u] = i00;
                    idx[(size_t)ti * 3u + 1u] = i10;
                    idx[(size_t)ti * 3u + 2u] = i11;
                    ti++;
                    idx[(size_t)ti * 3u + 0u] = i00;
                    idx[(size_t)ti * 3u + 1u] = i11;
                    idx[(size_t)ti * 3u + 2u] = i01;
                    ti++;
                }
            }
        }
    });
}


// ---------------------------------------------------------------------------
// Case 4 Baseline: Zero-malloc 10-core GCD Damped Newton Closest-Point
// ---------------------------------------------------------------------------

static inline float b_aabb_d2(const b_aabb *b, bv3 q)
{
    const float dx = fmaxf(fmaxf(b->bmin[0] - q.x, 0.0f), q.x - b->bmax[0]);
    const float dy = fmaxf(fmaxf(b->bmin[1] - q.y, 0.0f), q.y - b->bmax[1]);
    const float dz = fmaxf(fmaxf(b->bmin[2] - q.z, 0.0f), q.z - b->bmax[2]);
    return fmaf(dz, dz, fmaf(dy, dy, dx * dx));
}

static void b_newton_cp(uint32_t nuc, uint32_t nvc, uint32_t pu, uint32_t pv,
                        const float *cp, const float *ku, const float *kv,
                        bv3 q, float u0, float v0, uint32_t max_it, float tol,
                        float *uo, float *vo, bv3 *po, bv3 *no, float *d2o,
                        float *rgo, uint32_t *ito)
{
    const float umin = ku[pu], umax = ku[nuc], du_dom = umax - umin;
    const float vmin = kv[pv], vmax = kv[nvc], dv_dom = vmax - vmin;
    float u = bclamp(u0, umin, umax), v = bclamp(v0, vmin, vmax);
    bv3 S, Su, Sv, Suu, Suv, Svv, N;
    b_eval_surf(nuc, nvc, pu, pv, cp, ku, kv, u, v, 2u, &S, &Su, &Sv, &Suu,
                &Suv, &Svv, &N, NULL, NULL);
    bv3 r = bsub(S, q);
    float d2 = bdot(r, r);
    uint32_t it = 0u;
    for (; it < max_it; it++) {
        const float gu = bdot(r, Su), gv = bdot(r, Sv);
        const float Guu = bdot(Su, Su), Guv = bdot(Su, Sv), Gvv = bdot(Sv, Sv);
        const float trG = Guu + Gvv;
        const int fu = (u <= umin && gu >= 0.0f) || (u >= umax && gu <= 0.0f);
        const int fv = (v <= vmin && gv >= 0.0f) || (v >= vmax && gv <= 0.0f);
        const float gn = hypotf(fu ? 0.0f : gu, fv ? 0.0f : gv);
        const float gsc = fmaxf(1.0f, sqrtf(d2) * sqrtf(fmaxf(trG, 1.0e-30f)));
        if (gn <= tol * 0.1f * gsc || (fu && fv)) break;
        const float Huu = Guu + bdot(r, Suu), Huv = Guv + bdot(r, Suv), Hvv = Gvv + bdot(r, Svv);
        float du_s = 0.0f, dv_s = 0.0f;
        if (fu) dv_s = -gv / ((Hvv > 1.0e-6f * trG) ? Hvv : (Gvv + 1.0e-6f * trG + 1.0e-30f));
        else if (fv) du_s = -gu / ((Huu > 1.0e-6f * trG) ? Huu : (Guu + 1.0e-6f * trG + 1.0e-30f));
        else {
            const float detH = fmaf(Huu, Hvv, -(Huv * Huv));
            if (Huu > 1.0e-6f * trG && Hvv > 1.0e-6f * trG && detH > 1.0e-10f * trG * trG) {
                du_s = -(fmaf(Hvv, gu, -(Huv * gv))) / detH;
                dv_s = -(fmaf(Huu, gv, -(Huv * gu))) / detH;
            } else {
                const float dm = 1.0e-6f * trG + 1.0e-30f;
                const float a00 = Guu + dm, a11 = Gvv + dm;
                const float detG = fmaf(a00, a11, -(Guv * Guv));
                if (detG > 0.0f) {
                    du_s = -(fmaf(a11, gu, -(Guv * gv))) / detG;
                    dv_s = -(fmaf(a00, gv, -(Guv * gu))) / detG;
                }
            }
            if (fmaf(gu, du_s, gv * dv_s) >= 0.0f) {
                const float dm = 1.0e-4f * trG + 1.0e-30f;
                const float a00 = Guu + dm, a11 = Gvv + dm;
                const float detG = fmaf(a00, a11, -(Guv * Guv));
                if (detG > 0.0f) {
                    du_s = -(fmaf(a11, gu, -(Guv * gv))) / detG;
                    dv_s = -(fmaf(a00, gv, -(Guv * gu))) / detG;
                }
            }
        }
        du_s = bclamp(du_s, -0.5f * du_dom, 0.5f * du_dom);
        dv_s = bclamp(dv_s, -0.5f * dv_dom, 0.5f * dv_dom);
        float alpha = 1.0f;
        int acc = 0;
        float nu = u, nv = v, nd2 = d2;
        bv3 nS = S, nSu = Su, nSv = Sv, nSuu = Suu, nSuv = Suv, nSvv = Svv, nN = N, nr = r;
        for (int ls = 0; ls < 8; ls++) {
            nu = bclamp(fmaf(alpha, du_s, u), umin, umax);
            nv = bclamp(fmaf(alpha, dv_s, v), vmin, vmax);
            if (nu == u && nv == v) break;
            b_eval_surf(nuc, nvc, pu, pv, cp, ku, kv, nu, nv, 2u, &nS, &nSu, &nSv,
                        &nSuu, &nSuv, &nSvv, &nN, NULL, NULL);
            nr = bsub(nS, q);
            nd2 = bdot(nr, nr);
            if (nd2 <= d2) { acc = 1; break; }
            if (ls == 0 && nd2 <= d2 * (1.0f + 4.0e-6f) + 1.0e-12f) {
                const float ngu = bdot(nr, nSu), ngv = bdot(nr, nSv);
                const int nfu = (nu <= umin && ngu >= 0.0f) || (nu >= umax && ngu <= 0.0f);
                const int nfv = (nv <= vmin && ngv >= 0.0f) || (nv >= vmax && ngv <= 0.0f);
                if (hypotf(nfu ? 0.0f : ngu, nfv ? 0.0f : ngv) < 0.75f * gn) {
                    acc = 1; break;
                }
            }
            alpha *= 0.5f;
        }
        if (!acc) break;
        const float su_st = fabsf(nu - u), sv_st = fabsf(nv - v);
        u = nu; v = nv; S = nS; Su = nSu; Sv = nSv; Suu = nSuu; Suv = nSuv; Svv = nSvv;
        N = nN; r = nr; d2 = nd2;
        if (su_st <= tol * 0.1f * du_dom && sv_st <= tol * 0.1f * dv_dom && gn <= tol * gsc) {
            it++; break;
        }
    }
    const float tgf = bdot(Su, Su) + bdot(Sv, Sv);
    *uo = u; *vo = v; *po = S; *no = N; *d2o = d2;
    *rgo = hypotf(bdot(r, Su), bdot(r, Sv)) / sqrtf(fmaxf(tgf, 1.0e-30f));
    *ito = it;
}

static void base_cp_gcd(cad_vs_state *st)
{
    const bm_cad_closest_desc *d = &st->cp_d;
    const uint32_t np = d->n_patches, nuc = d->nu_ctrl, nvc = d->nv_ctrl;
    const uint32_t pu = d->deg_u, pv = d->deg_v, nq = d->n_queries;
    const uint32_t sg = d->seed_grid, sg2 = sg * sg;
    const float *ctrl = st->b_ctrl, *ku = st->b_ku, *kv = st->b_kv, *qs = st->b_q;
    b_aabb *aabbs = st->cp_aabbs;
    b_seed *seeds = st->cp_seeds;

    for (uint32_t p = 0u; p < np; p++) {
        const float *cp = ctrl + (size_t)p * nuc * nvc * 4u;
        float x0 = cp[0], y0 = cp[1], z0 = cp[2], x1 = x0, y1 = y0, z1 = z0;
        for (uint32_t k = 1u; k < nuc * nvc; k++) {
            const float *c = cp + (size_t)k * 4u;
            if (c[0] < x0) x0 = c[0]; if (c[1] < y0) y0 = c[1]; if (c[2] < z0) z0 = c[2];
            if (c[0] > x1) x1 = c[0]; if (c[1] > y1) y1 = c[1]; if (c[2] > z1) z1 = c[2];
        }
        aabbs[p] = (b_aabb){{x0, y0, z0}, 0.0f, {x1, y1, z1}, 0.0f};
        const float u0 = ku[pu], du = ku[nuc] - u0, v0 = kv[pv], dv = kv[nvc] - v0;
        b_seed *sp = seeds + (size_t)p * sg2;
        for (uint32_t iu = 0u; iu < sg; iu++) {
            const float u = fmaf(((float)iu + 0.5f) / (float)sg, du, u0);
            for (uint32_t iv = 0u; iv < sg; iv++) {
                const float v = fmaf(((float)iv + 0.5f) / (float)sg, dv, v0);
                bv3 P;
                b_eval_surf(nuc, nvc, pu, pv, cp, ku, kv, u, v, 0u, &P,
                            NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
                sp[iu * sg + iv] = (b_seed){P.x, P.y, P.z, u, v, 0.0f};
            }
        }
    }

    float *uv_o = st->b_uv_out, *pos_o = st->b_pos, *nrm_o = st->b_nrm;
    uint32_t *po_o = st->b_pout, *it_o = st->b_iters;
    dispatch_apply(CVS_PARTS, st->gcd_q, ^(size_t w) {
        const uint32_t lo = (uint32_t)((uint64_t)nq * w / CVS_PARTS);
        const uint32_t hi = (uint32_t)((uint64_t)nq * (w + 1u) / CVS_PARTS);
        for (uint32_t k = lo; k < hi; k++) {
            const bv3 q = b3(qs[k * 4u], qs[k * 4u + 1u], qs[k * 4u + 2u]);
            uint32_t ip = 0u, is = 0u;
            float id2 = FLT_MAX;
            for (uint32_t p = 0u; p < np; p++) {
                if (b_aabb_d2(&aabbs[p], q) >= id2) continue;
                const b_seed *sp = seeds + (size_t)p * sg2;
                for (uint32_t s = 0u; s < sg2; s++) {
                    const float dx = sp[s].x - q.x, dy = sp[s].y - q.y, dz = sp[s].z - q.z;
                    const float d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
                    if (d2 < id2) { id2 = d2; ip = p; is = s; }
                }
            }
            float bu = 0, bv = 0, bd2 = FLT_MAX, bg = FLT_MAX;
            bv3 bpos = b3(0, 0, 0), bnrm = b3(0, 0, 0);
            uint32_t bp = ip, bit = 0u;
            const b_seed *isp = seeds + (size_t)ip * sg2;
            b_newton_cp(nuc, nvc, pu, pv, ctrl + (size_t)ip * nuc * nvc * 4u, ku, kv,
                        q, isp[is].u, isp[is].v, d->max_iters, d->tol,
                        &bu, &bv, &bpos, &bnrm, &bd2, &bg, &bit);
            for (uint32_t p = 0u; p < np; p++) {
                if (b_aabb_d2(&aabbs[p], q) > bd2 * (1.0f + 1.0e-5f)) continue;
                const b_seed *sp = seeds + (size_t)p * sg2;
                uint32_t s0 = 0u, s1 = BM_CAD_INVALID;
                float d0 = FLT_MAX, d1 = FLT_MAX;
                for (uint32_t s = 0u; s < sg2; s++) {
                    const float dx = sp[s].x - q.x, dy = sp[s].y - q.y, dz = sp[s].z - q.z;
                    const float d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
                    if (d2 < d0) { d0 = d2; s0 = s; }
                }
                const int i0 = (int)(s0 / sg), j0 = (int)(s0 % sg);
                for (uint32_t s = 0u; s < sg2; s++) {
                    const int i1 = (int)(s / sg), j1 = (int)(s % sg);
                    if (abs(i1 - i0) <= 1 && abs(j1 - j0) <= 1) continue;
                    const float dx = sp[s].x - q.x, dy = sp[s].y - q.y, dz = sp[s].z - q.z;
                    const float d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
                    if (d2 < d1) { d1 = d2; s1 = s; }
                }
                const uint32_t cs[2] = {s0, s1};
                for (int ci = 0; ci < 2; ci++) {
                    if (cs[ci] == BM_CAD_INVALID || (p == ip && cs[ci] == is)) continue;
                    float cu, cv, cd2, cg; bv3 cpos, cnrm; uint32_t cit;
                    b_newton_cp(nuc, nvc, pu, pv, ctrl + (size_t)p * nuc * nvc * 4u, ku, kv,
                                q, sp[cs[ci]].u, sp[cs[ci]].v, d->max_iters, d->tol,
                                &cu, &cv, &cpos, &cnrm, &cd2, &cg, &cit);
                    const float te = 1.0e-6f * fmaxf(bd2, 1.0e-12f);
                    if (cd2 < bd2 - te || (fabsf(cd2 - bd2) <= te && cg < bg)) {
                        bd2 = cd2; bg = cg; bp = p; bu = cu; bv = cv;
                        bpos = cpos; bnrm = cnrm; bit = cit;
                    }
                }
            }
            uv_o[k * 2u] = bu; uv_o[k * 2u + 1u] = bv;
            pos_o[k * 4u] = bpos.x; pos_o[k * 4u + 1u] = bpos.y;
            pos_o[k * 4u + 2u] = bpos.z; pos_o[k * 4u + 3u] = sqrtf(bd2);
            nrm_o[k * 4u] = bnrm.x; nrm_o[k * 4u + 1u] = bnrm.y;
            nrm_o[k * 4u + 2u] = bnrm.z; nrm_o[k * 4u + 3u] = 0.0f;
            po_o[k] = bp; it_o[k] = bit;
        }
    });
}

// ---------------------------------------------------------------------------
// Case 5 Baseline: Zero-malloc 10-core GCD BVH + Kajiya Direct Ray-NURBS
// ---------------------------------------------------------------------------

static inline int b_slab_hit(const float o[3], const float d[3], float tmin,
                             float tmax, const float mn[3], const float mx[3],
                             float *te_out)
{
    float t0 = tmin, t1 = tmax;
    for (int a = 0; a < 3; a++) {
        if (d[a] == 0.0f) {
            if (o[a] < mn[a] || o[a] > mx[a]) return 0;
            continue;
        }
        const float ta = (mn[a] - o[a]) / d[a], tb = (mx[a] - o[a]) / d[a];
        const float tn = ta < tb ? ta : tb;
        float tf = ta > tb ? ta : tb;
        tf *= (tf < 0.0f ? (1.0f - 4.0e-6f) : (1.0f + 4.0e-6f));
        if (tn > t0) t0 = tn;
        if (tf < t1) t1 = tf;
        if (t0 > t1) return 0;
    }
    *te_out = t0;
    return 1;
}

static void b_ray_test_patch(const bm_cad_ray_desc *d, uint32_t pid,
                             const float *ctrl, const float *ku, const float *kv,
                             const b_subbox *sboxes, const bm_cad_ray *ray,
                             bv3 org, bv3 dir, bv3 d_hat, float d_len,
                             bv3 P1, bv3 P2, bm_cad_ray_hit *best, float *best_t)
{
    const uint32_t nuc = d->nu_ctrl, nvc = d->nv_ctrl, pu = d->deg_u, pv = d->deg_v;
    const float *cp = ctrl + (size_t)pid * nuc * nvc * 4u;
    const uint32_t sg2 = d->sub_grid * d->sub_grid;
    const b_subbox *sbp = sboxes + (size_t)pid * sg2;
    const float umin = ku[pu], umax = ku[nuc], du_dom = umax - umin;
    const float vmin = kv[pv], vmax = kv[nvc], dv_dom = vmax - vmin;

    uint32_t qi[32]; float qt[32]; uint32_t qc = 0u;
    for (uint32_t s = 0u; s < sg2; s++) {
        float te = 0.0f;
        if (!b_slab_hit(ray->org, ray->dir, ray->tmin, *best_t, sbp[s].bmin, sbp[s].bmax, &te))
            continue;
        uint32_t pos = qc++;
        while (pos > 0u && qt[pos - 1u] > te) {
            qt[pos] = qt[pos - 1u]; qi[pos] = qi[pos - 1u]; pos--;
        }
        qt[pos] = te; qi[pos] = s;
    }
    for (uint32_t k = 0u; k < qc; k++) {
        if (qt[k] > *best_t) break;
        const b_subbox *sb = &sbp[qi[k]];
        float u = bclamp(sb->u_mid, umin, umax), v = bclamp(sb->v_mid, vmin, vmax);
        bv3 S, Su, Sv, N;
        b_eval_surf(nuc, nvc, pu, pv, cp, ku, kv, u, v, 1u, &S, &Su, &Sv,
                    NULL, NULL, NULL, &N, NULL, NULL);
        bv3 ds = bsub(S, org);
        float f1 = bdot(P1, ds), f2 = bdot(P2, ds), err = hypotf(f1, f2);
        uint32_t it = 0u;
        for (; it < d->max_iters; it++) {
            const float sr = fmaxf(1.0f, blen(S) * 1.0e-3f);
            if (err <= d->tol * 0.05f * sr) break;
            const float j00 = bdot(P1, Su), j01 = bdot(P1, Sv);
            const float j10 = bdot(P2, Su), j11 = bdot(P2, Sv);
            const float det = fmaf(j00, j11, -(j01 * j10));
            const float jn2 = j00*j00 + j01*j01 + j10*j10 + j11*j11;
            float du_s = 0.0f, dv_s = 0.0f;
            if (fabsf(det) > 1.0e-10f * jn2 && jn2 > 0.0f) {
                du_s = -(fmaf(j11, f1, -(j01 * f2))) / det;
                dv_s = -(fmaf(j00, f2, -(j10 * f1))) / det;
            } else if (jn2 > 0.0f) {
                const float g0 = j00*f1 + j10*f2, g1 = j01*f1 + j11*f2;
                const float lm = 1.0e-6f * jn2 + 1.0e-30f;
                const float a00 = j00*j00 + j10*j10 + lm, a01 = j00*j01 + j10*j11, a11 = j01*j01 + j11*j11 + lm;
                const float ad = fmaf(a00, a11, -(a01 * a01));
                if (ad > 0.0f) {
                    du_s = -(fmaf(a11, g0, -(a01 * g1))) / ad;
                    dv_s = -(fmaf(a00, g1, -(a01 * g0))) / ad;
                } else break;
            } else break;
            du_s = bclamp(du_s, -0.5f * du_dom, 0.5f * du_dom);
            dv_s = bclamp(dv_s, -0.5f * dv_dom, 0.5f * dv_dom);
            float alpha = 1.0f; int acc = 0;
            float nu = u, nv = v, nf1 = f1, nf2 = f2, nerr = err;
            bv3 nS = S, nSu = Su, nSv = Sv, nN = N;
            for (int ls = 0; ls < 5; ls++) {
                nu = bclamp(fmaf(alpha, du_s, u), umin, umax);
                nv = bclamp(fmaf(alpha, dv_s, v), vmin, vmax);
                if (nu == u && nv == v) break;
                b_eval_surf(nuc, nvc, pu, pv, cp, ku, kv, nu, nv, 1u, &nS, &nSu, &nSv,
                            NULL, NULL, NULL, &nN, NULL, NULL);
                const bv3 nds = bsub(nS, org);
                nf1 = bdot(P1, nds); nf2 = bdot(P2, nds); nerr = hypotf(nf1, nf2);
                if (nerr < err || ls == 4) { acc = (nerr <= err); break; }
                alpha *= 0.5f;
            }
            if (!acc) break;
            const float su_s = fabsf(nu - u), sv_s = fabsf(nv - v);
            u = nu; v = nv; f1 = nf1; f2 = nf2; err = nerr; S = nS; Su = nSu; Sv = nSv; N = nN;
            if (su_s <= 1.0e-7f * du_dom && sv_s <= 1.0e-7f * dv_dom && err <= d->tol * sr) {
                it++; break;
            }
        }
        const float sr = fmaxf(1.0f, blen(S) * 1.0e-3f);
        if (err <= d->tol * sr) {
            const float t = bdot(d_hat, bsub(S, org)) / d_len;
            if (isfinite(t) && t >= ray->tmin && t < *best_t) {
                const bv3 rp = b3(fmaf(t, dir.x, org.x), fmaf(t, dir.y, org.y), fmaf(t, dir.z, org.z));
                if (blen(bsub(rp, S)) <= d->tol * sr) {
                    *best_t = t;
                    best->pos[0] = S.x; best->pos[1] = S.y; best->pos[2] = S.z; best->t = t;
                    best->normal[0] = N.x; best->normal[1] = N.y; best->normal[2] = N.z;
                    best->patch = pid; best->uv[0] = u; best->uv[1] = v; best->iters = it; best->pad = 0u;
                }
            }
        }
    }
}

static void base_ray_gcd(cad_vs_state *st)
{
    const bm_cad_ray_desc *d = &st->ray_d;
    const uint32_t np = d->n_patches, nuc = d->nu_ctrl, nvc = d->nv_ctrl;
    const uint32_t pu = d->deg_u, pv = d->deg_v, nr = d->n_rays;
    const uint32_t sgr = d->sub_grid, sg2 = sgr * sgr;
    const float *ctrl = st->b_ctrl, *ku = st->b_ku, *kv = st->b_kv;
    b_aabb *pboxes = st->ray_pboxes;
    b_subbox *sboxes = st->ray_sboxes;
    uint32_t *order = st->ray_order;
    b_bvh_node *nodes = st->ray_nodes;

    dispatch_apply(CVS_PARTS, st->gcd_q, ^(size_t w) {
        const uint32_t lo = (uint32_t)((uint64_t)np * w / CVS_PARTS);
        const uint32_t hi = (uint32_t)((uint64_t)np * (w + 1u) / CVS_PARTS);
        const float u0 = ku[pu], u1 = ku[nuc], hu = (u1 - u0) / (float)sgr;
        const float v0 = kv[pv], v1 = kv[nvc], hv = (v1 - v0) / (float)sgr;
        for (uint32_t p = lo; p < hi; p++) {
            const float *cp = ctrl + (size_t)p * nuc * nvc * 4u;
            float x0 = cp[0], y0 = cp[1], z0 = cp[2], x1 = x0, y1 = y0, z1 = z0;
            for (uint32_t k = 1u; k < nuc * nvc; k++) {
                const float *c = cp + (size_t)k * 4u;
                if (c[0] < x0) x0 = c[0]; if (c[1] < y0) y0 = c[1]; if (c[2] < z0) z0 = c[2];
                if (c[0] > x1) x1 = c[0]; if (c[1] > y1) y1 = c[1]; if (c[2] > z1) z1 = c[2];
            }
            const float ext = fmaxf(x1 - x0, fmaxf(y1 - y0, z1 - z0)) * 1.0e-5f + 1.0e-7f;
            x0 -= ext; y0 -= ext; z0 -= ext; x1 += ext; y1 += ext; z1 += ext;
            pboxes[p] = (b_aabb){{x0, y0, z0}, 0.0f, {x1, y1, z1}, 0.0f};
            for (uint32_t s = 0u; s < sg2; s++) {
                const uint32_t iu = s / sgr, iv = s % sgr;
                const float ua = fmaf((float)iu, hu, u0);
                const float ub = (iu + 1u == sgr) ? u1 : fmaf((float)(iu + 1u), hu, u0);
                const float va = fmaf((float)iv, hv, v0);
                const float vb = (iv + 1u == sgr) ? v1 : fmaf((float)(iv + 1u), hv, v0);
                float sx0 = FLT_MAX, sy0 = FLT_MAX, sz0 = FLT_MAX;
                float sx1 = -FLT_MAX, sy1 = -FLT_MAX, sz1 = -FLT_MAX;
                float m_uu = 0.0f, m_uv = 0.0f, m_vv = 0.0f;
                for (int su = 0; su < 3; su++) {
                    const float u = su == 0 ? ua : (su == 2 ? ub : 0.5f * (ua + ub));
                    for (int sv = 0; sv < 3; sv++) {
                        const float v = sv == 0 ? va : (sv == 2 ? vb : 0.5f * (va + vb));
                        bv3 P, duu, duv, dvv;
                        b_eval_surf(nuc, nvc, pu, pv, cp, ku, kv, u, v, 2u, &P,
                                    NULL, NULL, &duu, &duv, &dvv, NULL, NULL, NULL);
                        if (P.x < sx0) sx0 = P.x; if (P.y < sy0) sy0 = P.y; if (P.z < sz0) sz0 = P.z;
                        if (P.x > sx1) sx1 = P.x; if (P.y > sy1) sy1 = P.y; if (P.z > sz1) sz1 = P.z;
                        m_uu = fmaxf(m_uu, blen(duu));
                        m_uv = fmaxf(m_uv, blen(duv));
                        m_vv = fmaxf(m_vv, blen(dvv));
                    }
                }
                const float pad = 0.25f * (hu*hu*m_uu + 2.0f*hu*hv*m_uv + hv*hv*m_vv) + ext;
                sboxes[(size_t)p * sg2 + s] = (b_subbox){
                    {fmaxf(x0, sx0 - pad), fmaxf(y0, sy0 - pad), fmaxf(z0, sz0 - pad)},
                    0.5f * (ua + ub),
                    {fminf(x1, sx1 + pad), fminf(y1, sy1 + pad), fminf(z1, sz1 + pad)},
                    0.5f * (va + vb)};
            }
        }
    });

    // Build median-split BVH over patch AABBs
    for (uint32_t i = 0u; i < np; i++) order[i] = i;
    uint32_t st_lo[64], st_hi[64], st_nd[64], sp = 0u, n_nodes = 1u;
    st_lo[0] = 0u; st_hi[0] = np; st_nd[0] = 0u; sp = 1u;
    while (sp > 0u) {
        sp--;
        const uint32_t lo = st_lo[sp], hi = st_hi[sp], ni = st_nd[sp], cnt = hi - lo;
        if (cnt <= 2u) {
            const uint32_t p0 = order[lo];
            memcpy(nodes[ni].lmin, pboxes[p0].bmin, 12u);
            memcpy(nodes[ni].lmax, pboxes[p0].bmax, 12u);
            nodes[ni].left = p0; nodes[ni].lcount = 1u;
            if (cnt == 2u) {
                const uint32_t p1 = order[lo + 1u];
                memcpy(nodes[ni].rmin, pboxes[p1].bmin, 12u);
                memcpy(nodes[ni].rmax, pboxes[p1].bmax, 12u);
                nodes[ni].right = p1; nodes[ni].rcount = 1u;
            } else {
                nodes[ni].rmin[0] = nodes[ni].rmin[1] = nodes[ni].rmin[2] = FLT_MAX;
                nodes[ni].rmax[0] = nodes[ni].rmax[1] = nodes[ni].rmax[2] = -FLT_MAX;
                nodes[ni].right = BM_CAD_INVALID; nodes[ni].rcount = 0u;
            }
            continue;
        }
        float c0[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, c1[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        for (uint32_t i = lo; i < hi; i++) {
            const b_aabb *b = &pboxes[order[i]];
            for (int a = 0; a < 3; a++) {
                const float c = 0.5f * (b->bmin[a] + b->bmax[a]);
                if (c < c0[a]) c0[a] = c; if (c > c1[a]) c1[a] = c;
            }
        }
        float e0 = c1[0] - c0[0], e1 = c1[1] - c0[1], e2 = c1[2] - c0[2];
        int ax = (e1 > e0 && e1 >= e2) ? 1 : ((e2 > e0 && e2 > e1) ? 2 : 0);
        const float piv = 0.5f * (c0[ax] + c1[ax]);
        uint32_t mid = lo;
        if (c1[ax] > c0[ax]) {
            uint32_t i = lo, j = hi;
            while (i < j) {
                const b_aabb *b = &pboxes[order[i]];
                if (0.5f * (b->bmin[ax] + b->bmax[ax]) < piv) i++;
                else { j--; uint32_t t = order[i]; order[i] = order[j]; order[j] = t; }
            }
            mid = i;
        }
        if (mid == lo || mid == hi) mid = lo + (cnt >> 1);
        for (int a = 0; a < 3; a++) {
            nodes[ni].lmin[a] = FLT_MAX; nodes[ni].lmax[a] = -FLT_MAX;
            nodes[ni].rmin[a] = FLT_MAX; nodes[ni].rmax[a] = -FLT_MAX;
        }
        for (uint32_t i = lo; i < mid; i++)
            for (int a = 0; a < 3; a++) {
                if (pboxes[order[i]].bmin[a] < nodes[ni].lmin[a]) nodes[ni].lmin[a] = pboxes[order[i]].bmin[a];
                if (pboxes[order[i]].bmax[a] > nodes[ni].lmax[a]) nodes[ni].lmax[a] = pboxes[order[i]].bmax[a];
            }
        for (uint32_t i = mid; i < hi; i++)
            for (int a = 0; a < 3; a++) {
                if (pboxes[order[i]].bmin[a] < nodes[ni].rmin[a]) nodes[ni].rmin[a] = pboxes[order[i]].bmin[a];
                if (pboxes[order[i]].bmax[a] > nodes[ni].rmax[a]) nodes[ni].rmax[a] = pboxes[order[i]].bmax[a];
            }
        if (mid - lo == 1u) { nodes[ni].left = order[lo]; nodes[ni].lcount = 1u; }
        else { const uint32_t lc = n_nodes++; nodes[ni].left = lc; nodes[ni].lcount = 0u;
               st_lo[sp] = lo; st_hi[sp] = mid; st_nd[sp] = lc; sp++; }
        if (hi - mid == 1u) { nodes[ni].right = order[mid]; nodes[ni].rcount = 1u; }
        else { const uint32_t rc = n_nodes++; nodes[ni].right = rc; nodes[ni].rcount = 0u;
               st_lo[sp] = mid; st_hi[sp] = hi; st_nd[sp] = rc; sp++; }
    }

    const bm_cad_ray *rays = st->b_rays;
    bm_cad_ray_hit *hits = st->b_hits;
    dispatch_apply(CVS_PARTS, st->gcd_q, ^(size_t w) {
        const uint32_t lo = (uint32_t)((uint64_t)nr * w / CVS_PARTS);
        const uint32_t hi = (uint32_t)((uint64_t)nr * (w + 1u) / CVS_PARTS);
        for (uint32_t r = lo; r < hi; r++) {
            const bm_cad_ray *ray = &rays[r];
            const bv3 org = b3(ray->org[0], ray->org[1], ray->org[2]);
            const bv3 dir = b3(ray->dir[0], ray->dir[1], ray->dir[2]);
            const float d_len = blen(dir);
            const bv3 d_hat = bsc(dir, 1.0f / d_len);
            const float ax = fabsf(d_hat.x), ay = fabsf(d_hat.y), az = fabsf(d_hat.z);
            const bv3 ref = (ax <= ay && ax <= az) ? b3(1, 0, 0) : ((ay <= az) ? b3(0, 1, 0) : b3(0, 0, 1));
            const bv3 c1 = bcross(d_hat, ref);
            const bv3 P1 = bsc(c1, 1.0f / blen(c1));
            const bv3 P2 = bcross(d_hat, P1);
            bm_cad_ray_hit best;
            memset(&best, 0, sizeof best);
            best.t = -1.0f; best.patch = BM_CAD_INVALID;
            float best_t = ray->tmax;
            uint32_t stack[64], ssp = 0u;
            stack[ssp++] = 0u;
            while (ssp > 0u) {
                const b_bvh_node *nd = &nodes[stack[--ssp]];
                float tl = 0.0f, tr = 0.0f;
                const int hl = b_slab_hit(ray->org, ray->dir, ray->tmin, best_t, nd->lmin, nd->lmax, &tl);
                const int hr = (nd->right != BM_CAD_INVALID) &&
                               b_slab_hit(ray->org, ray->dir, ray->tmin, best_t, nd->rmin, nd->rmax, &tr);
                if (hl && hr) {
                    if (tl <= tr) {
                        if (nd->lcount) {
                            b_ray_test_patch(d, nd->left, ctrl, ku, kv, sboxes, ray, org, dir, d_hat, d_len, P1, P2, &best, &best_t);
                            if (tr <= best_t) {
                                if (nd->rcount) b_ray_test_patch(d, nd->right, ctrl, ku, kv, sboxes, ray, org, dir, d_hat, d_len, P1, P2, &best, &best_t);
                                else if (ssp < 64u) stack[ssp++] = nd->right;
                            }
                        } else {
                            if (nd->rcount) {
                                if (ssp < 64u) stack[ssp++] = nd->left;
                                b_ray_test_patch(d, nd->right, ctrl, ku, kv, sboxes, ray, org, dir, d_hat, d_len, P1, P2, &best, &best_t);
                            } else if (ssp + 2u <= 64u) { stack[ssp++] = nd->right; stack[ssp++] = nd->left; }
                        }
                    } else {
                        if (nd->rcount) {
                            b_ray_test_patch(d, nd->right, ctrl, ku, kv, sboxes, ray, org, dir, d_hat, d_len, P1, P2, &best, &best_t);
                            if (tl <= best_t) {
                                if (nd->lcount) b_ray_test_patch(d, nd->left, ctrl, ku, kv, sboxes, ray, org, dir, d_hat, d_len, P1, P2, &best, &best_t);
                                else if (ssp < 64u) stack[ssp++] = nd->left;
                            }
                        } else {
                            if (nd->lcount) {
                                if (ssp < 64u) stack[ssp++] = nd->right;
                                b_ray_test_patch(d, nd->left, ctrl, ku, kv, sboxes, ray, org, dir, d_hat, d_len, P1, P2, &best, &best_t);
                            } else if (ssp + 2u <= 64u) { stack[ssp++] = nd->left; stack[ssp++] = nd->right; }
                        }
                    }
                } else if (hl) {
                    if (nd->lcount) b_ray_test_patch(d, nd->left, ctrl, ku, kv, sboxes, ray, org, dir, d_hat, d_len, P1, P2, &best, &best_t);
                    else if (ssp < 64u) stack[ssp++] = nd->left;
                } else if (hr) {
                    if (nd->rcount) b_ray_test_patch(d, nd->right, ctrl, ku, kv, sboxes, ray, org, dir, d_hat, d_len, P1, P2, &best, &best_t);
                    else if (ssp < 64u) stack[ssp++] = nd->right;
                }
            }
            hits[r] = best;
        }
    });
}

// ---------------------------------------------------------------------------
// Case 6 Baselines: Zero-malloc 10-core GCD CSG+MC & MPSGraph SDF + GCD MC
// ---------------------------------------------------------------------------

static void base_csg_mc_only_gcd(cad_vs_state *st, const float *sdf)
{
    const bm_cad_csg_desc *d = &st->csg_d;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t nbx = (nx + 7u) >> 3, nby = (ny + 7u) >> 3, nbz = (nz + 3u) >> 2;
    const uint32_t n_blk = nbx * nby * nbz;
    const size_t plane = (size_t)nx * ny;
    const float iso = d->iso_level;
    uint32_t *cell_meta = st->mc_cell_meta;
    uint32_t *blk_v = st->mc_blk_v, *blk_t = st->mc_blk_t;
    uint32_t *blk_voff = st->mc_blk_voff, *blk_toff = st->mc_blk_toff;

    dispatch_apply(CVS_PARTS, st->gcd_q, ^(size_t w) {
        const uint32_t lo = (uint32_t)((uint64_t)n_blk * w / CVS_PARTS);
        const uint32_t hi = (uint32_t)((uint64_t)n_blk * (w + 1u) / CVS_PARTS);
        for (uint32_t blk = lo; blk < hi; blk++) {
            const uint32_t bz = blk / (nbx * nby);
            const uint32_t rem = blk - bz * (nbx * nby);
            const uint32_t by = rem / nbx, bx = rem - by * nbx;
            const uint32_t x0 = bx << 3, y0 = by << 3, z0 = bz << 2;
            uint32_t lv = 0u, lt = 0u;
            for (uint32_t lz = 0u; lz < 4u; lz++) {
                const uint32_t gz = z0 + lz;
                if (gz >= nz) continue;
                for (uint32_t ly = 0u; ly < 8u; ly++) {
                    const uint32_t gy = y0 + ly;
                    if (gy >= ny) continue;
                    for (uint32_t lx = 0u; lx < 8u; lx++) {
                        const uint32_t gx = x0 + lx;
                        if (gx >= nx) continue;
                        const size_t vi = (size_t)gz * plane + (size_t)gy * nx + gx;
                        const float s0 = sdf[vi];
                        const uint32_t b0 = s0 < iso ? 1u : 0u;
                        uint32_t m3 = 0u;
                        if (gx + 1u < nx && ((sdf[vi + 1u] < iso ? 1u : 0u) != b0)) m3 |= 1u;
                        if (gy + 1u < ny && ((sdf[vi + nx] < iso ? 1u : 0u) != b0)) m3 |= 2u;
                        if (gz + 1u < nz && ((sdf[vi + plane] < iso ? 1u : 0u) != b0)) m3 |= 4u;
                        uint32_t cid = 0u;
                        if (gx + 1u < nx && gy + 1u < ny && gz + 1u < nz) {
                            cid |= b0;
                            if (sdf[vi + 1u] < iso) cid |= 2u;
                            if (sdf[vi + nx] < iso) cid |= 4u;
                            if (sdf[vi + nx + 1u] < iso) cid |= 8u;
                            if (sdf[vi + plane] < iso) cid |= 16u;
                            if (sdf[vi + plane + 1u] < iso) cid |= 32u;
                            if (sdf[vi + plane + nx] < iso) cid |= 64u;
                            if (sdf[vi + plane + nx + 1u] < iso) cid |= 128u;
                        }
                        const uint32_t nv = (m3 & 1u) + ((m3 >> 1) & 1u) + ((m3 >> 2) & 1u);
                        const uint32_t nt = g_bmc_cnt[cid];
                        cell_meta[vi] = cid | (m3 << 8) | (lv << 11) | (lt << 21);
                        lv += nv; lt += nt;
                    }
                }
            }
            blk_v[blk] = lv; blk_t[blk] = lt;
        }
    });

    uint32_t tv = 0u, tt = 0u;
    for (uint32_t blk = 0u; blk < n_blk; blk++) {
        blk_voff[blk] = tv; blk_toff[blk] = tt;
        tv += blk_v[blk]; tt += blk_t[blk];
    }
    st->b_cnt[0] = tv; st->b_cnt[1] = tt;
    if (tv > d->max_verts || tt > d->max_tris) return;

    const bm_cad_csg_op *ops = st->b_ops;
    const uint32_t n_ops = d->n_ops;
    const float ox = d->origin[0], oy = d->origin[1], oz = d->origin[2];
    const float hx = d->spacing[0], hy = d->spacing[1], hz = d->spacing[2];
    const float hmin = fminf(hx, fminf(hy, hz));
    float *verts = st->b_verts, *nrms = st->b_nrm;
    uint32_t *idx = st->b_idx;

    static const uint8_t k_own[12][4] = {
        {0,0,0,0},{0,1,0,0},{0,0,1,0},{0,1,1,0},
        {0,0,0,1},{1,0,0,1},{0,0,1,1},{1,0,1,1},
        {0,0,0,2},{1,0,0,2},{0,1,0,2},{1,1,0,2}
    };

    dispatch_apply(CVS_PARTS, st->gcd_q, ^(size_t w) {
        const uint32_t lo = (uint32_t)((uint64_t)n_blk * w / CVS_PARTS);
        const uint32_t hi = (uint32_t)((uint64_t)n_blk * (w + 1u) / CVS_PARTS);
        for (uint32_t blk = lo; blk < hi; blk++) {
            if (blk_v[blk] == 0u && blk_t[blk] == 0u) continue;
            const uint32_t bz = blk / (nbx * nby);
            const uint32_t rem = blk - bz * (nbx * nby);
            const uint32_t by = rem / nbx, bx = rem - by * nbx;
            const uint32_t x0 = bx << 3, y0 = by << 3, z0 = bz << 2;
            const uint32_t vb = blk_voff[blk], tb = blk_toff[blk];
            for (uint32_t lz = 0u; lz < 4u; lz++) {
                const uint32_t gz = z0 + lz;
                if (gz >= nz) continue;
                for (uint32_t ly = 0u; ly < 8u; ly++) {
                    const uint32_t gy = y0 + ly;
                    if (gy >= ny) continue;
                    for (uint32_t lx = 0u; lx < 8u; lx++) {
                        const uint32_t gx = x0 + lx;
                        if (gx >= nx) continue;
                        const size_t vi = (size_t)gz * plane + (size_t)gy * nx + gx;
                        const uint32_t meta = cell_meta[vi];
                        const uint32_t cid = meta & 255u;
                        const uint32_t m3 = (meta >> 8) & 7u;
                        if (m3 != 0u) {
                            uint32_t vid = vb + ((meta >> 11) & 1023u);
                            const float px = fmaf((float)gx, hx, ox);
                            const float py = fmaf((float)gy, hy, oy);
                            const float pz = fmaf((float)gz, hz, oz);
                            const float s0 = sdf[vi];
                            for (uint32_t ax = 0u; ax < 3u; ax++) {
                                if ((m3 & (1u << ax)) == 0u) continue;
                                const float p1x = px + (ax == 0u ? hx : 0.0f);
                                const float p1y = py + (ax == 1u ? hy : 0.0f);
                                const float p1z = pz + (ax == 2u ? hz : 0.0f);
                                const float s1 = ax == 0u ? sdf[vi + 1u] : (ax == 1u ? sdf[vi + nx] : sdf[vi + plane]);
                                float t0 = 0.0f, f0 = s0 - iso, t1 = 1.0f, f1 = s1 - iso;
                                const float df0 = f1 - f0;
                                float t = df0 != 0.0f ? bclamp(-f0 / df0, 0.0f, 1.0f) : 0.5f;
                                int stag = 0;
                                for (int it = 0; it < 10; it++) {
                                    const float mx = fmaf(t, p1x - px, px);
                                    const float my = fmaf(t, p1y - py, py);
                                    const float mz = fmaf(t, p1z - pz, pz);
                                    const float fm = b_eval_csg(n_ops, ops, mx, my, mz) - iso;
                                    if (fabsf(fm) <= 1.0e-4f * hmin) break;
                                    const int side = ((fm < 0.0f) == (f0 < 0.0f)) ? -1 : 1;
                                    if (side == -1) { t0 = t; f0 = fm; }
                                    else { t1 = t; f1 = fm; }
                                    if (side == stag) {
                                        t = 0.5f * (t0 + t1);
                                        stag = 0;
                                    } else {
                                        const float df = f1 - f0;
                                        t = df != 0.0f ? bclamp(t0 - f0 * (t1 - t0) / df, t0, t1) : 0.5f * (t0 + t1);
                                        stag = side;
                                    }
                                }
                                const float vx = fmaf(t, p1x - px, px);
                                const float vy = fmaf(t, p1y - py, py);
                                const float vz = fmaf(t, p1z - pz, pz);
                                const float eps = fmaxf(1.0e-3f * hmin, 1.0e-5f);
                                const float g_x = b_eval_csg(n_ops, ops, vx + eps, vy, vz) - b_eval_csg(n_ops, ops, vx - eps, vy, vz);
                                const float g_y = b_eval_csg(n_ops, ops, vx, vy + eps, vz) - b_eval_csg(n_ops, ops, vx, vy - eps, vz);
                                const float g_z = b_eval_csg(n_ops, ops, vx, vy, vz + eps) - b_eval_csg(n_ops, ops, vx, vy, vz - eps);
                                const float gl = sqrtf(g_x*g_x + g_y*g_y + g_z*g_z);
                                float *vo = verts + (size_t)vid * 4u;
                                vo[0] = vx; vo[1] = vy; vo[2] = vz; vo[3] = 0.0f;
                                float *no = nrms + (size_t)vid * 4u;
                                if (gl > 0.0f) { no[0] = g_x / gl; no[1] = g_y / gl; no[2] = g_z / gl; }
                                else { no[0] = no[1] = no[2] = 0.0f; }
                                no[3] = 0.0f;
                                vid++;
                            }
                        }
                        const uint32_t nt = g_bmc_cnt[cid];
                        if (nt > 0u) {
                            const uint32_t ti = tb + (meta >> 21);
                            for (uint32_t t = 0u; t < nt; t++) {
                                const size_t o = (size_t)(ti + t) * 3u;
                                for (uint32_t c = 0u; c < 3u; c++) {
                                    const uint32_t e = g_bmc_tbl[cid][t * 3u + c];
                                    const uint32_t ex = gx + k_own[e][0], ey = gy + k_own[e][1], ez = gz + k_own[e][2];
                                    const uint32_t ax = k_own[e][3];
                                    const uint32_t em = cell_meta[(size_t)ez * plane + (size_t)ey * nx + ex];
                                    const uint32_t em3 = (em >> 8) & 7u;
                                    const uint32_t elv = (em >> 11) & 1023u;
                                    const uint32_t eblk = ((ez >> 2) * nby + (ey >> 3)) * nbx + (ex >> 3);
                                    const uint32_t sub = ax == 0u ? 0u : (ax == 1u ? (em3 & 1u) : ((em3 & 1u) + ((em3 >> 1) & 1u)));
                                    idx[o + c] = blk_voff[eblk] + elv + sub;
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

static void base_csg_gcd(cad_vs_state *st)
{
    const bm_cad_csg_desc *d = &st->csg_d;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t plane = (size_t)nx * ny;
    float *sdf = (float *)st->b_sdf_buf.contents;
    const bm_cad_csg_op *ops = st->b_ops;
    const uint32_t n_ops = d->n_ops;
    const float ox = d->origin[0], oy = d->origin[1], oz = d->origin[2];
    const float hx = d->spacing[0], hy = d->spacing[1], hz = d->spacing[2];

    dispatch_apply(CVS_PARTS, st->gcd_q, ^(size_t w) {
        const uint32_t z0 = (uint32_t)((uint64_t)nz * w / CVS_PARTS);
        const uint32_t z1 = (uint32_t)((uint64_t)nz * (w + 1u) / CVS_PARTS);
        for (uint32_t iz = z0; iz < z1; iz++) {
            const float pz = fmaf((float)iz, hz, oz);
            for (uint32_t iy = 0u; iy < ny; iy++) {
                const float py = fmaf((float)iy, hy, oy);
                float *row = sdf + (size_t)iz * plane + (size_t)iy * nx;
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    const float px = fmaf((float)ix, hx, ox);
                    row[ix] = b_eval_csg(n_ops, ops, px, py, pz);
                }
            }
        }
    });
    base_csg_mc_only_gcd(st, sdf);
}

static void build_csg_mpsgraph(cad_vs_state *st, MPSGraph *g,
                               MPSGraphTensor * __strong *in_x,
                               MPSGraphTensor * __strong *in_y,
                               MPSGraphTensor * __strong *in_z,
                               NSArray<MPSGraphTensor *> * __strong *outs)
{
    const uint32_t nx = st->csg_d.nx, ny = st->csg_d.ny, nz = st->csg_d.nz;
    MPSGraphTensor *tx = [g placeholderWithShape:@[@1, @1, @(nx)] dataType:MPSDataTypeFloat32 name:@"x"];
    MPSGraphTensor *ty = [g placeholderWithShape:@[@1, @(ny), @1] dataType:MPSDataTypeFloat32 name:@"y"];
    MPSGraphTensor *tz = [g placeholderWithShape:@[@(nz), @1, @1] dataType:MPSDataTypeFloat32 name:@"z"];

    MPSGraphTensor *x2 = [g multiplicationWithPrimaryTensor:tx secondaryTensor:tx name:nil];
    MPSGraphTensor *y2 = [g multiplicationWithPrimaryTensor:ty secondaryTensor:ty name:nil];
    MPSGraphTensor *z2 = [g multiplicationWithPrimaryTensor:tz secondaryTensor:tz name:nil];
    MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];

    // Sphere(r = 0.78)
    MPSGraphTensor *xy2 = [g additionWithPrimaryTensor:x2 secondaryTensor:y2 name:nil];
    MPSGraphTensor *r_sph = [g squareRootWithTensor:[g additionWithPrimaryTensor:xy2 secondaryTensor:z2 name:nil] name:nil];
    MPSGraphTensor *d_sph = [g subtractionWithPrimaryTensor:r_sph secondaryTensor:[g constantWithScalar:0.78 dataType:MPSDataTypeFloat32] name:nil];

    // Rounded box(hx=0.56, hy=0.56, hz=0.56, r=0.10)
    MPSGraphTensor *hb = [g constantWithScalar:0.56 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ax = [g subtractionWithPrimaryTensor:[g absoluteWithTensor:tx name:nil] secondaryTensor:hb name:nil];
    MPSGraphTensor *ay = [g subtractionWithPrimaryTensor:[g absoluteWithTensor:ty name:nil] secondaryTensor:hb name:nil];
    MPSGraphTensor *az = [g subtractionWithPrimaryTensor:[g absoluteWithTensor:tz name:nil] secondaryTensor:hb name:nil];
    MPSGraphTensor *px = [g maximumWithPrimaryTensor:ax secondaryTensor:zero name:nil];
    MPSGraphTensor *py = [g maximumWithPrimaryTensor:ay secondaryTensor:zero name:nil];
    MPSGraphTensor *pz = [g maximumWithPrimaryTensor:az secondaryTensor:zero name:nil];
    MPSGraphTensor *out_b = [g squareRootWithTensor:
        [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:px secondaryTensor:px name:nil]
                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:py secondaryTensor:py name:nil] name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:pz secondaryTensor:pz name:nil] name:nil] name:nil];
    MPSGraphTensor *in_b = [g minimumWithPrimaryTensor:[g maximumWithPrimaryTensor:ax secondaryTensor:[g maximumWithPrimaryTensor:ay secondaryTensor:az name:nil] name:nil]
                                       secondaryTensor:zero name:nil];
    MPSGraphTensor *d_box = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:out_b secondaryTensor:in_b name:nil]
                                            secondaryTensor:[g constantWithScalar:0.10 dataType:MPSDataTypeFloat32] name:nil];

    // Smooth union(k = 0.14)
    MPSGraphTensor *k_sm = [g constantWithScalar:0.14 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *h_sm = [g divisionWithPrimaryTensor:
        [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:k_sm secondaryTensor:[g absoluteWithTensor:[g subtractionWithPrimaryTensor:d_sph secondaryTensor:d_box name:nil] name:nil] name:nil]
                    secondaryTensor:zero name:nil]
        secondaryTensor:k_sm name:nil];
    MPSGraphTensor *d_su = [g subtractionWithPrimaryTensor:[g minimumWithPrimaryTensor:d_sph secondaryTensor:d_box name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:h_sm secondaryTensor:h_sm name:nil]
                                                                              secondaryTensor:[g constantWithScalar:0.14 * 0.25 dataType:MPSDataTypeFloat32] name:nil] name:nil];

    // 3 orthogonal bore cylinders (r = 0.30, hh = 1.5)
    MPSGraphTensor *cr = [g constantWithScalar:0.30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ch = [g constantWithScalar:1.50 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *absx = [g absoluteWithTensor:tx name:nil];
    MPSGraphTensor *absy = [g absoluteWithTensor:ty name:nil];
    MPSGraphTensor *absz = [g absoluteWithTensor:tz name:nil];

    // Cyl Z: r(x, y), h(z)
    MPSGraphTensor *cz_r = [g subtractionWithPrimaryTensor:[g squareRootWithTensor:xy2 name:nil] secondaryTensor:cr name:nil];
    MPSGraphTensor *cz_h = [g subtractionWithPrimaryTensor:absz secondaryTensor:ch name:nil];
    MPSGraphTensor *cz_mr = [g maximumWithPrimaryTensor:cz_r secondaryTensor:zero name:nil];
    MPSGraphTensor *cz_mh = [g maximumWithPrimaryTensor:cz_h secondaryTensor:zero name:nil];
    MPSGraphTensor *d_cz = [g additionWithPrimaryTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cz_mr secondaryTensor:cz_mr name:nil]
                                                                                              secondaryTensor:[g multiplicationWithPrimaryTensor:cz_mh secondaryTensor:cz_mh name:nil] name:nil] name:nil]
                                        secondaryTensor:[g minimumWithPrimaryTensor:[g maximumWithPrimaryTensor:cz_r secondaryTensor:cz_h name:nil] secondaryTensor:zero name:nil] name:nil];
    // Cyl X: r(z, y), h(x)
    MPSGraphTensor *zy2 = [g additionWithPrimaryTensor:z2 secondaryTensor:y2 name:nil];
    MPSGraphTensor *cx_r = [g subtractionWithPrimaryTensor:[g squareRootWithTensor:zy2 name:nil] secondaryTensor:cr name:nil];
    MPSGraphTensor *cx_h = [g subtractionWithPrimaryTensor:absx secondaryTensor:ch name:nil];
    MPSGraphTensor *cx_mr = [g maximumWithPrimaryTensor:cx_r secondaryTensor:zero name:nil];
    MPSGraphTensor *cx_mh = [g maximumWithPrimaryTensor:cx_h secondaryTensor:zero name:nil];
    MPSGraphTensor *d_cx = [g additionWithPrimaryTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cx_mr secondaryTensor:cx_mr name:nil]
                                                                                              secondaryTensor:[g multiplicationWithPrimaryTensor:cx_mh secondaryTensor:cx_mh name:nil] name:nil] name:nil]
                                        secondaryTensor:[g minimumWithPrimaryTensor:[g maximumWithPrimaryTensor:cx_r secondaryTensor:cx_h name:nil] secondaryTensor:zero name:nil] name:nil];
    // Cyl Y: r(x, z), h(y)
    MPSGraphTensor *xz2 = [g additionWithPrimaryTensor:x2 secondaryTensor:z2 name:nil];
    MPSGraphTensor *cy_r = [g subtractionWithPrimaryTensor:[g squareRootWithTensor:xz2 name:nil] secondaryTensor:cr name:nil];
    MPSGraphTensor *cy_h = [g subtractionWithPrimaryTensor:absy secondaryTensor:ch name:nil];
    MPSGraphTensor *cy_mr = [g maximumWithPrimaryTensor:cy_r secondaryTensor:zero name:nil];
    MPSGraphTensor *cy_mh = [g maximumWithPrimaryTensor:cy_h secondaryTensor:zero name:nil];
    MPSGraphTensor *d_cy = [g additionWithPrimaryTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cy_mr secondaryTensor:cy_mr name:nil]
                                                                                              secondaryTensor:[g multiplicationWithPrimaryTensor:cy_mh secondaryTensor:cy_mh name:nil] name:nil] name:nil]
                                        secondaryTensor:[g minimumWithPrimaryTensor:[g maximumWithPrimaryTensor:cy_r secondaryTensor:cy_h name:nil] secondaryTensor:zero name:nil] name:nil];

    MPSGraphTensor *d1 = [g maximumWithPrimaryTensor:d_su secondaryTensor:[g negativeWithTensor:d_cz name:nil] name:nil];
    MPSGraphTensor *d2 = [g maximumWithPrimaryTensor:d1 secondaryTensor:[g negativeWithTensor:d_cx name:nil] name:nil];
    MPSGraphTensor *df = [g maximumWithPrimaryTensor:d2 secondaryTensor:[g negativeWithTensor:d_cy name:nil] name:nil];

    *in_x = tx; *in_y = ty; *in_z = tz;
    *outs = @[df];
}


// ---------------------------------------------------------------------------
// Candidate execution, verification, corruption, and timing
// ---------------------------------------------------------------------------

static const char *cand_name(cvs_cand c)
{
    switch (c) {
    case CC_GCD10: return "gcd.10T";
    case CC_VFORCE_GCD10: return "vforce.gcd10";
    case CC_MPSG_EX_L1: return "mpsg.exL1";
    case CC_MPSG_EX_L1_EV: return "mpsg.exL1.ev";
    case CC_MPSG_EX_L0: return "mpsg.exL0";
    case CC_MPSG_EX_L0_EV: return "mpsg.exL0.ev";
    case CC_MPSG_L1: return "mpsg.L1";
    case CC_MPSG_L1_EV: return "mpsg.L1.ev";
    case CC_MPSG_L0: return "mpsg.L0";
    case CC_MPSG_L0_EV: return "mpsg.L0.ev";
    }
    return "gcd.10T";
}

static bm_status run_ours_once(cad_vs_state *st)
{
    switch (st->kind) {
    case CVS_CURVE:
        return bm_gpu_cad_curve_eval_f32(
            st->ctx, &st->curve_d, (__bridge void *)st->ctrl_buf,
            (__bridge void *)st->ku_buf, (__bridge void *)st->u_buf, NULL,
            (__bridge void *)st->o_pos, (__bridge void *)st->o_d1,
            (__bridge void *)st->o_d2, (__bridge void *)st->o_tan,
            (__bridge void *)st->o_kap, (__bridge void *)st->o_tau, NULL, NULL);
    case CVS_SURF:
        return bm_gpu_cad_surf_eval_f32(
            st->ctx, &st->surf_d, (__bridge void *)st->ctrl_buf,
            (__bridge void *)st->ku_buf, (__bridge void *)st->kv_buf,
            (__bridge void *)st->uv_buf, NULL, (__bridge void *)st->o_pos,
            (__bridge void *)st->o_nrm, NULL, NULL, NULL, NULL, NULL,
            (__bridge void *)st->o_ff, (__bridge void *)st->o_curv, NULL, NULL);
    case CVS_TESS:
        return bm_gpu_cad_surf_tessellate_f32(
            st->ctx, &st->tess_d, (__bridge void *)st->ctrl_buf,
            (__bridge void *)st->ku_buf, (__bridge void *)st->kv_buf,
            (__bridge void *)st->o_verts, (__bridge void *)st->o_nrm,
            (__bridge void *)st->o_uvs, (__bridge void *)st->o_idx,
            (__bridge void *)st->o_pdivs, (__bridge void *)st->o_cnt, NULL, NULL);
    case CVS_CLOSEST:
        return bm_gpu_cad_closest_point_f32(
            st->ctx, &st->cp_d, (__bridge void *)st->ctrl_buf,
            (__bridge void *)st->ku_buf, (__bridge void *)st->kv_buf,
            (__bridge void *)st->q_buf, NULL, (__bridge void *)st->o_uv,
            (__bridge void *)st->o_pos, (__bridge void *)st->o_nrm,
            (__bridge void *)st->o_pout, (__bridge void *)st->o_iters, NULL, NULL);
    case CVS_RAY:
        return bm_gpu_cad_ray_nurbs_f32(
            st->ctx, &st->ray_d, (__bridge void *)st->ctrl_buf,
            (__bridge void *)st->ku_buf, (__bridge void *)st->kv_buf,
            (__bridge void *)st->rays_buf, (__bridge void *)st->o_hits, NULL, NULL);
    case CVS_CSG:
        return bm_gpu_cad_csg_sdf_mc_f32(
            st->ctx, &st->csg_d, (__bridge void *)st->ops_buf,
            (__bridge void *)st->o_sdf, (__bridge void *)st->o_verts,
            (__bridge void *)st->o_nrm, (__bridge void *)st->o_idx,
            (__bridge void *)st->o_cnt, NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_mpsg_once(cad_vs_state *st, cvs_cand cand)
{
    @autoreleasepool {
        const int use_ev = (cand == CC_MPSG_EX_L1_EV || cand == CC_MPSG_EX_L0_EV ||
                            cand == CC_MPSG_L1_EV || cand == CC_MPSG_L0_EV);
        const int is_ex = (cand == CC_MPSG_EX_L1 || cand == CC_MPSG_EX_L1_EV ||
                           cand == CC_MPSG_EX_L0 || cand == CC_MPSG_EX_L0_EV);
        const int is_l1 = (cand == CC_MPSG_EX_L1 || cand == CC_MPSG_EX_L1_EV ||
                           cand == CC_MPSG_L1 || cand == CC_MPSG_L1_EV);
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_cvs_queue];
        if (mcb == nil) return BM_ERR_METAL;
        if (st->kind == CVS_SURF) {
            if (is_ex) {
                MPSGraphExecutable *ex = is_l1 ? st->mpsg_ex_l1 : st->mpsg_ex_l0;
                if (ex == nil) return BM_ERR_METAL;
                [ex encodeToCommandBuffer:mcb
                              inputsArray:@[st->mtd_in0, st->mtd_in1]
                             resultsArray:@[st->mtd_out0, st->mtd_out1, st->mtd_out2, st->mtd_out3]
                      executionDescriptor:nil];
            } else {
                MPSGraph *g = is_l1 ? st->mpsg_l1 : st->mpsg_l0;
                MPSGraphTensor *p0 = is_l1 ? st->mt_in0 : st->mt_in0_l0;
                MPSGraphTensor *p1 = is_l1 ? st->mt_in1 : st->mt_in1_l0;
                NSArray<MPSGraphTensor *> *outs = is_l1 ? st->mt_outs_l1 : st->mt_outs_l0;
                if (g == nil) return BM_ERR_METAL;
                MPSGraphExecutionDescriptor *ed = [[MPSGraphExecutionDescriptor alloc] init];
                MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
                cd.optimizationLevel = is_l1 ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
                ed.compilationDescriptor = cd;
                [g encodeToCommandBuffer:mcb
                                   feeds:@{p0 : st->mtd_in0, p1 : st->mtd_in1}
                        targetOperations:nil
                       resultsDictionary:@{outs[0] : st->mtd_out0, outs[1] : st->mtd_out1,
                                           outs[2] : st->mtd_out2, outs[3] : st->mtd_out3}
                     executionDescriptor:ed];
            }
            return wait_cb_cvs(mcb.commandBuffer, use_ev);
        } else if (st->kind == CVS_CSG) {
            if (is_ex) {
                MPSGraphExecutable *ex = is_l1 ? st->mpsg_ex_l1 : st->mpsg_ex_l0;
                if (ex == nil) return BM_ERR_METAL;
                [ex encodeToCommandBuffer:mcb
                              inputsArray:@[st->mtd_in0, st->mtd_in1, st->mtd_in2]
                             resultsArray:@[st->mtd_out0]
                      executionDescriptor:nil];
            } else {
                MPSGraph *g = is_l1 ? st->mpsg_l1 : st->mpsg_l0;
                MPSGraphTensor *p0 = is_l1 ? st->mt_in0 : st->mt_in0_l0;
                MPSGraphTensor *p1 = is_l1 ? st->mt_in1 : st->mt_in1_l0;
                MPSGraphTensor *p2 = is_l1 ? st->mt_in2 : st->mt_in2_l0;
                NSArray<MPSGraphTensor *> *outs = is_l1 ? st->mt_outs_l1 : st->mt_outs_l0;
                if (g == nil) return BM_ERR_METAL;
                MPSGraphExecutionDescriptor *ed = [[MPSGraphExecutionDescriptor alloc] init];
                MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
                cd.optimizationLevel = is_l1 ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
                ed.compilationDescriptor = cd;
                [g encodeToCommandBuffer:mcb
                                   feeds:@{p0 : st->mtd_in0, p1 : st->mtd_in1, p2 : st->mtd_in2}
                        targetOperations:nil
                       resultsDictionary:@{outs[0] : st->mtd_out0}
                     executionDescriptor:ed];
            }
            bm_status s = wait_cb_cvs(mcb.commandBuffer, use_ev);
            if (s != BM_OK) return s;
            base_csg_mc_only_gcd(st, (const float *)st->b_sdf_buf.contents);
            return BM_OK;
        }
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(cad_vs_state *st, cvs_cand cand)
{
    switch (st->kind) {
    case CVS_CURVE:
        base_curve_gcd(st, cand == CC_VFORCE_GCD10);
        return BM_OK;
    case CVS_SURF:
        if (cand == CC_GCD10) { base_surf_gcd(st); return BM_OK; }
        return run_mpsg_once(st, cand);
    case CVS_TESS:
        base_tess_gcd(st);
        return BM_OK;
    case CVS_CLOSEST:
        base_cp_gcd(st);
        return BM_OK;
    case CVS_RAY:
        base_ray_gcd(st);
        return BM_OK;
    case CVS_CSG:
        if (cand == CC_GCD10) { base_csg_gcd(st); return BM_OK; }
        return run_mpsg_once(st, cand);
    }
    return BM_ERR_ARG;
}

static void corrupt_side(cad_vs_state *st, int side)
{
    if (side == VS_OURS) {
        switch (st->kind) {
        case CVS_CURVE:
        case CVS_SURF:
        case CVS_CLOSEST:
            ((float *)st->o_pos.contents)[0] = NAN;
            break;
        case CVS_TESS:
            ((float *)st->o_verts.contents)[0] = NAN;
            break;
        case CVS_RAY: {
            bm_cad_ray_hit *h = (bm_cad_ray_hit *)st->o_hits.contents;
            h[0].t = NAN; h[0].patch = 0u;
            break;
        }
        case CVS_CSG:
            ((float *)st->o_sdf.contents)[0] = NAN;
            ((float *)st->o_verts.contents)[0] = NAN;
            break;
        }
    } else {
        switch (st->kind) {
        case CVS_CURVE:
        case CVS_CLOSEST:
            st->b_pos[0] = NAN;
            break;
        case CVS_SURF:
            if (st->base_cand == CC_GCD10) st->b_pos[0] = NAN;
            else ((float *)st->m_out0.contents)[0] = NAN;
            break;
        case CVS_TESS:
            st->b_verts[0] = NAN;
            break;
        case CVS_RAY:
            st->b_hits[0].t = NAN; st->b_hits[0].patch = 0u;
            break;
        case CVS_CSG:
            ((float *)st->b_sdf_buf.contents)[0] = NAN;
            st->b_verts[0] = NAN;
            break;
        }
    }
}

static int verify_side(cad_vs_state *st, int side, cvs_cand cand, char *out,
                       size_t sz)
{
    switch (st->kind) {
    case CVS_CURVE: {
        const float *pos = side == VS_OURS ? (const float *)st->o_pos.contents : st->b_pos;
        const float *kap = side == VS_OURS ? (const float *)st->o_kap.contents : st->b_kap;
        const float *tau = side == VS_OURS ? (const float *)st->o_tau.contents : st->b_tau;
        const uint32_t ne = st->curve_d.n_eval, nc = st->curve_d.n_ctrl, p = st->curve_d.degree;
        const uint32_t per = ne / st->curve_d.n_curves;
        // Audit 1024 stratified points including index 0 (catches --corrupt!)
        const uint32_t step = ne > 1024u ? (ne / 1024u) : 1u;
        double ep = 0.0, np = 0.0, ek = 0.0, nk = 0.0;
        for (uint32_t k = 0u; k < ne; k += step) {
            if (!isfinite(pos[k*4]) || !isfinite(pos[k*4+1]) || !isfinite(pos[k*4+2]) ||
                !isfinite(kap[k]) || !isfinite(tau[k])) {
                snprintf(out, sz, "nonfinite at k=%u", k);
                return 0;
            }
            const uint32_t cid = k / per;
            const float *cp = st->b_ctrl + (size_t)cid * nc * 4u;
            const float u = st->b_u[k];
            const uint32_t sp = b_find_span(nc, p, u, st->b_ku);
            float ders[4][8]; b_basis_ders(sp, u, p, 3u, st->b_ku, ders);
            double A[4][4] = {{0}};
            for (uint32_t j = 0u; j <= p; j++) {
                const float *q = cp + (size_t)(sp - p + j) * 4u;
                double w = q[3];
                for (uint32_t d = 0u; d < 4u; d++) {
                    double b = ders[d][j];
                    A[d][0] += b * q[0] * w; A[d][1] += b * q[1] * w;
                    A[d][2] += b * q[2] * w; A[d][3] += b * w;
                }
            }
            double C0[3], C1[3], C2[3];
            for (int c = 0; c < 3; c++) {
                C0[c] = A[0][c] / A[0][3];
                C1[c] = (A[1][c] - A[1][3] * C0[c]) / A[0][3];
                C2[c] = (A[2][c] - 2.0 * A[1][3] * C1[c] - A[2][3] * C0[c]) / A[0][3];
                double d = pos[k*4+c] - C0[c]; ep += d*d; np += C0[c]*C0[c];
            }
            double cx = C1[1]*C2[2]-C1[2]*C2[1], cy = C1[2]*C2[0]-C1[0]*C2[2], cz = C1[0]*C2[1]-C1[1]*C2[0];
            double sp1 = sqrt(C1[0]*C1[0]+C1[1]*C1[1]+C1[2]*C1[2]);
            double rk = sqrt(cx*cx+cy*cy+cz*cz) / (sp1*sp1*sp1);
            double dk = kap[k] - rk; ek += dk*dk; nk += rk*rk;
        }
        const double rp = sqrt(ep / fmax(np, 1e-30));
        const double rk = sqrt(ek / fmax(nk, 1e-30));
        snprintf(out, sz, "pos_l2=%.2e kap_l2=%.2e", rp, rk);
        return (rp < 1e-4 && rk < 5e-4);
    }
    case CVS_SURF: {
        const int use_m = (side == VS_BASE && cand != CC_GCD10);
        const float *pos = side == VS_OURS ? (const float *)st->o_pos.contents
                                           : (use_m ? (const float *)st->m_out0.contents : st->b_pos);
        const float *nrm = side == VS_OURS ? (const float *)st->o_nrm.contents
                                           : (use_m ? (const float *)st->m_out1.contents : st->b_nrm);
        const float *curv = side == VS_OURS ? (const float *)st->o_curv.contents
                                            : (use_m ? (const float *)st->m_out3.contents : st->b_curv);
        const uint32_t ne = st->surf_d.n_eval, np = st->surf_d.n_patches;
        const uint32_t nuc = st->surf_d.nu_ctrl, nvc = st->surf_d.nv_ctrl;
        const uint32_t pu = st->surf_d.deg_u, pv = st->surf_d.deg_v;
        const uint32_t per = ne / np;
        const uint32_t step = ne > 1024u ? (ne / 1024u) : 1u;
        double ep = 0.0, np2 = 0.0, ec = 0.0, nc2 = 0.0;
        for (uint32_t k = 0u; k < ne; k += step) {
            if (!isfinite(pos[k*4]) || !isfinite(pos[k*4+1]) || !isfinite(pos[k*4+2]) ||
                !isfinite(nrm[k*4]) || !isfinite(curv[k*4]) || !isfinite(curv[k*4+1])) {
                snprintf(out, sz, "nonfinite at k=%u", k);
                return 0;
            }
            const uint32_t pid = k / per;
            const float *cp = st->b_ctrl + (size_t)pid * nuc * nvc * 4u;
            bv3 rP, rN; float rC[4];
            b_eval_surf(nuc, nvc, pu, pv, cp, st->b_ku, st->b_kv,
                        st->b_uv_in[k*2], st->b_uv_in[k*2+1], 2u, &rP,
                        NULL, NULL, NULL, NULL, NULL, &rN, NULL, rC);
            double d0 = pos[k*4]-rP.x, d1 = pos[k*4+1]-rP.y, d2 = pos[k*4+2]-rP.z;
            ep += d0*d0 + d1*d1 + d2*d2;
            np2 += (double)rP.x*rP.x + (double)rP.y*rP.y + (double)rP.z*rP.z;
            double c0 = curv[k*4]-rC[0], c1 = curv[k*4+1]-rC[1];
            ec += c0*c0 + c1*c1; nc2 += (double)rC[0]*rC[0] + (double)rC[1]*rC[1];
        }
        const double rp = sqrt(ep / fmax(np2, 1e-30));
        const double rc = sqrt(ec / fmax(nc2, 1e-30));
        snprintf(out, sz, "pos_l2=%.2e curv_l2=%.2e", rp, rc);
        return (rp < 1e-4 && rc < 5e-4);
    }
    case CVS_TESS: {
        const float *verts = side == VS_OURS ? (const float *)st->o_verts.contents : st->b_verts;
        const float *nrms = side == VS_OURS ? (const float *)st->o_nrm.contents : st->b_nrm;
        const uint32_t *idx = side == VS_OURS ? (const uint32_t *)st->o_idx.contents : st->b_idx;
        const uint32_t *cnt = side == VS_OURS ? (const uint32_t *)st->o_cnt.contents : st->b_cnt;
        const uint32_t nv = cnt[0], nt = cnt[1];
        if (nv == 0u || nt == 0u || nv > st->tess_d.max_verts || nt > st->tess_d.max_tris) {
            snprintf(out, sz, "bad counts (%u,%u)", nv, nt);
            return 0;
        }
        const uint32_t vstep = nv > 2048u ? (nv / 2048u) : 1u;
        for (uint32_t k = 0u; k < nv; k += vstep) {
            const float *v = verts + (size_t)k * 4u, *n = nrms + (size_t)k * 4u;
            if (!isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[2]) ||
                !isfinite(n[0]) || !isfinite(n[1]) || !isfinite(n[2])) {
                snprintf(out, sz, "nonfinite vert %u", k);
                return 0;
            }
            const float nl = sqrtf(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
            if (fabsf(nl - 1.0f) > 1e-3f) {
                snprintf(out, sz, "bad normal len %.3g at %u", (double)nl, k);
                return 0;
            }
        }
        const uint32_t tstep = nt > 2048u ? (nt / 2048u) : 1u;
        for (uint32_t t = 0u; t < nt; t += tstep) {
            const uint32_t i0 = idx[t*3], i1 = idx[t*3+1], i2 = idx[t*3+2];
            if (i0 >= nv || i1 >= nv || i2 >= nv || i0 == i1 || i1 == i2 || i0 == i2) {
                snprintf(out, sz, "bad tri %u", t);
                return 0;
            }
        }
        snprintf(out, sz, "verts=%u tris=%u", nv, nt);
        return 1;
    }
    case CVS_CLOSEST: {
        const float *uv = side == VS_OURS ? (const float *)st->o_uv.contents : st->b_uv_out;
        const float *pos = side == VS_OURS ? (const float *)st->o_pos.contents : st->b_pos;
        const uint32_t *pout = side == VS_OURS ? (const uint32_t *)st->o_pout.contents : st->b_pout;
        const uint32_t nq = st->cp_d.n_queries;
        const uint32_t nuc = st->cp_d.nu_ctrl, nvc = st->cp_d.nv_ctrl;
        const uint32_t pu = st->cp_d.deg_u, pv = st->cp_d.deg_v;
        const uint32_t step = nq > 1024u ? (nq / 1024u) : 1u;
        double max_res = 0.0, max_kkt = 0.0;
        for (uint32_t k = 0u; k < nq; k += step) {
            const float *p = pos + (size_t)k * 4u;
            const uint32_t pid = pout[k];
            if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]) || !isfinite(p[3]) ||
                pid >= st->cp_d.n_patches) {
                snprintf(out, sz, "invalid cp at k=%u", k);
                return 0;
            }
            const float *cp = st->b_ctrl + (size_t)pid * nuc * nvc * 4u;
            bv3 S, Su, Sv;
            b_eval_surf(nuc, nvc, pu, pv, cp, st->b_ku, st->b_kv,
                        uv[k*2], uv[k*2+1], 1u, &S, &Su, &Sv,
                        NULL, NULL, NULL, NULL, NULL, NULL);
            const double pe = sqrt(pow(S.x-p[0],2)+pow(S.y-p[1],2)+pow(S.z-p[2],2));
            max_res = fmax(max_res, pe);
            const double rx = S.x - st->b_q[k*4], ry = S.y - st->b_q[k*4+1], rz = S.z - st->b_q[k*4+2];
            const double gu = rx*Su.x + ry*Su.y + rz*Su.z;
            const double gv = rx*Sv.x + ry*Sv.y + rz*Sv.z;
            if (uv[k*2] > 1e-3f && uv[k*2] < 1.0f - 1e-3f) max_kkt = fmax(max_kkt, fabs(gu));
            if (uv[k*2+1] > 1e-3f && uv[k*2+1] < 1.0f - 1e-3f) max_kkt = fmax(max_kkt, fabs(gv));
        }
        snprintf(out, sz, "surf_err=%.2e kkt=%.2e", max_res, max_kkt);
        return (max_res < 1e-4 && max_kkt < 5e-3);
    }
    case CVS_RAY: {
        const bm_cad_ray_hit *hits =
            side == VS_OURS ? (const bm_cad_ray_hit *)st->o_hits.contents : st->b_hits;
        const uint32_t nr = st->ray_d.n_rays;
        const uint32_t nuc = st->ray_d.nu_ctrl, nvc = st->ray_d.nv_ctrl;
        const uint32_t pu = st->ray_d.deg_u, pv = st->ray_d.deg_v;
        const uint32_t step = nr > 1024u ? (nr / 1024u) : 1u;
        uint32_t nh = 0u;
        double max_res = 0.0;
        for (uint32_t r = 0u; r < nr; r += step) {
            const bm_cad_ray_hit *h = &hits[r];
            if (h->patch == BM_CAD_INVALID) continue;
            if (h->patch >= st->ray_d.n_patches || !isfinite(h->t) ||
                !isfinite(h->pos[0]) || !isfinite(h->pos[1]) || !isfinite(h->pos[2])) {
                snprintf(out, sz, "invalid hit at r=%u", r);
                return 0;
            }
            nh++;
            const bm_cad_ray *ray = &st->b_rays[r];
            const float *cp = st->b_ctrl + (size_t)h->patch * nuc * nvc * 4u;
            bv3 S;
            b_eval_surf(nuc, nvc, pu, pv, cp, st->b_ku, st->b_kv, h->uv[0], h->uv[1], 0u,
                        &S, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
            const double rx = ray->org[0] + h->t * ray->dir[0] - S.x;
            const double ry = ray->org[1] + h->t * ray->dir[1] - S.y;
            const double rz = ray->org[2] + h->t * ray->dir[2] - S.z;
            max_res = fmax(max_res, sqrt(rx*rx + ry*ry + rz*rz));
        }
        snprintf(out, sz, "hits=%u res=%.2e", nh, max_res);
        return (nh > 0u && max_res < 5e-4);
    }
    case CVS_CSG: {
        const float *sdf = side == VS_OURS ? (const float *)st->o_sdf.contents
                                           : (const float *)st->b_sdf_buf.contents;
        const float *verts = side == VS_OURS ? (const float *)st->o_verts.contents : st->b_verts;
        const float *nrms = side == VS_OURS ? (const float *)st->o_nrm.contents : st->b_nrm;
        const uint32_t *cnt = side == VS_OURS ? (const uint32_t *)st->o_cnt.contents : st->b_cnt;
        const bm_cad_csg_desc *d = &st->csg_d;
        const uint32_t nv = cnt[0], nt = cnt[1];
        if (nv == 0u || nt == 0u || nv > d->max_verts || nt > d->max_tris) {
            snprintf(out, sz, "bad counts (%u,%u)", nv, nt);
            return 0;
        }
        const size_t ntot = (size_t)d->nx * d->ny * d->nz;
        const size_t sstep = ntot > 2048u ? (ntot / 2048u) : 1u;
        double max_se = 0.0;
        for (size_t vi = 0u; vi < ntot; vi += sstep) {
            if (!isfinite(sdf[vi])) { snprintf(out, sz, "nonfinite sdf %zu", vi); return 0; }
            const uint32_t iz = (uint32_t)(vi / ((size_t)d->nx * d->ny));
            const uint32_t rem = (uint32_t)(vi - (size_t)iz * d->nx * d->ny);
            const uint32_t iy = rem / d->nx, ix = rem - iy * d->nx;
            const float ex = b_eval_csg(d->n_ops, st->b_ops,
                                        d->origin[0] + ix * d->spacing[0],
                                        d->origin[1] + iy * d->spacing[1],
                                        d->origin[2] + iz * d->spacing[2]);
            max_se = fmax(max_se, fabs((double)sdf[vi] - (double)ex));
        }
        const uint32_t vstep = nv > 2048u ? (nv / 2048u) : 1u;
        double max_zc = 0.0;
        const float h = d->spacing[0];
        for (uint32_t v = 0u; v < nv; v += vstep) {
            const float *vp = verts + (size_t)v * 4u, *np = nrms + (size_t)v * 4u;
            if (!isfinite(vp[0]) || !isfinite(vp[1]) || !isfinite(vp[2]) ||
                !isfinite(np[0]) || !isfinite(np[1]) || !isfinite(np[2])) {
                snprintf(out, sz, "nonfinite vert %u", v);
                return 0;
            }
            const float sv = b_eval_csg(d->n_ops, st->b_ops, vp[0], vp[1], vp[2]);
            max_zc = fmax(max_zc, fabs((double)sv));
        }
        snprintf(out, sz, "sdf=%.2e zc=%.2e v=%u t=%u", max_se, max_zc, nv, nt);
        return (max_se < 1e-4 && max_zc < 2e-3 * h);
    }
    }
    return 0;
}

static bm_status cad_vs_sample(void *vp, int side, uint32_t calls, uint64_t *ns)
{
    cad_vs_state *st = (cad_vs_state *)vp;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void add_trial_str(char *buf, size_t sz, const char *name, double ns,
                          int ok)
{
    const size_t len = strlen(buf);
    if (len + 40u >= sz) return;
    if (ok) {
        snprintf(buf + len, sz - len, "%s%s=%.4g", len ? " " : "", name,
                 cvs_shown_4g(ns));
    } else {
        snprintf(buf + len, sz - len, "%s%s=fail", len ? " " : "", name);
    }
}

bm_status vs_cad_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    if (request == NULL || request->name == NULL) return BM_ERR_ARG;
    for (int i = 0; i < request->dim_count; i++) {
        if (request->dims[i] == 0u ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
            snprintf(message, message_size, "dimension out of range");
            return BM_ERR_RANGE;
        }
    }

    cvs_case kind;
    bm_cad_mode mode = BM_CAD_HETERO;
    if (strcmp(request->name, "cad.hetero.curve_eval.f32") == 0) {
        kind = CVS_CURVE; mode = BM_CAD_HETERO;
    } else if (strcmp(request->name, "cad.hetero.surf_eval.f32") == 0) {
        kind = CVS_SURF; mode = BM_CAD_HETERO;
    } else if (strcmp(request->name, "gpu.cad.surf_tessellate.f32") == 0) {
        kind = CVS_TESS; mode = BM_CAD_GPU;
    } else if (strcmp(request->name, "cad.hetero.closest_point.f32") == 0) {
        kind = CVS_CLOSEST; mode = BM_CAD_HETERO;
    } else if (strcmp(request->name, "cad.hetero.ray_nurbs.f32") == 0) {
        kind = CVS_RAY; mode = BM_CAD_HETERO;
    } else if (strcmp(request->name, "gpu.cad.csg_sdf_mc.f32") == 0) {
        kind = CVS_CSG; mode = BM_CAD_GPU;
    } else {
        snprintf(message, message_size, "unknown cad case: %s", request->name);
        return BM_ERR_ARG;
    }

    bm_status ms = open_cvs_metal(message, message_size);
    if (ms != BM_OK) return ms;
    bmc_init_tables();

    cad_vs_state *st = (cad_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->gcd_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    ms = bm_gpu_cad_create((__bridge void *)g_cvs_dev,
                           (__bridge void *)g_cvs_queue, mode, &st->ctx,
                           message, message_size);
    if (ms != BM_OK) { cad_vs_release(st); return ms; }

    uint64_t rng = 161001ull + (uint64_t)kind * 997ull;
    uint64_t mem_bytes = 0ull;
    double bytes = 0.0, flops = 0.0;
    cvs_cand cands[10];
    int ncands = 0;

    @autoreleasepool {
        if (kind == CVS_CURVE) {
            if (request->dim_count != 2) {
                snprintf(message, message_size, "curve_eval expects NxP");
                cad_vs_release(st); return BM_ERR_ARG;
            }
            const uint32_t ne = (uint32_t)request->dims[0];
            const uint32_t deg = (uint32_t)request->dims[1];
            if (deg == 0u || deg > BM_CAD_MAX_DEGREE || ne > BM_CAD_MAX_EVALS) {
                snprintf(message, message_size, "curve_eval size out of range");
                cad_vs_release(st); return BM_ERR_RANGE;
            }
            uint32_t ncurv = 64u;
            while (ncurv > 1u && (ne % ncurv) != 0u) ncurv >>= 1;
            const uint32_t nc = deg + 8u;
            const uint32_t nk = nc + deg + 1u;
            mem_bytes = (uint64_t)ne * (4ull + 16ull*4ull + 4ull*2ull) * 2ull +
                        (uint64_t)ncurv * nc * 32ull;
            if (mem_bytes > CVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "working set exceeds 6 GiB");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            st->curve_d = (bm_cad_curve_desc){ncurv, nc, deg, ne, BM_CAD_FLAG_SHARED_KNOTS};
            st->b_ctrl = (float *)malloc((size_t)ncurv * nc * 16u);
            st->b_ku = (float *)malloc((size_t)nk * 4u);
            st->b_u = (float *)malloc((size_t)ne * 4u);
            st->b_pos = (float *)malloc((size_t)ne * 16u);
            st->b_d1 = (float *)malloc((size_t)ne * 16u);
            st->b_d2 = (float *)malloc((size_t)ne * 16u);
            st->b_tan = (float *)malloc((size_t)ne * 16u);
            st->b_kap = (float *)malloc((size_t)ne * 4u);
            st->b_tau = (float *)malloc((size_t)ne * 4u);
            st->vf_scratch = (float *)malloc(CVS_PARTS * 1024u * sizeof(float));
            if (!st->b_ctrl || !st->b_ku || !st->b_u || !st->b_pos || !st->b_d1 ||
                !st->b_d2 || !st->b_tan || !st->b_kap || !st->b_tau || !st->vf_scratch) {
                snprintf(message, message_size, "out of memory");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            cvs_clamped_knots(nc, deg, st->b_ku);
            for (uint32_t c = 0u; c < ncurv; c++) {
                for (uint32_t i = 0u; i < nc; i++) {
                    float *pt = st->b_ctrl + (size_t)(c * nc + i) * 4u;
                    pt[0] = (float)i * 0.6f + 0.1f * cvs_sym(&rng);
                    pt[1] = 1.5f * sinf((float)i * 0.65f + (float)c * 0.2f);
                    pt[2] = 1.2f * cosf((float)i * 0.55f - (float)c * 0.15f);
                    pt[3] = 0.7f + 0.6f * (float)cvs_u01(&rng);
                }
            }
            for (uint32_t k = 0u; k < ne; k++) {
                st->b_u[k] = (float)(0.02 + 0.96 * cvs_u01(&rng));
            }
            st->ctrl_buf = new_cvs_shared((uint64_t)ncurv * nc * 16ull);
            st->ku_buf = new_cvs_shared((uint64_t)nk * 4ull);
            st->u_buf = new_cvs_shared((uint64_t)ne * 4ull);
            st->o_pos = new_cvs_shared((uint64_t)ne * 16ull);
            st->o_d1 = new_cvs_shared((uint64_t)ne * 16ull);
            st->o_d2 = new_cvs_shared((uint64_t)ne * 16ull);
            st->o_tan = new_cvs_shared((uint64_t)ne * 16ull);
            st->o_kap = new_cvs_shared((uint64_t)ne * 4ull);
            st->o_tau = new_cvs_shared((uint64_t)ne * 4ull);
            if (!st->ctrl_buf || !st->ku_buf || !st->u_buf || !st->o_pos || !st->o_d1 ||
                !st->o_d2 || !st->o_tan || !st->o_kap || !st->o_tau) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                cad_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->ctrl_buf.contents, st->b_ctrl, (size_t)ncurv * nc * 16u);
            memcpy(st->ku_buf.contents, st->b_ku, (size_t)nk * 4u);
            memcpy(st->u_buf.contents, st->b_u, (size_t)ne * 4u);
            bytes = (double)ne * (4.0 + 16.0 * 4.0 + 8.0);
            flops = (double)ne * (45.0 * (double)(deg + 1u) + 80.0);
            cands[ncands++] = CC_GCD10;
            cands[ncands++] = CC_VFORCE_GCD10;

        } else if (kind == CVS_SURF) {
            if (request->dim_count != 2) {
                snprintf(message, message_size, "surf_eval expects NxP");
                cad_vs_release(st); return BM_ERR_ARG;
            }
            const uint32_t ne = (uint32_t)request->dims[0];
            const uint32_t deg = (uint32_t)request->dims[1];
            if (deg == 0u || deg > BM_CAD_MAX_DEGREE || ne > BM_CAD_MAX_EVALS) {
                snprintf(message, message_size, "surf_eval size out of range");
                cad_vs_release(st); return BM_ERR_RANGE;
            }
            uint32_t np = 64u;
            while (np > 1u && (ne % np) != 0u) np >>= 1;
            const uint32_t nc = deg + 1u;
            const uint32_t nk = nc + deg + 1u;
            mem_bytes = (uint64_t)ne * (8ull + 16ull + 16ull + 32ull + 16ull) * 3ull;
            if (mem_bytes > CVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "working set exceeds 6 GiB");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            st->surf_d = (bm_cad_surf_desc){np, nc, nc, deg, deg, ne, BM_CAD_FLAG_SHARED_KNOTS};
            st->b_ctrl = (float *)malloc((size_t)np * nc * nc * 16u);
            st->b_ku = (float *)malloc((size_t)nk * 4u);
            st->b_kv = (float *)malloc((size_t)nk * 4u);
            st->b_uv_in = (float *)malloc((size_t)ne * 8u);
            st->b_pos = (float *)malloc((size_t)ne * 16u);
            st->b_nrm = (float *)malloc((size_t)ne * 16u);
            st->b_ff = (bm_cad_surf_ff *)malloc((size_t)ne * sizeof(bm_cad_surf_ff));
            st->b_curv = (float *)malloc((size_t)ne * 16u);
            if (!st->b_ctrl || !st->b_ku || !st->b_kv || !st->b_uv_in || !st->b_pos ||
                !st->b_nrm || !st->b_ff || !st->b_curv) {
                snprintf(message, message_size, "out of memory");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            cvs_clamped_knots(nc, deg, st->b_ku);
            cvs_clamped_knots(nc, deg, st->b_kv);
            for (uint32_t p = 0u; p < np; p++) {
                const float ox = (float)(p & 7u) * 3.0f;
                const float oy = (float)(p >> 3) * 3.0f;
                for (uint32_t i = 0u; i < nc; i++) {
                    for (uint32_t j = 0u; j < nc; j++) {
                        float *q = st->b_ctrl + (size_t)((p * nc + i) * nc + j) * 4u;
                        q[0] = ox + (float)i * 0.7f;
                        q[1] = oy + (float)j * 0.7f;
                        q[2] = 0.5f * sinf((float)i * 0.9f + (float)p) * cosf((float)j * 0.9f);
                        q[3] = 0.7f + 0.6f * (float)cvs_u01(&rng);
                    }
                }
            }
            for (uint32_t k = 0u; k < ne; k++) {
                st->b_uv_in[k * 2u] = (float)(0.03 + 0.94 * cvs_u01(&rng));
                st->b_uv_in[k * 2u + 1u] = (float)(0.03 + 0.94 * cvs_u01(&rng));
            }
            st->ctrl_buf = new_cvs_shared((uint64_t)np * nc * nc * 16ull);
            st->ku_buf = new_cvs_shared((uint64_t)nk * 4ull);
            st->kv_buf = new_cvs_shared((uint64_t)nk * 4ull);
            st->uv_buf = new_cvs_shared((uint64_t)ne * 8ull);
            st->o_pos = new_cvs_shared((uint64_t)ne * 16ull);
            st->o_nrm = new_cvs_shared((uint64_t)ne * 16ull);
            st->o_ff = new_cvs_shared((uint64_t)ne * sizeof(bm_cad_surf_ff));
            st->o_curv = new_cvs_shared((uint64_t)ne * 16ull);
            st->m_ctrl_buf = new_cvs_shared((uint64_t)np * nc * nc * 16ull);
            st->m_uv_buf = new_cvs_shared((uint64_t)ne * 8ull);
            st->m_out0 = new_cvs_shared((uint64_t)ne * 16ull);
            st->m_out1 = new_cvs_shared((uint64_t)ne * 16ull);
            st->m_out2 = new_cvs_shared((uint64_t)ne * 32ull);
            st->m_out3 = new_cvs_shared((uint64_t)ne * 16ull);
            if (!st->ctrl_buf || !st->ku_buf || !st->kv_buf || !st->uv_buf ||
                !st->o_pos || !st->o_nrm || !st->o_ff || !st->o_curv ||
                !st->m_ctrl_buf || !st->m_uv_buf || !st->m_out0 || !st->m_out1 ||
                !st->m_out2 || !st->m_out3) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                cad_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->ctrl_buf.contents, st->b_ctrl, (size_t)np * nc * nc * 16u);
            memcpy(st->ku_buf.contents, st->b_ku, (size_t)nk * 4u);
            memcpy(st->kv_buf.contents, st->b_kv, (size_t)nk * 4u);
            memcpy(st->uv_buf.contents, st->b_uv_in, (size_t)ne * 8u);
            memcpy(st->m_ctrl_buf.contents, st->b_ctrl, (size_t)np * nc * nc * 16u);
            memcpy(st->m_uv_buf.contents, st->b_uv_in, (size_t)ne * 8u);

            // Build MPSGraph surface evaluator (L1/L0 + executables)
            st->mpsg_dev = [MPSGraphDevice deviceWithMTLDevice:g_cvs_dev];
            st->mpsg_l1 = [[MPSGraph alloc] init];
            st->mpsg_l0 = [[MPSGraph alloc] init];
            build_surf_mpsgraph(st, st->mpsg_l1, &st->mt_in0, &st->mt_in1, &st->mt_outs_l1);
            build_surf_mpsgraph(st, st->mpsg_l0, &st->mt_in0_l0, &st->mt_in1_l0, &st->mt_outs_l0);
            const uint32_t M = ne / np;
            st->mtd_in0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->m_ctrl_buf
                                                                  shape:@[@(np), @(nc), @(nc), @4]
                                                               dataType:MPSDataTypeFloat32];
            st->mtd_in1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->m_uv_buf
                                                                  shape:@[@(np), @(M), @2]
                                                               dataType:MPSDataTypeFloat32];
            st->mtd_out0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->m_out0 shape:@[@(ne), @4] dataType:MPSDataTypeFloat32];
            st->mtd_out1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->m_out1 shape:@[@(ne), @4] dataType:MPSDataTypeFloat32];
            st->mtd_out2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->m_out2 shape:@[@(ne), @8] dataType:MPSDataTypeFloat32];
            st->mtd_out3 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->m_out3 shape:@[@(ne), @4] dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *st0 = [[MPSGraphShapedType alloc] initWithShape:@[@(np), @(nc), @(nc), @4] dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *st1 = [[MPSGraphShapedType alloc] initWithShape:@[@(np), @(M), @2] dataType:MPSDataTypeFloat32];
            MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
            cd1.optimizationLevel = MPSGraphOptimizationLevel1;
            st->mpsg_ex_l1 = [st->mpsg_l1 compileWithDevice:st->mpsg_dev
                                                      feeds:@{st->mt_in0 : st0, st->mt_in1 : st1}
                                              targetTensors:st->mt_outs_l1
                                           targetOperations:nil
                                      compilationDescriptor:cd1];
            MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
            cd0.optimizationLevel = MPSGraphOptimizationLevel0;
            st->mpsg_ex_l0 = [st->mpsg_l0 compileWithDevice:st->mpsg_dev
                                                      feeds:@{st->mt_in0_l0 : st0, st->mt_in1_l0 : st1}
                                              targetTensors:st->mt_outs_l0
                                           targetOperations:nil
                                      compilationDescriptor:cd0];
            bytes = (double)ne * (8.0 + 16.0 + 16.0 + 32.0 + 16.0);
            flops = (double)ne * (16.0 * (double)nc * (double)nc + 180.0);
            cands[ncands++] = CC_GCD10;
            cands[ncands++] = CC_MPSG_EX_L1;
            cands[ncands++] = CC_MPSG_EX_L1_EV;
            cands[ncands++] = CC_MPSG_EX_L0;
            cands[ncands++] = CC_MPSG_EX_L0_EV;
            cands[ncands++] = CC_MPSG_L1;
            cands[ncands++] = CC_MPSG_L1_EV;
            cands[ncands++] = CC_MPSG_L0;
            cands[ncands++] = CC_MPSG_L0_EV;

        } else if (kind == CVS_TESS) {
            if (request->dim_count != 2) {
                snprintf(message, message_size, "surf_tessellate expects PxG");
                cad_vs_release(st); return BM_ERR_ARG;
            }
            const uint32_t np = (uint32_t)request->dims[0];
            const uint32_t g = (uint32_t)request->dims[1];
            if (np == 0u || np > BM_CAD_MAX_PATCHES || g < 2u || g > BM_CAD_MAX_TESS_DIV) {
                snprintf(message, message_size, "tess size out of range");
                cad_vs_release(st); return BM_ERR_RANGE;
            }
            const uint64_t mv = (uint64_t)np * (uint64_t)(g + 1u) * (uint64_t)(g + 1u);
            const uint64_t mt = (uint64_t)np * 2ull * (uint64_t)g * (uint64_t)g;
            mem_bytes = (mv * 40ull + mt * 12ull) * 2ull;
            if (mv > UINT32_MAX || mt > UINT32_MAX || mem_bytes > CVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "working set exceeds 6 GiB");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            const float tol = 1.8f / ((float)g * (float)g);
            st->tess_d = (bm_cad_tess_desc){
                np, 4u, 4u, 3u, 3u, tol, g / 2u > 2u ? g / 2u : 2u, g,
                (uint32_t)mv, (uint32_t)mt, BM_CAD_FLAG_SHARED_KNOTS};
            st->b_ctrl = (float *)malloc((size_t)np * 16u * 16u);
            st->b_ku = (float *)malloc(8u * 4u);
            st->b_kv = (float *)malloc(8u * 4u);
            st->b_verts = (float *)malloc((size_t)mv * 16u);
            st->b_nrm = (float *)malloc((size_t)mv * 16u);
            st->b_uvs = (float *)malloc((size_t)mv * 8u);
            st->b_idx = (uint32_t *)malloc((size_t)mt * 12u);
            st->b_pdivs = (uint32_t *)malloc((size_t)np * 8u);
            st->b_cnt = (uint32_t *)malloc(8u);
            st->tess_nu = (uint32_t *)malloc((size_t)np * 4u);
            st->tess_nv = (uint32_t *)malloc((size_t)np * 4u);
            st->tess_voff = (uint32_t *)malloc((size_t)np * 4u);
            st->tess_toff = (uint32_t *)malloc((size_t)np * 4u);
            if (!st->b_ctrl || !st->b_ku || !st->b_kv || !st->b_verts || !st->b_nrm ||
                !st->b_uvs || !st->b_idx || !st->b_pdivs || !st->b_cnt ||
                !st->tess_nu || !st->tess_nv || !st->tess_voff || !st->tess_toff) {
                snprintf(message, message_size, "out of memory");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            cvs_clamped_knots(4u, 3u, st->b_ku);
            cvs_clamped_knots(4u, 3u, st->b_kv);
            for (uint32_t p = 0u; p < np; p++) {
                const float amp = 0.6f + 0.5f * (float)(p & 3u) / 3.0f;
                for (uint32_t i = 0u; i < 4u; i++) {
                    for (uint32_t j = 0u; j < 4u; j++) {
                        float *q = st->b_ctrl + (size_t)((p * 4u + i) * 4u + j) * 4u;
                        q[0] = (float)i * 0.8f;
                        q[1] = (float)j * 0.8f;
                        q[2] = amp * sinf((float)i * 1.1f) * cosf((float)j * 1.1f);
                        q[3] = 0.8f + 0.4f * (float)cvs_u01(&rng);
                    }
                }
            }
            st->ctrl_buf = new_cvs_shared((uint64_t)np * 16ull * 16ull);
            st->ku_buf = new_cvs_shared(32ull);
            st->kv_buf = new_cvs_shared(32ull);
            st->o_verts = new_cvs_shared(mv * 16ull);
            st->o_nrm = new_cvs_shared(mv * 16ull);
            st->o_uvs = new_cvs_shared(mv * 8ull);
            st->o_idx = new_cvs_shared(mt * 12ull);
            st->o_pdivs = new_cvs_shared((uint64_t)np * 8ull);
            st->o_cnt = new_cvs_shared(8ull);
            if (!st->ctrl_buf || !st->ku_buf || !st->kv_buf || !st->o_verts ||
                !st->o_nrm || !st->o_uvs || !st->o_idx || !st->o_pdivs || !st->o_cnt) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                cad_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->ctrl_buf.contents, st->b_ctrl, (size_t)np * 16u * 16u);
            memcpy(st->ku_buf.contents, st->b_ku, 32u);
            memcpy(st->kv_buf.contents, st->b_kv, 32u);
            bytes = (double)mv * 40.0 + (double)mt * 12.0;
            flops = (double)mv * 260.0;
            cands[ncands++] = CC_GCD10;

        } else if (kind == CVS_CLOSEST) {
            if (request->dim_count != 2) {
                snprintf(message, message_size, "closest_point expects QxP");
                cad_vs_release(st); return BM_ERR_ARG;
            }
            const uint32_t nq = (uint32_t)request->dims[0];
            const uint32_t np = (uint32_t)request->dims[1];
            if (nq == 0u || nq > BM_CAD_MAX_EVALS || np == 0u || np > BM_CAD_MAX_PATCHES) {
                snprintf(message, message_size, "closest_point size out of range");
                cad_vs_release(st); return BM_ERR_RANGE;
            }
            const uint32_t sg = 4u;
            mem_bytes = (uint64_t)nq * (16ull + 8ull + 16ull + 16ull + 8ull) * 2ull;
            if (mem_bytes > CVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "working set exceeds 6 GiB");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            st->cp_d = (bm_cad_closest_desc){np, 4u, 4u, 3u, 3u, nq, sg, 16u, 1e-5f, BM_CAD_FLAG_SHARED_KNOTS};
            st->b_ctrl = (float *)malloc((size_t)np * 16u * 16u);
            st->b_ku = (float *)malloc(32u);
            st->b_kv = (float *)malloc(32u);
            st->b_q = (float *)malloc((size_t)nq * 16u);
            st->b_uv_out = (float *)malloc((size_t)nq * 8u);
            st->b_pos = (float *)malloc((size_t)nq * 16u);
            st->b_nrm = (float *)malloc((size_t)nq * 16u);
            st->b_pout = (uint32_t *)malloc((size_t)nq * 4u);
            st->b_iters = (uint32_t *)malloc((size_t)nq * 4u);
            st->cp_aabbs = (b_aabb *)malloc((size_t)np * sizeof(b_aabb));
            st->cp_seeds = (b_seed *)malloc((size_t)np * sg * sg * sizeof(b_seed));
            if (!st->b_ctrl || !st->b_ku || !st->b_kv || !st->b_q || !st->b_uv_out ||
                !st->b_pos || !st->b_nrm || !st->b_pout || !st->b_iters ||
                !st->cp_aabbs || !st->cp_seeds) {
                snprintf(message, message_size, "out of memory");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            cvs_clamped_knots(4u, 3u, st->b_ku);
            cvs_clamped_knots(4u, 3u, st->b_kv);
            const uint32_t gx = (uint32_t)ceil(sqrt((double)np));
            for (uint32_t p = 0u; p < np; p++) {
                const float ox = (float)(p % gx) * 3.0f;
                const float oy = (float)(p / gx) * 3.0f;
                for (uint32_t i = 0u; i < 4u; i++) {
                    for (uint32_t j = 0u; j < 4u; j++) {
                        float *q = st->b_ctrl + (size_t)((p * 4u + i) * 4u + j) * 4u;
                        q[0] = ox + (float)i * 0.85f;
                        q[1] = oy + (float)j * 0.85f;
                        q[2] = 0.45f * sinf((float)i * 0.9f + (float)p) * cosf((float)j * 0.9f);
                        q[3] = 0.8f + 0.4f * (float)cvs_u01(&rng);
                    }
                }
            }
            for (uint32_t k = 0u; k < nq; k++) {
                const uint32_t p = k % np;
                const float ox = (float)(p % gx) * 3.0f;
                const float oy = (float)(p / gx) * 3.0f;
                st->b_q[k*4+0] = ox + 2.55f * (float)cvs_u01(&rng);
                st->b_q[k*4+1] = oy + 2.55f * (float)cvs_u01(&rng);
                st->b_q[k*4+2] = 0.9f * cvs_sym(&rng);
                st->b_q[k*4+3] = 0.0f;
            }
            st->ctrl_buf = new_cvs_shared((uint64_t)np * 16ull * 16ull);
            st->ku_buf = new_cvs_shared(32ull);
            st->kv_buf = new_cvs_shared(32ull);
            st->q_buf = new_cvs_shared((uint64_t)nq * 16ull);
            st->o_uv = new_cvs_shared((uint64_t)nq * 8ull);
            st->o_pos = new_cvs_shared((uint64_t)nq * 16ull);
            st->o_nrm = new_cvs_shared((uint64_t)nq * 16ull);
            st->o_pout = new_cvs_shared((uint64_t)nq * 4ull);
            st->o_iters = new_cvs_shared((uint64_t)nq * 4ull);
            if (!st->ctrl_buf || !st->ku_buf || !st->kv_buf || !st->q_buf ||
                !st->o_uv || !st->o_pos || !st->o_nrm || !st->o_pout || !st->o_iters) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                cad_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->ctrl_buf.contents, st->b_ctrl, (size_t)np * 16u * 16u);
            memcpy(st->ku_buf.contents, st->b_ku, 32u);
            memcpy(st->kv_buf.contents, st->b_kv, 32u);
            memcpy(st->q_buf.contents, st->b_q, (size_t)nq * 16u);
            bytes = (double)nq * 64.0;
            flops = (double)nq * (16.0 * (double)np + 6.0 * 480.0);
            cands[ncands++] = CC_GCD10;

        } else if (kind == CVS_RAY) {
            if (request->dim_count != 2) {
                snprintf(message, message_size, "ray_nurbs expects RxP");
                cad_vs_release(st); return BM_ERR_ARG;
            }
            const uint32_t nr = (uint32_t)request->dims[0];
            const uint32_t np = (uint32_t)request->dims[1];
            if (nr == 0u || nr > BM_CAD_MAX_EVALS || np == 0u || np > BM_CAD_MAX_PATCHES) {
                snprintf(message, message_size, "ray_nurbs size out of range");
                cad_vs_release(st); return BM_ERR_RANGE;
            }
            const uint32_t sgr = 4u;
            mem_bytes = (uint64_t)nr * (sizeof(bm_cad_ray) + sizeof(bm_cad_ray_hit)) * 2ull;
            if (mem_bytes > CVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "working set exceeds 6 GiB");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            st->ray_d = (bm_cad_ray_desc){np, 4u, 4u, 3u, 3u, nr, sgr, 16u, 1e-5f, BM_CAD_FLAG_SHARED_KNOTS};
            st->b_ctrl = (float *)malloc((size_t)np * 16u * 16u);
            st->b_ku = (float *)malloc(32u);
            st->b_kv = (float *)malloc(32u);
            st->b_rays = (bm_cad_ray *)malloc((size_t)nr * sizeof(bm_cad_ray));
            st->b_hits = (bm_cad_ray_hit *)malloc((size_t)nr * sizeof(bm_cad_ray_hit));
            st->ray_pboxes = (b_aabb *)malloc((size_t)np * sizeof(b_aabb));
            st->ray_sboxes = (b_subbox *)malloc((size_t)np * sgr * sgr * sizeof(b_subbox));
            st->ray_order = (uint32_t *)malloc((size_t)np * 4u);
            st->ray_nodes = (b_bvh_node *)malloc((size_t)(np > 1u ? np - 1u : 1u) * sizeof(b_bvh_node));
            if (!st->b_ctrl || !st->b_ku || !st->b_kv || !st->b_rays || !st->b_hits ||
                !st->ray_pboxes || !st->ray_sboxes || !st->ray_order || !st->ray_nodes) {
                snprintf(message, message_size, "out of memory");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            cvs_clamped_knots(4u, 3u, st->b_ku);
            cvs_clamped_knots(4u, 3u, st->b_kv);
            const uint32_t gx = (uint32_t)ceil(sqrt((double)np));
            const uint32_t gy = (np + gx - 1u) / gx;
            for (uint32_t p = 0u; p < np; p++) {
                const float ox = (float)(p % gx) * 3.0f;
                const float oy = (float)(p / gx) * 3.0f;
                for (uint32_t i = 0u; i < 4u; i++) {
                    for (uint32_t j = 0u; j < 4u; j++) {
                        float *q = st->b_ctrl + (size_t)((p * 4u + i) * 4u + j) * 4u;
                        q[0] = ox + (float)i * 0.85f;
                        q[1] = oy + (float)j * 0.85f;
                        q[2] = 0.40f * sinf((float)i * 1.0f + (float)p * 0.5f) * cosf((float)j * 1.0f);
                        q[3] = 0.8f + 0.4f * (float)cvs_u01(&rng);
                    }
                }
            }
            const float wx = (float)gx * 3.0f, wy = (float)gy * 3.0f;
            for (uint32_t r = 0u; r < nr; r++) {
                st->b_rays[r].org[0] = wx * (float)cvs_u01(&rng);
                st->b_rays[r].org[1] = wy * (float)cvs_u01(&rng);
                st->b_rays[r].org[2] = 5.0f;
                st->b_rays[r].dir[0] = 0.05f * cvs_sym(&rng);
                st->b_rays[r].dir[1] = 0.05f * cvs_sym(&rng);
                st->b_rays[r].dir[2] = -1.0f;
                st->b_rays[r].tmin = 1e-4f;
                st->b_rays[r].tmax = 50.0f;
            }
            st->ctrl_buf = new_cvs_shared((uint64_t)np * 16ull * 16ull);
            st->ku_buf = new_cvs_shared(32ull);
            st->kv_buf = new_cvs_shared(32ull);
            st->rays_buf = new_cvs_shared((uint64_t)nr * sizeof(bm_cad_ray));
            st->o_hits = new_cvs_shared((uint64_t)nr * sizeof(bm_cad_ray_hit));
            if (!st->ctrl_buf || !st->ku_buf || !st->kv_buf || !st->rays_buf || !st->o_hits) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                cad_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->ctrl_buf.contents, st->b_ctrl, (size_t)np * 16u * 16u);
            memcpy(st->ku_buf.contents, st->b_ku, 32u);
            memcpy(st->kv_buf.contents, st->b_kv, 32u);
            memcpy(st->rays_buf.contents, st->b_rays, (size_t)nr * sizeof(bm_cad_ray));
            bytes = (double)nr * (double)(sizeof(bm_cad_ray) + sizeof(bm_cad_ray_hit));
            flops = (double)nr * (120.0 + 4.0 * 320.0);
            cands[ncands++] = CC_GCD10;

        } else {
            // CVS_CSG: nx x ny x nz
            if (request->dim_count != 3) {
                snprintf(message, message_size, "csg_sdf_mc expects NxYxZ");
                cad_vs_release(st); return BM_ERR_ARG;
            }
            const uint32_t nx = (uint32_t)request->dims[0];
            const uint32_t ny = (uint32_t)request->dims[1];
            const uint32_t nz = (uint32_t)request->dims[2];
            const uint64_t nvox = (uint64_t)nx * ny * nz;
            if (nx < 2u || ny < 2u || nz < 2u || nvox > BM_CAD_MAX_GRID_VOXELS) {
                snprintf(message, message_size, "csg grid size out of range");
                cad_vs_release(st); return BM_ERR_RANGE;
            }
            const uint64_t nsurf = (uint64_t)nx * ny + (uint64_t)ny * nz + (uint64_t)nz * nx;
            const uint64_t mv = nsurf * 4ull + 4096ull;
            const uint64_t mt = mv * 2ull;
            mem_bytes = (nvox * 8ull + mv * 32ull + mt * 12ull) * 2ull;
            if (mv > UINT32_MAX || mt > UINT32_MAX || mem_bytes > CVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "working set exceeds 6 GiB");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            const float hx = 2.2f / (float)(nx - 1u);
            const float hy = 2.2f / (float)(ny - 1u);
            const float hz = 2.2f / (float)(nz - 1u);
            st->csg_d = (bm_cad_csg_desc){
                nx, ny, nz, 13u, {-1.1f, -1.1f, -1.1f}, {hx, hy, hz},
                0.0f, (uint32_t)mv, (uint32_t)mt, 0u};
            st->b_ops = (bm_cad_csg_op *)calloc(13u, sizeof(bm_cad_csg_op));
            st->b_verts = (float *)malloc((size_t)mv * 16u);
            st->b_nrm = (float *)malloc((size_t)mv * 16u);
            st->b_idx = (uint32_t *)malloc((size_t)mt * 12u);
            st->b_cnt = (uint32_t *)malloc(8u);
            const uint32_t nbx = (nx + 7u) >> 3, nby = (ny + 7u) >> 3, nbz = (nz + 3u) >> 2;
            const uint32_t n_blk = nbx * nby * nbz;
            st->mc_cell_meta = (uint32_t *)malloc((size_t)nvox * 4u);
            st->mc_blk_v = (uint32_t *)malloc((size_t)n_blk * 4u);
            st->mc_blk_t = (uint32_t *)malloc((size_t)n_blk * 4u);
            st->mc_blk_voff = (uint32_t *)malloc((size_t)n_blk * 4u);
            st->mc_blk_toff = (uint32_t *)malloc((size_t)n_blk * 4u);
            if (!st->b_ops || !st->b_verts || !st->b_nrm || !st->b_idx || !st->b_cnt ||
                !st->mc_cell_meta || !st->mc_blk_v || !st->mc_blk_t ||
                !st->mc_blk_voff || !st->mc_blk_toff) {
                snprintf(message, message_size, "out of memory");
                cad_vs_release(st); return BM_ERR_MEMORY;
            }
            // 13-op CSG: (sphere SMOOTH_UNION rounded_box) DIFF cyl_z DIFF cyl_x DIFF cyl_y
            st->b_ops[0].opcode = BM_CAD_CSG_SPHERE; st->b_ops[0].params[0] = 0.78f;
            st->b_ops[1].opcode = BM_CAD_CSG_ROUNDED_BOX;
            st->b_ops[1].params[0] = 0.56f; st->b_ops[1].params[1] = 0.56f;
            st->b_ops[1].params[2] = 0.56f; st->b_ops[1].params[3] = 0.10f;
            st->b_ops[2].opcode = BM_CAD_CSG_SMOOTH_UNION; st->b_ops[2].params[0] = 0.14f;
            st->b_ops[3].opcode = BM_CAD_CSG_CYLINDER; st->b_ops[3].params[0] = 0.30f; st->b_ops[3].params[1] = 1.50f;
            st->b_ops[4].opcode = BM_CAD_CSG_DIFF;
            // X-bore: map (x,y,z) -> (z, y, -x) so local z = -x
            st->b_ops[5].opcode = BM_CAD_CSG_PUSH_XFORM;
            st->b_ops[5].params[2] = 1.0f; st->b_ops[5].params[5] = 1.0f;
            st->b_ops[5].params[8] = -1.0f; st->b_ops[5].params[12] = 1.0f;
            st->b_ops[6].opcode = BM_CAD_CSG_CYLINDER; st->b_ops[6].params[0] = 0.30f; st->b_ops[6].params[1] = 1.50f;
            st->b_ops[7].opcode = BM_CAD_CSG_POP_XFORM;
            st->b_ops[8].opcode = BM_CAD_CSG_DIFF;
            // Y-bore: map (x,y,z) -> (x, z, -y) so local z = -y
            st->b_ops[9].opcode = BM_CAD_CSG_PUSH_XFORM;
            st->b_ops[9].params[0] = 1.0f; st->b_ops[9].params[6] = 1.0f;
            st->b_ops[9].params[9] = -1.0f; st->b_ops[9].params[12] = 1.0f;
            st->b_ops[10].opcode = BM_CAD_CSG_CYLINDER; st->b_ops[10].params[0] = 0.30f; st->b_ops[10].params[1] = 1.50f;
            st->b_ops[11].opcode = BM_CAD_CSG_POP_XFORM;
            st->b_ops[12].opcode = BM_CAD_CSG_DIFF;

            st->ops_buf = new_cvs_shared(13ull * sizeof(bm_cad_csg_op));
            st->o_sdf = new_cvs_shared(nvox * 4ull);
            st->o_verts = new_cvs_shared(mv * 16ull);
            st->o_nrm = new_cvs_shared(mv * 16ull);
            st->o_idx = new_cvs_shared(mt * 12ull);
            st->o_cnt = new_cvs_shared(8ull);
            st->b_sdf_buf = new_cvs_shared(nvox * 4ull);
            st->m_x1d = new_cvs_shared((uint64_t)nx * 4ull);
            st->m_y1d = new_cvs_shared((uint64_t)ny * 4ull);
            st->m_z1d = new_cvs_shared((uint64_t)nz * 4ull);
            if (!st->ops_buf || !st->o_sdf || !st->o_verts || !st->o_nrm ||
                !st->o_idx || !st->o_cnt || !st->b_sdf_buf ||
                !st->m_x1d || !st->m_y1d || !st->m_z1d) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                cad_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->ops_buf.contents, st->b_ops, 13u * sizeof(bm_cad_csg_op));
            float *px = (float *)st->m_x1d.contents;
            float *py = (float *)st->m_y1d.contents;
            float *pz = (float *)st->m_z1d.contents;
            for (uint32_t i = 0u; i < nx; i++) px[i] = -1.1f + (float)i * hx;
            for (uint32_t i = 0u; i < ny; i++) py[i] = -1.1f + (float)i * hy;
            for (uint32_t i = 0u; i < nz; i++) pz[i] = -1.1f + (float)i * hz;

            st->mpsg_dev = [MPSGraphDevice deviceWithMTLDevice:g_cvs_dev];
            st->mpsg_l1 = [[MPSGraph alloc] init];
            st->mpsg_l0 = [[MPSGraph alloc] init];
            build_csg_mpsgraph(st, st->mpsg_l1, &st->mt_in0, &st->mt_in1, &st->mt_in2, &st->mt_outs_l1);
            build_csg_mpsgraph(st, st->mpsg_l0, &st->mt_in0_l0, &st->mt_in1_l0, &st->mt_in2_l0, &st->mt_outs_l0);
            st->mtd_in0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->m_x1d shape:@[@1, @1, @(nx)] dataType:MPSDataTypeFloat32];
            st->mtd_in1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->m_y1d shape:@[@1, @(ny), @1] dataType:MPSDataTypeFloat32];
            st->mtd_in2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->m_z1d shape:@[@(nz), @1, @1] dataType:MPSDataTypeFloat32];
            st->mtd_out0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_sdf_buf shape:@[@(nz), @(ny), @(nx)] dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *sx = [[MPSGraphShapedType alloc] initWithShape:@[@1, @1, @(nx)] dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *sy = [[MPSGraphShapedType alloc] initWithShape:@[@1, @(ny), @1] dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *sz = [[MPSGraphShapedType alloc] initWithShape:@[@(nz), @1, @1] dataType:MPSDataTypeFloat32];
            MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
            cd1.optimizationLevel = MPSGraphOptimizationLevel1;
            st->mpsg_ex_l1 = [st->mpsg_l1 compileWithDevice:st->mpsg_dev
                                                      feeds:@{st->mt_in0 : sx, st->mt_in1 : sy, st->mt_in2 : sz}
                                              targetTensors:st->mt_outs_l1
                                           targetOperations:nil
                                      compilationDescriptor:cd1];
            MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
            cd0.optimizationLevel = MPSGraphOptimizationLevel0;
            st->mpsg_ex_l0 = [st->mpsg_l0 compileWithDevice:st->mpsg_dev
                                                      feeds:@{st->mt_in0_l0 : sx, st->mt_in1_l0 : sy, st->mt_in2_l0 : sz}
                                              targetTensors:st->mt_outs_l0
                                           targetOperations:nil
                                      compilationDescriptor:cd0];
            bytes = (double)nvox * 4.0;
            flops = (double)nvox * 65.0;
            cands[ncands++] = CC_GCD10;
            cands[ncands++] = CC_MPSG_EX_L1;
            cands[ncands++] = CC_MPSG_EX_L1_EV;
            cands[ncands++] = CC_MPSG_EX_L0;
            cands[ncands++] = CC_MPSG_EX_L0_EV;
            cands[ncands++] = CC_MPSG_L1;
            cands[ncands++] = CC_MPSG_L1_EV;
            cands[ncands++] = CC_MPSG_L0;
            cands[ncands++] = CC_MPSG_L0_EV;
        }
    }

    // Settle our adaptive HETERO / GPU path and verify ours first!
    for (int i = 0; i < CVS_SETTLE_CALLS; i++) {
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            snprintf(message, message_size, "ours failed with status %d", (int)ms);
            cad_vs_release(st); return ms;
        }
    }
    if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS);
    pair->check_pass[VS_OURS] =
        verify_side(st, VS_OURS, CC_GCD10, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

    // Trial every baseline candidate, check correctness, keep fastest passing!
    cvs_cand best_cand = cands[0];
    double best_ns = DBL_MAX;
    int any_base_ok = 0;
    pair->trials[0] = '\0';
    for (int ci = 0; ci < ncands; ci++) {
        const cvs_cand c = cands[ci];
        bm_status cs = run_base_cand(st, c);
        char chk_msg[160] = {0};
        int ok = (cs == BM_OK) && verify_side(st, VS_BASE, c, chk_msg, sizeof chk_msg);
        if (!ok) {
            add_trial_str(pair->trials, sizeof pair->trials, cand_name(c), 0.0, 0);
            continue;
        }
        // Short warm-up + 3 timed trial samples
        const uint64_t tw = bm_cpu_now_ns();
        while (bm_cpu_now_ns() - tw < CVS_TRIAL_WARM_NS) {
            if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
        }
        double ts[CVS_TRIAL_SAMPLES];
        for (int s = 0; s < CVS_TRIAL_SAMPLES && ok; s++) {
            const uint64_t t0 = bm_cpu_now_ns();
            if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
            ts[s] = (double)(bm_cpu_now_ns() - t0);
        }
        if (!ok) {
            add_trial_str(pair->trials, sizeof pair->trials, cand_name(c), 0.0, 0);
            continue;
        }
        const double med = cvs_median_d(ts, CVS_TRIAL_SAMPLES);
        add_trial_str(pair->trials, sizeof pair->trials, cand_name(c), med, 1);
        if (med < best_ns) {
            best_ns = med;
            best_cand = c;
            any_base_ok = 1;
        }
    }

    st->base_cand = best_cand;
    snprintf(pair->base_call, sizeof pair->base_call, "%s", cand_name(best_cand));
    if (any_base_ok) {
        (void)run_base_cand(st, best_cand);
        if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE);
        pair->check_pass[VS_BASE] =
            verify_side(st, VS_BASE, best_cand, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
    } else {
        pair->check_pass[VS_BASE] = 0;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "no passing base candidate");
    }

    // Refine bytes for dynamic mesh outputs (tess & csg) using actual mesh sizes
    if (kind == CVS_TESS) {
        const uint32_t *cnt = (const uint32_t *)st->o_cnt.contents;
        bytes = (double)cnt[0] * 40.0 + (double)cnt[1] * 12.0;
        flops = (double)cnt[0] * 260.0;
    } else if (kind == CVS_CSG) {
        const uint32_t *cnt = (const uint32_t *)st->o_cnt.contents;
        bytes += (double)cnt[0] * 32.0 + (double)cnt[1] * 12.0;
    }

    pair->state = st;
    pair->sample = cad_vs_sample;
    pair->release = cad_vs_release;
    pair->bytes = bytes;
    pair->flops = flops;
    pair->calls = 1u;
    return BM_OK;
}
