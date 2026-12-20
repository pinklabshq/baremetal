// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/pbr.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define PVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define PVS_PARTS 10u
#define PVS_TRIAL_SAMPLES 3
#define PVS_TRIAL_WARM_NS 8000000ull
#define PVS_SPIN_TIMEOUT_NS 60000000000ull
#define PVS_SETTLE_CALLS 8
#define PVS_SAH_BINS 16
#define PVS_PI 3.14159265358979323846f
#define PVS_INV_PI 0.31830988618379067154f
#define PVS_FAR 3.0e38f

typedef enum pvs_case {
    PVS_BVH = 0,
    PVS_PRIMARY = 1,
    PVS_DIRECT = 2,
    PVS_RESTIR = 3,
    PVS_PATH = 4,
    PVS_SVGF = 5,
} pvs_case;

typedef enum pvs_cand {
    PC_GCD = 0,
    PC_MPSG_EX_L1 = 1,
    PC_MPSG_EX_L0 = 2,
    PC_MPSG_L1 = 3,
    PC_MPSG_L0 = 4,
} pvs_cand;

static id<MTLDevice> g_pvs_dev;
static id<MTLCommandQueue> g_pvs_queue;
static id<MTLSharedEvent> g_pvs_ev;
static uint64_t g_pvs_sig;

static bm_status open_pvs_metal(char *message, size_t message_size)
{
    if (g_pvs_dev != nil) return BM_OK;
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
    g_pvs_dev = dev;
    g_pvs_queue = q;
    g_pvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_pvs_shared(uint64_t bytes)
{
    return [g_pvs_dev newBufferWithLength:(NSUInteger)(bytes > 0u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_pvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_pvs_sig;
        [cb encodeSignalEvent:g_pvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_pvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > PVS_SPIN_TIMEOUT_NS) {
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

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_double(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float rng_f01(uint64_t *s)
{
    return (float)(rng_next(s) >> 40) * (1.0f / 16777216.0f);
}

// ---------------------------------------------------------------------------
// Independent baseline vector, Philox, camera, GGX-VNDF, BVH traversal
// ---------------------------------------------------------------------------

#pragma clang fp contract(off)

typedef struct bv3 {
    float x, y, z;
} bv3;

static inline bv3 b3(float x, float y, float z) { return (bv3){x, y, z}; }
static inline bv3 b3ld(const float *p) { return (bv3){p[0], p[1], p[2]}; }
static inline bv3 badd(bv3 a, bv3 b) { return b3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline bv3 bsub(bv3 a, bv3 b) { return b3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline bv3 bmul(bv3 a, bv3 b) { return b3(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline bv3 bsc(bv3 a, float s) { return b3(a.x * s, a.y * s, a.z * s); }
static inline bv3 bneg(bv3 a) { return b3(-a.x, -a.y, -a.z); }
static inline float bdot(bv3 a, bv3 b)
{
    return fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x));
}
static inline bv3 bcross(bv3 a, bv3 b)
{
    return b3(fmaf(a.y, b.z, -(a.z * b.y)), fmaf(a.z, b.x, -(a.x * b.z)),
              fmaf(a.x, b.y, -(a.y * b.x)));
}
static inline bv3 bmad(bv3 a, float s, bv3 b)
{
    return b3(fmaf(s, b.x, a.x), fmaf(s, b.y, a.y), fmaf(s, b.z, a.z));
}
static inline float blen(bv3 a) { return sqrtf(bdot(a, a)); }
static inline bv3 bnorm(bv3 a)
{
    const float l = blen(a);
    return b3(a.x / l, a.y / l, a.z / l);
}
static inline float bmaxc(bv3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
static inline float blum(bv3 c)
{
    return fmaf(0.0722f, c.z, fmaf(0.7152f, c.y, 0.2126f * c.x));
}
static inline float bclamp(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

typedef struct bcam_basis {
    bv3 eye, fwd, R, U, right, upv;
    bv3 peye, pfwd, pright, pupv;
    float pth, aspect;
    int has_prev;
    uint32_t w, h, frame, flags, seed_lo, seed_hi;
} bcam_basis;

static void bcam_init(bcam_basis *b, const bm_pbr_view *v)
{
    memset(b, 0, sizeof *b);
    b->w = v->width;
    b->h = v->height;
    b->frame = v->frame;
    b->flags = v->flags;
    b->seed_lo = (uint32_t)v->seed;
    b->seed_hi = (uint32_t)(v->seed >> 32);
    b->aspect = (float)v->width / (float)v->height;
    b->eye = b3ld(v->cam.eye);
    b->fwd = bnorm(bsub(b3ld(v->cam.target), b->eye));
    b->right = bnorm(bcross(b->fwd, b3ld(v->cam.up)));
    b->upv = bcross(b->right, b->fwd);
    const float th = tanf(0.5f * v->cam.vfov);
    b->R = bsc(b->right, th * b->aspect);
    b->U = bsc(b->upv, th);
    if ((v->flags & BM_PBR_VIEW_PREV) != 0u) {
        b->has_prev = 1;
        b->peye = b3ld(v->prev.eye);
        b->pfwd = bnorm(bsub(b3ld(v->prev.target), b->peye));
        b->pright = bnorm(bcross(b->pfwd, b3ld(v->prev.up)));
        b->pupv = bcross(b->pright, b->pfwd);
        b->pth = tanf(0.5f * v->prev.vfov);
    }
}

static inline void bphilox(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                           uint32_t k0, uint32_t k1, uint32_t o[4])
{
    for (int i = 0; i < 10; i++) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        c0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        c1 = (uint32_t)p1;
        c2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c3 = (uint32_t)p0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    o[0] = c0;
    o[1] = c1;
    o[2] = c2;
    o[3] = c3;
}

typedef struct brng {
    uint32_t c[4], k[2], b[4], n;
} brng;

static inline void brng_init(brng *r, const bcam_basis *bc, uint32_t pix,
                             uint32_t smp, uint32_t stream)
{
    r->c[0] = pix;
    r->c[1] = bc->frame;
    r->c[2] = smp;
    r->c[3] = stream << 24;
    r->k[0] = bc->seed_lo;
    r->k[1] = bc->seed_hi;
    r->n = 4u;
}

static inline float brng_u(brng *r)
{
    if (r->n == 4u) {
        bphilox(r->c[0], r->c[1], r->c[2], r->c[3], r->k[0], r->k[1], r->b);
        r->c[3]++;
        r->n = 0u;
    }
    return (float)(r->b[r->n++] >> 8) * 5.9604644775390625e-8f;
}

static inline void bsincos_2pi(float u, float *s, float *c)
{
    const float x = u * 4.0f;
    const float q = floorf(x);
    const float a = (x - q) * 1.57079632679489662f;
    const float a2 = a * a;
    float sp = -2.50521084e-8f;
    sp = fmaf(sp, a2, 2.75573192e-6f);
    sp = fmaf(sp, a2, -1.98412698e-4f);
    sp = fmaf(sp, a2, 8.33333333e-3f);
    sp = fmaf(sp, a2, -1.66666667e-1f);
    sp = fmaf(sp, a2, 1.0f);
    const float sn = sp * a;
    float cp = 2.08767570e-9f;
    cp = fmaf(cp, a2, -2.75573192e-7f);
    cp = fmaf(cp, a2, 2.48015873e-5f);
    cp = fmaf(cp, a2, -1.38888889e-3f);
    cp = fmaf(cp, a2, 4.16666667e-2f);
    cp = fmaf(cp, a2, -0.5f);
    const float cs = fmaf(cp, a2, 1.0f);
    const int qi = ((int)q) & 3;
    if (qi == 0) {
        *s = sn;
        *c = cs;
    } else if (qi == 1) {
        *s = cs;
        *c = -sn;
    } else if (qi == 2) {
        *s = -sn;
        *c = -cs;
    } else {
        *s = -cs;
        *c = sn;
    }
}

static inline bv3 bcam_dir(const bcam_basis *bc, float px, float py)
{
    const float ndx = fmaf(2.0f, px / (float)bc->w, -1.0f);
    const float ndy = fmaf(-2.0f, py / (float)bc->h, 1.0f);
    return bnorm(bmad(bmad(bc->fwd, ndx, bc->R), ndy, bc->U));
}

static inline float boff1(float p, float n)
{
    const int oi = (int)(256.0f * n);
    const uint32_t d = (uint32_t)(p < 0.0f ? -oi : oi);
    uint32_t u;
    memcpy(&u, &p, 4u);
    u += d;
    float pi;
    memcpy(&pi, &u, 4u);
    return fabsf(p) < 0.03125f ? fmaf(1.52587890625e-5f, n, p) : pi;
}

static inline bv3 boffset_ray(bv3 p, bv3 n)
{
    return b3(boff1(p.x, n.x), boff1(p.y, n.y), boff1(p.z, n.z));
}

static inline void bonb(bv3 n, bv3 *t, bv3 *b)
{
    const float sg = n.z >= 0.0f ? 1.0f : -1.0f;
    const float a = -1.0f / (sg + n.z);
    const float bb = n.x * n.y * a;
    *t = b3(fmaf(sg * n.x * n.x, a, 1.0f), sg * bb, -sg * n.x);
    *b = b3(bb, fmaf(n.y * n.y, a, sg), -n.y);
}

static inline int bisect_tri(const bm_pbr_tri *tr, bv3 o, bv3 d, float tmin,
                             float tmax, float *to, float *uo, float *vo)
{
    const bv3 e1 = b3ld(tr->e1), e2 = b3ld(tr->e2);
    const bv3 p = bcross(d, e2);
    const float det = bdot(e1, p);
    if (det == 0.0f) return 0;
    const float sg = det < 0.0f ? -1.0f : 1.0f;
    const float ad = det * sg;
    const float eps = ad * 1.0e-6f;
    const float neg_eps = -eps;
    const float ad_eps = ad + eps;
    const bv3 tv = bsub(o, b3ld(tr->v0));
    const float un = bdot(tv, p) * sg;
    if (!(un >= neg_eps && un <= ad_eps)) return 0;
    const bv3 q = bcross(tv, e1);
    const float vn = bdot(d, q) * sg;
    if (!(vn >= neg_eps && un + vn <= ad_eps)) return 0;
    const float t = (bdot(e2, q) * sg) / ad;
    if (!(t >= tmin && t <= tmax)) return 0;
    *to = t;
    *uo = bclamp(un / ad, 0.0f, 1.0f);
    *vo = bclamp(vn / ad, 0.0f, 1.0f);
    return 1;
}

static inline int bslab(const float mn[3], const float mx[3], bv3 o, bv3 inv,
                        float tmin, float tmax, float *tn_out)
{
    const float lx = inv.x < 0.0f ? mx[0] : mn[0];
    const float hx = inv.x < 0.0f ? mn[0] : mx[0];
    const float ly = inv.y < 0.0f ? mx[1] : mn[1];
    const float hy = inv.y < 0.0f ? mn[1] : mx[1];
    const float lz = inv.z < 0.0f ? mx[2] : mn[2];
    const float hz = inv.z < 0.0f ? mn[2] : mx[2];
    const float tn = fmaxf(tmin, fmaxf((lx - o.x) * inv.x,
                                       fmaxf((ly - o.y) * inv.y,
                                             (lz - o.z) * inv.z)));
    const float tfr = fminf((hx - o.x) * inv.x,
                            fminf((hy - o.y) * inv.y, (hz - o.z) * inv.z));
    const float tf = fminf(tmax, tfr * (tfr < 0.0f ? (1.0f - 4.0e-7f) : (1.0f + 4.0e-7f)));
    *tn_out = tn;
    return tn <= tf;
}

typedef struct bhit {
    float t, u, v;
    uint32_t idx, id;
} bhit;

static int btrace_closest(const bm_pbr_scene *s, bv3 o, bv3 d, float tmin,
                          float tmax, uint32_t skip, bhit *h)
{
    h->t = tmax;
    h->u = h->v = 0.0f;
    h->idx = h->id = BM_PBR_INVALID;
    const bv3 inv = b3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
    uint32_t stk[BM_PBR_MAX_DEPTH], sp = 0u, cur = 0u;
    for (;;) {
        if (cur >= s->n_nodes) break;
        const bm_pbr_bvh_node *nd = &s->nodes[cur];
        const float cull = fmaf(fabsf(h->t), 1.0e-6f, h->t);
        float tl = 0.0f, tr = 0.0f;
        const int hl = (nd->lcount > 0u || nd->left != BM_PBR_INVALID) &&
                       bslab(nd->lmin, nd->lmax, o, inv, tmin, cull, &tl);
        const int hr = (nd->rcount > 0u || nd->right != BM_PBR_INVALID) &&
                       bslab(nd->rmin, nd->rmax, o, inv, tmin, cull, &tr);
        uint32_t nl = BM_PBR_INVALID, nr = BM_PBR_INVALID;
        if (hl) {
            if (nd->lcount > 0u) {
                for (uint32_t q = nd->left; q < nd->left + nd->lcount; q++) {
                    const bm_pbr_tri *tri = &s->tris[q];
                    if (tri->id == skip) continue;
                    float t, u, v;
                    if (bisect_tri(tri, o, d, tmin, h->t, &t, &u, &v) &&
                        (t < h->t || tri->id < h->id)) {
                        h->t = t;
                        h->u = u;
                        h->v = v;
                        h->idx = q;
                        h->id = tri->id;
                    }
                }
            } else {
                nl = nd->left;
            }
        }
        if (hr) {
            if (nd->rcount > 0u) {
                for (uint32_t q = nd->right; q < nd->right + nd->rcount; q++) {
                    const bm_pbr_tri *tri = &s->tris[q];
                    if (tri->id == skip) continue;
                    float t, u, v;
                    if (bisect_tri(tri, o, d, tmin, h->t, &t, &u, &v) &&
                        (t < h->t || tri->id < h->id)) {
                        h->t = t;
                        h->u = u;
                        h->v = v;
                        h->idx = q;
                        h->id = tri->id;
                    }
                }
            } else {
                nr = nd->right;
            }
        }
        if (nl != BM_PBR_INVALID && nr != BM_PBR_INVALID) {
            const int near_l = tl <= tr;
            if (sp < BM_PBR_MAX_DEPTH) stk[sp++] = near_l ? nr : nl;
            cur = near_l ? nl : nr;
        } else if (nl != BM_PBR_INVALID) {
            cur = nl;
        } else if (nr != BM_PBR_INVALID) {
            cur = nr;
        } else {
            if (sp == 0u) break;
            cur = stk[--sp];
        }
    }
    return h->idx != BM_PBR_INVALID;
}

static int btrace_any(const bm_pbr_scene *s, bv3 o, bv3 d, float tmin,
                      float tmax, uint32_t skip)
{
    const bv3 inv = b3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
    uint32_t stk[BM_PBR_MAX_DEPTH], sp = 0u, cur = 0u;
    for (;;) {
        if (cur >= s->n_nodes) return 0;
        const bm_pbr_bvh_node *nd = &s->nodes[cur];
        uint32_t n0 = BM_PBR_INVALID, n1 = BM_PBR_INVALID;
        for (int side = 0; side < 2; side++) {
            const uint32_t ref = side == 0 ? nd->left : nd->right;
            const uint32_t cnt = side == 0 ? nd->lcount : nd->rcount;
            if (cnt == 0u && ref == BM_PBR_INVALID) continue;
            float tn;
            if (!bslab(side == 0 ? nd->lmin : nd->rmin,
                       side == 0 ? nd->lmax : nd->rmax, o, inv, tmin, tmax,
                       &tn)) {
                continue;
            }
            if (cnt > 0u) {
                for (uint32_t q = ref; q < ref + cnt; q++) {
                    const bm_pbr_tri *tri = &s->tris[q];
                    if (tri->id == skip) continue;
                    float t, u, v;
                    if (bisect_tri(tri, o, d, tmin, tmax, &t, &u, &v)) return 1;
                }
            } else if (n0 == BM_PBR_INVALID) {
                n0 = ref;
            } else {
                n1 = ref;
            }
        }
        if (n1 != BM_PBR_INVALID) {
            if (sp < BM_PBR_MAX_DEPTH) stk[sp++] = n1;
            cur = n0;
        } else if (n0 != BM_PBR_INVALID) {
            cur = n0;
        } else {
            if (sp == 0u) return 0;
            cur = stk[--sp];
        }
    }
}

// ---------------------------------------------------------------------------
// Baseline 1: Zero-malloc 10-core GCD Binned-SAH BVH2 builder
// ---------------------------------------------------------------------------

typedef struct bsah_box {
    float lo[3], hi[3];
} bsah_box;

static inline void bsah_empty(bsah_box *b)
{
    b->lo[0] = b->lo[1] = b->lo[2] = PVS_FAR;
    b->hi[0] = b->hi[1] = b->hi[2] = -PVS_FAR;
}

static inline void bsah_grow(bsah_box *b, const bsah_box *o)
{
    for (int k = 0; k < 3; k++) {
        b->lo[k] = fminf(b->lo[k], o->lo[k]);
        b->hi[k] = fmaxf(b->hi[k], o->hi[k]);
    }
}

static inline float bsah_area(const bsah_box *b)
{
    const float dx = b->hi[0] - b->lo[0];
    const float dy = b->hi[1] - b->lo[1];
    const float dz = b->hi[2] - b->lo[2];
    if (!(dx >= 0.0f)) return 0.0f;
    return fmaf(dx, dy, fmaf(dy, dz, dz * dx));
}

typedef struct bsah_task {
    uint32_t parent, side, t0, t1, depth, base, used;
} bsah_task;

typedef struct bsah_ws {
    bsah_box *tbox;
    float *cen;
    uint32_t *idx;
    bsah_task *tasks;
    uint32_t cap_tasks;
    uint32_t n_tri;
    const float *tri;
    const uint32_t *tmat;
    bm_pbr_bvh_node *nodes;
    bm_pbr_tri *tris;
    uint32_t *perm;
    float lo_p[3][PVS_PARTS];
    float hi_p[3][PVS_PARTS];
    float pad_ext;
    _Atomic uint32_t next_task;
    uint32_t n_tasks;
} bsah_ws;

static void bsah_prep_part(void *v, size_t c)
{
    bsah_ws *w = (bsah_ws *)v;
    const uint32_t i0 = (uint32_t)((uint64_t)w->n_tri * c / PVS_PARTS);
    const uint32_t i1 = (uint32_t)((uint64_t)w->n_tri * (c + 1u) / PVS_PARTS);
    float lo[3] = {PVS_FAR, PVS_FAR, PVS_FAR};
    float hi[3] = {-PVS_FAR, -PVS_FAR, -PVS_FAR};
    for (uint32_t i = i0; i < i1; i++) {
        const float *t = w->tri + (size_t)i * 9u;
        w->idx[i] = i;
        for (int k = 0; k < 3; k++) {
            const float mn = fminf(t[k], fminf(t[3 + k], t[6 + k]));
            const float mx = fmaxf(t[k], fmaxf(t[3 + k], t[6 + k]));
            w->tbox[i].lo[k] = mn;
            w->tbox[i].hi[k] = mx;
            w->cen[(size_t)i * 3u + (size_t)k] = 0.5f * (mn + mx);
            lo[k] = fminf(lo[k], mn);
            hi[k] = fmaxf(hi[k], mx);
        }
    }
    for (int k = 0; k < 3; k++) {
        w->lo_p[k][c] = lo[k];
        w->hi_p[k][c] = hi[k];
    }
}

static void bsah_pad_part(void *v, size_t c)
{
    bsah_ws *w = (bsah_ws *)v;
    const uint32_t i0 = (uint32_t)((uint64_t)w->n_tri * c / PVS_PARTS);
    const uint32_t i1 = (uint32_t)((uint64_t)w->n_tri * (c + 1u) / PVS_PARTS);
    for (uint32_t i = i0; i < i1; i++) {
        for (int k = 0; k < 3; k++) {
            const float l = w->tbox[i].lo[k], h = w->tbox[i].hi[k];
            w->tbox[i].lo[k] = l - (fabsf(l) + w->pad_ext) * 0x1p-21f;
            w->tbox[i].hi[k] = h + (fabsf(h) + w->pad_ext) * 0x1p-21f;
        }
    }
}

static void bsah_set_child(bm_pbr_bvh_node *nd, uint32_t side,
                           const bsah_box *bx, uint32_t ref, uint32_t cnt)
{
    if (side == 0u) {
        memcpy(nd->lmin, bx->lo, 12u);
        memcpy(nd->lmax, bx->hi, 12u);
        nd->left = ref;
        nd->lcount = cnt;
    } else {
        memcpy(nd->rmin, bx->lo, 12u);
        memcpy(nd->rmax, bx->hi, 12u);
        nd->right = ref;
        nd->rcount = cnt;
    }
}

static uint32_t bsah_split_range(bsah_ws *w, uint32_t t0, uint32_t t1,
                                 uint32_t depth, bsah_box *lb, bsah_box *rb)
{
    if (depth < 40u) {
        float cmin[3] = {PVS_FAR, PVS_FAR, PVS_FAR};
        float cmax[3] = {-PVS_FAR, -PVS_FAR, -PVS_FAR};
        for (uint32_t i = t0; i < t1; i++) {
            const float *c = w->cen + (size_t)w->idx[i] * 3u;
            for (int k = 0; k < 3; k++) {
                cmin[k] = fminf(cmin[k], c[k]);
                cmax[k] = fmaxf(cmax[k], c[k]);
            }
        }
        float scale[3];
        for (int ax = 0; ax < 3; ax++) {
            const float ext = cmax[ax] - cmin[ax];
            scale[ax] = ext > 1e-30f ? (float)PVS_SAH_BINS / ext : 0.0f;
        }
        bsah_box bb[3][PVS_SAH_BINS];
        uint32_t bn[3][PVS_SAH_BINS];
        for (int ax = 0; ax < 3; ax++) {
            for (int i = 0; i < PVS_SAH_BINS; i++) {
                bsah_empty(&bb[ax][i]);
                bn[ax][i] = 0u;
            }
        }
        for (uint32_t i = t0; i < t1; i++) {
            const uint32_t ti = w->idx[i];
            for (int ax = 0; ax < 3; ax++) {
                if (scale[ax] <= 0.0f) continue;
                float v = (w->cen[(size_t)ti * 3u + (size_t)ax] - cmin[ax]) *
                          scale[ax];
                int bi = !(v >= 0.0f) ? 0
                                      : (v >= (float)(PVS_SAH_BINS - 1)
                                             ? PVS_SAH_BINS - 1
                                             : (int)v);
                bsah_grow(&bb[ax][bi], &w->tbox[ti]);
                bn[ax][bi]++;
            }
        }
        float best = INFINITY;
        int bax = -1, bbin = 0;
        for (int ax = 0; ax < 3; ax++) {
            if (scale[ax] <= 0.0f) continue;
            bsah_box racc[PVS_SAH_BINS], acc;
            uint32_t rn[PVS_SAH_BINS], n = 0u;
            bsah_empty(&acc);
            for (int i = PVS_SAH_BINS - 1; i >= 1; i--) {
                bsah_grow(&acc, &bb[ax][i]);
                n += bn[ax][i];
                racc[i] = acc;
                rn[i] = n;
            }
            bsah_empty(&acc);
            n = 0u;
            for (int i = 1; i < PVS_SAH_BINS; i++) {
                bsah_grow(&acc, &bb[ax][i - 1]);
                n += bn[ax][i - 1];
                if (n == 0u || rn[i] == 0u) continue;
                const float cost =
                    fmaf(bsah_area(&acc), (float)n,
                         bsah_area(&racc[i]) * (float)rn[i]);
                if (cost < best) {
                    best = cost;
                    bax = ax;
                    bbin = i;
                    *lb = acc;
                    *rb = racc[i];
                }
            }
        }
        if (bax >= 0) {
            uint32_t i = t0, j = t1;
            while (i < j) {
                const uint32_t ti = w->idx[i];
                float v = (w->cen[(size_t)ti * 3u + (size_t)bax] - cmin[bax]) *
                          scale[bax];
                int bi = !(v >= 0.0f) ? 0
                                      : (v >= (float)(PVS_SAH_BINS - 1)
                                             ? PVS_SAH_BINS - 1
                                             : (int)v);
                if (bi < bbin) {
                    i++;
                } else {
                    j--;
                    w->idx[i] = w->idx[j];
                    w->idx[j] = ti;
                }
            }
            if (i > t0 && i < t1) return i;
        }
    }
    const uint32_t mid = t0 + (t1 - t0) / 2u;
    bsah_empty(lb);
    bsah_empty(rb);
    for (uint32_t i = t0; i < mid; i++) bsah_grow(lb, &w->tbox[w->idx[i]]);
    for (uint32_t i = mid; i < t1; i++) bsah_grow(rb, &w->tbox[w->idx[i]]);
    return mid;
}

static void bsah_build_seq(bsah_ws *w, uint32_t node, uint32_t t0, uint32_t t1,
                           uint32_t depth, uint32_t *next)
{
    for (;;) {
        bsah_box lb, rb;
        const uint32_t mid = bsah_split_range(w, t0, t1, depth, &lb, &rb);
        bm_pbr_bvh_node *nd = &w->nodes[node];
        const uint32_t nl = mid - t0, nr = t1 - mid;
        uint32_t ln = BM_PBR_INVALID, rn = BM_PBR_INVALID;
        if (nl <= BM_PBR_LEAF_MAX) {
            bsah_set_child(nd, 0u, &lb, t0, nl);
        } else {
            ln = (*next)++;
            bsah_set_child(nd, 0u, &lb, ln, 0u);
        }
        if (nr <= BM_PBR_LEAF_MAX) {
            bsah_set_child(nd, 1u, &rb, mid, nr);
        } else {
            rn = (*next)++;
            bsah_set_child(nd, 1u, &rb, rn, 0u);
        }
        if (ln != BM_PBR_INVALID && rn != BM_PBR_INVALID) {
            bsah_build_seq(w, ln, t0, mid, depth + 1u, next);
            node = rn;
            t0 = mid;
        } else if (ln != BM_PBR_INVALID) {
            node = ln;
            t1 = mid;
        } else if (rn != BM_PBR_INVALID) {
            node = rn;
            t0 = mid;
        } else {
            return;
        }
        depth++;
    }
}

static void bsah_split_top(bsah_ws *w, uint32_t node, uint32_t t0, uint32_t t1,
                           uint32_t depth, uint32_t *next_node,
                           uint32_t par_cut)
{
    bsah_box lb, rb;
    const uint32_t mid = bsah_split_range(w, t0, t1, depth, &lb, &rb);
    for (uint32_t side = 0u; side < 2u; side++) {
        const uint32_t a = side == 0u ? t0 : mid;
        const uint32_t e = side == 0u ? mid : t1;
        const bsah_box *bx = side == 0u ? &lb : &rb;
        bm_pbr_bvh_node *nd = &w->nodes[node];
        if (e - a <= BM_PBR_LEAF_MAX) {
            bsah_set_child(nd, side, bx, a, e - a);
        } else if (e - a > par_cut && depth + 1u < 12u &&
                   w->n_tasks + 2u < w->cap_tasks) {
            const uint32_t c = (*next_node)++;
            bsah_set_child(nd, side, bx, c, 0u);
            bsah_split_top(w, c, a, e, depth + 1u, next_node, par_cut);
        } else {
            bsah_set_child(nd, side, bx, BM_PBR_INVALID, 0u);
            bsah_task *tk = &w->tasks[w->n_tasks++];
            tk->parent = node;
            tk->side = side;
            tk->t0 = a;
            tk->t1 = e;
            tk->depth = depth + 1u;
            tk->base = 0u;
            tk->used = 0u;
        }
    }
}

static void bsah_task_part(void *v, size_t c)
{
    (void)c;
    bsah_ws *w = (bsah_ws *)v;
    for (;;) {
        const uint32_t i =
            atomic_fetch_add_explicit(&w->next_task, 1u, memory_order_relaxed);
        if (i >= w->n_tasks) return;
        bsah_task *t = &w->tasks[i];
        uint32_t next = t->base + 1u;
        bsah_build_seq(w, t->base, t->t0, t->t1, t->depth, &next);
        t->used = next - t->base;
    }
}

static void bsah_pack_part(void *v, size_t c)
{
    bsah_ws *w = (bsah_ws *)v;
    const uint32_t i0 = (uint32_t)((uint64_t)w->n_tri * c / PVS_PARTS);
    const uint32_t i1 = (uint32_t)((uint64_t)w->n_tri * (c + 1u) / PVS_PARTS);
    for (uint32_t i = i0; i < i1; i++) {
        const uint32_t ti = w->idx[i];
        const uint32_t m = w->tmat != NULL ? w->tmat[ti] : 0u;
        bm_pbr_pack_tri(w->tri + (size_t)ti * 9u, ti, m, &w->tris[i]);
        w->perm[i] = ti;
    }
}

static uint32_t run_gcd_bvh(bsah_ws *w)
{
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply_f(PVS_PARTS, q, w, bsah_prep_part);
    float ext = 0.0f;
    for (int k = 0; k < 3; k++) {
        float lo = PVS_FAR, hi = -PVS_FAR;
        for (uint32_t c = 0u; c < PVS_PARTS; c++) {
            lo = fminf(lo, w->lo_p[k][c]);
            hi = fmaxf(hi, w->hi_p[k][c]);
        }
        ext = fmaxf(ext, hi - lo);
    }
    w->pad_ext = ext;
    dispatch_apply_f(PVS_PARTS, q, w, bsah_pad_part);
    memset(&w->nodes[0], 0, sizeof w->nodes[0]);
    uint32_t count = 1u;
    if (w->n_tri <= BM_PBR_LEAF_MAX) {
        bsah_box bx;
        bsah_empty(&bx);
        for (uint32_t i = 0u; i < w->n_tri; i++) bsah_grow(&bx, &w->tbox[i]);
        bsah_set_child(&w->nodes[0], 0u, &bx, 0u, w->n_tri);
        bsah_box none;
        memset(&none, 0, sizeof none);
        bsah_set_child(&w->nodes[0], 1u, &none, BM_PBR_INVALID, 0u);
    } else if (w->n_tri <= 4096u) {
        uint32_t next = 1u;
        bsah_build_seq(w, 0u, 0u, w->n_tri, 0u, &next);
        count = next;
    } else {
        w->n_tasks = 0u;
        uint32_t next_node = 1u;
        uint32_t par_cut = w->n_tri / 32u;
        if (par_cut < 2048u) par_cut = 2048u;
        bsah_split_top(w, 0u, 0u, w->n_tri, 0u, &next_node, par_cut);
        uint32_t base = next_node;
        for (uint32_t i = 0u; i < w->n_tasks; i++) {
            w->tasks[i].base = base;
            base += w->tasks[i].t1 - w->tasks[i].t0 - 1u;
        }
        atomic_store_explicit(&w->next_task, 0u, memory_order_relaxed);
        dispatch_apply_f(PVS_PARTS, q, w, bsah_task_part);
        uint32_t dst = next_node;
        for (uint32_t i = 0u; i < w->n_tasks; i++) {
            bsah_task *t = &w->tasks[i];
            const uint32_t src = t->base;
            for (uint32_t j = 0u; j < t->used; j++) {
                bm_pbr_bvh_node nd = w->nodes[src + j];
                if (nd.lcount == 0u) nd.left = nd.left - src + dst;
                if (nd.rcount == 0u) nd.right = nd.right - src + dst;
                w->nodes[dst + j] = nd;
            }
            if (t->side == 0u) {
                w->nodes[t->parent].left = dst;
            } else {
                w->nodes[t->parent].right = dst;
            }
            dst += t->used;
        }
        count = dst;
    }
    dispatch_apply_f(PVS_PARTS, q, w, bsah_pack_part);
    return count;
}

// ---------------------------------------------------------------------------
// Baseline 2: Zero-malloc 10-core GCD NEON 2x2 ray-packet primary tracer
// ---------------------------------------------------------------------------

typedef struct bprim_ctx {
    const bm_pbr_scene *s;
    bcam_basis bc;
    bm_pbr_gbuffer *gbuf;
    _Atomic uint32_t next_row;
} bprim_ctx;

static inline float32x4_t bvfms(float32x4_t a, float32x4_t b, float32x4_t c,
                                float32x4_t d)
{
    return vfmaq_f32(vnegq_f32(vmulq_f32(c, d)), a, b);
}

static inline float32x4_t bvdot3(float32x4_t ax, float32x4_t ay, float32x4_t az,
                                 float32x4_t bx, float32x4_t by, float32x4_t bz)
{
    return vfmaq_f32(vfmaq_f32(vmulq_f32(ax, bx), ay, by), az, bz);
}

static void bprim_part(void *v, size_t c)
{
    (void)c;
    bprim_ctx *ctx = (bprim_ctx *)v;
    const bm_pbr_scene *s = ctx->s;
    const bcam_basis *bc = &ctx->bc;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t big = vdupq_n_f32(PVS_FAR);
    for (;;) {
        const uint32_t y0 =
            atomic_fetch_add_explicit(&ctx->next_row, 2u, memory_order_relaxed);
        if (y0 >= bc->h) return;
        for (uint32_t x0 = 0u; x0 < bc->w; x0 += 2u) {
            float dx[4], dy[4], dz[4];
            uint32_t act[4];
            for (uint32_t k = 0u; k < 4u; k++) {
                const uint32_t x = x0 + (k & 1u), y = y0 + (k >> 1);
                const int in = x < bc->w && y < bc->h;
                act[k] = in ? 0xFFFFFFFFu : 0u;
                const bv3 d = bcam_dir(bc, (float)(in ? x : x0) + 0.5f,
                                       (float)(in ? y : y0) + 0.5f);
                dx[k] = d.x;
                dy[k] = d.y;
                dz[k] = d.z;
            }
            const float32x4_t ox = vdupq_n_f32(bc->eye.x);
            const float32x4_t oy = vdupq_n_f32(bc->eye.y);
            const float32x4_t oz = vdupq_n_f32(bc->eye.z);
            const float32x4_t vdx = vld1q_f32(dx), vdy = vld1q_f32(dy),
                              vdz = vld1q_f32(dz);
            const float32x4_t ix = vdivq_f32(one, vdx);
            const float32x4_t iy = vdivq_f32(one, vdy);
            const float32x4_t iz = vdivq_f32(one, vdz);
            const uint32x4_t sx = vcltq_f32(ix, zero);
            const uint32x4_t sy = vcltq_f32(iy, zero);
            const uint32x4_t sz = vcltq_f32(iz, zero);
            float32x4_t bt = big, bu = zero, bv = zero;
            uint32x4_t bid = vdupq_n_u32(BM_PBR_INVALID);
            uint32x4_t bidx = vdupq_n_u32(BM_PBR_INVALID);
            const uint32x4_t active = vld1q_u32(act);
            uint32_t stk[BM_PBR_MAX_DEPTH], sp = 0u, cur = 0u;
            for (;;) {
                if (cur >= s->n_nodes) break;
                const bm_pbr_bvh_node *nd = &s->nodes[cur];
                uint32_t nxt[2] = {0u, 0u}, nn = 0u;
                float key[2] = {0.0f, 0.0f};
                for (int side = 0; side < 2; side++) {
                    const uint32_t ref = side == 0 ? nd->left : nd->right;
                    const uint32_t cnt = side == 0 ? nd->lcount : nd->rcount;
                    if (cnt == 0u && ref == BM_PBR_INVALID) continue;
                    const float *mn = side == 0 ? nd->lmin : nd->rmin;
                    const float *mx = side == 0 ? nd->lmax : nd->rmax;
                    const float32x4_t mnx = vdupq_n_f32(mn[0]), mxx = vdupq_n_f32(mx[0]);
                    const float32x4_t mny = vdupq_n_f32(mn[1]), mxy = vdupq_n_f32(mx[1]);
                    const float32x4_t mnz = vdupq_n_f32(mn[2]), mxz = vdupq_n_f32(mx[2]);
                    const float32x4_t t0x = vmulq_f32(vsubq_f32(vbslq_f32(sx, mxx, mnx), ox), ix);
                    const float32x4_t t1x = vmulq_f32(vsubq_f32(vbslq_f32(sx, mnx, mxx), ox), ix);
                    const float32x4_t t0y = vmulq_f32(vsubq_f32(vbslq_f32(sy, mxy, mny), oy), iy);
                    const float32x4_t t1y = vmulq_f32(vsubq_f32(vbslq_f32(sy, mny, mxy), oy), iy);
                    const float32x4_t t0z = vmulq_f32(vsubq_f32(vbslq_f32(sz, mxz, mnz), oz), iz);
                    const float32x4_t t1z = vmulq_f32(vsubq_f32(vbslq_f32(sz, mnz, mxz), oz), iz);
                    const float32x4_t tn = vmaxnmq_f32(zero, vmaxnmq_f32(t0x, vmaxnmq_f32(t0y, t0z)));
                    const float32x4_t cull = vfmaq_f32(bt, vabsq_f32(bt), vdupq_n_f32(1.0e-6f));
                    const float32x4_t tfr = vminnmq_f32(t1x, vminnmq_f32(t1y, t1z));
                    const float32x4_t sfac = vbslq_f32(vcltq_f32(tfr, zero), vdupq_n_f32(1.0f - 4.0e-7f), vdupq_n_f32(1.0f + 4.0e-7f));
                    const float32x4_t tf = vminnmq_f32(cull, vmulq_f32(tfr, sfac));
                    const uint32x4_t m = vandq_u32(vcleq_f32(tn, tf), active);
                    if (vmaxvq_u32(m) == 0u) continue;
                    if (cnt > 0u) {
                        for (uint32_t q = ref; q < ref + cnt; q++) {
                            const bm_pbr_tri *tr = &s->tris[q];
                            const float32x4_t e1x = vdupq_n_f32(tr->e1[0]), e1y = vdupq_n_f32(tr->e1[1]), e1z = vdupq_n_f32(tr->e1[2]);
                            const float32x4_t e2x = vdupq_n_f32(tr->e2[0]), e2y = vdupq_n_f32(tr->e2[1]), e2z = vdupq_n_f32(tr->e2[2]);
                            const float32x4_t px = bvfms(vdy, e2z, vdz, e2y);
                            const float32x4_t py = bvfms(vdz, e2x, vdx, e2z);
                            const float32x4_t pz = bvfms(vdx, e2y, vdy, e2x);
                            const float32x4_t det = bvdot3(e1x, e1y, e1z, px, py, pz);
                            const uint32x4_t nz = vmvnq_u32(vceqq_f32(det, zero));
                            const float32x4_t sg = vbslq_f32(vcltq_f32(det, zero), vdupq_n_f32(-1.0f), one);
                            const float32x4_t ad = vmulq_f32(det, sg);
                            const float32x4_t eps = vmulq_f32(ad, vdupq_n_f32(1.0e-6f));
                            const float32x4_t neg_eps = vnegq_f32(eps);
                            const float32x4_t ad_eps = vaddq_f32(ad, eps);
                            const float32x4_t tx = vsubq_f32(ox, vdupq_n_f32(tr->v0[0]));
                            const float32x4_t ty = vsubq_f32(oy, vdupq_n_f32(tr->v0[1]));
                            const float32x4_t tz = vsubq_f32(oz, vdupq_n_f32(tr->v0[2]));
                            const float32x4_t un = vmulq_f32(bvdot3(tx, ty, tz, px, py, pz), sg);
                            uint32x4_t ok = vandq_u32(active, nz);
                            ok = vandq_u32(ok, vandq_u32(vcgeq_f32(un, neg_eps), vcleq_f32(un, ad_eps)));
                            if (vmaxvq_u32(ok) == 0u) continue;
                            const float32x4_t qx = bvfms(ty, e1z, tz, e1y);
                            const float32x4_t qy = bvfms(tz, e1x, tx, e1z);
                            const float32x4_t qz = bvfms(tx, e1y, ty, e1x);
                            const float32x4_t vn = vmulq_f32(bvdot3(vdx, vdy, vdz, qx, qy, qz), sg);
                            ok = vandq_u32(ok, vandq_u32(vcgeq_f32(vn, neg_eps), vcleq_f32(vaddq_f32(un, vn), ad_eps)));
                            if (vmaxvq_u32(ok) == 0u) continue;
                            const float32x4_t t = vdivq_f32(vmulq_f32(bvdot3(e2x, e2y, e2z, qx, qy, qz), sg), ad);
                            ok = vandq_u32(ok, vandq_u32(vcgeq_f32(t, zero), vcleq_f32(t, bt)));
                            const uint32x4_t tid = vdupq_n_u32(tr->id);
                            ok = vandq_u32(ok, vorrq_u32(vcltq_f32(t, bt), vcltq_u32(tid, bid)));
                            if (vmaxvq_u32(ok) == 0u) continue;
                            bt = vbslq_f32(ok, t, bt);
                            bu = vbslq_f32(ok, vminnmq_f32(one, vmaxnmq_f32(zero, vdivq_f32(un, ad))), bu);
                            bv = vbslq_f32(ok, vminnmq_f32(one, vmaxnmq_f32(zero, vdivq_f32(vn, ad))), bv);
                            bid = vbslq_u32(ok, tid, bid);
                            bidx = vbslq_u32(ok, vdupq_n_u32(q), bidx);
                        }
                    } else {
                        key[nn] = vminvq_f32(vbslq_f32(m, tn, big));
                        nxt[nn++] = ref;
                    }
                }
                if (nn == 2u) {
                    const uint32_t f = key[0] <= key[1] ? 0u : 1u;
                    if (sp < BM_PBR_MAX_DEPTH) stk[sp++] = nxt[1u - f];
                    cur = nxt[f];
                } else if (nn == 1u) {
                    cur = nxt[0];
                } else {
                    if (sp == 0u) break;
                    cur = stk[--sp];
                }
            }
            float obt[4], obu[4], obv[4];
            uint32_t obid[4], obidx[4];
            vst1q_f32(obt, bt);
            vst1q_f32(obu, bu);
            vst1q_f32(obv, bv);
            vst1q_u32(obid, bid);
            vst1q_u32(obidx, bidx);
            for (uint32_t k = 0u; k < 4u; k++) {
                const uint32_t x = x0 + (k & 1u), y = y0 + (k >> 1);
                if (x >= bc->w || y >= bc->h) continue;
                bm_pbr_gbuffer g;
                memset(&g, 0, sizeof g);
                g.hit_t = -1.0f;
                g.tri_id = BM_PBR_INVALID;
                g.wo[0] = -dx[k];
                g.wo[1] = -dy[k];
                g.wo[2] = -dz[k];
                if (obidx[k] != BM_PBR_INVALID) {
                    const bm_pbr_tri *tr = &s->tris[obidx[k]];
                    const bv3 d = b3(dx[k], dy[k], dz[k]);
                    const bv3 xh = bmad(bc->eye, obt[k], d);
                    bv3 n = bnorm(bcross(b3ld(tr->e1), b3ld(tr->e2)));
                    if (bdot(n, d) > 0.0f) n = bneg(n);
                    const uint32_t mi = tr->mat < s->n_mat ? tr->mat : s->n_mat - 1u;
                    const bm_pbr_material *m = &s->mats[mi];
                    g.pos[0] = xh.x;
                    g.pos[1] = xh.y;
                    g.pos[2] = xh.z;
                    g.hit_t = obt[k];
                    g.normal[0] = n.x;
                    g.normal[1] = n.y;
                    g.normal[2] = n.z;
                    g.tri_id = obid[k];
                    g.mat_id = mi;
                    memcpy(g.albedo, m->albedo, 12u);
                    g.roughness = m->roughness;
                    g.metallic = m->metallic;
                    g.bary[0] = obu[k];
                    g.bary[1] = obv[k];
                    if (bc->has_prev) {
                        const bv3 pv = bsub(xh, bc->peye);
                        const float pz = bdot(pv, bc->pfwd);
                        if (pz > 0.0f) {
                            const float sxp = bdot(pv, bc->pright) / (pz * bc->pth * bc->aspect);
                            const float syp = bdot(pv, bc->pupv) / (pz * bc->pth);
                            g.motion[0] = (sxp + 1.0f) * 0.5f * (float)bc->w - ((float)x + 0.5f);
                            g.motion[1] = (1.0f - syp) * 0.5f * (float)bc->h - ((float)y + 0.5f);
                        } else {
                            g.motion[0] = g.motion[1] = 1073741824.0f;
                        }
                    }
                }
                ctx->gbuf[(size_t)y * bc->w + x] = g;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Baselines 3-5: Independent GGX-VNDF, NEE-MIS, ReSTIR DI & Path Tracer (10T)
// ---------------------------------------------------------------------------

typedef struct bsurf {
    bv3 x, o, n, wo, t, b, lwo, le, alb, f0d;
    float a, m, eo, eavg;
    uint32_t tri, type, ms;
} bsurf;

static inline float bggx_d(float a2, float hz)
{
    const float t = fmaf(hz * hz, a2 - 1.0f, 1.0f);
    return a2 / (PVS_PI * t * t);
}

static inline float bggx_lam(float a2, bv3 w)
{
    const float t = fmaf(w.x, w.x, w.y * w.y);
    return 0.5f * (sqrtf(fmaf(a2, t / (w.z * w.z), 1.0f)) - 1.0f);
}

static inline bv3 bschlick(bv3 f0, float c)
{
    const float m = bclamp(1.0f - c, 0.0f, 1.0f);
    const float m2 = m * m;
    const float m5 = m2 * m2 * m;
    return b3(fmaf(1.0f - f0.x, m5, f0.x), fmaf(1.0f - f0.y, m5, f0.y),
              fmaf(1.0f - f0.z, m5, f0.z));
}

static inline float bschlick1(float f0, float c)
{
    const float m = bclamp(1.0f - c, 0.0f, 1.0f);
    const float m2 = m * m;
    return fmaf(1.0f - f0, m2 * m2 * m, f0);
}

static inline float bms_f1(float f0, float eavg)
{
    const float fa = fmaf(1.0f - f0, 0.047619047619047616f, f0);
    return fa * fa * eavg / (1.0f - fa * (1.0f - eavg));
}

static void bsurf_init(const bm_pbr_scene *s, bsurf *sf, bv3 x, bv3 n, bv3 wo,
                       uint32_t tri, uint32_t mi)
{
    const bm_pbr_material *m = &s->mats[mi < s->n_mat ? mi : s->n_mat - 1u];
    sf->x = x;
    sf->o = boffset_ray(x, n);
    sf->n = n;
    sf->wo = wo;
    sf->tri = tri;
    sf->type = m->type;
    sf->le = b3ld(m->emission);
    sf->alb = b3ld(m->albedo);
    const float r = (m->ior - 1.0f) / (m->ior + 1.0f);
    sf->f0d = b3(r * r, r * r, r * r);
    sf->a = bclamp(m->roughness, BM_PBR_MIN_ROUGHNESS, 1.0f);
    sf->m = m->metallic;
    sf->ms = (m->type == BM_PBR_GGX && (m->flags & BM_PBR_MAT_MULTISCATTER) != 0u) ? 1u : 0u;
    bonb(n, &sf->t, &sf->b);
    sf->lwo = b3(bdot(wo, sf->t), bdot(wo, sf->b), bdot(wo, n));
    if (!(sf->lwo.z > 1.0e-6f)) sf->lwo.z = 1.0e-6f;
    sf->eo = sf->ms ? bm_pbr_ggx_albedo(sf->lwo.z, sf->a) : 1.0f;
    sf->eavg = sf->ms ? bm_pbr_ggx_albedo_avg(sf->a) : 1.0f;
}

static inline float blobe_pcos(const bsurf *sf)
{
    if (sf->type == BM_PBR_LAMBERT) return 1.0f;
    float p = (1.0f - sf->m) * 0.5f;
    if (sf->ms) p = fmaf(sf->m, 1.0f - sf->eo, p);
    return bclamp(p, 0.0f, 1.0f);
}

static bv3 bbsdf_eval(const bsurf *sf, bv3 wi, float *pdf)
{
    if (!(sf->lwo.z > 1.0e-6f) || !(wi.z > 1.0e-6f)) {
        *pdf = 0.0f;
        return b3(0, 0, 0);
    }
    if (sf->type == BM_PBR_LAMBERT) {
        *pdf = wi.z * PVS_INV_PI;
        return bsc(sf->alb, PVS_INV_PI);
    }
    const float a2 = sf->a * sf->a;
    const bv3 h = bnorm(badd(sf->lwo, wi));
    const float d = bggx_d(a2, h.z);
    const float lo = bggx_lam(a2, sf->lwo), li = bggx_lam(a2, wi);
    const float g2 = 1.0f / (1.0f + lo + li), g1 = 1.0f / (1.0f + lo);
    const float dh = bdot(sf->lwo, h);
    const float spec = d * g2 / (4.0f * sf->lwo.z * wi.z);
    bv3 f = badd(bsc(bschlick(sf->alb, dh), sf->m * spec),
                 bsc(bschlick(sf->f0d, dh), (1.0f - sf->m) * spec));
    const float kd = (1.0f - sf->m) * (1.0f - bschlick1(sf->f0d.x, sf->lwo.z));
    f = bmad(f, kd * PVS_INV_PI, sf->alb);
    if (sf->ms && 1.0f - sf->eavg > 1.0e-6f) {
        const float ei = bm_pbr_ggx_albedo(wi.z, sf->a);
        const float base =
            (1.0f - sf->eo) * (1.0f - ei) / (PVS_PI * (1.0f - sf->eavg));
        const bv3 mc = b3(bms_f1(sf->alb.x, sf->eavg),
                          bms_f1(sf->alb.y, sf->eavg),
                          bms_f1(sf->alb.z, sf->eavg));
        const bv3 md = b3(bms_f1(sf->f0d.x, sf->eavg),
                          bms_f1(sf->f0d.y, sf->eavg),
                          bms_f1(sf->f0d.z, sf->eavg));
        f = badd(f, bsc(badd(bsc(mc, sf->m), bsc(md, 1.0f - sf->m)), base));
    }
    const float pc = blobe_pcos(sf);
    const float pv = g1 * d / (4.0f * sf->lwo.z);
    *pdf = fmaf(1.0f - pc, pv, pc * wi.z * PVS_INV_PI);
    return f;
}

static int bbsdf_sample(const bsurf *sf, float u0, float u1, float u2, bv3 *wi)
{
    if (u0 < blobe_pcos(sf)) {
        const float r = sqrtf(u1);
        float sn, cs;
        bsincos_2pi(u2, &sn, &cs);
        *wi = b3(r * cs, r * sn, sqrtf(fmaxf(0.0f, 1.0f - u1)));
    } else {
        const bv3 vh = bnorm(b3(sf->a * sf->lwo.x, sf->a * sf->lwo.y, sf->lwo.z));
        const float ls = fmaf(vh.x, vh.x, vh.y * vh.y);
        bv3 t1 = ls > 0.0f ? b3(-vh.y / sqrtf(ls), vh.x / sqrtf(ls), 0.0f)
                           : b3(1.0f, 0.0f, 0.0f);
        const bv3 t2 = bcross(vh, t1);
        const float r = sqrtf(u1);
        float sn, cs;
        bsincos_2pi(u2, &sn, &cs);
        const float p1 = r * cs;
        const float s = 0.5f * (1.0f + vh.z);
        const float p2 = fmaf(1.0f - s, sqrtf(fmaxf(0.0f, 1.0f - p1 * p1)), s * r * sn);
        const float pz = sqrtf(fmaxf(0.0f, 1.0f - p1 * p1 - p2 * p2));
        const bv3 nh = bmad(bmad(bsc(t1, p1), p2, t2), pz, vh);
        const bv3 h = bnorm(b3(sf->a * nh.x, sf->a * nh.y, fmaxf(0.0f, nh.z)));
        *wi = bsub(bsc(h, 2.0f * bdot(sf->lwo, h)), sf->lwo);
    }
    return wi->z > 1.0e-6f;
}

static inline float bpow_w(float a, float b)
{
    if (!(a > 0.0f)) return 0.0f;
    const float r = b / a;
    return 1.0f / fmaf(r, r, 1.0f);
}

static inline uint32_t blight_pick(const bm_pbr_scene *s, float u0, float u1)
{
    uint32_t j = (uint32_t)(u0 * (float)s->n_light);
    if (j >= s->n_light) j = s->n_light - 1u;
    const bm_pbr_light *l = &s->lights[j];
    return (u1 < l->q) ? j : (l->alias < s->n_light ? l->alias : j);
}

static bv3 bnee_sample(const bm_pbr_scene *s, const bsurf *sf, float u0,
                       float u1, float u2, float u3)
{
    const bv3 z = b3(0, 0, 0);
    const uint32_t li = blight_pick(s, u0, u1);
    const bm_pbr_light *l = &s->lights[li];
    const float su = sqrtf(u2);
    const bv3 y = bmad(bmad(b3ld(l->v0), su * (1.0f - u3), b3ld(l->e1)),
                       su * u3, b3ld(l->e2));
    bv3 wi = bsub(y, sf->o);
    const float d2 = bdot(wi, wi);
    if (!(d2 > 0.0f)) return z;
    const float dist = sqrtf(d2);
    wi = b3(wi.x / dist, wi.y / dist, wi.z / dist);
    const float cx = bdot(sf->n, wi);
    if (!(cx > 0.0f)) return z;
    const float cl = fabsf(bdot(bnorm(bcross(b3ld(l->e1), b3ld(l->e2))), wi));
    if (!(cl > 0.0f)) return z;
    const bv3 lwi = b3(bdot(wi, sf->t), bdot(wi, sf->b), bdot(wi, sf->n));
    if (!(lwi.z > 1.0e-6f)) return z;
    float pb = 0.0f;
    const bv3 f = bbsdf_eval(sf, lwi, &pb);
    if (!(bmaxc(f) > 0.0f)) return z;
    const float pl = l->prob * d2 / (l->area * cl);
    if (!(pl > 0.0f) || !isfinite(pl)) return z;
    if (btrace_any(s, sf->o, wi, 0.0f, dist * 0.9999f, sf->tri)) return z;
    return bsc(bmul(f, b3ld(l->le)), cx * bpow_w(pl, pb) / pl);
}

typedef struct bshade_ctx {
    const bm_pbr_scene *s;
    bcam_basis bc;
    const bm_pbr_gbuffer *gbuf;
    const bm_pbr_gbuffer *pgbuf;
    const bm_pbr_reservoir *pres;
    bm_pbr_reservoir *r1;
    bm_pbr_reservoir *rout;
    float *rad;
    bm_pbr_restir_cfg rcfg;
    uint32_t bounces;
    _Atomic uint32_t next_row;
} bshade_ctx;

static void bdirect_part(void *v, size_t c)
{
    (void)c;
    bshade_ctx *ctx = (bshade_ctx *)v;
    const bm_pbr_scene *s = ctx->s;
    const bcam_basis *bc = &ctx->bc;
    for (;;) {
        const uint32_t y =
            atomic_fetch_add_explicit(&ctx->next_row, 1u, memory_order_relaxed);
        if (y >= bc->h) return;
        for (uint32_t x = 0u; x < bc->w; x++) {
            const uint32_t pix = y * bc->w + x;
            const bm_pbr_gbuffer *g = &ctx->gbuf[pix];
            float *o = ctx->rad + (size_t)pix * 4u;
            if (g->tri_id == BM_PBR_INVALID) {
                o[0] = o[1] = o[2] = o[3] = 0.0f;
                continue;
            }
            bsurf sf;
            bsurf_init(s, &sf, b3ld(g->pos), bnorm(b3ld(g->normal)),
                       bnorm(b3ld(g->wo)), g->tri_id, g->mat_id);
            brng r;
            brng_init(&r, bc, pix, 0u, 1u);
            const float a0 = brng_u(&r), a1 = brng_u(&r), a2 = brng_u(&r),
                        a3 = brng_u(&r);
            const float b0 = brng_u(&r), b1 = brng_u(&r), b2 = brng_u(&r);
            bv3 acc = b3(0, 0, 0);
            if (s->n_light > 0u && sf.type != BM_PBR_MIRROR) {
                acc = badd(acc, bnee_sample(s, &sf, a0, a1, a2, a3));
            }
            bv3 wi, wgt;
            float pb = 0.0f;
            int delta = 0, ok = 1;
            if (sf.type == BM_PBR_MIRROR) {
                wi = bmad(bmad(bsc(sf.t, -sf.lwo.x), -sf.lwo.y, sf.b), sf.lwo.z, sf.n);
                wgt = bschlick(sf.alb, sf.lwo.z);
                delta = 1;
            } else {
                bv3 lwi;
                ok = bbsdf_sample(&sf, b0, b1, b2, &lwi);
                if (ok) {
                    const bv3 f = bbsdf_eval(&sf, lwi, &pb);
                    ok = pb > 0.0f;
                    wgt = bsc(f, lwi.z / pb);
                    wi = bmad(bmad(bsc(sf.t, lwi.x), lwi.y, sf.b), lwi.z, sf.n);
                }
            }
            if (ok) {
                bhit h;
                if (btrace_closest(s, sf.o, wi, 0.0f, PVS_FAR, sf.tri, &h)) {
                    const bm_pbr_tri *tr = &s->tris[h.idx];
                    const uint32_t mi = tr->mat < s->n_mat ? tr->mat : s->n_mat - 1u;
                    const bv3 le = b3ld(s->mats[mi].emission);
                    if (bmaxc(le) > 0.0f) {
                        float w = 1.0f;
                        if (!delta && s->n_light > 0u && s->light_power > 0.0f) {
                            const float cl = fabsf(bdot(bnorm(bcross(b3ld(tr->e1), b3ld(tr->e2))), wi));
                            const float pl = cl > 0.0f ? blum(le) * (h.t * h.t) / (s->light_power * cl) : 0.0f;
                            w = bpow_w(pb, pl);
                        }
                        acc = badd(acc, bsc(bmul(wgt, le), w));
                    }
                } else {
                    acc = badd(acc, bmul(wgt, b3ld(s->env)));
                }
            }
            o[0] = sf.le.x + acc.x;
            o[1] = sf.le.y + acc.y;
            o[2] = sf.le.z + acc.z;
            o[3] = 1.0f;
        }
    }
}

typedef struct blsamp {
    bv3 f, wi;
    float p, dist;
} blsamp;

static blsamp brestir_eval(const bm_pbr_scene *s, const bsurf *sf, uint32_t li,
                           float b1, float b2)
{
    blsamp r = {b3(0, 0, 0), b3(0, 0, 1), 0.0f, 0.0f};
    if (li >= s->n_light || sf->type == BM_PBR_MIRROR) return r;
    const bm_pbr_light *l = &s->lights[li];
    const bv3 y = bmad(bmad(b3ld(l->v0), b1, b3ld(l->e1)), b2, b3ld(l->e2));
    const bv3 wv = bsub(y, sf->o);
    const float d2 = bdot(wv, wv);
    if (!(d2 > 0.0f)) return r;
    const float dist = sqrtf(d2);
    const bv3 wi = b3(wv.x / dist, wv.y / dist, wv.z / dist);
    const float cx = bdot(sf->n, wi);
    if (!(cx > 0.0f)) return r;
    const float cl = fabsf(bdot(bnorm(bcross(b3ld(l->e1), b3ld(l->e2))), wi));
    if (!(cl > 0.0f)) return r;
    const bv3 lwi = b3(bdot(wi, sf->t), bdot(wi, sf->b), bdot(wi, sf->n));
    if (!(lwi.z > 1.0e-6f)) return r;
    float pb = 0.0f;
    const bv3 fv = bsc(bmul(bbsdf_eval(sf, lwi, &pb), b3ld(l->le)), cx * cl / d2);
    const float p = blum(fv);
    if (!(p > 0.0f) || !isfinite(p)) return r;
    r.f = fv;
    r.wi = wi;
    r.p = p;
    r.dist = dist;
    return r;
}

static void brestir_a_part(void *v, size_t c)
{
    (void)c;
    bshade_ctx *ctx = (bshade_ctx *)v;
    const bm_pbr_scene *s = ctx->s;
    const bcam_basis *bc = &ctx->bc;
    for (;;) {
        const uint32_t y =
            atomic_fetch_add_explicit(&ctx->next_row, 1u, memory_order_relaxed);
        if (y >= bc->h) return;
        for (uint32_t x = 0u; x < bc->w; x++) {
            const uint32_t pix = y * bc->w + x;
            const bm_pbr_gbuffer *g = &ctx->gbuf[pix];
            bm_pbr_reservoir rc;
            memset(&rc, 0, sizeof rc);
            rc.light = BM_PBR_INVALID;
            if (g->tri_id == BM_PBR_INVALID || s->n_light == 0u) {
                ctx->r1[pix] = rc;
                continue;
            }
            bsurf sf;
            bsurf_init(s, &sf, b3ld(g->pos), bnorm(b3ld(g->normal)),
                       bnorm(b3ld(g->wo)), g->tri_id, g->mat_id);
            if (sf.type == BM_PBR_MIRROR) {
                ctx->r1[pix] = rc;
                continue;
            }
            brng r;
            brng_init(&r, bc, pix, 0u, 2u);
            float wsum = 0.0f, sb1 = 0.0f, sb2 = 0.0f;
            uint32_t sel = BM_PBR_INVALID;
            blsamp sls = {b3(0, 0, 0), b3(0, 0, 1), 0.0f, 0.0f};
            for (uint32_t k = 0u; k < ctx->rcfg.candidates; k++) {
                const float u0 = brng_u(&r), u1 = brng_u(&r), u2 = brng_u(&r),
                            u3 = brng_u(&r), us = brng_u(&r);
                const uint32_t li = blight_pick(s, u0, u1);
                const float su = sqrtf(u2);
                const float b1 = su * (1.0f - u3), b2 = su * u3;
                const blsamp ls = brestir_eval(s, &sf, li, b1, b2);
                const bm_pbr_light *l = &s->lights[li];
                const float src = l->prob / l->area;
                const float w = ls.p > 0.0f && src > 0.0f ? ls.p / src : 0.0f;
                if (!(w > 0.0f) || !isfinite(w)) continue;
                wsum += w;
                if (us * wsum < w) {
                    sel = li;
                    sb1 = b1;
                    sb2 = b2;
                    sls = ls;
                }
            }
            const float mc = (float)ctx->rcfg.candidates;
            rc.M = mc;
            if (sel != BM_PBR_INVALID && isfinite(wsum)) {
                rc.light = sel;
                rc.u = sb1;
                rc.v = sb2;
                rc.p_hat = sls.p;
                rc.W = !btrace_any(s, sf.o, sls.wi, 0.0f, sls.dist * 0.9999f, sf.tri)
                           ? wsum / (mc * sls.p)
                           : 0.0f;
            }
            if ((ctx->rcfg.flags & BM_PBR_RESTIR_TEMPORAL) != 0u &&
                ctx->pgbuf != NULL && ctx->pres != NULL && bc->has_prev) {
                const float px = (float)x + 0.5f + g->motion[0];
                const float py = (float)y + 0.5f + g->motion[1];
                if (fabsf(g->motion[0]) < 536870912.0f &&
                    fabsf(g->motion[1]) < 536870912.0f && px >= 0.0f &&
                    px < (float)bc->w && py >= 0.0f && py < (float)bc->h) {
                    uint32_t qx = (uint32_t)px, qy = (uint32_t)py;
                    if (qx >= bc->w) qx = bc->w - 1u;
                    if (qy >= bc->h) qy = bc->h - 1u;
                    const uint32_t q = qy * bc->w + qx;
                    const bm_pbr_gbuffer *pg = &ctx->pgbuf[q];
                    if (pg->tri_id != BM_PBR_INVALID) {
                        bsurf st;
                        bsurf_init(s, &st, b3ld(pg->pos), bnorm(b3ld(pg->normal)),
                                   bnorm(b3ld(pg->wo)), pg->tri_id, pg->mat_id);
                        const bm_pbr_reservoir pr = ctx->pres[q];
                        if (st.type != BM_PBR_MIRROR &&
                            bdot(sf.n, st.n) >= 0.9f &&
                            blen(bsub(sf.x, st.x)) <= 0.1f * g->hit_t &&
                            isfinite(pr.M) && pr.M > 0.0f) {
                            const float mt = fminf(pr.M, (float)(ctx->rcfg.history_cap * ctx->rcfg.candidates));
                            float wc = 0.0f, wt = 0.0f, pct = 0.0f;
                            if (rc.light != BM_PBR_INVALID && rc.W > 0.0f) {
                                const blsamp lt = brestir_eval(s, &st, rc.light, rc.u, rc.v);
                                float ptc = lt.p;
                                if (ptc > 0.0f && btrace_any(s, st.o, lt.wi, 0.0f, lt.dist * 0.9999f, st.tri))
                                    ptc = 0.0f;
                                const float num = mc * rc.p_hat;
                                wc = num / fmaf(mt, ptc, num) * rc.p_hat * rc.W;
                            }
                            if (pr.light < s->n_light && isfinite(pr.W) && pr.W > 0.0f) {
                                const blsamp lt = brestir_eval(s, &st, pr.light, pr.u, pr.v);
                                if (lt.p > 0.0f) {
                                    const blsamp lc = brestir_eval(s, &sf, pr.light, pr.u, pr.v);
                                    pct = lc.p;
                                    if (pct > 0.0f && btrace_any(s, sf.o, lc.wi, 0.0f, lc.dist * 0.9999f, sf.tri))
                                        pct = 0.0f;
                                    if (pct > 0.0f) {
                                        const float num = mt * lt.p;
                                        wt = num / fmaf(mc, pct, num) * pct * pr.W;
                                    }
                                }
                            }
                            rc.M = mc + mt;
                            const float ws = wc + wt;
                            if (!(ws > 0.0f) || !isfinite(ws)) {
                                rc.W = 0.0f;
                            } else if (wt > 0.0f && brng_u(&r) * ws < wt) {
                                rc.light = pr.light;
                                rc.u = pr.u;
                                rc.v = pr.v;
                                rc.p_hat = pct;
                                rc.W = ws / pct;
                            } else {
                                rc.W = ws / rc.p_hat;
                            }
                        }
                    }
                }
            }
            ctx->r1[pix] = rc;
        }
    }
}

static void brestir_b_part(void *v, size_t c)
{
    (void)c;
    bshade_ctx *ctx = (bshade_ctx *)v;
    const bm_pbr_scene *s = ctx->s;
    const bcam_basis *bc = &ctx->bc;
    for (;;) {
        const uint32_t y =
            atomic_fetch_add_explicit(&ctx->next_row, 1u, memory_order_relaxed);
        if (y >= bc->h) return;
        for (uint32_t x = 0u; x < bc->w; x++) {
            const uint32_t pix = y * bc->w + x;
            const bm_pbr_gbuffer *g = &ctx->gbuf[pix];
            float *o = ctx->rad + (size_t)pix * 4u;
            bm_pbr_reservoir ro;
            memset(&ro, 0, sizeof ro);
            ro.light = BM_PBR_INVALID;
            if (g->tri_id == BM_PBR_INVALID) {
                ctx->rout[pix] = ro;
                o[0] = o[1] = o[2] = o[3] = 0.0f;
                continue;
            }
            bsurf sc;
            bsurf_init(s, &sc, b3ld(g->pos), bnorm(b3ld(g->normal)),
                       bnorm(b3ld(g->wo)), g->tri_id, g->mat_id);
            if (s->n_light == 0u || sc.type == BM_PBR_MIRROR) {
                ctx->rout[pix] = ro;
                o[0] = sc.le.x;
                o[1] = sc.le.y;
                o[2] = sc.le.z;
                o[3] = 1.0f;
                continue;
            }
            uint32_t dq[5], nd = 1u;
            dq[0] = pix;
            brng r;
            brng_init(&r, bc, pix, 0u, 3u);
            for (uint32_t k = 0u; k < ctx->rcfg.n_spatial; k++) {
                const float rad = ctx->rcfg.radius * sqrtf(brng_u(&r));
                float sn, cs;
                bsincos_2pi(brng_u(&r), &sn, &cs);
                const float dxf = floorf(fmaf(rad, cs, 0.5f));
                const float dyf = floorf(fmaf(rad, sn, 0.5f));
                if (dxf == 0.0f && dyf == 0.0f) continue;
                const int nx = (int)x + (int)dxf, ny = (int)y + (int)dyf;
                if (nx < 0 || nx >= (int)bc->w || ny < 0 || ny >= (int)bc->h) continue;
                const uint32_t q = (uint32_t)ny * bc->w + (uint32_t)nx;
                int dup = 0;
                for (uint32_t u = 0u; u < nd; u++)
                    if (dq[u] == q) dup = 1;
                if (dup) continue;
                const bm_pbr_gbuffer *gq = &ctx->gbuf[q];
                if (gq->tri_id == BM_PBR_INVALID) continue;
                if (bdot(b3ld(g->normal), b3ld(gq->normal)) < 0.9f) continue;
                if (!(fabsf(gq->hit_t - g->hit_t) <= 0.1f * g->hit_t)) continue;
                dq[nd++] = q;
            }
            float sm[5], sw[5], su[5], sv[5], sp[5], num[5], den[5], pcv[5];
            uint32_t sl[5];
            for (uint32_t i = 0u; i < nd; i++) {
                const bm_pbr_reservoir ri = ctx->r1[dq[i]];
                sm[i] = isfinite(ri.M) && ri.M > 0.0f ? ri.M : 0.0f;
                const int ok = ri.light < s->n_light && isfinite(ri.W) && ri.W > 0.0f &&
                               isfinite(ri.p_hat) && ri.p_hat > 0.0f && sm[i] > 0.0f;
                sl[i] = ok ? ri.light : BM_PBR_INVALID;
                sw[i] = ri.W;
                su[i] = ri.u;
                sv[i] = ri.v;
                sp[i] = ri.p_hat;
                num[i] = ok ? sm[i] * ri.p_hat : 0.0f;
                den[i] = pcv[i] = 0.0f;
            }
            for (uint32_t l = 0u; l < nd; l++) {
                if (!(sm[l] > 0.0f)) continue;
                bsurf sd;
                if (l == 0u) {
                    sd = sc;
                } else {
                    const bm_pbr_gbuffer *gl = &ctx->gbuf[dq[l]];
                    bsurf_init(s, &sd, b3ld(gl->pos), bnorm(b3ld(gl->normal)),
                               bnorm(b3ld(gl->wo)), gl->tri_id, gl->mat_id);
                }
                for (uint32_t i = 0u; i < nd; i++) {
                    if (sl[i] == BM_PBR_INVALID) continue;
                    if (i == l) {
                        den[i] += num[i];
                        if (l == 0u) pcv[i] = sp[i];
                        continue;
                    }
                    const blsamp ls = brestir_eval(s, &sd, sl[i], su[i], sv[i]);
                    float pv = ls.p;
                    if (pv > 0.0f && btrace_any(s, sd.o, ls.wi, 0.0f, ls.dist * 0.9999f, sd.tri))
                        pv = 0.0f;
                    den[i] = fmaf(sm[l], pv, den[i]);
                    if (l == 0u) pcv[i] = pv;
                }
            }
            float ws = 0.0f, mtot = 0.0f;
            int sel = -1;
            for (uint32_t i = 0u; i < nd; i++) {
                mtot += sm[i];
                if (sl[i] == BM_PBR_INVALID || !(den[i] > 0.0f)) continue;
                const float w = num[i] / den[i] * pcv[i] * sw[i];
                if (!(w > 0.0f) || !isfinite(w)) continue;
                ws += w;
                if (brng_u(&r) * ws < w) sel = (int)i;
            }
            ro.M = mtot;
            if (sel < 0 || !isfinite(ws)) {
                ctx->rout[pix] = ro;
                o[0] = sc.le.x;
                o[1] = sc.le.y;
                o[2] = sc.le.z;
                o[3] = 1.0f;
                continue;
            }
            const uint32_t si = (uint32_t)sel;
            ro.light = sl[si];
            ro.u = su[si];
            ro.v = sv[si];
            ro.p_hat = pcv[si];
            ro.W = ws / pcv[si];
            ctx->rout[pix] = ro;
            const blsamp lf = brestir_eval(s, &sc, ro.light, ro.u, ro.v);
            const bv3 res = bmad(sc.le, ro.W, lf.f);
            o[0] = res.x;
            o[1] = res.y;
            o[2] = res.z;
            o[3] = 1.0f;
        }
    }
}

static void bpath_part(void *v, size_t c)
{
    (void)c;
    bshade_ctx *ctx = (bshade_ctx *)v;
    const bm_pbr_scene *s = ctx->s;
    const bcam_basis *bc = &ctx->bc;
    for (;;) {
        const uint32_t y =
            atomic_fetch_add_explicit(&ctx->next_row, 1u, memory_order_relaxed);
        if (y >= bc->h) return;
        for (uint32_t x = 0u; x < bc->w; x++) {
            const uint32_t pix = y * bc->w + x;
            brng r;
            brng_init(&r, bc, pix, 0u, 4u);
            const float j0 = brng_u(&r), j1 = brng_u(&r);
            (void)brng_u(&r);
            (void)brng_u(&r);
            const float jx = (bc->flags & BM_PBR_VIEW_JITTER) ? j0 : 0.5f;
            const float jy = (bc->flags & BM_PBR_VIEW_JITTER) ? j1 : 0.5f;
            bv3 o = bc->eye;
            bv3 d = bcam_dir(bc, (float)x + jx, (float)y + jy);
            bv3 thr = b3(1, 1, 1), ls = b3(0, 0, 0);
            float pdf_prev = 0.0f, hit0 = 0.0f;
            int delta = 1;
            uint32_t skip = BM_PBR_INVALID;
            for (uint32_t b = 0u;; b++) {
                bhit h;
                if (!btrace_closest(s, o, d, 0.0f, PVS_FAR, skip, &h)) {
                    ls = badd(ls, bmul(thr, b3ld(s->env)));
                    break;
                }
                if (b == 0u) hit0 = 1.0f;
                const bm_pbr_tri *tr = &s->tris[h.idx];
                const uint32_t mi = tr->mat < s->n_mat ? tr->mat : s->n_mat - 1u;
                const bv3 ng = bnorm(bcross(b3ld(tr->e1), b3ld(tr->e2)));
                const bv3 le = b3ld(s->mats[mi].emission);
                if (bmaxc(le) > 0.0f) {
                    float w = 1.0f;
                    if (!delta && s->n_light > 0u && s->light_power > 0.0f) {
                        const float cl = fabsf(bdot(ng, d));
                        const float pl = cl > 0.0f ? blum(le) * (h.t * h.t) / (s->light_power * cl) : 0.0f;
                        w = bpow_w(pdf_prev, pl);
                    }
                    ls = badd(ls, bsc(bmul(thr, le), w));
                }
                if (b >= ctx->bounces) break;
                const bv3 xh = bmad(o, h.t, d);
                const bv3 n = bdot(ng, d) > 0.0f ? bneg(ng) : ng;
                bsurf sf;
                bsurf_init(s, &sf, xh, n, bneg(d), h.id, mi);
                const float a0 = brng_u(&r), a1 = brng_u(&r), a2 = brng_u(&r),
                            a3 = brng_u(&r);
                const float c0 = brng_u(&r), c1 = brng_u(&r), c2 = brng_u(&r),
                            rr = brng_u(&r);
                if (sf.type == BM_PBR_MIRROR) {
                    thr = bmul(thr, bschlick(sf.alb, sf.lwo.z));
                    d = bmad(bmad(bsc(sf.t, -sf.lwo.x), -sf.lwo.y, sf.b), sf.lwo.z, sf.n);
                    delta = 1;
                } else {
                    if (s->n_light > 0u) {
                        ls = badd(ls, bmul(thr, bnee_sample(s, &sf, a0, a1, a2, a3)));
                    }
                    bv3 lwi;
                    if (!bbsdf_sample(&sf, c0, c1, c2, &lwi)) break;
                    float pb = 0.0f;
                    const bv3 f = bbsdf_eval(&sf, lwi, &pb);
                    if (!(pb > 0.0f)) break;
                    thr = bmul(thr, bsc(f, lwi.z / pb));
                    d = bmad(bmad(bsc(sf.t, lwi.x), lwi.y, sf.b), lwi.z, sf.n);
                    pdf_prev = pb;
                    delta = 0;
                }
                if (b >= 2u) {
                    const float p = fminf(1.0f, bmaxc(thr));
                    if (!(rr < p)) break;
                    thr = b3(thr.x / p, thr.y / p, thr.z / p);
                }
                o = sf.o;
                skip = h.id;
            }
            float *out = ctx->rad + (size_t)pix * 4u;
            out[0] = ls.x;
            out[1] = ls.y;
            out[2] = ls.z;
            out[3] = hit0;
        }
    }
}

// ---------------------------------------------------------------------------
// Baseline 6A: Zero-malloc 10-core GCD 5-level A-Trous SVGF denoiser
// ---------------------------------------------------------------------------

typedef struct bsvgf_feat {
    float nx, ny, nz, z, gx, gy, hit, pad;
} bsvgf_feat;

typedef struct bsvgf_v4 {
    float x, y, z, w;
} bsvgf_v4;

typedef struct bsvgf_ctx {
    uint32_t w, h, stp, level;
    bm_pbr_svgf_cfg cfg;
    const float *color;
    const bm_pbr_gbuffer *gbuf;
    const bm_pbr_gbuffer *pgbuf;
    const bm_pbr_svgf_history *hin;
    bm_pbr_svgf_history *hout;
    float *out;
    bsvgf_feat *ft;
    bm_pbr_svgf_history *tm;
    bsvgf_v4 *src, *dst;
    _Atomic uint32_t next_row;
} bsvgf_ctx;

static inline int bgb_hit(const bm_pbr_gbuffer *g)
{
    return g->tri_id != BM_PBR_INVALID && isfinite(g->hit_t) && g->hit_t >= 0.0f &&
           bdot(b3ld(g->normal), b3ld(g->normal)) > 0.0f;
}

static void bsvgf_feat_part(void *v, size_t c)
{
    (void)c;
    bsvgf_ctx *ctx = (bsvgf_ctx *)v;
    for (;;) {
        const uint32_t y =
            atomic_fetch_add_explicit(&ctx->next_row, 1u, memory_order_relaxed);
        if (y >= ctx->h) return;
        for (uint32_t x = 0u; x < ctx->w; x++) {
            const uint32_t p = y * ctx->w + x;
            bsvgf_feat f = {0, 0, 0, 0, 0, 0, 0, 0};
            const bm_pbr_gbuffer *g = &ctx->gbuf[p];
            if (bgb_hit(g)) {
                const bv3 n = bnorm(b3ld(g->normal));
                const float z = g->hit_t;
                float bx = PVS_FAR, by = PVS_FAR;
                if (x > 0u && bgb_hit(&ctx->gbuf[p - 1u]))
                    bx = fminf(bx, fabsf(z - ctx->gbuf[p - 1u].hit_t));
                if (x + 1u < ctx->w && bgb_hit(&ctx->gbuf[p + 1u]))
                    bx = fminf(bx, fabsf(z - ctx->gbuf[p + 1u].hit_t));
                if (y > 0u && bgb_hit(&ctx->gbuf[p - ctx->w]))
                    by = fminf(by, fabsf(z - ctx->gbuf[p - ctx->w].hit_t));
                if (y + 1u < ctx->h && bgb_hit(&ctx->gbuf[p + ctx->w]))
                    by = fminf(by, fabsf(z - ctx->gbuf[p + ctx->w].hit_t));
                f.nx = n.x;
                f.ny = n.y;
                f.nz = n.z;
                f.z = z;
                f.gx = bx < PVS_FAR ? bx : 0.0f;
                f.gy = by < PVS_FAR ? by : 0.0f;
                f.hit = 1.0f;
            }
            ctx->ft[p] = f;
        }
    }
}

static void bsvgf_temp_part(void *v, size_t c)
{
    (void)c;
    bsvgf_ctx *ctx = (bsvgf_ctx *)v;
    for (;;) {
        const uint32_t y =
            atomic_fetch_add_explicit(&ctx->next_row, 1u, memory_order_relaxed);
        if (y >= ctx->h) return;
        for (uint32_t x = 0u; x < ctx->w; x++) {
            const uint32_t p = y * ctx->w + x;
            const bv3 col = b3(ctx->color[p * 4u], ctx->color[p * 4u + 1u],
                               ctx->color[p * 4u + 2u]);
            const float l = blum(col);
            bm_pbr_svgf_history o = {{col.x, col.y, col.z, 1.0f},
                                     {l, l * l, 0.0f, 0.0f}};
            const bm_pbr_gbuffer *g = &ctx->gbuf[p];
            if (bgb_hit(g)) {
                o.moments[2] = 1.0f;
                if (ctx->pgbuf != NULL && ctx->hin != NULL &&
                    fabsf(g->motion[0]) < 536870912.0f &&
                    fabsf(g->motion[1]) < 536870912.0f) {
                    const float fx = ((float)x + 0.5f + g->motion[0]) - 0.5f;
                    const float fy = ((float)y + 0.5f + g->motion[1]) - 0.5f;
                    if (fx > -1.0f && fx < (float)ctx->w && fy > -1.0f &&
                        fy < (float)ctx->h) {
                        const int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
                        const float tx = fx - (float)x0, ty = fy - (float)y0;
                        const bv3 n = bnorm(b3ld(g->normal)), pos = b3ld(g->pos);
                        float sw = 0, h1 = 0, h2 = 0, hl = 0;
                        bv3 hc = b3(0, 0, 0);
                        for (int j = 0; j < 2; j++) {
                            for (int i = 0; i < 2; i++) {
                                const int px = x0 + i, py = y0 + j;
                                if (px < 0 || py < 0 || px >= (int)ctx->w || py >= (int)ctx->h)
                                    continue;
                                const float w = (i ? tx : 1.0f - tx) * (j ? ty : 1.0f - ty);
                                if (!(w > 0.0f)) continue;
                                const uint32_t q = (uint32_t)py * ctx->w + (uint32_t)px;
                                const bm_pbr_gbuffer *pg = &ctx->pgbuf[q];
                                if (!bgb_hit(pg)) continue;
                                if (bdot(n, bnorm(b3ld(pg->normal))) < 0.9f) continue;
                                if (!(blen(bsub(pos, b3ld(pg->pos))) <= 0.1f * g->hit_t))
                                    continue;
                                const bm_pbr_svgf_history *hh = &ctx->hin[q];
                                sw += w;
                                hc = bmad(hc, w, b3ld(hh->color));
                                h1 = fmaf(w, hh->moments[0], h1);
                                h2 = fmaf(w, hh->moments[1], h2);
                                hl = fmaf(w, hh->moments[2], hl);
                            }
                        }
                        if (sw > 1.0e-3f) {
                            hc = b3(hc.x / sw, hc.y / sw, hc.z / sw);
                            h1 /= sw;
                            h2 /= sw;
                            hl /= sw;
                            const float len = fminf(fmaxf(hl, 0.0f) + 1.0f, 32.0f);
                            const float ac = fmaxf(ctx->cfg.alpha_color, 1.0f / len);
                            const float am = fmaxf(ctx->cfg.alpha_moments, 1.0f / len);
                            o.color[0] = fmaf(ac, col.x - hc.x, hc.x);
                            o.color[1] = fmaf(ac, col.y - hc.y, hc.y);
                            o.color[2] = fmaf(ac, col.z - hc.z, hc.z);
                            o.moments[0] = fmaf(am, l - h1, h1);
                            o.moments[1] = fmaf(am, l * l - h2, h2);
                            o.moments[2] = len;
                        }
                    }
                }
            }
            ctx->tm[p] = o;
        }
    }
}

static inline float bsvgf_wn(bsvgf_feat a, bsvgf_feat b)
{
    float d = fmaxf(0.0f, fmaf(a.nz, b.nz, fmaf(a.ny, b.ny, a.nx * b.nx)));
    for (int k = 0; k < 7; k++) d *= d;
    return d;
}

static void bsvgf_var_part(void *v, size_t c)
{
    (void)c;
    bsvgf_ctx *ctx = (bsvgf_ctx *)v;
    for (;;) {
        const uint32_t y =
            atomic_fetch_add_explicit(&ctx->next_row, 1u, memory_order_relaxed);
        if (y >= ctx->h) return;
        for (uint32_t x = 0u; x < ctx->w; x++) {
            const uint32_t p = y * ctx->w + x;
            const bm_pbr_svgf_history *t = &ctx->tm[p];
            const bsvgf_feat f = ctx->ft[p];
            memcpy(ctx->hout[p].moments, t->moments, 16u);
            if (f.hit == 0.0f) {
                ctx->dst[p] = (bsvgf_v4){t->color[0], t->color[1], t->color[2], 0.0f};
                continue;
            }
            float var;
            if (t->moments[2] >= 4.0f) {
                var = fmaxf(0.0f, t->moments[1] - t->moments[0] * t->moments[0]);
            } else {
                float s1 = 0.0f, s2 = 0.0f, sw = 0.0f;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        const int px = (int)x + dx, py = (int)y + dy;
                        if (px < 0 || px >= (int)ctx->w || py < 0 || py >= (int)ctx->h)
                            continue;
                        const uint32_t q = (uint32_t)py * ctx->w + (uint32_t)px;
                        const bsvgf_feat fq = ctx->ft[q];
                        if (fq.hit == 0.0f) continue;
                        float w = 1.0f;
                        if (dx != 0 || dy != 0) {
                            const float dz = fabsf(f.z - fq.z) /
                                             fmaf(ctx->cfg.sigma_z,
                                                  fmaf(f.gx, (float)abs(dx), f.gy * (float)abs(dy)),
                                                  1.0e-2f);
                            w = dz > 80.0f ? 0.0f : bsvgf_wn(f, fq) * expf(-dz);
                        }
                        s1 = fmaf(w, ctx->tm[q].moments[0], s1);
                        s2 = fmaf(w, ctx->tm[q].moments[1], s2);
                        sw += w;
                    }
                }
                const float m1 = s1 / sw, m2 = s2 / sw;
                var = fmaxf(0.0f, m2 - m1 * m1);
            }
            ctx->dst[p] = (bsvgf_v4){t->color[0], t->color[1], t->color[2], var};
        }
    }
}

static void bsvgf_atrous_part(void *v, size_t c)
{
    (void)c;
    bsvgf_ctx *ctx = (bsvgf_ctx *)v;
    const int stp = (int)ctx->stp;
    const int first = ctx->level == 0u;
    const int last = ctx->level + 1u == ctx->cfg.levels;
    static const float hk[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    for (;;) {
        const uint32_t y =
            atomic_fetch_add_explicit(&ctx->next_row, 1u, memory_order_relaxed);
        if (y >= ctx->h) return;
        for (uint32_t x = 0u; x < ctx->w; x++) {
            const uint32_t p = y * ctx->w + x;
            const bsvgf_v4 ci = ctx->src[p];
            const bsvgf_feat f = ctx->ft[p];
            bsvgf_v4 res = ci;
            if (f.hit != 0.0f) {
                float gv = 0.0f, gw = 0.0f;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        const int px = (int)x + dx, py = (int)y + dy;
                        if (px < 0 || px >= (int)ctx->w || py < 0 || py >= (int)ctx->h)
                            continue;
                        const float k = (dx == 0 ? 0.5f : 0.25f) * (dy == 0 ? 0.5f : 0.25f);
                        gv = fmaf(k, ctx->src[(uint32_t)py * ctx->w + (uint32_t)px].w, gv);
                        gw += k;
                    }
                }
                gv /= gw;
                const float lp = blum(b3(ci.x, ci.y, ci.z));
                const float dl = fmaf(ctx->cfg.sigma_l, sqrtf(fmaxf(0.0f, gv)), 1.0e-10f);
                float sw = 0.0f, sv = 0.0f;
                bv3 sc = b3(0, 0, 0);
                for (int j = -2; j <= 2; j++) {
                    for (int k = -2; k <= 2; k++) {
                        const int px = (int)x + k * stp, py = (int)y + j * stp;
                        if (px < 0 || px >= (int)ctx->w || py < 0 || py >= (int)ctx->h)
                            continue;
                        const uint32_t q = (uint32_t)py * ctx->w + (uint32_t)px;
                        const bsvgf_feat fq = ctx->ft[q];
                        if (fq.hit == 0.0f) continue;
                        const bsvgf_v4 cq = ctx->src[q];
                        float w = hk[k + 2] * hk[j + 2];
                        if (k != 0 || j != 0) {
                            const float arg =
                                fabsf(f.z - fq.z) /
                                    fmaf(ctx->cfg.sigma_z,
                                         fmaf(f.gx, (float)abs(k * stp),
                                              f.gy * (float)abs(j * stp)),
                                         1.0e-2f) +
                                fabsf(lp - blum(b3(cq.x, cq.y, cq.z))) / dl;
                            w = arg > 80.0f ? 0.0f : w * bsvgf_wn(f, fq) * expf(-arg);
                        }
                        sw += w;
                        sc = bmad(sc, w, b3(cq.x, cq.y, cq.z));
                        sv = fmaf(w * w, cq.w, sv);
                    }
                }
                res = (bsvgf_v4){sc.x / sw, sc.y / sw, sc.z / sw, sv / (sw * sw)};
            }
            ctx->dst[p] = res;
            if (first) {
                ctx->hout[p].color[0] = res.x;
                ctx->hout[p].color[1] = res.y;
                ctx->hout[p].color[2] = res.z;
                ctx->hout[p].color[3] = 1.0f;
            }
            if (last) {
                float *o = ctx->out + (size_t)p * 4u;
                o[0] = res.x;
                o[1] = res.y;
                o[2] = res.z;
                o[3] = f.hit;
            }
        }
    }
}

static void run_gcd_svgf(bsvgf_ctx *ctx, bsvgf_v4 *ia)
{
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    atomic_store_explicit(&ctx->next_row, 0u, memory_order_relaxed);
    dispatch_apply_f(PVS_PARTS, q, ctx, bsvgf_feat_part);
    atomic_store_explicit(&ctx->next_row, 0u, memory_order_relaxed);
    dispatch_apply_f(PVS_PARTS, q, ctx, bsvgf_temp_part);
    ctx->dst = ia;
    atomic_store_explicit(&ctx->next_row, 0u, memory_order_relaxed);
    dispatch_apply_f(PVS_PARTS, q, ctx, bsvgf_var_part);
    bsvgf_v4 *ib = (bsvgf_v4 *)(void *)ctx->tm;
    for (uint32_t k = 0u; k < ctx->cfg.levels; k++) {
        ctx->level = k;
        ctx->stp = 1u << k;
        ctx->src = (k & 1u) == 0u ? ia : ib;
        ctx->dst = (k & 1u) == 0u ? ib : ia;
        atomic_store_explicit(&ctx->next_row, 0u, memory_order_relaxed);
        dispatch_apply_f(PVS_PARTS, q, ctx, bsvgf_atrous_part);
    }
}

// ---------------------------------------------------------------------------
// Baseline 6B: Apple MPSGraph 5-level A-Trous SVGF (exL1/exL0/L1/L0 + .ev)
// ---------------------------------------------------------------------------

@interface BmPbrSvgfGraph : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *pColor;
@property(nonatomic, strong) MPSGraphTensor *pGbuf;
@property(nonatomic, strong) MPSGraphTensor *tOut;
@property(nonatomic, strong) MPSGraphExecutable *exL1;
@property(nonatomic, strong) MPSGraphExecutable *exL0;
@property(nonatomic, strong) MPSGraphTensorData *tdColor;
@property(nonatomic, strong) MPSGraphTensorData *tdGbuf;
@property(nonatomic, strong) MPSGraphTensorData *tdOut;
@end

@implementation BmPbrSvgfGraph
@end

static MPSGraphTensor *mg_shift(MPSGraph *g, MPSGraphTensor *x, int dy, int dx,
                                NSUInteger h, NSUInteger w)
{
    const NSInteger pt = dy < 0 ? -dy : 0;
    const NSInteger pb = dy > 0 ? dy : 0;
    const NSInteger pl = dx < 0 ? -dx : 0;
    const NSInteger pr = dx > 0 ? dx : 0;
    MPSGraphTensor *p =
        [g padTensor:x
            withPaddingMode:MPSGraphPaddingModeZero
                leftPadding:@[@(pt), @(pl), @0]
               rightPadding:@[@(pb), @(pr), @0]
              constantValue:0.0
                       name:nil];
    const NSInteger sy = dy > 0 ? dy : 0;
    const NSInteger sx = dx > 0 ? dx : 0;
    MPSGraphTensor *syT =
        [g sliceTensor:p dimension:0 start:sy length:(NSInteger)h name:nil];
    return [g sliceTensor:syT dimension:1 start:sx length:(NSInteger)w name:nil];
}

static BmPbrSvgfGraph *make_svgf_graph(uint32_t w, uint32_t h,
                                       const bm_pbr_svgf_cfg *cfg,
                                       id<MTLBuffer> col_buf,
                                       id<MTLBuffer> gb_buf,
                                       id<MTLBuffer> out_buf)
{
    @try {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *pCol =
            [g placeholderWithShape:@[@(h), @(w), @4]
                           dataType:MPSDataTypeFloat32
                               name:@"color"];
        MPSGraphTensor *pGb =
            [g placeholderWithShape:@[@(h), @(w), @24]
                           dataType:MPSDataTypeFloat32
                               name:@"gbuf"];

        MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *onesMap = [g constantWithScalar:1.0 shape:@[@(h), @(w), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *big = [g constantWithScalar:1.0e20 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *epsZ = [g constantWithScalar:1.0e-2 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *epsL = [g constantWithScalar:1.0e-10 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *sigZ = [g constantWithScalar:cfg->sigma_z dataType:MPSDataTypeFloat32];
        MPSGraphTensor *sigL = [g constantWithScalar:cfg->sigma_l dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c80 = [g constantWithScalar:80.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *lumW =
            [g constantWithData:[NSData dataWithBytes:(const float[]){0.2126f, 0.7152f, 0.0722f}
                                               length:12u]
                          shape:@[@1, @1, @3]
                       dataType:MPSDataTypeFloat32];

        MPSGraphTensor *rgb = [g sliceTensor:pCol dimension:2 start:0 length:3 name:nil];
        MPSGraphTensor *z = [g sliceTensor:pGb dimension:2 start:3 length:1 name:nil];
        MPSGraphTensor *nrmRaw = [g sliceTensor:pGb dimension:2 start:4 length:3 name:nil];
        MPSGraphTensor *hitBool = [g greaterThanOrEqualToWithPrimaryTensor:z secondaryTensor:zero name:nil];
        MPSGraphTensor *hit = [g castTensor:hitBool toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *n2 = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:nrmRaw secondaryTensor:nrmRaw name:nil] axis:2 name:nil];
        MPSGraphTensor *nLen = [g squareRootWithTensor:[g maximumWithPrimaryTensor:n2 secondaryTensor:epsL name:nil] name:nil];
        MPSGraphTensor *nrm = [g divisionWithPrimaryTensor:nrmRaw secondaryTensor:nLen name:nil];

        // Depth gradients gx, gy
        MPSGraphTensor *zL = mg_shift(g, z, 0, -1, h, w);
        MPSGraphTensor *hL = mg_shift(g, hit, 0, -1, h, w);
        MPSGraphTensor *dL = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:hL secondaryTensor:zero name:nil]
                                      truePredicateTensor:[g absoluteWithTensor:[g subtractionWithPrimaryTensor:z secondaryTensor:zL name:nil] name:nil]
                                     falsePredicateTensor:big
                                                     name:nil];
        MPSGraphTensor *zR = mg_shift(g, z, 0, 1, h, w);
        MPSGraphTensor *hR = mg_shift(g, hit, 0, 1, h, w);
        MPSGraphTensor *dR = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:hR secondaryTensor:zero name:nil]
                                      truePredicateTensor:[g absoluteWithTensor:[g subtractionWithPrimaryTensor:z secondaryTensor:zR name:nil] name:nil]
                                     falsePredicateTensor:big
                                                     name:nil];
        MPSGraphTensor *bx = [g minimumWithPrimaryTensor:dL secondaryTensor:dR name:nil];
        MPSGraphTensor *gx = [g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:bx secondaryTensor:big name:nil]
                                      truePredicateTensor:bx
                                     falsePredicateTensor:zero
                                                     name:nil];

        MPSGraphTensor *zU = mg_shift(g, z, -1, 0, h, w);
        MPSGraphTensor *hU = mg_shift(g, hit, -1, 0, h, w);
        MPSGraphTensor *dU = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:hU secondaryTensor:zero name:nil]
                                      truePredicateTensor:[g absoluteWithTensor:[g subtractionWithPrimaryTensor:z secondaryTensor:zU name:nil] name:nil]
                                     falsePredicateTensor:big
                                                     name:nil];
        MPSGraphTensor *zD = mg_shift(g, z, 1, 0, h, w);
        MPSGraphTensor *hD = mg_shift(g, hit, 1, 0, h, w);
        MPSGraphTensor *dD = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:hD secondaryTensor:zero name:nil]
                                      truePredicateTensor:[g absoluteWithTensor:[g subtractionWithPrimaryTensor:z secondaryTensor:zD name:nil] name:nil]
                                     falsePredicateTensor:big
                                                     name:nil];
        MPSGraphTensor *by = [g minimumWithPrimaryTensor:dU secondaryTensor:dD name:nil];
        MPSGraphTensor *gy = [g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:by secondaryTensor:big name:nil]
                                      truePredicateTensor:by
                                     falsePredicateTensor:zero
                                                     name:nil];

        // First-frame spatial 3x3 variance estimate
        MPSGraphTensor *m1 = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:rgb secondaryTensor:lumW name:nil] axis:2 name:nil];
        MPSGraphTensor *m2 = [g multiplicationWithPrimaryTensor:m1 secondaryTensor:m1 name:nil];
        MPSGraphTensor *s1 = m1, *s2 = m2, *sw0 = one;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                MPSGraphTensor *hq = mg_shift(g, hit, dy, dx, h, w);
                MPSGraphTensor *zq = mg_shift(g, z, dy, dx, h, w);
                MPSGraphTensor *nq = mg_shift(g, nrm, dy, dx, h, w);
                MPSGraphTensor *m1q = mg_shift(g, m1, dy, dx, h, w);
                MPSGraphTensor *m2q = mg_shift(g, m2, dy, dx, h, w);
                MPSGraphTensor *nd = [g maximumWithPrimaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:nrm secondaryTensor:nq name:nil] axis:2 name:nil] secondaryTensor:zero name:nil];
                for (int sq = 0; sq < 7; sq++) nd = [g multiplicationWithPrimaryTensor:nd secondaryTensor:nd name:nil];
                MPSGraphTensor *gterm = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:gx secondaryTensor:[g constantWithScalar:(double)abs(dx) dataType:MPSDataTypeFloat32] name:nil]
                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:gy secondaryTensor:[g constantWithScalar:(double)abs(dy) dataType:MPSDataTypeFloat32] name:nil]
                                                                name:nil];
                MPSGraphTensor *dz = [g divisionWithPrimaryTensor:[g absoluteWithTensor:[g subtractionWithPrimaryTensor:z secondaryTensor:zq name:nil] name:nil]
                                                  secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sigZ secondaryTensor:gterm name:nil] secondaryTensor:epsZ name:nil]
                                                             name:nil];
                MPSGraphTensor *ez = [g exponentWithTensor:[g negativeWithTensor:[g minimumWithPrimaryTensor:dz secondaryTensor:c80 name:nil] name:nil] name:nil];
                MPSGraphTensor *wgt = [g multiplicationWithPrimaryTensor:hq secondaryTensor:[g multiplicationWithPrimaryTensor:nd secondaryTensor:ez name:nil] name:nil];
                wgt = [g selectWithPredicateTensor:[g lessThanOrEqualToWithPrimaryTensor:dz secondaryTensor:c80 name:nil] truePredicateTensor:wgt falsePredicateTensor:zero name:nil];
                s1 = [g additionWithPrimaryTensor:s1 secondaryTensor:[g multiplicationWithPrimaryTensor:wgt secondaryTensor:m1q name:nil] name:nil];
                s2 = [g additionWithPrimaryTensor:s2 secondaryTensor:[g multiplicationWithPrimaryTensor:wgt secondaryTensor:m2q name:nil] name:nil];
                sw0 = [g additionWithPrimaryTensor:sw0 secondaryTensor:wgt name:nil];
            }
        }
        MPSGraphTensor *fm1 = [g divisionWithPrimaryTensor:s1 secondaryTensor:sw0 name:nil];
        MPSGraphTensor *fm2 = [g divisionWithPrimaryTensor:s2 secondaryTensor:sw0 name:nil];
        MPSGraphTensor *curVar = [g multiplicationWithPrimaryTensor:hit
                                                    secondaryTensor:[g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:fm2 secondaryTensor:[g multiplicationWithPrimaryTensor:fm1 secondaryTensor:fm1 name:nil] name:nil] secondaryTensor:zero name:nil]
                                                               name:nil];
        MPSGraphTensor *curRgb = rgb;

        // 5-level 5x5 A-Trous passes
        static const float hk[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
        for (uint32_t lv = 0u; lv < cfg->levels; lv++) {
            const int stp = 1 << lv;
            // 3x3 Gaussian variance prefilter
            MPSGraphTensor *gv = [g multiplicationWithPrimaryTensor:curVar secondaryTensor:[g constantWithScalar:0.25 dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *gw = [g constantWithScalar:0.25 dataType:MPSDataTypeFloat32];
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) continue;
                    const float kv = (dx == 0 ? 0.5f : 0.25f) * (dy == 0 ? 0.5f : 0.25f);
                    MPSGraphTensor *kc = [g constantWithScalar:kv dataType:MPSDataTypeFloat32];
                    MPSGraphTensor *vq = mg_shift(g, curVar, dy, dx, h, w);
                    MPSGraphTensor *inb = mg_shift(g, onesMap, dy, dx, h, w);
                    gv = [g additionWithPrimaryTensor:gv secondaryTensor:[g multiplicationWithPrimaryTensor:kc secondaryTensor:vq name:nil] name:nil];
                    gw = [g additionWithPrimaryTensor:gw secondaryTensor:[g multiplicationWithPrimaryTensor:kc secondaryTensor:inb name:nil] name:nil];
                }
            }
            gv = [g divisionWithPrimaryTensor:gv secondaryTensor:gw name:nil];
            MPSGraphTensor *lp = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:curRgb secondaryTensor:lumW name:nil] axis:2 name:nil];
            MPSGraphTensor *dl = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sigL secondaryTensor:[g squareRootWithTensor:[g maximumWithPrimaryTensor:gv secondaryTensor:zero name:nil] name:nil] name:nil] secondaryTensor:epsL name:nil];

            MPSGraphTensor *w0 = [g constantWithScalar:(double)(hk[2] * hk[2]) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *w0sq = [g constantWithScalar:(double)(hk[2] * hk[2] * hk[2] * hk[2]) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *sw = w0;
            MPSGraphTensor *sc = [g multiplicationWithPrimaryTensor:curRgb secondaryTensor:w0 name:nil];
            MPSGraphTensor *sv = [g multiplicationWithPrimaryTensor:curVar secondaryTensor:w0sq name:nil];

            for (int j = -2; j <= 2; j++) {
                for (int k = -2; k <= 2; k++) {
                    if (k == 0 && j == 0) continue;
                    const int dy = j * stp, dx = k * stp;
                    MPSGraphTensor *hq = mg_shift(g, hit, dy, dx, h, w);
                    MPSGraphTensor *zq = mg_shift(g, z, dy, dx, h, w);
                    MPSGraphTensor *nq = mg_shift(g, nrm, dy, dx, h, w);
                    MPSGraphTensor *cq = mg_shift(g, curRgb, dy, dx, h, w);
                    MPSGraphTensor *vq = mg_shift(g, curVar, dy, dx, h, w);
                    MPSGraphTensor *lq = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:cq secondaryTensor:lumW name:nil] axis:2 name:nil];
                    MPSGraphTensor *nd = [g maximumWithPrimaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:nrm secondaryTensor:nq name:nil] axis:2 name:nil] secondaryTensor:zero name:nil];
                    for (int sq = 0; sq < 7; sq++) nd = [g multiplicationWithPrimaryTensor:nd secondaryTensor:nd name:nil];
                    MPSGraphTensor *gterm = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:gx secondaryTensor:[g constantWithScalar:(double)abs(dx) dataType:MPSDataTypeFloat32] name:nil]
                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:gy secondaryTensor:[g constantWithScalar:(double)abs(dy) dataType:MPSDataTypeFloat32] name:nil]
                                                                    name:nil];
                    MPSGraphTensor *dz = [g divisionWithPrimaryTensor:[g absoluteWithTensor:[g subtractionWithPrimaryTensor:z secondaryTensor:zq name:nil] name:nil]
                                                      secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sigZ secondaryTensor:gterm name:nil] secondaryTensor:epsZ name:nil]
                                                                 name:nil];
                    MPSGraphTensor *dlu = [g divisionWithPrimaryTensor:[g absoluteWithTensor:[g subtractionWithPrimaryTensor:lp secondaryTensor:lq name:nil] name:nil]
                                                       secondaryTensor:dl
                                                                  name:nil];
                    MPSGraphTensor *arg = [g additionWithPrimaryTensor:dz secondaryTensor:dlu name:nil];
                    MPSGraphTensor *ew = [g exponentWithTensor:[g negativeWithTensor:[g minimumWithPrimaryTensor:arg secondaryTensor:c80 name:nil] name:nil] name:nil];
                    MPSGraphTensor *kh = [g constantWithScalar:(double)(hk[k + 2] * hk[j + 2]) dataType:MPSDataTypeFloat32];
                    MPSGraphTensor *wgt = [g multiplicationWithPrimaryTensor:hq secondaryTensor:[g multiplicationWithPrimaryTensor:kh secondaryTensor:[g multiplicationWithPrimaryTensor:nd secondaryTensor:ew name:nil] name:nil] name:nil];
                    wgt = [g selectWithPredicateTensor:[g lessThanOrEqualToWithPrimaryTensor:arg secondaryTensor:c80 name:nil] truePredicateTensor:wgt falsePredicateTensor:zero name:nil];
                    sw = [g additionWithPrimaryTensor:sw secondaryTensor:wgt name:nil];
                    sc = [g additionWithPrimaryTensor:sc secondaryTensor:[g multiplicationWithPrimaryTensor:cq secondaryTensor:wgt name:nil] name:nil];
                    sv = [g additionWithPrimaryTensor:sv secondaryTensor:[g multiplicationWithPrimaryTensor:vq secondaryTensor:[g multiplicationWithPrimaryTensor:wgt secondaryTensor:wgt name:nil] name:nil] name:nil];
                }
            }
            MPSGraphTensor *nextRgb = [g divisionWithPrimaryTensor:sc secondaryTensor:sw name:nil];
            MPSGraphTensor *nextVar = [g divisionWithPrimaryTensor:sv secondaryTensor:[g multiplicationWithPrimaryTensor:sw secondaryTensor:sw name:nil] name:nil];
            curRgb = [g selectWithPredicateTensor:hitBool truePredicateTensor:nextRgb falsePredicateTensor:curRgb name:nil];
            curVar = [g selectWithPredicateTensor:hitBool truePredicateTensor:nextVar falsePredicateTensor:curVar name:nil];
        }

        MPSGraphTensor *tOut = [g concatTensors:@[curRgb, hit] dimension:2 name:@"out"];

        MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_pvs_dev];
        NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *feeds = @{
            pCol : [[MPSGraphShapedType alloc] initWithShape:@[@(h), @(w), @4] dataType:MPSDataTypeFloat32],
            pGb : [[MPSGraphShapedType alloc] initWithShape:@[@(h), @(w), @24] dataType:MPSDataTypeFloat32],
        };
        MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
        cd1.optimizationLevel = MPSGraphOptimizationLevel1;
        MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
        cd0.optimizationLevel = MPSGraphOptimizationLevel0;

        BmPbrSvgfGraph *sg = [[BmPbrSvgfGraph alloc] init];
        sg.graph = g;
        sg.pColor = pCol;
        sg.pGbuf = pGb;
        sg.tOut = tOut;
        sg.exL1 = [g compileWithDevice:mdev feeds:feeds targetTensors:@[tOut] targetOperations:nil compilationDescriptor:cd1];
        sg.exL0 = [g compileWithDevice:mdev feeds:feeds targetTensors:@[tOut] targetOperations:nil compilationDescriptor:cd0];
        sg.tdColor = [[MPSGraphTensorData alloc] initWithMTLBuffer:col_buf shape:@[@(h), @(w), @4] dataType:MPSDataTypeFloat32];
        sg.tdGbuf = [[MPSGraphTensorData alloc] initWithMTLBuffer:gb_buf shape:@[@(h), @(w), @24] dataType:MPSDataTypeFloat32];
        sg.tdOut = [[MPSGraphTensorData alloc] initWithMTLBuffer:out_buf shape:@[@(h), @(w), @4] dataType:MPSDataTypeFloat32];
        return sg;
    } @catch (NSException *ex) {
        (void)ex;
        return nil;
    }
}

// ---------------------------------------------------------------------------
// Scene generators for the 6 bm vs cases
// ---------------------------------------------------------------------------

static void gen_soup(uint32_t n_tri, float *tri, uint32_t *tmat, uint64_t seed)
{
    uint64_t s = seed | 1ull;
    const uint32_t side = (uint32_t)ceilf(cbrtf((float)n_tri));
    const float inv = 1.0f / (float)(side > 0u ? side : 1u);
    for (uint32_t i = 0u; i < n_tri; i++) {
        const uint32_t gx = i % side;
        const uint32_t gy = (i / side) % side;
        const uint32_t gz = i / (side * side);
        const float cx = ((float)gx + rng_f01(&s)) * inv * 10.0f - 5.0f;
        const float cy = ((float)gy + rng_f01(&s)) * inv * 10.0f - 5.0f;
        const float cz = ((float)gz + rng_f01(&s)) * inv * 10.0f - 5.0f;
        const float r = inv * 8.0f;
        float *p = tri + (size_t)i * 9u;
        for (int v = 0; v < 3; v++) {
            p[v * 3 + 0] = cx + (rng_f01(&s) - 0.5f) * r;
            p[v * 3 + 1] = cy + (rng_f01(&s) - 0.5f) * r;
            p[v * 3 + 2] = cz + (rng_f01(&s) - 0.5f) * r;
        }
        if (tmat != NULL) tmat[i] = i & 3u;
    }
}

static void push_q(float *tri, uint32_t *tm, uint32_t *c, const float a[3],
                   const float b[3], const float d[3], const float e[3],
                   uint32_t m)
{
    float *p = tri + (size_t)(*c) * 9u;
    memcpy(p, a, 12u);
    memcpy(p + 3, b, 12u);
    memcpy(p + 6, d, 12u);
    tm[(*c)++] = m;
    p = tri + (size_t)(*c) * 9u;
    memcpy(p, a, 12u);
    memcpy(p + 3, d, 12u);
    memcpy(p + 6, e, 12u);
    tm[(*c)++] = m;
}

static void push_b(float *tri, uint32_t *tm, uint32_t *c, float x0, float y0,
                   float z0, float x1, float y1, float z1, uint32_t m)
{
    const float v000[3] = {x0, y0, z0}, v100[3] = {x1, y0, z0},
                v110[3] = {x1, y1, z0}, v010[3] = {x0, y1, z0},
                v001[3] = {x0, y0, z1}, v101[3] = {x1, y0, z1},
                v111[3] = {x1, y1, z1}, v011[3] = {x0, y1, z1};
    push_q(tri, tm, c, v000, v100, v110, v010, m);
    push_q(tri, tm, c, v001, v101, v111, v011, m);
    push_q(tri, tm, c, v000, v100, v101, v001, m);
    push_q(tri, tm, c, v010, v110, v111, v011, m);
    push_q(tri, tm, c, v000, v010, v011, v001, m);
    push_q(tri, tm, c, v100, v110, v111, v101, m);
}

static void gen_room_with_lights(uint32_t n_lights, float **out_tri,
                                 uint32_t **out_mat, uint32_t *out_ntri,
                                 bm_pbr_material *mats, uint32_t *out_nmat)
{
    memset(mats, 0, 6u * sizeof(bm_pbr_material));
    // 0: white diffuse, 1: red wall, 2: green wall, 3: glossy metal,
    // 4: dielectric glossy, 5: emitter
    mats[0] = (bm_pbr_material){{0.75f, 0.75f, 0.75f}, 0.5f, {0, 0, 0}, 0.0f, 1.5f, BM_PBR_LAMBERT, 0u, 0u};
    mats[1] = (bm_pbr_material){{0.75f, 0.18f, 0.15f}, 0.5f, {0, 0, 0}, 0.0f, 1.5f, BM_PBR_LAMBERT, 0u, 0u};
    mats[2] = (bm_pbr_material){{0.15f, 0.72f, 0.22f}, 0.5f, {0, 0, 0}, 0.0f, 1.5f, BM_PBR_LAMBERT, 0u, 0u};
    mats[3] = (bm_pbr_material){{0.90f, 0.72f, 0.45f}, 0.22f, {0, 0, 0}, 0.9f, 1.5f, BM_PBR_GGX, BM_PBR_MAT_MULTISCATTER, 0u};
    mats[4] = (bm_pbr_material){{0.35f, 0.55f, 0.85f}, 0.30f, {0, 0, 0}, 0.0f, 1.5f, BM_PBR_GGX, 0u, 0u};
    const float le = 18.0f / (float)(n_lights > 0u ? n_lights : 1u) * 16.0f;
    mats[5] = (bm_pbr_material){{0, 0, 0}, 0.5f, {le, le * 0.92f, le * 0.80f}, 0.0f, 1.5f, BM_PBR_LAMBERT, 0u, 0u};
    *out_nmat = 6u;

    const uint32_t cap = 10u + 12u * 8u + n_lights;
    float *tri = (float *)calloc((size_t)cap * 9u, sizeof(float));
    uint32_t *tm = (uint32_t *)calloc(cap, sizeof(uint32_t));
    if (tri == NULL || tm == NULL) {
        free(tri);
        free(tm);
        *out_tri = NULL;
        *out_mat = NULL;
        *out_ntri = 0u;
        return;
    }
    uint32_t c = 0u;
    const float p000[3] = {-2, -1, -2}, p100[3] = {2, -1, -2},
                p110[3] = {2, 2, -2}, p010[3] = {-2, 2, -2},
                p001[3] = {-2, -1, 2}, p101[3] = {2, -1, 2},
                p111[3] = {2, 2, 2}, p011[3] = {-2, 2, 2};
    push_q(tri, tm, &c, p000, p100, p101, p001, 0u);
    push_q(tri, tm, &c, p010, p110, p111, p011, 0u);
    push_q(tri, tm, &c, p000, p100, p110, p010, 0u);
    push_q(tri, tm, &c, p000, p010, p011, p001, 1u);
    push_q(tri, tm, &c, p100, p110, p111, p101, 2u);

    // 8 interior boxes of mixed materials
    for (int i = 0; i < 8; i++) {
        const float bx = -1.35f + 0.78f * (float)(i % 4);
        const float bz = -1.1f + 1.15f * (float)(i / 4);
        const float bh = 0.55f + 0.25f * (float)(i % 3);
        push_b(tri, tm, &c, bx, -1.0f, bz, bx + 0.45f, -1.0f + bh, bz + 0.45f,
               (i & 1) ? 3u : 4u);
    }

    // Ceiling grid of n_lights emissive triangles
    const uint32_t gn = (uint32_t)ceilf(sqrtf((float)(n_lights > 0u ? n_lights : 1u)));
    const float span = 3.4f, step = span / (float)gn, sz = step * 0.42f;
    for (uint32_t i = 0u; i < n_lights; i++) {
        const uint32_t gx = i % gn, gy = i / gn;
        const float x = -0.5f * span + ((float)gx + 0.5f) * step;
        const float z = -0.5f * span + ((float)gy + 0.5f) * step;
        const float y = 1.98f;
        float *p = tri + (size_t)c * 9u;
        p[0] = x - sz; p[1] = y; p[2] = z - sz;
        p[3] = x + sz; p[4] = y; p[5] = z - sz;
        p[6] = x;      p[7] = y; p[8] = z + sz;
        tm[c++] = 5u;
    }
    *out_tri = tri;
    *out_mat = tm;
    *out_ntri = c;
}

// ---------------------------------------------------------------------------
// Head-to-head state, verification, corruption, trials & prepare
// ---------------------------------------------------------------------------

typedef struct pvs_state {
    pvs_case which;
    uint32_t w, h, n_tri, n_nodes, n_mat, n_light, bounces;
    float light_power;
    bm_pbr_view view;
    bm_pbr_restir_cfg rcfg;
    bm_pbr_svgf_cfg scfg;
    int corrupt;

    bm_gpu_pbr *ctx;

    // Two independent copies of Metal buffers: [VS_BASE] and [VS_OURS]
    id<MTLBuffer> raw_tri[2], raw_mat[2];
    id<MTLBuffer> nodes[2], tris[2], perm[2], mats[2], lights[2];
    id<MTLBuffer> gbuf[2], pgbuf[2], pres[2], rout[2], rad[2], color[2], hout[2], out[2];
    bm_pbr_gpu_scene gs[2];
    bm_pbr_scene hs[2];
    uint32_t built_nodes[2];

    // Zero-malloc GCD workspaces
    bsah_ws sah;
    bm_pbr_reservoir *base_r1;
    bsvgf_feat *base_ft;
    bm_pbr_svgf_history *base_tm;
    bsvgf_v4 *base_ia;

    // Reference buffers for verification
    bm_pbr_gbuffer *ref_gb;
    float *ref_f32;
    uint32_t bvh_probe_id[128];
    float bvh_probe_t[128];

    // MPSGraph baseline (SVGF only)
    BmPbrSvgfGraph *svgf_graph;
    pvs_cand base_cand;
    int base_event;
} pvs_state;

static void pvs_release(void *vstate)
{
    pvs_state *st = (pvs_state *)vstate;
    if (st == NULL) return;
    @autoreleasepool {
        bm_gpu_pbr_free(st->ctx);
        for (int s = 0; s < 2; s++) {
            st->raw_tri[s] = nil;
            st->raw_mat[s] = nil;
            st->nodes[s] = nil;
            st->tris[s] = nil;
            st->perm[s] = nil;
            st->mats[s] = nil;
            st->lights[s] = nil;
            st->gbuf[s] = nil;
            st->pgbuf[s] = nil;
            st->pres[s] = nil;
            st->rout[s] = nil;
            st->rad[s] = nil;
            st->color[s] = nil;
            st->hout[s] = nil;
            st->out[s] = nil;
        }
        st->svgf_graph = nil;
        free(st->sah.tbox);
        free(st->sah.cen);
        free(st->sah.idx);
        free(st->sah.tasks);
        free(st->base_r1);
        free(st->base_ft);
        free(st->base_tm);
        free(st->base_ia);
        free(st->ref_gb);
        free(st->ref_f32);
        free(st);
    }
}

static bm_status pvs_fail(pvs_state *st, bm_status code, char *msg, size_t sz,
                          const char *nm, const char *why)
{
    snprintf(msg, sz, "%s: %s", nm, why);
    pvs_release(st);
    return code;
}

static const char *pvs_cand_name(pvs_cand c, pvs_case w)
{
    switch (c) {
    case PC_GCD:
        switch (w) {
        case PVS_BVH: return "gcd.10T.sah";
        case PVS_PRIMARY: return "gcd.10T.neon";
        case PVS_DIRECT: return "gcd.10T.mis";
        case PVS_RESTIR: return "gcd.10T.restir";
        case PVS_PATH: return "gcd.10T.path";
        case PVS_SVGF: return "gcd.10T.svgf";
        }
    case PC_MPSG_EX_L1: return "mpsg.exL1";
    case PC_MPSG_EX_L0: return "mpsg.exL0";
    case PC_MPSG_L1: return "mpsg.L1";
    case PC_MPSG_L0: return "mpsg.L0";
    }
    return "gcd.10T";
}

static void pvs_zero_out(pvs_state *st, int side)
{
    const size_t np = (size_t)st->w * st->h;
    switch (st->which) {
    case PVS_BVH:
        memset(st->nodes[side].contents, 0,
               (size_t)(st->n_tri > 1u ? st->n_tri - 1u : 1u) * sizeof(bm_pbr_bvh_node));
        memset(st->tris[side].contents, 0, (size_t)st->n_tri * sizeof(bm_pbr_tri));
        memset(st->perm[side].contents, 0, (size_t)st->n_tri * 4u);
        st->built_nodes[side] = 0u;
        break;
    case PVS_PRIMARY:
        memset(st->gbuf[side].contents, 0, np * sizeof(bm_pbr_gbuffer));
        break;
    case PVS_DIRECT:
    case PVS_PATH:
        memset(st->rad[side].contents, 0, np * 16u);
        break;
    case PVS_RESTIR:
        memset(st->rad[side].contents, 0, np * 16u);
        memset(st->rout[side].contents, 0, np * sizeof(bm_pbr_reservoir));
        break;
    case PVS_SVGF:
        memset(st->out[side].contents, 0, np * 16u);
        memset(st->hout[side].contents, 0, np * sizeof(bm_pbr_svgf_history));
        break;
    }
}

static void pvs_corrupt(pvs_state *st, int side)
{
    switch (st->which) {
    case PVS_BVH: {
        bm_pbr_bvh_node *nd = (bm_pbr_bvh_node *)st->nodes[side].contents;
        nd[0].lmin[0] += 100.0f;
        break;
    }
    case PVS_PRIMARY: {
        bm_pbr_gbuffer *g = (bm_pbr_gbuffer *)st->gbuf[side].contents;
        g[0].hit_t = NAN;
        g[0].tri_id ^= 1u;
        break;
    }
    case PVS_DIRECT:
    case PVS_RESTIR:
    case PVS_PATH:
        ((float *)st->rad[side].contents)[0] = NAN;
        break;
    case PVS_SVGF:
        ((float *)st->out[side].contents)[0] = NAN;
        break;
    }
}

static bm_status pvs_run_ours(pvs_state *st)
{
    switch (st->which) {
    case PVS_BVH:
        return bm_gpu_pbr_build_bvh_f32(
            st->ctx, st->n_tri, (__bridge void *)st->raw_tri[VS_OURS],
            (__bridge void *)st->raw_mat[VS_OURS],
            (__bridge void *)st->nodes[VS_OURS],
            (__bridge void *)st->tris[VS_OURS],
            (__bridge void *)st->perm[VS_OURS], &st->built_nodes[VS_OURS], NULL,
            NULL);
    case PVS_PRIMARY:
        return bm_gpu_pbr_trace_primary_f32(
            st->ctx, &st->gs[VS_OURS], &st->view, NULL,
            (__bridge void *)st->gbuf[VS_OURS], NULL, NULL);
    case PVS_DIRECT:
        return bm_gpu_pbr_direct_mis_f32(
            st->ctx, &st->gs[VS_OURS], &st->view, 1u, BM_PBR_MIS,
            (__bridge void *)st->gbuf[VS_OURS],
            (__bridge void *)st->rad[VS_OURS], NULL, NULL);
    case PVS_RESTIR:
        return bm_gpu_pbr_restir_di_f32(
            st->ctx, &st->gs[VS_OURS], &st->view, &st->rcfg,
            (__bridge void *)st->gbuf[VS_OURS],
            (__bridge void *)st->pgbuf[VS_OURS],
            (__bridge void *)st->pres[VS_OURS],
            (__bridge void *)st->rout[VS_OURS],
            (__bridge void *)st->rad[VS_OURS], NULL, NULL);
    case PVS_PATH:
        return bm_gpu_pbr_pathtrace_f32(
            st->ctx, &st->gs[VS_OURS], &st->view, 1u, st->bounces,
            (__bridge void *)st->rad[VS_OURS], NULL, NULL);
    case PVS_SVGF:
        return bm_gpu_pbr_svgf_denoise_f32(
            st->ctx, st->w, st->h, &st->scfg,
            (__bridge void *)st->color[VS_OURS],
            (__bridge void *)st->gbuf[VS_OURS], NULL, NULL,
            (__bridge void *)st->hout[VS_OURS],
            (__bridge void *)st->out[VS_OURS], NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status pvs_run_base_gcd(pvs_state *st)
{
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    switch (st->which) {
    case PVS_BVH:
        st->built_nodes[VS_BASE] = run_gcd_bvh(&st->sah);
        return BM_OK;
    case PVS_PRIMARY: {
        bprim_ctx c;
        c.s = &st->hs[VS_BASE];
        bcam_init(&c.bc, &st->view);
        c.gbuf = (bm_pbr_gbuffer *)st->gbuf[VS_BASE].contents;
        atomic_store_explicit(&c.next_row, 0u, memory_order_relaxed);
        dispatch_apply_f(PVS_PARTS, q, &c, bprim_part);
        return BM_OK;
    }
    case PVS_DIRECT: {
        bshade_ctx c;
        memset(&c, 0, sizeof c);
        c.s = &st->hs[VS_BASE];
        bcam_init(&c.bc, &st->view);
        c.gbuf = (const bm_pbr_gbuffer *)st->gbuf[VS_BASE].contents;
        c.rad = (float *)st->rad[VS_BASE].contents;
        atomic_store_explicit(&c.next_row, 0u, memory_order_relaxed);
        dispatch_apply_f(PVS_PARTS, q, &c, bdirect_part);
        return BM_OK;
    }
    case PVS_RESTIR: {
        bshade_ctx c;
        memset(&c, 0, sizeof c);
        c.s = &st->hs[VS_BASE];
        bcam_init(&c.bc, &st->view);
        c.gbuf = (const bm_pbr_gbuffer *)st->gbuf[VS_BASE].contents;
        c.pgbuf = (const bm_pbr_gbuffer *)st->pgbuf[VS_BASE].contents;
        c.pres = (const bm_pbr_reservoir *)st->pres[VS_BASE].contents;
        c.r1 = st->base_r1;
        c.rout = (bm_pbr_reservoir *)st->rout[VS_BASE].contents;
        c.rad = (float *)st->rad[VS_BASE].contents;
        c.rcfg = st->rcfg;
        atomic_store_explicit(&c.next_row, 0u, memory_order_relaxed);
        dispatch_apply_f(PVS_PARTS, q, &c, brestir_a_part);
        atomic_store_explicit(&c.next_row, 0u, memory_order_relaxed);
        dispatch_apply_f(PVS_PARTS, q, &c, brestir_b_part);
        return BM_OK;
    }
    case PVS_PATH: {
        bshade_ctx c;
        memset(&c, 0, sizeof c);
        c.s = &st->hs[VS_BASE];
        bcam_init(&c.bc, &st->view);
        c.rad = (float *)st->rad[VS_BASE].contents;
        c.bounces = st->bounces;
        atomic_store_explicit(&c.next_row, 0u, memory_order_relaxed);
        dispatch_apply_f(PVS_PARTS, q, &c, bpath_part);
        return BM_OK;
    }
    case PVS_SVGF: {
        bsvgf_ctx c;
        memset(&c, 0, sizeof c);
        c.w = st->w;
        c.h = st->h;
        c.cfg = st->scfg;
        c.color = (const float *)st->color[VS_BASE].contents;
        c.gbuf = (const bm_pbr_gbuffer *)st->gbuf[VS_BASE].contents;
        c.hout = (bm_pbr_svgf_history *)st->hout[VS_BASE].contents;
        c.out = (float *)st->out[VS_BASE].contents;
        c.ft = st->base_ft;
        c.tm = st->base_tm;
        run_gcd_svgf(&c, st->base_ia);
        return BM_OK;
    }
    }
    return BM_ERR_ARG;
}

static bm_status pvs_run_base(pvs_state *st, pvs_cand cand, int use_ev)
{
    if (cand == PC_GCD) return pvs_run_base_gcd(st);
    BmPbrSvgfGraph *sg = st->svgf_graph;
    if (sg == nil) return BM_ERR_METAL;
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_pvs_queue];
        if (mcb == nil) return BM_ERR_METAL;
        if (cand == PC_MPSG_EX_L1 || cand == PC_MPSG_EX_L0) {
            MPSGraphExecutable *ex = (cand == PC_MPSG_EX_L1) ? sg.exL1 : sg.exL0;
            if (ex == nil) return BM_ERR_METAL;
            [ex encodeToCommandBuffer:mcb
                          inputsArray:@[sg.tdColor, sg.tdGbuf]
                         resultsArray:@[sg.tdOut]
                  executionDescriptor:nil];
        } else {
            MPSGraphExecutionDescriptor *ed = [[MPSGraphExecutionDescriptor alloc] init];
            MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
            cd.optimizationLevel = (cand == PC_MPSG_L1) ? MPSGraphOptimizationLevel1
                                                        : MPSGraphOptimizationLevel0;
            ed.compilationDescriptor = cd;
            [sg.graph encodeToCommandBuffer:mcb
                                      feeds:@{sg.pColor : sg.tdColor, sg.pGbuf : sg.tdGbuf}
                           targetOperations:nil
                          resultsDictionary:@{sg.tOut : sg.tdOut}
                        executionDescriptor:ed];
        }
        return wait_cb_pvs(mcb.commandBuffer, use_ev);
    }
}

static int pvs_verify(pvs_state *st, int side, char *buf, size_t sz)
{
    const size_t np = (size_t)st->w * st->h;
    switch (st->which) {
    case PVS_BVH: {
        uint32_t dep = 0u;
        const bm_status chk = bm_pbr_bvh_check(
            st->n_tri, (const float *)st->raw_tri[side].contents,
            st->built_nodes[side],
            (const bm_pbr_bvh_node *)st->nodes[side].contents,
            (const bm_pbr_tri *)st->tris[side].contents,
            (const uint32_t *)st->perm[side].contents, &dep);
        bm_pbr_scene sc;
        memset(&sc, 0, sizeof sc);
        sc.n_tri = st->n_tri;
        sc.n_nodes = st->built_nodes[side];
        sc.nodes = (const bm_pbr_bvh_node *)st->nodes[side].contents;
        sc.tris = (const bm_pbr_tri *)st->tris[side].contents;
        uint32_t miss = 0u;
        bcam_basis bc;
        bcam_init(&bc, &st->view);
        for (uint32_t k = 0u; k < 128u; k++) {
            const uint32_t x = (k * 7u) % st->view.width;
            const uint32_t y = (k * 13u) % st->view.height;
            const bv3 d = bcam_dir(&bc, (float)x + 0.5f, (float)y + 0.5f);
            bhit h;
            btrace_closest(&sc, bc.eye, d, 0.0f, PVS_FAR, BM_PBR_INVALID, &h);
            if (h.id != st->bvh_probe_id[k] ||
                (h.id != BM_PBR_INVALID && fabsf(h.t - st->bvh_probe_t[k]) > 1e-4f)) {
                miss++;
            }
        }
        const int ok = (chk == BM_OK && miss == 0u);
        snprintf(buf, sz, "bvh_check=%s depth=%u probe_miss=%u/128",
                 chk == BM_OK ? "ok" : "fail", dep, miss);
        return ok;
    }
    case PVS_PRIMARY: {
        const bm_pbr_gbuffer *g = (const bm_pbr_gbuffer *)st->gbuf[side].contents;
        uint32_t bad_id = 0u, bad_nan = 0u;
        float max_dt = 0.0f;
        for (size_t i = 0u; i < np; i++) {
            if (!isfinite(g[i].hit_t)) {
                bad_nan++;
                continue;
            }
            if (g[i].tri_id != st->ref_gb[i].tri_id) bad_id++;
            if (g[i].tri_id != BM_PBR_INVALID) {
                const float dt = fabsf(g[i].hit_t - st->ref_gb[i].hit_t);
                if (dt > max_dt) max_dt = dt;
            }
        }
        const int ok = (bad_id == 0u && bad_nan == 0u && max_dt < 1e-4f);
        snprintf(buf, sz, "id_miss=%u nan=%u max_dt=%.2e", bad_id, bad_nan, max_dt);
        return ok;
    }
    case PVS_DIRECT:
    case PVS_RESTIR:
    case PVS_PATH:
    case PVS_SVGF: {
        const float *got = (const float *)(st->which == PVS_SVGF
                                               ? st->out[side].contents
                                               : st->rad[side].contents);
        uint32_t bad = 0u;
        float max_d = 0.0f;
        double sum = 0.0;
        for (size_t i = 0u; i < np * 4u; i++) {
            const float v = got[i];
            if (!isfinite(v) || v < -1e-5f) {
                bad++;
                continue;
            }
            const float d = fabsf(v - st->ref_f32[i]);
            if (d > max_d) max_d = d;
            sum += v;
        }
        const float tol = (st->which == PVS_SVGF) ? 1e-3f : 2e-2f;
        const int ok = (bad == 0u && max_d <= tol && sum > 0.0);
        snprintf(buf, sz, "max_abs=%.2e bad=%u mean=%.4f", max_d, bad,
                 sum / (double)(np * 4u));
        return ok;
    }
    }
    return 0;
}

static bm_status pvs_trial_base(pvs_state *st, pvs_cand cand, int use_ev,
                                double *med_ns)
{
    uint64_t wt = 0ull;
    while (wt < PVS_TRIAL_WARM_NS) {
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status s = pvs_run_base(st, cand, use_ev);
        const uint64_t t1 = bm_cpu_now_ns();
        if (s != BM_OK) return s;
        wt += t1 - t0;
    }
    double durs[PVS_TRIAL_SAMPLES];
    for (int i = 0; i < PVS_TRIAL_SAMPLES; i++) {
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status s = pvs_run_base(st, cand, use_ev);
        const uint64_t t1 = bm_cpu_now_ns();
        if (s != BM_OK) return s;
        durs[i] = (double)(t1 - t0);
    }
    *med_ns = median_double(durs, PVS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status pvs_sample(void *vstate, int side, uint32_t calls, uint64_t *ns)
{
    pvs_state *st = (pvs_state *)vstate;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        const bm_status s =
            side == VS_OURS ? pvs_run_ours(st)
                            : pvs_run_base(st, st->base_cand, st->base_event);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

bm_status vs_pbr_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    const char *nm = request->name;
    pvs_case which;
    int need_dims = 0;
    if (strcmp(nm, "gpu.pbr.build_bvh.f32") == 0) {
        which = PVS_BVH;
        need_dims = 1;
    } else if (strcmp(nm, "pbr.hetero.trace_primary.f32") == 0) {
        which = PVS_PRIMARY;
        need_dims = 3;
    } else if (strcmp(nm, "pbr.hetero.direct_mis.f32") == 0) {
        which = PVS_DIRECT;
        need_dims = 3;
    } else if (strcmp(nm, "pbr.hetero.restir_di.f32") == 0) {
        which = PVS_RESTIR;
        need_dims = 3;
    } else if (strcmp(nm, "pbr.hetero.pathtrace.f32") == 0) {
        which = PVS_PATH;
        need_dims = 3;
    } else if (strcmp(nm, "pbr.hetero.svgf_denoise.f32") == 0) {
        which = PVS_SVGF;
        need_dims = 2;
    } else {
        snprintf(message, message_size, "unknown pbr case %s", nm);
        return BM_ERR_ARG;
    }
    if (request->dim_count != need_dims) {
        snprintf(message, message_size, "%s: expected %d dims, got %d", nm,
                 need_dims, request->dim_count);
        return BM_ERR_RANGE;
    }
    for (int i = 0; i < need_dims; i++) {
        if (request->dims[i] == 0u ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
            snprintf(message, message_size, "%s: dim[%d] out of range", nm, i);
            return BM_ERR_RANGE;
        }
    }
    bm_status status = open_pvs_metal(message, message_size);
    if (status != BM_OK) return status;

    @autoreleasepool {
        pvs_state *st = (pvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) {
            snprintf(message, message_size, "%s: out of memory", nm);
            return BM_ERR_MEMORY;
        }
        st->which = which;
        st->corrupt = request->corrupt;
        st->rcfg = bm_pbr_restir_cfg_default();
        st->scfg = bm_pbr_svgf_cfg_default();

        uint32_t req_lights = 16u;
        if (which == PVS_BVH) {
            st->n_tri = (uint32_t)request->dims[0];
            st->w = 32u;
            st->h = 32u;
            if (st->n_tri > BM_PBR_MAX_TRIS) {
                return pvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                "n_tri above BM_PBR_MAX_TRIS");
            }
        } else {
            st->w = (uint32_t)request->dims[0];
            st->h = (uint32_t)request->dims[1];
            if (st->w > BM_PBR_MAX_DIM || st->h > BM_PBR_MAX_DIM ||
                (uint64_t)st->w * st->h > BM_PBR_MAX_PIXELS) {
                return pvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                "image dims out of range");
            }
            if (which == PVS_PRIMARY) {
                st->n_tri = (uint32_t)request->dims[2];
                if (st->n_tri > BM_PBR_MAX_TRIS) {
                    return pvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                    "n_tri out of range");
                }
            } else if (which == PVS_DIRECT || which == PVS_RESTIR) {
                req_lights = (uint32_t)request->dims[2];
                if (req_lights > BM_PBR_MAX_LIGHTS) {
                    return pvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                    "n_light out of range");
                }
            } else if (which == PVS_PATH) {
                st->bounces = (uint32_t)request->dims[2];
                if (st->bounces == 0u || st->bounces > BM_PBR_MAX_BOUNCES) {
                    return pvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                    "bounces out of range");
                }
            }
        }

        // Camera setup
        memset(&st->view, 0, sizeof st->view);
        st->view.width = st->w;
        st->view.height = st->h;
        st->view.seed = 0x5157B34Cull + (uint64_t)which * 97u;
        st->view.frame = 1u;
        st->view.flags = BM_PBR_VIEW_PREV;
        if (which == PVS_BVH || which == PVS_PRIMARY) {
            st->view.cam = (bm_pbr_camera){{0, 1.0f, 11.5f}, 0.85f, {0, 0, 0}, 0, {0, 1, 0}, 0};
            st->view.prev = (bm_pbr_camera){{0.1f, 1.0f, 11.5f}, 0.85f, {0, 0, 0}, 0, {0, 1, 0}, 0};
        } else {
            st->view.cam = (bm_pbr_camera){{0, 0.35f, 3.3f}, 0.85f, {0, 0.1f, 0}, 0, {0, 1, 0}, 0};
            st->view.prev = st->view.cam;
        }

        const uint64_t px = (uint64_t)st->w * st->h;
        double est_mem = 0.0;
        switch (which) {
        case PVS_BVH:
            est_mem = 2.0 * (double)st->n_tri * (36.0 + 4.0 + 64.0 + 48.0 + 4.0) +
                      (double)st->n_tri * 48.0;
            break;
        case PVS_PRIMARY:
            est_mem = 2.0 * (double)px * 96.0 + (double)px * 96.0 +
                      (double)st->n_tri * 240.0;
            break;
        case PVS_DIRECT:
            est_mem = 2.0 * (double)px * (96.0 + 16.0) + (double)px * 16.0;
            break;
        case PVS_RESTIR:
            est_mem = 2.0 * (double)px * (96.0 * 2.0 + 32.0 * 2.0 + 16.0) +
                      (double)px * (32.0 + 16.0);
            break;
        case PVS_PATH:
            est_mem = 2.0 * (double)px * 16.0 + (double)px * 16.0;
            break;
        case PVS_SVGF:
            est_mem = 2.0 * (double)px * (96.0 + 16.0 + 32.0 + 16.0) +
                      (double)px * (32.0 + 32.0 + 16.0 + 16.0 + 80.0);
            break;
        }
        if (est_mem > (double)PVS_MAX_MEM_BYTES) {
            return pvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                            "working set above 6 GiB cap");
        }

        // Build scene geometry on host
        float *rtri = NULL;
        uint32_t *rmat = NULL;
        bm_pbr_material hmats[6];
        memset(hmats, 0, sizeof hmats);
        if (which == PVS_BVH || which == PVS_PRIMARY) {
            rtri = (float *)malloc((size_t)st->n_tri * 36u);
            rmat = (uint32_t *)malloc((size_t)st->n_tri * 4u);
            if (rtri == NULL || rmat == NULL) {
                free(rtri);
                free(rmat);
                return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "out of memory for soup");
            }
            gen_soup(st->n_tri, rtri, rmat, 0x1570001ull + st->n_tri);
            st->n_mat = 4u;
            for (uint32_t k = 0u; k < 4u; k++) {
                hmats[k] = (bm_pbr_material){{0.2f * (float)(k + 1), 0.5f, 0.7f}, 0.4f, {0, 0, 0}, 0, 1.5f, BM_PBR_LAMBERT, 0, 0};
            }
        } else {
            gen_room_with_lights(req_lights, &rtri, &rmat, &st->n_tri, hmats, &st->n_mat);
            if (rtri == NULL || rmat == NULL) {
                return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "out of memory for room");
            }
        }

        const uint32_t maxn = st->n_tri > 1u ? st->n_tri - 1u : 1u;
        for (int s = 0; s < 2; s++) {
            st->nodes[s] = new_pvs_shared((uint64_t)maxn * sizeof(bm_pbr_bvh_node));
            st->tris[s] = new_pvs_shared((uint64_t)st->n_tri * sizeof(bm_pbr_tri));
            st->perm[s] = new_pvs_shared((uint64_t)st->n_tri * 4u);
            st->mats[s] = new_pvs_shared((uint64_t)st->n_mat * sizeof(bm_pbr_material));
            if (st->nodes[s] == nil || st->tris[s] == nil || st->perm[s] == nil ||
                st->mats[s] == nil) {
                free(rtri);
                free(rmat);
                return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "out of memory for scene buffers");
            }
            memcpy(st->mats[s].contents, hmats,
                   (size_t)st->n_mat * sizeof(bm_pbr_material));
        }

        if (which == PVS_BVH) {
            for (int s = 0; s < 2; s++) {
                st->raw_tri[s] = new_pvs_shared((uint64_t)st->n_tri * 36u);
                st->raw_mat[s] = new_pvs_shared((uint64_t)st->n_tri * 4u);
                if (st->raw_tri[s] == nil || st->raw_mat[s] == nil) {
                    free(rtri);
                    free(rmat);
                    return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "out of memory for raw soup");
                }
                memcpy(st->raw_tri[s].contents, rtri, (size_t)st->n_tri * 36u);
                memcpy(st->raw_mat[s].contents, rmat, (size_t)st->n_tri * 4u);
            }
            st->sah.n_tri = st->n_tri;
            st->sah.tri = (const float *)st->raw_tri[VS_BASE].contents;
            st->sah.tmat = (const uint32_t *)st->raw_mat[VS_BASE].contents;
            st->sah.nodes = (bm_pbr_bvh_node *)st->nodes[VS_BASE].contents;
            st->sah.tris = (bm_pbr_tri *)st->tris[VS_BASE].contents;
            st->sah.perm = (uint32_t *)st->perm[VS_BASE].contents;
            st->sah.cap_tasks = 4096u;
            st->sah.tbox = (bsah_box *)malloc((size_t)st->n_tri * sizeof(bsah_box));
            st->sah.cen = (float *)malloc((size_t)st->n_tri * 12u);
            st->sah.idx = (uint32_t *)malloc((size_t)st->n_tri * 4u);
            st->sah.tasks = (bsah_task *)malloc(4096u * sizeof(bsah_task));
            if (st->sah.tbox == NULL || st->sah.cen == NULL ||
                st->sah.idx == NULL || st->sah.tasks == NULL) {
                free(rtri);
                free(rmat);
                return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "out of memory for SAH scratch");
            }
            // Build reference BVH once to record exact 128 probe hits
            const uint32_t ref_nn = run_gcd_bvh(&st->sah);
            bm_pbr_scene rsc;
            memset(&rsc, 0, sizeof rsc);
            rsc.n_tri = st->n_tri;
            rsc.n_nodes = ref_nn;
            rsc.nodes = st->sah.nodes;
            rsc.tris = st->sah.tris;
            bcam_basis bc;
            bcam_init(&bc, &st->view);
            for (uint32_t k = 0u; k < 128u; k++) {
                const uint32_t x = (k * 7u) % st->view.width;
                const uint32_t y = (k * 13u) % st->view.height;
                const bv3 d = bcam_dir(&bc, (float)x + 0.5f, (float)y + 0.5f);
                bhit h;
                btrace_closest(&rsc, bc.eye, d, 0.0f, PVS_FAR, BM_PBR_INVALID, &h);
                st->bvh_probe_id[k] = h.id;
                st->bvh_probe_t[k] = h.t;
            }
        } else {
            // Build BVH once on CPU and upload identical BVH + lights to both sides
            status = bm_cpu_pbr_build_bvh_f32(
                st->n_tri, rtri, rmat,
                (bm_pbr_bvh_node *)st->nodes[VS_OURS].contents,
                (bm_pbr_tri *)st->tris[VS_OURS].contents,
                (uint32_t *)st->perm[VS_OURS].contents, &st->n_nodes, NULL);
            if (status != BM_OK) {
                free(rtri);
                free(rmat);
                return pvs_fail(st, status, message, message_size, nm,
                                "scene build_bvh failed");
            }
            memcpy(st->nodes[VS_BASE].contents, st->nodes[VS_OURS].contents,
                   (size_t)st->n_nodes * sizeof(bm_pbr_bvh_node));
            memcpy(st->tris[VS_BASE].contents, st->tris[VS_OURS].contents,
                   (size_t)st->n_tri * sizeof(bm_pbr_tri));
            memcpy(st->perm[VS_BASE].contents, st->perm[VS_OURS].contents,
                   (size_t)st->n_tri * 4u);

            uint32_t nl = 0u;
            float pw = 0.0f;
            status = bm_pbr_lights_build(st->n_tri, rtri, rmat, st->n_mat, hmats,
                                         NULL, 0u, &nl, &pw);
            if (status != BM_OK) {
                free(rtri);
                free(rmat);
                return pvs_fail(st, status, message, message_size, nm,
                                "lights_build query failed");
            }
            st->n_light = nl;
            st->light_power = pw;
            if (nl > 0u) {
                for (int s = 0; s < 2; s++) {
                    st->lights[s] = new_pvs_shared((uint64_t)nl * sizeof(bm_pbr_light));
                    if (st->lights[s] == nil) {
                        free(rtri);
                        free(rmat);
                        return pvs_fail(st, BM_ERR_MEMORY, message, message_size,
                                        nm, "out of memory for lights");
                    }
                }
                status = bm_pbr_lights_build(
                    st->n_tri, rtri, rmat, st->n_mat, hmats,
                    (bm_pbr_light *)st->lights[VS_OURS].contents, nl, &nl, &pw);
                if (status != BM_OK) {
                    free(rtri);
                    free(rmat);
                    return pvs_fail(st, status, message, message_size, nm,
                                    "lights_build failed");
                }
                memcpy(st->lights[VS_BASE].contents, st->lights[VS_OURS].contents,
                       (size_t)nl * sizeof(bm_pbr_light));
                st->light_power = pw;
            }
            for (int s = 0; s < 2; s++) {
                st->gs[s] = (bm_pbr_gpu_scene){
                    st->n_tri, st->n_nodes, st->n_mat, st->n_light,
                    (__bridge void *)st->nodes[s], 0u,
                    (__bridge void *)st->tris[s], 0u,
                    (__bridge void *)st->mats[s], 0u,
                    (__bridge void *)st->lights[s], 0u,
                    st->light_power, {0.0f, 0.0f, 0.0f}};
                st->hs[s] = (bm_pbr_scene){
                    st->n_tri, st->n_nodes, st->n_mat, st->n_light,
                    (const bm_pbr_bvh_node *)st->nodes[s].contents,
                    (const bm_pbr_tri *)st->tris[s].contents,
                    (const bm_pbr_material *)st->mats[s].contents,
                    st->n_light > 0u ? (const bm_pbr_light *)st->lights[s].contents : NULL,
                    st->light_power, {0.0f, 0.0f, 0.0f}};
            }
        }
        free(rtri);
        free(rmat);

        // Allocate per-case image buffers & build references
        double bytes = 0.0, flops = 0.0;
        for (int s = 0; s < 2; s++) {
            if (which == PVS_PRIMARY || which == PVS_DIRECT ||
                which == PVS_RESTIR || which == PVS_SVGF) {
                st->gbuf[s] = new_pvs_shared(px * sizeof(bm_pbr_gbuffer));
                if (st->gbuf[s] == nil) {
                    return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "out of memory for gbuf");
                }
            }
            if (which == PVS_DIRECT || which == PVS_RESTIR || which == PVS_PATH) {
                st->rad[s] = new_pvs_shared(px * 16u);
                if (st->rad[s] == nil) {
                    return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "out of memory for rad");
                }
            }
            if (which == PVS_RESTIR) {
                st->pgbuf[s] = new_pvs_shared(px * sizeof(bm_pbr_gbuffer));
                st->pres[s] = new_pvs_shared(px * sizeof(bm_pbr_reservoir));
                st->rout[s] = new_pvs_shared(px * sizeof(bm_pbr_reservoir));
                if (st->pgbuf[s] == nil || st->pres[s] == nil || st->rout[s] == nil) {
                    return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "out of memory for restir");
                }
            }
            if (which == PVS_SVGF) {
                st->color[s] = new_pvs_shared(px * 16u);
                st->hout[s] = new_pvs_shared(px * sizeof(bm_pbr_svgf_history));
                st->out[s] = new_pvs_shared(px * 16u);
                if (st->color[s] == nil || st->hout[s] == nil || st->out[s] == nil) {
                    return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "out of memory for svgf");
                }
            }
        }

        if (which == PVS_BVH) {
            bytes = (double)st->n_tri * (36.0 + 4.0 + 64.0 + 48.0 + 4.0);
            flops = (double)st->n_tri * 120.0;
        } else if (which == PVS_PRIMARY) {
            st->ref_gb = (bm_pbr_gbuffer *)malloc((size_t)px * sizeof(bm_pbr_gbuffer));
            if (st->ref_gb == NULL) {
                return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom ref_gb");
            }
            if (pvs_run_base_gcd(st) != BM_OK) {
                return pvs_fail(st, BM_ERR_GPU, message, message_size, nm, "ref primary failed");
            }
            memcpy(st->ref_gb, st->gbuf[VS_BASE].contents,
                   (size_t)px * sizeof(bm_pbr_gbuffer));
            bytes = (double)px * (double)sizeof(bm_pbr_gbuffer);
            flops = (double)px * 450.0;
        } else if (which == PVS_DIRECT) {
            st->ref_f32 = (float *)malloc((size_t)px * 16u);
            if (st->ref_f32 == NULL) {
                return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom ref_f32");
            }
            if (bm_cpu_pbr_trace_primary_f32(&st->hs[VS_OURS], &st->view, NULL,
                                             (bm_pbr_gbuffer *)st->gbuf[VS_OURS].contents,
                                             NULL) != BM_OK) {
                return pvs_fail(st, BM_ERR_GPU, message, message_size, nm, "gbuf prep failed");
            }
            memcpy(st->gbuf[VS_BASE].contents, st->gbuf[VS_OURS].contents,
                   (size_t)px * sizeof(bm_pbr_gbuffer));
            pvs_run_base_gcd(st);
            memcpy(st->ref_f32, st->rad[VS_BASE].contents, (size_t)px * 16u);
            bytes = (double)px * (double)(sizeof(bm_pbr_gbuffer) + 16u);
            flops = (double)px * 600.0;
        } else if (which == PVS_RESTIR) {
            st->base_r1 = (bm_pbr_reservoir *)malloc((size_t)px * sizeof(bm_pbr_reservoir));
            st->ref_f32 = (float *)malloc((size_t)px * 16u);
            if (st->base_r1 == NULL || st->ref_f32 == NULL) {
                return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom restir");
            }
            if (bm_cpu_pbr_trace_primary_f32(&st->hs[VS_OURS], &st->view, NULL,
                                             (bm_pbr_gbuffer *)st->gbuf[VS_OURS].contents,
                                             NULL) != BM_OK) {
                return pvs_fail(st, BM_ERR_GPU, message, message_size, nm, "restir gbuf failed");
            }
            memcpy(st->pgbuf[VS_OURS].contents, st->gbuf[VS_OURS].contents,
                   (size_t)px * sizeof(bm_pbr_gbuffer));
            // Populate frame-0 reservoirs as prev_res
            bm_pbr_view v0 = st->view;
            v0.frame = 0u;
            if (bm_cpu_pbr_restir_di_f32(&st->hs[VS_OURS], &v0, &st->rcfg,
                                         (const bm_pbr_gbuffer *)st->gbuf[VS_OURS].contents,
                                         NULL, NULL,
                                         (bm_pbr_reservoir *)st->pres[VS_OURS].contents,
                                         (float *)st->rad[VS_OURS].contents,
                                         NULL) != BM_OK) {
                return pvs_fail(st, BM_ERR_GPU, message, message_size, nm, "restir prev failed");
            }
            memcpy(st->gbuf[VS_BASE].contents, st->gbuf[VS_OURS].contents,
                   (size_t)px * sizeof(bm_pbr_gbuffer));
            memcpy(st->pgbuf[VS_BASE].contents, st->pgbuf[VS_OURS].contents,
                   (size_t)px * sizeof(bm_pbr_gbuffer));
            memcpy(st->pres[VS_BASE].contents, st->pres[VS_OURS].contents,
                   (size_t)px * sizeof(bm_pbr_reservoir));
            pvs_run_base_gcd(st);
            memcpy(st->ref_f32, st->rad[VS_BASE].contents, (size_t)px * 16u);
            bytes = (double)px * (double)(2u * sizeof(bm_pbr_gbuffer) +
                                          2u * sizeof(bm_pbr_reservoir) + 16u);
            flops = (double)px * 4500.0;
        } else if (which == PVS_PATH) {
            st->ref_f32 = (float *)malloc((size_t)px * 16u);
            if (st->ref_f32 == NULL) {
                return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom path");
            }
            pvs_run_base_gcd(st);
            memcpy(st->ref_f32, st->rad[VS_BASE].contents, (size_t)px * 16u);
            bytes = (double)px * 16.0;
            flops = (double)px * (double)st->bounces * 800.0;
        } else {
            // PVS_SVGF
            st->base_ft = (bsvgf_feat *)malloc((size_t)px * sizeof(bsvgf_feat));
            st->base_tm = (bm_pbr_svgf_history *)malloc((size_t)px * sizeof(bm_pbr_svgf_history));
            st->base_ia = (bsvgf_v4 *)malloc((size_t)px * sizeof(bsvgf_v4));
            st->ref_f32 = (float *)malloc((size_t)px * 16u);
            if (st->base_ft == NULL || st->base_tm == NULL ||
                st->base_ia == NULL || st->ref_f32 == NULL) {
                return pvs_fail(st, BM_ERR_MEMORY, message, message_size, nm, "oom svgf ws");
            }
            if (bm_cpu_pbr_trace_primary_f32(&st->hs[VS_OURS], &st->view, NULL,
                                             (bm_pbr_gbuffer *)st->gbuf[VS_OURS].contents,
                                             NULL) != BM_OK ||
                bm_cpu_pbr_pathtrace_f32(&st->hs[VS_OURS], &st->view, 1u, 2u,
                                         (float *)st->color[VS_OURS].contents,
                                         NULL) != BM_OK) {
                return pvs_fail(st, BM_ERR_GPU, message, message_size, nm, "svgf input prep failed");
            }
            memcpy(st->gbuf[VS_BASE].contents, st->gbuf[VS_OURS].contents,
                   (size_t)px * sizeof(bm_pbr_gbuffer));
            memcpy(st->color[VS_BASE].contents, st->color[VS_OURS].contents,
                   (size_t)px * 16u);
            pvs_run_base_gcd(st);
            memcpy(st->ref_f32, st->out[VS_BASE].contents, (size_t)px * 16u);
            // Build Apple MPSGraph 5-level A-Trous SVGF candidate
            st->svgf_graph = make_svgf_graph(st->w, st->h, &st->scfg,
                                             st->color[VS_BASE],
                                             st->gbuf[VS_BASE],
                                             st->out[VS_BASE]);
            bytes = (double)px * (double)(16u + sizeof(bm_pbr_gbuffer) +
                                          sizeof(bm_pbr_svgf_history) + 16u);
            flops = (double)px * 5.0 * 25.0 * 28.0;
        }

        const bm_pbr_mode mode = (which == PVS_BVH) ? BM_PBR_GPU : BM_PBR_HETERO;
        status = bm_gpu_pbr_create((__bridge void *)g_pvs_dev,
                                   (__bridge void *)g_pvs_queue, mode, &st->ctx,
                                   message, message_size);
        if (status != BM_OK) {
            pvs_release(st);
            return status;
        }

        // Ours once on fresh outputs, then check
        pvs_zero_out(st, VS_OURS);
        status = pvs_run_ours(st);
        if (status != BM_OK) {
            char why[64];
            snprintf(why, sizeof why, "ours failed (%s)", bm_status_str(status));
            return pvs_fail(st, status, message, message_size, nm, why);
        }
        if (st->corrupt == VS_OURS) pvs_corrupt(st, VS_OURS);
        pair->check_pass[VS_OURS] = pvs_verify(
            st, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Base candidates: verify each, time passing candidates, pick fastest
        const pvs_cand cands[5] = {PC_GCD, PC_MPSG_EX_L1, PC_MPSG_EX_L0,
                                   PC_MPSG_L1, PC_MPSG_L0};
        const int ncand = (which == PVS_SVGF && st->svgf_graph != nil) ? 5 : 1;
        int best = -1, best_gpu = -1;
        double best_shown = INFINITY, best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncand; ci++) {
            pvs_zero_out(st, VS_BASE);
            const bm_status rs = pvs_run_base(st, cands[ci], 0);
            char ctxt[sizeof pair->check[0]] = "";
            const int ok = (rs == BM_OK) &&
                           pvs_verify(st, VS_BASE, ctxt, sizeof ctxt);
            double ns = INFINITY;
            if (ok && pvs_trial_base(st, cands[ci], 0, &ns) != BM_OK) {
                ns = INFINITY;
            }
            const double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                const int nw = snprintf(
                    pair->trials + used, sizeof pair->trials - used,
                    "%s%s=%.4g", ci == 0 ? "" : " ",
                    pvs_cand_name(cands[ci], which), ns);
                if (nw > 0) {
                    const size_t rem = sizeof pair->trials - used;
                    used += (size_t)nw < rem ? (size_t)nw : rem;
                }
            }
            if (sh < best_shown) {
                best_shown = sh;
                best = ci;
            }
            if (cands[ci] != PC_GCD && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu = ci;
            }
        }
        if (best < 0) {
            char why[sizeof pair->trials + 32];
            snprintf(why, sizeof why, "no baseline passed (%s)", pair->trials);
            return pvs_fail(st, BM_ERR_GPU, message, message_size, nm, why);
        }
        if (best_gpu >= 0) {
            double ev_ns = INFINITY;
            if (pvs_trial_base(st, cands[best_gpu], 1, &ev_ns) == BM_OK &&
                isfinite(ev_ns)) {
                if (used < sizeof pair->trials) {
                    snprintf(pair->trials + used, sizeof pair->trials - used,
                             " %s.ev=%.4g",
                             pvs_cand_name(cands[best_gpu], which), ev_ns);
                }
                if (shown_4g(ev_ns) < best_shown) {
                    best_shown = shown_4g(ev_ns);
                    best = best_gpu;
                    st->base_event = 1;
                }
            }
        }
        st->base_cand = cands[best];
        if (st->base_cand == PC_GCD) st->base_event = 0;
        snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
                 pvs_cand_name(st->base_cand, which),
                 st->base_event ? ".ev" : "");

        pvs_zero_out(st, VS_BASE);
        status = pvs_run_base(st, st->base_cand, st->base_event);
        if (status != BM_OK) {
            return pvs_fail(st, status, message, message_size, nm,
                            "winning base failed");
        }
        if (st->corrupt == VS_BASE) pvs_corrupt(st, VS_BASE);
        pair->check_pass[VS_BASE] = pvs_verify(
            st, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO split calibration outside timed blocks
        if (pair->check_pass[VS_OURS]) {
            for (int w = 0; w < PVS_SETTLE_CALLS; w++) (void)pvs_run_ours(st);
        }

        pair->state = st;
        pair->sample = pvs_sample;
        pair->release = pvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        return BM_OK;
    }
}
