// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include "linalg_pool.h"
#include <baremetal/pbr.h>

// The Metal engine compiles the PBR_SHARED source below from its text, so
// both engines evaluate the same expressions in the same order. Contraction
// is off here and in the Metal prelude, and every fused multiply-add is
// written out, so the two agree bit for bit.
#pragma clang fp contract(off)

#define HIDDEN __attribute__((visibility("hidden")))

// Spellings of the shared source. gpu_pbr.m defines the same names for
// Metal: device and thread address spaces, fma, precise::sqrt, mulhi and
// as_type.
#define INLINE static inline __attribute__((unused))
#define DEV const
#define TH
#define CST const
#define GCONST static const
#define FMA(a, b, c) fmaf((a), (b), (c))
#define SQRT(a) sqrtf(a)
#define FLOOR(a) floorf(a)
#define FABS(a) fabsf(a)
#define FMIN(a, b) fminf((a), (b))
#define FMAX(a, b) fmaxf((a), (b))
#define ISFINITE(a) isfinite(a)
#define MULHI(a, b) ((uint32_t)(((uint64_t)(a) * (uint64_t)(b)) >> 32))
#define BITS2F(u) pbr_bits2f(u)
#define F2BITS(f) pbr_f2bits(f)

static inline float pbr_bits2f(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint32_t pbr_f2bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

typedef struct v3 {
    float x;
    float y;
    float z;
} v3;

typedef struct v4 {
    float x;
    float y;
    float z;
    float w;
} v4;

static inline v3 v3ld(const float *p)
{
    v3 r;
    r.x = p[0];
    r.y = p[1];
    r.z = p[2];
    return r;
}

#pragma clang diagnostic ignored "-Woverlength-strings"
#define PBR_SHARED(...)                                                       \
    __VA_ARGS__                                                               \
    HIDDEN const char *bm_pbr_shared_msl(void) { return #__VA_ARGS__; }

PBR_SHARED(

enum {
    TAB_MU = 32,
    TAB_A = 32,
    MAX_DOM = 5,
    ST_CAM = 0,
    ST_DIRECT = 1,
    ST_RIS = 2,
    ST_SPATIAL = 3,
    ST_PATH = 4,
    RF_TEMPORAL = 1,
    RF_HISTORY = 2
};

GCONST float PBR_PI = 3.14159265358979323846f;
GCONST float PBR_INV_PI = 0.31830988618379067154f;
GCONST float PBR_FAR = 3.0e38f;
GCONST float BOX_SLACK = 4.0e-7f;
GCONST float CULL_SLACK = 1.0e-6f;
GCONST float SIM_COS = 0.9f;
GCONST float SIM_DIST = 0.1f;
GCONST float HIST_MAX = 32.0f;
GCONST float SVGF_EPS_Z = 1.0e-2f;
GCONST float SVGF_EPS_L = 1.0e-10f;
GCONST float FLT_TINY = 1.17549435e-38f;
GCONST float MOTION_LIMIT = 536870912.0f;
GCONST float SHADOW_SHORT = 0.9999f;

// Frame constants: camera basis, scene counts, row ranges and the
// parameters of every operation.
typedef struct pbr_fc {
    float eye[4];
    float fwd[4];
    float R[4];
    float U[4];
    float right[4];
    float upv[4];
    float peye[4];
    float pfwd[4];
    float pright[4];
    float pupv[4];
    float env[4];
    uint32_t w;
    uint32_t h;
    uint32_t frame;
    uint32_t flags;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t n_tri;
    uint32_t n_nodes;
    uint32_t n_mat;
    uint32_t n_light;
    uint32_t row0;
    uint32_t row1;
    uint32_t lo;
    uint32_t hi;
    uint32_t spp;
    uint32_t strategy;
    uint32_t bounces;
    uint32_t cand;
    uint32_t n_spatial;
    uint32_t hcap;
    float radius;
    float alpha_c;
    float alpha_m;
    float sigma_l;
    float sigma_z;
    float pad_f0;
    float pad_f1;
    float pad_f2;
    uint32_t stp;
    uint32_t levels;
    uint32_t rflags;
    uint32_t use_rays;
} pbr_fc;

typedef struct pscene {
    DEV bm_pbr_bvh_node *nodes;
    DEV bm_pbr_tri *tris;
    DEV bm_pbr_material *mats;
    DEV bm_pbr_light *lights;
    DEV float *tab;
    uint32_t n_tri;
    uint32_t n_nodes;
    uint32_t n_mat;
    uint32_t n_light;
    float light_power;
    v3 env;
} pscene;

INLINE v3 v3m(float x, float y, float z)
{
    v3 r;
    r.x = x;
    r.y = y;
    r.z = z;
    return r;
}

INLINE v4 v4m(float x, float y, float z, float w)
{
    v4 r;
    r.x = x;
    r.y = y;
    r.z = z;
    r.w = w;
    return r;
}

INLINE v4 v4v(v3 a, float w) { return v4m(a.x, a.y, a.z, w); }
INLINE v3 vadd(v3 a, v3 b) { return v3m(a.x + b.x, a.y + b.y, a.z + b.z); }
INLINE v3 vsub(v3 a, v3 b) { return v3m(a.x - b.x, a.y - b.y, a.z - b.z); }
INLINE v3 vmul(v3 a, v3 b) { return v3m(a.x * b.x, a.y * b.y, a.z * b.z); }
INLINE v3 vscale(v3 a, float s) { return v3m(a.x * s, a.y * s, a.z * s); }
INLINE v3 vneg(v3 a) { return v3m(-a.x, -a.y, -a.z); }

INLINE float vdot(v3 a, v3 b)
{
    return FMA(a.z, b.z, FMA(a.y, b.y, a.x * b.x));
}

INLINE v3 vcross(v3 a, v3 b)
{
    return v3m(FMA(a.y, b.z, -(a.z * b.y)), FMA(a.z, b.x, -(a.x * b.z)),
               FMA(a.x, b.y, -(a.y * b.x)));
}

INLINE v3 vmad(v3 a, float s, v3 b)
{
    return v3m(FMA(s, b.x, a.x), FMA(s, b.y, a.y), FMA(s, b.z, a.z));
}

INLINE float vmaxabs(v3 a)
{
    return FMAX(FABS(a.x), FMAX(FABS(a.y), FABS(a.z)));
}

INLINE float vlen(v3 a)
{
    const float d2 = vdot(a, a);
    if (d2 > FLT_TINY && d2 < 1.0e36f) return SQRT(d2);
    const float m = vmaxabs(a);
    if (!(m > 0.0f)) return 0.0f;
    if (!ISFINITE(m)) return m;
    const v3 s = v3m(a.x / m, a.y / m, a.z / m);
    return m * SQRT(vdot(s, s));
}

INLINE v3 vnorm(v3 a)
{
    const float d2 = vdot(a, a);
    if (d2 > FLT_TINY && d2 < 1.0e36f) {
        const float l = SQRT(d2);
        return v3m(a.x / l, a.y / l, a.z / l);
    }
    const float m = vmaxabs(a);
    if (!(m > 0.0f) || !ISFINITE(m)) return v3m(0.0f, 0.0f, 1.0f);
    const v3 s = v3m(a.x / m, a.y / m, a.z / m);
    const float l = SQRT(vdot(s, s));
    return v3m(s.x / l, s.y / l, s.z / l);
}

INLINE float vmaxc(v3 a) { return FMAX(a.x, FMAX(a.y, a.z)); }

INLINE int vfinite(v3 a)
{
    return ISFINITE(a.x) && ISFINITE(a.y) && ISFINITE(a.z);
}

INLINE float lum(v3 c)
{
    return FMA(0.0722f, c.z, FMA(0.7152f, c.y, 0.2126f * c.x));
}

INLINE float clampv(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

INLINE float exp2_neg(float x)
{
    if (!(x > -125.0f)) return 0.0f;
    if (x > 0.0f) x = 0.0f;
    const float k = FLOOR(x + 0.5f);
    const float y = (x - k) * 0.69314718055994531f;
    float p = 1.98412698e-4f;
    p = FMA(p, y, 1.38888889e-3f);
    p = FMA(p, y, 8.33333333e-3f);
    p = FMA(p, y, 4.16666667e-2f);
    p = FMA(p, y, 1.66666667e-1f);
    p = FMA(p, y, 0.5f);
    p = FMA(p, y, 1.0f);
    p = FMA(p, y, 1.0f);
    const int ki = (int)k;
    return p * BITS2F((uint32_t)(ki + 127) << 23);
}

INLINE float exp_neg(float a) { return exp2_neg(-(a * 1.44269504088896341f)); }

INLINE void sincos_2pi(float u, TH float *s, TH float *c)
{
    const float x = u * 4.0f;
    const float q = FLOOR(x);
    const float a = (x - q) * 1.57079632679489662f;
    const float a2 = a * a;
    float sp = -2.50521084e-8f;
    sp = FMA(sp, a2, 2.75573192e-6f);
    sp = FMA(sp, a2, -1.98412698e-4f);
    sp = FMA(sp, a2, 8.33333333e-3f);
    sp = FMA(sp, a2, -1.66666667e-1f);
    sp = FMA(sp, a2, 1.0f);
    const float sn = sp * a;
    float cp = 2.08767570e-9f;
    cp = FMA(cp, a2, -2.75573192e-7f);
    cp = FMA(cp, a2, 2.48015873e-5f);
    cp = FMA(cp, a2, -1.38888889e-3f);
    cp = FMA(cp, a2, 4.16666667e-2f);
    cp = FMA(cp, a2, -0.5f);
    const float cs = FMA(cp, a2, 1.0f);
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

INLINE void philox10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                     uint32_t k0, uint32_t k1, TH uint32_t *o)
{
    for (int i = 0; i < 10; i++) {
        const uint32_t h0 = MULHI(0xD2511F53u, c0);
        const uint32_t l0 = 0xD2511F53u * c0;
        const uint32_t h1 = MULHI(0xCD9E8D57u, c2);
        const uint32_t l1 = 0xCD9E8D57u * c2;
        c0 = h1 ^ c1 ^ k0;
        c1 = l1;
        c2 = h0 ^ c3 ^ k1;
        c3 = l0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    o[0] = c0;
    o[1] = c1;
    o[2] = c2;
    o[3] = c3;
}

typedef struct rng {
    uint32_t c0;
    uint32_t c1;
    uint32_t c2;
    uint32_t c3;
    uint32_t k0;
    uint32_t k1;
    uint32_t b0;
    uint32_t b1;
    uint32_t b2;
    uint32_t b3;
    uint32_t n;
} rng;

INLINE void rng_init(TH rng *r, CST pbr_fc *fc, uint32_t pix, uint32_t sample,
                     uint32_t stream)
{
    r->c0 = pix;
    r->c1 = fc->frame;
    r->c2 = sample;
    r->c3 = stream << 24;
    r->k0 = fc->seed_lo;
    r->k1 = fc->seed_hi;
    r->b0 = 0u;
    r->b1 = 0u;
    r->b2 = 0u;
    r->b3 = 0u;
    r->n = 4u;
}

INLINE float rng_u(TH rng *r)
{
    if (r->n == 4u) {
        uint32_t o[4];
        philox10(r->c0, r->c1, r->c2, r->c3, r->k0, r->k1, o);
        r->b0 = o[0];
        r->b1 = o[1];
        r->b2 = o[2];
        r->b3 = o[3];
        r->c3 += 1u;
        r->n = 0u;
    }
    const uint32_t v = r->n == 0u ? r->b0 : (r->n == 1u ? r->b1 : (r->n == 2u ? r->b2 : r->b3));
    r->n += 1u;
    return (float)(v >> 8) * 5.9604644775390625e-8f;
}

INLINE void cam_ray(CST pbr_fc *fc, float px, float py, float l1, float l2,
                    TH v3 *org, TH v3 *dir)
{
    const float ndx = FMA(2.0f, px / (float)fc->w, -1.0f);
    const float ndy = FMA(-2.0f, py / (float)fc->h, 1.0f);
    v3 d = vmad(vmad(v3ld(fc->fwd), ndx, v3ld(fc->R)), ndy, v3ld(fc->U));
    d = vnorm(d);
    v3 o = v3ld(fc->eye);
    if (fc->eye[3] > 0.0f) {
        const float r = SQRT(l1) * fc->eye[3];
        float s;
        float c;
        sincos_2pi(l2, &s, &c);
        const v3 lo = vmad(vscale(v3ld(fc->right), r * c), r * s, v3ld(fc->upv));
        const float ft = fc->fwd[3] / vdot(d, v3ld(fc->fwd));
        const v3 focus = vmad(o, ft, d);
        o = vadd(o, lo);
        d = vnorm(vsub(focus, o));
    }
    *org = o;
    *dir = d;
}

INLINE void motion_vec(CST pbr_fc *fc, v3 pos, float cx, float cy, TH float *mx,
                       TH float *my)
{
    const v3 v = vsub(pos, v3ld(fc->peye));
    const float z = vdot(v, v3ld(fc->pfwd));
    if (!(z > 0.0f)) {
        *mx = 1073741824.0f;
        *my = 1073741824.0f;
        return;
    }
    const float sx = vdot(v, v3ld(fc->pright)) / (z * fc->pright[3] * fc->pupv[3]);
    const float sy = vdot(v, v3ld(fc->pupv)) / (z * fc->pright[3]);
    const float px = (sx + 1.0f) * 0.5f * (float)fc->w;
    const float py = (1.0f - sy) * 0.5f * (float)fc->h;
    *mx = px - cx;
    *my = py - cy;
}

INLINE float ggx_d(float a2, float hz)
{
    const float t = FMA(hz * hz, a2 - 1.0f, 1.0f);
    return a2 / (PBR_PI * t * t);
}

INLINE float ggx_lambda(float a2, v3 w)
{
    const float t = FMA(w.x, w.x, w.y * w.y);
    return 0.5f * (SQRT(FMA(a2, t / (w.z * w.z), 1.0f)) - 1.0f);
}

INLINE v3 ggx_vndf(v3 wo, float a, float u1, float u2)
{
    const v3 vh = vnorm(v3m(a * wo.x, a * wo.y, wo.z));
    const float ls = FMA(vh.x, vh.x, vh.y * vh.y);
    v3 t1 = v3m(1.0f, 0.0f, 0.0f);
    if (ls > 0.0f) {
        const float il = SQRT(ls);
        t1 = v3m(-vh.y / il, vh.x / il, 0.0f);
    }
    const v3 t2 = vcross(vh, t1);
    const float r = SQRT(u1);
    float sn;
    float cs;
    sincos_2pi(u2, &sn, &cs);
    const float p1 = r * cs;
    const float s = 0.5f * (1.0f + vh.z);
    const float p2 = FMA(1.0f - s, SQRT(FMAX(0.0f, FMA(-p1, p1, 1.0f))), s * (r * sn));
    const float pz = SQRT(FMAX(0.0f, 1.0f - FMA(p1, p1, p2 * p2)));
    const v3 nh = vmad(vmad(vscale(t1, p1), p2, t2), pz, vh);
    return vnorm(v3m(a * nh.x, a * nh.y, FMAX(0.0f, nh.z)));
}

INLINE v3 reflect_l(v3 wo, v3 h) { return vsub(vscale(h, 2.0f * vdot(wo, h)), wo); }

INLINE v3 schlick(v3 f0, float c)
{
    const float m = clampv(1.0f - c, 0.0f, 1.0f);
    const float m2 = m * m;
    const float m5 = m2 * m2 * m;
    return v3m(FMA(1.0f - f0.x, m5, f0.x), FMA(1.0f - f0.y, m5, f0.y),
               FMA(1.0f - f0.z, m5, f0.z));
}

INLINE float schlick1(float f0, float c)
{
    const float m = clampv(1.0f - c, 0.0f, 1.0f);
    const float m2 = m * m;
    return FMA(1.0f - f0, m2 * m2 * m, f0);
}

INLINE float tab_e(DEV float *tab, float mu, float a)
{
    const float fm = clampv(mu, 0.0f, 1.0f) * (float)(TAB_MU - 1);
    const float fa = clampv((a - BM_PBR_MIN_ROUGHNESS) / (1.0f - BM_PBR_MIN_ROUGHNESS), 0.0f, 1.0f) *
                     (float)(TAB_A - 1);
    int im = (int)fm;
    int ia = (int)fa;
    if (im > TAB_MU - 2) im = TAB_MU - 2;
    if (ia > TAB_A - 2) ia = TAB_A - 2;
    const float tm = fm - (float)im;
    const float ta = fa - (float)ia;
    const float e00 = tab[ia * TAB_MU + im];
    const float e01 = tab[ia * TAB_MU + im + 1];
    const float e10 = tab[(ia + 1) * TAB_MU + im];
    const float e11 = tab[(ia + 1) * TAB_MU + im + 1];
    const float r0 = FMA(tm, e01 - e00, e00);
    const float r1 = FMA(tm, e11 - e10, e10);
    return FMA(ta, r1 - r0, r0);
}

INLINE float tab_avg(DEV float *tab, float a)
{
    const float fa = clampv((a - BM_PBR_MIN_ROUGHNESS) / (1.0f - BM_PBR_MIN_ROUGHNESS), 0.0f, 1.0f) *
                     (float)(TAB_A - 1);
    int ia = (int)fa;
    if (ia > TAB_A - 2) ia = TAB_A - 2;
    const float ta = fa - (float)ia;
    const float e0 = tab[TAB_A * TAB_MU + ia];
    const float e1 = tab[TAB_A * TAB_MU + ia + 1];
    return FMA(ta, e1 - e0, e0);
}

typedef struct shade {
    v3 albedo;
    v3 f0d;
    float a;
    float m;
    float eo;
    float eavg;
    uint32_t type;
    uint32_t ms;
    DEV float *tab;
} shade;

INLINE void shade_setup(TH shade *sh, DEV bm_pbr_material *mt, float cos_o,
                        DEV float *tab)
{
    sh->albedo = v3ld(mt->albedo);
    const float r = (mt->ior - 1.0f) / (mt->ior + 1.0f);
    const float f = r * r;
    sh->f0d = v3m(f, f, f);
    sh->a = clampv(mt->roughness, BM_PBR_MIN_ROUGHNESS, 1.0f);
    sh->m = mt->metallic;
    sh->type = mt->type;
    sh->ms = (mt->type == BM_PBR_GGX && (mt->flags & BM_PBR_MAT_MULTISCATTER) != 0u) ? 1u : 0u;
    sh->tab = tab;
    sh->eo = sh->ms != 0u ? tab_e(tab, cos_o, sh->a) : 1.0f;
    sh->eavg = sh->ms != 0u ? tab_avg(tab, sh->a) : 1.0f;
}

INLINE float ms_fres1(float f0, float eavg)
{
    const float fa = FMA(1.0f - f0, 0.047619047619047616f, f0);
    return fa * fa * eavg / (1.0f - fa * (1.0f - eavg));
}

INLINE v3 ms_fresnel(v3 f0, float eavg)
{
    return v3m(ms_fres1(f0.x, eavg), ms_fres1(f0.y, eavg), ms_fres1(f0.z, eavg));
}

INLINE float lobe_pcos(TH const shade *sh)
{
    if (sh->type == BM_PBR_LAMBERT) return 1.0f;
    float p = (1.0f - sh->m) * 0.5f;
    if (sh->ms != 0u) p = FMA(sh->m, 1.0f - sh->eo, p);
    return clampv(p, 0.0f, 1.0f);
}

INLINE v3 bsdf_eval(TH const shade *sh, v3 wo, v3 wi, TH float *pdf)
{
    if (!(wo.z > 1.0e-6f) || !(wi.z > 1.0e-6f)) {
        *pdf = 0.0f;
        return v3m(0.0f, 0.0f, 0.0f);
    }
    if (sh->type == BM_PBR_LAMBERT) {
        *pdf = wi.z * PBR_INV_PI;
        return vscale(sh->albedo, PBR_INV_PI);
    }
    const float a2 = sh->a * sh->a;
    const v3 h = vnorm(vadd(wo, wi));
    const float d = ggx_d(a2, h.z);
    const float lo = ggx_lambda(a2, wo);
    const float li = ggx_lambda(a2, wi);
    const float g2 = 1.0f / (1.0f + lo + li);
    const float g1 = 1.0f / (1.0f + lo);
    const float dh = vdot(wo, h);
    const float spec = d * g2 / (4.0f * wo.z * wi.z);
    const v3 fc = schlick(sh->albedo, dh);
    const v3 fd = schlick(sh->f0d, dh);
    v3 f = vadd(vscale(fc, sh->m * spec), vscale(fd, (1.0f - sh->m) * spec));
    const float kd = (1.0f - sh->m) * (1.0f - schlick1(sh->f0d.x, wo.z));
    f = vmad(f, kd * PBR_INV_PI, sh->albedo);
    if (sh->ms != 0u && 1.0f - sh->eavg > 1.0e-6f) {
        const float ei = tab_e(sh->tab, wi.z, sh->a);
        const float base = (1.0f - sh->eo) * (1.0f - ei) / (PBR_PI * (1.0f - sh->eavg));
        const v3 mc = ms_fresnel(sh->albedo, sh->eavg);
        const v3 md = ms_fresnel(sh->f0d, sh->eavg);
        f = vadd(f, vscale(vadd(vscale(mc, sh->m), vscale(md, 1.0f - sh->m)), base));
    }
    const float pc = lobe_pcos(sh);
    const float pv = g1 * d / (4.0f * wo.z);
    *pdf = FMA(1.0f - pc, pv, pc * wi.z * PBR_INV_PI);
    return f;
}

INLINE int bsdf_sample(TH const shade *sh, v3 wo, float u0, float u1, float u2,
                       TH v3 *wi)
{
    if (u0 < lobe_pcos(sh)) {
        const float r = SQRT(u1);
        float s;
        float c;
        sincos_2pi(u2, &s, &c);
        *wi = v3m(r * c, r * s, SQRT(FMAX(0.0f, 1.0f - u1)));
    } else {
        *wi = reflect_l(wo, ggx_vndf(wo, sh->a, u1, u2));
    }
    return wi->z > 1.0e-6f;
}

INLINE void onb(v3 n, TH v3 *t, TH v3 *b)
{
    const float sg = n.z >= 0.0f ? 1.0f : -1.0f;
    const float a = -1.0f / (sg + n.z);
    const float bb = n.x * n.y * a;
    *t = v3m(FMA(sg * n.x * n.x, a, 1.0f), sg * bb, -sg * n.x);
    *b = v3m(bb, FMA(n.y * n.y, a, sg), -n.y);
}

INLINE v3 to_local(v3 w, v3 t, v3 b, v3 n) { return v3m(vdot(w, t), vdot(w, b), vdot(w, n)); }

INLINE v3 to_world(v3 w, v3 t, v3 b, v3 n) { return vmad(vmad(vscale(t, w.x), w.y, b), w.z, n); }

// Spawn point of a ray leaving x on the side n faces: x pushed 256 ulps
// along n, or by 2^-16 n near the origin (Waechter and Binder 2019), so the
// new ray starts at t = 0 without finding the surface it left.
INLINE float off1(float p, float n)
{
    const int oi = (int)(256.0f * n);
    const uint32_t d = (uint32_t)(p < 0.0f ? -oi : oi);
    const float pi = BITS2F(F2BITS(p) + d);
    return FABS(p) < 0.03125f ? FMA(1.52587890625e-5f, n, p) : pi;
}

INLINE v3 offset_ray(v3 p, v3 n) { return v3m(off1(p.x, n.x), off1(p.y, n.y), off1(p.z, n.z)); }

INLINE float power_w(float a, float b)
{
    if (!(a > 0.0f)) return 0.0f;
    const float r = b / a;
    return 1.0f / FMA(r, r, 1.0f);
}

typedef struct hit {
    float t;
    float u;
    float v;
    uint32_t idx;
    uint32_t id;
} hit;

INLINE int isect(DEV bm_pbr_tri *tr, v3 o, v3 d, float tmin, float tmax,
                 TH float *t_out, TH float *u_out, TH float *v_out)
{
    const v3 e1 = v3ld(tr->e1);
    const v3 e2 = v3ld(tr->e2);
    const v3 p = vcross(d, e2);
    const float det = vdot(e1, p);
    if (det == 0.0f) return 0;
    const float sg = det < 0.0f ? -1.0f : 1.0f;
    const float ad = det * sg;
    const float eps = ad * 1.0e-6f;
    const float neg_eps = -eps;
    const float ad_eps = ad + eps;
    const v3 tv = vsub(o, v3ld(tr->v0));
    const float un = vdot(tv, p) * sg;
    if (!(un >= neg_eps && un <= ad_eps)) return 0;
    const v3 q = vcross(tv, e1);
    const float vn = vdot(d, q) * sg;
    if (!(vn >= neg_eps && un + vn <= ad_eps)) return 0;
    const float t = (vdot(e2, q) * sg) / ad;
    if (!(t >= tmin && t <= tmax)) return 0;
    *t_out = t;
    *u_out = clampv(un / ad, 0.0f, 1.0f);
    *v_out = clampv(vn / ad, 0.0f, 1.0f);
    return 1;
}

INLINE int slab(v3 mn, v3 mx, v3 o, v3 inv, float tmin, float tmax,
                TH float *tn_out)
{
    const float lx = inv.x < 0.0f ? mx.x : mn.x;
    const float hx = inv.x < 0.0f ? mn.x : mx.x;
    const float ly = inv.y < 0.0f ? mx.y : mn.y;
    const float hy = inv.y < 0.0f ? mn.y : mx.y;
    const float lz = inv.z < 0.0f ? mx.z : mn.z;
    const float hz = inv.z < 0.0f ? mn.z : mx.z;
    const float t0x = (lx - o.x) * inv.x;
    const float t1x = (hx - o.x) * inv.x;
    const float t0y = (ly - o.y) * inv.y;
    const float t1y = (hy - o.y) * inv.y;
    const float t0z = (lz - o.z) * inv.z;
    const float t1z = (hz - o.z) * inv.z;
    const float tn = FMAX(tmin, FMAX(t0x, FMAX(t0y, t0z)));
    const float tfr = FMIN(t1x, FMIN(t1y, t1z));
    const float tf =
        FMIN(tmax, tfr * (tfr < 0.0f ? (1.0f - BOX_SLACK) : (1.0f + BOX_SLACK)));
    *tn_out = tn;
    return tn <= tf;
}

INLINE v3 inv_dir(v3 d) { return v3m(1.0f / d.x, 1.0f / d.y, 1.0f / d.z); }

INLINE void leaf_hits(TH const pscene *s, uint32_t first, uint32_t cnt, v3 o,
                      v3 d, float tmin, uint32_t skip, TH hit *h)
{
    if (first >= s->n_tri || cnt > s->n_tri - first) return;
    for (uint32_t q = first; q < first + cnt; q++) {
        DEV bm_pbr_tri *tr = &s->tris[q];
        const uint32_t id = tr->id;
        if (id == skip) continue;
        float t;
        float u;
        float v;
        if (!isect(tr, o, d, tmin, h->t, &t, &u, &v)) continue;
        if (t < h->t || id < h->id) {
            h->t = t;
            h->u = u;
            h->v = v;
            h->idx = q;
            h->id = id;
        }
    }
}

INLINE int trace_closest(TH const pscene *s, v3 o, v3 d, float tmin, float tmax,
                         uint32_t skip, TH hit *h)
{
    h->t = tmax;
    h->u = 0.0f;
    h->v = 0.0f;
    h->idx = BM_PBR_INVALID;
    h->id = BM_PBR_INVALID;
    const v3 inv = inv_dir(d);
    uint32_t stk[BM_PBR_MAX_DEPTH];
    uint32_t sp = 0u;
    uint32_t cur = 0u;
    uint32_t visits = 0u;
    for (;;) {
        if (cur >= s->n_nodes || visits > s->n_nodes) break;
        visits++;
        DEV bm_pbr_bvh_node *nd = &s->nodes[cur];
        const float cull = FMA(FABS(h->t), CULL_SLACK, h->t);
        float tl = 0.0f;
        float tr = 0.0f;
        const int hl = (nd->lcount > 0u || nd->left != BM_PBR_INVALID) &&
                       slab(v3ld(nd->lmin), v3ld(nd->lmax), o, inv, tmin, cull, &tl);
        const int hr = (nd->rcount > 0u || nd->right != BM_PBR_INVALID) &&
                       slab(v3ld(nd->rmin), v3ld(nd->rmax), o, inv, tmin, cull, &tr);
        uint32_t nl = BM_PBR_INVALID;
        uint32_t nr = BM_PBR_INVALID;
        if (hl) {
            if (nd->lcount > 0u) {
                leaf_hits(s, nd->left, nd->lcount, o, d, tmin, skip, h);
            } else {
                nl = nd->left;
            }
        }
        if (hr) {
            if (nd->rcount > 0u) {
                leaf_hits(s, nd->right, nd->rcount, o, d, tmin, skip, h);
            } else {
                nr = nd->right;
            }
        }
        if (nl != BM_PBR_INVALID && nr != BM_PBR_INVALID) {
            const int near_l = tl <= tr;
            if (sp < BM_PBR_MAX_DEPTH) {
                stk[sp] = near_l ? nr : nl;
                sp++;
            }
            cur = near_l ? nl : nr;
        } else if (nl != BM_PBR_INVALID) {
            cur = nl;
        } else if (nr != BM_PBR_INVALID) {
            cur = nr;
        } else {
            if (sp == 0u) break;
            sp--;
            cur = stk[sp];
        }
    }
    return h->idx != BM_PBR_INVALID;
}

INLINE int trace_any(TH const pscene *s, v3 o, v3 d, float tmin, float tmax,
                     uint32_t skip)
{
    const v3 inv = inv_dir(d);
    uint32_t stk[BM_PBR_MAX_DEPTH];
    uint32_t sp = 0u;
    uint32_t cur = 0u;
    uint32_t visits = 0u;
    for (;;) {
        if (cur >= s->n_nodes || visits > s->n_nodes) return 0;
        visits++;
        DEV bm_pbr_bvh_node *nd = &s->nodes[cur];
        uint32_t n0 = BM_PBR_INVALID;
        uint32_t n1 = BM_PBR_INVALID;
        for (int side = 0; side < 2; side++) {
            const uint32_t ref = side == 0 ? nd->left : nd->right;
            const uint32_t cnt = side == 0 ? nd->lcount : nd->rcount;
            if (cnt == 0u && ref == BM_PBR_INVALID) continue;
            float tn;
            const v3 mn = side == 0 ? v3ld(nd->lmin) : v3ld(nd->rmin);
            const v3 mx = side == 0 ? v3ld(nd->lmax) : v3ld(nd->rmax);
            if (!slab(mn, mx, o, inv, tmin, tmax, &tn)) continue;
            if (cnt > 0u) {
                if (ref >= s->n_tri || cnt > s->n_tri - ref) continue;
                for (uint32_t q = ref; q < ref + cnt; q++) {
                    DEV bm_pbr_tri *tr = &s->tris[q];
                    if (tr->id == skip) continue;
                    float t;
                    float u;
                    float v;
                    if (isect(tr, o, d, tmin, tmax, &t, &u, &v)) return 1;
                }
            } else if (n0 == BM_PBR_INVALID) {
                n0 = ref;
            } else {
                n1 = ref;
            }
        }
        if (n1 != BM_PBR_INVALID) {
            if (sp < BM_PBR_MAX_DEPTH) {
                stk[sp] = n1;
                sp++;
            }
            cur = n0;
        } else if (n0 != BM_PBR_INVALID) {
            cur = n0;
        } else {
            if (sp == 0u) return 0;
            sp--;
            cur = stk[sp];
        }
    }
}

INLINE uint32_t mat_index(TH const pscene *s, uint32_t m)
{
    return m < s->n_mat ? m : s->n_mat - 1u;
}

INLINE v3 tri_normal(DEV bm_pbr_tri *t)
{
    return vnorm(vcross(v3ld(t->e1), v3ld(t->e2)));
}

typedef struct surf {
    v3 x;
    v3 o;
    v3 n;
    v3 wo;
    v3 t;
    v3 b;
    v3 lwo;
    v3 le;
    uint32_t tri;
    uint32_t type;
    shade sh;
} surf;

INLINE void surf_init(TH const pscene *s, TH surf *sf, v3 x, v3 n, v3 wo,
                      uint32_t tri, uint32_t mi)
{
    DEV bm_pbr_material *m = &s->mats[mi];
    sf->x = x;
    sf->o = offset_ray(x, n);
    sf->n = n;
    sf->wo = wo;
    sf->tri = tri;
    sf->type = m->type;
    sf->le = v3ld(m->emission);
    v3 t;
    v3 b;
    onb(n, &t, &b);
    sf->t = t;
    sf->b = b;
    v3 lwo = to_local(wo, t, b, n);
    if (!(lwo.z > 1.0e-6f)) lwo.z = 1.0e-6f;
    sf->lwo = lwo;
    shade sh;
    shade_setup(&sh, m, lwo.z, s->tab);
    sf->sh = sh;
}

INLINE int surf_from_g(TH const pscene *s, DEV bm_pbr_gbuffer *g, TH surf *sf)
{
    if (g->tri_id == BM_PBR_INVALID) return 0;
    const v3 x = v3ld(g->pos);
    const v3 n = v3ld(g->normal);
    const v3 wo = v3ld(g->wo);
    if (!vfinite(x) || !vfinite(n) || !vfinite(wo)) return 0;
    if (!(vmaxabs(n) > 0.0f) || !(vmaxabs(wo) > 0.0f)) return 0;
    surf_init(s, sf, x, vnorm(n), vnorm(wo), g->tri_id, mat_index(s, g->mat_id));
    return 1;
}

INLINE uint32_t light_pick(TH const pscene *s, float u0, float u1)
{
    uint32_t j = (uint32_t)(u0 * (float)s->n_light);
    if (j >= s->n_light) j = s->n_light - 1u;
    DEV bm_pbr_light *l = &s->lights[j];
    if (u1 < l->q) return j;
    return l->alias < s->n_light ? l->alias : j;
}

INLINE v3 light_point(DEV bm_pbr_light *l, float b1, float b2)
{
    return vmad(vmad(v3ld(l->v0), b1, v3ld(l->e1)), b2, v3ld(l->e2));
}

INLINE v3 light_nrm(DEV bm_pbr_light *l)
{
    return vnorm(vcross(v3ld(l->e1), v3ld(l->e2)));
}

INLINE v3 nee_sample(TH const pscene *s, TH const surf *sf, float u0, float u1,
                     float u2, float u3, int mis)
{
    const v3 zero = v3m(0.0f, 0.0f, 0.0f);
    const uint32_t li = light_pick(s, u0, u1);
    DEV bm_pbr_light *l = &s->lights[li];
    const float su = SQRT(u2);
    const v3 y = light_point(l, su * (1.0f - u3), su * u3);
    v3 wi = vsub(y, sf->o);
    const float d2 = vdot(wi, wi);
    if (!(d2 > 0.0f)) return zero;
    const float dist = SQRT(d2);
    wi = v3m(wi.x / dist, wi.y / dist, wi.z / dist);
    const float cx = vdot(sf->n, wi);
    if (!(cx > 0.0f)) return zero;
    const float cl = FABS(vdot(light_nrm(l), wi));
    if (!(cl > 0.0f)) return zero;
    const v3 lwi = to_local(wi, sf->t, sf->b, sf->n);
    if (!(lwi.z > 1.0e-6f)) return zero;
    float pb = 0.0f;
    const v3 f = bsdf_eval(&sf->sh, sf->lwo, lwi, &pb);
    if (!(vmaxc(f) > 0.0f)) return zero;
    const float pl = l->prob * d2 / (l->area * cl);
    if (!(pl > 0.0f) || !ISFINITE(pl)) return zero;
    if (trace_any(s, sf->o, wi, 0.0f, dist * SHADOW_SHORT, sf->tri)) return zero;
    const float w = mis != 0 ? power_w(pl, pb) : 1.0f;
    return vscale(vmul(f, v3ld(l->le)), cx * w / pl);
}

INLINE float light_pdf(TH const pscene *s, v3 le, float t, float cl)
{
    if (s->n_light == 0u || !(s->light_power > 0.0f) || !(cl > 0.0f)) return 0.0f;
    return lum(le) * (t * t) / (s->light_power * cl);
}

INLINE bm_pbr_gbuffer gbuf_make(TH const pscene *s, CST pbr_fc *fc, v3 o, v3 d,
                                TH const hit *h, uint32_t x, uint32_t y)
{
    bm_pbr_gbuffer g;
    const v3 wo = vneg(vnorm(d));
    g.pos[0] = 0.0f;
    g.pos[1] = 0.0f;
    g.pos[2] = 0.0f;
    g.hit_t = -1.0f;
    g.normal[0] = 0.0f;
    g.normal[1] = 0.0f;
    g.normal[2] = 0.0f;
    g.tri_id = BM_PBR_INVALID;
    g.wo[0] = wo.x;
    g.wo[1] = wo.y;
    g.wo[2] = wo.z;
    g.mat_id = 0u;
    g.albedo[0] = 0.0f;
    g.albedo[1] = 0.0f;
    g.albedo[2] = 0.0f;
    g.roughness = 0.0f;
    g.bary[0] = 0.0f;
    g.bary[1] = 0.0f;
    g.metallic = 0.0f;
    g.pad0 = 0.0f;
    g.motion[0] = 0.0f;
    g.motion[1] = 0.0f;
    g.pad1[0] = 0.0f;
    g.pad1[1] = 0.0f;
    if (h->idx == BM_PBR_INVALID) return g;
    DEV bm_pbr_tri *tr = &s->tris[h->idx];
    const v3 xh = vmad(o, h->t, d);
    v3 n = tri_normal(tr);
    if (vdot(n, d) > 0.0f) n = vneg(n);
    const uint32_t mi = mat_index(s, tr->mat);
    DEV bm_pbr_material *m = &s->mats[mi];
    g.pos[0] = xh.x;
    g.pos[1] = xh.y;
    g.pos[2] = xh.z;
    g.hit_t = h->t;
    g.normal[0] = n.x;
    g.normal[1] = n.y;
    g.normal[2] = n.z;
    g.tri_id = h->id;
    g.mat_id = mi;
    g.albedo[0] = m->albedo[0];
    g.albedo[1] = m->albedo[1];
    g.albedo[2] = m->albedo[2];
    g.roughness = m->roughness;
    g.metallic = m->metallic;
    g.bary[0] = h->u;
    g.bary[1] = h->v;
    if (fc->use_rays == 0u && fc->peye[3] != 0.0f) {
        float mx;
        float my;
        motion_vec(fc, xh, (float)x + 0.5f, (float)y + 0.5f, &mx, &my);
        g.motion[0] = mx;
        g.motion[1] = my;
    }
    return g;
}

INLINE int prim_ray(CST pbr_fc *fc, DEV bm_pbr_ray *rays, uint32_t x, uint32_t y,
                    TH v3 *o, TH v3 *d, TH float *tmin, TH float *tmax)
{
    if (fc->use_rays != 0u) {
        DEV bm_pbr_ray *ry = &rays[y * fc->w + x];
        const v3 ro = v3ld(ry->org);
        const v3 rd = v3ld(ry->dir);
        const float r0 = ry->tmin;
        const float r1 = ry->tmax;
        const int ok = vfinite(ro) && vmaxabs(ro) <= BM_PBR_COORD_MAX &&
                       vfinite(rd) && vmaxabs(rd) > 0.0f && ISFINITE(r0) && ISFINITE(r1) && r0 <= r1;
        if (ok) {
            *o = ro;
            *d = rd;
            *tmin = r0;
            *tmax = r1;
        } else {
            *o = v3m(0.0f, 0.0f, 0.0f);
            *d = v3m(0.0f, 0.0f, 1.0f);
            *tmin = 0.0f;
            *tmax = 0.0f;
        }
        return ok;
    }
    rng r;
    rng_init(&r, fc, y * fc->w + x, 0u, ST_CAM);
    const float l1 = rng_u(&r);
    const float l2 = rng_u(&r);
    cam_ray(fc, (float)x + 0.5f, (float)y + 0.5f, l1, l2, o, d);
    *tmin = 0.0f;
    *tmax = PBR_FAR;
    return 1;
}

INLINE bm_pbr_gbuffer prim_pixel(TH const pscene *s, CST pbr_fc *fc,
                                 DEV bm_pbr_ray *rays, uint32_t x, uint32_t y)
{
    v3 o;
    v3 d;
    float tmin;
    float tmax;
    hit h;
    h.t = 0.0f;
    h.u = 0.0f;
    h.v = 0.0f;
    h.idx = BM_PBR_INVALID;
    h.id = BM_PBR_INVALID;
    if (prim_ray(fc, rays, x, y, &o, &d, &tmin, &tmax)) {
        trace_closest(s, o, d, tmin, tmax, BM_PBR_INVALID, &h);
    }
    return gbuf_make(s, fc, o, d, &h, x, y);
}

INLINE v4 direct_pixel(TH const pscene *s, CST pbr_fc *fc, DEV bm_pbr_gbuffer *g,
                       uint32_t pix)
{
    surf sf;
    if (!surf_from_g(s, g, &sf)) return v4m(0.0f, 0.0f, 0.0f, 0.0f);
    const int mirror = sf.type == BM_PBR_MIRROR;
    const int use_nee = fc->strategy != BM_PBR_BSDF_ONLY && s->n_light > 0u && !mirror;
    const int use_bsdf = fc->strategy != BM_PBR_NEE_ONLY;
    const int mis = fc->strategy == BM_PBR_MIS;
    v3 acc = v3m(0.0f, 0.0f, 0.0f);
    for (uint32_t smp = 0u; smp < fc->spp; smp++) {
        rng r;
        rng_init(&r, fc, pix, smp, ST_DIRECT);
        const float a0 = rng_u(&r);
        const float a1 = rng_u(&r);
        const float a2 = rng_u(&r);
        const float a3 = rng_u(&r);
        const float b0 = rng_u(&r);
        const float b1 = rng_u(&r);
        const float b2 = rng_u(&r);
        if (use_nee) acc = vadd(acc, nee_sample(s, &sf, a0, a1, a2, a3, mis));
        if (!use_bsdf) continue;
        v3 wi;
        v3 wgt;
        float pb = 0.0f;
        int delta = 0;
        if (mirror) {
            wi = to_world(v3m(-sf.lwo.x, -sf.lwo.y, sf.lwo.z), sf.t, sf.b, sf.n);
            wgt = schlick(sf.sh.albedo, sf.lwo.z);
            delta = 1;
        } else {
            v3 lwi;
            if (!bsdf_sample(&sf.sh, sf.lwo, b0, b1, b2, &lwi)) continue;
            const v3 f = bsdf_eval(&sf.sh, sf.lwo, lwi, &pb);
            if (!(pb > 0.0f)) continue;
            wgt = vscale(f, lwi.z / pb);
            wi = to_world(lwi, sf.t, sf.b, sf.n);
        }
        hit h;
        if (trace_closest(s, sf.o, wi, 0.0f, PBR_FAR, sf.tri, &h)) {
            DEV bm_pbr_tri *tr = &s->tris[h.idx];
            const v3 le = v3ld(s->mats[mat_index(s, tr->mat)].emission);
            if (!(vmaxc(le) > 0.0f)) continue;
            float w = 1.0f;
            if (mis && !delta) {
                w = power_w(pb, light_pdf(s, le, h.t, FABS(vdot(tri_normal(tr), wi))));
            }
            acc = vadd(acc, vscale(vmul(wgt, le), w));
        } else {
            acc = vadd(acc, vmul(wgt, s->env));
        }
    }
    const float n = (float)fc->spp;
    return v4m(sf.le.x + acc.x / n, sf.le.y + acc.y / n, sf.le.z + acc.z / n, 1.0f);
}

typedef struct lsamp {
    v3 f;
    float p;
    v3 wi;
    float dist;
} lsamp;

INLINE lsamp restir_eval(TH const pscene *s, TH const surf *sf, uint32_t li,
                         float b1, float b2)
{
    lsamp r;
    r.f = v3m(0.0f, 0.0f, 0.0f);
    r.p = 0.0f;
    r.wi = v3m(0.0f, 0.0f, 1.0f);
    r.dist = 0.0f;
    if (li >= s->n_light || sf->type == BM_PBR_MIRROR) return r;
    DEV bm_pbr_light *l = &s->lights[li];
    const v3 y = light_point(l, b1, b2);
    const v3 wv = vsub(y, sf->o);
    const float d2 = vdot(wv, wv);
    if (!(d2 > 0.0f)) return r;
    const float dist = SQRT(d2);
    const v3 wi = v3m(wv.x / dist, wv.y / dist, wv.z / dist);
    const float cx = vdot(sf->n, wi);
    if (!(cx > 0.0f)) return r;
    const float cl = FABS(vdot(light_nrm(l), wi));
    if (!(cl > 0.0f)) return r;
    const v3 lwi = to_local(wi, sf->t, sf->b, sf->n);
    if (!(lwi.z > 1.0e-6f)) return r;
    float pb = 0.0f;
    const v3 f = bsdf_eval(&sf->sh, sf->lwo, lwi, &pb);
    const v3 fv = vscale(vmul(f, v3ld(l->le)), cx * cl / d2);
    const float p = lum(fv);
    if (!(p > 0.0f) || !ISFINITE(p)) return r;
    r.f = fv;
    r.p = p;
    r.wi = wi;
    r.dist = dist;
    return r;
}

INLINE int restir_vis(TH const pscene *s, TH const surf *sf, lsamp ls)
{
    return !trace_any(s, sf->o, ls.wi, 0.0f, ls.dist * SHADOW_SHORT, sf->tri);
}

INLINE bm_pbr_reservoir restir_empty(float m)
{
    bm_pbr_reservoir r;
    r.light = BM_PBR_INVALID;
    r.u = 0.0f;
    r.v = 0.0f;
    r.W = 0.0f;
    r.M = m;
    r.p_hat = 0.0f;
    r.pad[0] = 0.0f;
    r.pad[1] = 0.0f;
    return r;
}

INLINE bm_pbr_reservoir restir_a(TH const pscene *s, CST pbr_fc *fc,
                                 DEV bm_pbr_gbuffer *gb, DEV bm_pbr_gbuffer *pgb,
                                 DEV bm_pbr_reservoir *pres, uint32_t x, uint32_t y)
{
    const uint32_t pix = y * fc->w + x;
    DEV bm_pbr_gbuffer *g = &gb[pix];
    surf sf;
    if (s->n_light == 0u || !surf_from_g(s, g, &sf) || sf.type == BM_PBR_MIRROR) {
        return restir_empty(0.0f);
    }
    rng r;
    rng_init(&r, fc, pix, 0u, ST_RIS);
    float wsum = 0.0f;
    uint32_t sel = BM_PBR_INVALID;
    float sb1 = 0.0f;
    float sb2 = 0.0f;
    lsamp sls = restir_eval(s, &sf, BM_PBR_INVALID, 0.0f, 0.0f);
    for (uint32_t k = 0u; k < fc->cand; k++) {
        const float u0 = rng_u(&r);
        const float u1 = rng_u(&r);
        const float u2 = rng_u(&r);
        const float u3 = rng_u(&r);
        const float us = rng_u(&r);
        const uint32_t li = light_pick(s, u0, u1);
        const float su = SQRT(u2);
        const float b1 = su * (1.0f - u3);
        const float b2 = su * u3;
        const lsamp ls = restir_eval(s, &sf, li, b1, b2);
        DEV bm_pbr_light *l = &s->lights[li];
        const float src = l->prob / l->area;
        const float w = ls.p > 0.0f && src > 0.0f ? ls.p / src : 0.0f;
        if (!(w > 0.0f) || !ISFINITE(w)) continue;
        wsum += w;
        if (us * wsum < w) {
            sel = li;
            sb1 = b1;
            sb2 = b2;
            sls = ls;
        }
    }
    const float mc = (float)fc->cand;
    bm_pbr_reservoir rc = restir_empty(mc);
    if (sel != BM_PBR_INVALID && ISFINITE(wsum)) {
        rc.light = sel;
        rc.u = sb1;
        rc.v = sb2;
        rc.p_hat = sls.p;
        rc.W = restir_vis(s, &sf, sls) ? wsum / (mc * sls.p) : 0.0f;
    }
    if ((fc->rflags & RF_TEMPORAL) == 0u) return rc;
    const float mx = g->motion[0];
    const float my = g->motion[1];
    if (!(FABS(mx) < MOTION_LIMIT && FABS(my) < MOTION_LIMIT)) return rc;
    const float px = (float)x + 0.5f + mx;
    const float py = (float)y + 0.5f + my;
    if (!(px >= 0.0f && px < (float)fc->w && py >= 0.0f && py < (float)fc->h)) return rc;
    uint32_t qx = (uint32_t)px;
    uint32_t qy = (uint32_t)py;
    if (qx >= fc->w) qx = fc->w - 1u;
    if (qy >= fc->h) qy = fc->h - 1u;
    const uint32_t q = qy * fc->w + qx;
    surf st;
    if (!surf_from_g(s, &pgb[q], &st) || st.type == BM_PBR_MIRROR) return rc;
    if (vdot(sf.n, st.n) < SIM_COS || !(vlen(vsub(sf.x, st.x)) <= SIM_DIST * g->hit_t)) return rc;
    const bm_pbr_reservoir pr = pres[q];
    if (!ISFINITE(pr.M) || !(pr.M > 0.0f)) return rc;
    const float mt = FMIN(pr.M, (float)(fc->hcap * fc->cand));
    const int has_t = pr.light < s->n_light && ISFINITE(pr.W) && pr.W > 0.0f &&
                      pr.u >= 0.0f && pr.v >= 0.0f && pr.u + pr.v <= 1.0f;
    float wc = 0.0f;
    if (rc.light != BM_PBR_INVALID && rc.W > 0.0f) {
        const lsamp lt = restir_eval(s, &st, rc.light, rc.u, rc.v);
        float ptc = lt.p;
        if (ptc > 0.0f && !restir_vis(s, &st, lt)) ptc = 0.0f;
        const float num = mc * rc.p_hat;
        wc = num / FMA(mt, ptc, num) * rc.p_hat * rc.W;
    }
    float wt = 0.0f;
    float pct = 0.0f;
    if (has_t) {
        const lsamp lt = restir_eval(s, &st, pr.light, pr.u, pr.v);
        if (lt.p > 0.0f) {
            const lsamp lc = restir_eval(s, &sf, pr.light, pr.u, pr.v);
            pct = lc.p;
            if (pct > 0.0f && !restir_vis(s, &sf, lc)) pct = 0.0f;
            if (pct > 0.0f) {
                const float num = mt * lt.p;
                wt = num / FMA(mc, pct, num) * pct * pr.W;
            }
        }
    }
    bm_pbr_reservoir ro = rc;
    ro.M = mc + mt;
    const float ws = wc + wt;
    if (!(ws > 0.0f) || !ISFINITE(ws)) {
        ro.W = 0.0f;
        return ro;
    }
    const float u = rng_u(&r);
    if (wt > 0.0f && u * ws < wt) {
        ro.light = pr.light;
        ro.u = pr.u;
        ro.v = pr.v;
        ro.p_hat = pct;
        ro.W = ws / pct;
    } else {
        ro.W = ws / rc.p_hat;
    }
    return ro;
}

INLINE v4 restir_b(TH const pscene *s, CST pbr_fc *fc, DEV bm_pbr_gbuffer *gb,
                   DEV bm_pbr_reservoir *r1, uint32_t x, uint32_t y,
                   TH bm_pbr_reservoir *out)
{
    const uint32_t pix = y * fc->w + x;
    DEV bm_pbr_gbuffer *g = &gb[pix];
    surf sc;
    *out = restir_empty(0.0f);
    if (!surf_from_g(s, g, &sc)) return v4m(0.0f, 0.0f, 0.0f, 0.0f);
    if (s->n_light == 0u || sc.type == BM_PBR_MIRROR) return v4v(sc.le, 1.0f);
    const uint32_t base = fc->lo * fc->w;
    uint32_t dq[MAX_DOM];
    uint32_t nd = 1u;
    dq[0] = pix;
    rng r;
    rng_init(&r, fc, pix, 0u, ST_SPATIAL);
    for (uint32_t k = 0u; k < fc->n_spatial; k++) {
        const float u0 = rng_u(&r);
        const float u1 = rng_u(&r);
        const float rad = fc->radius * SQRT(u0);
        float sn;
        float cs;
        sincos_2pi(u1, &sn, &cs);
        const float dxf = FLOOR(FMA(rad, cs, 0.5f));
        const float dyf = FLOOR(FMA(rad, sn, 0.5f));
        if (dxf == 0.0f && dyf == 0.0f) continue;
        const int nx = (int)x + (int)dxf;
        const int ny = (int)y + (int)dyf;
        if (nx < 0 || nx >= (int)fc->w || ny < (int)fc->lo || ny >= (int)fc->hi) continue;
        const uint32_t q = (uint32_t)ny * fc->w + (uint32_t)nx;
        int dup = 0;
        for (uint32_t u = 0u; u < nd; u++) {
            if (dq[u] == q) dup = 1;
        }
        if (dup) continue;
        DEV bm_pbr_gbuffer *gq = &gb[q];
        if (gq->tri_id == BM_PBR_INVALID) continue;
        if (vdot(v3ld(g->normal), v3ld(gq->normal)) < SIM_COS) continue;
        if (!(FABS(gq->hit_t - g->hit_t) <= SIM_DIST * g->hit_t)) continue;
        dq[nd] = q;
        nd++;
    }
    float sm[MAX_DOM];
    float sw[MAX_DOM];
    float su[MAX_DOM];
    float sv[MAX_DOM];
    float sp[MAX_DOM];
    float num[MAX_DOM];
    float den[MAX_DOM];
    float pcv[MAX_DOM];
    uint32_t sl[MAX_DOM];
    for (uint32_t i = 0u; i < nd; i++) {
        const bm_pbr_reservoir ri = r1[dq[i] - base];
        sm[i] = ISFINITE(ri.M) && ri.M > 0.0f ? ri.M : 0.0f;
        const int ok = ri.light < s->n_light && ISFINITE(ri.W) && ri.W > 0.0f &&
                       ISFINITE(ri.p_hat) && ri.p_hat > 0.0f && sm[i] > 0.0f;
        sl[i] = ok ? ri.light : BM_PBR_INVALID;
        sw[i] = ri.W;
        su[i] = ri.u;
        sv[i] = ri.v;
        sp[i] = ri.p_hat;
        num[i] = ok ? sm[i] * ri.p_hat : 0.0f;
        den[i] = 0.0f;
        pcv[i] = 0.0f;
    }
    for (uint32_t l = 0u; l < nd; l++) {
        if (!(sm[l] > 0.0f)) continue;
        surf sd;
        if (l == 0u) {
            sd = sc;
        } else if (!surf_from_g(s, &gb[dq[l]], &sd)) {
            continue;
        }
        for (uint32_t i = 0u; i < nd; i++) {
            if (sl[i] == BM_PBR_INVALID) continue;
            if (i == l) {
                den[i] += num[i];
                if (l == 0u) pcv[i] = sp[i];
                continue;
            }
            const lsamp ls = restir_eval(s, &sd, sl[i], su[i], sv[i]);
            float pv = ls.p;
            if (pv > 0.0f && !restir_vis(s, &sd, ls)) pv = 0.0f;
            den[i] = FMA(sm[l], pv, den[i]);
            if (l == 0u) pcv[i] = pv;
        }
    }
    float ws = 0.0f;
    float mtot = 0.0f;
    int sel = -1;
    for (uint32_t i = 0u; i < nd; i++) {
        mtot += sm[i];
        if (sl[i] == BM_PBR_INVALID || !(den[i] > 0.0f)) continue;
        const float w = num[i] / den[i] * pcv[i] * sw[i];
        if (!(w > 0.0f) || !ISFINITE(w)) continue;
        ws += w;
        if (rng_u(&r) * ws < w) sel = (int)i;
    }
    bm_pbr_reservoir ro = restir_empty(mtot);
    if (sel < 0 || !ISFINITE(ws)) {
        *out = ro;
        return v4v(sc.le, 1.0f);
    }
    const uint32_t si = (uint32_t)sel;
    ro.light = sl[si];
    ro.u = su[si];
    ro.v = sv[si];
    ro.p_hat = pcv[si];
    ro.W = ws / pcv[si];
    *out = ro;
    const lsamp lf = restir_eval(s, &sc, ro.light, ro.u, ro.v);
    return v4v(vmad(sc.le, ro.W, lf.f), 1.0f);
}

INLINE v4 path_pixel(TH const pscene *s, CST pbr_fc *fc, uint32_t x, uint32_t y)
{
    const uint32_t pix = y * fc->w + x;
    v3 acc = v3m(0.0f, 0.0f, 0.0f);
    float hits = 0.0f;
    for (uint32_t smp = 0u; smp < fc->spp; smp++) {
        rng r;
        rng_init(&r, fc, pix, smp, ST_PATH);
        const float j0 = rng_u(&r);
        const float j1 = rng_u(&r);
        const float l1 = rng_u(&r);
        const float l2 = rng_u(&r);
        float jx = 0.5f;
        float jy = 0.5f;
        if ((fc->flags & BM_PBR_VIEW_JITTER) != 0u) {
            jx = j0;
            jy = j1;
        }
        v3 o;
        v3 d;
        cam_ray(fc, (float)x + jx, (float)y + jy, l1, l2, &o, &d);
        v3 thr = v3m(1.0f, 1.0f, 1.0f);
        v3 ls = v3m(0.0f, 0.0f, 0.0f);
        float pdf_prev = 0.0f;
        int delta = 1;
        uint32_t skip = BM_PBR_INVALID;
        for (uint32_t b = 0u;; b++) {
            hit h;
            if (!trace_closest(s, o, d, 0.0f, PBR_FAR, skip, &h)) {
                ls = vadd(ls, vmul(thr, s->env));
                break;
            }
            if (b == 0u) hits += 1.0f;
            DEV bm_pbr_tri *tr = &s->tris[h.idx];
            const uint32_t mi = mat_index(s, tr->mat);
            const v3 ng = tri_normal(tr);
            const v3 le = v3ld(s->mats[mi].emission);
            if (vmaxc(le) > 0.0f) {
                float w = 1.0f;
                if (!delta) w = power_w(pdf_prev, light_pdf(s, le, h.t, FABS(vdot(ng, d))));
                ls = vadd(ls, vscale(vmul(thr, le), w));
            }
            if (b >= fc->bounces) break;
            const v3 xh = vmad(o, h.t, d);
            const v3 n = vdot(ng, d) > 0.0f ? vneg(ng) : ng;
            surf sf;
            surf_init(s, &sf, xh, n, vneg(d), h.id, mi);
            const float a0 = rng_u(&r);
            const float a1 = rng_u(&r);
            const float a2 = rng_u(&r);
            const float a3 = rng_u(&r);
            const float c0 = rng_u(&r);
            const float c1 = rng_u(&r);
            const float c2 = rng_u(&r);
            const float rr = rng_u(&r);
            if (sf.type == BM_PBR_MIRROR) {
                thr = vmul(thr, schlick(sf.sh.albedo, sf.lwo.z));
                d = to_world(v3m(-sf.lwo.x, -sf.lwo.y, sf.lwo.z), sf.t, sf.b, sf.n);
                delta = 1;
            } else {
                if (s->n_light > 0u) ls = vadd(ls, vmul(thr, nee_sample(s, &sf, a0, a1, a2, a3, 1)));
                v3 lwi;
                if (!bsdf_sample(&sf.sh, sf.lwo, c0, c1, c2, &lwi)) break;
                float pb = 0.0f;
                const v3 f = bsdf_eval(&sf.sh, sf.lwo, lwi, &pb);
                if (!(pb > 0.0f)) break;
                thr = vmul(thr, vscale(f, lwi.z / pb));
                d = to_world(lwi, sf.t, sf.b, sf.n);
                pdf_prev = pb;
                delta = 0;
            }
            if (b >= 2u) {
                const float p = FMIN(1.0f, vmaxc(thr));
                if (!(rr < p)) break;
                thr = v3m(thr.x / p, thr.y / p, thr.z / p);
            }
            o = sf.o;
            skip = h.id;
        }
        acc = vadd(acc, ls);
    }
    const float n = (float)fc->spp;
    return v4m(acc.x / n, acc.y / n, acc.z / n, hits / n);
}

typedef struct svgf_feat {
    float nx;
    float ny;
    float nz;
    float z;
    float gx;
    float gy;
    float hit;
    float pad;
} svgf_feat;

INLINE int gb_hit(DEV bm_pbr_gbuffer *g)
{
    return g->tri_id != BM_PBR_INVALID && ISFINITE(g->hit_t) && g->hit_t >= 0.0f &&
           vfinite(v3ld(g->normal)) && vfinite(v3ld(g->pos)) &&
           vmaxabs(v3ld(g->normal)) > 0.0f;
}

INLINE svgf_feat svgf_feature(CST pbr_fc *fc, DEV bm_pbr_gbuffer *gb, uint32_t x,
                              uint32_t y)
{
    svgf_feat f;
    f.nx = 0.0f;
    f.ny = 0.0f;
    f.nz = 0.0f;
    f.z = 0.0f;
    f.gx = 0.0f;
    f.gy = 0.0f;
    f.hit = 0.0f;
    f.pad = 0.0f;
    const uint32_t pix = y * fc->w + x;
    DEV bm_pbr_gbuffer *g = &gb[pix];
    if (!gb_hit(g)) return f;
    const v3 n = vnorm(v3ld(g->normal));
    const float z = g->hit_t;
    float bx = PBR_FAR;
    float by = PBR_FAR;
    if (x > 0u && gb_hit(&gb[pix - 1u])) bx = FMIN(bx, FABS(z - gb[pix - 1u].hit_t));
    if (x + 1u < fc->w && gb_hit(&gb[pix + 1u])) bx = FMIN(bx, FABS(z - gb[pix + 1u].hit_t));
    if (y > 0u && gb_hit(&gb[pix - fc->w])) by = FMIN(by, FABS(z - gb[pix - fc->w].hit_t));
    if (y + 1u < fc->h && gb_hit(&gb[pix + fc->w])) by = FMIN(by, FABS(z - gb[pix + fc->w].hit_t));
    f.nx = n.x;
    f.ny = n.y;
    f.nz = n.z;
    f.z = z;
    f.gx = bx < PBR_FAR ? bx : 0.0f;
    f.gy = by < PBR_FAR ? by : 0.0f;
    f.hit = 1.0f;
    return f;
}

INLINE bm_pbr_svgf_history svgf_temporal(CST pbr_fc *fc, DEV float *color,
                                         DEV bm_pbr_gbuffer *gb, DEV bm_pbr_gbuffer *pgb,
                                         DEV bm_pbr_svgf_history *hin, uint32_t x,
                                         uint32_t y)
{
    const uint32_t pix = y * fc->w + x;
    v3 c = v3m(color[pix * 4u], color[pix * 4u + 1u], color[pix * 4u + 2u]);
    if (!vfinite(c)) c = v3m(0.0f, 0.0f, 0.0f);
    const float l = lum(c);
    const float l2 = FMIN(l * l, PBR_FAR);
    bm_pbr_svgf_history o;
    o.color[0] = c.x;
    o.color[1] = c.y;
    o.color[2] = c.z;
    o.color[3] = 1.0f;
    o.moments[0] = l;
    o.moments[1] = l2;
    o.moments[2] = 0.0f;
    o.moments[3] = 0.0f;
    DEV bm_pbr_gbuffer *g = &gb[pix];
    if (!gb_hit(g)) return o;
    o.moments[2] = 1.0f;
    if ((fc->rflags & RF_HISTORY) == 0u) return o;
    const float mx = g->motion[0];
    const float my = g->motion[1];
    if (!(FABS(mx) < MOTION_LIMIT && FABS(my) < MOTION_LIMIT)) return o;
    const float fx = ((float)x + 0.5f + mx) - 0.5f;
    const float fy = ((float)y + 0.5f + my) - 0.5f;
    if (!(fx > -1.0f && fx < (float)fc->w && fy > -1.0f && fy < (float)fc->h)) return o;
    const float x0f = FLOOR(fx);
    const float y0f = FLOOR(fy);
    const float tx = fx - x0f;
    const float ty = fy - y0f;
    const int x0 = (int)x0f;
    const int y0 = (int)y0f;
    const v3 n = vnorm(v3ld(g->normal));
    const v3 pos = v3ld(g->pos);
    float sw = 0.0f;
    float h1 = 0.0f;
    float h2 = 0.0f;
    float hl = 0.0f;
    v3 hc = v3m(0.0f, 0.0f, 0.0f);
    for (int j = 0; j < 2; j++) {
        for (int i = 0; i < 2; i++) {
            const int px = x0 + i;
            const int py = y0 + j;
            if (px < 0 || py < 0 || px >= (int)fc->w || py >= (int)fc->h) continue;
            const float w = (i != 0 ? tx : 1.0f - tx) * (j != 0 ? ty : 1.0f - ty);
            if (!(w > 0.0f)) continue;
            const uint32_t q = (uint32_t)py * fc->w + (uint32_t)px;
            DEV bm_pbr_gbuffer *pg = &pgb[q];
            if (!gb_hit(pg)) continue;
            if (vdot(n, vnorm(v3ld(pg->normal))) < SIM_COS) continue;
            if (!(vlen(vsub(pos, v3ld(pg->pos))) <= SIM_DIST * g->hit_t)) continue;
            DEV bm_pbr_svgf_history *hh = &hin[q];
            const v3 hcol = v3ld(hh->color);
            if (!vfinite(hcol) || !ISFINITE(hh->moments[0]) || !ISFINITE(hh->moments[1]) ||
                !ISFINITE(hh->moments[2])) {
                continue;
            }
            sw += w;
            hc = vmad(hc, w, hcol);
            h1 = FMA(w, hh->moments[0], h1);
            h2 = FMA(w, hh->moments[1], h2);
            hl = FMA(w, hh->moments[2], hl);
        }
    }
    if (!(sw > 1.0e-3f)) return o;
    hc = v3m(hc.x / sw, hc.y / sw, hc.z / sw);
    h1 = h1 / sw;
    h2 = h2 / sw;
    hl = hl / sw;
    const float len = FMIN(FMAX(hl, 0.0f) + 1.0f, HIST_MAX);
    const float ac = FMAX(fc->alpha_c, 1.0f / len);
    const float am = FMAX(fc->alpha_m, 1.0f / len);
    o.color[0] = FMA(ac, c.x - hc.x, hc.x);
    o.color[1] = FMA(ac, c.y - hc.y, hc.y);
    o.color[2] = FMA(ac, c.z - hc.z, hc.z);
    o.moments[0] = FMA(am, l - h1, h1);
    o.moments[1] = FMA(am, l2 - h2, h2);
    o.moments[2] = len;
    return o;
}

INLINE float svgf_wn(svgf_feat a, svgf_feat b)
{
    float d = FMAX(0.0f, FMA(a.nz, b.nz, FMA(a.ny, b.ny, a.nx * b.nx)));
    for (int k = 0; k < 7; k++) d = d * d;
    return d;
}

INLINE float svgf_dz(svgf_feat p, svgf_feat q, float ox, float oy, float sigma_z)
{
    return FABS(p.z - q.z) / FMA(sigma_z, FMA(p.gx, FABS(ox), p.gy * FABS(oy)), SVGF_EPS_Z);
}

INLINE float svgf_h(int k)
{
    return k == 0 ? 0.375f : ((k == 1 || k == -1) ? 0.25f : 0.0625f);
}

INLINE v4 svgf_variance(CST pbr_fc *fc, DEV svgf_feat *ft, DEV bm_pbr_svgf_history *tm,
                        uint32_t x, uint32_t y)
{
    const uint32_t i = (y - fc->lo) * fc->w + x;
    DEV bm_pbr_svgf_history *t = &tm[i];
    const svgf_feat f = ft[i];
    if (f.hit == 0.0f) return v4m(t->color[0], t->color[1], t->color[2], 0.0f);
    float var;
    if (t->moments[2] >= 4.0f) {
        var = FMAX(0.0f, t->moments[1] - t->moments[0] * t->moments[0]);
    } else {
        float s1 = 0.0f;
        float s2 = 0.0f;
        float sw = 0.0f;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                const int px = (int)x + dx;
                const int py = (int)y + dy;
                if (px < 0 || px >= (int)fc->w || py < (int)fc->lo || py >= (int)fc->hi) continue;
                const uint32_t q = (uint32_t)(py - (int)fc->lo) * fc->w + (uint32_t)px;
                const svgf_feat fq = ft[q];
                if (fq.hit == 0.0f) continue;
                float w = 1.0f;
                if (dx != 0 || dy != 0) {
                    const float arg = svgf_dz(f, fq, (float)dx, (float)dy, fc->sigma_z);
                    w = (arg > 80.0f || !(arg >= 0.0f)) ? 0.0f : svgf_wn(f, fq) * exp_neg(arg);
                    if (w < FLT_TINY) w = 0.0f;
                }
                s1 = FMA(w, tm[q].moments[0], s1);
                s2 = FMA(w, tm[q].moments[1], s2);
                sw += w;
            }
        }
        const float m1 = s1 / sw;
        const float m2 = s2 / sw;
        var = FMAX(0.0f, m2 - m1 * m1);
    }
    if (!ISFINITE(var)) var = 0.0f;
    return v4m(t->color[0], t->color[1], t->color[2], var);
}

INLINE v4 svgf_atrous(CST pbr_fc *fc, DEV svgf_feat *ft, DEV v4 *in, uint32_t x,
                      uint32_t y)
{
    const int stp = (int)fc->stp;
    const uint32_t i = (y - fc->lo) * fc->w + x;
    const v4 c = in[i];
    const svgf_feat f = ft[i];
    if (f.hit == 0.0f) return c;
    float gv = 0.0f;
    float gw = 0.0f;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            const int px = (int)x + dx;
            const int py = (int)y + dy;
            if (px < 0 || px >= (int)fc->w || py < (int)fc->lo || py >= (int)fc->hi) continue;
            const uint32_t q = (uint32_t)(py - (int)fc->lo) * fc->w + (uint32_t)px;
            const float k = (dx == 0 ? 0.5f : 0.25f) * (dy == 0 ? 0.5f : 0.25f);
            gv = FMA(k, in[q].w, gv);
            gw += k;
        }
    }
    gv = gv / gw;
    const float lp = lum(v3m(c.x, c.y, c.z));
    const float dl = FMA(fc->sigma_l, SQRT(FMAX(0.0f, gv)), SVGF_EPS_L);
    float sw = 0.0f;
    float sv = 0.0f;
    v3 sc = v3m(0.0f, 0.0f, 0.0f);
    for (int j = -2; j <= 2; j++) {
        for (int k = -2; k <= 2; k++) {
            const int px = (int)x + k * stp;
            const int py = (int)y + j * stp;
            if (px < 0 || px >= (int)fc->w || py < (int)fc->lo || py >= (int)fc->hi) continue;
            const uint32_t q = (uint32_t)(py - (int)fc->lo) * fc->w + (uint32_t)px;
            const svgf_feat fq = ft[q];
            if (fq.hit == 0.0f) continue;
            const v4 cq = in[q];
            float w = svgf_h(k) * svgf_h(j);
            if (k != 0 || j != 0) {
                const float arg = svgf_dz(f, fq, (float)(k * stp), (float)(j * stp), fc->sigma_z) +
                                  FABS(lp - lum(v3m(cq.x, cq.y, cq.z))) / dl;
                w = (arg > 80.0f || !(arg >= 0.0f)) ? 0.0f : w * svgf_wn(f, fq) * exp_neg(arg);
                if (w < FLT_TINY) w = 0.0f;
            }
            float w2 = w * w;
            if (w2 < FLT_TINY) w2 = 0.0f;
            sw += w;
            sc = vmad(sc, w, v3m(cq.x, cq.y, cq.z));
            sv = FMA(w2, cq.w, sv);
        }
    }
    return v4m(sc.x / sw, sc.y / sw, sc.z / sw, sv / (sw * sw));
}

)

_Static_assert(sizeof(pbr_fc) == 304, "pbr_fc layout");
_Static_assert(sizeof(svgf_feat) == 32, "svgf_feat layout");
_Static_assert(sizeof(bm_pbr_bvh_node) == 64, "node layout");
_Static_assert(sizeof(bm_pbr_tri) == 48, "tri layout");
_Static_assert(sizeof(bm_pbr_material) == 48, "material layout");
_Static_assert(sizeof(bm_pbr_light) == 64, "light layout");
_Static_assert(sizeof(bm_pbr_gbuffer) == 96, "gbuffer layout");
_Static_assert(sizeof(bm_pbr_reservoir) == 32, "reservoir layout");
_Static_assert(sizeof(bm_pbr_svgf_history) == 32, "history layout");

// ---------------------------------------------------------------------------
// The interface gpu_pbr.m drives for BM_PBR_HETERO row shares
// ---------------------------------------------------------------------------

enum {
    PBR_OP_PRIMARY = 0,
    PBR_OP_DIRECT = 1,
    PBR_OP_RESTIR = 2,
    PBR_OP_PATH = 3,
    PBR_OP_SVGF = 4
};

typedef struct pbr_io {
    const bm_pbr_ray *rays;
    bm_pbr_gbuffer *gbuf_out;
    const bm_pbr_gbuffer *gbuf;
    const bm_pbr_gbuffer *pgbuf;
    const bm_pbr_reservoir *pres;
    bm_pbr_reservoir *rout;
    float *rad;
    const float *color;
    const bm_pbr_svgf_history *hin;
    bm_pbr_svgf_history *hout;
    float *out;
} pbr_io;

HIDDEN bm_status bm_pbr_fc_view(const bm_pbr_view *view, pbr_fc *fc);
HIDDEN const float *bm_pbr_ggx_table(void);
HIDDEN uint32_t bm_pbr_ggx_table_len(void);
HIDDEN uint32_t bm_pbr_restir_halo(float radius);
HIDDEN uint32_t bm_pbr_svgf_halo(uint32_t levels);
HIDDEN size_t bm_pbr_cpu_scratch_bytes(uint32_t op, const pbr_fc *fc);
HIDDEN bm_status bm_pbr_cpu_run(uint32_t op, const bm_pbr_scene *scene,
                                const pbr_fc *fc, const pbr_io *io,
                                uint32_t threads);
HIDDEN bm_status bm_pbr_scene_status(const bm_pbr_scene *s, bm_status *range_st,
                                     bm_status *value_st);
HIDDEN uint32_t bm_pbr_cpu_threads(const bm_pbr_params *params, uint64_t rows);

// ---------------------------------------------------------------------------
// Threads and per-thread scratch
// ---------------------------------------------------------------------------

static pthread_once_t g_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_pcores = 1u;

static void detect_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_PBR_MAX_THREADS) cores = BM_PBR_MAX_THREADS;
    g_pcores = cores;
}

static uint32_t resolve_threads(const bm_pbr_params *params, uint64_t items,
                                uint64_t min_items)
{
    pthread_once(&g_pcores_once, detect_pcores);
    uint32_t n = (params != NULL && params->threads > 0u) ? params->threads : g_pcores;
    uint64_t cap = min_items > 0u ? items / min_items : items;
    if (cap < 1u) cap = 1u;
    if ((uint64_t)n > cap) n = (uint32_t)cap;
    return n < 1u ? 1u : n;
}

HIDDEN uint32_t bm_pbr_cpu_threads(const bm_pbr_params *params, uint64_t rows)
{
    return resolve_threads(params, rows, 1u);
}

static void run_parts(bm_pool_part part, void *ctx, uint32_t threads)
{
    uint32_t chunks = threads;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (threads <= 1u || chunks <= 1u) {
        part(ctx, 0u, 1u);
        return;
    }
    bm_pool_run(part, ctx, threads, chunks);
}

typedef struct pbr_tls {
    uint8_t *buf;
    size_t cap;
} pbr_tls;

static pthread_key_t g_tls_key;
static pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
static int g_tls_ready;

static void pbr_tls_free(void *p)
{
    pbr_tls *t = (pbr_tls *)p;
    if (t == NULL) return;
    free(t->buf);
    free(t);
}

static void pbr_tls_init(void)
{
    if (pthread_key_create(&g_tls_key, pbr_tls_free) == 0) g_tls_ready = 1;
}

static void *scratch_get(size_t bytes)
{
    pthread_once(&g_tls_once, pbr_tls_init);
    if (!g_tls_ready) return NULL;
    pbr_tls *t = (pbr_tls *)pthread_getspecific(g_tls_key);
    if (t == NULL) {
        t = (pbr_tls *)calloc(1u, sizeof *t);
        if (t == NULL) return NULL;
        if (pthread_setspecific(g_tls_key, t) != 0) {
            free(t);
            return NULL;
        }
    }
    if (bytes == 0u) bytes = 64u;
    if (t->cap < bytes) {
        uint8_t *nb = (uint8_t *)malloc(bytes);
        if (nb == NULL) return NULL;
        free(t->buf);
        t->buf = nb;
        t->cap = bytes;
    }
    return t->buf;
}

__attribute__((destructor)) static void pbr_cpu_cleanup(void)
{
    if (!g_tls_ready) return;
    pbr_tls *t = (pbr_tls *)pthread_getspecific(g_tls_key);
    if (t != NULL) {
        pthread_setspecific(g_tls_key, NULL);
        pbr_tls_free(t);
    }
}

// ---------------------------------------------------------------------------
// GGX directional albedo table
// ---------------------------------------------------------------------------

#define TAB_SAMPLES 48

static float g_tab[TAB_A * TAB_MU + TAB_A];
static pthread_once_t g_tab_once = PTHREAD_ONCE_INIT;

static void tab_build(void)
{
    for (int j = 0; j < TAB_A; j++) {
        const float a = BM_PBR_MIN_ROUGHNESS +
                        (1.0f - BM_PBR_MIN_ROUGHNESS) * (float)j / (float)(TAB_A - 1);
        const float a2 = a * a;
        for (int i = 0; i < TAB_MU; i++) {
            float mu = (float)i / (float)(TAB_MU - 1);
            if (mu < 1e-3f) mu = 1e-3f;
            const v3 wo = v3m(sqrtf(fmaxf(0.0f, 1.0f - mu * mu)), 0.0f, mu);
            const float lo = ggx_lambda(a2, wo);
            double acc = 0.0;
            for (int s1 = 0; s1 < TAB_SAMPLES; s1++) {
                for (int s2 = 0; s2 < TAB_SAMPLES; s2++) {
                    const float u1 = ((float)s1 + 0.5f) / (float)TAB_SAMPLES;
                    const float u2 = ((float)s2 + 0.5f) / (float)TAB_SAMPLES;
                    const v3 wi = reflect_l(wo, ggx_vndf(wo, a, u1, u2));
                    if (!(wi.z > 0.0f)) continue;
                    const float li = ggx_lambda(a2, wi);
                    acc += (double)((1.0f + lo) / (1.0f + lo + li));
                }
            }
            g_tab[j * TAB_MU + i] = (float)(acc / (double)(TAB_SAMPLES * TAB_SAMPLES));
        }
        // 2 * integral of E(mu) mu over the piecewise-linear interpolant.
        double avg = 0.0;
        for (int i = 0; i + 1 < TAB_MU; i++) {
            const double m0 = (double)i / (TAB_MU - 1);
            const double m1 = (double)(i + 1) / (TAB_MU - 1);
            const double e0 = g_tab[j * TAB_MU + i];
            const double e1 = g_tab[j * TAB_MU + i + 1];
            avg += (m1 - m0) * (e0 * (2.0 * m0 + m1) + e1 * (m0 + 2.0 * m1)) / 6.0;
        }
        g_tab[TAB_A * TAB_MU + j] = (float)(2.0 * avg);
    }
}

HIDDEN const float *bm_pbr_ggx_table(void)
{
    pthread_once(&g_tab_once, tab_build);
    return g_tab;
}

HIDDEN uint32_t bm_pbr_ggx_table_len(void) { return TAB_A * TAB_MU + TAB_A; }

float bm_pbr_ggx_albedo(float cos_o, float alpha)
{
    return tab_e(bm_pbr_ggx_table(), cos_o, alpha);
}

float bm_pbr_ggx_albedo_avg(float alpha)
{
    return tab_avg(bm_pbr_ggx_table(), alpha);
}

// ---------------------------------------------------------------------------
// Checks and frame constants
// ---------------------------------------------------------------------------

static int finite3(const float *p)
{
    return isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]);
}

static int coord_ok(const float *p)
{
    return finite3(p) && fabsf(p[0]) <= BM_PBR_COORD_MAX &&
           fabsf(p[1]) <= BM_PBR_COORD_MAX && fabsf(p[2]) <= BM_PBR_COORD_MAX;
}

static bm_status cam_basis(const bm_pbr_camera *c, v3 *fwd, v3 *right, v3 *upv,
                           float *th)
{
    if (!coord_ok(c->eye) || !coord_ok(c->target) || !finite3(c->up) ||
        !isfinite(c->vfov) || !isfinite(c->aperture) || !isfinite(c->focus_dist)) {
        return BM_ERR_NONFINITE;
    }
    if (!(c->vfov > 0.0f && c->vfov < 3.0f) || !(c->aperture >= 0.0f) ||
        c->aperture > BM_PBR_COORD_MAX ||
        (c->aperture > 0.0f && !(c->focus_dist > 0.0f))) {
        return BM_ERR_NONFINITE;
    }
    const v3 f = vsub(v3ld(c->target), v3ld(c->eye));
    if (!(vdot(f, f) > 1e-20f)) return BM_ERR_NONFINITE;
    *fwd = vnorm(f);
    const v3 u = v3ld(c->up);
    if (!(vmaxabs(u) > 0.0f)) return BM_ERR_NONFINITE;
    const v3 r = vcross(*fwd, vnorm(u));
    if (!(vdot(r, r) > 1e-12f)) return BM_ERR_NONFINITE;
    *right = vnorm(r);
    *upv = vcross(*right, *fwd);
    *th = tanf(0.5f * c->vfov);
    return BM_OK;
}

static void put4(float *d, v3 v, float w)
{
    d[0] = v.x;
    d[1] = v.y;
    d[2] = v.z;
    d[3] = w;
}

HIDDEN bm_status bm_pbr_fc_view(const bm_pbr_view *view, pbr_fc *fc)
{
    memset(fc, 0, sizeof *fc);
    const float aspect = (float)view->width / (float)view->height;
    v3 fwd, right, upv;
    float th = 0.0f;
    bm_status st = cam_basis(&view->cam, &fwd, &right, &upv, &th);
    if (st != BM_OK) return st;
    put4(fc->eye, v3ld(view->cam.eye), view->cam.aperture);
    put4(fc->fwd, fwd, view->cam.focus_dist);
    put4(fc->R, vscale(right, th * aspect), 0.0f);
    put4(fc->U, vscale(upv, th), 0.0f);
    put4(fc->right, right, th);
    put4(fc->upv, upv, aspect);
    if ((view->flags & BM_PBR_VIEW_PREV) != 0u) {
        v3 pf, pr, pu;
        float pth = 0.0f;
        st = cam_basis(&view->prev, &pf, &pr, &pu, &pth);
        if (st != BM_OK) return st;
        put4(fc->peye, v3ld(view->prev.eye), 1.0f);
        put4(fc->pfwd, pf, 0.0f);
        put4(fc->pright, pr, pth);
        put4(fc->pupv, pu, aspect);
    }
    fc->w = view->width;
    fc->h = view->height;
    fc->frame = view->frame;
    fc->flags = view->flags;
    fc->seed_lo = (uint32_t)view->seed;
    fc->seed_hi = (uint32_t)(view->seed >> 32);
    fc->row0 = 0u;
    fc->row1 = view->height;
    fc->lo = 0u;
    fc->hi = view->height;
    fc->stp = 1u;
    return BM_OK;
}

static bm_status view_range(const bm_pbr_view *v)
{
    if (v->width == 0u || v->height == 0u || v->width > BM_PBR_MAX_DIM ||
        v->height > BM_PBR_MAX_DIM ||
        (uint64_t)v->width * v->height > BM_PBR_MAX_PIXELS ||
        (v->flags & ~(BM_PBR_VIEW_PREV | BM_PBR_VIEW_JITTER)) != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_pbr_params_check(const bm_pbr_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_PBR_MAX_THREADS || params->flags != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_pbr_material_check(const bm_pbr_material *m)
{
    if (m == NULL) return BM_ERR_ARG;
    if (m->type > BM_PBR_MIRROR || (m->flags & ~BM_PBR_MAT_MULTISCATTER) != 0u) {
        return BM_ERR_RANGE;
    }
    if (!finite3(m->albedo) || !finite3(m->emission) || !isfinite(m->roughness) ||
        !isfinite(m->metallic) || !isfinite(m->ior)) {
        return BM_ERR_NONFINITE;
    }
    for (int i = 0; i < 3; i++) {
        if (!(m->albedo[i] >= 0.0f && m->albedo[i] <= 1.0f) ||
            !(m->emission[i] >= 0.0f && m->emission[i] <= BM_PBR_COORD_MAX)) {
            return BM_ERR_NONFINITE;
        }
    }
    if (!(m->metallic >= 0.0f && m->metallic <= 1.0f) ||
        !(m->ior >= 1.0f && m->ior <= 3.0f)) {
        return BM_ERR_NONFINITE;
    }
    if (m->type == BM_PBR_GGX &&
        !(m->roughness >= BM_PBR_MIN_ROUGHNESS && m->roughness <= 1.0f)) {
        return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

bm_status bm_pbr_view_check(const bm_pbr_view *v)
{
    if (v == NULL) return BM_ERR_ARG;
    bm_status st = view_range(v);
    if (st != BM_OK) return st;
    pbr_fc fc;
    return bm_pbr_fc_view(v, &fc);
}

bm_pbr_restir_cfg bm_pbr_restir_cfg_default(void)
{
    bm_pbr_restir_cfg c;
    c.candidates = BM_PBR_MAX_CANDIDATES;
    c.n_spatial = 3u;
    c.radius = 16.0f;
    c.history_cap = 20u;
    c.flags = BM_PBR_RESTIR_TEMPORAL;
    return c;
}

bm_pbr_svgf_cfg bm_pbr_svgf_cfg_default(void)
{
    bm_pbr_svgf_cfg c;
    c.alpha_color = 0.2f;
    c.alpha_moments = 0.2f;
    c.sigma_l = 4.0f;
    c.sigma_z = 1.0f;
    c.levels = 5u;
    return c;
}

bm_status bm_pbr_restir_cfg_check(const bm_pbr_restir_cfg *c)
{
    if (c == NULL) return BM_ERR_ARG;
    if (c->candidates == 0u || c->candidates > BM_PBR_MAX_CANDIDATES ||
        c->n_spatial > BM_PBR_MAX_SPATIAL || !isfinite(c->radius) ||
        !(c->radius >= 1.0f && c->radius <= BM_PBR_MAX_RADIUS) ||
        c->history_cap == 0u || c->history_cap > 64u ||
        (c->flags & ~BM_PBR_RESTIR_TEMPORAL) != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_pbr_svgf_cfg_check(const bm_pbr_svgf_cfg *c)
{
    if (c == NULL) return BM_ERR_ARG;
    if (!isfinite(c->alpha_color) || !isfinite(c->alpha_moments) ||
        !isfinite(c->sigma_l) || !isfinite(c->sigma_z) ||
        !(c->alpha_color > 0.0f && c->alpha_color <= 1.0f) ||
        !(c->alpha_moments > 0.0f && c->alpha_moments <= 1.0f) ||
        !(c->sigma_l > 0.0f && c->sigma_l <= 1.0e6f) ||
        !(c->sigma_z > 0.0f && c->sigma_z <= 1.0e6f) || c->levels == 0u ||
        c->levels > 5u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

HIDDEN uint32_t bm_pbr_restir_halo(float radius)
{
    return (uint32_t)ceilf(radius) + 1u;
}

HIDDEN uint32_t bm_pbr_svgf_halo(uint32_t levels)
{
    if (levels == 0u) return 1u;
    if (levels > 5u) levels = 5u;
    return 2u * ((1u << levels) - 1u) + 1u;
}

// Scene validation split by priority: *range_st gets BM_ERR_RANGE for counts
// or material enumerations, *value_st BM_ERR_NONFINITE for values. Returns
// BM_ERR_ARG for missing pointers.
HIDDEN bm_status bm_pbr_scene_status(const bm_pbr_scene *s, bm_status *range_st,
                                     bm_status *value_st)
{
    *range_st = BM_OK;
    *value_st = BM_OK;
    if (s == NULL || s->nodes == NULL || s->tris == NULL || s->mats == NULL ||
        (s->n_light > 0u && s->lights == NULL)) {
        return BM_ERR_ARG;
    }
    const uint32_t max_nodes = s->n_tri > 1u ? s->n_tri - 1u : 1u;
    if (s->n_tri == 0u || s->n_tri > BM_PBR_MAX_TRIS || s->n_nodes == 0u ||
        s->n_nodes > max_nodes || s->n_mat == 0u ||
        s->n_mat > BM_PBR_MAX_MATERIALS || s->n_light > BM_PBR_MAX_LIGHTS) {
        *range_st = BM_ERR_RANGE;
        return BM_OK;
    }
    for (uint32_t i = 0u; i < s->n_mat; i++) {
        const bm_status st = bm_pbr_material_check(&s->mats[i]);
        if (st == BM_ERR_RANGE) {
            *range_st = BM_ERR_RANGE;
            return BM_OK;
        }
        if (st != BM_OK) *value_st = BM_ERR_NONFINITE;
    }
    if (!finite3(s->env) || !isfinite(s->light_power) ||
        !(s->env[0] >= 0.0f && s->env[1] >= 0.0f && s->env[2] >= 0.0f) ||
        !(s->light_power >= 0.0f) ||
        (s->n_light > 0u && !(s->light_power > 0.0f))) {
        *value_st = BM_ERR_NONFINITE;
    }
    return BM_OK;
}

static void scene_fill(const bm_pbr_scene *s, pscene *ps)
{
    ps->nodes = s->nodes;
    ps->tris = s->tris;
    ps->mats = s->mats;
    ps->lights = s->lights;
    ps->tab = bm_pbr_ggx_table();
    ps->n_tri = s->n_tri;
    ps->n_nodes = s->n_nodes;
    ps->n_mat = s->n_mat;
    ps->n_light = s->n_light;
    ps->light_power = s->light_power;
    ps->env = v3ld(s->env);
}

static void fc_scene(pbr_fc *fc, const bm_pbr_scene *s)
{
    fc->n_tri = s->n_tri;
    fc->n_nodes = s->n_nodes;
    fc->n_mat = s->n_mat;
    fc->n_light = s->n_light;
    put4(fc->env, v3ld(s->env), s->light_power);
}

static int overlaps(const void *a, size_t an, const void *b, size_t bn)
{
    if (a == NULL || b == NULL || an == 0u || bn == 0u) return 0;
    const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    return pa < pb + bn && pb < pa + an;
}

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

void bm_pbr_philox4x32(const uint32_t ctr[4], const uint32_t key[2],
                       uint32_t out[4])
{
    philox10(ctr[0], ctr[1], ctr[2], ctr[3], key[0], key[1], out);
}

void bm_pbr_pack_tri(const float t[9], uint32_t id, uint32_t mat,
                     bm_pbr_tri *o)
{
    o->v0[0] = t[0];
    o->v0[1] = t[1];
    o->v0[2] = t[2];
    o->e1[0] = t[3] - t[0];
    o->e1[1] = t[4] - t[1];
    o->e1[2] = t[5] - t[2];
    o->e2[0] = t[6] - t[0];
    o->e2[1] = t[7] - t[1];
    o->e2[2] = t[8] - t[2];
    o->id = id;
    o->mat = mat;
    o->pad = 0u;
}

int bm_pbr_intersect(const bm_pbr_tri *tri, const float org[3],
                     const float dir[3], float tmin, float tmax, float *t,
                     float *u, float *v)
{
    if (tri == NULL || org == NULL || dir == NULL || t == NULL || u == NULL ||
        v == NULL) {
        return 0;
    }
    return isect(tri, v3ld(org), v3ld(dir), tmin, tmax, t, u, v);
}

bm_status bm_pbr_camera_ray(const bm_pbr_view *view, uint32_t x, uint32_t y,
                            float org[3], float dir[3])
{
    if (view == NULL || org == NULL || dir == NULL) return BM_ERR_ARG;
    bm_status st = view_range(view);
    if (st != BM_OK) return st;
    if (x >= view->width || y >= view->height) return BM_ERR_RANGE;
    pbr_fc fc;
    st = bm_pbr_fc_view(view, &fc);
    if (st != BM_OK) return st;
    v3 o, d;
    float tmin, tmax;
    prim_ray(&fc, NULL, x, y, &o, &d, &tmin, &tmax);
    org[0] = o.x;
    org[1] = o.y;
    org[2] = o.z;
    dir[0] = d.x;
    dir[1] = d.y;
    dir[2] = d.z;
    return BM_OK;
}

bm_status bm_pbr_lights_build(uint32_t n_tri, const float *tri,
                              const uint32_t *tri_mat, uint32_t n_mat,
                              const bm_pbr_material *mats, bm_pbr_light *out,
                              uint32_t cap, uint32_t *n_light, float *power)
{
    if (tri == NULL || mats == NULL || n_light == NULL || power == NULL) {
        return BM_ERR_ARG;
    }
    if (n_tri == 0u || n_tri > BM_PBR_MAX_TRIS || n_mat == 0u ||
        n_mat > BM_PBR_MAX_MATERIALS) {
        return BM_ERR_RANGE;
    }
    if (out != NULL && cap > 0u) {
        const size_t ob = (size_t)cap * sizeof *out;
        if (overlaps(out, ob, tri, (size_t)n_tri * 9u * sizeof(float)) ||
            overlaps(out, ob, tri_mat,
                     tri_mat != NULL ? (size_t)n_tri * sizeof *tri_mat : 0u) ||
            overlaps(out, ob, mats, (size_t)n_mat * sizeof *mats)) {
            return BM_ERR_ARG;
        }
    }
    for (uint32_t i = 0u; i < n_mat; i++) {
        if (bm_pbr_material_check(&mats[i]) == BM_ERR_RANGE) return BM_ERR_RANGE;
    }
    uint32_t cnt = 0u;
    double total = 0.0;
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        if (pass == 1u) {
            if (out == NULL) break;
            if (cnt > cap) return BM_ERR_RANGE;
            if (!isfinite((float)total)) return BM_ERR_NONFINITE;
        }
        uint32_t k = 0u;
        for (uint32_t i = 0u; i < n_tri; i++) {
            const float *t = tri + (size_t)i * 9u;
            if (!coord_ok(t) || !coord_ok(t + 3) || !coord_ok(t + 6)) {
                return BM_ERR_NONFINITE;
            }
            uint32_t mi = tri_mat != NULL ? tri_mat[i] : 0u;
            if (mi >= n_mat) mi = n_mat - 1u;
            if (bm_pbr_material_check(&mats[mi]) != BM_OK) return BM_ERR_NONFINITE;
            const float lu = lum(v3ld(mats[mi].emission));
            if (!(lu > 0.0f)) continue;
            bm_pbr_tri pt;
            bm_pbr_pack_tri(t, i, mi, &pt);
            const float ar = 0.5f * vlen(vcross(v3ld(pt.e1), v3ld(pt.e2)));
            if (!(ar > 0.0f)) continue;
            if (pass == 0u) {
                total += (double)lu * (double)ar;
                cnt++;
                if (cnt > BM_PBR_MAX_LIGHTS) return BM_ERR_RANGE;
                continue;
            }
            bm_pbr_light *l = &out[k++];
            memcpy(l->v0, pt.v0, sizeof l->v0);
            memcpy(l->e1, pt.e1, sizeof l->e1);
            memcpy(l->e2, pt.e2, sizeof l->e2);
            memcpy(l->le, mats[mi].emission, sizeof l->le);
            l->area = ar;
            l->prob = (float)((double)lu * (double)ar / total);
            l->q = 1.0f;
            l->alias = k - 1u;
        }
    }
    const float tot_f = (float)total;
    if (!isfinite(tot_f)) return BM_ERR_NONFINITE;
    *n_light = cnt;
    *power = tot_f;
    if (out == NULL || cnt == 0u) return BM_OK;
    double *s = (double *)malloc((size_t)cnt * sizeof(double));
    uint32_t *small = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
    uint32_t *large = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
    if (s == NULL || small == NULL || large == NULL) {
        free(s);
        free(small);
        free(large);
        return BM_ERR_MEMORY;
    }
    uint32_t ns = 0u, nl = 0u;
    for (uint32_t i = 0u; i < cnt; i++) {
        const v3 e1 = v3ld(out[i].e1), e2 = v3ld(out[i].e2);
        const double w = (double)lum(v3ld(out[i].le)) *
                         (double)(0.5f * vlen(vcross(e1, e2)));
        s[i] = w / total * (double)cnt;
        if (s[i] < 1.0) {
            small[ns++] = i;
        } else {
            large[nl++] = i;
        }
    }
    while (ns > 0u && nl > 0u) {
        const uint32_t l = small[--ns];
        const uint32_t g = large[nl - 1u];
        out[l].q = (float)s[l];
        out[l].alias = g;
        s[g] = (s[g] + s[l]) - 1.0;
        if (s[g] < 1.0) {
            nl--;
            small[ns++] = g;
        }
    }
    free(s);
    free(small);
    free(large);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// BVH2 build: 16-bin SAH, parallel top levels, then subtree tasks
// ---------------------------------------------------------------------------

#define SAH_BINS 16
#define PAR_CUT 32768u
#define DEPTH_FORCE_MEDIAN 40u

typedef struct bbox {
    float lo[3];
    float hi[3];
} bbox;

static inline void box_empty(bbox *b)
{
    b->lo[0] = b->lo[1] = b->lo[2] = 3.0e38f;
    b->hi[0] = b->hi[1] = b->hi[2] = -3.0e38f;
}

static inline void box_grow(bbox *b, const bbox *o)
{
    for (int k = 0; k < 3; k++) {
        b->lo[k] = fminf(b->lo[k], o->lo[k]);
        b->hi[k] = fmaxf(b->hi[k], o->hi[k]);
    }
}

static inline float box_area(const bbox *b)
{
    const float dx = b->hi[0] - b->lo[0];
    const float dy = b->hi[1] - b->lo[1];
    const float dz = b->hi[2] - b->lo[2];
    if (!(dx >= 0.0f)) return 0.0f;
    return fmaf(dx, dy, fmaf(dy, dz, dz * dx));
}

typedef struct bin_acc {
    bbox b[3][SAH_BINS];
    uint32_t n[3][SAH_BINS];
} bin_acc;

typedef struct bctx {
    const float *tri;
    const uint32_t *tri_mat;
    uint32_t n_tri;
    bbox *tbox;
    float *cen;
    uint32_t *idx;
    uint32_t *tmp;
    bm_pbr_bvh_node *nodes;
    uint32_t threads;
    uint32_t chunks;
    float pad_ext;
} bctx;

typedef struct sub_task {
    uint32_t parent;
    uint32_t side;
    uint32_t t0, t1;
    uint32_t depth;
    uint32_t base, used;
} sub_task;

static void bctx_run(bctx *b, bm_pool_part fn, void *ctx)
{
    if (b->chunks <= 1u) {
        fn(ctx, 0u, 1u);
    } else {
        bm_pool_run(fn, ctx, b->threads, b->chunks);
    }
}

typedef struct prep_job {
    bctx *b;
    _Atomic uint32_t bad;
    float lo[3][BM_POOL_MAX_CHUNKS];
    float hi[3][BM_POOL_MAX_CHUNKS];
} prep_job;

static void prep_part(void *vctx, uint32_t c, uint32_t chunks)
{
    prep_job *pj = (prep_job *)vctx;
    bctx *b = pj->b;
    const uint64_t i0 = (uint64_t)b->n_tri * c / chunks;
    const uint64_t i1 = (uint64_t)b->n_tri * (c + 1u) / chunks;
    float lo[3] = {3.0e38f, 3.0e38f, 3.0e38f};
    float hi[3] = {-3.0e38f, -3.0e38f, -3.0e38f};
    uint32_t bad = 0u;
    for (uint64_t i = i0; i < i1; i++) {
        const float *t = b->tri + i * 9u;
        b->idx[i] = (uint32_t)i;
        if (!coord_ok(t) || !coord_ok(t + 3) || !coord_ok(t + 6)) {
            bad = 1u;
            continue;
        }
        for (int k = 0; k < 3; k++) {
            const float mn = fminf(t[k], fminf(t[3 + k], t[6 + k]));
            const float mx = fmaxf(t[k], fmaxf(t[3 + k], t[6 + k]));
            b->tbox[i].lo[k] = mn;
            b->tbox[i].hi[k] = mx;
            b->cen[i * 3u + (uint64_t)k] = 0.5f * (mn + mx);
            lo[k] = fminf(lo[k], mn);
            hi[k] = fmaxf(hi[k], mx);
        }
    }
    for (int k = 0; k < 3; k++) {
        pj->lo[k][c] = lo[k];
        pj->hi[k][c] = hi[k];
    }
    if (bad) atomic_store_explicit(&pj->bad, 1u, memory_order_relaxed);
}

// Pads every triangle box outward by 2^-21 of (|coordinate| + scene extent),
// so the slab test's rounding never loses a box that holds a hit.
static void pad_part(void *vctx, uint32_t c, uint32_t chunks)
{
    bctx *b = (bctx *)vctx;
    const uint64_t i0 = (uint64_t)b->n_tri * c / chunks;
    const uint64_t i1 = (uint64_t)b->n_tri * (c + 1u) / chunks;
    for (uint64_t i = i0; i < i1; i++) {
        for (int k = 0; k < 3; k++) {
            const float l = b->tbox[i].lo[k], h = b->tbox[i].hi[k];
            b->tbox[i].lo[k] = l - (fabsf(l) + b->pad_ext) * 0x1p-21f;
            b->tbox[i].hi[k] = h + (fabsf(h) + b->pad_ext) * 0x1p-21f;
        }
    }
}

static inline int bin_of(float c, float cmin, float k)
{
    const float v = (c - cmin) * k;
    if (!(v >= 0.0f)) return 0;
    if (v >= (float)(SAH_BINS - 1)) return SAH_BINS - 1;
    return (int)v;
}

static void bins_clear(bin_acc *a)
{
    for (int ax = 0; ax < 3; ax++) {
        for (int i = 0; i < SAH_BINS; i++) {
            box_empty(&a->b[ax][i]);
            a->n[ax][i] = 0u;
        }
    }
}

static void bins_fill(const bctx *b, uint32_t t0, uint32_t t1,
                      const float *cmin, const float *k, bin_acc *a)
{
    for (uint32_t i = t0; i < t1; i++) {
        const uint32_t ti = b->idx[i];
        for (int ax = 0; ax < 3; ax++) {
            if (k[ax] <= 0.0f) continue;
            const int bi = bin_of(b->cen[(size_t)ti * 3u + (size_t)ax], cmin[ax], k[ax]);
            box_grow(&a->b[ax][bi], &b->tbox[ti]);
            a->n[ax][bi]++;
        }
    }
}

typedef struct split {
    int axis;
    int bin;
    bbox lb, rb;
} split;

static void range_bounds(const bctx *b, uint32_t t0, uint32_t t1, bbox *box,
                         float *cmin, float *cmax)
{
    box_empty(box);
    for (int k = 0; k < 3; k++) {
        cmin[k] = 3.0e38f;
        cmax[k] = -3.0e38f;
    }
    for (uint32_t i = t0; i < t1; i++) {
        const uint32_t ti = b->idx[i];
        box_grow(box, &b->tbox[ti]);
        for (int k = 0; k < 3; k++) {
            const float c = b->cen[(size_t)ti * 3u + (size_t)k];
            cmin[k] = fminf(cmin[k], c);
            cmax[k] = fmaxf(cmax[k], c);
        }
    }
}

static void bin_scale(const float *cmin, const float *cmax, float *k)
{
    for (int ax = 0; ax < 3; ax++) {
        const float ext = cmax[ax] - cmin[ax];
        k[ax] = ext > 1e-30f ? (float)SAH_BINS / ext : 0.0f;
    }
}

static int choose_split(const bin_acc *a, const float *k, split *sp)
{
    float best = INFINITY;
    sp->axis = -1;
    for (int ax = 0; ax < 3; ax++) {
        if (k[ax] <= 0.0f) continue;
        bbox racc[SAH_BINS];
        uint32_t rn[SAH_BINS];
        bbox acc;
        box_empty(&acc);
        uint32_t n = 0u;
        for (int i = SAH_BINS - 1; i >= 1; i--) {
            box_grow(&acc, &a->b[ax][i]);
            n += a->n[ax][i];
            racc[i] = acc;
            rn[i] = n;
        }
        box_empty(&acc);
        n = 0u;
        for (int i = 1; i < SAH_BINS; i++) {
            box_grow(&acc, &a->b[ax][i - 1]);
            n += a->n[ax][i - 1];
            if (n == 0u || rn[i] == 0u) continue;
            const float c = fmaf(box_area(&acc), (float)n,
                                 box_area(&racc[i]) * (float)rn[i]);
            if (c < best) {
                best = c;
                sp->axis = ax;
                sp->bin = i;
                sp->lb = acc;
                sp->rb = racc[i];
            }
        }
    }
    return sp->axis >= 0;
}

static inline int goes_left(const bctx *b, uint32_t ti, const split *sp,
                            const float *cmin, const float *k)
{
    return bin_of(b->cen[(size_t)ti * 3u + (size_t)sp->axis], cmin[sp->axis],
                  k[sp->axis]) < sp->bin;
}

static uint32_t partition_seq(bctx *b, uint32_t t0, uint32_t t1,
                              const split *sp, const float *cmin,
                              const float *k)
{
    uint32_t i = t0, j = t1;
    while (i < j) {
        if (goes_left(b, b->idx[i], sp, cmin, k)) {
            i++;
        } else {
            j--;
            const uint32_t t = b->idx[i];
            b->idx[i] = b->idx[j];
            b->idx[j] = t;
        }
    }
    return i;
}

static void bounds_of(const bctx *b, uint32_t t0, uint32_t t1, bbox *box)
{
    box_empty(box);
    for (uint32_t i = t0; i < t1; i++) box_grow(box, &b->tbox[b->idx[i]]);
}

static inline void set_child(bm_pbr_bvh_node *nd, uint32_t side,
                             const bbox *bx, uint32_t ref, uint32_t count)
{
    float *mn = side == 0u ? nd->lmin : nd->rmin;
    float *mx = side == 0u ? nd->lmax : nd->rmax;
    memcpy(mn, bx->lo, sizeof bx->lo);
    memcpy(mx, bx->hi, sizeof bx->hi);
    if (side == 0u) {
        nd->left = ref;
        nd->lcount = count;
    } else {
        nd->right = ref;
        nd->rcount = count;
    }
}

// Builds the subtree of node over [t0, t1) (more than BM_PBR_LEAF_MAX
// triangles) on one thread; *next hands out node indices.
static void build_seq(bctx *b, uint32_t node, uint32_t t0, uint32_t t1,
                      uint32_t depth, uint32_t *next)
{
    for (;;) {
        bbox box;
        float cmin[3], cmax[3], k[3];
        uint32_t mid = t0;
        split sp;
        int ok = 0;
        if (depth < DEPTH_FORCE_MEDIAN) {
            range_bounds(b, t0, t1, &box, cmin, cmax);
            bin_scale(cmin, cmax, k);
            bin_acc acc;
            bins_clear(&acc);
            bins_fill(b, t0, t1, cmin, k, &acc);
            ok = choose_split(&acc, k, &sp);
            if (ok) mid = partition_seq(b, t0, t1, &sp, cmin, k);
        }
        if (!ok || mid == t0 || mid == t1) {
            mid = t0 + (t1 - t0) / 2u;
            bounds_of(b, t0, mid, &sp.lb);
            bounds_of(b, mid, t1, &sp.rb);
        }
        bm_pbr_bvh_node *nd = &b->nodes[node];
        const uint32_t nl = mid - t0, nr = t1 - mid;
        uint32_t ln = BM_PBR_INVALID, rn = BM_PBR_INVALID;
        if (nl <= BM_PBR_LEAF_MAX) {
            set_child(nd, 0u, &sp.lb, t0, nl);
        } else {
            ln = (*next)++;
            set_child(nd, 0u, &sp.lb, ln, 0u);
        }
        if (nr <= BM_PBR_LEAF_MAX) {
            set_child(nd, 1u, &sp.rb, mid, nr);
        } else {
            rn = (*next)++;
            set_child(nd, 1u, &sp.rb, rn, 0u);
        }
        if (ln != BM_PBR_INVALID && rn != BM_PBR_INVALID) {
            build_seq(b, ln, t0, mid, depth + 1u, next);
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

typedef struct pbin_job {
    bctx *b;
    uint32_t t0, t1;
    float cmin[3], k[3];
    bin_acc *acc;
} pbin_job;

static void pbin_part(void *vctx, uint32_t c, uint32_t chunks)
{
    pbin_job *j = (pbin_job *)vctx;
    const uint32_t n = j->t1 - j->t0;
    const uint32_t a = j->t0 + (uint32_t)((uint64_t)n * c / chunks);
    const uint32_t e = j->t0 + (uint32_t)((uint64_t)n * (c + 1u) / chunks);
    bins_clear(&j->acc[c]);
    bins_fill(j->b, a, e, j->cmin, j->k, &j->acc[c]);
}

typedef struct prange_job {
    bctx *b;
    uint32_t t0, t1;
    float cmin[3][BM_POOL_MAX_CHUNKS];
    float cmax[3][BM_POOL_MAX_CHUNKS];
} prange_job;

static void prange_part(void *vctx, uint32_t c, uint32_t chunks)
{
    prange_job *j = (prange_job *)vctx;
    const uint32_t n = j->t1 - j->t0;
    const uint32_t a = j->t0 + (uint32_t)((uint64_t)n * c / chunks);
    const uint32_t e = j->t0 + (uint32_t)((uint64_t)n * (c + 1u) / chunks);
    bbox box;
    float mn[3], mx[3];
    range_bounds(j->b, a, e, &box, mn, mx);
    for (int k = 0; k < 3; k++) {
        j->cmin[k][c] = mn[k];
        j->cmax[k][c] = mx[k];
    }
}

typedef struct ppart_job {
    bctx *b;
    uint32_t t0, t1;
    split sp;
    float cmin[3], k[3];
    uint32_t lcnt[BM_POOL_MAX_CHUNKS];
    uint32_t loff[BM_POOL_MAX_CHUNKS];
    uint32_t roff[BM_POOL_MAX_CHUNKS];
    int pass;
} ppart_job;

static void ppart_part(void *vctx, uint32_t c, uint32_t chunks)
{
    ppart_job *j = (ppart_job *)vctx;
    const uint32_t n = j->t1 - j->t0;
    const uint32_t a = j->t0 + (uint32_t)((uint64_t)n * c / chunks);
    const uint32_t e = j->t0 + (uint32_t)((uint64_t)n * (c + 1u) / chunks);
    bctx *b = j->b;
    if (j->pass == 0) {
        uint32_t l = 0u;
        for (uint32_t i = a; i < e; i++) {
            l += (uint32_t)goes_left(b, b->idx[i], &j->sp, j->cmin, j->k);
        }
        j->lcnt[c] = l;
    } else if (j->pass == 1) {
        uint32_t lo = j->loff[c], ro = j->roff[c];
        for (uint32_t i = a; i < e; i++) {
            const uint32_t ti = b->idx[i];
            if (goes_left(b, ti, &j->sp, j->cmin, j->k)) {
                b->tmp[lo++] = ti;
            } else {
                b->tmp[ro++] = ti;
            }
        }
    } else {
        memcpy(b->idx + a, b->tmp + a, (size_t)(e - a) * sizeof(uint32_t));
    }
}

typedef struct top_state {
    bctx *b;
    sub_task *tasks;
    uint32_t n_tasks;
    uint32_t cap_tasks;
    uint32_t next_node;
    bin_acc *acc;
    prange_job *rj;
    ppart_job *pp;
} top_state;

// Splits [t0, t1) with every thread binning and partitioning; returns the
// first index of the right side, or t0 when no SAH split applies.
static uint32_t top_split(top_state *ts, uint32_t t0, uint32_t t1,
                          uint32_t depth, split *sp)
{
    bctx *b = ts->b;
    const uint32_t chunks = b->chunks;
    float cmin[3], cmax[3], k[3];
    if (depth >= DEPTH_FORCE_MEDIAN) return t0;
    prange_job *rj = ts->rj;
    rj->b = b;
    rj->t0 = t0;
    rj->t1 = t1;
    bctx_run(b, prange_part, rj);
    for (int q = 0; q < 3; q++) {
        cmin[q] = 3.0e38f;
        cmax[q] = -3.0e38f;
        for (uint32_t c = 0u; c < chunks; c++) {
            cmin[q] = fminf(cmin[q], rj->cmin[q][c]);
            cmax[q] = fmaxf(cmax[q], rj->cmax[q][c]);
        }
    }
    bin_scale(cmin, cmax, k);
    pbin_job pj;
    pj.b = b;
    pj.t0 = t0;
    pj.t1 = t1;
    memcpy(pj.cmin, cmin, sizeof cmin);
    memcpy(pj.k, k, sizeof k);
    pj.acc = ts->acc;
    bctx_run(b, pbin_part, &pj);
    bin_acc *tot = &ts->acc[chunks];
    bins_clear(tot);
    for (uint32_t c = 0u; c < chunks; c++) {
        for (int ax = 0; ax < 3; ax++) {
            for (int i = 0; i < SAH_BINS; i++) {
                box_grow(&tot->b[ax][i], &ts->acc[c].b[ax][i]);
                tot->n[ax][i] += ts->acc[c].n[ax][i];
            }
        }
    }
    if (!choose_split(tot, k, sp)) return t0;
    ppart_job *pp = ts->pp;
    pp->b = b;
    pp->t0 = t0;
    pp->t1 = t1;
    pp->sp = *sp;
    memcpy(pp->cmin, cmin, sizeof cmin);
    memcpy(pp->k, k, sizeof k);
    pp->pass = 0;
    bctx_run(b, ppart_part, pp);
    uint32_t left = 0u;
    for (uint32_t c = 0u; c < chunks; c++) left += pp->lcnt[c];
    uint32_t lo = t0, ro = t0 + left;
    for (uint32_t c = 0u; c < chunks; c++) {
        const uint32_t n = t1 - t0;
        const uint32_t a = t0 + (uint32_t)((uint64_t)n * c / chunks);
        const uint32_t e = t0 + (uint32_t)((uint64_t)n * (c + 1u) / chunks);
        pp->loff[c] = lo;
        lo += pp->lcnt[c];
        pp->roff[c] = ro;
        ro += (e - a) - pp->lcnt[c];
    }
    pp->pass = 1;
    bctx_run(b, ppart_part, pp);
    pp->pass = 2;
    bctx_run(b, ppart_part, pp);
    return t0 + left;
}

static int push_task(top_state *ts, uint32_t parent, uint32_t side,
                     uint32_t t0, uint32_t t1, uint32_t depth)
{
    if (ts->n_tasks == ts->cap_tasks) {
        const uint32_t nc = ts->cap_tasks ? ts->cap_tasks * 2u : 256u;
        sub_task *nt = (sub_task *)realloc(ts->tasks, (size_t)nc * sizeof *nt);
        if (nt == NULL) return 0;
        ts->tasks = nt;
        ts->cap_tasks = nc;
    }
    sub_task *t = &ts->tasks[ts->n_tasks++];
    t->parent = parent;
    t->side = side;
    t->t0 = t0;
    t->t1 = t1;
    t->depth = depth;
    t->base = 0u;
    t->used = 0u;
    return 1;
}

static int build_top(top_state *ts, uint32_t node, uint32_t t0, uint32_t t1,
                     uint32_t depth)
{
    bctx *b = ts->b;
    split sp;
    uint32_t mid = top_split(ts, t0, t1, depth, &sp);
    if (mid == t0 || mid == t1) {
        mid = t0 + (t1 - t0) / 2u;
        bounds_of(b, t0, mid, &sp.lb);
        bounds_of(b, mid, t1, &sp.rb);
    }
    for (uint32_t side = 0u; side < 2u; side++) {
        const uint32_t a = side == 0u ? t0 : mid;
        const uint32_t e = side == 0u ? mid : t1;
        const bbox *bx = side == 0u ? &sp.lb : &sp.rb;
        bm_pbr_bvh_node *nd = &b->nodes[node];
        if (e - a <= BM_PBR_LEAF_MAX) {
            set_child(nd, side, bx, a, e - a);
        } else if (e - a > PAR_CUT && depth + 1u < DEPTH_FORCE_MEDIAN) {
            const uint32_t c = ts->next_node++;
            set_child(nd, side, bx, c, 0u);
            if (!build_top(ts, c, a, e, depth + 1u)) return 0;
        } else {
            set_child(nd, side, bx, BM_PBR_INVALID, 0u);
            if (!push_task(ts, node, side, a, e, depth + 1u)) return 0;
        }
    }
    return 1;
}

typedef struct task_job {
    bctx *b;
    sub_task *tasks;
    uint32_t n_tasks;
    _Atomic uint32_t next;
} task_job;

static void task_part(void *vctx, uint32_t c, uint32_t chunks)
{
    (void)c;
    (void)chunks;
    task_job *j = (task_job *)vctx;
    for (;;) {
        const uint32_t i = atomic_fetch_add_explicit(&j->next, 1u, memory_order_relaxed);
        if (i >= j->n_tasks) return;
        sub_task *t = &j->tasks[i];
        uint32_t next = t->base + 1u;
        build_seq(j->b, t->base, t->t0, t->t1, t->depth, &next);
        t->used = next - t->base;
    }
}

static int task_cmp_size(const void *a, const void *b)
{
    const sub_task *x = (const sub_task *)a, *y = (const sub_task *)b;
    const uint32_t nx = x->t1 - x->t0, ny = y->t1 - y->t0;
    if (nx != ny) return nx > ny ? -1 : 1;
    return x->t0 < y->t0 ? -1 : (x->t0 > y->t0 ? 1 : 0);
}

static int task_cmp_base(const void *a, const void *b)
{
    const sub_task *x = (const sub_task *)a, *y = (const sub_task *)b;
    return x->base < y->base ? -1 : (x->base > y->base ? 1 : 0);
}

static int task_cmp_t0(const void *a, const void *b)
{
    const sub_task *x = (const sub_task *)a, *y = (const sub_task *)b;
    return x->t0 < y->t0 ? -1 : (x->t0 > y->t0 ? 1 : 0);
}

typedef struct pack_job {
    const bctx *b;
    bm_pbr_tri *tris;
    uint32_t *perm;
} pack_job;

static void pack_part(void *vctx, uint32_t c, uint32_t chunks)
{
    pack_job *j = (pack_job *)vctx;
    const bctx *b = j->b;
    const uint64_t i0 = (uint64_t)b->n_tri * c / chunks;
    const uint64_t i1 = (uint64_t)b->n_tri * (c + 1u) / chunks;
    for (uint64_t i = i0; i < i1; i++) {
        const uint32_t ti = b->idx[i];
        const uint32_t m = b->tri_mat != NULL ? b->tri_mat[ti] : 0u;
        bm_pbr_pack_tri(b->tri + (size_t)ti * 9u, ti, m, &j->tris[i]);
        j->perm[i] = ti;
    }
}

static bm_status build_parallel(bctx *b, uint32_t *count)
{
    top_state ts;
    memset(&ts, 0, sizeof ts);
    ts.b = b;
    ts.next_node = 1u;
    ts.acc = (bin_acc *)malloc((size_t)(BM_POOL_MAX_CHUNKS + 1u) * sizeof(bin_acc));
    ts.rj = (prange_job *)malloc(sizeof *ts.rj);
    ts.pp = (ppart_job *)malloc(sizeof *ts.pp);
    bm_status st = BM_OK;
    if (ts.acc == NULL || ts.rj == NULL || ts.pp == NULL ||
        !build_top(&ts, 0u, 0u, b->n_tri, 0u)) {
        st = BM_ERR_MEMORY;
    }
    free(ts.acc);
    free(ts.rj);
    free(ts.pp);
    if (st != BM_OK) {
        free(ts.tasks);
        return st;
    }
    // Each subtree of n triangles has at most n - 1 nodes: reserve that
    // range in leaf order, build every subtree on its own thread, then
    // close the gaps.
    qsort(ts.tasks, ts.n_tasks, sizeof *ts.tasks, task_cmp_t0);
    uint32_t base = ts.next_node;
    for (uint32_t i = 0u; i < ts.n_tasks; i++) {
        ts.tasks[i].base = base;
        base += ts.tasks[i].t1 - ts.tasks[i].t0 - 1u;
    }
    qsort(ts.tasks, ts.n_tasks, sizeof *ts.tasks, task_cmp_size);
    task_job tj;
    tj.b = b;
    tj.tasks = ts.tasks;
    tj.n_tasks = ts.n_tasks;
    atomic_store_explicit(&tj.next, 0u, memory_order_relaxed);
    bctx_run(b, task_part, &tj);
    qsort(ts.tasks, ts.n_tasks, sizeof *ts.tasks, task_cmp_base);
    uint32_t dst = ts.next_node;
    for (uint32_t i = 0u; i < ts.n_tasks; i++) {
        sub_task *t = &ts.tasks[i];
        const uint32_t src = t->base;
        for (uint32_t q = 0u; q < t->used; q++) {
            bm_pbr_bvh_node nd = b->nodes[src + q];
            if (nd.lcount == 0u) nd.left = nd.left - src + dst;
            if (nd.rcount == 0u) nd.right = nd.right - src + dst;
            b->nodes[dst + q] = nd;
        }
        bm_pbr_bvh_node *pn = &b->nodes[t->parent];
        if (t->side == 0u) {
            pn->left = dst;
        } else {
            pn->right = dst;
        }
        dst += t->used;
    }
    *count = dst;
    free(ts.tasks);
    return BM_OK;
}

bm_status bm_cpu_pbr_build_bvh_f32(uint32_t n_tri, const float *tri,
                                   const uint32_t *tri_mat,
                                   bm_pbr_bvh_node *nodes, bm_pbr_tri *tris,
                                   uint32_t *perm, uint32_t *n_nodes,
                                   const bm_pbr_params *params)
{
    if (tri == NULL || nodes == NULL || tris == NULL || perm == NULL ||
        n_nodes == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_pbr_params_check(params);
    if (st != BM_OK) return st;
    if (n_tri == 0u || n_tri > BM_PBR_MAX_TRIS) return BM_ERR_RANGE;
    const size_t nb = (n_tri > 1u ? (size_t)n_tri - 1u : 1u) * sizeof *nodes;
    const size_t tb = (size_t)n_tri * 9u * sizeof(float);
    const size_t pb = (size_t)n_tri * sizeof *tris;
    const size_t qb = (size_t)n_tri * sizeof *perm;
    const size_t mb = tri_mat != NULL ? (size_t)n_tri * sizeof *tri_mat : 0u;
    if (overlaps(nodes, nb, tri, tb) || overlaps(tris, pb, tri, tb) ||
        overlaps(perm, qb, tri, tb) || overlaps(nodes, nb, tris, pb) ||
        overlaps(nodes, nb, perm, qb) || overlaps(tris, pb, perm, qb) ||
        overlaps(nodes, nb, tri_mat, mb) || overlaps(tris, pb, tri_mat, mb) ||
        overlaps(perm, qb, tri_mat, mb)) {
        return BM_ERR_ARG;
    }
    bctx b;
    memset(&b, 0, sizeof b);
    b.tri = tri;
    b.tri_mat = tri_mat;
    b.n_tri = n_tri;
    b.nodes = nodes;
    b.threads = resolve_threads(params, n_tri, 8192u);
    b.chunks = b.threads > BM_POOL_MAX_CHUNKS ? BM_POOL_MAX_CHUNKS : b.threads;
    const size_t need = (size_t)n_tri * (sizeof(bbox) + 3u * sizeof(float) +
                                         2u * sizeof(uint32_t));
    uint8_t *sc = (uint8_t *)scratch_get(need);
    if (sc == NULL) return BM_ERR_MEMORY;
    b.tbox = (bbox *)(void *)sc;
    b.cen = (float *)(void *)(sc + (size_t)n_tri * sizeof(bbox));
    b.idx = (uint32_t *)(void *)(sc + (size_t)n_tri * (sizeof(bbox) + 12u));
    b.tmp = b.idx + n_tri;

    prep_job *pj = (prep_job *)malloc(sizeof *pj);
    if (pj == NULL) return BM_ERR_MEMORY;
    pj->b = &b;
    atomic_store_explicit(&pj->bad, 0u, memory_order_relaxed);
    bctx_run(&b, prep_part, pj);
    if (atomic_load_explicit(&pj->bad, memory_order_relaxed) != 0u) {
        free(pj);
        return BM_ERR_NONFINITE;
    }
    float ext = 0.0f;
    const uint32_t nc = b.chunks > 1u ? b.chunks : 1u;
    for (int k = 0; k < 3; k++) {
        float lo = 3.0e38f, hi = -3.0e38f;
        for (uint32_t c = 0u; c < nc; c++) {
            lo = fminf(lo, pj->lo[k][c]);
            hi = fmaxf(hi, pj->hi[k][c]);
        }
        ext = fmaxf(ext, hi - lo);
    }
    free(pj);
    b.pad_ext = ext;
    bctx_run(&b, pad_part, &b);

    memset(&nodes[0], 0, sizeof nodes[0]);
    uint32_t count = 1u;
    if (n_tri <= BM_PBR_LEAF_MAX) {
        bbox box;
        bounds_of(&b, 0u, n_tri, &box);
        set_child(&nodes[0], 0u, &box, 0u, n_tri);
        bbox none;
        memset(&none, 0, sizeof none);
        set_child(&nodes[0], 1u, &none, BM_PBR_INVALID, 0u);
    } else if (n_tri <= PAR_CUT || b.chunks <= 1u) {
        uint32_t next = 1u;
        build_seq(&b, 0u, 0u, n_tri, 0u, &next);
        count = next;
    } else {
        st = build_parallel(&b, &count);
        if (st != BM_OK) return st;
    }
    pack_job pk = {&b, tris, perm};
    bctx_run(&b, pack_part, &pk);
    *n_nodes = count;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// BVH check
// ---------------------------------------------------------------------------

static int child_valid(const bm_pbr_bvh_node *nd, int side)
{
    return side == 0 ? (nd->lcount > 0u || nd->left != BM_PBR_INVALID)
                     : (nd->rcount > 0u || nd->right != BM_PBR_INVALID);
}

bm_status bm_pbr_bvh_check(uint32_t n_tri, const float *tri, uint32_t n_nodes,
                           const bm_pbr_bvh_node *nodes,
                           const bm_pbr_tri *tris, const uint32_t *perm,
                           uint32_t *depth)
{
    if (tri == NULL || nodes == NULL || tris == NULL || perm == NULL) {
        return BM_ERR_ARG;
    }
    if (depth != NULL) *depth = 0u;
    if (n_tri == 0u || n_tri > BM_PBR_MAX_TRIS || n_nodes == 0u ||
        n_nodes > (n_tri > 1u ? n_tri - 1u : 1u)) {
        return BM_ERR_MISMATCH;
    }
    uint8_t *seen = (uint8_t *)calloc(n_tri, 1u);
    uint8_t *nseen = (uint8_t *)calloc(n_nodes, 1u);
    uint32_t *stk = (uint32_t *)malloc(((size_t)n_nodes + 1u) * 2u * sizeof(uint32_t));
    if (seen == NULL || nseen == NULL || stk == NULL) {
        free(seen);
        free(nseen);
        free(stk);
        return BM_ERR_MEMORY;
    }
    bm_status st = BM_OK;
    float glo[3] = {3.0e38f, 3.0e38f, 3.0e38f};
    float ghi[3] = {-3.0e38f, -3.0e38f, -3.0e38f};
    for (uint32_t i = 0u; i < n_tri && st == BM_OK; i++) {
        if (perm[i] >= n_tri || seen[perm[i]]) {
            st = BM_ERR_MISMATCH;
            break;
        }
        seen[perm[i]] = 1u;
        bm_pbr_tri ref;
        bm_pbr_pack_tri(tri + (size_t)perm[i] * 9u, perm[i], tris[i].mat, &ref);
        if (memcmp(&ref, &tris[i], sizeof ref) != 0) st = BM_ERR_MISMATCH;
        for (int v = 0; v < 3; v++) {
            for (int k = 0; k < 3; k++) {
                const float c = tri[(size_t)perm[i] * 9u + (size_t)v * 3u + (size_t)k];
                glo[k] = fminf(glo[k], c);
                ghi[k] = fmaxf(ghi[k], c);
            }
        }
    }
    float ext = 0.0f;
    for (int k = 0; k < 3; k++) ext = fmaxf(ext, ghi[k] - glo[k]);
    memset(seen, 0, n_tri);
    uint32_t sp = 0u, deepest = 0u, leaves = 0u;
    stk[sp++] = 0u;
    stk[sp++] = 1u;
    while (st == BM_OK && sp > 0u) {
        const uint32_t dep = stk[--sp];
        const uint32_t ni = stk[--sp];
        if (ni >= n_nodes || nseen[ni] || dep > BM_PBR_MAX_DEPTH) {
            st = BM_ERR_MISMATCH;
            break;
        }
        nseen[ni] = 1u;
        const bm_pbr_bvh_node *nd = &nodes[ni];
        for (int side = 0; side < 2 && st == BM_OK; side++) {
            const uint32_t ref = side == 0 ? nd->left : nd->right;
            const uint32_t cnt = side == 0 ? nd->lcount : nd->rcount;
            const float *mn = side == 0 ? nd->lmin : nd->rmin;
            const float *mx = side == 0 ? nd->lmax : nd->rmax;
            if (!child_valid(nd, side)) {
                if (!(ni == 0u && side == 1 && n_nodes == 1u)) st = BM_ERR_MISMATCH;
                continue;
            }
            if (cnt > 0u) {
                if (cnt > BM_PBR_LEAF_MAX || ref >= n_tri || cnt > n_tri - ref ||
                    dep >= BM_PBR_MAX_DEPTH) {
                    st = BM_ERR_MISMATCH;
                    break;
                }
                float elo[3] = {3.0e38f, 3.0e38f, 3.0e38f};
                float ehi[3] = {-3.0e38f, -3.0e38f, -3.0e38f};
                for (uint32_t q = ref; q < ref + cnt; q++) {
                    if (seen[q]) {
                        st = BM_ERR_MISMATCH;
                        break;
                    }
                    seen[q] = 1u;
                    for (int v = 0; v < 3; v++) {
                        for (int k = 0; k < 3; k++) {
                            const float c = tri[(size_t)perm[q] * 9u + (size_t)v * 3u + (size_t)k];
                            elo[k] = fminf(elo[k], c);
                            ehi[k] = fmaxf(ehi[k], c);
                        }
                    }
                }
                // Holds every vertex and lies within twice the build's
                // padding of the exact bounds.
                for (int k = 0; k < 3 && st == BM_OK; k++) {
                    const float tl = (fabsf(elo[k]) + ext) * 0x1p-20f;
                    const float th = (fabsf(ehi[k]) + ext) * 0x1p-20f;
                    if (!(mn[k] <= elo[k] && mx[k] >= ehi[k] && elo[k] - mn[k] <= tl &&
                          mx[k] - ehi[k] <= th)) {
                        st = BM_ERR_MISMATCH;
                    }
                }
                leaves += cnt;
                if (dep + 1u > deepest) deepest = dep + 1u;
            } else {
                if (ref >= n_nodes) {
                    st = BM_ERR_MISMATCH;
                    break;
                }
                // The box a parent stores for an inner child is the exact
                // union of that child's two boxes.
                const bm_pbr_bvh_node *ch = &nodes[ref];
                float ulo[3] = {3.0e38f, 3.0e38f, 3.0e38f};
                float uhi[3] = {-3.0e38f, -3.0e38f, -3.0e38f};
                int any = 0;
                for (int cs = 0; cs < 2; cs++) {
                    if (!child_valid(ch, cs)) continue;
                    any = 1;
                    const float *cmn = cs == 0 ? ch->lmin : ch->rmin;
                    const float *cmx = cs == 0 ? ch->lmax : ch->rmax;
                    for (int k = 0; k < 3; k++) {
                        ulo[k] = fminf(ulo[k], cmn[k]);
                        uhi[k] = fmaxf(uhi[k], cmx[k]);
                    }
                }
                for (int k = 0; k < 3; k++) {
                    if (!any || !(ulo[k] == mn[k] && uhi[k] == mx[k])) st = BM_ERR_MISMATCH;
                }
                if (st != BM_OK) break;
                if (sp + 2u > (n_nodes + 1u) * 2u) {
                    st = BM_ERR_MISMATCH;
                    break;
                }
                stk[sp++] = ref;
                stk[sp++] = dep + 1u;
            }
        }
    }
    if (st == BM_OK) {
        if (leaves != n_tri) st = BM_ERR_MISMATCH;
        for (uint32_t i = 0u; i < n_nodes && st == BM_OK; i++) {
            if (!nseen[i]) st = BM_ERR_MISMATCH;
        }
    }
    if (depth != NULL) *depth = deepest;
    free(seen);
    free(nseen);
    free(stk);
    return st;
}

// ---------------------------------------------------------------------------
// Primary rays: 2x2 pixel packets in 4-wide NEON
// ---------------------------------------------------------------------------

typedef struct pkt {
    float32x4_t ox, oy, oz, dx, dy, dz, ix, iy, iz, tmin;
    float32x4_t bt, bu, bv;
    uint32x4_t bid, bidx, active;
} pkt;

// fma(a, b, -(c * d)), the order vcross uses.
static inline float32x4_t vfms_(float32x4_t a, float32x4_t b, float32x4_t c,
                                float32x4_t d)
{
    return vfmaq_f32(vnegq_f32(vmulq_f32(c, d)), a, b);
}

// fma(az, bz, fma(ay, by, ax * bx)), the order vdot uses.
static inline float32x4_t vdot3(float32x4_t ax, float32x4_t ay, float32x4_t az,
                                float32x4_t bx, float32x4_t by, float32x4_t bz)
{
    return vfmaq_f32(vfmaq_f32(vmulq_f32(ax, bx), ay, by), az, bz);
}

static inline void pkt_tri(pkt *p, const bm_pbr_tri *tr, uint32_t q)
{
    const float32x4_t e1x = vdupq_n_f32(tr->e1[0]), e1y = vdupq_n_f32(tr->e1[1]),
                      e1z = vdupq_n_f32(tr->e1[2]);
    const float32x4_t e2x = vdupq_n_f32(tr->e2[0]), e2y = vdupq_n_f32(tr->e2[1]),
                      e2z = vdupq_n_f32(tr->e2[2]);
    const float32x4_t px = vfms_(p->dy, e2z, p->dz, e2y);
    const float32x4_t py = vfms_(p->dz, e2x, p->dx, e2z);
    const float32x4_t pz = vfms_(p->dx, e2y, p->dy, e2x);
    const float32x4_t det = vdot3(e1x, e1y, e1z, px, py, pz);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const uint32x4_t nz = vmvnq_u32(vceqq_f32(det, zero));
    const float32x4_t sg = vbslq_f32(vcltq_f32(det, zero), vdupq_n_f32(-1.0f),
                                     vdupq_n_f32(1.0f));
    const float32x4_t ad = vmulq_f32(det, sg);
    const float32x4_t eps = vmulq_f32(ad, vdupq_n_f32(1.0e-6f));
    const float32x4_t neg_eps = vnegq_f32(eps);
    const float32x4_t ad_eps = vaddq_f32(ad, eps);
    const float32x4_t tx = vsubq_f32(p->ox, vdupq_n_f32(tr->v0[0]));
    const float32x4_t ty = vsubq_f32(p->oy, vdupq_n_f32(tr->v0[1]));
    const float32x4_t tz = vsubq_f32(p->oz, vdupq_n_f32(tr->v0[2]));
    const float32x4_t un = vmulq_f32(vdot3(tx, ty, tz, px, py, pz), sg);
    uint32x4_t ok = vandq_u32(p->active, nz);
    ok = vandq_u32(ok, vandq_u32(vcgeq_f32(un, neg_eps), vcleq_f32(un, ad_eps)));
    if (vmaxvq_u32(ok) == 0u) return;
    const float32x4_t qx = vfms_(ty, e1z, tz, e1y);
    const float32x4_t qy = vfms_(tz, e1x, tx, e1z);
    const float32x4_t qz = vfms_(tx, e1y, ty, e1x);
    const float32x4_t vn = vmulq_f32(vdot3(p->dx, p->dy, p->dz, qx, qy, qz), sg);
    ok = vandq_u32(ok, vandq_u32(vcgeq_f32(vn, neg_eps),
                                 vcleq_f32(vaddq_f32(un, vn), ad_eps)));
    if (vmaxvq_u32(ok) == 0u) return;
    const float32x4_t t =
        vdivq_f32(vmulq_f32(vdot3(e2x, e2y, e2z, qx, qy, qz), sg), ad);
    ok = vandq_u32(ok, vandq_u32(vcgeq_f32(t, p->tmin), vcleq_f32(t, p->bt)));
    const uint32x4_t id = vdupq_n_u32(tr->id);
    ok = vandq_u32(ok, vorrq_u32(vcltq_f32(t, p->bt), vcltq_u32(id, p->bid)));
    if (vmaxvq_u32(ok) == 0u) return;
    const float32x4_t one = vdupq_n_f32(1.0f);
    p->bt = vbslq_f32(ok, t, p->bt);
    p->bu = vbslq_f32(ok, vminnmq_f32(one, vmaxnmq_f32(zero, vdivq_f32(un, ad))), p->bu);
    p->bv = vbslq_f32(ok, vminnmq_f32(one, vmaxnmq_f32(zero, vdivq_f32(vn, ad))), p->bv);
    p->bid = vbslq_u32(ok, id, p->bid);
    p->bidx = vbslq_u32(ok, vdupq_n_u32(q), p->bidx);
}

static inline uint32x4_t pkt_box(const pkt *p, const float *mn, const float *mx,
                                 float32x4_t *tn_out)
{
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const uint32x4_t sx = vcltq_f32(p->ix, zero);
    const uint32x4_t sy = vcltq_f32(p->iy, zero);
    const uint32x4_t sz = vcltq_f32(p->iz, zero);
    const float32x4_t mnx = vdupq_n_f32(mn[0]), mxx = vdupq_n_f32(mx[0]);
    const float32x4_t mny = vdupq_n_f32(mn[1]), mxy = vdupq_n_f32(mx[1]);
    const float32x4_t mnz = vdupq_n_f32(mn[2]), mxz = vdupq_n_f32(mx[2]);
    const float32x4_t t0x = vmulq_f32(vsubq_f32(vbslq_f32(sx, mxx, mnx), p->ox), p->ix);
    const float32x4_t t1x = vmulq_f32(vsubq_f32(vbslq_f32(sx, mnx, mxx), p->ox), p->ix);
    const float32x4_t t0y = vmulq_f32(vsubq_f32(vbslq_f32(sy, mxy, mny), p->oy), p->iy);
    const float32x4_t t1y = vmulq_f32(vsubq_f32(vbslq_f32(sy, mny, mxy), p->oy), p->iy);
    const float32x4_t t0z = vmulq_f32(vsubq_f32(vbslq_f32(sz, mxz, mnz), p->oz), p->iz);
    const float32x4_t t1z = vmulq_f32(vsubq_f32(vbslq_f32(sz, mnz, mxz), p->oz), p->iz);
    const float32x4_t tn =
        vmaxnmq_f32(p->tmin, vmaxnmq_f32(t0x, vmaxnmq_f32(t0y, t0z)));
    const float32x4_t cull = vfmaq_f32(p->bt, vabsq_f32(p->bt), vdupq_n_f32(CULL_SLACK));
    const float32x4_t tfr = vminnmq_f32(t1x, vminnmq_f32(t1y, t1z));
    const float32x4_t sfac =
        vbslq_f32(vcltq_f32(tfr, zero), vdupq_n_f32(1.0f - BOX_SLACK),
                  vdupq_n_f32(1.0f + BOX_SLACK));
    const float32x4_t tf = vminnmq_f32(cull, vmulq_f32(tfr, sfac));
    *tn_out = tn;
    return vandq_u32(vcleq_f32(tn, tf), p->active);
}

static void pkt_trace(const pscene *s, pkt *p)
{
    uint32_t stk[BM_PBR_MAX_DEPTH];
    uint32_t sp = 0u, cur = 0u, visits = 0u;
    const float32x4_t big = vdupq_n_f32(3.0e38f);
    for (;;) {
        if (cur >= s->n_nodes || visits > s->n_nodes) return;
        visits++;
        const bm_pbr_bvh_node *nd = &s->nodes[cur];
        uint32_t nxt[2] = {0u, 0u};
        float key[2] = {0.0f, 0.0f};
        uint32_t nn = 0u;
        for (int side = 0; side < 2; side++) {
            const uint32_t ref = side == 0 ? nd->left : nd->right;
            const uint32_t cnt = side == 0 ? nd->lcount : nd->rcount;
            if (cnt == 0u && ref == BM_PBR_INVALID) continue;
            float32x4_t tn;
            const uint32x4_t m = pkt_box(p, side == 0 ? nd->lmin : nd->rmin,
                                         side == 0 ? nd->lmax : nd->rmax, &tn);
            if (vmaxvq_u32(m) == 0u) continue;
            if (cnt > 0u) {
                if (ref >= s->n_tri || cnt > s->n_tri - ref) continue;
                for (uint32_t q = ref; q < ref + cnt; q++) pkt_tri(p, &s->tris[q], q);
            } else {
                key[nn] = vminvq_f32(vbslq_f32(m, tn, big));
                nxt[nn++] = ref;
            }
        }
        if (nn == 2u) {
            const uint32_t first = key[0] <= key[1] ? 0u : 1u;
            if (sp < BM_PBR_MAX_DEPTH) stk[sp++] = nxt[1u - first];
            cur = nxt[first];
        } else if (nn == 1u) {
            cur = nxt[0];
        } else {
            if (sp == 0u) return;
            cur = stk[--sp];
        }
    }
}

// ---------------------------------------------------------------------------
// Row-parallel passes
// ---------------------------------------------------------------------------

typedef struct row_job {
    const pscene *s;
    pbr_fc fc;
    const pbr_io *io;
    bm_pbr_reservoir *r1;
    svgf_feat *ft;
    bm_pbr_svgf_history *tm;
    v4 *src;
    v4 *dst;
    uint32_t op;
    uint32_t pass;
    uint32_t level;
    uint32_t y0, y1, rows_per;
    _Atomic uint32_t next;
} row_job;

enum {
    PASS_MAIN = 0,
    PASS_RESTIR_A = 1,
    PASS_RESTIR_B = 2,
    PASS_SVGF_FEAT = 3,
    PASS_SVGF_TEMPORAL = 4,
    PASS_SVGF_VARIANCE = 5,
    PASS_SVGF_ATROUS = 6
};

static void prim_quad(const row_job *j, uint32_t x0, uint32_t y0)
{
    const pbr_fc *fc = &j->fc;
    float ox[4], oy[4], oz[4], dx[4], dy[4], dz[4], tmin[4], tmax[4];
    uint32_t act[4];
    for (uint32_t k = 0u; k < 4u; k++) {
        uint32_t x = x0 + (k & 1u), y = y0 + (k >> 1);
        const int inside = x < fc->w && y < j->y1;
        if (!inside) {
            x = x0;
            y = y0;
        }
        v3 o, d;
        const int ok = prim_ray(fc, j->io->rays, x, y, &o, &d, &tmin[k], &tmax[k]);
        act[k] = (inside && ok) ? 0xFFFFFFFFu : 0u;
        ox[k] = o.x;
        oy[k] = o.y;
        oz[k] = o.z;
        dx[k] = d.x;
        dy[k] = d.y;
        dz[k] = d.z;
    }
    pkt p;
    p.ox = vld1q_f32(ox);
    p.oy = vld1q_f32(oy);
    p.oz = vld1q_f32(oz);
    p.dx = vld1q_f32(dx);
    p.dy = vld1q_f32(dy);
    p.dz = vld1q_f32(dz);
    const float32x4_t one = vdupq_n_f32(1.0f);
    p.ix = vdivq_f32(one, p.dx);
    p.iy = vdivq_f32(one, p.dy);
    p.iz = vdivq_f32(one, p.dz);
    p.tmin = vld1q_f32(tmin);
    p.bt = vld1q_f32(tmax);
    p.bu = vdupq_n_f32(0.0f);
    p.bv = vdupq_n_f32(0.0f);
    p.bid = vdupq_n_u32(BM_PBR_INVALID);
    p.bidx = vdupq_n_u32(BM_PBR_INVALID);
    p.active = vld1q_u32(act);
    if (vmaxvq_u32(p.active) != 0u) pkt_trace(j->s, &p);
    float bt[4], bu[4], bv[4];
    uint32_t bid[4], bidx[4];
    vst1q_f32(bt, p.bt);
    vst1q_f32(bu, p.bu);
    vst1q_f32(bv, p.bv);
    vst1q_u32(bid, p.bid);
    vst1q_u32(bidx, p.bidx);
    for (uint32_t k = 0u; k < 4u; k++) {
        const uint32_t x = x0 + (k & 1u), y = y0 + (k >> 1);
        if (x >= fc->w || y >= j->y1) continue;
        hit h;
        h.t = bt[k];
        h.u = bu[k];
        h.v = bv[k];
        h.idx = act[k] != 0u ? bidx[k] : BM_PBR_INVALID;
        h.id = act[k] != 0u ? bid[k] : BM_PBR_INVALID;
        j->io->gbuf_out[(size_t)y * fc->w + x] =
            gbuf_make(j->s, fc, v3m(ox[k], oy[k], oz[k]), v3m(dx[k], dy[k], dz[k]),
                      &h, x, y);
    }
}

static void put_v4(float *d, v4 v)
{
    d[0] = v.x;
    d[1] = v.y;
    d[2] = v.z;
    d[3] = v.w;
}

static void row_one(row_job *j, uint32_t y)
{
    const pbr_fc *fc = &j->fc;
    const pbr_io *io = j->io;
    const uint32_t w = fc->w;
    const size_t rowb = (size_t)y * w;
    const int own = y >= fc->row0 && y < fc->row1;
    switch (j->pass) {
    case PASS_MAIN:
        if (j->op == PBR_OP_PRIMARY) {
            for (uint32_t x = 0u; x < w; x += 2u) prim_quad(j, x, y);
        } else if (j->op == PBR_OP_DIRECT) {
            for (uint32_t x = 0u; x < w; x++) {
                put_v4(io->rad + (rowb + x) * 4u,
                       direct_pixel(j->s, fc, &io->gbuf[rowb + x], (uint32_t)(rowb + x)));
            }
        } else {
            for (uint32_t x = 0u; x < w; x++) {
                put_v4(io->rad + (rowb + x) * 4u, path_pixel(j->s, fc, x, y));
            }
        }
        break;
    case PASS_RESTIR_A: {
        bm_pbr_reservoir *r1 = j->r1 + (size_t)(y - fc->lo) * w;
        for (uint32_t x = 0u; x < w; x++) {
            r1[x] = restir_a(j->s, fc, io->gbuf, io->pgbuf, io->pres, x, y);
        }
        break;
    }
    case PASS_RESTIR_B:
        for (uint32_t x = 0u; x < w; x++) {
            bm_pbr_reservoir ro;
            const v4 c = restir_b(j->s, fc, io->gbuf, j->r1, x, y, &ro);
            put_v4(io->rad + (rowb + x) * 4u, c);
            io->rout[rowb + x] = ro;
        }
        break;
    case PASS_SVGF_FEAT: {
        svgf_feat *ft = j->ft + (size_t)(y - fc->lo) * w;
        for (uint32_t x = 0u; x < w; x++) ft[x] = svgf_feature(fc, io->gbuf, x, y);
        break;
    }
    case PASS_SVGF_TEMPORAL: {
        bm_pbr_svgf_history *tm = j->tm + (size_t)(y - fc->lo) * w;
        for (uint32_t x = 0u; x < w; x++) {
            tm[x] = svgf_temporal(fc, io->color, io->gbuf, io->pgbuf, io->hin, x, y);
        }
        break;
    }
    case PASS_SVGF_VARIANCE: {
        const size_t r = (size_t)(y - fc->lo) * w;
        for (uint32_t x = 0u; x < w; x++) {
            j->dst[r + x] = svgf_variance(fc, j->ft, j->tm, x, y);
            if (own) {
                memcpy(io->hout[rowb + x].moments, j->tm[r + x].moments,
                       sizeof io->hout[0].moments);
            }
        }
        break;
    }
    default: {
        const size_t r = (size_t)(y - fc->lo) * w;
        const int first = j->level == 0u;
        const int last = j->level + 1u == fc->levels;
        for (uint32_t x = 0u; x < w; x++) {
            const v4 c = svgf_atrous(fc, j->ft, j->src, x, y);
            j->dst[r + x] = c;
            if (!own) continue;
            if (first) {
                float *hc = io->hout[rowb + x].color;
                hc[0] = c.x;
                hc[1] = c.y;
                hc[2] = c.z;
                hc[3] = 1.0f;
            }
            if (last) put_v4(io->out + (rowb + x) * 4u, v4v(v3m(c.x, c.y, c.z), j->ft[r + x].hit));
        }
        break;
    }
    }
}

static void row_part(void *vctx, uint32_t c, uint32_t chunks)
{
    (void)c;
    (void)chunks;
    row_job *j = (row_job *)vctx;
    for (;;) {
        const uint32_t k = atomic_fetch_add_explicit(&j->next, 1u, memory_order_relaxed);
        const uint64_t y = (uint64_t)j->y0 + (uint64_t)k * j->rows_per;
        if (y >= j->y1) return;
        row_one(j, (uint32_t)y);
    }
}

static void rows_run(row_job *j, uint32_t pass, uint32_t y0, uint32_t y1,
                     uint32_t rows_per, uint32_t threads)
{
    if (y0 >= y1) return;
    j->pass = pass;
    j->y0 = y0;
    j->y1 = y1;
    j->rows_per = rows_per;
    atomic_store_explicit(&j->next, 0u, memory_order_relaxed);
    const uint32_t items = (y1 - y0 + rows_per - 1u) / rows_per;
    run_parts(row_part, j, threads < items ? threads : items);
}

HIDDEN size_t bm_pbr_cpu_scratch_bytes(uint32_t op, const pbr_fc *fc)
{
    const size_t px = (size_t)(fc->hi - fc->lo) * fc->w;
    if (op == PBR_OP_RESTIR) return px * sizeof(bm_pbr_reservoir);
    if (op == PBR_OP_SVGF) {
        return px * (sizeof(svgf_feat) + sizeof(bm_pbr_svgf_history) + sizeof(v4));
    }
    return 0u;
}

// Runs one operation over rows [fc->row0, fc->row1) on the CPU; the passes
// that read neighbours also cover the halo rows [fc->lo, fc->hi).
HIDDEN bm_status bm_pbr_cpu_run(uint32_t op, const bm_pbr_scene *scene,
                                const pbr_fc *fc, const pbr_io *io,
                                uint32_t threads)
{
    pscene ps;
    memset(&ps, 0, sizeof ps);
    if (scene != NULL) scene_fill(scene, &ps);
    row_job *j = (row_job *)calloc(1u, sizeof *j);
    if (j == NULL) return BM_ERR_MEMORY;
    j->s = &ps;
    j->fc = *fc;
    j->io = io;
    j->op = op;
    const size_t px = (size_t)(fc->hi - fc->lo) * fc->w;
    uint8_t *sc = NULL;
    const size_t need = bm_pbr_cpu_scratch_bytes(op, fc);
    if (need > 0u) {
        sc = (uint8_t *)scratch_get(need);
        if (sc == NULL) {
            free(j);
            return BM_ERR_MEMORY;
        }
    }
    if (threads == 0u) threads = 1u;
    switch (op) {
    case PBR_OP_PRIMARY:
        rows_run(j, PASS_MAIN, fc->row0, fc->row1, 2u, threads);
        break;
    case PBR_OP_DIRECT:
    case PBR_OP_PATH:
        rows_run(j, PASS_MAIN, fc->row0, fc->row1, 1u, threads);
        break;
    case PBR_OP_RESTIR:
        j->r1 = (bm_pbr_reservoir *)(void *)sc;
        rows_run(j, PASS_RESTIR_A, fc->lo, fc->hi, 1u, threads);
        rows_run(j, PASS_RESTIR_B, fc->row0, fc->row1, 1u, threads);
        break;
    default: {
        // Features, then the temporal history (reused as the second colour
        // buffer once the variance pass has read it), then colour.
        j->ft = (svgf_feat *)(void *)sc;
        j->tm = (bm_pbr_svgf_history *)(void *)(sc + px * sizeof(svgf_feat));
        v4 *ia = (v4 *)(void *)(sc + px * (sizeof(svgf_feat) + sizeof(bm_pbr_svgf_history)));
        v4 *ib = (v4 *)(void *)j->tm;
        rows_run(j, PASS_SVGF_FEAT, fc->lo, fc->hi, 1u, threads);
        rows_run(j, PASS_SVGF_TEMPORAL, fc->lo, fc->hi, 1u, threads);
        j->dst = ia;
        rows_run(j, PASS_SVGF_VARIANCE, fc->lo, fc->hi, 1u, threads);
        for (uint32_t k = 0u; k < fc->levels; k++) {
            j->level = k;
            j->fc.stp = 1u << k;
            j->src = (k & 1u) == 0u ? ia : ib;
            j->dst = (k & 1u) == 0u ? ib : ia;
            rows_run(j, PASS_SVGF_ATROUS, fc->lo, fc->hi, 1u, threads);
        }
        break;
    }
    }
    free(j);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public CPU operations
// ---------------------------------------------------------------------------

static size_t img_px(const bm_pbr_view *v) { return (size_t)v->width * v->height; }

static bm_status scene_view_prep(const bm_pbr_scene *scene, const bm_pbr_view *view,
                                 const bm_pbr_params *params, bm_status *value_st)
{
    bm_status range_st;
    bm_status st = bm_pbr_scene_status(scene, &range_st, value_st);
    if (st != BM_OK) return st;
    st = bm_pbr_params_check(params);
    if (st != BM_OK) return st;
    if (range_st != BM_OK) return range_st;
    return view_range(view);
}

static int io_overlaps_scene(const bm_pbr_scene *s, const void *out, size_t out_b)
{
    return overlaps(out, out_b, s->nodes, (size_t)s->n_nodes * sizeof *s->nodes) ||
           overlaps(out, out_b, s->tris, (size_t)s->n_tri * sizeof *s->tris) ||
           overlaps(out, out_b, s->mats, (size_t)s->n_mat * sizeof *s->mats) ||
           overlaps(out, out_b, s->lights, (size_t)s->n_light * sizeof *s->lights);
}

bm_status bm_cpu_pbr_trace_primary_f32(const bm_pbr_scene *scene,
                                       const bm_pbr_view *view,
                                       const bm_pbr_ray *rays,
                                       bm_pbr_gbuffer *gbuf,
                                       const bm_pbr_params *params)
{
    if (scene == NULL || view == NULL || gbuf == NULL) return BM_ERR_ARG;
    bm_status vst;
    bm_status st = scene_view_prep(scene, view, params, &vst);
    if (st != BM_OK) return st;
    const size_t n = img_px(view);
    if (overlaps(gbuf, n * sizeof *gbuf, rays, rays != NULL ? n * sizeof *rays : 0u) ||
        io_overlaps_scene(scene, gbuf, n * sizeof *gbuf)) {
        return BM_ERR_ARG;
    }
    pbr_fc fc;
    st = bm_pbr_fc_view(view, &fc);
    if (st != BM_OK) return st;
    if (vst != BM_OK) return vst;
    fc_scene(&fc, scene);
    fc.use_rays = rays != NULL ? 1u : 0u;
    pbr_io io;
    memset(&io, 0, sizeof io);
    io.rays = rays;
    io.gbuf_out = gbuf;
    return bm_pbr_cpu_run(PBR_OP_PRIMARY, scene, &fc, &io,
                          resolve_threads(params, (view->height + 1u) / 2u, 1u));
}

bm_status bm_cpu_pbr_direct_mis_f32(const bm_pbr_scene *scene,
                                    const bm_pbr_view *view, uint32_t spp,
                                    uint32_t strategy,
                                    const bm_pbr_gbuffer *gbuf,
                                    float *radiance,
                                    const bm_pbr_params *params)
{
    if (scene == NULL || view == NULL || gbuf == NULL || radiance == NULL) {
        return BM_ERR_ARG;
    }
    bm_status vst;
    bm_status st = scene_view_prep(scene, view, params, &vst);
    if (st != BM_OK) return st;
    if (spp == 0u || spp > BM_PBR_MAX_SPP || strategy > BM_PBR_NEE_ONLY) {
        return BM_ERR_RANGE;
    }
    const size_t n = img_px(view);
    if (overlaps(radiance, n * 16u, gbuf, n * sizeof *gbuf) ||
        io_overlaps_scene(scene, radiance, n * 16u)) {
        return BM_ERR_ARG;
    }
    pbr_fc fc;
    st = bm_pbr_fc_view(view, &fc);
    if (st != BM_OK) return st;
    if (vst != BM_OK) return vst;
    fc_scene(&fc, scene);
    fc.spp = spp;
    fc.strategy = strategy;
    pbr_io io;
    memset(&io, 0, sizeof io);
    io.gbuf = gbuf;
    io.rad = radiance;
    return bm_pbr_cpu_run(PBR_OP_DIRECT, scene, &fc, &io,
                          resolve_threads(params, view->height, 1u));
}

bm_status bm_cpu_pbr_restir_di_f32(const bm_pbr_scene *scene,
                                   const bm_pbr_view *view,
                                   const bm_pbr_restir_cfg *cfg,
                                   const bm_pbr_gbuffer *gbuf,
                                   const bm_pbr_gbuffer *prev_gbuf,
                                   const bm_pbr_reservoir *prev_res,
                                   bm_pbr_reservoir *res_out, float *radiance,
                                   const bm_pbr_params *params)
{
    if (scene == NULL || view == NULL || cfg == NULL || gbuf == NULL ||
        res_out == NULL || radiance == NULL ||
        (prev_gbuf == NULL) != (prev_res == NULL)) {
        return BM_ERR_ARG;
    }
    bm_status vst;
    bm_status st = scene_view_prep(scene, view, params, &vst);
    if (st != BM_OK) return st;
    st = bm_pbr_restir_cfg_check(cfg);
    if (st != BM_OK) return st;
    const size_t n = img_px(view);
    const size_t gb = n * sizeof(bm_pbr_gbuffer), rb = n * sizeof(bm_pbr_reservoir);
    const size_t fb = n * 16u;
    if (overlaps(res_out, rb, gbuf, gb) || overlaps(res_out, rb, prev_gbuf, gb) ||
        overlaps(res_out, rb, prev_res, rb) || overlaps(radiance, fb, gbuf, gb) ||
        overlaps(radiance, fb, prev_gbuf, gb) || overlaps(radiance, fb, prev_res, rb) ||
        overlaps(radiance, fb, res_out, rb) || io_overlaps_scene(scene, res_out, rb) ||
        io_overlaps_scene(scene, radiance, fb)) {
        return BM_ERR_ARG;
    }
    pbr_fc fc;
    st = bm_pbr_fc_view(view, &fc);
    if (st != BM_OK) return st;
    if (vst != BM_OK) return vst;
    fc_scene(&fc, scene);
    fc.cand = cfg->candidates;
    fc.n_spatial = cfg->n_spatial;
    fc.radius = cfg->radius;
    fc.hcap = cfg->history_cap;
    fc.rflags = ((cfg->flags & BM_PBR_RESTIR_TEMPORAL) != 0u && prev_gbuf != NULL &&
                 (view->flags & BM_PBR_VIEW_PREV) != 0u)
                    ? (uint32_t)RF_TEMPORAL
                    : 0u;
    pbr_io io;
    memset(&io, 0, sizeof io);
    io.gbuf = gbuf;
    io.pgbuf = prev_gbuf;
    io.pres = prev_res;
    io.rout = res_out;
    io.rad = radiance;
    return bm_pbr_cpu_run(PBR_OP_RESTIR, scene, &fc, &io,
                          resolve_threads(params, view->height, 1u));
}

bm_status bm_cpu_pbr_pathtrace_f32(const bm_pbr_scene *scene,
                                   const bm_pbr_view *view, uint32_t spp,
                                   uint32_t max_bounces, float *radiance,
                                   const bm_pbr_params *params)
{
    if (scene == NULL || view == NULL || radiance == NULL) return BM_ERR_ARG;
    bm_status vst;
    bm_status st = scene_view_prep(scene, view, params, &vst);
    if (st != BM_OK) return st;
    if (spp == 0u || spp > BM_PBR_MAX_SPP || max_bounces == 0u ||
        max_bounces > BM_PBR_MAX_BOUNCES) {
        return BM_ERR_RANGE;
    }
    const size_t n = img_px(view);
    if (io_overlaps_scene(scene, radiance, n * 16u)) return BM_ERR_ARG;
    pbr_fc fc;
    st = bm_pbr_fc_view(view, &fc);
    if (st != BM_OK) return st;
    if (vst != BM_OK) return vst;
    fc_scene(&fc, scene);
    fc.spp = spp;
    fc.bounces = max_bounces;
    pbr_io io;
    memset(&io, 0, sizeof io);
    io.rad = radiance;
    return bm_pbr_cpu_run(PBR_OP_PATH, scene, &fc, &io,
                          resolve_threads(params, view->height, 1u));
}

bm_status bm_cpu_pbr_svgf_denoise_f32(
    uint32_t width, uint32_t height, const bm_pbr_svgf_cfg *cfg,
    const float *color, const bm_pbr_gbuffer *gbuf,
    const bm_pbr_gbuffer *prev_gbuf, const bm_pbr_svgf_history *hist_in,
    bm_pbr_svgf_history *hist_out, float *out, const bm_pbr_params *params)
{
    if (cfg == NULL || color == NULL || gbuf == NULL || hist_out == NULL ||
        out == NULL || (prev_gbuf == NULL) != (hist_in == NULL)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_pbr_params_check(params);
    if (st != BM_OK) return st;
    if (width == 0u || height == 0u || width > BM_PBR_MAX_DIM ||
        height > BM_PBR_MAX_DIM || (uint64_t)width * height > BM_PBR_MAX_PIXELS) {
        return BM_ERR_RANGE;
    }
    st = bm_pbr_svgf_cfg_check(cfg);
    if (st != BM_OK) return st;
    const size_t n = (size_t)width * height;
    const size_t gb = n * sizeof(bm_pbr_gbuffer), hb = n * sizeof(bm_pbr_svgf_history);
    const void *ins[4] = {color, gbuf, prev_gbuf, hist_in};
    const size_t inb[4] = {n * 16u, gb, gb, hb};
    for (int i = 0; i < 4; i++) {
        if (overlaps(out, n * 16u, ins[i], inb[i]) || overlaps(hist_out, hb, ins[i], inb[i])) {
            return BM_ERR_ARG;
        }
    }
    if (overlaps(out, n * 16u, hist_out, hb)) return BM_ERR_ARG;
    pbr_fc fc;
    memset(&fc, 0, sizeof fc);
    fc.w = width;
    fc.h = height;
    fc.row0 = 0u;
    fc.row1 = height;
    fc.lo = 0u;
    fc.hi = height;
    fc.alpha_c = cfg->alpha_color;
    fc.alpha_m = cfg->alpha_moments;
    fc.sigma_l = cfg->sigma_l;
    fc.sigma_z = cfg->sigma_z;
    fc.levels = cfg->levels;
    fc.stp = 1u;
    fc.rflags = hist_in != NULL ? (uint32_t)RF_HISTORY : 0u;
    pbr_io io;
    memset(&io, 0, sizeof io);
    io.color = color;
    io.gbuf = gbuf;
    io.pgbuf = prev_gbuf;
    io.hin = hist_in;
    io.hout = hist_out;
    io.out = out;
    return bm_pbr_cpu_run(PBR_OP_SVGF, NULL, &fc, &io,
                          resolve_threads(params, height, 4u));
}
