// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/pbr.h>
#include <baremetal/timing.h>

#define HIDDEN __attribute__((visibility("hidden")))

// Frame constants and host pointers as src/cpu_pbr.c lays them out; the
// kernels read the same struct from the same shared source.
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

_Static_assert(sizeof(pbr_fc) == 304, "pbr_fc layout");
_Static_assert(offsetof(pbr_fc, w) == 176, "pbr_fc layout");
_Static_assert(offsetof(pbr_fc, radius) == 256, "pbr_fc layout");
_Static_assert(offsetof(pbr_fc, stp) == 288, "pbr_fc layout");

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

enum {
    PBR_OP_PRIMARY = 0,
    PBR_OP_DIRECT = 1,
    PBR_OP_RESTIR = 2,
    PBR_OP_PATH = 3,
    PBR_OP_SVGF = 4,
    PBR_OP_N = 5
};

enum { RF_TEMPORAL = 1, RF_HISTORY = 2 };

HIDDEN const char *bm_pbr_shared_msl(void);
HIDDEN bm_status bm_pbr_fc_view(const bm_pbr_view *view, pbr_fc *fc);
HIDDEN const float *bm_pbr_ggx_table(void);
HIDDEN uint32_t bm_pbr_ggx_table_len(void);
HIDDEN uint32_t bm_pbr_restir_halo(float radius);
HIDDEN uint32_t bm_pbr_svgf_halo(uint32_t levels);
HIDDEN bm_status bm_pbr_cpu_run(uint32_t op, const bm_pbr_scene *scene,
                                const pbr_fc *fc, const pbr_io *io,
                                uint32_t threads);
HIDDEN uint32_t bm_pbr_cpu_threads(const bm_pbr_params *params, uint64_t rows);

#define PBR_SPIN_TIMEOUT_NS 60000000000ull
#define PBR_HETERO_CAL_CALLS 4u
#define PBR_HETERO_RATE_WEIGHT 0.25
#define PBR_HETERO_SNAP_RATIO 1.35
#define PBR_HETERO_OH_CAP_NS 250000ull
#define PBR_HETERO_MIN_FRAC 0.10
#define PBR_HETERO_MAX_FRAC 0.992
#define PBR_HETERO_HYSTERESIS 0.015
#define PBR_HETERO_INIT_FRAC 0.80
#define PBR_HETERO_RECAL_CALLS 64u
#define PBR_HETERO_PROBE_SHIFT_MAX 6u
#define PBR_HETERO_CLEAR_WIN 0.6
#define PBR_HETERO_WALL_CREEP 1.0625
#define PBR_LB_TILE 4096u
#define PBR_LB_MAX_PARTS 256u
#define PBR_LB_MAX_CHUNKS 64u

// ---------------------------------------------------------------------------
// Metal source: a prelude that spells the shared source's macros for Metal,
// the shared source of src/cpu_pbr.c, then the kernels
// ---------------------------------------------------------------------------

#pragma clang diagnostic ignored "-Woverlength-strings"
#define MSL_TEXT(...) #__VA_ARGS__

static const char *const kPbrMslTypes = MSL_TEXT(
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

static inline v3 v3ld(device const float *p)
{
    v3 r;
    r.x = p[0];
    r.y = p[1];
    r.z = p[2];
    return r;
}

static inline v3 v3ld(constant float *p)
{
    v3 r;
    r.x = p[0];
    r.y = p[1];
    r.z = p[2];
    return r;
}

static inline v3 v3ld(thread const float *p)
{
    v3 r;
    r.x = p[0];
    r.y = p[1];
    r.z = p[2];
    return r;
}

typedef struct bm_pbr_bvh_node {
    float lmin[3];
    uint left;
    float lmax[3];
    uint lcount;
    float rmin[3];
    uint right;
    float rmax[3];
    uint rcount;
} bm_pbr_bvh_node;

typedef struct bm_pbr_tri {
    float v0[3];
    uint id;
    float e1[3];
    uint mat;
    float e2[3];
    uint pad;
} bm_pbr_tri;

typedef struct bm_pbr_material {
    float albedo[3];
    float roughness;
    float emission[3];
    float metallic;
    float ior;
    uint type;
    uint flags;
    uint pad;
} bm_pbr_material;

typedef struct bm_pbr_light {
    float v0[3];
    float area;
    float e1[3];
    float prob;
    float e2[3];
    float q;
    float le[3];
    uint alias;
} bm_pbr_light;

typedef struct bm_pbr_ray {
    float org[3];
    float tmin;
    float dir[3];
    float tmax;
} bm_pbr_ray;

typedef struct bm_pbr_gbuffer {
    float pos[3];
    float hit_t;
    float normal[3];
    uint tri_id;
    float wo[3];
    uint mat_id;
    float albedo[3];
    float roughness;
    float bary[2];
    float metallic;
    float pad0;
    float motion[2];
    float pad1[2];
} bm_pbr_gbuffer;

typedef struct bm_pbr_reservoir {
    uint light;
    float u;
    float v;
    float W;
    float M;
    float p_hat;
    float pad[2];
} bm_pbr_reservoir;

typedef struct bm_pbr_svgf_history {
    float color[4];
    float moments[4];
} bm_pbr_svgf_history;
);

static const char *const kPbrMslKernels = MSL_TEXT(

static inline pscene mk_scene(constant pbr_fc &fc,
                              device const bm_pbr_bvh_node *nodes,
                              device const bm_pbr_tri *tris,
                              device const bm_pbr_material *mats,
                              device const bm_pbr_light *lights,
                              device const float *tab)
{
    pscene s;
    s.nodes = nodes;
    s.tris = tris;
    s.mats = mats;
    s.lights = lights;
    s.tab = tab;
    s.n_tri = fc.n_tri;
    s.n_nodes = fc.n_nodes;
    s.n_mat = fc.n_mat;
    s.n_light = fc.n_light;
    s.light_power = fc.env[3];
    s.env = v3ld(fc.env);
    return s;
}

static inline void put4(device float *d, v4 c)
{
    d[0] = c.x;
    d[1] = c.y;
    d[2] = c.z;
    d[3] = c.w;
}

kernel void pbr_primary(constant pbr_fc &fc [[buffer(0)]],
                        device const bm_pbr_bvh_node *nodes [[buffer(1)]],
                        device const bm_pbr_tri *tris [[buffer(2)]],
                        device const bm_pbr_material *mats [[buffer(3)]],
                        device const bm_pbr_light *lights [[buffer(4)]],
                        device const float *tab [[buffer(5)]],
                        device const bm_pbr_ray *rays [[buffer(6)]],
                        device bm_pbr_gbuffer *gout [[buffer(7)]],
                        uint2 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = fc.row0 + gid.y;
    if (x >= fc.w || y >= fc.row1) return;
    const pscene s = mk_scene(fc, nodes, tris, mats, lights, tab);
    gout[y * fc.w + x] = prim_pixel(&s, &fc, rays, x, y);
}

kernel void pbr_direct(constant pbr_fc &fc [[buffer(0)]],
                       device const bm_pbr_bvh_node *nodes [[buffer(1)]],
                       device const bm_pbr_tri *tris [[buffer(2)]],
                       device const bm_pbr_material *mats [[buffer(3)]],
                       device const bm_pbr_light *lights [[buffer(4)]],
                       device const float *tab [[buffer(5)]],
                       device const bm_pbr_gbuffer *gb [[buffer(6)]],
                       device float *rad [[buffer(7)]],
                       uint2 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = fc.row0 + gid.y;
    if (x >= fc.w || y >= fc.row1) return;
    const pscene s = mk_scene(fc, nodes, tris, mats, lights, tab);
    const uint pix = y * fc.w + x;
    put4(rad + pix * 4u, direct_pixel(&s, &fc, &gb[pix], pix));
}

kernel void pbr_restir_a(constant pbr_fc &fc [[buffer(0)]],
                         device const bm_pbr_bvh_node *nodes [[buffer(1)]],
                         device const bm_pbr_tri *tris [[buffer(2)]],
                         device const bm_pbr_material *mats [[buffer(3)]],
                         device const bm_pbr_light *lights [[buffer(4)]],
                         device const float *tab [[buffer(5)]],
                         device const bm_pbr_gbuffer *gb [[buffer(6)]],
                         device const bm_pbr_gbuffer *pgb [[buffer(7)]],
                         device const bm_pbr_reservoir *pres [[buffer(8)]],
                         device bm_pbr_reservoir *r1 [[buffer(9)]],
                         uint2 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = fc.lo + gid.y;
    if (x >= fc.w || y >= fc.hi) return;
    const pscene s = mk_scene(fc, nodes, tris, mats, lights, tab);
    r1[(y - fc.lo) * fc.w + x] = restir_a(&s, &fc, gb, pgb, pres, x, y);
}

kernel void pbr_restir_b(constant pbr_fc &fc [[buffer(0)]],
                         device const bm_pbr_bvh_node *nodes [[buffer(1)]],
                         device const bm_pbr_tri *tris [[buffer(2)]],
                         device const bm_pbr_material *mats [[buffer(3)]],
                         device const bm_pbr_light *lights [[buffer(4)]],
                         device const float *tab [[buffer(5)]],
                         device const bm_pbr_gbuffer *gb [[buffer(6)]],
                         device const bm_pbr_reservoir *r1 [[buffer(7)]],
                         device float *rad [[buffer(8)]],
                         device bm_pbr_reservoir *rout [[buffer(9)]],
                         uint2 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = fc.row0 + gid.y;
    if (x >= fc.w || y >= fc.row1) return;
    const pscene s = mk_scene(fc, nodes, tris, mats, lights, tab);
    const uint pix = y * fc.w + x;
    bm_pbr_reservoir ro;
    put4(rad + pix * 4u, restir_b(&s, &fc, gb, r1, x, y, &ro));
    rout[pix] = ro;
}

kernel void pbr_path(constant pbr_fc &fc [[buffer(0)]],
                     device const bm_pbr_bvh_node *nodes [[buffer(1)]],
                     device const bm_pbr_tri *tris [[buffer(2)]],
                     device const bm_pbr_material *mats [[buffer(3)]],
                     device const bm_pbr_light *lights [[buffer(4)]],
                     device const float *tab [[buffer(5)]],
                     device float *rad [[buffer(6)]],
                     uint2 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = fc.row0 + gid.y;
    if (x >= fc.w || y >= fc.row1) return;
    const pscene s = mk_scene(fc, nodes, tris, mats, lights, tab);
    put4(rad + (y * fc.w + x) * 4u, path_pixel(&s, &fc, x, y));
}

kernel void pbr_svgf_feat(constant pbr_fc &fc [[buffer(0)]],
                          device const bm_pbr_gbuffer *gb [[buffer(1)]],
                          device svgf_feat *ft [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = fc.lo + gid.y;
    if (x >= fc.w || y >= fc.hi) return;
    ft[(y - fc.lo) * fc.w + x] = svgf_feature(&fc, gb, x, y);
}

kernel void pbr_svgf_temporal(constant pbr_fc &fc [[buffer(0)]],
                              device const float *color [[buffer(1)]],
                              device const bm_pbr_gbuffer *gb [[buffer(2)]],
                              device const bm_pbr_gbuffer *pgb [[buffer(3)]],
                              device const bm_pbr_svgf_history *hin [[buffer(4)]],
                              device bm_pbr_svgf_history *tm [[buffer(5)]],
                              uint2 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = fc.lo + gid.y;
    if (x >= fc.w || y >= fc.hi) return;
    tm[(y - fc.lo) * fc.w + x] = svgf_temporal(&fc, color, gb, pgb, hin, x, y);
}

kernel void pbr_svgf_variance(constant pbr_fc &fc [[buffer(0)]],
                              device const svgf_feat *ft [[buffer(1)]],
                              device const bm_pbr_svgf_history *tm [[buffer(2)]],
                              device v4 *dst [[buffer(3)]],
                              device bm_pbr_svgf_history *hout [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = fc.lo + gid.y;
    if (x >= fc.w || y >= fc.hi) return;
    const uint i = (y - fc.lo) * fc.w + x;
    dst[i] = svgf_variance(&fc, ft, tm, x, y);
    if (y >= fc.row0 && y < fc.row1) {
        const uint pix = y * fc.w + x;
        for (uint k = 0u; k < 4u; k++) hout[pix].moments[k] = tm[i].moments[k];
    }
}

kernel void pbr_svgf_atrous(constant pbr_fc &fc [[buffer(0)]],
                            device const svgf_feat *ft [[buffer(1)]],
                            device const v4 *src [[buffer(2)]],
                            device v4 *dst [[buffer(3)]],
                            device bm_pbr_svgf_history *hout [[buffer(4)]],
                            device float *out [[buffer(5)]],
                            constant uint &level [[buffer(6)]],
                            uint2 gid [[thread_position_in_grid]])
{
    const uint x = gid.x;
    const uint y = fc.lo + gid.y;
    if (x >= fc.w || y >= fc.hi) return;
    const uint i = (y - fc.lo) * fc.w + x;
    const v4 c = svgf_atrous(&fc, ft, src, x, y);
    dst[i] = c;
    if (y < fc.row0 || y >= fc.row1) return;
    const uint pix = y * fc.w + x;
    if (level == 0u) {
        hout[pix].color[0] = c.x;
        hout[pix].color[1] = c.y;
        hout[pix].color[2] = c.z;
        hout[pix].color[3] = 1.0f;
    }
    if (level + 1u == fc.levels) put4(out + pix * 4u, v4m(c.x, c.y, c.z, ft[i].hit));
}

typedef struct lb_meta {
    float cmin[3];
    float ext;
    float scale[3];
    uint err;
} lb_meta;

typedef struct lb_part {
    float cmn[3];
    uint err;
    float cmx[3];
    float pad0;
    float vmn[3];
    float pad1;
    float vmx[3];
    float pad2;
} lb_part;

typedef struct lb_param {
    uint n;
    uint ntg;
    uint num_tiles;
    uint tiles_per_chunk;
    uint num_chunks;
    uint shift;
    uint gen_idx;
    uint has_mat;
} lb_param;

constant uint LB_TILE = 4096u;

static inline bool lb_ok(float3 a)
{
    return isfinite(a.x) && isfinite(a.y) && isfinite(a.z) &&
           fabs(a.x) <= BM_PBR_COORD_MAX && fabs(a.y) <= BM_PBR_COORD_MAX &&
           fabs(a.z) <= BM_PBR_COORD_MAX;
}

static inline void lb_load(device const float *tri, uint i, thread float3 &a,
                           thread float3 &b, thread float3 &c)
{
    const ulong o = ulong(i) * 9ul;
    a = float3(tri[o], tri[o + 1ul], tri[o + 2ul]);
    b = float3(tri[o + 3ul], tri[o + 4ul], tri[o + 5ul]);
    c = float3(tri[o + 6ul], tri[o + 7ul], tri[o + 8ul]);
}

kernel void pbr_lb_bounds(device const float *tri [[buffer(0)]],
                          device lb_part *part [[buffer(1)]],
                          constant lb_param &p [[buffer(2)]],
                          uint tgid [[threadgroup_position_in_grid]],
                          uint lid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint sgl [[thread_index_in_simdgroup]])
{
    threadgroup float3 s_cmn[8];
    threadgroup float3 s_cmx[8];
    threadgroup float3 s_vmn[8];
    threadgroup float3 s_vmx[8];
    threadgroup uint s_err[8];
    const uint r0 = uint((ulong(tgid) * ulong(p.n)) / ulong(p.ntg));
    const uint r1 = uint((ulong(tgid + 1u) * ulong(p.n)) / ulong(p.ntg));
    float3 cmn = float3(3.0e38f);
    float3 cmx = float3(-3.0e38f);
    float3 vmn = float3(3.0e38f);
    float3 vmx = float3(-3.0e38f);
    uint err = 0u;
    for (uint i = r0 + lid; i < r1; i += 256u) {
        float3 a;
        float3 b;
        float3 c;
        lb_load(tri, i, a, b, c);
        if (!lb_ok(a) || !lb_ok(b) || !lb_ok(c)) {
            err = 1u;
            continue;
        }
        const float3 tl = fmin(a, fmin(b, c));
        const float3 th = fmax(a, fmax(b, c));
        const float3 ce = 0.5f * (tl + th);
        cmn = fmin(cmn, ce);
        cmx = fmax(cmx, ce);
        vmn = fmin(vmn, tl);
        vmx = fmax(vmx, th);
    }
    cmn = float3(simd_min(cmn.x), simd_min(cmn.y), simd_min(cmn.z));
    cmx = float3(simd_max(cmx.x), simd_max(cmx.y), simd_max(cmx.z));
    vmn = float3(simd_min(vmn.x), simd_min(vmn.y), simd_min(vmn.z));
    vmx = float3(simd_max(vmx.x), simd_max(vmx.y), simd_max(vmx.z));
    err = simd_or(err);
    if (sgl == 0u) {
        s_cmn[sg] = cmn;
        s_cmx[sg] = cmx;
        s_vmn[sg] = vmn;
        s_vmx[sg] = vmx;
        s_err[sg] = err;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid != 0u) return;
    for (uint k = 1u; k < 8u; k++) {
        cmn = fmin(cmn, s_cmn[k]);
        cmx = fmax(cmx, s_cmx[k]);
        vmn = fmin(vmn, s_vmn[k]);
        vmx = fmax(vmx, s_vmx[k]);
        err |= s_err[k];
    }
    cmn = fmin(cmn, s_cmn[0]);
    cmx = fmax(cmx, s_cmx[0]);
    vmn = fmin(vmn, s_vmn[0]);
    vmx = fmax(vmx, s_vmx[0]);
    err |= s_err[0];
    device lb_part *o = &part[tgid];
    o->cmn[0] = cmn.x;
    o->cmn[1] = cmn.y;
    o->cmn[2] = cmn.z;
    o->cmx[0] = cmx.x;
    o->cmx[1] = cmx.y;
    o->cmx[2] = cmx.z;
    o->vmn[0] = vmn.x;
    o->vmn[1] = vmn.y;
    o->vmn[2] = vmn.z;
    o->vmx[0] = vmx.x;
    o->vmx[1] = vmx.y;
    o->vmx[2] = vmx.z;
    o->err = err;
}

kernel void pbr_lb_fin(device const lb_part *part [[buffer(0)]],
                       device lb_meta *meta [[buffer(1)]],
                       constant lb_param &p [[buffer(2)]],
                       uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    float3 cmn = float3(3.0e38f);
    float3 cmx = float3(-3.0e38f);
    float3 vmn = float3(3.0e38f);
    float3 vmx = float3(-3.0e38f);
    uint err = 0u;
    for (uint i = 0u; i < p.ntg; i++) {
        device const lb_part *q = &part[i];
        cmn = fmin(cmn, float3(q->cmn[0], q->cmn[1], q->cmn[2]));
        cmx = fmax(cmx, float3(q->cmx[0], q->cmx[1], q->cmx[2]));
        vmn = fmin(vmn, float3(q->vmn[0], q->vmn[1], q->vmn[2]));
        vmx = fmax(vmx, float3(q->vmx[0], q->vmx[1], q->vmx[2]));
        err |= q->err;
    }
    const float3 ve = vmx - vmn;
    const float ext = fmax(fmax(fmax(0.0f, ve.x), ve.y), ve.z);
    const float3 ce = cmx - cmn;
    meta->cmin[0] = cmn.x;
    meta->cmin[1] = cmn.y;
    meta->cmin[2] = cmn.z;
    meta->ext = ext;
    meta->scale[0] = (ce.x > 0.0f && isfinite(ce.x)) ? ce.x : 0.0f;
    meta->scale[1] = (ce.y > 0.0f && isfinite(ce.y)) ? ce.y : 0.0f;
    meta->scale[2] = (ce.z > 0.0f && isfinite(ce.z)) ? ce.z : 0.0f;
    meta->err = err;
}

static inline uint lb_expand(uint v)
{
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

static inline uint lb_q(float c, float cmin, float ext)
{
    if (!(ext > 0.0f)) return 0u;
    const float t = ((c - cmin) / ext) * 1023.0f;
    return uint(fmin(fmax(t, 0.0f), 1023.0f));
}

kernel void pbr_lb_morton(device const float *tri [[buffer(0)]],
                          device const lb_meta *meta [[buffer(1)]],
                          device uint *keys [[buffer(2)]],
                          constant lb_param &p [[buffer(3)]],
                          uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    float3 a;
    float3 b;
    float3 c;
    lb_load(tri, i, a, b, c);
    const float3 ce = 0.5f * (fmin(a, fmin(b, c)) + fmax(a, fmax(b, c)));
    keys[i] = (lb_expand(lb_q(ce.x, meta->cmin[0], meta->scale[0])) << 2) |
              (lb_expand(lb_q(ce.y, meta->cmin[1], meta->scale[1])) << 1) |
              lb_expand(lb_q(ce.z, meta->cmin[2], meta->scale[2]));
}

kernel void pbr_lb_hist(device const uint *in_k [[buffer(0)]],
                        device uint *th [[buffer(1)]],
                        constant lb_param &p [[buffer(2)]],
                        uint tid [[threadgroup_position_in_grid]],
                        uint lid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint h[512];
    atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);
    atomic_store_explicit(&h[256u + lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bank = (lid & 1u) * 256u;
    const uint base = tid * LB_TILE;
    const uint end = min(base + LB_TILE, p.n);
    for (uint i = base + lid; i < end; i += 256u) {
        const uint k = in_k[i];
        atomic_fetch_add_explicit(&h[bank + ((k >> p.shift) & 0xFFu)], 1u,
                                  memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    th[tid * 256u + lid] = atomic_load_explicit(&h[lid], memory_order_relaxed) +
                           atomic_load_explicit(&h[256u + lid], memory_order_relaxed);
}

kernel void pbr_lb_scan_chunks(device uint *th [[buffer(0)]],
                               device uint *cs [[buffer(1)]],
                               constant lb_param &p [[buffer(2)]],
                               uint ch [[threadgroup_position_in_grid]],
                               uint lid [[thread_index_in_threadgroup]])
{
    const uint t0 = ch * p.tiles_per_chunk;
    const uint t1 = min(t0 + p.tiles_per_chunk, p.num_tiles);
    uint run = 0u;
    for (uint t = t0; t < t1; t++) {
        const uint idx = t * 256u + lid;
        const uint c = th[idx];
        th[idx] = run;
        run += c;
    }
    cs[ch * 256u + lid] = run;
}

kernel void pbr_lb_scan_global(device uint *cs [[buffer(0)]],
                               constant lb_param &p [[buffer(1)]],
                               uint lid [[thread_index_in_threadgroup]])
{
    threadgroup uint st[8];
    uint sum = 0u;
    for (uint ch = 0u; ch < p.num_chunks; ch++) {
        const uint idx = ch * 256u + lid;
        const uint c = cs[idx];
        cs[idx] = sum;
        sum += c;
    }
    const uint sg = lid >> 5;
    const uint ln = lid & 31u;
    const uint sg_pre = simd_prefix_exclusive_sum(sum);
    if (ln == 31u) st[sg] = sg_pre + sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint x = ln < 8u ? st[ln] : 0u;
        const uint xp = simd_prefix_exclusive_sum(x);
        if (ln < 8u) st[ln] = xp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint doff = st[sg] + sg_pre;
    for (uint ch = 0u; ch < p.num_chunks; ch++) cs[ch * 256u + lid] += doff;
}

static inline ushort lb_rank(uint gidx, uint n, device const uint *in_k,
                             device const uint *in_v, uint gen, uint shift,
                             thread uint &ko, thread uint &vo,
                             threadgroup ushort *sg_hist, uint sg, uint lt_mask)
{
    const bool valid = gidx < n;
    const uint kv = valid ? in_k[gidx] : 0u;
    const uint vv = valid ? (gen != 0u ? gidx : in_v[gidx]) : 0u;
    ko = kv;
    vo = vv;
    const uint dig = (kv >> shift) & 0xFFu;
    uint eq = uint((simd_vote::vote_t)simd_ballot(valid));
    for (uint b = 0u; b < 8u; b++) {
        const uint bit = (dig >> b) & 1u;
        const uint bal = uint((simd_vote::vote_t)simd_ballot(bit != 0u));
        eq &= bit != 0u ? bal : ~bal;
    }
    const uint pre = popcount(eq & lt_mask);
    const ushort bc = valid ? sg_hist[sg * 256u + dig] : ushort(0);
    const ushort r = ushort(bc + ushort(pre));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (valid && pre == 0u) sg_hist[sg * 256u + dig] = ushort(bc + ushort(popcount(eq)));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

kernel void pbr_lb_scatter(device const uint *in_k [[buffer(0)]],
                           device const uint *in_v [[buffer(1)]],
                           device uint *out_k [[buffer(2)]],
                           device uint *out_v [[buffer(3)]],
                           device const uint *th [[buffer(4)]],
                           device const uint *cs [[buffer(5)]],
                           constant lb_param &p [[buffer(6)]],
                           uint tid [[threadgroup_position_in_grid]],
                           uint lid [[thread_index_in_threadgroup]])
{
    threadgroup ushort sg_hist[2048];
    threadgroup ushort bin_off[256];
    threadgroup uint g_off[256];
    threadgroup uint base_off[256];
    threadgroup uint smem_k[2048];
    threadgroup uint smem_v[2048];
    threadgroup uint st[8];
    const uint ch = tid / p.tiles_per_chunk;
    g_off[lid] = cs[ch * 256u + lid] + th[tid * 256u + lid];
    const uint sg = lid >> 5;
    const uint ln = lid & 31u;
    const uint lt_mask = (1u << ln) - 1u;
    const uint tile_base = tid * LB_TILE;
    for (uint sub = 0u; sub < 2u; sub++) {
        const uint sub_base = tile_base + sub * 2048u;
        if (sub_base >= p.n) break;
        for (uint i = 0u; i < 8u; i++) sg_hist[i * 256u + lid] = ushort(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_base = sub_base + sg * 256u;
        uint ks[8];
        uint vs[8];
        ushort rs[8];
        for (uint e = 0u; e < 8u; e++) {
            rs[e] = lb_rank(sg_base + e * 32u + ln, p.n, in_k, in_v, p.gen_idx, p.shift,
                            ks[e], vs[e], sg_hist, sg, lt_mask);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ushort run = ushort(0);
        for (uint s = 0u; s < 8u; s++) {
            const ushort c = sg_hist[s * 256u + lid];
            sg_hist[s * 256u + lid] = run;
            run = ushort(run + c);
        }
        const uint sp = simd_prefix_exclusive_sum(uint(run));
        if (ln == 31u) st[sg] = sp + uint(run);
        bin_off[lid] = ushort(sp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint x = ln < 8u ? st[ln] : 0u;
            const uint xp = simd_prefix_exclusive_sum(x);
            if (ln < 8u) st[ln] = xp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint bo = st[sg] + uint(bin_off[lid]);
        bin_off[lid] = ushort(bo);
        const uint go = g_off[lid];
        base_off[lid] = go - bo;
        g_off[lid] = go + uint(run);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = 0u; e < 8u; e++) {
            if (sg_base + e * 32u + ln < p.n) {
                const uint d = (ks[e] >> p.shift) & 0xFFu;
                const uint pos = uint(bin_off[d]) + uint(sg_hist[sg * 256u + d]) + uint(rs[e]);
                smem_k[pos] = ks[e];
                smem_v[pos] = vs[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint valid_n = min(2048u, p.n - sub_base);
        for (uint e = 0u; e < 8u; e++) {
            const uint idx = e * 256u + lid;
            if (idx < valid_n) {
                const uint kv = smem_k[idx];
                const uint dst = base_off[(kv >> p.shift) & 0xFFu] + idx;
                out_k[dst] = kv;
                out_v[dst] = smem_v[idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline int lb_delta(device const uint *codes, int n, int i, uint ki, int j)
{
    if (j < 0 || j >= n) return -1;
    const uint kj = codes[j];
    if (ki == kj) return 32 + int(clz(uint(i) ^ uint(j)));
    return int(clz(ki ^ kj));
}

kernel void pbr_lb_topo(device const uint *codes [[buffer(0)]],
                        device bm_pbr_bvh_node *nodes [[buffer(1)]],
                        device uint *lp [[buffer(2)]],
                        device uint *np [[buffer(3)]],
                        device uint *visit [[buffer(4)]],
                        constant lb_param &p [[buffer(5)]],
                        uint ui [[thread_position_in_grid]])
{
    if (ui + 1u >= p.n) return;
    visit[ui] = 0u;
    const int n = int(p.n);
    const int i = int(ui);
    const uint ki = codes[i];
    const int d = (lb_delta(codes, n, i, ki, i + 1) - lb_delta(codes, n, i, ki, i - 1)) >= 0 ? 1 : -1;
    const int d_min = lb_delta(codes, n, i, ki, i - d);
    int l_max = 2;
    while (lb_delta(codes, n, i, ki, i + l_max * d) > d_min) l_max <<= 1;
    int l = 0;
    for (int t = l_max >> 1; t >= 1; t >>= 1) {
        if (lb_delta(codes, n, i, ki, i + (l + t) * d) > d_min) l += t;
    }
    const int j = i + l * d;
    const int d_node = lb_delta(codes, n, i, ki, j);
    int s_lo = 0;
    int s_hi = l;
    while (s_hi - s_lo > 1) {
        const int mid = s_lo + ((s_hi - s_lo) >> 1);
        if (lb_delta(codes, n, i, ki, i + mid * d) > d_node) {
            s_lo = mid;
        } else {
            s_hi = mid;
        }
    }
    const int gamma = i + s_lo * d + (d < 0 ? -1 : 0);
    const int first = min(i, j);
    const int last = max(i, j);
    device bm_pbr_bvh_node *nd = &nodes[ui];
    nd->left = uint(gamma);
    nd->right = uint(gamma + 1);
    if (first == gamma) {
        lp[gamma] = ui << 1;
        nd->lcount = 1u;
    } else {
        np[gamma] = ui << 1;
        nd->lcount = 0u;
    }
    if (last == gamma + 1) {
        lp[gamma + 1] = (ui << 1) | 1u;
        nd->rcount = 1u;
    } else {
        np[gamma + 1] = (ui << 1) | 1u;
        nd->rcount = 0u;
    }
    if (ui == 0u) np[0] = 0xFFFFFFFFu;
}

kernel void pbr_lb_refit(device const float *tri [[buffer(0)]],
                         device const uint *mat [[buffer(1)]],
                         device const uint *vals [[buffer(2)]],
                         device const uint *lp [[buffer(3)]],
                         device const uint *np [[buffer(4)]],
                         device coherent(device) uint *nu [[buffer(5)]],
                         device atomic_uint *visit [[buffer(6)]],
                         device bm_pbr_tri *otris [[buffer(7)]],
                         device uint *perm [[buffer(8)]],
                         device const lb_meta *meta [[buffer(9)]],
                         constant lb_param &p [[buffer(10)]],
                         uint k [[thread_position_in_grid]])
{
    if (k >= p.n) return;
    const uint orig = p.n == 1u ? 0u : vals[k];
    float3 a;
    float3 b;
    float3 c;
    lb_load(tri, orig, a, b, c);
    bm_pbr_tri t;
    t.v0[0] = a.x;
    t.v0[1] = a.y;
    t.v0[2] = a.z;
    t.id = orig;
    t.e1[0] = b.x - a.x;
    t.e1[1] = b.y - a.y;
    t.e1[2] = b.z - a.z;
    t.mat = p.has_mat != 0u ? mat[orig] : 0u;
    t.e2[0] = c.x - a.x;
    t.e2[1] = c.y - a.y;
    t.e2[2] = c.z - a.z;
    t.pad = 0u;
    otris[k] = t;
    perm[k] = orig;
    const float ext = meta->ext;
    const float3 tl = fmin(a, fmin(b, c));
    const float3 th = fmax(a, fmax(b, c));
    float3 mn = tl - (fabs(tl) + ext) * 4.76837158203125e-7f;
    float3 mx = th + (fabs(th) + ext) * 4.76837158203125e-7f;
    if (p.n == 1u) {
        nu[0] = as_type<uint>(mn.x);
        nu[1] = as_type<uint>(mn.y);
        nu[2] = as_type<uint>(mn.z);
        nu[3] = 0u;
        nu[4] = as_type<uint>(mx.x);
        nu[5] = as_type<uint>(mx.y);
        nu[6] = as_type<uint>(mx.z);
        nu[7] = 1u;
        for (uint q = 8u; q < 16u; q++) nu[q] = 0u;
        nu[11] = 0xFFFFFFFFu;
        return;
    }
    uint cur = lp[k];
    while (cur != 0xFFFFFFFFu) {
        const uint pn = cur >> 1;
        const ulong base = ulong(pn) * 16ul;
        const ulong omn = (cur & 1u) == 0u ? base : base + 8ul;
        const ulong smn = (cur & 1u) == 0u ? base + 8ul : base;
        nu[omn] = as_type<uint>(mn.x);
        nu[omn + 1ul] = as_type<uint>(mn.y);
        nu[omn + 2ul] = as_type<uint>(mn.z);
        nu[omn + 4ul] = as_type<uint>(mx.x);
        nu[omn + 5ul] = as_type<uint>(mx.y);
        nu[omn + 6ul] = as_type<uint>(mx.z);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit(&visit[pn], 1u, memory_order_relaxed);
        if (prev == 0u) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const float3 sn = float3(as_type<float>(nu[smn]), as_type<float>(nu[smn + 1ul]),
                                 as_type<float>(nu[smn + 2ul]));
        const float3 sx = float3(as_type<float>(nu[smn + 4ul]), as_type<float>(nu[smn + 5ul]),
                                 as_type<float>(nu[smn + 6ul]));
        mn = fmin(mn, sn);
        mx = fmax(mx, sx);
        cur = np[pn];
    }
}
);

static NSString *pbr_msl_source(void)
{
    char head[4096];
    snprintf(head, sizeof head,
             "#include <metal_stdlib>\n"
             "using namespace metal;\n"
             "#pragma clang fp contract(off)\n"
             "#define INLINE static inline\n"
             "#define DEV device const\n"
             "#define TH thread\n"
             "#define CST constant\n"
             "#define GCONST constant\n"
             "#define FMA(a, b, c) fma((a), (b), (c))\n"
             "#define SQRT(a) precise::sqrt(a)\n"
             "#define FLOOR(a) floor(a)\n"
             "#define FABS(a) fabs(a)\n"
             "#define FMIN(a, b) fmin((a), (b))\n"
             "#define FMAX(a, b) fmax((a), (b))\n"
             "#define ISFINITE(a) isfinite(a)\n"
             "#define MULHI(a, b) mulhi((uint)(a), (uint)(b))\n"
             "#define BITS2F(u) as_type<float>((uint)(u))\n"
             "#define F2BITS(f) as_type<uint>((float)(f))\n"
             "#define BM_PBR_INVALID %uu\n"
             "#define BM_PBR_MAX_DEPTH %uu\n"
             "#define BM_PBR_LAMBERT %uu\n"
             "#define BM_PBR_GGX %uu\n"
             "#define BM_PBR_MIRROR %uu\n"
             "#define BM_PBR_MAT_MULTISCATTER %uu\n"
             "#define BM_PBR_MIS %uu\n"
             "#define BM_PBR_BSDF_ONLY %uu\n"
             "#define BM_PBR_NEE_ONLY %uu\n"
             "#define BM_PBR_VIEW_JITTER %uu\n"
             "#define BM_PBR_COORD_MAX %.9ef\n"
             "#define BM_PBR_MIN_ROUGHNESS %.9ef\n",
             (unsigned)BM_PBR_INVALID, (unsigned)BM_PBR_MAX_DEPTH,
             (unsigned)BM_PBR_LAMBERT, (unsigned)BM_PBR_GGX,
             (unsigned)BM_PBR_MIRROR, (unsigned)BM_PBR_MAT_MULTISCATTER,
             (unsigned)BM_PBR_MIS, (unsigned)BM_PBR_BSDF_ONLY,
             (unsigned)BM_PBR_NEE_ONLY, (unsigned)BM_PBR_VIEW_JITTER,
             (double)BM_PBR_COORD_MAX, (double)BM_PBR_MIN_ROUGHNESS);
    return [NSString stringWithFormat:@"%s\n%s\n%s\n%s\n", head, kPbrMslTypes,
                                      bm_pbr_shared_msl(), kPbrMslKernels];
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// The region [off, off + need) lies in buf, starts on a 4-byte boundary and
// stays below 4 GiB, the reach of the kernels' 32-bit element indices.
static inline int check_range(id<MTLBuffer> buf, id<MTLDevice> dev, size_t off,
                              uint64_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > (uint64_t)(buf.length - off)) return 0;
    if (need > (uint64_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, uint64_t a_len,
                               id<MTLBuffer> b, size_t b_off, uint64_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    if (a_off < b_off) return (uint64_t)(b_off - a_off) < a_len;
    return (uint64_t)(a_off - b_off) < b_len;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Rows whose multiples put a row boundary on a 128-byte line.
static uint64_t cacheline_step_u64(uint64_t row_bytes)
{
    const uint64_t r = row_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    return (a / gcd_u64(a, b)) * b;
}

static uint64_t mix_key(uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    uint64_t h = a * 0x9e3779b97f4a7c15ull;
    h ^= (b + 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2));
    h ^= (c + 0x94d049bb133111ebull + (h << 6) + (h >> 2));
    h ^= (d + 0x517cc1b727220a95ull + (h << 6) + (h >> 2));
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

typedef struct gbind {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
} gbind;

static inline gbind gb_make(id<MTLBuffer> b, size_t off)
{
    gbind g;
    g.buf = b;
    g.off = off;
    return g;
}

static inline void *host_ptr(id<MTLBuffer> b, size_t off)
{
    if (b == nil || is_private_buf(b)) return NULL;
    return (uint8_t *)b.contents + off;
}

// ---------------------------------------------------------------------------
// Per-device pipeline cache with the GGX albedo table
// ---------------------------------------------------------------------------

enum {
    PSO_PRIMARY,
    PSO_DIRECT,
    PSO_RESTIR_A,
    PSO_RESTIR_B,
    PSO_PATH,
    PSO_SVGF_FEAT,
    PSO_SVGF_TEMPORAL,
    PSO_SVGF_VARIANCE,
    PSO_SVGF_ATROUS,
    PSO_LB_BOUNDS,
    PSO_LB_FIN,
    PSO_LB_MORTON,
    PSO_LB_HIST,
    PSO_LB_SCAN_CHUNKS,
    PSO_LB_SCAN_GLOBAL,
    PSO_LB_SCATTER,
    PSO_LB_TOPO,
    PSO_LB_REFIT,
    PSO_COUNT
};

static const char *const kPsoNames[PSO_COUNT] = {
    "pbr_primary",       "pbr_direct",        "pbr_restir_a",
    "pbr_restir_b",      "pbr_path",          "pbr_svgf_feat",
    "pbr_svgf_temporal", "pbr_svgf_variance", "pbr_svgf_atrous",
    "pbr_lb_bounds",     "pbr_lb_fin",        "pbr_lb_morton",
    "pbr_lb_hist",       "pbr_lb_scan_chunks", "pbr_lb_scan_global",
    "pbr_lb_scatter",    "pbr_lb_topo",       "pbr_lb_refit"};

typedef struct pbr_cache {
    uint64_t registry_id;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[PSO_COUNT];
    id<MTLBuffer> tab;
    id<MTLBuffer> dummy;
    struct pbr_cache *next;
} pbr_cache;

static pthread_mutex_t g_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static pbr_cache *g_cache_head = NULL;

static void free_pbr_cache(pbr_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < PSO_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->tab = nil;
    c->dummy = nil;
    free(c);
}

static __attribute__((destructor)) void pbr_gpu_cache_cleanup(void)
{
    pthread_mutex_lock(&g_cache_lock);
    pbr_cache *c = g_cache_head;
    g_cache_head = NULL;
    while (c != NULL) {
        pbr_cache *next = c->next;
        free_pbr_cache(c);
        c = next;
    }
    pthread_mutex_unlock(&g_cache_lock);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib,
                                            const char *name, char *msg,
                                            size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "missing Metal kernel %s", name);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "PSO %s failed: %s", name,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static pbr_cache *get_or_build_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_cache_lock);
    for (pbr_cache *it = g_cache_head; it != NULL; it = it->next) {
        if (it->registry_id == rid) {
            pthread_mutex_unlock(&g_cache_lock);
            return it;
        }
    }
    pthread_mutex_unlock(&g_cache_lock);

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_2;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:pbr_msl_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "pbr MSL compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String : "unknown");
        }
        return NULL;
    }
    pbr_cache *c = (pbr_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msg_sz, "out of memory for pbr pipeline cache");
        return NULL;
    }
    c->registry_id = rid;
    c->lib = lib;
    for (int i = 0; i < PSO_COUNT; i++) {
        c->pso[i] = make_pso(dev, lib, kPsoNames[i], msg, msg_sz);
        if (c->pso[i] == nil) {
            free_pbr_cache(c);
            return NULL;
        }
    }
    for (int i = PSO_LB_BOUNDS; i < PSO_COUNT; i++) {
        if (c->pso[i].maxTotalThreadsPerThreadgroup < 256u) {
            set_msg(msg, msg_sz, "pbr BVH kernels need 256-thread threadgroups");
            free_pbr_cache(c);
            return NULL;
        }
    }
    if (c->pso[PSO_LB_BOUNDS].threadExecutionWidth != 32u ||
        c->pso[PSO_LB_SCAN_GLOBAL].threadExecutionWidth != 32u ||
        c->pso[PSO_LB_SCATTER].threadExecutionWidth != 32u) {
        set_msg(msg, msg_sz, "pbr BVH radix kernels need 32-wide simdgroups");
        free_pbr_cache(c);
        return NULL;
    }
    for (int i = 0; i < PSO_LB_BOUNDS; i++) {
        if (c->pso[i].maxTotalThreadsPerThreadgroup < 64u) {
            set_msg(msg, msg_sz, "pbr kernels need 64-thread threadgroups");
            free_pbr_cache(c);
            return NULL;
        }
    }
    c->tab = [dev newBufferWithBytes:bm_pbr_ggx_table()
                              length:(NSUInteger)bm_pbr_ggx_table_len() * sizeof(float)
                             options:MTLResourceStorageModeShared];
    c->dummy = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
    if (c->tab == nil || c->dummy == nil) {
        set_msg(msg, msg_sz, "failed to allocate pbr tables");
        free_pbr_cache(c);
        return NULL;
    }
    memset(c->dummy.contents, 0, 256u);

    pthread_mutex_lock(&g_cache_lock);
    for (pbr_cache *it = g_cache_head; it != NULL; it = it->next) {
        if (it->registry_id == rid) {
            pthread_mutex_unlock(&g_cache_lock);
            free_pbr_cache(c);
            return it;
        }
    }
    c->next = g_cache_head;
    g_cache_head = c;
    pthread_mutex_unlock(&g_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent scratch pool (no completion handlers)
// ---------------------------------------------------------------------------

enum {
    SC_R1 = 0,    // first-pass reservoirs over the halo rows
    SC_FT = 1,    // SVGF features over the halo rows
    SC_TM = 2,    // SVGF temporal history, then the second colour buffer
    SC_IA = 3,    // SVGF colour and variance
    SC_PART = 4,  // BVH bound partials
    SC_K0 = 5,    // radix keys
    SC_K1 = 6,
    SC_V0 = 7,    // radix values
    SC_V1 = 8,
    SC_TH = 9,    // tile digit histograms
    SC_CS = 10,   // chunk digit sums
    SC_LP = 11,   // leaf parents
    SC_NP = 12,   // node parents
    SC_VISIT = 13,
    SC_PRIV_N = 14
};

@interface BmPbrScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_N];
    id<MTLBuffer> _meta;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmPbrScratch
@end

static id<MTLBuffer> ensure_priv(BmPbrScratch *sc, id<MTLDevice> dev, int slot,
                                 uint64_t bytes)
{
    if (bytes < 256u) bytes = 256u;
    if (sc->_priv[slot] != nil && sc->_priv[slot].length >= bytes) {
        return sc->_priv[slot];
    }
    sc->_priv[slot] = nil;
    sc->_priv[slot] = [dev newBufferWithLength:(NSUInteger)bytes
                                       options:MTLResourceStorageModePrivate];
    return sc->_priv[slot];
}

static id<MTLBuffer> ensure_meta(BmPbrScratch *sc, id<MTLDevice> dev)
{
    if (sc->_meta != nil) return sc->_meta;
    sc->_meta = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
    return sc->_meta;
}

@interface BmPbrScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmPbrScratch *> *_slots;
}
- (BmPbrScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmPbrScratch *)sc;
@end

@implementation BmPbrScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:8u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmPbrScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmPbrScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmPbrScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmPbrScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmPbrScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle lifecycle and shape-keyed HETERO calibration
// ---------------------------------------------------------------------------

typedef struct pbr_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    uint32_t probe_shift;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double split_wall_ns;
    double alone_wall_ns;
} pbr_hetero_state;

struct bm_gpu_pbr {
    bm_pbr_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    pbr_cache *cache;
    BmPbrScratch *sync_scratch;
    BmPbrScratchPool *encode_pool;
    float user_split_frac;
    pbr_hetero_state hetero[PBR_OP_N];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_pbr *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + PBR_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_pbr *eng, id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        const CFTimeInterval gs = cb.GPUStartTime;
        const CFTimeInterval ge = cb.GPUEndTime;
        *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        return BM_OK;
    }
    const uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(eng, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) return BM_ERR_GPU;
    return st;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * PBR_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = PBR_HETERO_RATE_WEIGHT * cur + (1.0 - PBR_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > PBR_HETERO_OH_CAP_NS) ns = PBR_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static uint32_t hetero_recal_due(const pbr_hetero_state *tr)
{
    const uint32_t mask = (PBR_HETERO_RECAL_CALLS << tr->probe_shift) - 1u;
    return (tr->calls & mask) == 0u ? 1u : 0u;
}

// CPU-alone wall time of a call: measured when the CPU has run whole calls of
// this shape, otherwise predicted from the CPU rate.
static double hetero_alone_ns(const pbr_hetero_state *tr, double total_work)
{
    if (tr->alone_wall_ns > 0.0) return tr->alone_wall_ns;
    return tr->cpu_rate > 0.0 ? total_work / tr->cpu_rate : 0.0;
}

// Fastest recent wall time: a faster call resets it and a slower one raises
// it by at most PBR_HETERO_WALL_CREEP.
static void update_wall(double *slot, uint64_t ns)
{
    const double x = (double)ns;
    if (*slot <= 0.0 || x < *slot) {
        *slot = x;
    } else {
        const double up = *slot * PBR_HETERO_WALL_CREEP;
        *slot = x < up ? x : up;
    }
}

// Halfway between recalibrations, a split call whose lead over the CPU-alone
// estimate is narrow runs on the CPU alone to measure it.
static int hetero_alone_probe_due(const bm_gpu_pbr *eng, uint32_t op,
                                  uint64_t key, double total_work)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const pbr_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key || tr->calls < PBR_HETERO_CAL_CALLS || tr->split_wall_ns <= 0.0) {
        return 0;
    }
    if ((tr->calls & (PBR_HETERO_RECAL_CALLS - 1u)) != PBR_HETERO_RECAL_CALLS / 2u) {
        return 0;
    }
    return tr->split_wall_ns > PBR_HETERO_CLEAR_WIN * hetero_alone_ns(tr, total_work) ? 1 : 0;
}

static pbr_hetero_state *hetero_slot(bm_gpu_pbr *eng, uint32_t op, uint64_t key)
{
    pbr_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
    }
    return tr;
}

static int want_hetero_cal_wait(bm_gpu_pbr *eng, uint32_t op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const pbr_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < PBR_HETERO_CAL_CALLS || tr->recal != 0u) ? 1 : 0;
}

static double hetero_choose_frac(bm_gpu_pbr *eng, uint32_t op, uint64_t key,
                                 double total_work, double halo_frac,
                                 double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    if (halo_frac >= 0.45) return 1.0;
    pbr_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        double f0 = init_frac;
        if (f0 + halo_frac > 0.95) f0 = 0.95 - halo_frac;
        if (f0 < PBR_HETERO_MIN_FRAC) f0 = PBR_HETERO_MIN_FRAC;
        tr->gpu_frac = f0;
        return f0;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0 && total_work > 0.0) {
        const double num = (1.0 + halo_frac) / tr->cpu_rate -
                           halo_frac / tr->gpu_rate -
                           tr->gpu_launch_ns / total_work;
        const double den = 1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate;
        double f = den > 0.0 ? num / den : init_frac;
        // A share below the floor gains little and pays the GPU's latency in
        // full, and a split whose wall time does not beat the CPU alone has
        // costs the rate model misses: run on the CPU and re-probe at
        // recalibration, doubling the interval each time the CPU wins.
        if (f < PBR_HETERO_MIN_FRAC ||
            (tr->split_wall_ns > 0.0 &&
             tr->split_wall_ns >= hetero_alone_ns(tr, total_work))) {
            if (tr->recal != 0u) {
                if (tr->probe_shift < PBR_HETERO_PROBE_SHIFT_MAX) tr->probe_shift++;
                if (f < PBR_HETERO_MIN_FRAC) f = PBR_HETERO_MIN_FRAC;
                if (f > PBR_HETERO_MAX_FRAC) f = PBR_HETERO_MAX_FRAC;
                tr->gpu_frac = f;
                return f;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        // When halo + GPU share covers almost the whole frame, GPU alone
        // avoids duplicate halo work on the CPU while keeping recalibration
        // probes active.
        if (f + halo_frac >= 0.985) {
            if (tr->recal != 0u) {
                if (tr->probe_shift < PBR_HETERO_PROBE_SHIFT_MAX) tr->probe_shift++;
                double fp = 0.95 - halo_frac;
                if (fp < PBR_HETERO_MIN_FRAC) fp = PBR_HETERO_MIN_FRAC;
                if (fp > PBR_HETERO_MAX_FRAC) fp = PBR_HETERO_MAX_FRAC;
                tr->gpu_frac = fp;
                return fp;
            }
            tr->gpu_frac = 1.0;
            return 1.0;
        }
        tr->probe_shift = 0u;
        if (f > PBR_HETERO_MAX_FRAC) f = PBR_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= PBR_HETERO_HYSTERESIS) tr->gpu_frac = f;
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb, uint64_t wall,
                                      uint64_t gns, uint64_t cpu_ns)
{
    if (wall > cpu_ns + 5000ull && wall > gns) return wall - gns;
    if (cb.GPUStartTime > cb.kernelStartTime && cb.kernelStartTime > 0.0) {
        const double d = (cb.GPUStartTime - cb.kernelStartTime) * 1e9;
        if (d > 0.0 && d < (double)PBR_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 0ull;
}

static void hetero_record(bm_gpu_pbr *eng, uint32_t op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, uint64_t wall_ns,
                          int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    pbr_hetero_state *tr = hetero_slot(eng, op, key);
    tr->calls++;
    tr->recal = hetero_recal_due(tr);
    if (cpu_ns > 0ull && cpu_work > 0.0) update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    if (wall_ns > 0ull && tr->calls > PBR_HETERO_CAL_CALLS) {
        update_wall(&tr->split_wall_ns, wall_ns);
    }
    if (used_wait_ts && gpu_ns > 0ull && gpu_work > 0.0) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
}

static void hetero_record_cpu_only(bm_gpu_pbr *eng, uint32_t op, uint64_t key,
                                   double cpu_work, uint64_t cpu_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    pbr_hetero_state *tr = hetero_slot(eng, op, key);
    tr->calls++;
    tr->recal = hetero_recal_due(tr);
    if (cpu_ns > 0ull && cpu_work > 0.0) {
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        update_wall(&tr->alone_wall_ns, cpu_ns);
    }
}

static void hetero_record_gpu_only(bm_gpu_pbr *eng, uint32_t op, uint64_t key,
                                   double gpu_work, uint64_t gpu_ns,
                                   uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    pbr_hetero_state *tr = hetero_slot(eng, op, key);
    tr->calls++;
    tr->recal = hetero_recal_due(tr);
    if (used_wait_ts && gpu_ns > 0ull && gpu_work > 0.0) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
}

// GPU share of total rows, a multiple of step strictly inside (0, total), or
// 0 when the CPU should run the whole call, or total for GPU alone.
static uint64_t split_items_step(uint64_t total, double frac, uint64_t step)
{
    if (total <= 1u || frac <= 0.0 || step == 0ull || step >= total) return 0u;
    if (frac >= 1.0) return total;
    const uint64_t want = (uint64_t)llround((double)total * frac);
    uint64_t al = ((want + step / 2ull) / step) * step;
    if (al == 0ull) al = step;
    if (al >= total) al = ((total - 1ull) / step) * step;
    return al;
}

static inline int valid_mode(bm_pbr_mode m)
{
    return m >= BM_PBR_AUTO && m <= BM_PBR_HETERO;
}

bm_status bm_gpu_pbr_create(void *device, void *queue, bm_pbr_mode mode,
                            bm_gpu_pbr **out, char *message, size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid mode or null out pointer");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "queue does not belong to device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_msg(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "failed to create Metal queue");
                return BM_ERR_METAL;
            }
        }
        pbr_cache *cache = get_or_build_cache(dev, message, message_size);
        if (cache == NULL) return BM_ERR_METAL;
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmPbrScratch *sync_sc = [[BmPbrScratch alloc] init];
        BmPbrScratchPool *pool = [[BmPbrScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_pbr *eng = (bm_gpu_pbr *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_pbr");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->cache = cache;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        pthread_mutex_init(&eng->lock, NULL);
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_pbr_free(bm_gpu_pbr *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_pbr_set_split(bm_gpu_pbr *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Jobs: bindings, host pointers and the regions that must not overlap
// ---------------------------------------------------------------------------

typedef struct region {
    gbind g;
    uint64_t n;
} region;

typedef struct pbr_gbufs {
    gbind nodes;
    gbind tris;
    gbind mats;
    gbind lights;
    gbind rays;
    gbind gbuf_out;
    gbind gbuf;
    gbind pgbuf;
    gbind pres;
    gbind rout;
    gbind rad;
    gbind color;
    gbind hin;
    gbind hout;
    gbind out;
} pbr_gbufs;

typedef struct pbr_job {
    uint32_t op;
    uint32_t halo;
    pbr_fc fc;
    pbr_gbufs g;
    pbr_io io;
    bm_pbr_scene hs;
    const bm_pbr_material *mats_host;
    region rin[12];
    uint32_t n_in;
    region rout[3];
    uint32_t n_out;
    uint64_t row_bytes[3];
    uint64_t bytes_in;
    uint64_t bytes_out;
} pbr_job;

typedef struct pbr_call {
    bm_gpu_pbr *ctx;
    int host; // the CPU may run the call: buffers must be host-visible
} pbr_call;

static void job_init(pbr_job *jb, const pbr_call *cl, uint32_t op)
{
    memset(jb, 0, sizeof *jb);
    jb->op = op;
    const gbind d = gb_make(cl->ctx->cache->dummy, 0u);
    jb->g.nodes = d;
    jb->g.tris = d;
    jb->g.mats = d;
    jb->g.lights = d;
    jb->g.rays = d;
    jb->g.gbuf_out = d;
    jb->g.gbuf = d;
    jb->g.pgbuf = d;
    jb->g.pres = d;
    jb->g.rout = d;
    jb->g.rad = d;
    jb->g.color = d;
    jb->g.hin = d;
    jb->g.hout = d;
    jb->g.out = d;
}

static void add_in(pbr_job *jb, gbind g, uint64_t n)
{
    jb->rin[jb->n_in].g = g;
    jb->rin[jb->n_in].n = n;
    jb->n_in++;
    jb->bytes_in += n;
}

static void add_out(pbr_job *jb, gbind g, uint64_t n, uint64_t row_bytes)
{
    jb->rout[jb->n_out].g = g;
    jb->rout[jb->n_out].n = n;
    jb->row_bytes[jb->n_out] = row_bytes;
    jb->n_out++;
    jb->bytes_out += n;
}

static int regions_overlap(const pbr_job *jb)
{
    for (uint32_t o = 0u; o < jb->n_out; o++) {
        const region *a = &jb->rout[o];
        for (uint32_t i = 0u; i < jb->n_in; i++) {
            const region *b = &jb->rin[i];
            if (bufs_overlap(a->g.buf, a->g.off, a->n, b->g.buf, b->g.off, b->n)) return 1;
        }
        for (uint32_t p = o + 1u; p < jb->n_out; p++) {
            const region *b = &jb->rout[p];
            if (bufs_overlap(a->g.buf, a->g.off, a->n, b->g.buf, b->g.off, b->n)) return 1;
        }
    }
    return 0;
}

// An image buffer of need bytes at off; host-visible when the CPU may run.
static int img_buf(const pbr_call *cl, void *p, size_t off, uint64_t need,
                   gbind *g, void **host)
{
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)p;
    if (!check_range(b, cl->ctx->dev, off, need)) return 0;
    if (cl->host && is_private_buf(b)) return 0;
    *g = gb_make(b, off);
    *host = host_ptr(b, off);
    return 1;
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

static int gscene_null(const bm_pbr_gpu_scene *s)
{
    return s == NULL || s->nodes == NULL || s->tris == NULL || s->mats == NULL ||
           (s->n_light > 0u && s->lights == NULL);
}

static bm_status gscene_counts(const bm_pbr_gpu_scene *s)
{
    const uint32_t max_nodes = s->n_tri > 1u ? s->n_tri - 1u : 1u;
    if (s->n_tri == 0u || s->n_tri > BM_PBR_MAX_TRIS || s->n_nodes == 0u ||
        s->n_nodes > max_nodes || s->n_mat == 0u || s->n_mat > BM_PBR_MAX_MATERIALS ||
        s->n_light > BM_PBR_MAX_LIGHTS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status gscene_bind(const pbr_call *cl, const bm_pbr_gpu_scene *s,
                             pbr_job *jb)
{
    id<MTLDevice> dev = cl->ctx->dev;
    id<MTLBuffer> nb = (__bridge id<MTLBuffer>)s->nodes;
    id<MTLBuffer> tb = (__bridge id<MTLBuffer>)s->tris;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)s->mats;
    id<MTLBuffer> lb = (__bridge id<MTLBuffer>)s->lights;
    const uint64_t n_b = (uint64_t)s->n_nodes * sizeof(bm_pbr_bvh_node);
    const uint64_t t_b = (uint64_t)s->n_tri * sizeof(bm_pbr_tri);
    const uint64_t m_b = (uint64_t)s->n_mat * sizeof(bm_pbr_material);
    const uint64_t l_b = (uint64_t)s->n_light * sizeof(bm_pbr_light);
    if (!check_range(nb, dev, s->nodes_off, n_b) || !check_range(tb, dev, s->tris_off, t_b) ||
        !check_range(mb, dev, s->mats_off, m_b) ||
        (s->n_light > 0u && !check_range(lb, dev, s->lights_off, l_b))) {
        return BM_ERR_ARG;
    }
    if (cl->host && (is_private_buf(nb) || is_private_buf(tb) || is_private_buf(mb) ||
                     (s->n_light > 0u && is_private_buf(lb)))) {
        return BM_ERR_ARG;
    }
    jb->g.nodes = gb_make(nb, s->nodes_off);
    jb->g.tris = gb_make(tb, s->tris_off);
    jb->g.mats = gb_make(mb, s->mats_off);
    add_in(jb, jb->g.nodes, n_b);
    add_in(jb, jb->g.tris, t_b);
    add_in(jb, jb->g.mats, m_b);
    if (s->n_light > 0u) {
        jb->g.lights = gb_make(lb, s->lights_off);
        add_in(jb, jb->g.lights, l_b);
    }
    jb->hs.n_tri = s->n_tri;
    jb->hs.n_nodes = s->n_nodes;
    jb->hs.n_mat = s->n_mat;
    jb->hs.n_light = s->n_light;
    jb->hs.nodes = (const bm_pbr_bvh_node *)host_ptr(nb, s->nodes_off);
    jb->hs.tris = (const bm_pbr_tri *)host_ptr(tb, s->tris_off);
    jb->hs.mats = (const bm_pbr_material *)host_ptr(mb, s->mats_off);
    jb->hs.lights =
        s->n_light > 0u ? (const bm_pbr_light *)host_ptr(lb, s->lights_off) : NULL;
    jb->hs.light_power = s->light_power;
    memcpy(jb->hs.env, s->env, sizeof jb->hs.env);
    jb->mats_host = jb->hs.mats;
    return BM_OK;
}

// BM_ERR_RANGE for a material enumeration, BM_ERR_NONFINITE for a value.
// Materials in private buffers are not read.
static bm_status gscene_values(const bm_pbr_gpu_scene *s, const bm_pbr_material *mats)
{
    bm_status val = BM_OK;
    if (mats != NULL) {
        for (uint32_t i = 0u; i < s->n_mat; i++) {
            const bm_status st = bm_pbr_material_check(&mats[i]);
            if (st == BM_ERR_RANGE) return BM_ERR_RANGE;
            if (st != BM_OK) val = BM_ERR_NONFINITE;
        }
    }
    if (!isfinite(s->env[0]) || !isfinite(s->env[1]) || !isfinite(s->env[2]) ||
        !isfinite(s->light_power) ||
        !(s->env[0] >= 0.0f && s->env[1] >= 0.0f && s->env[2] >= 0.0f) ||
        !(s->light_power >= 0.0f) || (s->n_light > 0u && !(s->light_power > 0.0f))) {
        val = BM_ERR_NONFINITE;
    }
    return val;
}

static void fc_scene(pbr_fc *fc, const bm_pbr_gpu_scene *s)
{
    fc->n_tri = s->n_tri;
    fc->n_nodes = s->n_nodes;
    fc->n_mat = s->n_mat;
    fc->n_light = s->n_light;
    fc->env[0] = s->env[0];
    fc->env[1] = s->env[1];
    fc->env[2] = s->env[2];
    fc->env[3] = s->light_power;
}

// Value checks in priority order: material enumerations, the camera, then
// material and scene values.
static bm_status job_values(pbr_job *jb, const bm_pbr_gpu_scene *s,
                            const bm_pbr_view *view)
{
    const bm_status mst = gscene_values(s, jb->mats_host);
    if (mst == BM_ERR_RANGE) return mst;
    const bm_status st = bm_pbr_fc_view(view, &jb->fc);
    if (st != BM_OK) return st;
    if (mst != BM_OK) return mst;
    fc_scene(&jb->fc, s);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// GPU encoding
// ---------------------------------------------------------------------------

static void bind(id<MTLComputeCommandEncoder> enc, gbind b, NSUInteger idx)
{
    [enc setBuffer:b.buf offset:b.off atIndex:idx];
}

static void bind_scene(id<MTLComputeCommandEncoder> enc, const pbr_gbufs *g,
                       id<MTLBuffer> tab)
{
    bind(enc, g->nodes, 1u);
    bind(enc, g->tris, 2u);
    bind(enc, g->mats, 3u);
    bind(enc, g->lights, 4u);
    [enc setBuffer:tab offset:0 atIndex:5u];
}

static void dispatch_rows(id<MTLComputeCommandEncoder> enc,
                          id<MTLComputePipelineState> pso, uint32_t w,
                          uint32_t rows)
{
    NSUInteger th = pso.maxTotalThreadsPerThreadgroup / 8u;
    if (th > 8u) th = 8u;
    if (th == 0u) th = 1u;
    [enc dispatchThreads:MTLSizeMake(w, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(8, th, 1)];
}

// Encodes one operation over rows [fc->row0, fc->row1); passes that read
// neighbours also run over the halo rows [fc->lo, fc->hi). Every scratch
// buffer is reserved before the encoder opens.
static bm_status gpu_rows_encode(bm_gpu_pbr *ctx, id<MTLCommandBuffer> cb,
                                 BmPbrScratch *sc, uint32_t op, const pbr_fc *fc,
                                 const pbr_gbufs *g)
{
    pbr_cache *ca = ctx->cache;
    id<MTLDevice> dev = ctx->dev;
    const uint64_t halo_px = (uint64_t)(fc->hi - fc->lo) * fc->w;
    const uint32_t own = fc->row1 - fc->row0;
    const uint32_t span = fc->hi - fc->lo;
    if (op == PBR_OP_RESTIR) {
        if (ensure_priv(sc, dev, SC_R1, halo_px * sizeof(bm_pbr_reservoir)) == nil) {
            return BM_ERR_MEMORY;
        }
    } else if (op == PBR_OP_SVGF) {
        if (ensure_priv(sc, dev, SC_FT, halo_px * 32u) == nil ||
            ensure_priv(sc, dev, SC_TM, halo_px * sizeof(bm_pbr_svgf_history)) == nil ||
            ensure_priv(sc, dev, SC_IA, halo_px * 16u) == nil) {
            return BM_ERR_MEMORY;
        }
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    switch (op) {
    case PBR_OP_PRIMARY:
        [enc setComputePipelineState:ca->pso[PSO_PRIMARY]];
        [enc setBytes:fc length:sizeof *fc atIndex:0];
        bind_scene(enc, g, ca->tab);
        bind(enc, g->rays, 6u);
        bind(enc, g->gbuf_out, 7u);
        dispatch_rows(enc, ca->pso[PSO_PRIMARY], fc->w, own);
        break;
    case PBR_OP_DIRECT:
        [enc setComputePipelineState:ca->pso[PSO_DIRECT]];
        [enc setBytes:fc length:sizeof *fc atIndex:0];
        bind_scene(enc, g, ca->tab);
        bind(enc, g->gbuf, 6u);
        bind(enc, g->rad, 7u);
        dispatch_rows(enc, ca->pso[PSO_DIRECT], fc->w, own);
        break;
    case PBR_OP_RESTIR:
        [enc setComputePipelineState:ca->pso[PSO_RESTIR_A]];
        [enc setBytes:fc length:sizeof *fc atIndex:0];
        bind_scene(enc, g, ca->tab);
        bind(enc, g->gbuf, 6u);
        bind(enc, g->pgbuf, 7u);
        bind(enc, g->pres, 8u);
        [enc setBuffer:sc->_priv[SC_R1] offset:0 atIndex:9u];
        dispatch_rows(enc, ca->pso[PSO_RESTIR_A], fc->w, span);
        [enc setComputePipelineState:ca->pso[PSO_RESTIR_B]];
        [enc setBuffer:sc->_priv[SC_R1] offset:0 atIndex:7u];
        bind(enc, g->rad, 8u);
        bind(enc, g->rout, 9u);
        dispatch_rows(enc, ca->pso[PSO_RESTIR_B], fc->w, own);
        break;
    case PBR_OP_PATH:
        [enc setComputePipelineState:ca->pso[PSO_PATH]];
        [enc setBytes:fc length:sizeof *fc atIndex:0];
        bind_scene(enc, g, ca->tab);
        bind(enc, g->rad, 6u);
        dispatch_rows(enc, ca->pso[PSO_PATH], fc->w, own);
        break;
    default: {
        id<MTLBuffer> ft = sc->_priv[SC_FT];
        id<MTLBuffer> tm = sc->_priv[SC_TM];
        id<MTLBuffer> ia = sc->_priv[SC_IA];
        pbr_fc f = *fc;
        f.stp = 1u;
        [enc setComputePipelineState:ca->pso[PSO_SVGF_FEAT]];
        [enc setBytes:&f length:sizeof f atIndex:0];
        bind(enc, g->gbuf, 1u);
        [enc setBuffer:ft offset:0 atIndex:2u];
        dispatch_rows(enc, ca->pso[PSO_SVGF_FEAT], f.w, span);
        [enc setComputePipelineState:ca->pso[PSO_SVGF_TEMPORAL]];
        bind(enc, g->color, 1u);
        bind(enc, g->gbuf, 2u);
        bind(enc, g->pgbuf, 3u);
        bind(enc, g->hin, 4u);
        [enc setBuffer:tm offset:0 atIndex:5u];
        dispatch_rows(enc, ca->pso[PSO_SVGF_TEMPORAL], f.w, span);
        [enc setComputePipelineState:ca->pso[PSO_SVGF_VARIANCE]];
        [enc setBuffer:ft offset:0 atIndex:1u];
        [enc setBuffer:tm offset:0 atIndex:2u];
        [enc setBuffer:ia offset:0 atIndex:3u];
        bind(enc, g->hout, 4u);
        dispatch_rows(enc, ca->pso[PSO_SVGF_VARIANCE], f.w, span);
        [enc setComputePipelineState:ca->pso[PSO_SVGF_ATROUS]];
        [enc setBuffer:ft offset:0 atIndex:1u];
        bind(enc, g->hout, 4u);
        bind(enc, g->out, 5u);
        for (uint32_t k = 0u; k < f.levels; k++) {
            f.stp = 1u << k;
            [enc setBytes:&f length:sizeof f atIndex:0];
            [enc setBuffer:(k & 1u) == 0u ? ia : tm offset:0 atIndex:2u];
            [enc setBuffer:(k & 1u) == 0u ? tm : ia offset:0 atIndex:3u];
            [enc setBytes:&k length:sizeof k atIndex:6u];
            dispatch_rows(enc, ca->pso[PSO_SVGF_ATROUS], f.w, span);
        }
        break;
    }
    }
    [enc endEncoding];
    return BM_OK;
}

typedef struct lb_meta {
    float cmin[3];
    float ext;
    float scale[3];
    uint32_t err;
} lb_meta;

typedef struct lb_param {
    uint32_t n;
    uint32_t ntg;
    uint32_t num_tiles;
    uint32_t tiles_per_chunk;
    uint32_t num_chunks;
    uint32_t shift;
    uint32_t gen_idx;
    uint32_t has_mat;
} lb_param;

typedef struct build_bufs {
    gbind tri;
    gbind mat;
    gbind nodes;
    gbind tris;
    gbind perm;
    uint32_t has_mat;
} build_bufs;

// Morton codes of the centroids, a 4-pass 8-bit radix sort, a Karras radix
// tree and a bottom-up refit with the CPU builder's box padding.
static bm_status gpu_build_encode(bm_gpu_pbr *ctx, id<MTLCommandBuffer> cb,
                                  BmPbrScratch *sc, uint32_t n,
                                  const build_bufs *b)
{
    pbr_cache *ca = ctx->cache;
    id<MTLDevice> dev = ctx->dev;
    uint32_t ntg = (n + 255u) / 256u;
    if (ntg > PBR_LB_MAX_PARTS) ntg = PBR_LB_MAX_PARTS;
    const uint32_t tiles = (n + PBR_LB_TILE - 1u) / PBR_LB_TILE;
    const uint32_t tpc = (tiles + PBR_LB_MAX_CHUNKS - 1u) / PBR_LB_MAX_CHUNKS;
    const uint32_t nch = (tiles + tpc - 1u) / tpc;
    const uint64_t n4 = (uint64_t)n * 4u;
    if (ensure_priv(sc, dev, SC_PART, (uint64_t)ntg * 64u) == nil ||
        ensure_meta(sc, dev) == nil || ensure_priv(sc, dev, SC_K0, n4) == nil ||
        ensure_priv(sc, dev, SC_K1, n4) == nil || ensure_priv(sc, dev, SC_V0, n4) == nil ||
        ensure_priv(sc, dev, SC_V1, n4) == nil ||
        ensure_priv(sc, dev, SC_TH, (uint64_t)tiles * 1024u) == nil ||
        ensure_priv(sc, dev, SC_CS, (uint64_t)nch * 1024u) == nil ||
        ensure_priv(sc, dev, SC_LP, n4) == nil || ensure_priv(sc, dev, SC_NP, n4) == nil ||
        ensure_priv(sc, dev, SC_VISIT, n4) == nil) {
        return BM_ERR_MEMORY;
    }
    lb_param p;
    memset(&p, 0, sizeof p);
    p.n = n;
    p.ntg = ntg;
    p.num_tiles = tiles;
    p.tiles_per_chunk = tpc;
    p.num_chunks = nch;
    p.has_mat = b->has_mat;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    [enc setComputePipelineState:ca->pso[PSO_LB_BOUNDS]];
    bind(enc, b->tri, 0u);
    [enc setBuffer:sc->_priv[SC_PART] offset:0 atIndex:1u];
    [enc setBytes:&p length:sizeof p atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:ca->pso[PSO_LB_FIN]];
    [enc setBuffer:sc->_priv[SC_PART] offset:0 atIndex:0u];
    [enc setBuffer:sc->_meta offset:0 atIndex:1u];
    [enc setBytes:&p length:sizeof p atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    id<MTLBuffer> kb[2] = {sc->_priv[SC_K0], sc->_priv[SC_K1]};
    id<MTLBuffer> vb[2] = {sc->_priv[SC_V1], sc->_priv[SC_V0]};
    if (n > 1u) {
        [enc setComputePipelineState:ca->pso[PSO_LB_MORTON]];
        bind(enc, b->tri, 0u);
        [enc setBuffer:sc->_meta offset:0 atIndex:1u];
        [enc setBuffer:kb[0] offset:0 atIndex:2u];
        [enc setBytes:&p length:sizeof p atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        for (uint32_t pass = 0u; pass < 4u; pass++) {
            const uint32_t s = pass & 1u;
            p.shift = pass * 8u;
            p.gen_idx = pass == 0u ? 1u : 0u;
            [enc setComputePipelineState:ca->pso[PSO_LB_HIST]];
            [enc setBuffer:kb[s] offset:0 atIndex:0u];
            [enc setBuffer:sc->_priv[SC_TH] offset:0 atIndex:1u];
            [enc setBytes:&p length:sizeof p atIndex:2u];
            [enc dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:ca->pso[PSO_LB_SCAN_CHUNKS]];
            [enc setBuffer:sc->_priv[SC_TH] offset:0 atIndex:0u];
            [enc setBuffer:sc->_priv[SC_CS] offset:0 atIndex:1u];
            [enc setBytes:&p length:sizeof p atIndex:2u];
            [enc dispatchThreadgroups:MTLSizeMake(nch, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:ca->pso[PSO_LB_SCAN_GLOBAL]];
            [enc setBuffer:sc->_priv[SC_CS] offset:0 atIndex:0u];
            [enc setBytes:&p length:sizeof p atIndex:1u];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:ca->pso[PSO_LB_SCATTER]];
            [enc setBuffer:kb[s] offset:0 atIndex:0u];
            [enc setBuffer:vb[s] offset:0 atIndex:1u];
            [enc setBuffer:kb[s ^ 1u] offset:0 atIndex:2u];
            [enc setBuffer:vb[s ^ 1u] offset:0 atIndex:3u];
            [enc setBuffer:sc->_priv[SC_TH] offset:0 atIndex:4u];
            [enc setBuffer:sc->_priv[SC_CS] offset:0 atIndex:5u];
            [enc setBytes:&p length:sizeof p atIndex:6u];
            [enc dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc setComputePipelineState:ca->pso[PSO_LB_TOPO]];
        [enc setBuffer:kb[0] offset:0 atIndex:0u];
        bind(enc, b->nodes, 1u);
        [enc setBuffer:sc->_priv[SC_LP] offset:0 atIndex:2u];
        [enc setBuffer:sc->_priv[SC_NP] offset:0 atIndex:3u];
        [enc setBuffer:sc->_priv[SC_VISIT] offset:0 atIndex:4u];
        [enc setBytes:&p length:sizeof p atIndex:5u];
        [enc dispatchThreads:MTLSizeMake(n - 1u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc setComputePipelineState:ca->pso[PSO_LB_REFIT]];
    bind(enc, b->tri, 0u);
    bind(enc, b->mat, 1u);
    [enc setBuffer:vb[0] offset:0 atIndex:2u];
    [enc setBuffer:sc->_priv[SC_LP] offset:0 atIndex:3u];
    [enc setBuffer:sc->_priv[SC_NP] offset:0 atIndex:4u];
    bind(enc, b->nodes, 5u);
    [enc setBuffer:sc->_priv[SC_VISIT] offset:0 atIndex:6u];
    bind(enc, b->tris, 7u);
    bind(enc, b->perm, 8u);
    [enc setBuffer:sc->_meta offset:0 atIndex:9u];
    [enc setBytes:&p length:sizeof p atIndex:10u];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Synchronous and encode runners
// ---------------------------------------------------------------------------

static void fill_info(bm_pbr_info *info, const pbr_job *jb, double gpu_ns,
                      uint64_t gi, uint64_t ci)
{
    if (info == NULL) return;
    info->gpu_ns = gpu_ns;
    info->bytes_in = jb->bytes_in;
    info->bytes_out = jb->bytes_out;
    info->gpu_items = gi;
    info->cpu_items = ci;
}

static uint64_t job_key(const pbr_job *jb, uint32_t threads, int want_info)
{
    const pbr_fc *f = &jb->fc;
    const uint64_t a = ((uint64_t)jb->op << 32) | f->w;
    const uint64_t b = ((uint64_t)f->h << 32) | f->spp;
    const uint64_t c = ((uint64_t)f->bounces << 48) | ((uint64_t)f->cand << 32) |
                       ((uint64_t)f->n_spatial << 24) | ((uint64_t)f->levels << 16) |
                       ((uint64_t)f->rflags << 8) | f->strategy;
    const uint64_t d = mix_key(f->n_tri, f->n_light, threads, want_info ? 1ull : 0ull);
    return mix_key(a, b, c, d);
}

static const bm_pbr_scene *job_scene(const pbr_job *jb)
{
    return jb->op == PBR_OP_SVGF ? NULL : &jb->hs;
}

static bm_status run_sync(bm_gpu_pbr *ctx, pbr_job *jb, const bm_pbr_params *params,
                          bm_pbr_info *info)
{
    const uint32_t h = jb->fc.h;
    const uint32_t op = jb->op;
    bm_pbr_mode eff = ctx->mode == BM_PBR_AUTO ? BM_PBR_GPU : ctx->mode;
    if (eff == BM_PBR_CPU) {
        const bm_status st = bm_pbr_cpu_run(op, job_scene(jb), &jb->fc, &jb->io,
                                            bm_pbr_cpu_threads(params, h));
        if (st == BM_OK) fill_info(info, jb, 0.0, 0u, h);
        return st;
    }
    uint64_t step = 1u;
    for (uint32_t i = 0u; i < jb->n_out; i++) {
        step = lcm_u64(step, cacheline_step_u64(jb->row_bytes[i]));
    }
    if (eff == BM_PBR_HETERO && step >= h) eff = BM_PBR_GPU;

    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_PBR_HETERO) {
        const uint32_t nt = bm_pbr_cpu_threads(params, h);
        const uint64_t key = job_key(jb, nt, info != NULL);
        const double work = (double)jb->fc.w * (double)h;
        const double halo_frac = jb->halo > 0u ? (double)jb->halo / (double)h : 0.0;
        const int cal_wait = want_hetero_cal_wait(ctx, op, key);
        const double frac = hetero_choose_frac(ctx, op, key, work, halo_frac,
                                               PBR_HETERO_INIT_FRAC);
        uint64_t split = split_items_step(h, frac, step);
        if (split != 0u && split < h && hetero_alone_probe_due(ctx, op, key, work)) {
            split = 0u;
        }
        if (split == 0u) {
            const uint64_t ct0 = bm_cpu_now_ns();
            const bm_status cst = bm_pbr_cpu_run(op, job_scene(jb), &jb->fc, &jb->io, nt);
            const uint64_t ct1 = bm_cpu_now_ns();
            if (cst == BM_OK) hetero_record_cpu_only(ctx, op, key, work, ct1 - ct0);
            pthread_mutex_unlock(&ctx->lock);
            if (cst == BM_OK) fill_info(info, jb, 0.0, 0u, h);
            return cst;
        }
        if (split >= h) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status st = gpu_rows_encode(ctx, cb, ctx->sync_scratch, op, &jb->fc, &jb->g);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            double gpu_ns = 0.0;
            const int want_ts = (cal_wait || info != NULL) ? 1 : 0;
            const uint64_t t_sub = bm_cpu_now_ns();
            st = commit_and_wait_locked(ctx, cb, want_ts ? &gpu_ns : NULL);
            const uint64_t wall = bm_cpu_now_ns() - t_sub;
            if (st == BM_OK) {
                const uint64_t gns = (uint64_t)gpu_ns;
                const uint64_t lns = want_ts ? measure_gpu_launch_ns(cb, wall, gns, 0ull) : 0ull;
                hetero_record_gpu_only(ctx, op, key, work, gns, lns, want_ts);
                fill_info(info, jb, gpu_ns, h, 0u);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint32_t sp = (uint32_t)split;
        pbr_fc fg = jb->fc;
        fg.row0 = 0u;
        fg.row1 = sp;
        fg.lo = 0u;
        fg.hi = sp + jb->halo < h ? sp + jb->halo : h;
        pbr_fc fcp = jb->fc;
        fcp.row0 = sp;
        fcp.row1 = h;
        fcp.lo = sp > jb->halo ? sp - jb->halo : 0u;
        fcp.hi = h;
        const uint64_t t_call = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status st = gpu_rows_encode(ctx, cb, ctx->sync_scratch, op, &fg, &jb->g);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_submit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t ct0 = bm_cpu_now_ns();
        const bm_status cst = bm_pbr_cpu_run(op, job_scene(jb), &fcp, &jb->io,
                                             bm_pbr_cpu_threads(params, h - sp));
        const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;

        bm_status gst = BM_OK;
        uint64_t gns = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) gst = BM_ERR_GPU;
        }
        const uint64_t wall = bm_cpu_now_ns() - t_submit;
        const bm_status fst = gst != BM_OK ? gst : cst;
        if (fst == BM_OK) {
            const uint64_t call_ns = bm_cpu_now_ns() - t_call;
            const double g_w = work * ((double)(fg.hi - fg.lo) / (double)h);
            const double c_w = work * ((double)(fcp.hi - fcp.lo) / (double)h);
            const uint64_t lns = sig == 0ull ? measure_gpu_launch_ns(cb, wall, gns, cpu_ns) : 0ull;
            hetero_record(ctx, op, key, g_w, c_w, gns, cpu_ns, lns, call_ns,
                          sig == 0ull ? 1 : 0);
            fill_info(info, jb, (double)gns, sp, h - sp);
        }
        pthread_mutex_unlock(&ctx->lock);
        return fst;
    }

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    bm_status st = gpu_rows_encode(ctx, cb, ctx->sync_scratch, op, &jb->fc, &jb->g);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    double gpu_ns = 0.0;
    st = commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
    if (st == BM_OK) fill_info(info, jb, gpu_ns, h, 0u);
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

static bm_status run_encode(bm_gpu_pbr *ctx, void *cb, const pbr_job *jb,
                            const build_bufs *bb, uint32_t n_tri)
{
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    BmPbrScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    const bm_status st = bb != NULL ? gpu_build_encode(ctx, mcb, sc, n_tri, bb)
                                    : gpu_rows_encode(ctx, mcb, sc, jb->op, &jb->fc, &jb->g);
    if (st == BM_OK) {
        const uint64_t sig = ++sc.doneSig;
        [mcb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

static inline int check_cb(bm_gpu_pbr *ctx, void *cb)
{
    if (cb == NULL) return 0;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    return mcb.device == ctx->dev;
}

static inline int host_mode(const bm_gpu_pbr *ctx)
{
    return ctx->mode == BM_PBR_CPU || ctx->mode == BM_PBR_HETERO;
}

// ---------------------------------------------------------------------------
// build_bvh
// ---------------------------------------------------------------------------

static bm_status build_prep(const pbr_call *cl, uint32_t n_tri, void *tri_buf,
                            size_t tri_off, void *mat_buf, size_t mat_off,
                            void *nodes_buf, size_t nodes_off, void *tris_buf,
                            size_t tris_off, void *perm_buf, size_t perm_off,
                            build_bufs *b, void **host)
{
    if (n_tri == 0u || n_tri > BM_PBR_MAX_TRIS) return BM_ERR_RANGE;
    const uint64_t t_b = (uint64_t)n_tri * 36u;
    const uint64_t m_b = (uint64_t)n_tri * 4u;
    const uint64_t nd_b = (uint64_t)(n_tri > 1u ? n_tri - 1u : 1u) * sizeof(bm_pbr_bvh_node);
    const uint64_t pt_b = (uint64_t)n_tri * sizeof(bm_pbr_tri);
    const uint64_t pm_b = (uint64_t)n_tri * 4u;
    if (!img_buf(cl, tri_buf, tri_off, t_b, &b->tri, &host[0]) ||
        (mat_buf != NULL && !img_buf(cl, mat_buf, mat_off, m_b, &b->mat, &host[1])) ||
        !img_buf(cl, nodes_buf, nodes_off, nd_b, &b->nodes, &host[2]) ||
        !img_buf(cl, tris_buf, tris_off, pt_b, &b->tris, &host[3]) ||
        !img_buf(cl, perm_buf, perm_off, pm_b, &b->perm, &host[4])) {
        return BM_ERR_ARG;
    }
    if (mat_buf == NULL) {
        b->mat = gb_make(cl->ctx->cache->dummy, 0u);
        host[1] = NULL;
    }
    b->has_mat = mat_buf != NULL ? 1u : 0u;
    const region ins[2] = {{b->tri, t_b}, {b->has_mat ? b->mat : gb_make(nil, 0u), m_b}};
    const region outs[3] = {{b->nodes, nd_b}, {b->tris, pt_b}, {b->perm, pm_b}};
    for (int o = 0; o < 3; o++) {
        for (int i = 0; i < 2; i++) {
            if (bufs_overlap(outs[o].g.buf, outs[o].g.off, outs[o].n, ins[i].g.buf,
                             ins[i].g.off, ins[i].n)) {
                return BM_ERR_ARG;
            }
        }
        for (int p = o + 1; p < 3; p++) {
            if (bufs_overlap(outs[o].g.buf, outs[o].g.off, outs[o].n, outs[p].g.buf,
                             outs[p].g.off, outs[p].n)) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

bm_status bm_gpu_pbr_build_bvh_f32_encode(bm_gpu_pbr *ctx, void *cb, uint32_t n_tri,
                                          void *tri_buf, size_t tri_off, void *mat_buf,
                                          size_t mat_off, void *nodes_buf,
                                          size_t nodes_off, void *tris_buf,
                                          size_t tris_off, void *perm_buf,
                                          size_t perm_off)
{
    if (ctx == NULL || tri_buf == NULL || nodes_buf == NULL || tris_buf == NULL ||
        perm_buf == NULL || !check_cb(ctx, cb)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        const pbr_call cl = {ctx, 0};
        build_bufs b;
        void *host[5] = {NULL, NULL, NULL, NULL, NULL};
        const bm_status st = build_prep(&cl, n_tri, tri_buf, tri_off, mat_buf, mat_off,
                                        nodes_buf, nodes_off, tris_buf, tris_off,
                                        perm_buf, perm_off, &b, host);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, NULL, &b, n_tri);
    }
}

bm_status bm_gpu_pbr_build_bvh_f32(bm_gpu_pbr *ctx, uint32_t n_tri, void *tri_buf,
                                   void *mat_buf, void *nodes_buf, void *tris_buf,
                                   void *perm_buf, uint32_t *n_nodes,
                                   const bm_pbr_params *params, bm_pbr_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || tri_buf == NULL || nodes_buf == NULL || tris_buf == NULL ||
        perm_buf == NULL || n_nodes == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_pbr_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const pbr_call cl = {ctx, host_mode(ctx)};
        build_bufs b;
        void *host[5] = {NULL, NULL, NULL, NULL, NULL};
        st = build_prep(&cl, n_tri, tri_buf, 0u, mat_buf, 0u, nodes_buf, 0u, tris_buf, 0u,
                        perm_buf, 0u, &b, host);
        if (st != BM_OK) return st;
        const uint64_t in_b = (uint64_t)n_tri * (36u + (b.has_mat ? 4u : 0u));
        const uint64_t out_b = (uint64_t)(n_tri > 1u ? n_tri - 1u : 1u) * 64u +
                               (uint64_t)n_tri * 52u;
        if (ctx->mode == BM_PBR_CPU) {
            st = bm_cpu_pbr_build_bvh_f32(n_tri, (const float *)host[0],
                                          (const uint32_t *)host[1],
                                          (bm_pbr_bvh_node *)host[2], (bm_pbr_tri *)host[3],
                                          (uint32_t *)host[4], n_nodes, params);
            if (st == BM_OK && info != NULL) {
                info->bytes_in = in_b;
                info->bytes_out = out_b;
                info->cpu_items = n_tri;
            }
            return st;
        }
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = gpu_build_encode(ctx, cb, ctx->sync_scratch, n_tri, &b);
        double gpu_ns = 0.0;
        if (st == BM_OK) st = commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const lb_meta *m = (const lb_meta *)ctx->sync_scratch->_meta.contents;
            if (m->err != 0u) {
                st = BM_ERR_NONFINITE;
            } else {
                *n_nodes = n_tri > 1u ? n_tri - 1u : 1u;
                if (info != NULL) {
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = in_b;
                    info->bytes_out = out_b;
                    info->gpu_items = n_tri;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// trace_primary
// ---------------------------------------------------------------------------

static bm_status primary_prep(const pbr_call *cl, const bm_pbr_gpu_scene *scene,
                              const bm_pbr_view *view, void *rays_buf,
                              size_t rays_off, void *gbuf_buf, size_t gbuf_off,
                              pbr_job *jb)
{
    bm_status st = gscene_counts(scene);
    if (st != BM_OK) return st;
    st = view_range(view);
    if (st != BM_OK) return st;
    job_init(jb, cl, PBR_OP_PRIMARY);
    st = gscene_bind(cl, scene, jb);
    if (st != BM_OK) return st;
    const uint64_t px = (uint64_t)view->width * view->height;
    void *hr = NULL;
    void *hg = NULL;
    if ((rays_buf != NULL &&
         !img_buf(cl, rays_buf, rays_off, px * sizeof(bm_pbr_ray), &jb->g.rays, &hr)) ||
        !img_buf(cl, gbuf_buf, gbuf_off, px * sizeof(bm_pbr_gbuffer), &jb->g.gbuf_out, &hg)) {
        return BM_ERR_ARG;
    }
    if (rays_buf != NULL) add_in(jb, jb->g.rays, px * sizeof(bm_pbr_ray));
    add_out(jb, jb->g.gbuf_out, px * sizeof(bm_pbr_gbuffer),
            (uint64_t)view->width * sizeof(bm_pbr_gbuffer));
    if (regions_overlap(jb)) return BM_ERR_ARG;
    st = job_values(jb, scene, view);
    if (st != BM_OK) return st;
    jb->fc.use_rays = rays_buf != NULL ? 1u : 0u;
    jb->io.rays = (const bm_pbr_ray *)hr;
    jb->io.gbuf_out = (bm_pbr_gbuffer *)hg;
    return BM_OK;
}

bm_status bm_gpu_pbr_trace_primary_f32_encode(bm_gpu_pbr *ctx, void *cb,
                                              const bm_pbr_gpu_scene *scene,
                                              const bm_pbr_view *view, void *rays_buf,
                                              size_t rays_off, void *gbuf_buf,
                                              size_t gbuf_off)
{
    if (ctx == NULL || view == NULL || gbuf_buf == NULL || gscene_null(scene) ||
        !check_cb(ctx, cb)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        const pbr_call cl = {ctx, 0};
        pbr_job jb;
        const bm_status st = primary_prep(&cl, scene, view, rays_buf, rays_off, gbuf_buf,
                                          gbuf_off, &jb);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &jb, NULL, 0u);
    }
}

bm_status bm_gpu_pbr_trace_primary_f32(bm_gpu_pbr *ctx, const bm_pbr_gpu_scene *scene,
                                       const bm_pbr_view *view, void *rays_buf,
                                       void *gbuf_buf, const bm_pbr_params *params,
                                       bm_pbr_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || view == NULL || gbuf_buf == NULL || gscene_null(scene)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_pbr_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const pbr_call cl = {ctx, host_mode(ctx)};
        pbr_job jb;
        st = primary_prep(&cl, scene, view, rays_buf, 0u, gbuf_buf, 0u, &jb);
        if (st != BM_OK) return st;
        return run_sync(ctx, &jb, params, info);
    }
}

// ---------------------------------------------------------------------------
// direct_mis
// ---------------------------------------------------------------------------

static bm_status direct_prep(const pbr_call *cl, const bm_pbr_gpu_scene *scene,
                             const bm_pbr_view *view, uint32_t spp, uint32_t strategy,
                             void *gbuf_buf, size_t gbuf_off, void *rad_buf,
                             size_t rad_off, pbr_job *jb)
{
    bm_status st = gscene_counts(scene);
    if (st != BM_OK) return st;
    st = view_range(view);
    if (st != BM_OK) return st;
    if (spp == 0u || spp > BM_PBR_MAX_SPP || strategy > BM_PBR_NEE_ONLY) return BM_ERR_RANGE;
    job_init(jb, cl, PBR_OP_DIRECT);
    st = gscene_bind(cl, scene, jb);
    if (st != BM_OK) return st;
    const uint64_t px = (uint64_t)view->width * view->height;
    void *hg = NULL;
    void *hr = NULL;
    if (!img_buf(cl, gbuf_buf, gbuf_off, px * sizeof(bm_pbr_gbuffer), &jb->g.gbuf, &hg) ||
        !img_buf(cl, rad_buf, rad_off, px * 16u, &jb->g.rad, &hr)) {
        return BM_ERR_ARG;
    }
    add_in(jb, jb->g.gbuf, px * sizeof(bm_pbr_gbuffer));
    add_out(jb, jb->g.rad, px * 16u, (uint64_t)view->width * 16u);
    if (regions_overlap(jb)) return BM_ERR_ARG;
    st = job_values(jb, scene, view);
    if (st != BM_OK) return st;
    jb->fc.spp = spp;
    jb->fc.strategy = strategy;
    jb->io.gbuf = (const bm_pbr_gbuffer *)hg;
    jb->io.rad = (float *)hr;
    return BM_OK;
}

bm_status bm_gpu_pbr_direct_mis_f32_encode(bm_gpu_pbr *ctx, void *cb,
                                           const bm_pbr_gpu_scene *scene,
                                           const bm_pbr_view *view, uint32_t spp,
                                           uint32_t strategy, void *gbuf_buf,
                                           size_t gbuf_off, void *rad_buf,
                                           size_t rad_off)
{
    if (ctx == NULL || view == NULL || gbuf_buf == NULL || rad_buf == NULL ||
        gscene_null(scene) || !check_cb(ctx, cb)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        const pbr_call cl = {ctx, 0};
        pbr_job jb;
        const bm_status st = direct_prep(&cl, scene, view, spp, strategy, gbuf_buf,
                                         gbuf_off, rad_buf, rad_off, &jb);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &jb, NULL, 0u);
    }
}

bm_status bm_gpu_pbr_direct_mis_f32(bm_gpu_pbr *ctx, const bm_pbr_gpu_scene *scene,
                                    const bm_pbr_view *view, uint32_t spp,
                                    uint32_t strategy, void *gbuf_buf, void *rad_buf,
                                    const bm_pbr_params *params, bm_pbr_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || view == NULL || gbuf_buf == NULL || rad_buf == NULL ||
        gscene_null(scene)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_pbr_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const pbr_call cl = {ctx, host_mode(ctx)};
        pbr_job jb;
        st = direct_prep(&cl, scene, view, spp, strategy, gbuf_buf, 0u, rad_buf, 0u, &jb);
        if (st != BM_OK) return st;
        return run_sync(ctx, &jb, params, info);
    }
}

// ---------------------------------------------------------------------------
// restir_di
// ---------------------------------------------------------------------------

static bm_status restir_prep(const pbr_call *cl, const bm_pbr_gpu_scene *scene,
                             const bm_pbr_view *view, const bm_pbr_restir_cfg *cfg,
                             void *gbuf_buf, size_t gbuf_off, void *prev_gbuf_buf,
                             size_t prev_gbuf_off, void *prev_res_buf,
                             size_t prev_res_off, void *res_buf, size_t res_off,
                             void *rad_buf, size_t rad_off, pbr_job *jb)
{
    bm_status st = gscene_counts(scene);
    if (st != BM_OK) return st;
    st = view_range(view);
    if (st != BM_OK) return st;
    st = bm_pbr_restir_cfg_check(cfg);
    if (st != BM_OK) return st;
    job_init(jb, cl, PBR_OP_RESTIR);
    st = gscene_bind(cl, scene, jb);
    if (st != BM_OK) return st;
    const uint64_t px = (uint64_t)view->width * view->height;
    const uint64_t gb = px * sizeof(bm_pbr_gbuffer);
    const uint64_t rb = px * sizeof(bm_pbr_reservoir);
    void *hg = NULL;
    void *hpg = NULL;
    void *hpr = NULL;
    void *hro = NULL;
    void *hrad = NULL;
    const int prev = prev_gbuf_buf != NULL;
    if (!img_buf(cl, gbuf_buf, gbuf_off, gb, &jb->g.gbuf, &hg) ||
        (prev && (!img_buf(cl, prev_gbuf_buf, prev_gbuf_off, gb, &jb->g.pgbuf, &hpg) ||
                  !img_buf(cl, prev_res_buf, prev_res_off, rb, &jb->g.pres, &hpr))) ||
        !img_buf(cl, res_buf, res_off, rb, &jb->g.rout, &hro) ||
        !img_buf(cl, rad_buf, rad_off, px * 16u, &jb->g.rad, &hrad)) {
        return BM_ERR_ARG;
    }
    add_in(jb, jb->g.gbuf, gb);
    if (prev) {
        add_in(jb, jb->g.pgbuf, gb);
        add_in(jb, jb->g.pres, rb);
    }
    add_out(jb, jb->g.rout, rb, (uint64_t)view->width * sizeof(bm_pbr_reservoir));
    add_out(jb, jb->g.rad, px * 16u, (uint64_t)view->width * 16u);
    if (regions_overlap(jb)) return BM_ERR_ARG;
    st = job_values(jb, scene, view);
    if (st != BM_OK) return st;
    jb->fc.cand = cfg->candidates;
    jb->fc.n_spatial = cfg->n_spatial;
    jb->fc.radius = cfg->radius;
    jb->fc.hcap = cfg->history_cap;
    jb->fc.rflags = ((cfg->flags & BM_PBR_RESTIR_TEMPORAL) != 0u && prev &&
                     (view->flags & BM_PBR_VIEW_PREV) != 0u)
                        ? (uint32_t)RF_TEMPORAL
                        : 0u;
    jb->halo = bm_pbr_restir_halo(cfg->radius);
    jb->io.gbuf = (const bm_pbr_gbuffer *)hg;
    jb->io.pgbuf = (const bm_pbr_gbuffer *)hpg;
    jb->io.pres = (const bm_pbr_reservoir *)hpr;
    jb->io.rout = (bm_pbr_reservoir *)hro;
    jb->io.rad = (float *)hrad;
    return BM_OK;
}

bm_status bm_gpu_pbr_restir_di_f32_encode(
    bm_gpu_pbr *ctx, void *cb, const bm_pbr_gpu_scene *scene, const bm_pbr_view *view,
    const bm_pbr_restir_cfg *cfg, void *gbuf_buf, size_t gbuf_off, void *prev_gbuf_buf,
    size_t prev_gbuf_off, void *prev_res_buf, size_t prev_res_off, void *res_buf,
    size_t res_off, void *rad_buf, size_t rad_off)
{
    if (ctx == NULL || view == NULL || cfg == NULL || gbuf_buf == NULL ||
        res_buf == NULL || rad_buf == NULL || gscene_null(scene) ||
        (prev_gbuf_buf == NULL) != (prev_res_buf == NULL) || !check_cb(ctx, cb)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        const pbr_call cl = {ctx, 0};
        pbr_job jb;
        const bm_status st =
            restir_prep(&cl, scene, view, cfg, gbuf_buf, gbuf_off, prev_gbuf_buf,
                        prev_gbuf_off, prev_res_buf, prev_res_off, res_buf, res_off,
                        rad_buf, rad_off, &jb);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &jb, NULL, 0u);
    }
}

bm_status bm_gpu_pbr_restir_di_f32(bm_gpu_pbr *ctx, const bm_pbr_gpu_scene *scene,
                                   const bm_pbr_view *view, const bm_pbr_restir_cfg *cfg,
                                   void *gbuf_buf, void *prev_gbuf_buf,
                                   void *prev_res_buf, void *res_buf, void *rad_buf,
                                   const bm_pbr_params *params, bm_pbr_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || view == NULL || cfg == NULL || gbuf_buf == NULL ||
        res_buf == NULL || rad_buf == NULL || gscene_null(scene) ||
        (prev_gbuf_buf == NULL) != (prev_res_buf == NULL)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_pbr_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const pbr_call cl = {ctx, host_mode(ctx)};
        pbr_job jb;
        st = restir_prep(&cl, scene, view, cfg, gbuf_buf, 0u, prev_gbuf_buf, 0u,
                         prev_res_buf, 0u, res_buf, 0u, rad_buf, 0u, &jb);
        if (st != BM_OK) return st;
        return run_sync(ctx, &jb, params, info);
    }
}

// ---------------------------------------------------------------------------
// pathtrace
// ---------------------------------------------------------------------------

static bm_status path_prep(const pbr_call *cl, const bm_pbr_gpu_scene *scene,
                           const bm_pbr_view *view, uint32_t spp, uint32_t max_bounces,
                           void *rad_buf, size_t rad_off, pbr_job *jb)
{
    bm_status st = gscene_counts(scene);
    if (st != BM_OK) return st;
    st = view_range(view);
    if (st != BM_OK) return st;
    if (spp == 0u || spp > BM_PBR_MAX_SPP || max_bounces == 0u ||
        max_bounces > BM_PBR_MAX_BOUNCES) {
        return BM_ERR_RANGE;
    }
    job_init(jb, cl, PBR_OP_PATH);
    st = gscene_bind(cl, scene, jb);
    if (st != BM_OK) return st;
    const uint64_t px = (uint64_t)view->width * view->height;
    void *hr = NULL;
    if (!img_buf(cl, rad_buf, rad_off, px * 16u, &jb->g.rad, &hr)) return BM_ERR_ARG;
    add_out(jb, jb->g.rad, px * 16u, (uint64_t)view->width * 16u);
    if (regions_overlap(jb)) return BM_ERR_ARG;
    st = job_values(jb, scene, view);
    if (st != BM_OK) return st;
    jb->fc.spp = spp;
    jb->fc.bounces = max_bounces;
    jb->io.rad = (float *)hr;
    return BM_OK;
}

bm_status bm_gpu_pbr_pathtrace_f32_encode(bm_gpu_pbr *ctx, void *cb,
                                          const bm_pbr_gpu_scene *scene,
                                          const bm_pbr_view *view, uint32_t spp,
                                          uint32_t max_bounces, void *rad_buf,
                                          size_t rad_off)
{
    if (ctx == NULL || view == NULL || rad_buf == NULL || gscene_null(scene) ||
        !check_cb(ctx, cb)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        const pbr_call cl = {ctx, 0};
        pbr_job jb;
        const bm_status st =
            path_prep(&cl, scene, view, spp, max_bounces, rad_buf, rad_off, &jb);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &jb, NULL, 0u);
    }
}

bm_status bm_gpu_pbr_pathtrace_f32(bm_gpu_pbr *ctx, const bm_pbr_gpu_scene *scene,
                                   const bm_pbr_view *view, uint32_t spp,
                                   uint32_t max_bounces, void *rad_buf,
                                   const bm_pbr_params *params, bm_pbr_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || view == NULL || rad_buf == NULL || gscene_null(scene)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_pbr_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const pbr_call cl = {ctx, host_mode(ctx)};
        pbr_job jb;
        st = path_prep(&cl, scene, view, spp, max_bounces, rad_buf, 0u, &jb);
        if (st != BM_OK) return st;
        return run_sync(ctx, &jb, params, info);
    }
}

// ---------------------------------------------------------------------------
// svgf_denoise
// ---------------------------------------------------------------------------

static bm_status svgf_prep(const pbr_call *cl, uint32_t width, uint32_t height,
                           const bm_pbr_svgf_cfg *cfg, void *color_buf, size_t color_off,
                           void *gbuf_buf, size_t gbuf_off, void *prev_gbuf_buf,
                           size_t prev_gbuf_off, void *hist_in_buf, size_t hist_in_off,
                           void *hist_out_buf, size_t hist_out_off, void *out_buf,
                           size_t out_off, pbr_job *jb)
{
    if (width == 0u || height == 0u || width > BM_PBR_MAX_DIM || height > BM_PBR_MAX_DIM ||
        (uint64_t)width * height > BM_PBR_MAX_PIXELS) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_pbr_svgf_cfg_check(cfg);
    if (st != BM_OK) return st;
    job_init(jb, cl, PBR_OP_SVGF);
    const uint64_t px = (uint64_t)width * height;
    const uint64_t gb = px * sizeof(bm_pbr_gbuffer);
    const uint64_t hb = px * sizeof(bm_pbr_svgf_history);
    void *hc = NULL;
    void *hg = NULL;
    void *hpg = NULL;
    void *hhi = NULL;
    void *hho = NULL;
    void *hout = NULL;
    const int prev = prev_gbuf_buf != NULL;
    if (!img_buf(cl, color_buf, color_off, px * 16u, &jb->g.color, &hc) ||
        !img_buf(cl, gbuf_buf, gbuf_off, gb, &jb->g.gbuf, &hg) ||
        (prev && (!img_buf(cl, prev_gbuf_buf, prev_gbuf_off, gb, &jb->g.pgbuf, &hpg) ||
                  !img_buf(cl, hist_in_buf, hist_in_off, hb, &jb->g.hin, &hhi))) ||
        !img_buf(cl, hist_out_buf, hist_out_off, hb, &jb->g.hout, &hho) ||
        !img_buf(cl, out_buf, out_off, px * 16u, &jb->g.out, &hout)) {
        return BM_ERR_ARG;
    }
    add_in(jb, jb->g.color, px * 16u);
    add_in(jb, jb->g.gbuf, gb);
    if (prev) {
        add_in(jb, jb->g.pgbuf, gb);
        add_in(jb, jb->g.hin, hb);
    }
    add_out(jb, jb->g.hout, hb, (uint64_t)width * sizeof(bm_pbr_svgf_history));
    add_out(jb, jb->g.out, px * 16u, (uint64_t)width * 16u);
    if (regions_overlap(jb)) return BM_ERR_ARG;
    pbr_fc *fc = &jb->fc;
    fc->w = width;
    fc->h = height;
    fc->row0 = 0u;
    fc->row1 = height;
    fc->lo = 0u;
    fc->hi = height;
    fc->alpha_c = cfg->alpha_color;
    fc->alpha_m = cfg->alpha_moments;
    fc->sigma_l = cfg->sigma_l;
    fc->sigma_z = cfg->sigma_z;
    fc->levels = cfg->levels;
    fc->stp = 1u;
    fc->rflags = prev ? (uint32_t)RF_HISTORY : 0u;
    jb->halo = bm_pbr_svgf_halo(cfg->levels);
    jb->io.color = (const float *)hc;
    jb->io.gbuf = (const bm_pbr_gbuffer *)hg;
    jb->io.pgbuf = (const bm_pbr_gbuffer *)hpg;
    jb->io.hin = (const bm_pbr_svgf_history *)hhi;
    jb->io.hout = (bm_pbr_svgf_history *)hho;
    jb->io.out = (float *)hout;
    return BM_OK;
}

bm_status bm_gpu_pbr_svgf_denoise_f32_encode(
    bm_gpu_pbr *ctx, void *cb, uint32_t width, uint32_t height,
    const bm_pbr_svgf_cfg *cfg, void *color_buf, size_t color_off, void *gbuf_buf,
    size_t gbuf_off, void *prev_gbuf_buf, size_t prev_gbuf_off, void *hist_in_buf,
    size_t hist_in_off, void *hist_out_buf, size_t hist_out_off, void *out_buf,
    size_t out_off)
{
    if (ctx == NULL || cfg == NULL || color_buf == NULL || gbuf_buf == NULL ||
        hist_out_buf == NULL || out_buf == NULL ||
        (prev_gbuf_buf == NULL) != (hist_in_buf == NULL) || !check_cb(ctx, cb)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        const pbr_call cl = {ctx, 0};
        pbr_job jb;
        const bm_status st =
            svgf_prep(&cl, width, height, cfg, color_buf, color_off, gbuf_buf, gbuf_off,
                      prev_gbuf_buf, prev_gbuf_off, hist_in_buf, hist_in_off,
                      hist_out_buf, hist_out_off, out_buf, out_off, &jb);
        if (st != BM_OK) return st;
        return run_encode(ctx, cb, &jb, NULL, 0u);
    }
}

bm_status bm_gpu_pbr_svgf_denoise_f32(bm_gpu_pbr *ctx, uint32_t width, uint32_t height,
                                      const bm_pbr_svgf_cfg *cfg, void *color_buf,
                                      void *gbuf_buf, void *prev_gbuf_buf,
                                      void *hist_in_buf, void *hist_out_buf,
                                      void *out_buf, const bm_pbr_params *params,
                                      bm_pbr_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || cfg == NULL || color_buf == NULL || gbuf_buf == NULL ||
        hist_out_buf == NULL || out_buf == NULL ||
        (prev_gbuf_buf == NULL) != (hist_in_buf == NULL)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_pbr_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const pbr_call cl = {ctx, host_mode(ctx)};
        pbr_job jb;
        st = svgf_prep(&cl, width, height, cfg, color_buf, 0u, gbuf_buf, 0u, prev_gbuf_buf,
                       0u, hist_in_buf, 0u, hist_out_buf, 0u, out_buf, 0u, &jb);
        if (st != BM_OK) return st;
        return run_sync(ctx, &jb, params, info);
    }
}
