// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/geom.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define GVS_CPU_THREADS 10u
#define GVS_ICP_ITERS 10u
#define GVS_BUILD_PROBE_RAYS 2048u
#define GVS_TRIAL_SAMPLES 5
#define GVS_TRIAL_WARM_NS 12000000ull
#define GVS_SPIN_TIMEOUT_NS 60000000000ull
#define GVS_MAX_CANDS 8

typedef enum gvs_kind {
    GVS_GPU_BVH_BUILD = 0,
    GVS_GPU_RAYCAST = 1,
    GVS_HETERO_RAYCAST = 2,
    GVS_GPU_POINT_NN = 3,
    GVS_HETERO_RADIUS = 4,
    GVS_HETERO_ICP = 5,
} gvs_kind;

typedef enum gvs_cand_type {
    GC_MTL_AS_FAST = 0,
    GC_MTL_AS_DEF = 1,
    GC_MTL_RT_FI = 2,
    GC_MTL_RT_DEF = 3,
    GC_MTL_RT_FAST = 4,
    GC_GCD_LBVH = 5,
    GC_MPSG_L1 = 6,
    GC_MPSG_L0 = 7,
    GC_GCD_ACCEL_ICP = 8,
} gvs_cand_type;

static id<MTLDevice> g_gvs_dev;
static id<MTLCommandQueue> g_gvs_q;
static id<MTLSharedEvent> g_gvs_ev;
static uint64_t g_gvs_sig;
static id<MTLComputePipelineState> g_gvs_rt_pso;

static NSString *const kAppleRtMsl = @
    "#include <metal_stdlib>\n"
    "#include <metal_raytracing>\n"
    "using namespace metal;\n"
    "using namespace metal::raytracing;\n"
    "\n"
    "struct VsRay32 {\n"
    "    float ox, oy, oz, t_min;\n"
    "    float dx, dy, dz, t_max;\n"
    "};\n"
    "\n"
    "struct VsHit16 {\n"
    "    float t;\n"
    "    float u;\n"
    "    float v;\n"
    "    uint tri_idx;\n"
    "};\n"
    "\n"
    "kernel void apple_rt_closest(\n"
    "    primitive_acceleration_structure accel [[buffer(0)]],\n"
    "    const device VsRay32 *rays [[buffer(1)]],\n"
    "    device VsHit16 *hits [[buffer(2)]],\n"
    "    constant uint &n_rays [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= n_rays) return;\n"
    "    VsRay32 r = rays[gid];\n"
    "    ray rt_ray;\n"
    "    rt_ray.origin = float3(r.ox, r.oy, r.oz);\n"
    "    rt_ray.direction = float3(r.dx, r.dy, r.dz);\n"
    "    rt_ray.min_distance = r.t_min;\n"
    "    rt_ray.max_distance = r.t_max;\n"
    "    intersector<triangle_data> inter;\n"
    "    inter.assume_geometry_type(geometry_type::triangle);\n"
    "    inter.force_opacity(forced_opacity::opaque);\n"
    "    inter.accept_any_intersection(false);\n"
    "    auto res = inter.intersect(rt_ray, accel);\n"
    "    VsHit16 h;\n"
    "    if (res.type == intersection_type::triangle) {\n"
    "        h.t = res.distance;\n"
    "        h.u = res.triangle_barycentric_coord.x;\n"
    "        h.v = res.triangle_barycentric_coord.y;\n"
    "        h.tri_idx = res.primitive_id;\n"
    "    } else {\n"
    "        h.t = r.t_max;\n"
    "        h.u = 0.0f;\n"
    "        h.v = 0.0f;\n"
    "        h.tri_idx = 0xFFFFFFFFu;\n"
    "    }\n"
    "    hits[gid] = h;\n"
    "}\n";

static bm_status gvs_open_metal(char *message, size_t message_size)
{
    if (g_gvs_dev != nil) {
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
    if (dev.supportsRaytracing) {
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kAppleRtMsl
                                               options:opts
                                                 error:&err];
        if (lib != nil) {
            id<MTLFunction> fn = [lib newFunctionWithName:@"apple_rt_closest"];
            if (fn != nil) {
                g_gvs_rt_pso = [dev newComputePipelineStateWithFunction:fn
                                                                  error:&err];
            }
        }
    }
    g_gvs_dev = dev;
    g_gvs_q = q;
    g_gvs_ev = ev;
    return BM_OK;
}

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(splitmix64(s) >> 11) * 0x1.0p-53;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static int is_gpu_cand(gvs_cand_type ct)
{
    return ct == GC_MTL_AS_FAST || ct == GC_MTL_AS_DEF ||
           ct == GC_MTL_RT_FI || ct == GC_MTL_RT_DEF ||
           ct == GC_MTL_RT_FAST || ct == GC_MPSG_L1 || ct == GC_MPSG_L0;
}

static bm_status wait_mtl_cb(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_gvs_sig;
        [cb encodeSignalEvent:g_gvs_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_gvs_ev.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > GVS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    return [g_gvs_dev newBufferWithLength:(bytes > 0u ? bytes : 16u)
                                  options:MTLResourceStorageModeShared];
}

// ---------------------------------------------------------------------------
// Independent 10-Core Pure-Double Reference BVH & Standard 10-Core GCD LBVH
// ---------------------------------------------------------------------------

static inline uint32_t morton_exp10(uint32_t v)
{
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

typedef struct gcd_bvh_node {
    float bmin[3];
    uint32_t left;
    float bmax[3];
    uint32_t right;
} gcd_bvh_node;

typedef struct gcd_bvh {
    uint32_t n;
    uint32_t n_nodes;
    int is_tris;
    gcd_bvh_node *nodes;
    uint32_t *leaf_parent;
    uint32_t *node_parent;
    uint32_t *s2o;
    uint32_t *morton0;
    uint32_t *morton1;
    uint32_t *idx0;
    uint32_t *hists;
    _Atomic uint32_t *visit;
    float *l_mn;
    float *l_mx;
    bm_geom_tri *tris;
    float *pts3;
} gcd_bvh;

static void gcd_bvh_free(gcd_bvh *b)
{
    if (b == NULL) {
        return;
    }
    free(b->nodes);
    free(b->leaf_parent);
    free(b->node_parent);
    free(b->s2o);
    free(b->morton0);
    free(b->morton1);
    free(b->idx0);
    free(b->hists);
    free((void *)b->visit);
    free(b->l_mn);
    free(b->l_mx);
    free(b->tris);
    free(b->pts3);
    free(b);
}

static gcd_bvh *gcd_bvh_alloc(uint32_t n, int is_tris)
{
    gcd_bvh *b = (gcd_bvh *)calloc(1u, sizeof(gcd_bvh));
    if (b == NULL) {
        return NULL;
    }
    b->n = n;
    b->n_nodes = (n > 1u) ? (n - 1u) : 0u;
    b->is_tris = is_tris;
    b->s2o = (uint32_t *)malloc((size_t)n * 4u);
    b->morton0 = (uint32_t *)malloc((size_t)n * 4u);
    b->morton1 = (uint32_t *)malloc((size_t)n * 4u);
    b->idx0 = (uint32_t *)malloc((size_t)n * 4u);
    b->hists = (uint32_t *)malloc((size_t)GVS_CPU_THREADS * 1024u * 4u);
    b->l_mn = (float *)malloc((size_t)n * 3u * sizeof(float));
    b->l_mx = (float *)malloc((size_t)n * 3u * sizeof(float));
    if (b->n_nodes > 0u) {
        b->nodes =
            (gcd_bvh_node *)malloc((size_t)b->n_nodes * sizeof(gcd_bvh_node));
        b->leaf_parent = (uint32_t *)malloc((size_t)n * 4u);
        b->node_parent = (uint32_t *)malloc((size_t)b->n_nodes * 4u);
        b->visit = (_Atomic uint32_t *)malloc((size_t)b->n_nodes * 4u);
    }
    if (is_tris) {
        b->tris = (bm_geom_tri *)malloc((size_t)n * sizeof(bm_geom_tri));
    } else {
        b->pts3 = (float *)malloc((size_t)n * 3u * sizeof(float));
    }
    if (b->s2o == NULL || b->morton0 == NULL || b->morton1 == NULL ||
        b->idx0 == NULL || b->hists == NULL || b->l_mn == NULL ||
        b->l_mx == NULL ||
        (b->n_nodes > 0u && (b->nodes == NULL || b->leaf_parent == NULL ||
                             b->node_parent == NULL || b->visit == NULL)) ||
        (is_tris && b->tris == NULL) || (!is_tris && b->pts3 == NULL)) {
        gcd_bvh_free(b);
        return NULL;
    }
    return b;
}

static inline int gcd_delta(const uint32_t *codes, int n, int i, int j)
{
    if (j < 0 || j >= n) {
        return -1;
    }
    uint32_t ki = codes[i], kj = codes[j];
    if (ki == kj) {
        return 32 + __builtin_clz((uint32_t)i ^ (uint32_t)j);
    }
    return __builtin_clz(ki ^ kj);
}

static void gcd_bvh_build(gcd_bvh *b, const void *src_geom)
{
    const uint32_t n = b->n;
    const uint32_t nt = GVS_CPU_THREADS;
    dispatch_queue_t gq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    float pmn[GVS_CPU_THREADS][3];
    float pmx[GVS_CPU_THREADS][3];
    float (*pmn_p)[3] = pmn;
    float (*pmx_p)[3] = pmx;
    dispatch_apply(nt, gq, ^(size_t p) {
        uint32_t lo = (uint32_t)(((uint64_t)p * n) / nt);
        uint32_t hi = (uint32_t)(((uint64_t)(p + 1u) * n) / nt);
        float mn[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
        float mx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        if (b->is_tris) {
            const bm_geom_tri *ts = (const bm_geom_tri *)src_geom;
            for (uint32_t i = lo; i < hi; i++) {
                for (int a = 0; a < 3; a++) {
                    float c = 0.5f * (fminf(ts[i].v0[a],
                                            fminf(ts[i].v1[a], ts[i].v2[a])) +
                                      fmaxf(ts[i].v0[a],
                                            fmaxf(ts[i].v1[a], ts[i].v2[a])));
                    if (c < mn[a]) mn[a] = c;
                    if (c > mx[a]) mx[a] = c;
                }
            }
        } else {
            const float *ps = (const float *)src_geom;
            for (uint32_t i = lo; i < hi; i++) {
                for (int a = 0; a < 3; a++) {
                    float c = ps[3u * i + (uint32_t)a];
                    if (c < mn[a]) mn[a] = c;
                    if (c > mx[a]) mx[a] = c;
                }
            }
        }
        for (int a = 0; a < 3; a++) {
            pmn_p[p][a] = mn[a];
            pmx_p[p][a] = mx[a];
        }
    });

    float cmin[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float cmax[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (uint32_t p = 0u; p < nt; p++) {
        for (int a = 0; a < 3; a++) {
            if (pmn[p][a] < cmin[a]) cmin[a] = pmn[p][a];
            if (pmx[p][a] > cmax[a]) cmax[a] = pmx[p][a];
        }
    }
    float sc[3];
    for (int a = 0; a < 3; a++) {
        float e = cmax[a] - cmin[a];
        sc[a] = (e > 0.0f) ? (1023.0f / e) : 0.0f;
    }

    if (n == 1u) {
        b->s2o[0] = 0u;
        if (b->is_tris) b->tris[0] = ((const bm_geom_tri *)src_geom)[0];
        else memcpy(b->pts3, src_geom, 12u);
        return;
    }

    const float cm0 = cmin[0], cm1 = cmin[1], cm2 = cmin[2];
    const float sc0 = sc[0], sc1 = sc[1], sc2 = sc[2];
    dispatch_apply(nt, gq, ^(size_t p) {
        uint32_t lo = (uint32_t)(((uint64_t)p * n) / nt);
        uint32_t hi = (uint32_t)(((uint64_t)(p + 1u) * n) / nt);
        uint32_t *h = b->hists + p * 1024u;
        memset(h, 0, 1024u * 4u);
        if (b->is_tris) {
            const bm_geom_tri *ts = (const bm_geom_tri *)src_geom;
            for (uint32_t i = lo; i < hi; i++) {
                float cx = 0.5f * (fminf(ts[i].v0[0], fminf(ts[i].v1[0], ts[i].v2[0])) +
                                   fmaxf(ts[i].v0[0], fmaxf(ts[i].v1[0], ts[i].v2[0])));
                float cy = 0.5f * (fminf(ts[i].v0[1], fminf(ts[i].v1[1], ts[i].v2[1])) +
                                   fmaxf(ts[i].v0[1], fmaxf(ts[i].v1[1], ts[i].v2[1])));
                float cz = 0.5f * (fminf(ts[i].v0[2], fminf(ts[i].v1[2], ts[i].v2[2])) +
                                   fmaxf(ts[i].v0[2], fmaxf(ts[i].v1[2], ts[i].v2[2])));
                uint32_t qx = (uint32_t)fminf(fmaxf((cx - cm0) * sc0, 0.0f), 1023.0f);
                uint32_t qy = (uint32_t)fminf(fmaxf((cy - cm1) * sc1, 0.0f), 1023.0f);
                uint32_t qz = (uint32_t)fminf(fmaxf((cz - cm2) * sc2, 0.0f), 1023.0f);
                uint32_t m = (morton_exp10(qx) << 2) |
                             (morton_exp10(qy) << 1) | morton_exp10(qz);
                b->morton0[i] = m;
                b->idx0[i] = i;
                h[m & 1023u]++;
            }
        } else {
            const float *ps = (const float *)src_geom;
            for (uint32_t i = lo; i < hi; i++) {
                uint32_t qx = (uint32_t)fminf(fmaxf((ps[3u * i + 0u] - cm0) * sc0, 0.0f), 1023.0f);
                uint32_t qy = (uint32_t)fminf(fmaxf((ps[3u * i + 1u] - cm1) * sc1, 0.0f), 1023.0f);
                uint32_t qz = (uint32_t)fminf(fmaxf((ps[3u * i + 2u] - cm2) * sc2, 0.0f), 1023.0f);
                uint32_t m = (morton_exp10(qx) << 2) |
                             (morton_exp10(qy) << 1) | morton_exp10(qz);
                b->morton0[i] = m;
                b->idx0[i] = i;
                h[m & 1023u]++;
            }
        }
    });

    // 3-pass 10-bit LSD radix sort under GCD.
    uint32_t *ks[2] = {b->morton0, b->morton1};
    uint32_t *vs[2] = {b->idx0, b->s2o};
    for (uint32_t pass = 0u; pass < 3u; pass++) {
        const uint32_t si = pass & 1u;
        const uint32_t di = si ^ 1u;
        const uint32_t sh = pass * 10u;
        const uint32_t *ik = ks[si];
        const uint32_t *iv = vs[si];
        uint32_t *ok = ks[di];
        uint32_t *ov = vs[di];
        if (pass > 0u) {
            dispatch_apply(nt, gq, ^(size_t p) {
                uint32_t lo = (uint32_t)(((uint64_t)p * n) / nt);
                uint32_t hi = (uint32_t)(((uint64_t)(p + 1u) * n) / nt);
                uint32_t *h = b->hists + p * 1024u;
                memset(h, 0, 1024u * 4u);
                for (uint32_t i = lo; i < hi; i++) {
                    h[(ik[i] >> sh) & 1023u]++;
                }
            });
        }
        uint32_t tot = 0u;
        for (uint32_t bin = 0u; bin < 1024u; bin++) {
            for (uint32_t p = 0u; p < nt; p++) {
                uint32_t *sl = &b->hists[p * 1024u + bin];
                uint32_t c = *sl;
                *sl = tot;
                tot += c;
            }
        }
        dispatch_apply(nt, gq, ^(size_t p) {
            uint32_t lo = (uint32_t)(((uint64_t)p * n) / nt);
            uint32_t hi = (uint32_t)(((uint64_t)(p + 1u) * n) / nt);
            uint32_t off[1024];
            memcpy(off, b->hists + p * 1024u, sizeof off);
            for (uint32_t i = lo; i < hi; i++) {
                uint32_t k = ik[i];
                uint32_t dst = off[(k >> sh) & 1023u]++;
                ok[dst] = k;
                ov[dst] = iv[i];
            }
        });
    }

    const uint32_t nn = b->n_nodes;
    const uint32_t *codes = b->morton1;
    dispatch_apply(nt, gq, ^(size_t p) {
        uint32_t lo = (uint32_t)(((uint64_t)p * nn) / nt);
        uint32_t hi = (uint32_t)(((uint64_t)(p + 1u) * nn) / nt);
        for (uint32_t ui = lo; ui < hi; ui++) {
            int i = (int)ui;
            int d = (gcd_delta(codes, (int)n, i, i + 1) -
                     gcd_delta(codes, (int)n, i, i - 1)) >= 0
                        ? 1
                        : -1;
            int dm = gcd_delta(codes, (int)n, i, i - d);
            int lmax = 2;
            while (gcd_delta(codes, (int)n, i, i + lmax * d) > dm) lmax <<= 1;
            int l = 0;
            for (int t = lmax >> 1; t >= 1; t >>= 1) {
                if (gcd_delta(codes, (int)n, i, i + (l + t) * d) > dm) l += t;
            }
            int j = i + l * d;
            int dn = gcd_delta(codes, (int)n, i, j);
            int slo = 0, shi = l;
            while (shi - slo > 1) {
                int mid = slo + ((shi - slo) >> 1);
                if (gcd_delta(codes, (int)n, i, i + mid * d) > dn) slo = mid;
                else shi = mid;
            }
            int gamma = i + slo * d + (d < 0 ? -1 : 0);
            int first = (i < j) ? i : j;
            int last = (i > j) ? i : j;
            if (first == gamma) {
                b->nodes[ui].left = 0x80000000u | (uint32_t)gamma;
                b->leaf_parent[gamma] = ui;
            } else {
                b->nodes[ui].left = (uint32_t)gamma;
                b->node_parent[gamma] = ui;
            }
            if (last == gamma + 1) {
                b->nodes[ui].right = 0x80000000u | (uint32_t)(gamma + 1);
                b->leaf_parent[gamma + 1] = ui;
            } else {
                b->nodes[ui].right = (uint32_t)(gamma + 1);
                b->node_parent[gamma + 1] = ui;
            }
            if (ui == 0u) b->node_parent[0] = 0xFFFFFFFFu;
            atomic_store_explicit(&b->visit[ui], 0u, memory_order_relaxed);
        }
    });

    // Bottom-up atomic refit (storing per-node AABB; pre-allocated scratch).
    float *l_mn = b->l_mn;
    float *l_mx = b->l_mx;
    dispatch_apply(nt, gq, ^(size_t p) {
        uint32_t lo = (uint32_t)(((uint64_t)p * n) / nt);
        uint32_t hi = (uint32_t)(((uint64_t)(p + 1u) * n) / nt);
        for (uint32_t k = lo; k < hi; k++) {
            uint32_t orig = b->s2o[k];
            if (b->is_tris) {
                bm_geom_tri t = ((const bm_geom_tri *)src_geom)[orig];
                b->tris[k] = t;
                for (int a = 0; a < 3; a++) {
                    float lo_a = fminf(t.v0[a], fminf(t.v1[a], t.v2[a]));
                    float hi_a = fmaxf(t.v0[a], fmaxf(t.v1[a], t.v2[a]));
                    l_mn[3u * k + (uint32_t)a] = lo_a - 1e-5f * (1.0f + fabsf(lo_a));
                    l_mx[3u * k + (uint32_t)a] = hi_a + 1e-5f * (1.0f + fabsf(hi_a));
                }
            } else {
                const float *ps = (const float *)src_geom + (size_t)orig * 3u;
                b->pts3[3u * k + 0u] = ps[0];
                b->pts3[3u * k + 1u] = ps[1];
                b->pts3[3u * k + 2u] = ps[2];
                for (int a = 0; a < 3; a++) {
                    l_mn[3u * k + (uint32_t)a] = ps[a] - 1e-5f * (1.0f + fabsf(ps[a]));
                    l_mx[3u * k + (uint32_t)a] = ps[a] + 1e-5f * (1.0f + fabsf(ps[a]));
                }
            }
        }
    });

    dispatch_apply(nt, gq, ^(size_t p) {
        uint32_t lo = (uint32_t)(((uint64_t)p * n) / nt);
        uint32_t hi = (uint32_t)(((uint64_t)(p + 1u) * n) / nt);
        for (uint32_t k = lo; k < hi; k++) {
            uint32_t cur = b->leaf_parent[k];
            while (cur != 0xFFFFFFFFu) {
                if (atomic_fetch_add_explicit(&b->visit[cur], 1u,
                                              memory_order_acq_rel) == 0u) {
                    break;
                }
                uint32_t lc = b->nodes[cur].left;
                uint32_t rc = b->nodes[cur].right;
                const float *l0 = (lc & 0x80000000u)
                                      ? (l_mn + 3u * (lc & 0x7FFFFFFFu))
                                      : b->nodes[lc].bmin;
                const float *l1 = (lc & 0x80000000u)
                                      ? (l_mx + 3u * (lc & 0x7FFFFFFFu))
                                      : b->nodes[lc].bmax;
                const float *r0 = (rc & 0x80000000u)
                                      ? (l_mn + 3u * (rc & 0x7FFFFFFFu))
                                      : b->nodes[rc].bmin;
                const float *r1 = (rc & 0x80000000u)
                                      ? (l_mx + 3u * (rc & 0x7FFFFFFFu))
                                      : b->nodes[rc].bmax;
                for (int a = 0; a < 3; a++) {
                    b->nodes[cur].bmin[a] = fminf(l0[a], r0[a]);
                    b->nodes[cur].bmax[a] = fmaxf(l1[a], r1[a]);
                }
                cur = b->node_parent[cur];
            }
        }
    });
}

static inline int gcd_slab(const float orig[3], const float inv_d[3],
                           const int neg[3], float tmin, float tmax,
                           const float bmin[3], const float bmax[3],
                           float *tnear)
{
    float tx0 = ((neg[0] ? bmax[0] : bmin[0]) - orig[0]) * inv_d[0];
    float tx1 = ((neg[0] ? bmin[0] : bmax[0]) - orig[0]) * inv_d[0];
    float ty0 = ((neg[1] ? bmax[1] : bmin[1]) - orig[1]) * inv_d[1];
    float ty1 = ((neg[1] ? bmin[1] : bmax[1]) - orig[1]) * inv_d[1];
    float tz0 = ((neg[2] ? bmax[2] : bmin[2]) - orig[2]) * inv_d[2];
    float tz1 = ((neg[2] ? bmin[2] : bmax[2]) - orig[2]) * inv_d[2];
    float tn = fmaxf(fmaxf(tmin, tx0), fmaxf(ty0, tz0));
    float tf = fminf(fminf(tmax, tx1), fminf(ty1, tz1));
    *tnear = tn;
    return tn <= tf;
}

static void gcd_bvh_raycast(const gcd_bvh *b, uint32_t n_rays,
                            const bm_geom_ray *rays, bm_geom_hit *hits,
                            int use_double_tri)
{
    dispatch_queue_t gq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t nblk = (n_rays >= 256u) ? 40u : 1u;
    dispatch_apply(nblk, gq, ^(size_t blk) {
        uint32_t lo = (uint32_t)(((uint64_t)blk * n_rays) / nblk);
        uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n_rays) / nblk);
        uint32_t st_n[64];
        for (uint32_t ri = lo; ri < hi; ri++) {
            const bm_geom_ray *r = &rays[ri];
            double bt = r->t_max, bu = 0.0, bv = 0.0;
            uint32_t bidx = BM_GEOM_INVALID_IDX;
            float inv_d[3] = {1.0f / r->dir[0], 1.0f / r->dir[1],
                              1.0f / r->dir[2]};
            int neg[3] = {signbit(inv_d[0]) != 0, signbit(inv_d[1]) != 0,
                          signbit(inv_d[2]) != 0};
            uint32_t sp = 0u;
            uint32_t root = (b->n == 1u) ? 0x80000000u : 0u;
            st_n[sp++] = root;
            while (sp > 0u) {
                uint32_t u = st_n[--sp];
                if (u & 0x80000000u) {
                    uint32_t k = u & 0x7FFFFFFFu;
                    const bm_geom_tri *tr = &b->tris[k];
                    uint32_t orig_id = b->s2o[k];
                    if (use_double_tri) {
                        double v0x = tr->v0[0], v0y = tr->v0[1], v0z = tr->v0[2];
                        double e1x = (double)tr->v1[0] - v0x;
                        double e1y = (double)tr->v1[1] - v0y;
                        double e1z = (double)tr->v1[2] - v0z;
                        double e2x = (double)tr->v2[0] - v0x;
                        double e2y = (double)tr->v2[1] - v0y;
                        double e2z = (double)tr->v2[2] - v0z;
                        double dx = r->dir[0], dy = r->dir[1], dz = r->dir[2];
                        double px = dy * e2z - dz * e2y;
                        double py = dz * e2x - dx * e2z;
                        double pz = dx * e2y - dy * e2x;
                        double det = e1x * px + e1y * py + e1z * pz;
                        if (det != 0.0) {
                            double inv = 1.0 / det;
                            double tx = (double)r->origin[0] - v0x;
                            double ty = (double)r->origin[1] - v0y;
                            double tz = (double)r->origin[2] - v0z;
                            double uu = (tx * px + ty * py + tz * pz) * inv;
                            if (uu >= 0.0 && uu <= 1.0) {
                                double qx = ty * e1z - tz * e1y;
                                double qy = tz * e1x - tx * e1z;
                                double qz = tx * e1y - ty * e1x;
                                double vv = (dx * qx + dy * qy + dz * qz) * inv;
                                if (vv >= 0.0 && uu + vv <= 1.0) {
                                    double tt = (e2x * qx + e2y * qy + e2z * qz) * inv;
                                    if (tt >= (double)r->t_min &&
                                        (tt < bt || (tt == bt && orig_id < bidx))) {
                                        bt = tt; bu = uu; bv = vv; bidx = orig_id;
                                    }
                                }
                            }
                        }
                    } else {
                        float e1x = tr->v1[0] - tr->v0[0];
                        float e1y = tr->v1[1] - tr->v0[1];
                        float e1z = tr->v1[2] - tr->v0[2];
                        float e2x = tr->v2[0] - tr->v0[0];
                        float e2y = tr->v2[1] - tr->v0[1];
                        float e2z = tr->v2[2] - tr->v0[2];
                        float px = r->dir[1] * e2z - r->dir[2] * e2y;
                        float py = r->dir[2] * e2x - r->dir[0] * e2z;
                        float pz = r->dir[0] * e2y - r->dir[1] * e2x;
                        float det = e1x * px + e1y * py + e1z * pz;
                        if (det != 0.0f) {
                            float inv = 1.0f / det;
                            float tx = r->origin[0] - tr->v0[0];
                            float ty = r->origin[1] - tr->v0[1];
                            float tz = r->origin[2] - tr->v0[2];
                            float uu = (tx * px + ty * py + tz * pz) * inv;
                            if (uu >= 0.0f && uu <= 1.0f) {
                                float qx = ty * e1z - tz * e1y;
                                float qy = tz * e1x - tx * e1z;
                                float qz = tx * e1y - ty * e1x;
                                float vv = (r->dir[0] * qx + r->dir[1] * qy + r->dir[2] * qz) * inv;
                                if (vv >= 0.0f && uu + vv <= 1.0f) {
                                    float tt = (e2x * qx + e2y * qy + e2z * qz) * inv;
                                    if (tt >= r->t_min &&
                                        ((double)tt < bt || ((double)tt == bt && orig_id < bidx))) {
                                        bt = tt; bu = uu; bv = vv; bidx = orig_id;
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                const gcd_bvh_node *nd = &b->nodes[u];
                uint32_t lc = nd->left, rc = nd->right;
                float tl = 0.0f, tr = 0.0f;
                int hl = (lc & 0x80000000u)
                             ? 1
                             : gcd_slab(r->origin, inv_d, neg, r->t_min,
                                        (float)bt, b->nodes[lc].bmin,
                                        b->nodes[lc].bmax, &tl);
                int hr = (rc & 0x80000000u)
                             ? 1
                             : gcd_slab(r->origin, inv_d, neg, r->t_min,
                                        (float)bt, b->nodes[rc].bmin,
                                        b->nodes[rc].bmax, &tr);
                if (hl && hr) {
                    if (tl <= tr) {
                        if (sp + 2u <= 64u) { st_n[sp++] = rc; st_n[sp++] = lc; }
                    } else {
                        if (sp + 2u <= 64u) { st_n[sp++] = lc; st_n[sp++] = rc; }
                    }
                } else if (hl) {
                    if (sp < 64u) st_n[sp++] = lc;
                } else if (hr) {
                    if (sp < 64u) st_n[sp++] = rc;
                }
            }
            hits[ri] = (bm_geom_hit){(float)bt, (float)bu, (float)bv, bidx};
        }
    });
}

static inline double pt_box_d2_d(const float q[3], const float bmin[3],
                                 const float bmax[3])
{
    double dx = fmax(fmax((double)bmin[0] - (double)q[0], 0.0),
                     (double)q[0] - (double)bmax[0]);
    double dy = fmax(fmax((double)bmin[1] - (double)q[1], 0.0),
                     (double)q[1] - (double)bmax[1]);
    double dz = fmax(fmax((double)bmin[2] - (double)q[2], 0.0),
                     (double)q[2] - (double)bmax[2]);
    return dx * dx + dy * dy + dz * dz;
}

static inline void gcd_point_nn_one(const gcd_bvh *b, const float q[3],
                                    int use_double, uint32_t *idx_out,
                                    double *d2_out, float pt_out[3])
{
    double bd2 = INFINITY;
    uint32_t bidx = BM_GEOM_INVALID_IDX;
    uint32_t st_n[64];
    double st_d[64];
    uint32_t sp = 0u;
    if (b->n == 1u) {
        double dx = (double)b->pts3[0] - (double)q[0];
        double dy = (double)b->pts3[1] - (double)q[1];
        double dz = (double)b->pts3[2] - (double)q[2];
        *idx_out = b->s2o[0];
        if (d2_out != NULL) *d2_out = dx * dx + dy * dy + dz * dz;
        if (pt_out != NULL) memcpy(pt_out, b->pts3, 12u);
        return;
    }
    st_n[sp] = 0u;
    st_d[sp] = 0.0;
    sp++;
    while (sp > 0u) {
        sp--;
        if (st_d[sp] > bd2) continue;
        uint32_t u = st_n[sp];
        if (u & 0x80000000u) {
            uint32_t k = u & 0x7FFFFFFFu;
            const float *p = b->pts3 + 3u * k;
            double d2;
            if (use_double) {
                double dx = (double)p[0] - (double)q[0];
                double dy = (double)p[1] - (double)q[1];
                double dz = (double)p[2] - (double)q[2];
                d2 = dx * dx + dy * dy + dz * dz;
            } else {
                float dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
                d2 = (double)(dx * dx + dy * dy + dz * dz);
            }
            uint32_t oid = b->s2o[k];
            if (d2 < bd2 || (d2 == bd2 && oid < bidx)) {
                bd2 = d2;
                bidx = oid;
                if (pt_out != NULL) {
                    pt_out[0] = p[0]; pt_out[1] = p[1]; pt_out[2] = p[2];
                }
            }
            continue;
        }
        const gcd_bvh_node *nd = &b->nodes[u];
        uint32_t lc = nd->left, rc = nd->right;
        double dl = (lc & 0x80000000u)
                        ? 0.0
                        : pt_box_d2_d(q, b->nodes[lc].bmin, b->nodes[lc].bmax);
        double dr = (rc & 0x80000000u)
                        ? 0.0
                        : pt_box_d2_d(q, b->nodes[rc].bmin, b->nodes[rc].bmax);
        if (dl <= dr) {
            if (dr <= bd2 && sp < 64u) { st_n[sp] = rc; st_d[sp] = dr; sp++; }
            if (dl <= bd2 && sp < 64u) { st_n[sp] = lc; st_d[sp] = dl; sp++; }
        } else {
            if (dl <= bd2 && sp < 64u) { st_n[sp] = lc; st_d[sp] = dl; sp++; }
            if (dr <= bd2 && sp < 64u) { st_n[sp] = rc; st_d[sp] = dr; sp++; }
        }
    }
    *idx_out = bidx;
    if (d2_out != NULL) *d2_out = bd2;
}

static void gcd_bvh_point_nn(const gcd_bvh *b, uint32_t nq, const float *qs3,
                             uint32_t *idx_out, float *d2_out, int use_double)
{
    dispatch_queue_t gq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t nblk = (nq >= 256u) ? 40u : 1u;
    dispatch_apply(nblk, gq, ^(size_t blk) {
        uint32_t lo = (uint32_t)(((uint64_t)blk * nq) / nblk);
        uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * nq) / nblk);
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t bi = 0u;
            double bd = 0.0;
            gcd_point_nn_one(b, qs3 + 3u * i, use_double, &bi, &bd, NULL);
            idx_out[i] = bi;
            if (d2_out != NULL) d2_out[i] = (float)bd;
        }
    });
}

static void gcd_bvh_radius(const gcd_bvh *b, uint32_t nq, const float *qs3,
                           float radius, uint32_t *counts, int use_double)
{
    const double r2d = (double)radius * (double)radius;
    const float r2f = radius * radius;
    dispatch_queue_t gq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t nblk = (nq >= 256u) ? 40u : 1u;
    dispatch_apply(nblk, gq, ^(size_t blk) {
        uint32_t lo = (uint32_t)(((uint64_t)blk * nq) / nblk);
        uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * nq) / nblk);
        uint32_t st_n[64];
        for (uint32_t i = lo; i < hi; i++) {
            const float *q = qs3 + 3u * i;
            uint32_t sp = 0u, acc = 0u;
            st_n[sp++] = (b->n == 1u) ? 0x80000000u : 0u;
            while (sp > 0u) {
                uint32_t u = st_n[--sp];
                if (u & 0x80000000u) {
                    const float *p = b->pts3 + 3u * (u & 0x7FFFFFFFu);
                    if (use_double) {
                        double dx = (double)p[0] - (double)q[0];
                        double dy = (double)p[1] - (double)q[1];
                        double dz = (double)p[2] - (double)q[2];
                        if (dx * dx + dy * dy + dz * dz <= r2d) acc++;
                    } else {
                        float dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
                        if (dx * dx + dy * dy + dz * dz <= r2f) acc++;
                    }
                    continue;
                }
                const gcd_bvh_node *nd = &b->nodes[u];
                if (pt_box_d2_d(q, nd->bmin, nd->bmax) > r2d) continue;
                if (sp + 2u <= 64u) {
                    st_n[sp++] = nd->right;
                    st_n[sp++] = nd->left;
                }
            }
            counts[i] = acc;
        }
    });
}

static void gcd_bvh_radius_ref_bounds(const gcd_bvh *b, uint32_t nq,
                                      const float *qs3, float radius,
                                      uint32_t *lo_counts, uint32_t *hi_counts)
{
    const double r2d = (double)radius * (double)radius;
    const double r2_lo = r2d * (1.0 - 4e-6);
    const double r2_hi = r2d * (1.0 + 4e-6);
    dispatch_queue_t gq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t nblk = (nq >= 256u) ? 40u : 1u;
    dispatch_apply(nblk, gq, ^(size_t blk) {
        uint32_t lo = (uint32_t)(((uint64_t)blk * nq) / nblk);
        uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * nq) / nblk);
        uint32_t st_n[64];
        for (uint32_t i = lo; i < hi; i++) {
            const float *q = qs3 + 3u * i;
            uint32_t sp = 0u, acc_lo = 0u, acc_hi = 0u;
            st_n[sp++] = (b->n == 1u) ? 0x80000000u : 0u;
            while (sp > 0u) {
                uint32_t u = st_n[--sp];
                if (u & 0x80000000u) {
                    const float *p = b->pts3 + 3u * (u & 0x7FFFFFFFu);
                    double dx = (double)p[0] - (double)q[0];
                    double dy = (double)p[1] - (double)q[1];
                    double dz = (double)p[2] - (double)q[2];
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 <= r2_hi) {
                        acc_hi++;
                        if (d2 <= r2_lo) acc_lo++;
                    }
                    continue;
                }
                const gcd_bvh_node *nd = &b->nodes[u];
                if (pt_box_d2_d(q, nd->bmin, nd->bmax) > r2_hi) continue;
                if (sp + 2u <= 64u) {
                    st_n[sp++] = nd->right;
                    st_n[sp++] = nd->left;
                }
            }
            lo_counts[i] = acc_lo;
            hi_counts[i] = acc_hi;
        }
    });
}

// 10-core GCD LBVH + Accelerate $NEWLAPACK dgesvd_ 10-iteration rigid ICP.
static void gcd_accel_icp(const gcd_bvh *b, uint32_t n_src, const float *src,
                          uint32_t iters, int use_double_nn, float R_out[9],
                          float t_out[3], double *rmse_out, uint32_t *inliers_out)
{
    float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float t[3] = {0, 0, 0};
    double rmse = 0.0;
    dispatch_queue_t gq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t nt = GVS_CPU_THREADS;

    for (uint32_t it = 0u; it < iters; it++) {
        double sp[GVS_CPU_THREADS][3];
        double sq[GVS_CPU_THREADS][3];
        double spq[GVS_CPU_THREADS][9];
        double sp2[GVS_CPU_THREADS];
        double sq2[GVS_CPU_THREADS];
        double (*sp_p)[3] = sp;
        double (*sq_p)[3] = sq;
        double (*spq_p)[9] = spq;
        double *sp2_p = sp2;
        double *sq2_p = sq2;
        const float r0 = R[0], r1 = R[1], r2 = R[2];
        const float r3 = R[3], r4 = R[4], r5 = R[5];
        const float r6 = R[6], r7 = R[7], r8 = R[8];
        const float t0 = t[0], t1 = t[1], t2 = t[2];

        dispatch_apply(nt, gq, ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n_src) / nt);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n_src) / nt);
            double lp[3] = {0, 0, 0}, lq[3] = {0, 0, 0}, lpq[9] = {0};
            double lp2 = 0.0, lq2 = 0.0;
            for (uint32_t i = lo; i < hi; i++) {
                const float *p = src + 3u * i;
                float pt[3] = {r0 * p[0] + r1 * p[1] + r2 * p[2] + t0,
                               r3 * p[0] + r4 * p[1] + r5 * p[2] + t1,
                               r6 * p[0] + r7 * p[1] + r8 * p[2] + t2};
                uint32_t ni = 0u;
                float qn[3] = {0, 0, 0};
                gcd_point_nn_one(b, pt, use_double_nn, &ni, NULL, qn);
                double px = p[0], py = p[1], pz = p[2];
                double qx = qn[0], qy = qn[1], qz = qn[2];
                lp[0] += px; lp[1] += py; lp[2] += pz;
                lq[0] += qx; lq[1] += qy; lq[2] += qz;
                lpq[0] += px * qx; lpq[1] += px * qy; lpq[2] += px * qz;
                lpq[3] += py * qx; lpq[4] += py * qy; lpq[5] += py * qz;
                lpq[6] += pz * qx; lpq[7] += pz * qy; lpq[8] += pz * qz;
                lp2 += px * px + py * py + pz * pz;
                lq2 += qx * qx + qy * qy + qz * qz;
            }
            memcpy(sp_p[blk], lp, sizeof lp);
            memcpy(sq_p[blk], lq, sizeof lq);
            memcpy(spq_p[blk], lpq, sizeof lpq);
            sp2_p[blk] = lp2;
            sq2_p[blk] = lq2;
        });

        double mp[3] = {0}, mq[3] = {0}, pq[9] = {0}, ssp = 0.0, ssq = 0.0;
        for (size_t blk = 0; blk < nt; blk++) {
            for (int a = 0; a < 3; a++) { mp[a] += sp[blk][a]; mq[a] += sq[blk][a]; }
            for (int a = 0; a < 9; a++) pq[a] += spq[blk][a];
            ssp += sp2[blk]; ssq += sq2[blk];
        }
        double inv_n = 1.0 / (double)n_src;
        for (int a = 0; a < 3; a++) { mp[a] *= inv_n; mq[a] *= inv_n; }
        // Column-major H for LAPACK dgesvd_: H_col[b*3 + a] = H[a][b].
        double H_col[9], H_row[3][3];
        for (int a = 0; a < 3; a++) {
            for (int c = 0; c < 3; c++) {
                double v = pq[a * 3 + c] - (double)n_src * mp[a] * mq[c];
                H_row[a][c] = v;
                H_col[c * 3 + a] = v;
            }
        }
        char job = 'A';
        __LAPACK_int m3 = 3, n3 = 3, lda = 3, ldu = 3, ldvt = 3, lwork = 64, info = 0;
        double S[3], U[9], VT[9], work[64];
        dgesvd_(&job, &job, &m3, &n3, H_col, &lda, S, U, &ldu, VT, &ldvt, work,
                &lwork, &info);
        // U, VT are column-major: U_row[r][c] = U[c*3 + r], V_row[r][c] = VT[r*3 + c].
        double Um[3][3], Vm[3][3];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                Um[r][c] = U[c * 3 + r];
                Vm[r][c] = VT[r * 3 + c];
            }
        }
        double du = Um[0][0] * (Um[1][1] * Um[2][2] - Um[1][2] * Um[2][1]) -
                    Um[0][1] * (Um[1][0] * Um[2][2] - Um[1][2] * Um[2][0]) +
                    Um[0][2] * (Um[1][0] * Um[2][1] - Um[1][1] * Um[2][0]);
        double dv = Vm[0][0] * (Vm[1][1] * Vm[2][2] - Vm[1][2] * Vm[2][1]) -
                    Vm[0][1] * (Vm[1][0] * Vm[2][2] - Vm[1][2] * Vm[2][0]) +
                    Vm[0][2] * (Vm[1][0] * Vm[2][1] - Vm[1][1] * Vm[2][0]);
        double s2 = (du * dv < 0.0) ? -1.0 : 1.0;
        double Rd[3][3];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                Rd[r][c] = Vm[r][0] * Um[c][0] + Vm[r][1] * Um[c][1] +
                           s2 * Vm[r][2] * Um[c][2];
                R[r * 3 + c] = (float)Rd[r][c];
            }
            t[r] = (float)(mq[r] - (Rd[r][0] * mp[0] + Rd[r][1] * mp[1] +
                                    Rd[r][2] * mp[2]));
        }
        double tr_rh = 0.0;
        for (int a = 0; a < 3; a++) {
            for (int c = 0; c < 3; c++) tr_rh += Rd[a][c] * H_row[c][a];
        }
        double e2 = (ssp - (double)n_src * (mp[0] * mp[0] + mp[1] * mp[1] + mp[2] * mp[2])) +
                    (ssq - (double)n_src * (mq[0] * mq[0] + mq[1] * mq[1] + mq[2] * mq[2])) -
                    2.0 * tr_rh;
        rmse = sqrt((e2 > 0.0 ? e2 : 0.0) * inv_n);
    }
    memcpy(R_out, R, sizeof R);
    memcpy(t_out, t, sizeof t);
    *rmse_out = rmse;
    *inliers_out = n_src;
}

// ---------------------------------------------------------------------------
// Deterministic Realistic 3D Geometry Generators
// ---------------------------------------------------------------------------

// Generates T non-degenerate, well-conditioned triangles arranged across a
// 3D multi-layer undulating heightfield grid (realistic spatial locality).
static void gen_scene_tris(uint32_t n_tris, uint64_t seed, bm_geom_tri *tris)
{
    const uint32_t layers = 4u;
    const uint32_t per_layer = (n_tris + layers - 1u) / layers;
    const uint32_t quads = (per_layer + 1u) / 2u;
    uint32_t side = (uint32_t)ceil(sqrt((double)quads));
    if (side < 1u) side = 1u;
    const float cell = 200.0f / (float)side;
    const size_t nt = GVS_CPU_THREADS;
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t blk) {
                       uint32_t lo = (uint32_t)(((uint64_t)blk * n_tris) / nt);
                       uint32_t hi =
                           (uint32_t)(((uint64_t)(blk + 1u) * n_tris) / nt);
                       for (uint32_t i = lo; i < hi; i++) {
                           uint32_t lay = i % layers;
                           uint32_t li = i / layers;
                           uint32_t qid = li >> 1;
                           uint32_t half = li & 1u;
                           uint32_t gx = qid % side;
                           uint32_t gy = qid / side;
                           float x0 = -100.0f + (float)gx * cell;
                           float y0 = -100.0f + (float)gy * cell;
                           float x1 = x0 + cell * 0.92f;
                           float y1 = y0 + cell * 0.92f;
                           float zbase = -15.0f + (float)lay * 10.0f;
                           uint64_t s = seed ^ ((uint64_t)(i + 1u) * 0x9E3779B97F4A7C15ull);
                           float z00 = zbase + (float)(1.8 * sin(0.07 * x0) * cos(0.07 * y0) + 0.15 * rng_u01(&s));
                           float z10 = zbase + (float)(1.8 * sin(0.07 * x1) * cos(0.07 * y0) + 0.15 * rng_u01(&s));
                           float z01 = zbase + (float)(1.8 * sin(0.07 * x0) * cos(0.07 * y1) + 0.15 * rng_u01(&s));
                           float z11 = zbase + (float)(1.8 * sin(0.07 * x1) * cos(0.07 * y1) + 0.15 * rng_u01(&s));
                           if (half == 0u) {
                               tris[i].v0[0] = x0; tris[i].v0[1] = y0; tris[i].v0[2] = z00;
                               tris[i].v1[0] = x1; tris[i].v1[1] = y0; tris[i].v1[2] = z10;
                               tris[i].v2[0] = x0; tris[i].v2[1] = y1; tris[i].v2[2] = z01;
                           } else {
                               tris[i].v0[0] = x1; tris[i].v0[1] = y0; tris[i].v0[2] = z10;
                               tris[i].v1[0] = x1; tris[i].v1[1] = y1; tris[i].v1[2] = z11;
                               tris[i].v2[0] = x0; tris[i].v2[1] = y1; tris[i].v2[2] = z01;
                           }
                       }
                   });
}

// Generates spatially coherent primary camera rays cast onto the 3D scene.
static void gen_scene_rays(uint32_t n_rays, uint64_t seed, bm_geom_ray *rays)
{
    uint32_t rw = (uint32_t)ceil(sqrt((double)n_rays));
    if (rw < 1u) rw = 1u;
    const size_t nt = GVS_CPU_THREADS;
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t blk) {
                       uint32_t lo = (uint32_t)(((uint64_t)blk * n_rays) / nt);
                       uint32_t hi =
                           (uint32_t)(((uint64_t)(blk + 1u) * n_rays) / nt);
                       for (uint32_t i = lo; i < hi; i++) {
                           uint32_t px = i % rw;
                           uint32_t py = i / rw;
                           uint64_t s = seed ^ ((uint64_t)(i + 1u) * 0xBF58476D1CE4E5B9ull);
                           float u = ((float)px + (float)rng_u01(&s) * 0.7f + 0.15f) / (float)rw;
                           float v = ((float)py + (float)rng_u01(&s) * 0.7f + 0.15f) / (float)rw;
                           float tx = -108.0f + u * 216.0f;
                           float ty = -108.0f + v * 216.0f;
                           float ox = tx * 0.35f;
                           float oy = ty * 0.35f;
                           float oz = 85.0f;
                           float dx = tx - ox;
                           float dy = ty - oy;
                           float dz = -100.0f;
                           float inv = 1.0f / sqrtf(dx * dx + dy * dy + dz * dz);
                           rays[i].origin[0] = ox;
                           rays[i].origin[1] = oy;
                           rays[i].origin[2] = oz;
                           rays[i].t_min = 0.01f;
                           rays[i].dir[0] = dx * inv;
                           rays[i].dir[1] = dy * inv;
                           rays[i].dir[2] = dz * inv;
                           rays[i].t_max = 300.0f;
                       }
                   });
}

// Generates spatially coherent 3D point cloud & query cloud on a 3D manifold.
static void gen_point_clouds(uint32_t m, uint32_t q, uint64_t seed, float *pts,
                             float *qs)
{
    const size_t nt = GVS_CPU_THREADS;
    uint32_t mw = (uint32_t)ceil(sqrt((double)m));
    if (mw < 1u) mw = 1u;
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t blk) {
                       uint32_t lo = (uint32_t)(((uint64_t)blk * m) / nt);
                       uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * m) / nt);
                       for (uint32_t i = lo; i < hi; i++) {
                           uint64_t s = seed ^ ((uint64_t)(i + 1u) * 0x9E3779B97F4A7C15ull);
                           float u = ((float)(i % mw) + (float)rng_u01(&s)) / (float)mw;
                           float v = ((float)(i / mw) + (float)rng_u01(&s)) / (float)mw;
                           float x = -50.0f + 100.0f * u;
                           float y = -50.0f + 100.0f * v;
                           float z = (float)(8.0 * sin(0.11 * x) * cos(0.09 * y) +
                                             3.0 * (rng_u01(&s) - 0.5));
                           pts[3u * i + 0u] = x;
                           pts[3u * i + 1u] = y;
                           pts[3u * i + 2u] = z;
                       }
                   });

    uint32_t qw = (uint32_t)ceil(sqrt((double)q));
    if (qw < 1u) qw = 1u;
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t blk) {
                       uint32_t lo = (uint32_t)(((uint64_t)blk * q) / nt);
                       uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * q) / nt);
                       for (uint32_t i = lo; i < hi; i++) {
                           uint64_t s = (seed + 777ull) ^
                                        ((uint64_t)(i + 1u) * 0xBF58476D1CE4E5B9ull);
                           float u = ((float)(i % qw) + (float)rng_u01(&s)) / (float)qw;
                           float v = ((float)(i / qw) + (float)rng_u01(&s)) / (float)qw;
                           float x = -49.5f + 99.0f * u;
                           float y = -49.5f + 99.0f * v;
                           float z = (float)(8.0 * sin(0.11 * x) * cos(0.09 * y) +
                                             3.0 * (rng_u01(&s) - 0.5));
                           qs[3u * i + 0u] = x;
                           qs[3u * i + 1u] = y;
                           qs[3u * i + 2u] = z;
                       }
                   });
}

static void gen_icp_clouds(uint32_t n, uint32_t m, uint64_t seed, float *src,
                           float *dst)
{
    gen_point_clouds(m, n, seed, dst, src);
    // Apply a clean known inverse rigid offset to src so ICP aligns src -> dst.
    const double rz = 0.14, ry = -0.11, rx = 0.09;
    const double cz = cos(rz), sz = sin(rz);
    const double cy = cos(ry), sy = sin(ry);
    const double cx = cos(rx), sx = sin(rx);
    const float R[9] = {
        (float)(cz * cy),
        (float)(cz * sy * sx - sz * cx),
        (float)(cz * sy * cx + sz * sx),
        (float)(sz * cy),
        (float)(sz * sy * sx + cz * cx),
        (float)(sz * sy * cx - cz * sx),
        (float)(-sy),
        (float)(cy * sx),
        (float)(cy * cx),
    };
    const float t[3] = {0.45f, -0.35f, 0.25f};
    // Make src a rigid perturbation of dst[0..n-1] (wrapping if n > m).
    const float *Rp = R;
    const float *tp = t;
    const size_t nt = GVS_CPU_THREADS;
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t blk) {
                       uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nt);
                       uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nt);
                       for (uint32_t i = lo; i < hi; i++) {
                           const float *q = dst + 3u * (i % m);
                           float x = q[0] - tp[0];
                           float y = q[1] - tp[1];
                           float z = q[2] - tp[2];
                           src[3u * i + 0u] = Rp[0] * x + Rp[3] * y + Rp[6] * z;
                           src[3u * i + 1u] = Rp[1] * x + Rp[4] * y + Rp[7] * z;
                           src[3u * i + 2u] = Rp[2] * x + Rp[5] * y + Rp[8] * z;
                       }
                   });
}

// ---------------------------------------------------------------------------
// Benchmark State & Apple Candidate Runners
// ---------------------------------------------------------------------------

typedef struct gvs_state {
    gvs_kind kind;
    uint32_t n0; // T (tris) or M (target pts) or N (icp src pts)
    uint32_t n1; // R (rays) or Q (queries) or M (icp target pts)
    float radius;
    int corrupt;
    uint32_t calls;

    // Baremetal context & BVH
    bm_gpu_geom *bm_ctx;
    bm_gpu_geom_bvh *bm_bvh;

    // Separate inputs & outputs per side (VS_BASE = 0, VS_OURS = 1)
    id<MTLBuffer> b_tris[2];
    id<MTLBuffer> b_rays[2];
    id<MTLBuffer> b_hits[2];
    id<MTLBuffer> b_pts[2];
    id<MTLBuffer> b_qs[2];
    id<MTLBuffer> b_idx[2];
    id<MTLBuffer> b_d2[2];
    id<MTLBuffer> b_cnt[2];
    bm_geom_icp_info icp_out[2];

    // Pure-double reference outputs (verified against 100% of queries/rays)
    bm_geom_hit *ref_hits;
    uint32_t *ref_idx;
    float *ref_d2;
    uint32_t *ref_cnt;
    uint32_t *ref_cnt_hi;
    float ref_R[9];
    float ref_t[3];
    double ref_rmse;
    uint32_t ref_inliers;

    // Apple Metal Acceleration Structure resources (fast, def, fast-intersect)
    MTLPrimitiveAccelerationStructureDescriptor *as_desc[3];
    id<MTLAccelerationStructure> as_obj[3];
    id<MTLBuffer> as_scratch[3];

    // 10-core GCD LBVH baseline
    gcd_bvh *gcd_b;

    // Optional MPSGraph brute-force 1-NN / radius (only small/quick sizes)
    MPSGraph *mpsg[2];
    MPSGraphTensor *mpsg_p[2];
    MPSGraphTensor *mpsg_q[2];
    MPSGraphTensor *mpsg_out[2];
    int has_mpsg;

    // Candidate table
    gvs_cand_type cands[GVS_MAX_CANDS];
    char cand_names[GVS_MAX_CANDS][32];
    int n_cands;
    int base_idx;
    int base_use_event;
} gvs_state;

static int alloc_apple_as(gvs_state *st, int slot,
                          MTLAccelerationStructureUsage usage)
{
    if (!g_gvs_dev.supportsRaytracing) {
        return 0;
    }
    MTLAccelerationStructureTriangleGeometryDescriptor *gd =
        [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    gd.vertexBuffer = st->b_tris[VS_BASE];
    gd.vertexBufferOffset = 0u;
    gd.vertexFormat = MTLAttributeFormatFloat3;
    gd.vertexStride = 12u;
    gd.triangleCount = st->n0;
    gd.opaque = YES;

    MTLPrimitiveAccelerationStructureDescriptor *pd =
        [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    pd.geometryDescriptors = @[ gd ];
    pd.usage = usage;

    MTLAccelerationStructureSizes sz =
        [g_gvs_dev accelerationStructureSizesWithDescriptor:pd];
    if (sz.accelerationStructureSize == 0u) {
        return 0;
    }
    id<MTLAccelerationStructure> acc =
        [g_gvs_dev newAccelerationStructureWithSize:sz.accelerationStructureSize];
    id<MTLBuffer> sc = [g_gvs_dev
        newBufferWithLength:(sz.buildScratchBufferSize > 64u
                                 ? sz.buildScratchBufferSize
                                 : 64u)
                    options:MTLResourceStorageModePrivate];
    if (acc == nil || sc == nil) {
        return 0;
    }
    st->as_desc[slot] = pd;
    st->as_obj[slot] = acc;
    st->as_scratch[slot] = sc;
    return 1;
}

static bm_status run_apple_as_build(gvs_state *st, int slot, int use_event)
{
    id<MTLCommandBuffer> cb = [g_gvs_q commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> enc =
        [cb accelerationStructureCommandEncoder];
    if (cb == nil || enc == nil) {
        return BM_ERR_METAL;
    }
    [enc buildAccelerationStructure:st->as_obj[slot]
                         descriptor:st->as_desc[slot]
                      scratchBuffer:st->as_scratch[slot]
                scratchBufferOffset:0u];
    [enc endEncoding];
    return wait_mtl_cb(cb, use_event);
}

static bm_status run_apple_rt_trace(gvs_state *st, int slot, uint32_t n_rays,
                                    id<MTLBuffer> rays_b, id<MTLBuffer> hits_b,
                                    int use_event)
{
    if (g_gvs_rt_pso == nil || st->as_obj[slot] == nil) {
        return BM_ERR_UNSUPPORTED;
    }
    id<MTLCommandBuffer> cb = [g_gvs_q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) {
        return BM_ERR_METAL;
    }
    uint32_t tg = 64u;
    if (tg > (uint32_t)g_gvs_rt_pso.maxTotalThreadsPerThreadgroup) {
        tg = (uint32_t)g_gvs_rt_pso.maxTotalThreadsPerThreadgroup;
    }
    uint32_t ntg = (n_rays + tg - 1u) / tg;
    [enc setComputePipelineState:g_gvs_rt_pso];
    [enc setAccelerationStructure:st->as_obj[slot] atBufferIndex:0];
    [enc setBuffer:rays_b offset:0 atIndex:1];
    [enc setBuffer:hits_b offset:0 atIndex:2];
    [enc setBytes:&n_rays length:sizeof n_rays atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return wait_mtl_cb(cb, use_event);
}

static int build_mpsg_bruteforce(gvs_state *st, int is_radius)
{
    // Brute-force O(M*Q) MPSGraph is only feasible for small M*Q (<= 32M pairs).
    if ((uint64_t)st->n0 * (uint64_t)st->n1 > 33554432ull) {
        return 0;
    }
    for (int lv = 0; lv < 2; lv++) {
        MPSGraph *g = [[MPSGraph alloc] init];
        g.options = (lv == 0) ? MPSGraphOptionsDefault : MPSGraphOptionsNone;
        MPSGraphTensor *pt = [g placeholderWithShape:@[ @(st->n0), @3 ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"P"];
        MPSGraphTensor *qt = [g placeholderWithShape:@[ @(st->n1), @3 ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"Q"];
        // d2(q, p) = ||q||^2 + ||p||^2 - 2 * q * p^T
        MPSGraphTensor *q2 = [g reductionSumWithTensor:[g squareWithTensor:qt name:nil]
                                                  axis:1
                                                  name:nil];
        MPSGraphTensor *p2 = [g reductionSumWithTensor:[g squareWithTensor:pt name:nil]
                                                  axis:1
                                                  name:nil];
        MPSGraphTensor *p2t = [g transposeTensor:p2 dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *pt_t = [g transposeTensor:pt dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *dot = [g matrixMultiplicationWithPrimaryTensor:qt
                                                       secondaryTensor:pt_t
                                                                  name:nil];
        MPSGraphTensor *m2 = [g constantWithScalar:-2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *d2 =
            [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:q2
                                                      secondaryTensor:p2t
                                                                 name:nil]
                         secondaryTensor:[g multiplicationWithPrimaryTensor:dot
                                                            secondaryTensor:m2
                                                                       name:nil]
                                    name:nil];
        MPSGraphTensor *out;
        if (is_radius) {
            MPSGraphTensor *r2t =
                [g constantWithScalar:(double)st->radius * (double)st->radius
                             dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cmp = [g lessThanOrEqualToWithPrimaryTensor:d2
                                                        secondaryTensor:r2t
                                                                   name:nil];
            MPSGraphTensor *ci = [g castTensor:cmp toType:MPSDataTypeInt32 name:nil];
            out = [g squeezeTensor:[g reductionSumWithTensor:ci axis:1 name:nil]
                              axis:1
                              name:nil];
        } else {
            out = [g squeezeTensor:[g reductionArgMinimumWithTensor:d2 axis:1 name:nil]
                              axis:1
                              name:nil];
        }
        st->mpsg[lv] = g;
        st->mpsg_p[lv] = pt;
        st->mpsg_q[lv] = qt;
        st->mpsg_out[lv] = out;
    }
    st->has_mpsg = 1;
    return 1;
}

static bm_status run_mpsg_once(gvs_state *st, int lv, int is_radius,
                               int use_event)
{
    MPSCommandBuffer *mcb =
        [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    MPSGraphTensorData *dp = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_pts[VS_BASE]
                    shape:@[ @(st->n0), @3 ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dq = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_qs[VS_BASE]
                    shape:@[ @(st->n1), @3 ]
                 dataType:MPSDataTypeFloat32];
    id<MTLBuffer> out_b = is_radius ? st->b_cnt[VS_BASE] : st->b_idx[VS_BASE];
    MPSGraphTensorData *dout = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:out_b
                    shape:@[ @(st->n1) ]
                 dataType:MPSDataTypeInt32];
    MPSGraphExecutionDescriptor *ed =
        [[MPSGraphExecutionDescriptor alloc] init];
    MPSGraphCompilationDescriptor *cd =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd.optimizationLevel = (lv == 0) ? MPSGraphOptimizationLevel1
                                     : MPSGraphOptimizationLevel0;
    ed.compilationDescriptor = cd;
    [st->mpsg[lv] encodeToCommandBuffer:mcb
                                  feeds:@{st->mpsg_p[lv] : dp,
                                          st->mpsg_q[lv] : dq}
                       targetOperations:nil
                      resultsDictionary:@{st->mpsg_out[lv] : dout}
                    executionDescriptor:ed];
    return wait_mtl_cb(mcb, use_event);
}

static bm_status run_base_once(gvs_state *st, int ci, int use_event)
{
    gvs_cand_type ct = st->cands[ci];
    switch (ct) {
    case GC_MTL_AS_FAST:
        return run_apple_as_build(st, 0, use_event);
    case GC_MTL_AS_DEF:
        return run_apple_as_build(st, 1, use_event);
    case GC_MTL_RT_FI:
        return run_apple_rt_trace(st, 2, st->n1, st->b_rays[VS_BASE],
                                  st->b_hits[VS_BASE], use_event);
    case GC_MTL_RT_DEF:
        return run_apple_rt_trace(st, 1, st->n1, st->b_rays[VS_BASE],
                                  st->b_hits[VS_BASE], use_event);
    case GC_MTL_RT_FAST:
        return run_apple_rt_trace(st, 0, st->n1, st->b_rays[VS_BASE],
                                  st->b_hits[VS_BASE], use_event);
    case GC_GCD_LBVH:
        if (st->kind == GVS_GPU_BVH_BUILD) {
            gcd_bvh_build(st->gcd_b, st->b_tris[VS_BASE].contents);
            return BM_OK;
        } else if (st->kind == GVS_GPU_RAYCAST ||
                   st->kind == GVS_HETERO_RAYCAST) {
            gcd_bvh_raycast(st->gcd_b, st->n1,
                            (const bm_geom_ray *)st->b_rays[VS_BASE].contents,
                            (bm_geom_hit *)st->b_hits[VS_BASE].contents, 0);
            return BM_OK;
        } else if (st->kind == GVS_GPU_POINT_NN) {
            gcd_bvh_point_nn(st->gcd_b, st->n1,
                             (const float *)st->b_qs[VS_BASE].contents,
                             (uint32_t *)st->b_idx[VS_BASE].contents,
                             (float *)st->b_d2[VS_BASE].contents, 0);
            return BM_OK;
        } else {
            gcd_bvh_radius(st->gcd_b, st->n1,
                           (const float *)st->b_qs[VS_BASE].contents,
                           st->radius, (uint32_t *)st->b_cnt[VS_BASE].contents,
                           0);
            return BM_OK;
        }
    case GC_MPSG_L1:
        return run_mpsg_once(st, 0, st->kind == GVS_HETERO_RADIUS, use_event);
    case GC_MPSG_L0:
        return run_mpsg_once(st, 1, st->kind == GVS_HETERO_RADIUS, use_event);
    case GC_GCD_ACCEL_ICP: {
        bm_geom_icp_info *o = &st->icp_out[VS_BASE];
        memset(o, 0, sizeof *o);
        gcd_accel_icp(st->gcd_b, st->n0,
                      (const float *)st->b_qs[VS_BASE].contents, GVS_ICP_ITERS,
                      0, o->R, o->t, &o->rmse, &o->inliers);
        o->iters = GVS_ICP_ITERS;
        return BM_OK;
    }
    }
    return BM_ERR_ARG;
}

static bm_status run_ours_once(gvs_state *st)
{
    switch (st->kind) {
    case GVS_GPU_BVH_BUILD:
        return bm_gpu_geom_bvh_rebuild(st->bm_ctx, st->bm_bvh,
                                       (__bridge void *)st->b_tris[VS_OURS],
                                       NULL, NULL);
    case GVS_GPU_RAYCAST:
    case GVS_HETERO_RAYCAST:
        return bm_gpu_geom_raycast(st->bm_ctx, st->bm_bvh, st->n1,
                                   (__bridge void *)st->b_rays[VS_OURS],
                                   (__bridge void *)st->b_hits[VS_OURS], NULL,
                                   NULL);
    case GVS_GPU_POINT_NN:
        return bm_gpu_geom_point_nn(st->bm_ctx, st->bm_bvh, st->n1,
                                    (__bridge void *)st->b_qs[VS_OURS],
                                    BM_GEOM_PRIM_POINTS_F3,
                                    (__bridge void *)st->b_idx[VS_OURS],
                                    (__bridge void *)st->b_d2[VS_OURS], NULL,
                                    NULL);
    case GVS_HETERO_RADIUS:
        return bm_gpu_geom_radius_count(st->bm_ctx, st->bm_bvh, st->n1,
                                        (__bridge void *)st->b_qs[VS_OURS],
                                        BM_GEOM_PRIM_POINTS_F3, st->radius,
                                        (__bridge void *)st->b_cnt[VS_OURS],
                                        NULL, NULL);
    case GVS_HETERO_ICP: {
        bm_geom_icp_params ip = {.max_iters = GVS_ICP_ITERS,
                                 .flags = BM_GEOM_ICP_FIXED_ITERS};
        return bm_gpu_geom_icp_fit(st->bm_ctx, st->bm_bvh, st->n0,
                                   (__bridge void *)st->b_qs[VS_OURS], NULL,
                                   NULL, &ip, &st->icp_out[VS_OURS]);
    }
    }
    return BM_ERR_ARG;
}

static void zero_side_output(gvs_state *st, int side)
{
    if (st->b_hits[side] != nil) {
        memset(st->b_hits[side].contents, 0, st->b_hits[side].length);
    }
    if (st->b_idx[side] != nil) {
        memset(st->b_idx[side].contents, 0xFF, st->b_idx[side].length);
    }
    if (st->b_d2[side] != nil) {
        memset(st->b_d2[side].contents, 0, st->b_d2[side].length);
    }
    if (st->b_cnt[side] != nil) {
        memset(st->b_cnt[side].contents, 0, st->b_cnt[side].length);
    }
    memset(&st->icp_out[side], 0, sizeof st->icp_out[side]);
}

static int ray_tri_eval_d(const bm_geom_ray *r, const bm_geom_tri *tr,
                          double *t_out, double *u_out, double *v_out,
                          double *w_out)
{
    double v0x = tr->v0[0], v0y = tr->v0[1], v0z = tr->v0[2];
    double e1x = (double)tr->v1[0] - v0x;
    double e1y = (double)tr->v1[1] - v0y;
    double e1z = (double)tr->v1[2] - v0z;
    double e2x = (double)tr->v2[0] - v0x;
    double e2y = (double)tr->v2[1] - v0y;
    double e2z = (double)tr->v2[2] - v0z;
    double dx = r->dir[0], dy = r->dir[1], dz = r->dir[2];
    double px = dy * e2z - dz * e2y;
    double py = dz * e2x - dx * e2z;
    double pz = dx * e2y - dy * e2x;
    double det = e1x * px + e1y * py + e1z * pz;
    if (det == 0.0) return 0;
    double inv = 1.0 / det;
    double tx = (double)r->origin[0] - v0x;
    double ty = (double)r->origin[1] - v0y;
    double tz = (double)r->origin[2] - v0z;
    double u = (tx * px + ty * py + tz * pz) * inv;
    double qx = ty * e1z - tz * e1y;
    double qy = tz * e1x - tx * e1z;
    double qz = tx * e1y - ty * e1x;
    double v = (dx * qx + dy * qy + dz * qz) * inv;
    double t = (e2x * qx + e2y * qy + e2z * qz) * inv;
    *t_out = t;
    *u_out = u;
    *v_out = v;
    *w_out = 1.0 - u - v;
    return 1;
}

// Verifies 100% of rays / queries / transforms against pure-double reference.
static void verify_side(gvs_state *st, int side, int *pass_out, char *buf,
                        size_t sz)
{
    if (st->kind == GVS_GPU_BVH_BUILD || st->kind == GVS_GPU_RAYCAST ||
        st->kind == GVS_HETERO_RAYCAST) {
        const uint32_t nr =
            (st->kind == GVS_GPU_BVH_BUILD) ? GVS_BUILD_PROBE_RAYS : st->n1;
        const bm_geom_hit *got = (const bm_geom_hit *)st->b_hits[side].contents;
        const bm_geom_hit *ref = st->ref_hits;
        const bm_geom_ray *rays = (const bm_geom_ray *)st->b_rays[side].contents;
        const bm_geom_tri *tris = (const bm_geom_tri *)st->b_tris[side].contents;
        uint32_t bad = 0u;
        uint32_t edge_ties = 0u;
        double max_dt = 0.0;
        for (uint32_t r = 0u; r < nr; r++) {
            if (got[r].tri_idx == ref[r].tri_idx) {
                if (ref[r].tri_idx != BM_GEOM_INVALID_IDX) {
                    if (!isfinite(got[r].t) || !isfinite(got[r].u) ||
                        !isfinite(got[r].v)) {
                        bad++;
                    } else {
                        double dt = fabs((double)got[r].t - (double)ref[r].t);
                        double rel = dt / (1.0 + fabs((double)ref[r].t));
                        if (rel > max_dt) max_dt = rel;
                        if (rel > 1e-3) bad++;
                    }
                }
                continue;
            }
            // Different tri_idx: allow ONLY mathematically verified FP32-vs-FP64
            // boundary-edge grazing hits (min barycentric coordinate < 1e-4).
            const double edge_eps = 1e-4;
            int ok_edge = 1;
            double gt = (double)rays[r].t_max, gu = 0.0, gv = 0.0, gw = 0.0;
            if (got[r].tri_idx != BM_GEOM_INVALID_IDX) {
                if (got[r].tri_idx >= st->n0 || !isfinite(got[r].t) ||
                    !isfinite(got[r].u) || !isfinite(got[r].v) ||
                    !ray_tri_eval_d(&rays[r], &tris[got[r].tri_idx], &gt, &gu,
                                    &gv, &gw)) {
                    ok_edge = 0;
                } else {
                    double rel =
                        fabs((double)got[r].t - gt) / (1.0 + fabs(gt));
                    if (gu < -edge_eps || gv < -edge_eps || gw < -edge_eps ||
                        gt < (double)rays[r].t_min - edge_eps ||
                        gt > (double)rays[r].t_max + edge_eps || rel > 1e-3) {
                        ok_edge = 0;
                    }
                }
            }
            if (ok_edge) {
                if (ref[r].tri_idx == BM_GEOM_INVALID_IDX) {
                    // got hit a triangle that double narrowly rejected on an edge.
                    if (fmin(gu, fmin(gv, gw)) >= edge_eps) ok_edge = 0;
                } else {
                    double rt = 0.0, ru = 0.0, rv = 0.0, rw = 0.0;
                    if (!ray_tri_eval_d(&rays[r], &tris[ref[r].tri_idx], &rt,
                                        &ru, &rv, &rw)) {
                        ok_edge = 0;
                    } else if (got[r].tri_idx != BM_GEOM_INVALID_IDX &&
                               fabs(gt - rt) <= 1e-4 * (1.0 + fabs(rt))) {
                        // Exact same-t / shared-edge tie between two valid hits.
                        ok_edge = 1;
                    } else if (got[r].tri_idx != BM_GEOM_INVALID_IDX &&
                               gt < rt) {
                        // got hit a closer grazing triangle rejected by double.
                        if (fmin(gu, fmin(gv, gw)) >= edge_eps) ok_edge = 0;
                    } else {
                        // got missed ref's triangle: ref MUST be grazing an edge.
                        if (fmin(ru, fmin(rv, rw)) >= edge_eps) ok_edge = 0;
                    }
                }
            }
            if (ok_edge) {
                edge_ties++;
            } else {
                bad++;
            }
        }
        const uint32_t max_ties = (nr / 4096u) + 4u;
        if (edge_ties > max_ties) {
            bad += (edge_ties - max_ties);
        }
        *pass_out = (bad == 0u) ? 1 : 0;
        snprintf(buf, sz, "rays=%u mismatches=%u edge_ties=%u max_rel_t=%.2e",
                 nr, bad, edge_ties, max_dt);
        return;
    }

    if (st->kind == GVS_GPU_POINT_NN) {
        const uint32_t *got = (const uint32_t *)st->b_idx[side].contents;
        const uint32_t *ref = st->ref_idx;
        const float *pts = (const float *)st->b_pts[side].contents;
        const float *qs = (const float *)st->b_qs[side].contents;
        uint32_t bad = 0u;
        for (uint32_t i = 0u; i < st->n1; i++) {
            if (got[i] != ref[i]) {
                // Allow exact float-distance tie within 1e-6 relative.
                if (got[i] >= st->n0) {
                    bad++;
                } else {
                    const float *pg = pts + 3u * got[i];
                    const float *pr = pts + 3u * ref[i];
                    const float *q = qs + 3u * i;
                    double dg = pow((double)pg[0] - q[0], 2.0) +
                                pow((double)pg[1] - q[1], 2.0) +
                                pow((double)pg[2] - q[2], 2.0);
                    double dr = pow((double)pr[0] - q[0], 2.0) +
                                pow((double)pr[1] - q[1], 2.0) +
                                pow((double)pr[2] - q[2], 2.0);
                    if (fabs(dg - dr) > 1e-5 * (1.0 + dr)) bad++;
                }
            }
        }
        *pass_out = (bad == 0u) ? 1 : 0;
        snprintf(buf, sz, "queries=%u mismatches=%u", st->n1, bad);
        return;
    }

    if (st->kind == GVS_HETERO_RADIUS) {
        const uint32_t *got = (const uint32_t *)st->b_cnt[side].contents;
        const uint32_t *ref_lo = st->ref_cnt;
        const uint32_t *ref_hi = st->ref_cnt_hi;
        uint32_t bad = 0u;
        uint64_t sum_cnt = 0ull;
        for (uint32_t i = 0u; i < st->n1; i++) {
            sum_cnt += got[i];
            if (got[i] < ref_lo[i] || got[i] > ref_hi[i]) bad++;
        }
        *pass_out = (bad == 0u) ? 1 : 0;
        snprintf(buf, sz, "queries=%u mismatches=%u avg_nbr=%.1f", st->n1, bad,
                 (double)sum_cnt / (double)st->n1);
        return;
    }

    // GVS_HETERO_ICP
    const bm_geom_icp_info *o = &st->icp_out[side];
    double max_dr = 0.0, max_dt = 0.0;
    int bad = 0;
    for (int i = 0; i < 9; i++) {
        if (!isfinite(o->R[i])) bad = 1;
        double d = fabs((double)o->R[i] - (double)st->ref_R[i]);
        if (d > max_dr) max_dr = d;
    }
    for (int i = 0; i < 3; i++) {
        if (!isfinite(o->t[i])) bad = 1;
        double d = fabs((double)o->t[i] - (double)st->ref_t[i]);
        if (d > max_dt) max_dt = d;
    }
    double m[3][3];
    for (int i = 0; i < 9; i++) m[i / 3][i % 3] = (double)o->R[i];
    double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                 m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                 m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if (!isfinite(o->rmse) || fabs(det - 1.0) > 1e-4 || max_dr > 2e-3 ||
        max_dt > 2e-2 || o->inliers != st->ref_inliers) {
        bad = 1;
    }
    *pass_out = bad ? 0 : 1;
    snprintf(buf, sz, "det=%.5f rmse=%.2e dr=%.2e dt=%.2e", det, o->rmse,
             max_dr, max_dt);
}

static bm_status probe_bvh_build_side(gvs_state *st, int side, int base_ci)
{
    if (side == VS_OURS) {
        return bm_gpu_geom_raycast(st->bm_ctx, st->bm_bvh, GVS_BUILD_PROBE_RAYS,
                                   (__bridge void *)st->b_rays[VS_OURS],
                                   (__bridge void *)st->b_hits[VS_OURS], NULL,
                                   NULL);
    }
    gvs_cand_type ct = st->cands[base_ci];
    if (ct == GC_MTL_AS_FAST) {
        return run_apple_rt_trace(st, 0, GVS_BUILD_PROBE_RAYS,
                                  st->b_rays[VS_BASE], st->b_hits[VS_BASE], 0);
    }
    if (ct == GC_MTL_AS_DEF) {
        return run_apple_rt_trace(st, 1, GVS_BUILD_PROBE_RAYS,
                                  st->b_rays[VS_BASE], st->b_hits[VS_BASE], 0);
    }
    gcd_bvh_raycast(st->gcd_b, GVS_BUILD_PROBE_RAYS,
                    (const bm_geom_ray *)st->b_rays[VS_BASE].contents,
                    (bm_geom_hit *)st->b_hits[VS_BASE].contents, 0);
    return BM_OK;
}

static bm_status trial_base_cand(gvs_state *st, int ci, int use_event,
                                 double *med_ns_out)
{
    *med_ns_out = INFINITY;
    zero_side_output(st, VS_BASE);
    bm_status rc = run_base_once(st, ci, use_event);
    if (rc != BM_OK) return rc;
    if (st->kind == GVS_GPU_BVH_BUILD) {
        rc = probe_bvh_build_side(st, VS_BASE, ci);
        if (rc != BM_OK) return rc;
    }
    int pass = 0;
    char cbuf[160];
    verify_side(st, VS_BASE, &pass, cbuf, sizeof cbuf);
    if (!pass) return BM_ERR_MISMATCH;

    // Warmup <= 12 ms (matching vs_sdpa/vs_cluster to preserve AGX P15).
    uint64_t w0 = bm_cpu_now_ns();
    while (bm_cpu_now_ns() - w0 < GVS_TRIAL_WARM_NS) {
        rc = run_base_once(st, ci, use_event);
        if (rc != BM_OK) return rc;
        if (bm_cpu_now_ns() - w0 >= GVS_TRIAL_WARM_NS) break;
    }
    double samp[GVS_TRIAL_SAMPLES];
    for (int k = 0; k < GVS_TRIAL_SAMPLES; k++) {
        uint64_t t0 = bm_cpu_now_ns();
        rc = run_base_once(st, ci, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) return rc;
        samp[k] = (double)(t1 - t0);
    }
    qsort(samp, GVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
    *med_ns_out = samp[GVS_TRIAL_SAMPLES / 2];
    return BM_OK;
}

static bm_status gvs_sample(void *vstate, int side, uint32_t calls,
                            uint64_t *ns)
{
    @autoreleasepool {
        gvs_state *st = (gvs_state *)vstate;
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status rc = (side == VS_OURS)
                               ? run_ours_once(st)
                               : run_base_once(st, st->base_idx,
                                               st->base_use_event);
            if (rc != BM_OK) return rc;
        }
        *ns = bm_cpu_now_ns() - t0;
        return BM_OK;
    }
}

static void gvs_release(void *vstate)
{
    @autoreleasepool {
        gvs_state *st = (gvs_state *)vstate;
        if (st == NULL) return;
        bm_gpu_geom_bvh_free(st->bm_bvh);
        bm_gpu_geom_free(st->bm_ctx);
        gcd_bvh_free(st->gcd_b);
        free(st->ref_hits);
        free(st->ref_idx);
        free(st->ref_d2);
        free(st->ref_cnt);
        free(st->ref_cnt_hi);
        for (int s = 0; s < 2; s++) {
            st->b_tris[s] = nil;
            st->b_rays[s] = nil;
            st->b_hits[s] = nil;
            st->b_pts[s] = nil;
            st->b_qs[s] = nil;
            st->b_idx[s] = nil;
            st->b_d2[s] = nil;
            st->b_cnt[s] = nil;
            st->mpsg[s] = nil;
            st->mpsg_p[s] = nil;
            st->mpsg_q[s] = nil;
            st->mpsg_out[s] = nil;
        }
        for (int i = 0; i < 3; i++) {
            st->as_desc[i] = nil;
            st->as_obj[i] = nil;
            st->as_scratch[i] = nil;
        }
        free(st);
    }
}

static void add_cand(gvs_state *st, gvs_cand_type ct, const char *name)
{
    if (st->n_cands >= GVS_MAX_CANDS) return;
    st->cands[st->n_cands] = ct;
    snprintf(st->cand_names[st->n_cands], sizeof st->cand_names[0], "%s", name);
    st->n_cands++;
}

bm_status vs_geom_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        bm_status rc = gvs_open_metal(message, message_size);
        if (rc != BM_OK) return rc;

        gvs_kind kind;
        int want_dims = 2;
        bm_geom_mode bm_mode = BM_GEOM_GPU;
        if (strcmp(request->name, "gpu.geom.bvh_build.f32") == 0) {
            kind = GVS_GPU_BVH_BUILD;
            want_dims = 1;
            bm_mode = BM_GEOM_GPU;
        } else if (strcmp(request->name, "gpu.geom.raycast.f32") == 0) {
            kind = GVS_GPU_RAYCAST;
            bm_mode = BM_GEOM_GPU;
        } else if (strcmp(request->name, "geom.hetero.raycast.f32") == 0) {
            kind = GVS_HETERO_RAYCAST;
            bm_mode = BM_GEOM_HETERO;
        } else if (strcmp(request->name, "gpu.geom.point_nn.f32") == 0) {
            kind = GVS_GPU_POINT_NN;
            bm_mode = BM_GEOM_GPU;
        } else if (strcmp(request->name, "geom.hetero.radius.f32") == 0) {
            kind = GVS_HETERO_RADIUS;
            bm_mode = BM_GEOM_HETERO;
        } else if (strcmp(request->name, "geom.hetero.icp.f32") == 0) {
            kind = GVS_HETERO_ICP;
            bm_mode = BM_GEOM_HETERO;
        } else {
            snprintf(message, message_size, "unknown geom case: %s",
                     request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dims, got %d",
                     request->name, want_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        uint32_t n0 = (uint32_t)request->dims[0];
        uint32_t n1 = (want_dims == 2) ? (uint32_t)request->dims[1] : 0u;
        if (n0 == 0u || (want_dims == 2 && n1 == 0u)) {
            snprintf(message, message_size, "invalid zero dimension");
            return BM_ERR_ARG;
        }

        gvs_state *st = (gvs_state *)calloc(1u, sizeof(gvs_state));
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->n0 = n0;
        st->n1 = n1;
        st->corrupt = request->corrupt;

        rc = bm_gpu_geom_create((__bridge void *)g_gvs_dev,
                                (__bridge void *)g_gvs_q, bm_mode, &st->bm_ctx,
                                message, message_size);
        if (rc != BM_OK) {
            gvs_release(st);
            return rc;
        }

        if (kind == GVS_GPU_BVH_BUILD || kind == GVS_GPU_RAYCAST ||
            kind == GVS_HETERO_RAYCAST) {
            const uint32_t nr =
                (kind == GVS_GPU_BVH_BUILD) ? GVS_BUILD_PROBE_RAYS : n1;
            for (int s = 0; s < 2; s++) {
                st->b_tris[s] = alloc_shared((size_t)n0 * sizeof(bm_geom_tri));
                st->b_rays[s] = alloc_shared((size_t)nr * sizeof(bm_geom_ray));
                st->b_hits[s] = alloc_shared((size_t)nr * sizeof(bm_geom_hit));
                if (st->b_tris[s] == nil || st->b_rays[s] == nil ||
                    st->b_hits[s] == nil) {
                    gvs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            gen_scene_tris(n0, 0x106A0001ull ^ n0,
                           (bm_geom_tri *)st->b_tris[VS_BASE].contents);
            memcpy(st->b_tris[VS_OURS].contents, st->b_tris[VS_BASE].contents,
                   (size_t)n0 * sizeof(bm_geom_tri));
            gen_scene_rays(nr, 0x106B0002ull ^ nr,
                           (bm_geom_ray *)st->b_rays[VS_BASE].contents);
            memcpy(st->b_rays[VS_OURS].contents, st->b_rays[VS_BASE].contents,
                   (size_t)nr * sizeof(bm_geom_ray));

            bm_geom_bvh_desc td = {.kind = BM_GEOM_PRIM_TRIS, .n_prims = n0};
            rc = bm_gpu_geom_bvh_create(st->bm_ctx, &td,
                                        (__bridge void *)st->b_tris[VS_OURS],
                                        NULL, &st->bm_bvh, NULL);
            if (rc != BM_OK) {
                gvs_release(st);
                return rc;
            }

            st->gcd_b = gcd_bvh_alloc(n0, 1);
            if (st->gcd_b == NULL) {
                gvs_release(st);
                return BM_ERR_MEMORY;
            }
            gcd_bvh_build(st->gcd_b, st->b_tris[VS_BASE].contents);

            // Compute exact 100%-ray pure-double reference.
            st->ref_hits =
                (bm_geom_hit *)malloc((size_t)nr * sizeof(bm_geom_hit));
            if (st->ref_hits == NULL) {
                gvs_release(st);
                return BM_ERR_MEMORY;
            }
            gcd_bvh_raycast(st->gcd_b, nr,
                            (const bm_geom_ray *)st->b_rays[VS_BASE].contents,
                            st->ref_hits, 1);

            if (kind == GVS_GPU_BVH_BUILD) {
                if (alloc_apple_as(st, 0,
                                   MTLAccelerationStructureUsagePreferFastBuild)) {
                    add_cand(st, GC_MTL_AS_FAST, "mtl.as.fast");
                }
                if (alloc_apple_as(st, 1, MTLAccelerationStructureUsageNone)) {
                    add_cand(st, GC_MTL_AS_DEF, "mtl.as.def");
                }
                add_cand(st, GC_GCD_LBVH, "gcd.lbvh");
                pair->bytes = (double)n0 * (sizeof(bm_geom_tri) + 64.0 + 48.0);
                pair->flops = (double)n0 * 60.0;
            } else {
                if (@available(macOS 26.0, *)) {
                    if (alloc_apple_as(
                            st, 2,
                            MTLAccelerationStructureUsagePreferFastIntersection)) {
                        run_apple_as_build(st, 2, 0);
                        add_cand(st, GC_MTL_RT_FI, "mtl.rt.fi");
                    }
                }
                if (alloc_apple_as(st, 1, MTLAccelerationStructureUsageNone)) {
                    run_apple_as_build(st, 1, 0);
                    add_cand(st, GC_MTL_RT_DEF, "mtl.rt.def");
                }
                if (alloc_apple_as(
                        st, 0, MTLAccelerationStructureUsagePreferFastBuild)) {
                    run_apple_as_build(st, 0, 0);
                    add_cand(st, GC_MTL_RT_FAST, "mtl.rt.fast");
                }
                add_cand(st, GC_GCD_LBVH, "gcd.bvh.10c");
                pair->bytes =
                    (double)n1 * (sizeof(bm_geom_ray) + sizeof(bm_geom_hit));
                pair->flops = (double)n1 * 200.0;
            }
        } else if (kind == GVS_GPU_POINT_NN || kind == GVS_HETERO_RADIUS) {
            // Radius targeting ~25-40 neighbors/query on the 100x100 manifold.
            st->radius = (float)(sqrt(32.0 / (double)n0) * 100.0 / sqrt(3.14159));
            for (int s = 0; s < 2; s++) {
                st->b_pts[s] = alloc_shared((size_t)n0 * 3u * sizeof(float));
                st->b_qs[s] = alloc_shared((size_t)n1 * 3u * sizeof(float));
                if (kind == GVS_GPU_POINT_NN) {
                    st->b_idx[s] = alloc_shared((size_t)n1 * sizeof(uint32_t));
                    st->b_d2[s] = alloc_shared((size_t)n1 * sizeof(float));
                } else {
                    st->b_cnt[s] = alloc_shared((size_t)n1 * sizeof(uint32_t));
                }
            }
            gen_point_clouds(n0, n1, 0x106C0003ull ^ n0 ^ ((uint64_t)n1 << 20),
                             (float *)st->b_pts[VS_BASE].contents,
                             (float *)st->b_qs[VS_BASE].contents);
            memcpy(st->b_pts[VS_OURS].contents, st->b_pts[VS_BASE].contents,
                   (size_t)n0 * 3u * 4u);
            memcpy(st->b_qs[VS_OURS].contents, st->b_qs[VS_BASE].contents,
                   (size_t)n1 * 3u * 4u);

            bm_geom_bvh_desc pd = {.kind = BM_GEOM_PRIM_POINTS_F3,
                                   .n_prims = n0};
            rc = bm_gpu_geom_bvh_create(st->bm_ctx, &pd,
                                        (__bridge void *)st->b_pts[VS_OURS],
                                        NULL, &st->bm_bvh, NULL);
            if (rc != BM_OK) {
                gvs_release(st);
                return rc;
            }

            st->gcd_b = gcd_bvh_alloc(n0, 0);
            if (st->gcd_b == NULL) {
                gvs_release(st);
                return BM_ERR_MEMORY;
            }
            gcd_bvh_build(st->gcd_b, st->b_pts[VS_BASE].contents);

            if (kind == GVS_GPU_POINT_NN) {
                st->ref_idx = (uint32_t *)malloc((size_t)n1 * 4u);
                st->ref_d2 = (float *)malloc((size_t)n1 * 4u);
                gcd_bvh_point_nn(st->gcd_b, n1,
                                 (const float *)st->b_qs[VS_BASE].contents,
                                 st->ref_idx, st->ref_d2, 1);
                add_cand(st, GC_GCD_LBVH, "gcd.bvh.10c");
                if (build_mpsg_bruteforce(st, 0)) {
                    add_cand(st, GC_MPSG_L1, "mpsg.l1");
                    add_cand(st, GC_MPSG_L0, "mpsg.l0");
                }
                pair->bytes = (double)n1 * 20.0;
                pair->flops = (double)n1 * 120.0;
            } else {
                st->ref_cnt = (uint32_t *)malloc((size_t)n1 * 4u);
                st->ref_cnt_hi = (uint32_t *)malloc((size_t)n1 * 4u);
                gcd_bvh_radius_ref_bounds(
                    st->gcd_b, n1, (const float *)st->b_qs[VS_BASE].contents,
                    st->radius, st->ref_cnt, st->ref_cnt_hi);
                add_cand(st, GC_GCD_LBVH, "gcd.bvh.10c");
                if (build_mpsg_bruteforce(st, 1)) {
                    add_cand(st, GC_MPSG_L1, "mpsg.l1");
                    add_cand(st, GC_MPSG_L0, "mpsg.l0");
                }
                pair->bytes = (double)n1 * 16.0;
                pair->flops = (double)n1 * 250.0;
            }
        } else {
            // GVS_HETERO_ICP: n0 = N source points, n1 = M target points.
            for (int s = 0; s < 2; s++) {
                st->b_pts[s] = alloc_shared((size_t)n1 * 3u * sizeof(float));
                st->b_qs[s] = alloc_shared((size_t)n0 * 3u * sizeof(float));
            }
            gen_icp_clouds(n0, n1, 0x106D0004ull ^ n0 ^ ((uint64_t)n1 << 20),
                           (float *)st->b_qs[VS_BASE].contents,
                           (float *)st->b_pts[VS_BASE].contents);
            memcpy(st->b_pts[VS_OURS].contents, st->b_pts[VS_BASE].contents,
                   (size_t)n1 * 3u * 4u);
            memcpy(st->b_qs[VS_OURS].contents, st->b_qs[VS_BASE].contents,
                   (size_t)n0 * 3u * 4u);

            bm_geom_bvh_desc pd = {.kind = BM_GEOM_PRIM_POINTS_F3,
                                   .n_prims = n1};
            rc = bm_gpu_geom_bvh_create(st->bm_ctx, &pd,
                                        (__bridge void *)st->b_pts[VS_OURS],
                                        NULL, &st->bm_bvh, NULL);
            if (rc != BM_OK) {
                gvs_release(st);
                return rc;
            }
            st->gcd_b = gcd_bvh_alloc(n1, 0);
            if (st->gcd_b == NULL) {
                gvs_release(st);
                return BM_ERR_MEMORY;
            }
            gcd_bvh_build(st->gcd_b, st->b_pts[VS_BASE].contents);

            // Pure-double 10-iteration ICP reference.
            gcd_accel_icp(st->gcd_b, n0,
                          (const float *)st->b_qs[VS_BASE].contents,
                          GVS_ICP_ITERS, 1, st->ref_R, st->ref_t, &st->ref_rmse,
                          &st->ref_inliers);

            add_cand(st, GC_GCD_ACCEL_ICP, "gcd.accel.icp");
            pair->bytes = (double)GVS_ICP_ITERS * (double)n0 * 24.0;
            pair->flops = (double)GVS_ICP_ITERS * (double)n0 * 160.0;
        }

        // Trial all base candidates and pick fastest verified baseline.
        double best_shown = INFINITY;
        int best_ci = -1;
        double best_gpu_shown = INFINITY;
        int best_gpu_ci = -1;
        size_t used = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < st->n_cands; ci++) {
            double ns = INFINITY;
            if (trial_base_cand(st, ci, 0, &ns) == BM_OK && isfinite(ns) &&
                ns > 0.0) {
                double sh = shown_4g(ns);
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used, "%s%s=%.4g",
                                         used > 0u ? " " : "",
                                         st->cand_names[ci], ns);
                if (sh < best_shown) {
                    best_shown = sh;
                    best_ci = ci;
                }
                if (is_gpu_cand(st->cands[ci]) && sh < best_gpu_shown) {
                    best_gpu_shown = sh;
                    best_gpu_ci = ci;
                }
            } else {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         "%s%s=fail", used > 0u ? " " : "",
                                         st->cand_names[ci]);
            }
        }
        if (best_ci < 0) {
            gvs_release(st);
            snprintf(message, message_size,
                     "no valid Apple/GCD baseline passed verification for %s",
                     request->name);
            return BM_ERR_GPU;
        }

        // Symmetric MTLSharedEvent .ev spin-wait trial on winning GPU baseline.
        st->base_idx = best_ci;
        st->base_use_event = 0;
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            double ev_ns = INFINITY;
            if (trial_base_cand(st, best_gpu_ci, 1, &ev_ns) == BM_OK &&
                isfinite(ev_ns) && ev_ns > 0.0) {
                char tok[48];
                snprintf(tok, sizeof tok, "%s.ev", st->cand_names[best_gpu_ci]);
                if (used + strlen(tok) + 18u < sizeof pair->trials) {
                    used += (size_t)snprintf(pair->trials + used,
                                             sizeof pair->trials - used,
                                             " %s=%.4g", tok, ev_ns);
                    if (shown_4g(ev_ns) < best_shown) {
                        best_shown = shown_4g(ev_ns);
                        st->base_idx = best_gpu_ci;
                        st->base_use_event = 1;
                    }
                }
            }
        }

        if (st->base_use_event) {
            snprintf(pair->base_call, sizeof pair->base_call, "%s.ev",
                     st->cand_names[st->base_idx]);
        } else {
            snprintf(pair->base_call, sizeof pair->base_call, "%s",
                     st->cand_names[st->base_idx]);
        }

        // Final 100%-verified run of winning base candidate.
        zero_side_output(st, VS_BASE);
        rc = run_base_once(st, st->base_idx, st->base_use_event);
        if (rc == BM_OK && kind == GVS_GPU_BVH_BUILD) {
            rc = probe_bvh_build_side(st, VS_BASE, st->base_idx);
        }
        if (rc != BM_OK) {
            gvs_release(st);
            return rc;
        }
        verify_side(st, VS_BASE, &pair->check_pass[VS_BASE],
                    pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Pre-calibrate HETERO calls 0..3 outside timing, then run & verify ours.
        if (bm_mode == BM_GEOM_HETERO) {
            for (int w = 0; w < 4; w++) {
                rc = run_ours_once(st);
                if (rc != BM_OK) {
                    gvs_release(st);
                    return rc;
                }
            }
        }
        zero_side_output(st, VS_OURS);
        uint64_t ot0 = bm_cpu_now_ns();
        rc = run_ours_once(st);
        uint64_t ours_ns = bm_cpu_now_ns() - ot0;
        if (rc == BM_OK && kind == GVS_GPU_BVH_BUILD) {
            rc = probe_bvh_build_side(st, VS_OURS, -1);
        }
        if (rc != BM_OK) {
            gvs_release(st);
            return rc;
        }
        verify_side(st, VS_OURS, &pair->check_pass[VS_OURS],
                    pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Fault injection for --corrupt ours|base (must fail verification!).
        if (st->corrupt == VS_OURS || st->corrupt == VS_BASE) {
            int cs = st->corrupt;
            if (kind == GVS_GPU_BVH_BUILD || kind == GVS_GPU_RAYCAST ||
                kind == GVS_HETERO_RAYCAST) {
                bm_geom_hit *h0 = &((bm_geom_hit *)st->b_hits[cs].contents)[0];
                h0->tri_idx = 0x7FFFFFFFu;
                h0->t = NAN;
            } else if (kind == GVS_GPU_POINT_NN) {
                ((uint32_t *)st->b_idx[cs].contents)[0] = BM_GEOM_INVALID_IDX;
            } else if (kind == GVS_HETERO_RADIUS) {
                ((uint32_t *)st->b_cnt[cs].contents)[0] ^= 1u;
            } else {
                st->icp_out[cs].R[0] = NAN;
            }
            verify_side(st, cs, &pair->check_pass[cs], pair->check[cs],
                        sizeof pair->check[cs]);
        }

        uint32_t calls = 1u;
        if (ours_ns > 0ull && ours_ns < 500000ull) {
            calls = (uint32_t)(1000000ull / ours_ns);
            if (calls > 16u) calls = 16u;
            if (calls < 1u) calls = 1u;
        }
        st->calls = calls;
        pair->state = st;
        pair->sample = gvs_sample;
        pair->release = gvs_release;
        pair->calls = calls;
        return BM_OK;
    }
}
