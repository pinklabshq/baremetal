// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/olap.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define OLAP_VS_TRIAL_SAMPLES 5
#define OLAP_VS_TRIAL_WARM_NS 10000000ull
#define OLAP_VS_SPIN_TIMEOUT_NS 20000000000ull
#define OLAP_VS_CPU_PARTS 10u
#define OLAP_VS_VDSP_TILE 16384u
#define OLAP_VS_JOIN_PBITS 6u
#define OLAP_VS_JOIN_PARTS (1u << OLAP_VS_JOIN_PBITS)
#define OLAP_VS_EMPTY_KEY 0xFFFFFFFFu

typedef enum olap_vs_case {
    OLAP_VS_GPU_FILTER_F32 = 0,
    OLAP_VS_GPU_GROUP_AGG_F32 = 1,
    OLAP_VS_HETERO_GROUP_AGG_F32 = 2,
    OLAP_VS_GPU_HASH_JOIN_U32 = 3,
    OLAP_VS_HETERO_HASH_JOIN_U32 = 4,
    OLAP_VS_HETERO_FILTER_AGG_F32 = 5,
} olap_vs_case;

typedef enum olap_cand_kind {
    OLAP_CAND_FLT_GCD = 0,
    OLAP_CAND_FLT_VDSP_GCD = 1,
    OLAP_CAND_FLT_MPSG_CS = 2,
    OLAP_CAND_FLT_MPSG_NZ = 3,
    OLAP_CAND_GRP_GCD_PRIV = 4,
    OLAP_CAND_GRP_GCD_PART = 5,
    OLAP_CAND_GRP_MPSG = 6,
    OLAP_CAND_JOIN_GCD_FLAT = 7,
    OLAP_CAND_JOIN_GCD_PART = 8,
    OLAP_CAND_JOIN_MPSG = 9,
    OLAP_CAND_FAGG_VDSP_1T = 10,
    OLAP_CAND_FAGG_VDSP_GCD = 11,
    OLAP_CAND_FAGG_GCD = 12,
    OLAP_CAND_FAGG_MPSG = 13,
} olap_cand_kind;

static id<MTLDevice> g_olap_dev;
static id<MTLCommandQueue> g_olap_queue;
static id<MTLSharedEvent> g_olap_ev;
static uint64_t g_olap_sig;

static bm_status open_olap_metal(char *message, size_t message_size)
{
    if (g_olap_dev != nil) {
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
    g_olap_dev = dev;
    g_olap_queue = q;
    g_olap_ev = ev;
    return BM_OK;
}

static inline uint64_t olap_splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline uint32_t olap_hash_u32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

static inline uint32_t olap_next_pow2(uint32_t v)
{
    if (v <= 1u) return 1u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static int olap_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double olap_median(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), olap_cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double olap_shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static id<MTLBuffer> olap_new_shared(size_t bytes)
{
    return [g_olap_dev newBufferWithLength:bytes > 0u ? bytes : 16u
                                   options:MTLResourceStorageModeShared];
}

static bm_status olap_wait_cb(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_olap_sig;
        [cb encodeSignalEvent:g_olap_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_olap_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > OLAP_VS_SPIN_TIMEOUT_NS) {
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

@interface BMVsOlapCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) olap_cand_kind kind;
@property(nonatomic, assign) int isCpu;
@property(nonatomic, assign) int useExec;
@property(nonatomic, assign) int useEvent;
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong) NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
@property(nonatomic, strong) NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut;
@end

@implementation BMVsOlapCand
@end

typedef struct olap_vs_state {
    olap_vs_case which;
    int is_hetero;
    uint32_t d0;
    uint32_t d1;
    bm_gpu_olap *eng;

    // Filter descriptors & buffers
    bm_olap_filter_f32_desc fdesc;
    id<MTLBuffer> o_fcol, o_foi;
    id<MTLBuffer> b_fcol, b_foi, b_fcnt;
    bm_olap_filter_info o_finfo;
    uint32_t b_fcount;
    uint32_t flt_cnt[OLAP_VS_CPU_PARTS];
    uint32_t flt_off[OLAP_VS_CPU_PARTS + 1u];
    float *vdsp_tile; // Preallocated OLAP_VS_CPU_PARTS * OLAP_VS_VDSP_TILE

    // Group-agg descriptors & buffers
    bm_olap_group_desc gdesc;
    id<MTLBuffer> o_gk, o_gv, o_goc, o_gos, o_gomn, o_gomx;
    id<MTLBuffer> b_gk, b_gv, b_goc, b_gos, b_gomn, b_gomx;
    id<MTLBuffer> b_goc_i32, b_gos_f32;
    // Preallocated 10-core GCD group_agg scratch (zero malloc inside timing!)
    uint64_t *gcd_gcnt;
    double *gcd_gsum;
    float *gcd_gmin;
    float *gcd_gmax;
    uint32_t *gcd_gpk;
    float *gcd_gpv;
    uint32_t gcd_gp_hist[OLAP_VS_CPU_PARTS][64];
    uint32_t gcd_gp_cur[OLAP_VS_CPU_PARTS][64];
    uint32_t gcd_gp_off[65];

    // Hash-join descriptors & buffers
    bm_olap_join_desc jdesc;
    id<MTLBuffer> o_jR, o_jS, o_job, o_jop;
    id<MTLBuffer> b_jR, b_jS, b_job, b_jop, b_jcnt;
    uint64_t o_jcount;
    uint64_t b_jcount;
    // Preallocated 10-core GCD hash_join scratch (zero malloc inside timing!)
    uint32_t j_flat_cap;
    uint32_t j_part_slots;
    uint32_t *j_ht;       // shared between gcd.flat and gcd.part
    uint32_t *j_tmp_m;    // size N_s
    uint32_t *j_rkv;      // size 2 * N_r
    uint32_t *j_skv;      // size 2 * N_s
    uint32_t j_rhist[OLAP_VS_CPU_PARTS][OLAP_VS_JOIN_PARTS];
    uint32_t j_rcur[OLAP_VS_CPU_PARTS][OLAP_VS_JOIN_PARTS];
    uint32_t j_roff[OLAP_VS_JOIN_PARTS + 1u];
    uint32_t j_pht_off[OLAP_VS_JOIN_PARTS + 1u];
    uint32_t j_pcap[OLAP_VS_JOIN_PARTS];
    uint32_t j_shist[OLAP_VS_CPU_PARTS][OLAP_VS_JOIN_PARTS];
    uint32_t j_scur[OLAP_VS_CPU_PARTS][OLAP_VS_JOIN_PARTS];
    uint32_t j_soff[OLAP_VS_JOIN_PARTS + 1u];
    uint64_t j_pmcnt[OLAP_VS_JOIN_PARTS];
    uint64_t j_pmoff[OLAP_VS_JOIN_PARTS + 1u];
    uint64_t j_ccnt[OLAP_VS_CPU_PARTS];
    uint64_t j_coff[OLAP_VS_CPU_PARTS + 1u];

    // Filter-agg descriptors & buffers
    bm_olap_filter_agg_desc fadesc;
    id<MTLBuffer> o_faa, o_fab, o_fav;
    id<MTLBuffer> b_faa, b_fab, b_fav;
    id<MTLBuffer> b_fa_cnt, b_fa_sum, b_fa_min, b_fa_max;
    bm_olap_agg_result o_fares;
    bm_olap_agg_result b_fares;
    bm_olap_agg_result fa_parts[OLAP_VS_CPU_PARTS];

    BMVsOlapCand *winner;
} olap_vs_state;

// ---------------------------------------------------------------------------
// Deterministic Parallel Data Generators (Strictly Outside Timing)
// ---------------------------------------------------------------------------

static void fill_filter_f32(uint32_t N, float *col)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * part) / OLAP_VS_CPU_PARTS);
        uint32_t i1 =
            (uint32_t)(((uint64_t)N * (part + 1u)) / OLAP_VS_CPU_PARTS);
        uint64_t s = 0x1081A001ull ^ ((uint64_t)part * 0x9e3779b97f4a7c15ull);
        for (uint32_t i = i0; i < i1; i++) {
            uint64_t r = olap_splitmix64(&s);
            col[i] = (float)((int32_t)(r % 20001u) - 10000) * 0.1f;
        }
    });
}

static void fill_group_agg_f32(uint32_t N, uint32_t G, uint32_t *keys,
                               float *val)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * part) / OLAP_VS_CPU_PARTS);
        uint32_t i1 =
            (uint32_t)(((uint64_t)N * (part + 1u)) / OLAP_VS_CPU_PARTS);
        uint64_t s = 0x1082B003ull ^ ((uint64_t)part * 0x9e3779b97f4a7c15ull);
        for (uint32_t i = i0; i < i1; i++) {
            uint64_t r = olap_splitmix64(&s);
            keys[i] = (uint32_t)(r % G);
            val[i] = 0.5f + (float)((r >> 24) % 10001u) * 0.001f;
        }
    });
}

static void fill_hash_join_u32(uint32_t N_r, uint32_t N_s, uint32_t *R,
                               uint32_t *S)
{
    // Bijective permutation of [0, 2*N_r) taking first N_r elements gives
    // N_r guaranteed-unique keys well-mixed across [0, 2*N_r) (including 0).
    // Works for any power-of-2 or even M = 2*N_r using gcd(stride, M) == 1.
    uint32_t M = N_r * 2u;
    uint32_t stride = 2654435761u; // odd; coprime to power-of-2 M
    while (stride > 1u) {
        uint32_t a = stride, b = M;
        while (b != 0u) {
            uint32_t t = a % b;
            a = b;
            b = t;
        }
        if (a == 1u) break;
        stride += 2u;
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t r0 = (uint32_t)(((uint64_t)N_r * part) / OLAP_VS_CPU_PARTS);
        uint32_t r1 =
            (uint32_t)(((uint64_t)N_r * (part + 1u)) / OLAP_VS_CPU_PARTS);
        for (uint32_t i = r0; i < r1; i++) {
            R[i] = (uint32_t)(((uint64_t)i * (uint64_t)stride) % (uint64_t)M);
        }
    });
    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t s0 = (uint32_t)(((uint64_t)N_s * part) / OLAP_VS_CPU_PARTS);
        uint32_t s1 =
            (uint32_t)(((uint64_t)N_s * (part + 1u)) / OLAP_VS_CPU_PARTS);
        uint64_t rng = 0x1083C005ull ^ ((uint64_t)part * 0x9e3779b97f4a7c15ull);
        for (uint32_t i = s0; i < s1; i++) {
            uint64_t r = olap_splitmix64(&rng);
            S[i] = (uint32_t)(r % M); // ~50% match rate against R
        }
    });
}

static void fill_filter_agg_f32(uint32_t N, float *a, float *b, float *val)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * part) / OLAP_VS_CPU_PARTS);
        uint32_t i1 =
            (uint32_t)(((uint64_t)N * (part + 1u)) / OLAP_VS_CPU_PARTS);
        uint64_t s = 0x1084D007ull ^ ((uint64_t)part * 0x9e3779b97f4a7c15ull);
        for (uint32_t i = i0; i < i1; i++) {
            uint64_t r = olap_splitmix64(&s);
            a[i] = (float)((int32_t)(r % 20001u) - 10000) * 0.1f;
            b[i] = (float)((int32_t)((r >> 16) % 10001u) - 5000) * 0.1f;
            val[i] = 0.5f + (float)((r >> 32) % 10001u) * 0.001f;
        }
    });
}

// ---------------------------------------------------------------------------
// Zero-Malloc CPU / Accelerate vDSP / 10-Core GCD Baselines
// ---------------------------------------------------------------------------

static void base_filter_gcd(olap_vs_state *st)
{
    const uint32_t N = st->d0;
    const float *col = (const float *)st->b_fcol.contents;
    uint32_t *oi = (uint32_t *)st->b_foi.contents;
    const float lo = st->fdesc.lo, hi = st->fdesc.hi;
    uint32_t *cnt = st->flt_cnt;
    uint32_t *off = st->flt_off;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t p) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * p) / OLAP_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (p + 1u)) / OLAP_VS_CPU_PARTS);
        uint32_t c = 0u;
        for (uint32_t i = i0; i < i1; i++) {
            float x = col[i];
            c += (uint32_t)(x >= lo && x <= hi);
        }
        cnt[p] = c;
    });
    uint32_t tot = 0u;
    for (uint32_t p = 0u; p < OLAP_VS_CPU_PARTS; p++) {
        off[p] = tot;
        tot += cnt[p];
    }
    off[OLAP_VS_CPU_PARTS] = tot;
    st->b_fcount = tot;

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t p) {
        if (cnt[p] == 0u) return;
        uint32_t i0 = (uint32_t)(((uint64_t)N * p) / OLAP_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (p + 1u)) / OLAP_VS_CPU_PARTS);
        uint32_t pos = off[p];
        for (uint32_t i = i0; i < i1; i++) {
            float x = col[i];
            if (x >= lo && x <= hi) {
                oi[pos++] = i;
            }
        }
    });
}

static void base_filter_vdsp_gcd(olap_vs_state *st)
{
    const uint32_t N = st->d0;
    const float *col = (const float *)st->b_fcol.contents;
    uint32_t *oi = (uint32_t *)st->b_foi.contents;
    const float lo = st->fdesc.lo, hi = st->fdesc.hi;
    uint32_t *cnt = st->flt_cnt;
    uint32_t *off = st->flt_off;
    float *tiles = st->vdsp_tile;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t p) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * p) / OLAP_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (p + 1u)) / OLAP_VS_CPU_PARTS);
        float *t = tiles + p * OLAP_VS_VDSP_TILE;
        uint32_t c = 0u;
        float lo_v = lo, hi_v = hi;
        for (uint32_t b = i0; b < i1; b += OLAP_VS_VDSP_TILE) {
            uint32_t m = (i1 - b < OLAP_VS_VDSP_TILE) ? (i1 - b) : OLAP_VS_VDSP_TILE;
            vDSP_vclip(col + b, 1, &lo_v, &hi_v, t, 1, (vDSP_Length)m);
            for (uint32_t j = 0u; j < m; j++) {
                c += (uint32_t)(col[b + j] == t[j]);
            }
        }
        cnt[p] = c;
    });
    uint32_t tot = 0u;
    for (uint32_t p = 0u; p < OLAP_VS_CPU_PARTS; p++) {
        off[p] = tot;
        tot += cnt[p];
    }
    off[OLAP_VS_CPU_PARTS] = tot;
    st->b_fcount = tot;

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t p) {
        if (cnt[p] == 0u) return;
        uint32_t i0 = (uint32_t)(((uint64_t)N * p) / OLAP_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (p + 1u)) / OLAP_VS_CPU_PARTS);
        float *t = tiles + p * OLAP_VS_VDSP_TILE;
        uint32_t pos = off[p];
        float lo_v = lo, hi_v = hi;
        for (uint32_t b = i0; b < i1; b += OLAP_VS_VDSP_TILE) {
            uint32_t m = (i1 - b < OLAP_VS_VDSP_TILE) ? (i1 - b) : OLAP_VS_VDSP_TILE;
            vDSP_vclip(col + b, 1, &lo_v, &hi_v, t, 1, (vDSP_Length)m);
            for (uint32_t j = 0u; j < m; j++) {
                if (col[b + j] == t[j]) {
                    oi[pos++] = b + j;
                }
            }
        }
    });
}

static void base_group_gcd_priv(olap_vs_state *st)
{
    const uint32_t N = st->d0, G = st->d1;
    const uint32_t *keys = (const uint32_t *)st->b_gk.contents;
    const float *val = (const float *)st->b_gv.contents;
    uint64_t *oc = (uint64_t *)st->b_goc.contents;
    double *os = (double *)st->b_gos.contents;
    float *omn = (float *)st->b_gomn.contents;
    float *omx = (float *)st->b_gomx.contents;
    uint64_t *pcnt = st->gcd_gcnt;
    double *psum = st->gcd_gsum;
    float *pmin = st->gcd_gmin;
    float *pmax = st->gcd_gmax;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t p) {
        uint64_t *lc = pcnt + p * G;
        double *ls = psum + p * G;
        float *lmn = pmin + p * G;
        float *lmx = pmax + p * G;
        memset(lc, 0, (size_t)G * sizeof(uint64_t));
        memset(ls, 0, (size_t)G * sizeof(double));
        for (uint32_t g = 0u; g < G; g++) {
            lmn[g] = INFINITY;
            lmx[g] = -INFINITY;
        }
        uint32_t i0 = (uint32_t)(((uint64_t)N * p) / OLAP_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (p + 1u)) / OLAP_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t k = keys[i];
            if (k < G) {
                float v = val[i];
                lc[k]++;
                ls[k] += (double)v;
                if (v < lmn[k]) lmn[k] = v;
                if (v > lmx[k]) lmx[k] = v;
            }
        }
    });

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t p) {
        uint32_t g0 = (uint32_t)(((uint64_t)G * p) / OLAP_VS_CPU_PARTS);
        uint32_t g1 = (uint32_t)(((uint64_t)G * (p + 1u)) / OLAP_VS_CPU_PARTS);
        for (uint32_t g = g0; g < g1; g++) {
            uint64_t c = 0ull;
            double s = 0.0;
            float mn = INFINITY, mx = -INFINITY;
            for (uint32_t t = 0u; t < OLAP_VS_CPU_PARTS; t++) {
                size_t idx = (size_t)t * G + g;
                c += pcnt[idx];
                s += psum[idx];
                if (pmin[idx] < mn) mn = pmin[idx];
                if (pmax[idx] > mx) mx = pmax[idx];
            }
            oc[g] = c;
            os[g] = s;
            omn[g] = mn;
            omx[g] = mx;
        }
    });
}

static void base_group_gcd_part(olap_vs_state *st)
{
    const uint32_t N = st->d0, G = st->d1;
    const uint32_t *keys = (const uint32_t *)st->b_gk.contents;
    const float *val = (const float *)st->b_gv.contents;
    uint64_t *oc = (uint64_t *)st->b_goc.contents;
    double *os = (double *)st->b_gos.contents;
    float *omn = (float *)st->b_gomn.contents;
    float *omx = (float *)st->b_gomx.contents;
    uint32_t *pk = st->gcd_gpk;
    float *pv = st->gcd_gpv;
    uint32_t (*hist)[64] = st->gcd_gp_hist;
    uint32_t (*cur)[64] = st->gcd_gp_cur;
    uint32_t *poff = st->gcd_gp_off;
    const uint32_t P = 64u;
    const uint32_t gpp = (G + P - 1u) / P;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t t) {
        memset(hist[t], 0, P * sizeof(uint32_t));
        uint32_t i0 = (uint32_t)(((uint64_t)N * t) / OLAP_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (t + 1u)) / OLAP_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t k = keys[i];
            if (k < G) hist[t][k / gpp]++;
        }
    });
    uint32_t run = 0u;
    for (uint32_t p = 0u; p < P; p++) {
        poff[p] = run;
        for (uint32_t t = 0u; t < OLAP_VS_CPU_PARTS; t++) {
            cur[t][p] = run;
            run += hist[t][p];
        }
    }
    poff[P] = run;

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t t) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * t) / OLAP_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (t + 1u)) / OLAP_VS_CPU_PARTS);
        uint32_t *lc = cur[t];
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t k = keys[i];
            if (k < G) {
                uint32_t dst = lc[k / gpp]++;
                pk[dst] = k;
                pv[dst] = val[i];
            }
        }
    });

    dispatch_apply((size_t)P, dq, ^(size_t p) {
        uint32_t g0 = (uint32_t)p * gpp;
        uint32_t g1 = g0 + gpp;
        if (g0 >= G) return;
        if (g1 > G) g1 = G;
        for (uint32_t g = g0; g < g1; g++) {
            oc[g] = 0ull;
            os[g] = 0.0;
            omn[g] = INFINITY;
            omx[g] = -INFINITY;
        }
        uint32_t lo = poff[p], hi = poff[p + 1u];
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t k = pk[i];
            float v = pv[i];
            oc[k]++;
            os[k] += (double)v;
            if (v < omn[k]) omn[k] = v;
            if (v > omx[k]) omx[k] = v;
        }
    });
}

static void base_join_gcd_flat(olap_vs_state *st)
{
    const uint32_t nr = st->d0, ns = st->d1;
    const uint32_t *R = (const uint32_t *)st->b_jR.contents;
    const uint32_t *S = (const uint32_t *)st->b_jS.contents;
    uint32_t *ob = (uint32_t *)st->b_job.contents;
    uint32_t *op = (uint32_t *)st->b_jop.contents;
    const uint32_t cap = st->j_flat_cap;
    const uint32_t mask = cap - 1u;
    uint32_t *ht = st->j_ht;
    uint32_t *tm = st->j_tmp_m;
    uint64_t *ccnt = st->j_ccnt;
    uint64_t *coff = st->j_coff;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t t) {
        uint32_t c0 = (uint32_t)(((uint64_t)cap * t) / OLAP_VS_CPU_PARTS);
        uint32_t c1 = (uint32_t)(((uint64_t)cap * (t + 1u)) / OLAP_VS_CPU_PARTS);
        for (uint32_t i = c0; i < c1; i++) {
            ht[(size_t)i * 2u] = OLAP_VS_EMPTY_KEY;
        }
    });

    _Atomic uint32_t *aht = (_Atomic uint32_t *)ht;
    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t t) {
        uint32_t r0 = (uint32_t)(((uint64_t)nr * t) / OLAP_VS_CPU_PARTS);
        uint32_t r1 = (uint32_t)(((uint64_t)nr * (t + 1u)) / OLAP_VS_CPU_PARTS);
        for (uint32_t r = r0; r < r1; r++) {
            uint32_t k = R[r];
            uint32_t s = olap_hash_u32(k) & mask;
            for (;;) {
                uint32_t exp = OLAP_VS_EMPTY_KEY;
                if (atomic_compare_exchange_strong_explicit(
                        &aht[(size_t)s * 2u], &exp, k, memory_order_relaxed,
                        memory_order_relaxed)) {
                    ht[(size_t)s * 2u + 1u] = r;
                    break;
                }
                s = (s + 1u) & mask;
            }
        }
    });

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t t) {
        uint32_t s0 = (uint32_t)(((uint64_t)ns * t) / OLAP_VS_CPU_PARTS);
        uint32_t s1 = (uint32_t)(((uint64_t)ns * (t + 1u)) / OLAP_VS_CPU_PARTS);
        uint64_t loc = 0ull;
        for (uint32_t i = s0; i < s1; i++) {
            uint32_t k = S[i];
            uint32_t s = olap_hash_u32(k) & mask;
            uint32_t mv = 0u;
            for (;;) {
                uint32_t cur = ht[(size_t)s * 2u];
                if (cur == k) {
                    mv = ht[(size_t)s * 2u + 1u] + 1u;
                    loc++;
                    break;
                }
                if (cur == OLAP_VS_EMPTY_KEY) break;
                s = (s + 1u) & mask;
            }
            tm[i] = mv;
        }
        ccnt[t] = loc;
    });

    uint64_t tot = 0ull;
    for (uint32_t t = 0u; t < OLAP_VS_CPU_PARTS; t++) {
        coff[t] = tot;
        tot += ccnt[t];
    }
    coff[OLAP_VS_CPU_PARTS] = tot;
    st->b_jcount = tot;

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t t) {
        uint32_t s0 = (uint32_t)(((uint64_t)ns * t) / OLAP_VS_CPU_PARTS);
        uint32_t s1 = (uint32_t)(((uint64_t)ns * (t + 1u)) / OLAP_VS_CPU_PARTS);
        uint64_t pos = coff[t];
        for (uint32_t i = s0; i < s1; i++) {
            uint32_t mv = tm[i];
            if (mv != 0u) {
                ob[pos] = mv - 1u;
                op[pos] = i;
                pos++;
            }
        }
    });
}

static void base_join_gcd_part(olap_vs_state *st)
{
    const uint32_t nr = st->d0, ns = st->d1;
    const uint32_t P = OLAP_VS_JOIN_PARTS;
    const uint32_t sh = 32u - OLAP_VS_JOIN_PBITS;
    const uint32_t *R = (const uint32_t *)st->b_jR.contents;
    const uint32_t *S = (const uint32_t *)st->b_jS.contents;
    uint32_t *ob = (uint32_t *)st->b_job.contents;
    uint32_t *op = (uint32_t *)st->b_jop.contents;
    uint32_t (*rh)[OLAP_VS_JOIN_PARTS] = st->j_rhist;
    uint32_t (*rc)[OLAP_VS_JOIN_PARTS] = st->j_rcur;
    uint32_t *roff = st->j_roff;
    uint32_t *rkv = st->j_rkv;
    uint32_t *pht_off = st->j_pht_off;
    uint32_t *pcap = st->j_pcap;
    uint32_t *ht = st->j_ht;
    uint32_t (*shist)[OLAP_VS_JOIN_PARTS] = st->j_shist;
    uint32_t (*scur)[OLAP_VS_JOIN_PARTS] = st->j_scur;
    uint32_t *soff = st->j_soff;
    uint32_t *skv = st->j_skv;
    uint32_t *tm = st->j_tmp_m;
    uint64_t *pmcnt = st->j_pmcnt;
    uint64_t *pmoff = st->j_pmoff;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // 1. Partition R into 64 L2-hot chunks & build 64 independent sub-tables.
    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t t) {
        memset(rh[t], 0, P * sizeof(uint32_t));
        uint32_t r0 = (uint32_t)(((uint64_t)nr * t) / OLAP_VS_CPU_PARTS);
        uint32_t r1 = (uint32_t)(((uint64_t)nr * (t + 1u)) / OLAP_VS_CPU_PARTS);
        for (uint32_t r = r0; r < r1; r++) {
            rh[t][olap_hash_u32(R[r]) >> sh]++;
        }
    });
    uint32_t rrun = 0u, hrun = 0u;
    for (uint32_t p = 0u; p < P; p++) {
        roff[p] = rrun;
        uint32_t pc = 0u;
        for (uint32_t t = 0u; t < OLAP_VS_CPU_PARTS; t++) {
            rc[t][p] = rrun;
            rrun += rh[t][p];
            pc += rh[t][p];
        }
        pht_off[p] = hrun;
        uint32_t cap = (pc == 0u) ? 0u : olap_next_pow2(pc < 16u ? 32u : (pc * 3u) / 2u + 1u);
        pcap[p] = cap;
        hrun += cap;
    }
    roff[P] = rrun;
    pht_off[P] = hrun;

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t t) {
        uint32_t r0 = (uint32_t)(((uint64_t)nr * t) / OLAP_VS_CPU_PARTS);
        uint32_t r1 = (uint32_t)(((uint64_t)nr * (t + 1u)) / OLAP_VS_CPU_PARTS);
        uint32_t *lc = rc[t];
        for (uint32_t r = r0; r < r1; r++) {
            uint32_t k = R[r];
            uint32_t dst = lc[olap_hash_u32(k) >> sh]++;
            rkv[(size_t)dst * 2u] = k;
            rkv[(size_t)dst * 2u + 1u] = r;
        }
    });

    dispatch_apply((size_t)P, dq, ^(size_t p) {
        uint32_t cap = pcap[p];
        if (cap == 0u) return;
        uint32_t *pht = ht + (size_t)pht_off[p] * 2u;
        for (uint32_t i = 0u; i < cap; i++) pht[(size_t)i * 2u] = OLAP_VS_EMPTY_KEY;
        uint32_t mask = cap - 1u;
        uint32_t lo = roff[p], hi = roff[p + 1u];
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t k = rkv[(size_t)i * 2u];
            uint32_t r = rkv[(size_t)i * 2u + 1u];
            uint32_t s = olap_hash_u32(k) & mask;
            while (pht[(size_t)s * 2u] != OLAP_VS_EMPTY_KEY) s = (s + 1u) & mask;
            pht[(size_t)s * 2u] = k;
            pht[(size_t)s * 2u + 1u] = r;
        }
    });

    // 2. Partition S into 64 L2-hot chunks & probe partition-by-partition.
    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t t) {
        memset(shist[t], 0, P * sizeof(uint32_t));
        uint32_t s0 = (uint32_t)(((uint64_t)ns * t) / OLAP_VS_CPU_PARTS);
        uint32_t s1 = (uint32_t)(((uint64_t)ns * (t + 1u)) / OLAP_VS_CPU_PARTS);
        for (uint32_t i = s0; i < s1; i++) {
            shist[t][olap_hash_u32(S[i]) >> sh]++;
        }
    });
    uint32_t srun = 0u;
    for (uint32_t p = 0u; p < P; p++) {
        soff[p] = srun;
        for (uint32_t t = 0u; t < OLAP_VS_CPU_PARTS; t++) {
            scur[t][p] = srun;
            srun += shist[t][p];
        }
    }
    soff[P] = srun;

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t t) {
        uint32_t s0 = (uint32_t)(((uint64_t)ns * t) / OLAP_VS_CPU_PARTS);
        uint32_t s1 = (uint32_t)(((uint64_t)ns * (t + 1u)) / OLAP_VS_CPU_PARTS);
        uint32_t *lc = scur[t];
        for (uint32_t i = s0; i < s1; i++) {
            uint32_t k = S[i];
            uint32_t dst = lc[olap_hash_u32(k) >> sh]++;
            skv[(size_t)dst * 2u] = k;
            skv[(size_t)dst * 2u + 1u] = i;
        }
    });

    dispatch_apply((size_t)P, dq, ^(size_t p) {
        uint32_t cap = pcap[p];
        uint32_t lo = soff[p], hi = soff[p + 1u];
        if (cap == 0u || lo == hi) {
            pmcnt[p] = 0ull;
            return;
        }
        const uint32_t *pht = ht + (size_t)pht_off[p] * 2u;
        uint32_t mask = cap - 1u;
        uint64_t loc = 0ull;
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t k = skv[(size_t)i * 2u];
            uint32_t s = olap_hash_u32(k) & mask;
            uint32_t mv = 0u;
            for (;;) {
                uint32_t cur = pht[(size_t)s * 2u];
                if (cur == k) {
                    mv = pht[(size_t)s * 2u + 1u] + 1u;
                    loc++;
                    break;
                }
                if (cur == OLAP_VS_EMPTY_KEY) break;
                s = (s + 1u) & mask;
            }
            tm[i] = mv;
        }
        pmcnt[p] = loc;
    });

    uint64_t tot = 0ull;
    for (uint32_t p = 0u; p < P; p++) {
        pmoff[p] = tot;
        tot += pmcnt[p];
    }
    pmoff[P] = tot;
    st->b_jcount = tot;

    dispatch_apply((size_t)P, dq, ^(size_t p) {
        if (pmcnt[p] == 0ull) return;
        uint32_t lo = soff[p], hi = soff[p + 1u];
        uint64_t pos = pmoff[p];
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t mv = tm[i];
            if (mv != 0u) {
                ob[pos] = mv - 1u;
                op[pos] = skv[(size_t)i * 2u + 1u];
                pos++;
            }
        }
    });
}

static void base_fagg_vdsp_range(const float *a, const float *b, const float *v,
                                 uint32_t i0, uint32_t i1, float lo_a,
                                 float hi_a, float lo_b, float *tile,
                                 bm_olap_agg_result *out)
{
    uint64_t cnt = 0ull;
    double sum = 0.0;
    float mn = INFINITY, mx = -INFINITY;
    for (uint32_t blk = i0; blk < i1; blk += OLAP_VS_VDSP_TILE) {
        uint32_t m =
            (i1 - blk < OLAP_VS_VDSP_TILE) ? (i1 - blk) : OLAP_VS_VDSP_TILE;
        uint32_t k = 0u;
        for (uint32_t j = 0u; j < m; j++) {
            float xa = a[blk + j];
            float xb = b[blk + j];
            if (xa >= lo_a && xa <= hi_a && xb >= lo_b) {
                tile[k++] = v[blk + j];
            }
        }
        if (k > 0u) {
            float s = 0.0f, tmn = INFINITY, tmx = -INFINITY;
            vDSP_sve(tile, 1, &s, (vDSP_Length)k);
            vDSP_minv(tile, 1, &tmn, (vDSP_Length)k);
            vDSP_maxv(tile, 1, &tmx, (vDSP_Length)k);
            cnt += k;
            sum += (double)s;
            if (tmn < mn) mn = tmn;
            if (tmx > mx) mx = tmx;
        }
    }
    out->count = cnt;
    out->sum_f64 = sum;
    out->min_f32 = mn;
    out->max_f32 = mx;
}

static void base_fagg_vdsp_1t(olap_vs_state *st)
{
    base_fagg_vdsp_range((const float *)st->b_faa.contents,
                         (const float *)st->b_fab.contents,
                         (const float *)st->b_fav.contents, 0u, st->d0,
                         st->fadesc.lo_a_f32, st->fadesc.hi_a_f32,
                         st->fadesc.lo_b_f32, st->vdsp_tile, &st->b_fares);
}

static void base_fagg_vdsp_gcd(olap_vs_state *st)
{
    const uint32_t N = st->d0;
    const float *a = (const float *)st->b_faa.contents;
    const float *b = (const float *)st->b_fab.contents;
    const float *v = (const float *)st->b_fav.contents;
    const float lo_a = st->fadesc.lo_a_f32, hi_a = st->fadesc.hi_a_f32;
    const float lo_b = st->fadesc.lo_b_f32;
    float *tiles = st->vdsp_tile;
    bm_olap_agg_result *parts = st->fa_parts;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t p) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * p) / OLAP_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (p + 1u)) / OLAP_VS_CPU_PARTS);
        base_fagg_vdsp_range(a, b, v, i0, i1, lo_a, hi_a, lo_b,
                             tiles + p * OLAP_VS_VDSP_TILE, &parts[p]);
    });
    uint64_t tc = 0ull;
    double ts = 0.0;
    float mn = INFINITY, mx = -INFINITY;
    for (uint32_t p = 0u; p < OLAP_VS_CPU_PARTS; p++) {
        tc += parts[p].count;
        ts += parts[p].sum_f64;
        if (parts[p].min_f32 < mn) mn = parts[p].min_f32;
        if (parts[p].max_f32 > mx) mx = parts[p].max_f32;
    }
    st->b_fares.count = tc;
    st->b_fares.sum_f64 = ts;
    st->b_fares.min_f32 = mn;
    st->b_fares.max_f32 = mx;
}

static void base_fagg_gcd(olap_vs_state *st)
{
    const uint32_t N = st->d0;
    const float *a = (const float *)st->b_faa.contents;
    const float *b = (const float *)st->b_fab.contents;
    const float *v = (const float *)st->b_fav.contents;
    const float lo_a = st->fadesc.lo_a_f32, hi_a = st->fadesc.hi_a_f32;
    const float lo_b = st->fadesc.lo_b_f32;
    bm_olap_agg_result *parts = st->fa_parts;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply((size_t)OLAP_VS_CPU_PARTS, dq, ^(size_t p) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * p) / OLAP_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (p + 1u)) / OLAP_VS_CPU_PARTS);
        uint64_t c = 0ull;
        double s = 0.0;
        float mn = INFINITY, mx = -INFINITY;
        for (uint32_t i = i0; i < i1; i++) {
            float xa = a[i], xb = b[i];
            if (xa >= lo_a && xa <= hi_a && xb >= lo_b) {
                float vv = v[i];
                c++;
                s += (double)vv;
                if (vv < mn) mn = vv;
                if (vv > mx) mx = vv;
            }
        }
        parts[p].count = c;
        parts[p].sum_f64 = s;
        parts[p].min_f32 = mn;
        parts[p].max_f32 = mx;
    });
    uint64_t tc = 0ull;
    double ts = 0.0;
    float mn = INFINITY, mx = -INFINITY;
    for (uint32_t p = 0u; p < OLAP_VS_CPU_PARTS; p++) {
        tc += parts[p].count;
        ts += parts[p].sum_f64;
        if (parts[p].min_f32 < mn) mn = parts[p].min_f32;
        if (parts[p].max_f32 > mx) mx = parts[p].max_f32;
    }
    st->b_fares.count = tc;
    st->b_fares.sum_f64 = ts;
    st->b_fares.min_f32 = mn;
    st->b_fares.max_f32 = mx;
}

// ---------------------------------------------------------------------------
// MPSGraph Candidate Builders (L1 / L0 / exL1 / exL0 + Symmetric .ev)
// ---------------------------------------------------------------------------

static void add_mpsg_variants(
    NSMutableArray<BMVsOlapCand *> *list, NSString *prefix,
    olap_cand_kind kind, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results,
    int allow_exec)
{
    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_olap_dev];
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    NSString *const tags[2] = {@"L1", @"L0"};

    for (int oi = 0; oi < 2; oi++) {
        @try {
            MPSGraphCompilationDescriptor *cd =
                [MPSGraphCompilationDescriptor new];
            cd.optimizationLevel = opts[oi];
            MPSGraphExecutionDescriptor *ed =
                [MPSGraphExecutionDescriptor new];
            ed.compilationDescriptor = cd;

            BMVsOlapCand *c = [BMVsOlapCand new];
            c.name = [NSString stringWithFormat:@"%@.%@", prefix, tags[oi]];
            c.kind = kind;
            c.isCpu = 0;
            c.useExec = 0;
            c.graph = g;
            c.execDesc = ed;
            c.feeds = feeds;
            c.results = results;
            [list addObject:c];

            if (!allow_exec) continue;

            NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
                [NSMutableDictionary new];
            for (MPSGraphTensor *t in feeds) {
                MPSGraphTensorData *td = feeds[t];
                ft[t] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                         dataType:td.dataType];
            }
            MPSGraphExecutable *ex =
                [g compileWithDevice:gdev
                               feeds:ft
                       targetTensors:results.allKeys
                    targetOperations:nil
               compilationDescriptor:cd];
            if (ex == nil) continue;

            NSMutableArray<MPSGraphTensorData *> *ein = [NSMutableArray new];
            for (MPSGraphTensor *t in ex.feedTensors) {
                if (feeds[t] == nil) { ein = nil; break; }
                [ein addObject:feeds[t]];
            }
            NSMutableArray<MPSGraphTensorData *> *eout = [NSMutableArray new];
            for (MPSGraphTensor *t in ex.targetTensors) {
                if (results[t] == nil) { eout = nil; break; }
                [eout addObject:results[t]];
            }
            if (ein == nil || eout == nil) continue;

            BMVsOlapCand *ce = [BMVsOlapCand new];
            ce.name = [NSString stringWithFormat:@"%@.ex%@", prefix, tags[oi]];
            ce.kind = kind;
            ce.isCpu = 0;
            ce.useExec = 1;
            ce.graph = g;
            ce.exec = ex;
            ce.execDesc = ed;
            ce.execIn = ein;
            ce.execOut = eout;
            [list addObject:ce];
        } @catch (NSException *ex) {
            (void)ex;
        }
    }
}

static void build_filter_mpsg_cands(olap_vs_state *st, uint32_t ref_cnt,
                                    NSMutableArray<BMVsOlapCand *> *list)
{
    const uint32_t N = st->d0;
    // 1. Static-shape cumsum + select + scatterAlongAxis (supports exL1/exL0).
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:@[@(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        MPSGraphTensor *tlo = [g constantWithScalar:st->fdesc.lo
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *thi = [g constantWithScalar:st->fdesc.hi
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ge = [g greaterThanOrEqualToWithPrimaryTensor:tx
                                                      secondaryTensor:tlo
                                                                 name:nil];
        MPSGraphTensor *le = [g lessThanOrEqualToWithPrimaryTensor:tx
                                                   secondaryTensor:thi
                                                              name:nil];
        MPSGraphTensor *pred = [g logicalANDWithPrimaryTensor:ge
                                              secondaryTensor:le
                                                         name:nil];
        MPSGraphTensor *mi = [g castTensor:pred
                                    toType:MPSDataTypeInt32
                                      name:nil];
        MPSGraphTensor *pos = [g cumulativeSumWithTensor:mi
                                                    axis:0
                                               exclusive:YES
                                                 reverse:NO
                                                    name:nil];
        MPSGraphTensor *oob = [g constantWithScalar:(double)N
                                           dataType:MPSDataTypeInt32];
        MPSGraphTensor *dst = [g selectWithPredicateTensor:pred
                                       truePredicateTensor:pos
                                      falsePredicateTensor:oob
                                                      name:nil];
        MPSGraphTensor *idx = [g coordinateAlongAxis:0
                                           withShape:@[@(N)]
                                                name:nil];
        MPSGraphTensor *out = [g scatterAlongAxis:0
                                withUpdatesTensor:idx
                                    indicesTensor:dst
                                            shape:@[@(N)]
                                             mode:MPSGraphScatterModeSet
                                             name:nil];
        MPSGraphTensor *cnt = [g reductionSumWithTensor:mi axis:0 name:nil];

        MPSGraphTensorData *dx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_fcol
                                                    shape:@[@(N)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *do_i =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_foi
                                                    shape:@[@(N)]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *do_c =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_fcnt
                                                    shape:@[@1]
                                                 dataType:MPSDataTypeInt32];
        add_mpsg_variants(list, @"mpsg.cs", OLAP_CAND_FLT_MPSG_CS, g,
                          @{tx : dx}, @{out : do_i, cnt : do_c}, 1);
    } @catch (NSException *ex) {
        (void)ex;
    }

    // 2. Dynamic nonZeroIndicesOfTensor with prebound [ref_cnt, 1] result.
    if (ref_cnt > 0u) {
        @try {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *tx = [g placeholderWithShape:@[@(N)]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"x"];
            MPSGraphTensor *tlo = [g constantWithScalar:st->fdesc.lo
                                               dataType:MPSDataTypeFloat32];
            MPSGraphTensor *thi = [g constantWithScalar:st->fdesc.hi
                                               dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ge = [g greaterThanOrEqualToWithPrimaryTensor:tx
                                                          secondaryTensor:tlo
                                                                     name:nil];
            MPSGraphTensor *le = [g lessThanOrEqualToWithPrimaryTensor:tx
                                                       secondaryTensor:thi
                                                                  name:nil];
            MPSGraphTensor *pred = [g logicalANDWithPrimaryTensor:ge
                                                  secondaryTensor:le
                                                             name:nil];
            MPSGraphTensor *nz = [g nonZeroIndicesOfTensor:pred name:nil];

            MPSGraphTensorData *dx = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->b_fcol
                            shape:@[@(N)]
                         dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *do_i = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->b_foi
                            shape:@[@(ref_cnt), @1]
                         dataType:MPSDataTypeInt32];
            add_mpsg_variants(list, @"mpsg.nz", OLAP_CAND_FLT_MPSG_NZ, g,
                              @{tx : dx}, @{nz : do_i}, 0);
        } @catch (NSException *ex) {
            (void)ex;
        }
    }
}

static void build_group_mpsg_cands(olap_vs_state *st,
                                   NSMutableArray<BMVsOlapCand *> *list)
{
    const uint32_t N = st->d0, G = st->d1;
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tk = [g placeholderWithShape:@[@(N)]
                                            dataType:MPSDataTypeInt32
                                                name:@"k"];
        MPSGraphTensor *tv = [g placeholderWithShape:@[@(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"v"];
        MPSGraphTensor *one = [g broadcastTensor:
            [g constantWithScalar:1 dataType:MPSDataTypeInt32]
                                         toShape:@[@(N)]
                                            name:nil];
        MPSGraphTensor *oc = [g scatterAlongAxis:0
                               withUpdatesTensor:one
                                   indicesTensor:tk
                                           shape:@[@(G)]
                                            mode:MPSGraphScatterModeAdd
                                            name:nil];
        MPSGraphTensor *os = [g scatterAlongAxis:0
                               withUpdatesTensor:tv
                                   indicesTensor:tk
                                           shape:@[@(G)]
                                            mode:MPSGraphScatterModeAdd
                                            name:nil];
        MPSGraphTensor *omn = [g scatterAlongAxis:0
                                withUpdatesTensor:tv
                                    indicesTensor:tk
                                            shape:@[@(G)]
                                             mode:MPSGraphScatterModeMin
                                             name:nil];
        MPSGraphTensor *omx = [g scatterAlongAxis:0
                                withUpdatesTensor:tv
                                    indicesTensor:tk
                                            shape:@[@(G)]
                                             mode:MPSGraphScatterModeMax
                                             name:nil];

        MPSGraphTensorData *dk =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_gk
                                                    shape:@[@(N)]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *dv =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_gv
                                                    shape:@[@(N)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *doc =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_goc_i32
                                                    shape:@[@(G)]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *dos =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_gos_f32
                                                    shape:@[@(G)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *domn =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_gomn
                                                    shape:@[@(G)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *domx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_gomx
                                                    shape:@[@(G)]
                                                 dataType:MPSDataTypeFloat32];
        add_mpsg_variants(list, @"mpsg.scat", OLAP_CAND_GRP_MPSG, g,
                          @{tk : dk, tv : dv},
                          @{oc : doc, os : dos, omn : domn, omx : domx}, 1);
    } @catch (NSException *ex) {
        (void)ex;
    }
}

static void build_join_mpsg_cands(olap_vs_state *st,
                                  NSMutableArray<BMVsOlapCand *> *list)
{
    const uint32_t nr = st->d0, ns = st->d1;
    const uint32_t M = nr * 2u;
    if (M > 33554432u) return;
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tR = [g placeholderWithShape:@[@(nr)]
                                            dataType:MPSDataTypeInt32
                                                name:@"R"];
        MPSGraphTensor *tS = [g placeholderWithShape:@[@(ns)]
                                            dataType:MPSDataTypeInt32
                                                name:@"S"];
        MPSGraphTensor *neg1 = [g constantWithScalar:-1
                                            dataType:MPSDataTypeInt32];
        MPSGraphTensor *tInit = [g broadcastTensor:neg1
                                           toShape:@[@(M)]
                                              name:nil];
        MPSGraphTensor *rIdx = [g coordinateAlongAxis:0
                                            withShape:@[@(nr)]
                                                 name:nil];
        MPSGraphTensor *lut = [g scatterAlongAxis:0
                                   withDataTensor:tInit
                                    updatesTensor:rIdx
                                    indicesTensor:tR
                                             mode:MPSGraphScatterModeSet
                                             name:nil];
        MPSGraphTensor *bidx = [g gatherWithUpdatesTensor:lut
                                            indicesTensor:tS
                                                     axis:0
                                          batchDimensions:0
                                                     name:nil];
        MPSGraphTensor *z0 = [g constantWithScalar:0 dataType:MPSDataTypeInt32];
        MPSGraphTensor *pred = [g greaterThanOrEqualToWithPrimaryTensor:bidx
                                                        secondaryTensor:z0
                                                                   name:nil];
        MPSGraphTensor *mi = [g castTensor:pred
                                    toType:MPSDataTypeInt32
                                      name:nil];
        MPSGraphTensor *pos = [g cumulativeSumWithTensor:mi
                                                    axis:0
                                               exclusive:YES
                                                 reverse:NO
                                                    name:nil];
        MPSGraphTensor *oob = [g constantWithScalar:(double)ns
                                           dataType:MPSDataTypeInt32];
        MPSGraphTensor *dst = [g selectWithPredicateTensor:pred
                                       truePredicateTensor:pos
                                      falsePredicateTensor:oob
                                                      name:nil];
        MPSGraphTensor *sIdx = [g coordinateAlongAxis:0
                                            withShape:@[@(ns)]
                                                 name:nil];
        MPSGraphTensor *out_b = [g scatterAlongAxis:0
                                  withUpdatesTensor:bidx
                                      indicesTensor:dst
                                              shape:@[@(ns)]
                                               mode:MPSGraphScatterModeSet
                                               name:nil];
        MPSGraphTensor *out_p = [g scatterAlongAxis:0
                                  withUpdatesTensor:sIdx
                                      indicesTensor:dst
                                              shape:@[@(ns)]
                                               mode:MPSGraphScatterModeSet
                                               name:nil];
        MPSGraphTensor *last_pos = [g sliceTensor:pos
                                        dimension:0
                                            start:(NSInteger)(ns - 1u)
                                           length:1
                                             name:nil];
        MPSGraphTensor *last_mi = [g sliceTensor:mi
                                       dimension:0
                                           start:(NSInteger)(ns - 1u)
                                          length:1
                                            name:nil];
        MPSGraphTensor *cnt = [g additionWithPrimaryTensor:last_pos
                                           secondaryTensor:last_mi
                                                      name:nil];

        MPSGraphTensorData *dR =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_jR
                                                    shape:@[@(nr)]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *dS =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_jS
                                                    shape:@[@(ns)]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *dob =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_job
                                                    shape:@[@(ns)]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *dop =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_jop
                                                    shape:@[@(ns)]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *dcnt =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_jcnt
                                                    shape:@[@1]
                                                 dataType:MPSDataTypeInt32];
        add_mpsg_variants(list, @"mpsg.join", OLAP_CAND_JOIN_MPSG, g,
                          @{tR : dR, tS : dS},
                          @{out_b : dob, out_p : dop, cnt : dcnt}, 1);
    } @catch (NSException *ex) {
        (void)ex;
    }
}

static void build_fagg_mpsg_cands(olap_vs_state *st,
                                  NSMutableArray<BMVsOlapCand *> *list)
{
    const uint32_t N = st->d0;
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *ta = [g placeholderWithShape:@[@(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"a"];
        MPSGraphTensor *tb = [g placeholderWithShape:@[@(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"b"];
        MPSGraphTensor *tv = [g placeholderWithShape:@[@(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"v"];
        MPSGraphTensor *loa = [g constantWithScalar:st->fadesc.lo_a_f32
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *hia = [g constantWithScalar:st->fadesc.hi_a_f32
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *lob = [g constantWithScalar:st->fadesc.lo_b_f32
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *p1 = [g greaterThanOrEqualToWithPrimaryTensor:ta
                                                      secondaryTensor:loa
                                                                 name:nil];
        MPSGraphTensor *p2 = [g lessThanOrEqualToWithPrimaryTensor:ta
                                                   secondaryTensor:hia
                                                              name:nil];
        MPSGraphTensor *p3 = [g greaterThanOrEqualToWithPrimaryTensor:tb
                                                      secondaryTensor:lob
                                                                 name:nil];
        MPSGraphTensor *pred = [g logicalANDWithPrimaryTensor:
            [g logicalANDWithPrimaryTensor:p1 secondaryTensor:p2 name:nil]
                                              secondaryTensor:p3
                                                         name:nil];
        MPSGraphTensor *mi = [g castTensor:pred
                                    toType:MPSDataTypeInt32
                                      name:nil];
        MPSGraphTensor *z0 = [g constantWithScalar:0.0
                                          dataType:MPSDataTypeFloat32];
        MPSGraphTensor *pinf = [g constantWithScalar:INFINITY
                                            dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ninf = [g constantWithScalar:-INFINITY
                                            dataType:MPSDataTypeFloat32];
        MPSGraphTensor *vs = [g selectWithPredicateTensor:pred
                                      truePredicateTensor:tv
                                     falsePredicateTensor:z0
                                                     name:nil];
        MPSGraphTensor *vmn = [g selectWithPredicateTensor:pred
                                       truePredicateTensor:tv
                                      falsePredicateTensor:pinf
                                                      name:nil];
        MPSGraphTensor *vmx = [g selectWithPredicateTensor:pred
                                       truePredicateTensor:tv
                                      falsePredicateTensor:ninf
                                                      name:nil];
        MPSGraphTensor *cnt = [g reductionSumWithTensor:mi axis:0 name:nil];
        MPSGraphTensor *sum = [g reductionSumWithTensor:vs axis:0 name:nil];
        MPSGraphTensor *mn = [g reductionMinimumWithTensor:vmn axis:0 name:nil];
        MPSGraphTensor *mx = [g reductionMaximumWithTensor:vmx axis:0 name:nil];

        MPSGraphTensorData *da =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_faa
                                                    shape:@[@(N)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *db =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_fab
                                                    shape:@[@(N)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dv =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_fav
                                                    shape:@[@(N)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dc =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_fa_cnt
                                                    shape:@[@1]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *ds =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_fa_sum
                                                    shape:@[@1]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dmn =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_fa_min
                                                    shape:@[@1]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dmx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_fa_max
                                                    shape:@[@1]
                                                 dataType:MPSDataTypeFloat32];
        add_mpsg_variants(list, @"mpsg.agg", OLAP_CAND_FAGG_MPSG, g,
                          @{ta : da, tb : db, tv : dv},
                          @{cnt : dc, sum : ds, mn : dmn, mx : dmx}, 1);
    } @catch (NSException *ex) {
        (void)ex;
    }
}

// ---------------------------------------------------------------------------
// Candidate & Ours Execution (Strict Zero-Malloc Inside Timed Loops)
// ---------------------------------------------------------------------------

static bm_status run_mpsg_cand(BMVsOlapCand *cand, int use_event)
{
    @autoreleasepool {
        @try {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_olap_queue];
            if (mcb == nil) return BM_ERR_METAL;
            if (cand.useExec) {
                [cand.exec encodeToCommandBuffer:mcb
                                     inputsArray:cand.execIn
                                    resultsArray:cand.execOut
                             executionDescriptor:nil];
            } else {
                [cand.graph encodeToCommandBuffer:mcb
                                            feeds:cand.feeds
                                 targetOperations:nil
                                resultsDictionary:cand.results
                              executionDescriptor:cand.execDesc];
            }
            return olap_wait_cb(mcb, use_event);
        } @catch (NSException *ex) {
            (void)ex;
            return BM_ERR_METAL;
        }
    }
}

static bm_status run_cand_once(olap_vs_state *st, BMVsOlapCand *cand,
                               int use_event)
{
    switch (cand.kind) {
    case OLAP_CAND_FLT_GCD:
        base_filter_gcd(st);
        return BM_OK;
    case OLAP_CAND_FLT_VDSP_GCD:
        base_filter_vdsp_gcd(st);
        return BM_OK;
    case OLAP_CAND_FLT_MPSG_CS: {
        bm_status rc = run_mpsg_cand(cand, use_event);
        if (rc == BM_OK) {
            st->b_fcount = (uint32_t)(*(const int32_t *)st->b_fcnt.contents);
        }
        return rc;
    }
    case OLAP_CAND_FLT_MPSG_NZ:
        return run_mpsg_cand(cand, use_event);
    case OLAP_CAND_GRP_GCD_PRIV:
        base_group_gcd_priv(st);
        return BM_OK;
    case OLAP_CAND_GRP_GCD_PART:
        base_group_gcd_part(st);
        return BM_OK;
    case OLAP_CAND_GRP_MPSG:
        return run_mpsg_cand(cand, use_event);
    case OLAP_CAND_JOIN_GCD_FLAT:
        base_join_gcd_flat(st);
        return BM_OK;
    case OLAP_CAND_JOIN_GCD_PART:
        base_join_gcd_part(st);
        return BM_OK;
    case OLAP_CAND_JOIN_MPSG: {
        bm_status rc = run_mpsg_cand(cand, use_event);
        if (rc == BM_OK) {
            st->b_jcount = (uint64_t)(*(const int32_t *)st->b_jcnt.contents);
        }
        return rc;
    }
    case OLAP_CAND_FAGG_VDSP_1T:
        base_fagg_vdsp_1t(st);
        return BM_OK;
    case OLAP_CAND_FAGG_VDSP_GCD:
        base_fagg_vdsp_gcd(st);
        return BM_OK;
    case OLAP_CAND_FAGG_GCD:
        base_fagg_gcd(st);
        return BM_OK;
    case OLAP_CAND_FAGG_MPSG: {
        bm_status rc = run_mpsg_cand(cand, use_event);
        if (rc == BM_OK) {
            st->b_fares.count =
                (uint64_t)(*(const int32_t *)st->b_fa_cnt.contents);
            st->b_fares.sum_f64 =
                (double)(*(const float *)st->b_fa_sum.contents);
            st->b_fares.min_f32 = *(const float *)st->b_fa_min.contents;
            st->b_fares.max_f32 = *(const float *)st->b_fa_max.contents;
        }
        return rc;
    }
    }
    return BM_ERR_UNSUPPORTED;
}

static bm_status run_ours_once(olap_vs_state *st)
{
    switch (st->which) {
    case OLAP_VS_GPU_FILTER_F32:
        return bm_gpu_olap_filter_f32(
            st->eng, &st->fdesc, (__bridge void *)st->o_fcol, NULL, NULL,
            (__bridge void *)st->o_foi, NULL, &st->o_finfo, NULL);
    case OLAP_VS_GPU_GROUP_AGG_F32:
    case OLAP_VS_HETERO_GROUP_AGG_F32:
        return bm_gpu_olap_group_agg(
            st->eng, &st->gdesc, (__bridge void *)st->o_gk,
            (__bridge void *)st->o_gv, NULL, (__bridge void *)st->o_goc,
            (__bridge void *)st->o_gos, (__bridge void *)st->o_gomn,
            (__bridge void *)st->o_gomx, NULL, NULL);
    case OLAP_VS_GPU_HASH_JOIN_U32:
    case OLAP_VS_HETERO_HASH_JOIN_U32:
        return bm_gpu_olap_hash_join(
            st->eng, &st->jdesc, (__bridge void *)st->o_jR,
            (__bridge void *)st->o_jS, (__bridge void *)st->o_job,
            (__bridge void *)st->o_jop, &st->o_jcount, NULL);
    case OLAP_VS_HETERO_FILTER_AGG_F32:
        return bm_gpu_olap_filter_agg(
            st->eng, &st->fadesc, (__bridge void *)st->o_faa,
            (__bridge void *)st->o_fab, (__bridge void *)st->o_fav,
            &st->o_fares, NULL);
    }
    return BM_ERR_UNSUPPORTED;
}

static bm_status trial_cand(olap_vs_state *st, BMVsOlapCand *cand,
                            int use_event, double first_ns, double *wall_out)
{
    if (first_ns > 5e8) {
        *wall_out = first_ns;
        return BM_OK;
    }
    int reps = (first_ns > 5e7) ? 3 : OLAP_VS_TRIAL_SAMPLES;
    if (first_ns < (double)OLAP_VS_TRIAL_WARM_NS) {
        uint64_t tw = bm_cpu_now_ns();
        do {
            bm_status rc = run_cand_once(st, cand, use_event);
            if (rc != BM_OK) return rc;
        } while (bm_cpu_now_ns() - tw < OLAP_VS_TRIAL_WARM_NS);
    }
    double samples[OLAP_VS_TRIAL_SAMPLES];
    for (int i = 0; i < reps; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) return rc;
        samples[i] = (double)(t1 - t0);
    }
    *wall_out = olap_median(samples, reps);
    return BM_OK;
}

static bm_status olap_vs_sample(void *vstate, int side, uint32_t calls,
                                uint64_t *ns_out)
{
    olap_vs_state *st = (olap_vs_state *)vstate;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_OURS)
                           ? run_ours_once(st)
                           : run_cand_once(st, st->winner, st->winner.useEvent);
        if (rc != BM_OK) return rc;
    }
    *ns_out = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void olap_vs_release(void *vstate)
{
    if (vstate == NULL) return;
    olap_vs_state *st = (olap_vs_state *)vstate;
    @autoreleasepool {
        if (st->eng != NULL) {
            bm_gpu_olap_free(st->eng);
            st->eng = NULL;
        }
        st->o_fcol = nil; st->o_foi = nil;
        st->b_fcol = nil; st->b_foi = nil; st->b_fcnt = nil;
        free(st->vdsp_tile);

        st->o_gk = nil; st->o_gv = nil; st->o_goc = nil;
        st->o_gos = nil; st->o_gomn = nil; st->o_gomx = nil;
        st->b_gk = nil; st->b_gv = nil; st->b_goc = nil;
        st->b_gos = nil; st->b_gomn = nil; st->b_gomx = nil;
        st->b_goc_i32 = nil; st->b_gos_f32 = nil;
        free(st->gcd_gcnt); free(st->gcd_gsum);
        free(st->gcd_gmin); free(st->gcd_gmax);
        free(st->gcd_gpk); free(st->gcd_gpv);

        st->o_jR = nil; st->o_jS = nil; st->o_job = nil; st->o_jop = nil;
        st->b_jR = nil; st->b_jS = nil; st->b_job = nil; st->b_jop = nil;
        st->b_jcnt = nil;
        free(st->j_ht); free(st->j_tmp_m);
        free(st->j_rkv); free(st->j_skv);

        st->o_faa = nil; st->o_fab = nil; st->o_fav = nil;
        st->b_faa = nil; st->b_fab = nil; st->b_fav = nil;
        st->b_fa_cnt = nil; st->b_fa_sum = nil;
        st->b_fa_min = nil; st->b_fa_max = nil;

        st->winner = nil;
    }
    free(st);
}

// ---------------------------------------------------------------------------
// 100%-Row Verification Across All 6 Cases (+ --corrupt ours|base)
// ---------------------------------------------------------------------------

typedef struct olap_ref_bundle {
    uint32_t *flt_idx;
    uint32_t flt_cnt;
    uint64_t *grp_cnt;
    double *grp_sum;
    float *grp_min;
    float *grp_max;
    uint64_t join_cnt;
    uint8_t *join_seen;
    bm_olap_agg_result fagg_res;
} olap_ref_bundle;

static void verify_olap_side(olap_vs_state *st, olap_ref_bundle *ref, int side,
                             BMVsOlapCand *cand, int corrupt, int *pass_out,
                             char *msg, size_t msg_sz)
{
    if (st->which == OLAP_VS_GPU_FILTER_F32) {
        uint32_t got_cnt;
        uint32_t *got_idx;
        if (side == VS_OURS) {
            got_cnt = st->o_finfo.count;
            got_idx = (uint32_t *)st->o_foi.contents;
        } else {
            got_cnt = (cand != nil && cand.kind == OLAP_CAND_FLT_MPSG_NZ)
                          ? ref->flt_cnt
                          : st->b_fcount;
            got_idx = (uint32_t *)st->b_foi.contents;
        }
        if (corrupt) {
            if (got_cnt > 0u) got_idx[0] ^= 1u;
            else got_cnt = 1u;
        }
        int ok = (got_cnt == ref->flt_cnt);
        uint32_t bad = 0u;
        if (ok && got_cnt > 0u) {
            if (memcmp(got_idx, ref->flt_idx, (size_t)got_cnt * sizeof(uint32_t)) != 0) {
                ok = 0;
                bad = 1u;
            }
        }
        *pass_out = ok;
        snprintf(msg, msg_sz, "count=%u/%u mismatch=%u (exact 100%%)", got_cnt,
                 ref->flt_cnt, bad);
        return;
    }

    if (st->which == OLAP_VS_GPU_GROUP_AGG_F32 ||
        st->which == OLAP_VS_HETERO_GROUP_AGG_F32) {
        const uint32_t G = st->d1;
        int is_mpsg =
            (side == VS_BASE && cand != nil && cand.kind == OLAP_CAND_GRP_MPSG);
        if (corrupt) {
            if (side == VS_OURS) {
                ((double *)st->o_gos.contents)[0] = NAN;
            } else if (is_mpsg) {
                ((float *)st->b_gos_f32.contents)[0] = NAN;
            } else {
                ((double *)st->b_gos.contents)[0] = NAN;
            }
        }
        const uint64_t *gc64 = (side == VS_OURS)
                                   ? (const uint64_t *)st->o_goc.contents
                                   : (const uint64_t *)st->b_goc.contents;
        const int32_t *gc32 = (const int32_t *)st->b_goc_i32.contents;
        const double *gs64 = (side == VS_OURS)
                                 ? (const double *)st->o_gos.contents
                                 : (const double *)st->b_gos.contents;
        const float *gs32 = (const float *)st->b_gos_f32.contents;
        const float *gmn = (side == VS_OURS)
                               ? (const float *)st->o_gomn.contents
                               : (const float *)st->b_gomn.contents;
        const float *gmx = (side == VS_OURS)
                               ? (const float *)st->o_gomx.contents
                               : (const float *)st->b_gomx.contents;
        int bad_cnt = 0, bad_mm = 0, any_nan = 0;
        double max_rel = 0.0;
        for (uint32_t g = 0u; g < G; g++) {
            uint64_t c = is_mpsg ? (uint64_t)gc32[g] : gc64[g];
            double s = is_mpsg ? (double)gs32[g] : gs64[g];
            if (c != ref->grp_cnt[g]) bad_cnt++;
            if (!isfinite(s)) {
                any_nan = 1;
            } else {
                double rel = fabs(s - ref->grp_sum[g]) /
                             (fabs(ref->grp_sum[g]) + 1.0);
                if (rel > max_rel) max_rel = rel;
            }
            if (ref->grp_cnt[g] > 0ull) {
                if (gmn[g] != ref->grp_min[g] || gmx[g] != ref->grp_max[g]) {
                    bad_mm++;
                }
            }
        }
        int ok = (!any_nan && bad_cnt == 0 && bad_mm == 0 && max_rel <= 1e-3);
        *pass_out = ok;
        if (any_nan) {
            snprintf(msg, msg_sz, "non-finite sum (bound=rel<=1e-3)");
        } else {
            snprintf(msg, msg_sz,
                     "max_rel=%.2e bad_cnt=%d bad_mm=%d (bound=rel<=1e-3)",
                     max_rel, bad_cnt, bad_mm);
        }
        return;
    }

    if (st->which == OLAP_VS_GPU_HASH_JOIN_U32 ||
        st->which == OLAP_VS_HETERO_HASH_JOIN_U32) {
        const uint32_t nr = st->d0, ns = st->d1;
        const uint32_t *R = (side == VS_OURS)
                                ? (const uint32_t *)st->o_jR.contents
                                : (const uint32_t *)st->b_jR.contents;
        const uint32_t *S = (side == VS_OURS)
                                ? (const uint32_t *)st->o_jS.contents
                                : (const uint32_t *)st->b_jS.contents;
        uint32_t *ob = (side == VS_OURS) ? (uint32_t *)st->o_job.contents
                                         : (uint32_t *)st->b_job.contents;
        uint32_t *op = (side == VS_OURS) ? (uint32_t *)st->o_jop.contents
                                         : (uint32_t *)st->b_jop.contents;
        uint64_t gcnt = (side == VS_OURS) ? st->o_jcount : st->b_jcount;
        if (corrupt) {
            if (gcnt > 0ull) ob[0] = (ob[0] + 1u) % nr;
            else gcnt = 1ull;
        }
        int ok = (gcnt == ref->join_cnt);
        uint64_t bad = 0ull;
        if (ok && gcnt > 0ull) {
            // Exact PK-FK multiset proof: all gcnt pairs satisfy R[b]==S[p]
            // AND all gcnt probe indices p in [0, ns) are strictly distinct!
            memset(ref->join_seen, 0, ns);
            uint8_t *seen = ref->join_seen;
            for (uint64_t i = 0ull; i < gcnt; i++) {
                uint32_t b = ob[i], p = op[i];
                if (b >= nr || p >= ns || R[b] != S[p] || seen[p] != 0u) {
                    bad++;
                    break;
                }
                seen[p] = 1u;
            }
            if (bad != 0ull) ok = 0;
        }
        *pass_out = ok;
        snprintf(msg, msg_sz, "pairs=%llu/%llu bad=%llu (exact 100%% PK-FK)",
                 (unsigned long long)gcnt, (unsigned long long)ref->join_cnt,
                 (unsigned long long)bad);
        return;
    }

    if (st->which == OLAP_VS_HETERO_FILTER_AGG_F32) {
        bm_olap_agg_result r =
            (side == VS_OURS) ? st->o_fares : st->b_fares;
        if (corrupt) {
            r.count += 1ull;
            r.sum_f64 = NAN;
        }
        double rel = fabs(r.sum_f64 - ref->fagg_res.sum_f64) /
                     (fabs(ref->fagg_res.sum_f64) + 1.0);
        int ok = (r.count == ref->fagg_res.count && isfinite(r.sum_f64) &&
                  rel <= 1e-3 &&
                  (ref->fagg_res.count == 0ull ||
                   (r.min_f32 == ref->fagg_res.min_f32 &&
                    r.max_f32 == ref->fagg_res.max_f32)));
        *pass_out = ok;
        if (!isfinite(r.sum_f64)) {
            snprintf(msg, msg_sz, "non-finite sum (bound=rel<=1e-3)");
        } else {
            snprintf(msg, msg_sz, "cnt=%llu/%llu rel=%.2e (bound=rel<=1e-3)",
                     (unsigned long long)r.count,
                     (unsigned long long)ref->fagg_res.count, rel);
        }
    }
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_olap_prepare
// ---------------------------------------------------------------------------

bm_status vs_olap_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    olap_vs_case which;
    int is_hetero = 0;
    if (strcmp(request->name, "gpu.olap.filter.f32") == 0) {
        which = OLAP_VS_GPU_FILTER_F32;
    } else if (strcmp(request->name, "gpu.olap.group_agg.f32") == 0) {
        which = OLAP_VS_GPU_GROUP_AGG_F32;
    } else if (strcmp(request->name, "olap.hetero.group_agg.f32") == 0) {
        which = OLAP_VS_HETERO_GROUP_AGG_F32;
        is_hetero = 1;
    } else if (strcmp(request->name, "gpu.olap.hash_join.u32") == 0) {
        which = OLAP_VS_GPU_HASH_JOIN_U32;
    } else if (strcmp(request->name, "olap.hetero.hash_join.u32") == 0) {
        which = OLAP_VS_HETERO_HASH_JOIN_U32;
        is_hetero = 1;
    } else if (strcmp(request->name, "olap.hetero.filter_agg.f32") == 0) {
        which = OLAP_VS_HETERO_FILTER_AGG_F32;
        is_hetero = 1;
    } else {
        snprintf(message, message_size, "unknown olap case: %s", request->name);
        return BM_ERR_ARG;
    }

    bm_status rc = open_olap_metal(message, message_size);
    if (rc != BM_OK) return rc;

    olap_vs_state *st = (olap_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) return BM_ERR_MEMORY;
    st->which = which;
    st->is_hetero = is_hetero;

    olap_ref_bundle ref = {0};
    double ideal_bytes = 0.0, ideal_flops = 0.0;

    @autoreleasepool {
        NSMutableArray<BMVsOlapCand *> *cands = [NSMutableArray new];

        if (which == OLAP_VS_GPU_FILTER_F32) {
            if (request->dim_count != 1) {
                snprintf(message, message_size, "%s expects N (1 dim)",
                         request->name);
                olap_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t N = (uint32_t)request->dims[0];
            st->d0 = N;
            st->fdesc = (bm_olap_filter_f32_desc){
                .n = N, .cmp = BM_OLAP_CMP_BETWEEN, .lo = -250.0f, .hi = 250.0f};
            st->o_fcol = olap_new_shared((size_t)N * sizeof(float));
            st->o_foi = olap_new_shared((size_t)N * sizeof(uint32_t));
            st->b_fcol = olap_new_shared((size_t)N * sizeof(float));
            st->b_foi = olap_new_shared((size_t)N * sizeof(uint32_t));
            st->b_fcnt = olap_new_shared(16u);
            st->vdsp_tile = (float *)malloc(
                (size_t)OLAP_VS_CPU_PARTS * OLAP_VS_VDSP_TILE * sizeof(float));
            ref.flt_idx = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
            if (!st->o_fcol || !st->o_foi || !st->b_fcol || !st->b_foi ||
                !st->b_fcnt || !st->vdsp_tile || !ref.flt_idx) {
                free(ref.flt_idx);
                olap_vs_release(st);
                return BM_ERR_MEMORY;
            }
            fill_filter_f32(N, (float *)st->o_fcol.contents);
            memcpy(st->b_fcol.contents, st->o_fcol.contents, st->o_fcol.length);

            bm_olap_filter_info rinfo = {0};
            bm_cpu_olap_filter_f32(&st->fdesc,
                                   (const float *)st->o_fcol.contents, NULL,
                                   NULL, ref.flt_idx, NULL, &rinfo, 0u);
            ref.flt_cnt = rinfo.count;

            rc = bm_gpu_olap_create(
                (__bridge void *)g_olap_dev, (__bridge void *)g_olap_queue,
                BM_OLAP_GPU, &st->eng, message, message_size);
            if (rc != BM_OK) {
                free(ref.flt_idx);
                olap_vs_release(st);
                return rc;
            }

            BMVsOlapCand *cg = [BMVsOlapCand new];
            cg.name = @"gcd.10c";
            cg.kind = OLAP_CAND_FLT_GCD;
            cg.isCpu = 1;
            [cands addObject:cg];

            BMVsOlapCand *cv = [BMVsOlapCand new];
            cv.name = @"vdsp.gcd";
            cv.kind = OLAP_CAND_FLT_VDSP_GCD;
            cv.isCpu = 1;
            [cands addObject:cv];

            build_filter_mpsg_cands(st, ref.flt_cnt, cands);

            ideal_bytes = ((double)N + (double)ref.flt_cnt) * 4.0;
            ideal_flops = 2.0 * (double)N;

        } else if (which == OLAP_VS_GPU_GROUP_AGG_F32 ||
                   which == OLAP_VS_HETERO_GROUP_AGG_F32) {
            if (request->dim_count != 2) {
                snprintf(message, message_size, "%s expects NxG (2 dims)",
                         request->name);
                olap_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t G = (uint32_t)request->dims[1];
            st->d0 = N;
            st->d1 = G;
            st->gdesc = (bm_olap_group_desc){
                .n = N,
                .num_groups = G,
                .mode = BM_OLAP_GROUP_DENSE,
                .val_dtype = BM_OLAP_F32};

            st->o_gk = olap_new_shared((size_t)N * 4u);
            st->o_gv = olap_new_shared((size_t)N * 4u);
            st->o_goc = olap_new_shared((size_t)G * 8u);
            st->o_gos = olap_new_shared((size_t)G * 8u);
            st->o_gomn = olap_new_shared((size_t)G * 4u);
            st->o_gomx = olap_new_shared((size_t)G * 4u);

            st->b_gk = olap_new_shared((size_t)N * 4u);
            st->b_gv = olap_new_shared((size_t)N * 4u);
            st->b_goc = olap_new_shared((size_t)G * 8u);
            st->b_gos = olap_new_shared((size_t)G * 8u);
            st->b_gomn = olap_new_shared((size_t)G * 4u);
            st->b_gomx = olap_new_shared((size_t)G * 4u);
            st->b_goc_i32 = olap_new_shared((size_t)G * 4u);
            st->b_gos_f32 = olap_new_shared((size_t)G * 4u);

            st->gcd_gcnt = (uint64_t *)malloc(
                (size_t)OLAP_VS_CPU_PARTS * G * sizeof(uint64_t));
            st->gcd_gsum = (double *)malloc(
                (size_t)OLAP_VS_CPU_PARTS * G * sizeof(double));
            st->gcd_gmin = (float *)malloc(
                (size_t)OLAP_VS_CPU_PARTS * G * sizeof(float));
            st->gcd_gmax = (float *)malloc(
                (size_t)OLAP_VS_CPU_PARTS * G * sizeof(float));
            if (G >= 1024u) {
                st->gcd_gpk = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
                st->gcd_gpv = (float *)malloc((size_t)N * sizeof(float));
            }
            ref.grp_cnt = (uint64_t *)malloc((size_t)G * sizeof(uint64_t));
            ref.grp_sum = (double *)malloc((size_t)G * sizeof(double));
            ref.grp_min = (float *)malloc((size_t)G * sizeof(float));
            ref.grp_max = (float *)malloc((size_t)G * sizeof(float));
            if (!st->o_gk || !st->o_gv || !st->o_goc || !st->o_gos ||
                !st->o_gomn || !st->o_gomx || !st->b_gk || !st->b_gv ||
                !st->b_goc || !st->b_gos || !st->b_gomn || !st->b_gomx ||
                !st->b_goc_i32 || !st->b_gos_f32 || !st->gcd_gcnt ||
                !st->gcd_gsum || !st->gcd_gmin || !st->gcd_gmax ||
                !ref.grp_cnt || !ref.grp_sum || !ref.grp_min || !ref.grp_max) {
                free(ref.grp_cnt); free(ref.grp_sum);
                free(ref.grp_min); free(ref.grp_max);
                olap_vs_release(st);
                return BM_ERR_MEMORY;
            }

            fill_group_agg_f32(N, G, (uint32_t *)st->o_gk.contents,
                               (float *)st->o_gv.contents);
            memcpy(st->b_gk.contents, st->o_gk.contents, st->o_gk.length);
            memcpy(st->b_gv.contents, st->o_gv.contents, st->o_gv.length);

            bm_cpu_olap_group_agg(&st->gdesc,
                                  (const uint32_t *)st->o_gk.contents,
                                  st->o_gv.contents, NULL, ref.grp_cnt,
                                  ref.grp_sum, ref.grp_min, ref.grp_max, NULL,
                                  0u);

            rc = bm_gpu_olap_create(
                (__bridge void *)g_olap_dev, (__bridge void *)g_olap_queue,
                is_hetero ? BM_OLAP_HETERO : BM_OLAP_GPU, &st->eng, message,
                message_size);
            if (rc != BM_OK) {
                free(ref.grp_cnt); free(ref.grp_sum);
                free(ref.grp_min); free(ref.grp_max);
                olap_vs_release(st);
                return rc;
            }

            BMVsOlapCand *c1 = [BMVsOlapCand new];
            c1.name = @"gcd.priv";
            c1.kind = OLAP_CAND_GRP_GCD_PRIV;
            c1.isCpu = 1;
            [cands addObject:c1];

            if (st->gcd_gpk != NULL && st->gcd_gpv != NULL) {
                BMVsOlapCand *c2 = [BMVsOlapCand new];
                c2.name = @"gcd.part";
                c2.kind = OLAP_CAND_GRP_GCD_PART;
                c2.isCpu = 1;
                [cands addObject:c2];
            }

            build_group_mpsg_cands(st, cands);

            ideal_bytes = 8.0 * (double)N + 24.0 * (double)G;
            ideal_flops = 3.0 * (double)N;

        } else if (which == OLAP_VS_GPU_HASH_JOIN_U32 ||
                   which == OLAP_VS_HETERO_HASH_JOIN_U32) {
            if (request->dim_count != 2) {
                snprintf(message, message_size, "%s expects NrxNs (2 dims)",
                         request->name);
                olap_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t nr = (uint32_t)request->dims[0];
            uint32_t ns = (uint32_t)request->dims[1];
            st->d0 = nr;
            st->d1 = ns;
            st->jdesc = (bm_olap_join_desc){.n_build = nr,
                                            .n_probe = ns,
                                            .out_cap = ns,
                                            .kind = BM_OLAP_JOIN_INNER};

            st->o_jR = olap_new_shared((size_t)nr * 4u);
            st->o_jS = olap_new_shared((size_t)ns * 4u);
            st->o_job = olap_new_shared((size_t)ns * 4u);
            st->o_jop = olap_new_shared((size_t)ns * 4u);

            st->b_jR = olap_new_shared((size_t)nr * 4u);
            st->b_jS = olap_new_shared((size_t)ns * 4u);
            st->b_job = olap_new_shared((size_t)ns * 4u);
            st->b_jop = olap_new_shared((size_t)ns * 4u);
            st->b_jcnt = olap_new_shared(16u);

            st->j_flat_cap = olap_next_pow2(nr < 32u ? 64u : nr * 2u);
            st->j_part_slots =
                olap_next_pow2(nr) * 4u + OLAP_VS_JOIN_PARTS * 32u;
            uint32_t ht_slots = st->j_part_slots > st->j_flat_cap
                                    ? st->j_part_slots
                                    : st->j_flat_cap;
            st->j_ht = (uint32_t *)malloc((size_t)ht_slots * 2u * sizeof(uint32_t));
            st->j_tmp_m = (uint32_t *)malloc((size_t)ns * sizeof(uint32_t));
            st->j_rkv = (uint32_t *)malloc((size_t)nr * 2u * sizeof(uint32_t));
            st->j_skv = (uint32_t *)malloc((size_t)ns * 2u * sizeof(uint32_t));
            ref.join_seen = (uint8_t *)malloc((size_t)ns);
            if (!st->o_jR || !st->o_jS || !st->o_job || !st->o_jop ||
                !st->b_jR || !st->b_jS || !st->b_job || !st->b_jop ||
                !st->b_jcnt || !st->j_ht || !st->j_tmp_m || !st->j_rkv ||
                !st->j_skv || !ref.join_seen) {
                free(ref.join_seen);
                olap_vs_release(st);
                return BM_ERR_MEMORY;
            }

            fill_hash_join_u32(nr, ns, (uint32_t *)st->o_jR.contents,
                               (uint32_t *)st->o_jS.contents);
            memcpy(st->b_jR.contents, st->o_jR.contents, st->o_jR.length);
            memcpy(st->b_jS.contents, st->o_jS.contents, st->o_jS.length);

            // Exact reference count via direct bitmap over [0, 2*nr).
            {
                uint32_t M = nr * 2u;
                uint8_t *in_r = (uint8_t *)calloc(M, 1u);
                if (in_r == NULL) {
                    free(ref.join_seen);
                    olap_vs_release(st);
                    return BM_ERR_MEMORY;
                }
                const uint32_t *Rp = (const uint32_t *)st->o_jR.contents;
                const uint32_t *Sp = (const uint32_t *)st->o_jS.contents;
                for (uint32_t i = 0u; i < nr; i++) in_r[Rp[i]] = 1u;
                uint64_t rc_tot = 0ull;
                for (uint32_t i = 0u; i < ns; i++) rc_tot += in_r[Sp[i]];
                ref.join_cnt = rc_tot;
                free(in_r);
            }

            rc = bm_gpu_olap_create(
                (__bridge void *)g_olap_dev, (__bridge void *)g_olap_queue,
                is_hetero ? BM_OLAP_HETERO : BM_OLAP_GPU, &st->eng, message,
                message_size);
            if (rc != BM_OK) {
                free(ref.join_seen);
                olap_vs_release(st);
                return rc;
            }

            BMVsOlapCand *c1 = [BMVsOlapCand new];
            c1.name = @"gcd.flat";
            c1.kind = OLAP_CAND_JOIN_GCD_FLAT;
            c1.isCpu = 1;
            [cands addObject:c1];

            BMVsOlapCand *c2 = [BMVsOlapCand new];
            c2.name = @"gcd.part";
            c2.kind = OLAP_CAND_JOIN_GCD_PART;
            c2.isCpu = 1;
            [cands addObject:c2];

            if (nr * 2u <= 33554432u) {
                build_join_mpsg_cands(st, cands);
            }

            ideal_bytes =
                ((double)nr + (double)ns + 2.0 * (double)ref.join_cnt) * 4.0;
            ideal_flops = 4.0 * ((double)nr + (double)ns);

        } else if (which == OLAP_VS_HETERO_FILTER_AGG_F32) {
            if (request->dim_count != 1) {
                snprintf(message, message_size, "%s expects N (1 dim)",
                         request->name);
                olap_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t N = (uint32_t)request->dims[0];
            st->d0 = N;
            st->fadesc = (bm_olap_filter_agg_desc){
                .n = N,
                .pred_dtype = BM_OLAP_F32,
                .val_dtype = BM_OLAP_F32,
                .cmp_a = BM_OLAP_CMP_BETWEEN,
                .lo_a_f32 = -250.0f,
                .hi_a_f32 = 250.0f,
                .has_col_b = 1u,
                .cmp_b = BM_OLAP_CMP_GE,
                .lo_b_f32 = 0.0f};

            st->o_faa = olap_new_shared((size_t)N * 4u);
            st->o_fab = olap_new_shared((size_t)N * 4u);
            st->o_fav = olap_new_shared((size_t)N * 4u);
            st->b_faa = olap_new_shared((size_t)N * 4u);
            st->b_fab = olap_new_shared((size_t)N * 4u);
            st->b_fav = olap_new_shared((size_t)N * 4u);
            st->b_fa_cnt = olap_new_shared(16u);
            st->b_fa_sum = olap_new_shared(16u);
            st->b_fa_min = olap_new_shared(16u);
            st->b_fa_max = olap_new_shared(16u);
            st->vdsp_tile = (float *)malloc(
                (size_t)OLAP_VS_CPU_PARTS * OLAP_VS_VDSP_TILE * sizeof(float));
            if (!st->o_faa || !st->o_fab || !st->o_fav || !st->b_faa ||
                !st->b_fab || !st->b_fav || !st->b_fa_cnt || !st->b_fa_sum ||
                !st->b_fa_min || !st->b_fa_max || !st->vdsp_tile) {
                olap_vs_release(st);
                return BM_ERR_MEMORY;
            }

            fill_filter_agg_f32(N, (float *)st->o_faa.contents,
                                (float *)st->o_fab.contents,
                                (float *)st->o_fav.contents);
            memcpy(st->b_faa.contents, st->o_faa.contents, st->o_faa.length);
            memcpy(st->b_fab.contents, st->o_fab.contents, st->o_fab.length);
            memcpy(st->b_fav.contents, st->o_fav.contents, st->o_fav.length);

            bm_cpu_olap_filter_agg(&st->fadesc, st->o_faa.contents,
                                   st->o_fab.contents, st->o_fav.contents,
                                   &ref.fagg_res, 0u);

            rc = bm_gpu_olap_create(
                (__bridge void *)g_olap_dev, (__bridge void *)g_olap_queue,
                BM_OLAP_HETERO, &st->eng, message, message_size);
            if (rc != BM_OK) {
                olap_vs_release(st);
                return rc;
            }

            BMVsOlapCand *c1 = [BMVsOlapCand new];
            c1.name = @"gcd.10c";
            c1.kind = OLAP_CAND_FAGG_GCD;
            c1.isCpu = 1;
            [cands addObject:c1];

            BMVsOlapCand *c2 = [BMVsOlapCand new];
            c2.name = @"vdsp.gcd";
            c2.kind = OLAP_CAND_FAGG_VDSP_GCD;
            c2.isCpu = 1;
            [cands addObject:c2];

            BMVsOlapCand *c3 = [BMVsOlapCand new];
            c3.name = @"vdsp.1t";
            c3.kind = OLAP_CAND_FAGG_VDSP_1T;
            c3.isCpu = 1;
            [cands addObject:c3];

            build_fagg_mpsg_cands(st, cands);

            ideal_bytes = 12.0 * (double)N;
            ideal_flops = 3.0 * (double)N + 3.0 * (double)ref.fagg_res.count;
        }

        // Warm HETERO calibration tracker (7 calls) strictly outside timing!
        if (is_hetero) {
            for (int w = 0; w < 7; w++) {
                bm_status wr = run_ours_once(st);
                if (wr != BM_OK) {
                    snprintf(message, message_size,
                             "%s: hetero warmup failed: %s", request->name,
                             bm_status_str(wr));
                    free(ref.flt_idx); free(ref.grp_cnt); free(ref.grp_sum);
                    free(ref.grp_min); free(ref.grp_max); free(ref.join_seen);
                    olap_vs_release(st);
                    return wr;
                }
            }
        }

        // Race all verified candidates with shown_4g tie-breaking
        BMVsOlapCand *winner = nil;
        NSString *chosen_name = nil;
        double best_shown = INFINITY, best_wall = INFINITY;
        int chosen_idx = -1;
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32] = {0};
        double trial_shown[32] = {0};
        int trial_cnt = 0;

        for (BMVsOlapCand *cand in cands) {
            uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_cand_once(st, cand, 0);
            double first_ns = (double)(bm_cpu_now_ns() - t0);
            if (s != BM_OK) continue;

            int pass = 0;
            char chk[160] = {0};
            verify_olap_side(st, &ref, VS_BASE, cand, 0, &pass, chk, sizeof chk);
            if (!pass) continue;

            double wns = 0.0;
            s = trial_cand(st, cand, 0, first_ns, &wns);
            if (s != BM_OK) continue;

            verify_olap_side(st, &ref, VS_BASE, cand, 0, &pass, chk, sizeof chk);
            if (!pass) continue;

            double sh = olap_shown_4g(wns);
            int idx = trial_cnt;
            if (trial_cnt < 31) {
                [trial_names addObject:cand.name];
                trial_walls[trial_cnt] = wns;
                trial_shown[trial_cnt] = sh;
                trial_cnt++;
            } else {
                idx = -1;
            }
            if (sh < best_shown || (sh == best_shown && wns < best_wall)) {
                best_shown = sh;
                best_wall = wns;
                winner = cand;
                chosen_name = cand.name;
                chosen_idx = idx;
            }
        }

        if (winner == nil) {
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification",
                     request->name);
            free(ref.flt_idx); free(ref.grp_cnt); free(ref.grp_sum);
            free(ref.grp_min); free(ref.grp_max); free(ref.join_seen);
            olap_vs_release(st);
            return BM_ERR_METAL;
        }

        // Symmetric MTLSharedEvent (.ev) spin-wait trial on winning GPU baseline
        if (!winner.isCpu) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, best_wall, &ev_wall) == BM_OK) {
                int ev_pass = 0;
                char ev_chk[160] = {0};
                verify_olap_side(st, &ref, VS_BASE, winner, 0, &ev_pass, ev_chk,
                                 sizeof ev_chk);
                if (ev_pass) {
                    NSString *ev_nm =
                        [NSString stringWithFormat:@"%@.ev", winner.name];
                    double ev_sh = olap_shown_4g(ev_wall);
                    int ev_idx = trial_cnt;
                    if (trial_cnt < 32) {
                        [trial_names addObject:ev_nm];
                        trial_walls[trial_cnt] = ev_wall;
                        trial_shown[trial_cnt] = ev_sh;
                        trial_cnt++;
                    } else {
                        ev_idx = -1;
                    }
                    if (ev_sh < best_shown ||
                        (ev_sh == best_shown && ev_wall < best_wall)) {
                        winner.useEvent = 1;
                        chosen_name = ev_nm;
                        chosen_idx = ev_idx;
                        best_shown = ev_sh;
                        best_wall = ev_wall;
                    }
                }
            }
        }
        st->winner = winner;

        // Clean final verified execution on BOTH sides (+ --corrupt check!)
        rc = run_ours_once(st);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent);
        }
        if (rc != BM_OK) {
            snprintf(message, message_size, "%s: final check run failed: %s",
                     request->name, bm_status_str(rc));
            free(ref.flt_idx); free(ref.grp_cnt); free(ref.grp_sum);
            free(ref.grp_min); free(ref.grp_max); free(ref.join_seen);
            olap_vs_release(st);
            return rc;
        }

        verify_olap_side(st, &ref, VS_OURS, nil, request->corrupt == VS_OURS,
                         &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                         sizeof pair->check[VS_OURS]);
        verify_olap_side(st, &ref, VS_BASE, st->winner,
                         request->corrupt == VS_BASE,
                         &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                         sizeof pair->check[VS_BASE]);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);

        // Format trials string (< 192 bytes) with winner first, then sorted
        pair->trials[0] = '\0';
        int order[32];
        uint8_t used[32] = {0};
        int ord_cnt = 0;
        if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
            order[ord_cnt++] = chosen_idx;
            used[chosen_idx] = 1u;
        }
        int rem[32], rem_cnt = 0;
        for (int i = 0; i < trial_cnt; i++) {
            if (!used[i]) rem[rem_cnt++] = i;
        }
        for (int a = 0; a < rem_cnt; a++) {
            for (int b = a + 1; b < rem_cnt; b++) {
                int ia = rem[a], ib = rem[b];
                if (trial_shown[ib] < trial_shown[ia] ||
                    (trial_shown[ib] == trial_shown[ia] &&
                     trial_walls[ib] < trial_walls[ia])) {
                    rem[a] = ib;
                    rem[b] = ia;
                }
            }
        }
        for (int k = 0; k < rem_cnt; k++) order[ord_cnt++] = rem[k];
        size_t pos = 0u;
        for (int k = 0; k < ord_cnt; k++) {
            int idx = order[k];
            char entry[96];
            int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                pos == 0u ? "" : " ",
                                trial_names[(NSUInteger)idx].UTF8String,
                                trial_walls[idx]);
            if (elen <= 0 || (size_t)elen >= sizeof entry) continue;
            if (pos + (size_t)elen < sizeof pair->trials) {
                memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                pos += (size_t)elen;
            }
        }

        pair->state = st;
        pair->sample = olap_vs_sample;
        pair->release = olap_vs_release;
    }

    free(ref.flt_idx);
    free(ref.grp_cnt);
    free(ref.grp_sum);
    free(ref.grp_min);
    free(ref.grp_max);
    free(ref.join_seen);
    return BM_OK;
}
