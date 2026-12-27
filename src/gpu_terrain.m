// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/terrain.h>
#include <baremetal/timing.h>

#define TER_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_terrain.c
TER_HIDDEN uint32_t bm_terrain_pcores(void);
TER_HIDDEN bm_status bm_terrain_cpu_geodesic_range(
    const float *pts_a, const float *pts_b, float *dist_out, float *fwd_az_out,
    float *back_az_out, const bm_terrain_geodesic_params *params, uint32_t r0,
    uint32_t r1, double *sum_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out);
TER_HIDDEN bm_status bm_terrain_cpu_morph_range(
    const float *dem, float *slope_out, float *aspect_out, float *plan_curv_out,
    float *prof_curv_out, float *mean_curv_out, float *hillshade_out,
    float *tri_out, const bm_terrain_morph_params *params, uint32_t y0,
    uint32_t y1, double *sum_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out);
TER_HIDDEN bm_status bm_terrain_cpu_viewshed_range(
    const float *dem, const float *observers, float *vis_out,
    float *clearance_out, const bm_terrain_viewshed_params *params, uint32_t y0,
    uint32_t y1, uint32_t k0, uint32_t k1, uint32_t *vis_cnt_out,
    double *sum_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
TER_HIDDEN bm_status bm_terrain_validate_pip_cpu(
    const float *points, const float *poly_verts, const uint32_t *ring_offsets,
    const uint32_t *poly_ring_offsets, const bm_terrain_pip_params *params,
    uint32_t p0, uint32_t p1);
TER_HIDDEN bm_status bm_terrain_cpu_pip_range(
    const float *points, const float *poly_verts, const uint32_t *ring_offsets,
    const uint32_t *poly_ring_offsets, int32_t *poly_id_out,
    uint32_t *hit_count_out, uint32_t *bbox_hit_count_out,
    const bm_terrain_pip_params *params, uint32_t p0, uint32_t p1,
    uint32_t *inside_out, uint32_t *hits_out, uint32_t *bbhits_out);

#define TER_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define TER_POOL_KEEP 8u
#define TER_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define TER_TG 256u
#define TER_SUM_BYTES ((size_t)BM_TERRAIN_SUMMARY_WORDS * sizeof(uint32_t))
#define TER_ST_NONFINITE 1u
#define TER_ST_RANGE 2u
#define TER_ST_MEMORY 4u

#define TER_HETERO_CAL_CALLS 4u
#define TER_HETERO_WINDOW 64u
#define TER_HETERO_ALONE_TICK 32u
#define TER_HETERO_MIN_FRAC 0.05
#define TER_HETERO_MAX_FRAC 0.97
#define TER_HETERO_HYSTERESIS 0.02
#define TER_HETERO_RATE_ALPHA 0.50
#define TER_HETERO_SNAP_RATIO 1.25
#define TER_HETERO_OH_CAP_NS 80000ull

#define TER_PI 3.14159265358979323846264338327950288
#define TER_DEG2RAD (TER_PI / 180.0)

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_terrain_mode m)
{
    return m >= BM_TERRAIN_AUTO && m <= BM_TERRAIN_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// 4-byte alignment, bounds, and 32-bit shader-offset wraparound guard.
static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct ter_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} ter_mtl_range;

static inline int mtl_ranges_overlap(ter_mtl_range a, ter_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const ter_mtl_range *outs, size_t n_outs,
                              const ter_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline uint32_t div_up(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & TER_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & TER_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & TER_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline double merge_ssq_rms(float g_sc, float g_ss, double c_sc,
                                   double c_ss, size_t total_n)
{
    if (total_n == 0u) return 0.0;
    double a_sc = (double)g_sc, a_ss = (double)g_ss;
    if (!isfinite(a_sc) || !isfinite(a_ss) || !isfinite(c_sc) || !isfinite(c_ss)) {
        return 0.0;
    }
    if (a_sc == 0.0) return c_sc > 0.0 ? c_sc * sqrt(c_ss / (double)total_n) : 0.0;
    if (c_sc == 0.0) return a_sc * sqrt(a_ss / (double)total_n);
    if (a_sc >= c_sc) {
        double r = c_sc / a_sc;
        return a_sc * sqrt((a_ss + c_ss * (r * r)) / (double)total_n);
    }
    double r = a_sc / c_sc;
    return c_sc * sqrt((c_ss + a_ss * (r * r)) / (double)total_n);
}

// Host/device shared status structure (64 bytes)
typedef struct TerSsq {
    float sc;
    float ss;
} TerSsq;

typedef struct TerStatHost {
    uint32_t status_flags;
    uint32_t iterations;
    uint32_t counts[4];
    uint32_t active_rem;
    uint32_t pad0;
    float total;
    float aux;
    TerSsq ssq;
    float peak;
    float pad1;
    uint32_t pad2[2];
} TerStatHost;

_Static_assert(sizeof(TerSsq) == 8u, "TerSsq size");
_Static_assert(sizeof(TerStatHost) == 64u, "TerStatHost size");

typedef struct TerGeodP {
    uint32_t m, n, r0, r1;
    uint32_t kind, max_iters;
    uint32_t has_fwd, has_back, has_sum, pad0;
    float a, f, b, ep2, n3, omf;
} TerGeodP;

typedef struct TerMorphP {
    uint32_t H, W, y0, y1;
    float cx, cy, zf;
    float sun_e, sun_n, sun_u;
    float m_se[4], m_sn[4], m_su[4], m_az[4];
    uint32_t multidir;
    uint32_t out_mask; // bit0=slope,1=asp,2=plan,3=prof,4=mean,5=shade,6=tri
    uint32_t prim_out;
    uint32_t has_sum;
} TerMorphP;

typedef struct TerFillP {
    uint32_t H, W, ntx, nty;
    float eps;
    uint32_t has_sum;
    uint32_t pad0, pad1;
} TerFillP;

typedef struct TerFlowP {
    uint32_t H, W, ntx, nty;
    float cx, cy, dmax, min_slope;
    uint32_t kind;
    uint32_t has_d8, has_dinf, has_twi, has_sum;
    uint32_t pad0, pad1, pad2;
} TerFlowP;

typedef struct TerViewP {
    uint32_t H, W, K;
    uint32_t y0, y1, k0, k1;
    float cx, cy, tgt_agl, R, ref_k;
    uint32_t use_curv, mode;
    uint32_t has_clr, has_sum;
    uint32_t lh[4], lw[4];
} TerViewP;

typedef struct TerPipP {
    uint32_t n_pts, n_polys, n_rings, n_verts;
    uint32_t p0, p1;
    uint32_t rule, bdy_in;
    uint32_t has_pro, has_hit, has_bb, has_sum;
} TerPipP;

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 1:
// Common helpers, Op 1 Geodesic (48-bit compensated Vincenty + Karney),
// Op 2 Tiled Morphometry
// ---------------------------------------------------------------------------

static NSString *terrain_metal_source_part1(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint TER_ST_NONFINITE = 1u;\n"
        "constant uint TER_ST_RANGE = 2u;\n"
        "constant uint TER_ST_MEMORY = 4u;\n"
        "constant float TER_PI = 3.14159265358979323846f;\n"
        "constant float TER_TWO_PI = 6.28318530717958647692f;\n"
        "constant float TER_HALF_PI = 1.57079632679489661923f;\n"
        "constant float TER_DEG2RAD = 0.01745329251994329577f;\n"
        "constant float TER_RAD2DEG = 57.2957795130823208768f;\n"
        "\n"
        "struct TerSsq { float sc; float ss; };\n"
        "struct TerStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint iterations;\n"
        "    atomic_uint counts[4];\n"
        "    atomic_uint active_rem;\n"
        "    uint pad0;\n"
        "    float total;\n"
        "    float aux;\n"
        "    TerSsq ssq;\n"
        "    float peak;\n"
        "    float pad1;\n"
        "    uint pad2[2];\n"
        "};\n"
        "\n"
        "static inline float hypot_safe(float a, float b) {\n"
        "    float aa = fabs(a), bb = fabs(b);\n"
        "    float m = max(aa, bb);\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    if (!isfinite(m)) return m;\n"
        "    float ra = a / m, rb = b / m;\n"
        "    return m * sqrt(ra * ra + rb * rb);\n"
        "}\n"
        "\n"
        "static inline TerSsq ssq_add(TerSsq q, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f || !isfinite(ax)) return q;\n"
        "    if (q.sc == 0.0f) return {ax, 1.0f};\n"
        "    if (ax <= q.sc) {\n"
        "        float r = ax / q.sc;\n"
        "        q.ss += r * r;\n"
        "    } else {\n"
        "        float r = q.sc / ax;\n"
        "        q.ss = q.ss * (r * r) + 1.0f;\n"
        "        q.sc = ax;\n"
        "    }\n"
        "    return q;\n"
        "}\n"
        "\n"
        "static inline TerSsq ssq_merge(TerSsq a, TerSsq b) {\n"
        "    if (a.sc == 0.0f || !isfinite(a.sc)) return b;\n"
        "    if (b.sc == 0.0f || !isfinite(b.sc)) return a;\n"
        "    if (a.sc >= b.sc) {\n"
        "        float r = b.sc / a.sc;\n"
        "        a.ss += b.ss * (r * r);\n"
        "        return a;\n"
        "    }\n"
        "    float r = a.sc / b.sc;\n"
        "    b.ss += a.ss * (r * r);\n"
        "    return b;\n"
        "}\n"
        "\n"
        "static inline void write_summary(\n"
        "    device uint *sum_out, uint fl, float total, float aux, float peak,\n"
        "    uint c0, uint c1, uint c2, uint c3, uint iters, TerSsq ssq) {\n"
        "    float scode = (fl & TER_ST_MEMORY) ? 3.0f :\n"
        "                  ((fl & TER_ST_NONFINITE) ? 1.0f :\n"
        "                  ((fl & TER_ST_RANGE) ? 2.0f : 0.0f));\n"
        "    sum_out[0] = as_type<uint>(fl == 0u ? total : 0.0f);\n"
        "    sum_out[1] = as_type<uint>(fl == 0u ? aux : 0.0f);\n"
        "    sum_out[2] = as_type<uint>(fl == 0u ? peak : 0.0f);\n"
        "    sum_out[3] = as_type<uint>(scode);\n"
        "    sum_out[4] = fl == 0u ? c0 : 0u;\n"
        "    sum_out[5] = fl == 0u ? c1 : 0u;\n"
        "    sum_out[6] = fl == 0u ? c2 : 0u;\n"
        "    sum_out[7] = fl == 0u ? c3 : 0u;\n"
        "    sum_out[8] = fl == 0u ? iters : 0u;\n"
        "    sum_out[9] = as_type<uint>(fl == 0u ? ssq.sc : 0.0f);\n"
        "    sum_out[10] = as_type<uint>(fl == 0u ? ssq.ss : 0.0f);\n"
        "    sum_out[11] = fl;\n"
        "}\n"
        "\n"
        "kernel void ter_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                         constant uint &n [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "// ---------------- 1. Exact WGS84 / Haversine Geodesic ----------------\n"
        "struct TerGeodP {\n"
        "    uint m, n, r0, r1;\n"
        "    uint kind, max_iters;\n"
        "    uint has_fwd, has_back, has_sum, pad0;\n"
        "    float a, f, b, ep2, n3, omf;\n"
        "};\n"
        "struct GeodPt {\n"
        "    float lat_deg, lon_deg;\n"
        "    float U, sinU, cosU, pad;\n"
        "};\n"
        "\n"
        "static inline float wrap_deg_180_f(float d) {\n"
        "    float r = d - 360.0f * rint(d / 360.0f);\n"
        "    if (r <= -180.0f) r += 360.0f;\n"
        "    if (r > 180.0f) r -= 360.0f;\n"
        "    return r;\n"
        "}\n"
        "static inline float wrap_az_360_f(float deg) {\n"
        "    float r = fmod(deg, 360.0f);\n"
        "    if (r < 0.0f) r += 360.0f;\n"
        "    if (r >= 360.0f) r = 0.0f;\n"
        "    return r;\n"
        "}\n"
        "static inline float df_sub_f(float a, float b) { return a - b; }\n"
        "\n"
        "static inline float karney_A1_f(float eps) {\n"
        "    float e2 = eps * eps;\n"
        "    return (1.0f + e2 * (0.25f + e2 * (1.0f / 64.0f))) / (1.0f - eps);\n"
        "}\n"
        "static inline float karney_dI1_f(float eps, float sig12, float sig_sum) {\n"
        "    float e2 = eps * eps, e3 = e2 * eps, e4 = e2 * e2;\n"
        "    float c1 = -0.5f * eps + (3.0f / 16.0f) * e3;\n"
        "    float c2 = -(1.0f / 16.0f) * e2 + (1.0f / 32.0f) * e4;\n"
        "    float c3 = -(1.0f / 48.0f) * e3;\n"
        "    float c4 = -(5.0f / 512.0f) * e4;\n"
        "    return 2.0f * (c1 * sin(sig12) * cos(sig_sum) +\n"
        "                   c2 * sin(2.0f * sig12) * cos(2.0f * sig_sum) +\n"
        "                   c3 * sin(3.0f * sig12) * cos(3.0f * sig_sum) +\n"
        "                   c4 * sin(4.0f * sig12) * cos(4.0f * sig_sum));\n"
        "}\n"
        "static inline float karney_I3_f(float eps, float n3, float sig12, float sig_sum) {\n"
        "    float e2 = eps * eps, e3 = e2 * eps, n2 = n3 * n3;\n"
        "    float A3 = 1.0f - (0.5f - 0.5f * n3) * eps -\n"
        "               (0.25f + 0.125f * n3 - 0.375f * n2) * e2 -\n"
        "               ((1.0f / 16.0f) + (3.0f / 16.0f) * n3 + (1.0f / 16.0f) * n2) * e3;\n"
        "    float c1 = (0.25f - 0.25f * n3) * eps + (0.125f - 0.125f * n2) * e2 +\n"
        "               ((3.0f / 64.0f) + (3.0f / 64.0f) * n3 - (1.0f / 64.0f) * n2) * e3;\n"
        "    float c2 = ((1.0f / 16.0f) - (3.0f / 32.0f) * n3 + (1.0f / 32.0f) * n2) * e2 +\n"
        "               ((3.0f / 64.0f) - (1.0f / 32.0f) * n3 - (3.0f / 64.0f) * n2) * e3;\n"
        "    float c3 = ((5.0f / 192.0f) - (3.0f / 64.0f) * n3 + (5.0f / 192.0f) * n2) * e3;\n"
        "    return A3 * sig12 + 2.0f * (c1 * sin(sig12) * cos(sig_sum) +\n"
        "                                c2 * sin(2.0f * sig12) * cos(2.0f * sig_sum) +\n"
        "                                c3 * sin(3.0f * sig12) * cos(3.0f * sig_sum));\n"
        "}\n"
        "static inline float karney_lam_f(\n"
        "    float sU1, float cU1, float sU2, float cU2, float f, float ep2, float n3,\n"
        "    float a1, thread float &sig12_o, thread float &sig_sum_o,\n"
        "    thread float &eps_o, thread float &sa2_o, thread float &ca2_o) {\n"
        "    float sa1 = sin(a1), ca1 = cos(a1);\n"
        "    float sa0 = cU1 * sa1;\n"
        "    float ca0 = hypot_safe(ca1, sa1 * sU1);\n"
        "    float c12_sq = (cU2 - cU1) * (cU2 + cU1) + (cU1 * ca1) * (cU1 * ca1);\n"
        "    float cU2_ca2 = c12_sq > 0.0f ? sqrt(c12_sq) : 0.0f;\n"
        "    float sig1 = atan2(sU1, cU1 * ca1);\n"
        "    float sig2 = atan2(sU2, cU2_ca2);\n"
        "    sig12_o = sig2 - sig1;\n"
        "    sig_sum_o = sig2 + sig1;\n"
        "    float omg1 = atan2(sa0 * sU1, cU1 * ca1);\n"
        "    float omg2 = atan2(sa0 * sU2, cU2_ca2);\n"
        "    float omg12 = omg2 - omg1;\n"
        "    float k2 = ep2 * ca0 * ca0;\n"
        "    float sq = sqrt(1.0f + k2);\n"
        "    eps_o = k2 / ((sq + 1.0f) * (sq + 1.0f));\n"
        "    sa2_o = sa0; ca2_o = cU2_ca2;\n"
        "    return omg12 - f * sa0 * karney_I3_f(eps_o, n3, sig12_o, sig_sum_o);\n"
        "}\n"
        "\n"
        "kernel void ter_geod_prep(\n"
        "    device const float2 *pts_a [[buffer(0)]],\n"
        "    device const float2 *pts_b [[buffer(1)]],\n"
        "    device GeodPt *ta [[buffer(2)]],\n"
        "    device GeodPt *tb [[buffer(3)]],\n"
        "    device TerStat *stat [[buffer(4)]],\n"
        "    constant TerGeodP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint nr = P.r1 - P.r0;\n"
        "    uint tot = nr + P.n;\n"
        "    if (gid >= tot) return;\n"
        "    float2 pt = gid < nr ? pts_a[P.r0 + gid] : pts_b[gid - nr];\n"
        "    uint fl = 0u;\n"
        "    if (!isfinite(pt.x) || !isfinite(pt.y)) fl = TER_ST_NONFINITE;\n"
        "    else if (fabs(pt.x) > 90.0f || fabs(pt.y) > 360.0f) fl = TER_ST_RANGE;\n"
        "    if (fl != 0u) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, fl, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    float U, sU, cU;\n"
        "    if (pt.x == 90.0f) { U = TER_HALF_PI; sU = 1.0f; cU = 0.0f; }\n"
        "    else if (pt.x == -90.0f) { U = -TER_HALF_PI; sU = -1.0f; cU = 0.0f; }\n"
        "    else {\n"
        "        float r = pt.x * TER_DEG2RAD;\n"
        "        U = atan2(P.omf * sin(r), cos(r));\n"
        "        sU = sin(U); cU = cos(U);\n"
        "    }\n"
        "    GeodPt gp = {pt.x, pt.y, U, sU, cU, 0.0f};\n"
        "    if (gid < nr) ta[gid] = gp;\n"
        "    else tb[gid - nr] = gp;\n"
        "}\n"
        "\n"
        "static inline float geod_eval_pair(\n"
        "    GeodPt pa, GeodPt pb, constant TerGeodP &P,\n"
        "    thread float &faz, thread float &baz, thread uint &lfl) {\n"
        "    float dl_deg = wrap_deg_180_f(pb.lon_deg - pa.lon_deg);\n"
        "    if ((pa.lat_deg == pb.lat_deg && dl_deg == 0.0f) ||\n"
        "        (fabs(pa.lat_deg) == 90.0f && pa.lat_deg == pb.lat_deg)) {\n"
        "        faz = 0.0f; baz = 0.0f; return 0.0f;\n"
        "    }\n"
        "    if (P.kind == 1u) {\n"
        "        float p1 = pa.lat_deg * TER_DEG2RAD, p2 = pb.lat_deg * TER_DEG2RAD;\n"
        "        float dl = dl_deg * TER_DEG2RAD;\n"
        "        float sp = sin(0.5f * (p2 - p1)), sl = sin(0.5f * dl);\n"
        "        float h = clamp(sp * sp + cos(p1) * cos(p2) * sl * sl, 0.0f, 1.0f);\n"
        "        float sh = sqrt(h), ch = sqrt(max(0.0f, 1.0f - h));\n"
        "        float d = 2.0f * P.a * atan2(sh, ch);\n"
        "        if (P.has_fwd != 0u) {\n"
        "            faz = wrap_az_360_f(atan2(sin(dl) * cos(p2), cos(p1) * sin(p2) - sin(p1) * cos(p2) * cos(dl)) * TER_RAD2DEG);\n"
        "        }\n"
        "        if (P.has_back != 0u) {\n"
        "            baz = wrap_az_360_f(atan2(-sin(dl) * cos(p1), cos(p2) * sin(p1) - sin(p2) * cos(p1) * cos(dl)) * TER_RAD2DEG);\n"
        "        }\n"
        "        if (!isfinite(d)) lfl |= TER_ST_RANGE;\n"
        "        return d;\n"
        "    }\n"
        "    float p1 = pa.lat_deg, p2 = pb.lat_deg;\n"
        "    float U1 = pa.U, sU1 = pa.sinU, cU1 = pa.cosU;\n"
        "    float U2 = pb.U, sU2 = pb.sinU, cU2 = pb.cosU;\n"
        "    bool swapped = false, lat_flip = false, lon_flip = false;\n"
        "    if (fabs(p1) < fabs(p2) || (fabs(p1) == fabs(p2) && p1 > p2)) {\n"
        "        float t = p1; p1 = p2; p2 = t;\n"
        "        t = U1; U1 = U2; U2 = t;\n"
        "        t = sU1; sU1 = sU2; sU2 = t;\n"
        "        t = cU1; cU1 = cU2; cU2 = t;\n"
        "        dl_deg = -dl_deg; swapped = true;\n"
        "    }\n"
        "    if (dl_deg < 0.0f) { dl_deg = -dl_deg; lon_flip = true; }\n"
        "    if (p1 > 0.0f) {\n"
        "        p1 = -p1; p2 = -p2; U1 = -U1; U2 = -U2; sU1 = -sU1; sU2 = -sU2;\n"
        "        lat_flip = true;\n"
        "    }\n"
        "    float L = dl_deg * TER_DEG2RAD;\n"
        "    float dist = 0.0f, salp1 = 0.0f, calp1 = 1.0f, salp2 = 0.0f, calp2 = 1.0f;\n"
        "    if (dl_deg == 0.0f || p1 == -90.0f) {\n"
        "        float sig12 = U2 - U1;\n"
        "        float sq = sqrt(1.0f + P.ep2);\n"
        "        float eps = P.ep2 / ((sq + 1.0f) * (sq + 1.0f));\n"
        "        dist = P.b * karney_A1_f(eps) * (sig12 + karney_dI1_f(eps, sig12, U2 + U1));\n"
        "        if (p1 == -90.0f && dl_deg > 0.0f) { salp1 = sin(L); calp1 = cos(L); }\n"
        "    } else if (dl_deg == 180.0f) {\n"
        "        float sig1 = -TER_PI - U1, sig2 = U2, sig12 = sig2 - sig1;\n"
        "        float sq = sqrt(1.0f + P.ep2);\n"
        "        float eps = P.ep2 / ((sq + 1.0f) * (sq + 1.0f));\n"
        "        dist = P.b * karney_A1_f(eps) * (sig12 + karney_dI1_f(eps, sig12, sig2 + sig1));\n"
        "        salp1 = 0.0f; calp1 = -1.0f; salp2 = 0.0f; calp2 = 1.0f;\n"
        "    } else if (p1 == 0.0f && p2 == 0.0f) {\n"
        "        if (L <= TER_PI * (1.0f - P.f)) {\n"
        "            dist = P.a * L; salp1 = 1.0f; calp1 = 0.0f; salp2 = 1.0f; calp2 = 0.0f;\n"
        "        } else {\n"
        "            float lo = 0.0f, hi = 1.0f;\n"
        "            for (uint it = 0u; it < 28u; it++) {\n"
        "                float mid = 0.5f * (lo + hi);\n"
        "                float ca0_sq = max(0.0f, 1.0f - mid * mid);\n"
        "                float k2 = P.ep2 * ca0_sq, sq = sqrt(1.0f + k2);\n"
        "                float eps = k2 / ((sq + 1.0f) * (sq + 1.0f));\n"
        "                float lam = TER_PI - P.f * mid * karney_I3_f(eps, P.n3, TER_PI, TER_PI);\n"
        "                if (lam > L) lo = mid; else hi = mid;\n"
        "            }\n"
        "            float sa0 = 0.5f * (lo + hi), ca0_sq = max(0.0f, 1.0f - sa0 * sa0);\n"
        "            float k2 = P.ep2 * ca0_sq, sq = sqrt(1.0f + k2);\n"
        "            float eps = k2 / ((sq + 1.0f) * (sq + 1.0f));\n"
        "            dist = P.b * karney_A1_f(eps) * TER_PI;\n"
        "            salp1 = sa0; calp1 = sqrt(ca0_sq); salp2 = sa0; calp2 = -calp1;\n"
        "        }\n"
        "    } else {\n"
        "        bool conv = false;\n"
        "        // Exact pole-safe cancellation-free dU from degree difference\n"
        "        float dU;\n"
        "        if (fabs(p2 - p1) < 1e-2f) {\n"
        "            float r1 = p1 * TER_DEG2RAD, s1 = sin(r1), c1 = cos(r1);\n"
        "            dU = (p2 - p1) * TER_DEG2RAD * P.omf / (c1 * c1 + P.omf * P.omf * s1 * s1);\n"
        "        } else {\n"
        "            dU = U2 - U1;\n"
        "        }\n"
        "        float sin_dU = sin(dU);\n"
        "        if (dl_deg < 168.0f || P.f == 0.0f) {\n"
        "            float lam = L, sinS = 0.0f, cosS = 1.0f, sig = 0.0f;\n"
        "            float sinA = 0.0f, c2a = 1.0f, c2m = 0.0f, sinL = 0.0f, cosL = 1.0f;\n"
        "            uint vi = min(P.max_iters, 10u);\n"
        "            for (uint it = 0u; it < vi; it++) {\n"
        "                sinL = sin(lam); cosL = cos(lam);\n"
        "                float shl = sin(0.5f * lam);\n"
        "                float t1 = cU2 * sinL;\n"
        "                float t2 = sin_dU + 2.0f * sU1 * cU2 * (shl * shl);\n"
        "                sinS = hypot_safe(t1, t2);\n"
        "                if (sinS == 0.0f) { conv = true; break; }\n"
        "                cosS = sU1 * sU2 + cU1 * cU2 * cosL;\n"
        "                sig = atan2(sinS, cosS);\n"
        "                sinA = (cU1 * cU2 * sinL) / sinS;\n"
        "                c2a = max(0.0f, 1.0f - sinA * sinA);\n"
        "                c2m = c2a > 1e-12f ? (cosS - 2.0f * sU1 * sU2 / c2a) : 0.0f;\n"
        "                float C = (P.f * 0.0625f) * c2a * (4.0f + P.f * (4.0f - 3.0f * c2a));\n"
        "                float lp = lam;\n"
        "                lam = L + (1.0f - C) * P.f * sinA * (sig + C * sinS * (c2m + C * cosS * (-1.0f + 2.0f * c2m * c2m)));\n"
        "                if (fabs(lam - lp) <= 1e-7f) { conv = true; break; }\n"
        "            }\n"
        "            if (conv && sig < 2.98f) {\n"
        "                if (sinS > 0.0f) {\n"
        "                    float k2 = P.ep2 * c2a, sq = sqrt(1.0f + k2);\n"
        "                    float eps = k2 / ((sq + 1.0f) * (sq + 1.0f));\n"
        "                    float A = karney_A1_f(eps);\n"
        "                    float B = eps * (1.0f - 0.375f * eps * eps);\n"
        "                    float dsig = B * sinS * (c2m + 0.25f * B * (cosS * (-1.0f + 2.0f * c2m * c2m) - (B / 6.0f) * c2m * (-3.0f + 4.0f * sinS * sinS) * (-3.0f + 4.0f * c2m * c2m)));\n"
        "                    dist = P.b * A * (sig - dsig);\n"
        "                    float shl = sin(0.5f * lam);\n"
        "                    salp1 = cU2 * sinL;\n"
        "                    calp1 = sin_dU + 2.0f * sU1 * cU2 * (shl * shl);\n"
        "                    salp2 = cU1 * sinL;\n"
        "                    calp2 = sin_dU - 2.0f * cU1 * sU2 * (shl * shl);\n"
        "                }\n"
        "            } else conv = false;\n"
        "        }\n"
        "        if (!conv) {\n"
        "            float lo = 0.0f, hi = TER_PI, flo = -L, fhi = TER_PI - L;\n"
        "            float shL = sin(0.5f * L);\n"
        "            float a1 = atan2(cU2 * sin(L), sin_dU + 2.0f * sU1 * cU2 * shL * shL);\n"
        "            if (!(a1 > lo && a1 < hi)) a1 = 0.5f * (lo + hi);\n"
        "            float sig12 = 0.0f, sig_sum = 0.0f, eps = 0.0f, sa2 = 0.0f, ca2 = 0.0f;\n"
        "            for (uint it = 0u; it < 36u; it++) {\n"
        "                float fl = karney_lam_f(sU1, cU1, sU2, cU2, P.f, P.ep2, P.n3, a1, sig12, sig_sum, eps, sa2, ca2) - L;\n"
        "                if (fabs(fl) <= 1e-7f || (hi - lo) <= 1e-7f) break;\n"
        "                if (fl < 0.0f) { lo = a1; flo = fl; } else { hi = a1; fhi = fl; }\n"
        "                float na = 0.5f * (lo + hi);\n"
        "                if (it > 0u && (it & 1u) == 0u && fhi > flo) {\n"
        "                    float sec = lo - flo * ((hi - lo) / (fhi - flo));\n"
        "                    if (sec > lo + 0.05f * (hi - lo) && sec < hi - 0.05f * (hi - lo)) na = sec;\n"
        "                }\n"
        "                a1 = na;\n"
        "            }\n"
        "            karney_lam_f(sU1, cU1, sU2, cU2, P.f, P.ep2, P.n3, a1, sig12, sig_sum, eps, sa2, ca2);\n"
        "            dist = P.b * karney_A1_f(eps) * (sig12 + karney_dI1_f(eps, sig12, sig_sum));\n"
        "            salp1 = sin(a1); calp1 = cos(a1); salp2 = sa2; calp2 = ca2;\n"
        "        }\n"
        "    }\n"
        "    if (P.has_fwd != 0u || P.has_back != 0u) {\n"
        "        if (lat_flip) { calp1 = -calp1; calp2 = -calp2; }\n"
        "        if (lon_flip) { salp1 = -salp1; salp2 = -salp2; }\n"
        "        if (swapped) {\n"
        "            float ts = salp1, tc = calp1;\n"
        "            salp1 = -salp2; calp1 = -calp2;\n"
        "            salp2 = -ts;    calp2 = -tc;\n"
        "        }\n"
        "        if (P.has_fwd != 0u) faz = wrap_az_360_f(atan2(salp1, calp1) * TER_RAD2DEG);\n"
        "        if (P.has_back != 0u) baz = wrap_az_360_f(atan2(-salp2, -calp2) * TER_RAD2DEG);\n"
        "    }\n"
        "    if (!isfinite(dist)) lfl |= TER_ST_RANGE;\n"
        "    return dist;\n"
        "}\n"
        "\n"
        "kernel void ter_geod_tile(\n"
        "    device const GeodPt *ta [[buffer(0)]],\n"
        "    device const GeodPt *tb [[buffer(1)]],\n"
        "    device float *dist_out [[buffer(2)]],\n"
        "    device float *fwd_out [[buffer(3)]],\n"
        "    device float *back_out [[buffer(4)]],\n"
        "    device TerStat *stat [[buffer(5)]],\n"
        "    constant TerGeodP &P [[buffer(6)]],\n"
        "    uint2 lid [[thread_position_in_threadgroup]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    threadgroup GeodPt sA[16];\n"
        "    threadgroup GeodPt sB[64];\n"
        "    uint row_local = bid.y * 16u + lid.y;\n"
        "    uint nr = P.r1 - P.r0;\n"
        "    uint col0 = bid.x * 64u;\n"
        "    uint flat = lid.y * 16u + lid.x;\n"
        "    if (flat < 16u && bid.y * 16u + flat < nr) sA[flat] = ta[bid.y * 16u + flat];\n"
        "    if (flat < 64u && col0 + flat < P.n) sB[flat] = tb[col0 + flat];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (row_local >= nr) return;\n"
        "    GeodPt pa = sA[lid.y];\n"
        "    ulong row_off = ulong(P.r0 + row_local) * ulong(P.n);\n"
        "    uint lfl = 0u;\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        uint c = col0 + k * 16u + lid.x;\n"
        "        if (c < P.n) {\n"
        "            float faz = 0.0f, baz = 0.0f;\n"
        "            float d = geod_eval_pair(pa, sB[k * 16u + lid.x], P, faz, baz, lfl);\n"
        "            dist_out[row_off + c] = d;\n"
        "            if (P.has_fwd != 0u) fwd_out[row_off + c] = faz;\n"
        "            if (P.has_back != 0u) back_out[row_off + c] = baz;\n"
        "        }\n"
        "    }\n"
        "    if (lfl != 0u) atomic_fetch_or_explicit(&stat->status_flags, lfl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void ter_geod_summary(\n"
        "    device const float *dist_out [[buffer(0)]],\n"
        "    device TerStat *stat [[buffer(1)]],\n"
        "    device uint *sum_out [[buffer(2)]],\n"
        "    constant TerGeodP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    float ls = 0.0f, lpk = 0.0f; TerSsq lq = {0.0f, 0.0f};\n"
        "    ulong cnt = ulong(P.r1 - P.r0) * ulong(P.n);\n"
        "    if (fl == 0u) {\n"
        "        ulong base = ulong(P.r0) * ulong(P.n);\n"
        "        for (ulong i = lid; i < cnt; i += 256u) {\n"
        "            float v = dist_out[base + i];\n"
        "            ls += v; lpk = max(lpk, fabs(v)); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float ts[256], tp[256]; threadgroup TerSsq tq[256];\n"
        "    ts[lid] = ls; tp[lid] = lpk; tq[lid] = lq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) { ts[lid] += ts[lid + s]; tp[lid] = max(tp[lid], tp[lid + s]); tq[lid] = ssq_merge(tq[lid], tq[lid + s]); }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        stat->total = ts[0]; stat->aux = tp[0]; stat->ssq = tq[0]; stat->peak = tp[0];\n"
        "        atomic_store_explicit(&stat->counts[0], uint(cnt), memory_order_relaxed);\n"
        "        if (P.has_sum != 0u) write_summary(sum_out, fl, ts[0], tp[0], tp[0], uint(cnt), 0u, 0u, 0u, 0u, tq[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 2. Tiled Topographic Morphometry ----------------\n"
        "struct TerMorphP {\n"
        "    uint H, W, y0, y1;\n"
        "    float cx, cy, zf;\n"
        "    float sun_e, sun_n, sun_u;\n"
        "    float m_se[4], m_sn[4], m_su[4], m_az[4];\n"
        "    uint multidir, out_mask, prim_out, has_sum;\n"
        "};\n"
        "\n"
        "kernel void ter_dem_validate(\n"
        "    device const float *dem [[buffer(0)]],\n"
        "    device TerStat *stat [[buffer(1)]],\n"
        "    constant uint2 &range [[buffer(2)]], // {start_elem, count}\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint start = range.x, cnt = range.y;\n"
        "    for (uint i = gid; i < cnt; i += 65536u) {\n"
        "        if (!isfinite(dem[start + i])) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, TER_ST_NONFINITE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ter_morph_tiled(\n"
        "    device const float *dem [[buffer(0)]],\n"
        "    device float *slope_out [[buffer(1)]],\n"
        "    device float *aspect_out [[buffer(2)]],\n"
        "    device float *plan_out [[buffer(3)]],\n"
        "    device float *prof_out [[buffer(4)]],\n"
        "    device float *mean_out [[buffer(5)]],\n"
        "    device float *shade_out [[buffer(6)]],\n"
        "    device float *tri_out [[buffer(7)]],\n"
        "    device TerStat *stat [[buffer(8)]],\n"
        "    constant TerMorphP &P [[buffer(9)]],\n"
        "    uint2 lid [[thread_position_in_threadgroup]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    // 32x8 TG loading 34x10 halo tile into SRAM\n"
        "    threadgroup float sh[10][34];\n"
        "    int bx0 = int(bid.x * 32u) - 1;\n"
        "    int by0 = int(P.y0 + bid.y * 8u) - 1;\n"
        "    uint flat = lid.y * 32u + lid.x;\n"
        "    for (uint k = flat; k < 340u; k += 256u) {\n"
        "        uint sy = k / 34u, sx = k - sy * 34u;\n"
        "        uint gy = uint(clamp(by0 + int(sy), 0, int(P.H) - 1));\n"
        "        uint gx = uint(clamp(bx0 + int(sx), 0, int(P.W) - 1));\n"
        "        sh[sy][sx] = dem[ulong(gy) * ulong(P.W) + gx];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint gx = bid.x * 32u + lid.x;\n"
        "    uint gy = P.y0 + bid.y * 8u + lid.y;\n"
        "    if (gx >= P.W || gy >= P.y1) return;\n"
        "    uint ly = lid.y + 1u, lx = lid.x + 1u;\n"
        "    float z0 = sh[ly - 1u][lx - 1u], z1 = sh[ly - 1u][lx], z2 = sh[ly - 1u][lx + 1u];\n"
        "    float z3 = sh[ly][lx - 1u],      z4 = sh[ly][lx],      z5 = sh[ly][lx + 1u];\n"
        "    float z6 = sh[ly + 1u][lx - 1u], z7 = sh[ly + 1u][lx], z8 = sh[ly + 1u][lx + 1u];\n"
        "    ulong idx = ulong(gy) * ulong(P.W) + gx;\n"
        "    uint lfl = 0u;\n"
        "    uint om = P.out_mask;\n"
        "    if ((om & 0x23u) != 0u) {\n"
        "        float p = (((0.125f * z2 - 0.125f * z0) / P.cx) + ((0.125f * z8 - 0.125f * z6) / P.cx) + ((0.25f * z5 - 0.25f * z3) / P.cx)) * P.zf;\n"
        "        float q = (((0.125f * z6 - 0.125f * z0) / P.cy) + ((0.125f * z8 - 0.125f * z2) / P.cy) + ((0.25f * z7 - 0.25f * z1) / P.cy)) * P.zf;\n"
        "        if (!isfinite(p) || !isfinite(q)) { lfl |= TER_ST_RANGE; p = 0.0f; q = 0.0f; }\n"
        "        float g = hypot_safe(p, q);\n"
        "        float sl = atan(g);\n"
        "        float asp = 0.0f;\n"
        "        if (g > 0.0f) {\n"
        "            asp = atan2(-p, q);\n"
        "            if (asp < 0.0f) asp += TER_TWO_PI;\n"
        "            if (asp >= TER_TWO_PI) asp = 0.0f;\n"
        "        }\n"
        "        if ((om & 1u) != 0u) slope_out[idx] = sl;\n"
        "        if ((om & 2u) != 0u) aspect_out[idx] = asp;\n"
        "        if ((om & 32u) != 0u) {\n"
        "            float snrm = hypot_safe(g, 1.0f);\n"
        "            float nx = -p / snrm, ny = q / snrm, nz = 1.0f / snrm;\n"
        "            float sd;\n"
        "            if (P.multidir == 0u) {\n"
        "                sd = nx * P.sun_e + ny * P.sun_n + nz * P.sun_u;\n"
        "                if (!isfinite(sd)) { lfl |= TER_ST_RANGE; sd = 0.0f; }\n"
        "                sd = clamp(sd, 0.0f, 1.0f);\n"
        "            } else {\n"
        "                float wsum = 0.0f, acc = 0.0f;\n"
        "                for (int k = 0; k < 4; k++) {\n"
        "                    float dk = nx * P.m_se[k] + ny * P.m_sn[k] + nz * P.m_su[k];\n"
        "                    dk = clamp(isfinite(dk) ? dk : 0.0f, 0.0f, 1.0f);\n"
        "                    float wk = g > 0.0f ? sin(asp - P.m_az[k]) : 0.5f;\n"
        "                    wk = wk * wk + 0.0625f;\n"
        "                    acc += wk * dk; wsum += wk;\n"
        "                }\n"
        "                sd = wsum > 0.0f ? acc / wsum : 0.0f;\n"
        "                if (!isfinite(sd)) { lfl |= TER_ST_RANGE; sd = 0.0f; }\n"
        "                sd = clamp(sd, 0.0f, 1.0f);\n"
        "            }\n"
        "            shade_out[idx] = sd;\n"
        "        }\n"
        "    }\n"
        "    if ((om & 0x1Cu) != 0u) {\n"
        "        float dn = ((0.5f * z3 - 0.5f * z4) / P.cx) + ((0.5f * z5 - 0.5f * z4) / P.cx);\n"
        "        float en = ((0.5f * z1 - 0.5f * z4) / P.cy) + ((0.5f * z7 - 0.5f * z4) / P.cy);\n"
        "        float fn = ((0.25f * z8 - 0.25f * z6) / P.cx) - ((0.25f * z2 - 0.25f * z0) / P.cx);\n"
        "        float D = (dn / P.cx) * P.zf;\n"
        "        float E = (en / P.cy) * P.zf;\n"
        "        float F = (fn / P.cy) * P.zf;\n"
        "        float G = ((0.5f * z5 - 0.5f * z3) / P.cx) * P.zf;\n"
        "        float Hc = ((0.5f * z7 - 0.5f * z1) / P.cy) * P.zf;\n"
        "        float mc = -(D + E), pc = 0.0f, plc = 0.0f;\n"
        "        float gm = max(fabs(G), fabs(Hc));\n"
        "        if (gm > 0.0f && isfinite(gm)) {\n"
        "            float gu = G / gm, hu = Hc / gm;\n"
        "            float den = gu * gu + hu * hu;\n"
        "            pc = -2.0f * (D * gu * gu + E * hu * hu + F * gu * hu) / den;\n"
        "            plc = 2.0f * (D * hu * hu + E * gu * gu - F * gu * hu) / den;\n"
        "        }\n"
        "        if (((om & 4u) != 0u && !isfinite(plc)) ||\n"
        "            ((om & 8u) != 0u && !isfinite(pc)) ||\n"
        "            ((om & 16u) != 0u && !isfinite(mc))) lfl |= TER_ST_RANGE;\n"
        "        if ((om & 4u) != 0u) plan_out[idx] = plc;\n"
        "        if ((om & 8u) != 0u) prof_out[idx] = pc;\n"
        "        if ((om & 16u) != 0u) mean_out[idx] = mc;\n"
        "    }\n"
        "    if ((om & 64u) != 0u) {\n"
        "        float d[8] = {z0-z4, z1-z4, z2-z4, z3-z4, z5-z4, z6-z4, z7-z4, z8-z4};\n"
        "        float dm = 0.0f;\n"
        "        for (int k = 0; k < 8; k++) dm = max(dm, fabs(d[k]));\n"
        "        float tri = 0.0f;\n"
        "        if (dm > 0.0f) {\n"
        "            if (!isfinite(dm)) lfl |= TER_ST_RANGE;\n"
        "            else {\n"
        "                float sq = 0.0f;\n"
        "                for (int k = 0; k < 8; k++) { float r = d[k] / dm; sq += r * r; }\n"
        "                tri = dm * sqrt(sq) * P.zf;\n"
        "                if (!isfinite(tri)) lfl |= TER_ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "        tri_out[idx] = tri;\n"
        "    }\n"
        "    if (lfl != 0u) atomic_fetch_or_explicit(&stat->status_flags, lfl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void ter_morph_summary(\n"
        "    device const float *prim_buf [[buffer(0)]],\n"
        "    device TerStat *stat [[buffer(1)]],\n"
        "    device uint *sum_out [[buffer(2)]],\n"
        "    constant TerMorphP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    float ls = 0.0f, lpk = 0.0f; TerSsq lq = {0.0f, 0.0f};\n"
        "    ulong cnt = ulong(P.y1 - P.y0) * ulong(P.W);\n"
        "    if (fl == 0u) {\n"
        "        ulong base = ulong(P.y0) * ulong(P.W);\n"
        "        for (ulong i = lid; i < cnt; i += 256u) {\n"
        "            float v = prim_buf[base + i];\n"
        "            ls += v; lpk = max(lpk, fabs(v)); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float ts[256], tp[256]; threadgroup TerSsq tq[256];\n"
        "    ts[lid] = ls; tp[lid] = lpk; tq[lid] = lq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) { ts[lid] += ts[lid + s]; tp[lid] = max(tp[lid], tp[lid + s]); tq[lid] = ssq_merge(tq[lid], tq[lid + s]); }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        stat->total = ts[0]; stat->aux = tp[0]; stat->ssq = tq[0]; stat->peak = tp[0];\n"
        "        atomic_store_explicit(&stat->counts[0], uint(cnt), memory_order_relaxed);\n"
        "        if (P.has_sum != 0u) write_summary(sum_out, fl, ts[0], tp[0], tp[0], uint(cnt), 0u, 0u, 0u, 0u, tq[0]);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 2:
// Op 3 Single-CB Planchon-Darboux Depression Filling (Coalesced Sweeps +
// 4-Color Active-Tile Simdgroup-32 Local-Fixpoint Indirect Dispatch),
// Op 4 Single-CB D8 & Tarboton D-Inf Flow Direction & Active-Tile Kahn Accum
// ---------------------------------------------------------------------------

static NSString *terrain_metal_source_part2(void)
{
    static const char src[] =
        "// ---------------- 3. Single-CB Planchon-Darboux Fill Sinks ----------------\n"
        "struct TerFillP {\n"
        "    uint H, W, ntx, nty;\n"
        "    float eps;\n"
        "    uint has_sum, pad0, pad1;\n"
        "};\n"
        "struct IndArgs { uint x; uint y; uint z; };\n"
        "\n"
        "kernel void ter_fill_val_init(\n"
        "    device const float *dem [[buffer(0)]],\n"
        "    device float *W [[buffer(1)]],\n"
        "    device TerStat *stat [[buffer(2)]],\n"
        "    constant TerFillP &P [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x >= P.W || gid.y >= P.H) return;\n"
        "    ulong idx = ulong(gid.y) * ulong(P.W) + gid.x;\n"
        "    float z = dem[idx];\n"
        "    if (!isfinite(z)) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, TER_ST_NONFINITE, memory_order_relaxed);\n"
        "        W[idx] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    bool bdy = (gid.x == 0u || gid.x + 1u == P.W || gid.y == 0u || gid.y + 1u == P.H);\n"
        "    W[idx] = bdy ? z : INFINITY;\n"
        "}\n"
        "\n"
        "// 100% coalesced 8-neighbor vertical column sweep (T->B then B->T) via simd_shuffle\n"
        "kernel void ter_fill_sweep_cols(\n"
        "    device const float *dem [[buffer(0)]],\n"
        "    device float *W [[buffer(1)]],\n"
        "    device TerStat *stat [[buffer(2)]],\n"
        "    constant TerFillP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint x = bid * 64u + lid;\n"
        "    uint sl = lid & 31u;\n"
        "    bool x_in = (x > 0u && x + 1u < P.W);\n"
        "    bool any_ovf = false;\n"
        "    float cur = (x < P.W) ? W[x] : INFINITY;\n"
        "    for (uint y = 1u; y + 1u < P.H; y++) {\n"
        "        float left = simd_shuffle_up(cur, 1u);\n"
        "        float right = simd_shuffle_down(cur, 1u);\n"
        "        ulong prev = ulong(y - 1u) * ulong(P.W);\n"
        "        if (sl == 0u) left = (x > 0u && x < P.W) ? W[prev + x - 1u] : INFINITY;\n"
        "        if (sl == 31u) right = (x + 1u < P.W) ? W[prev + x + 1u] : INFINITY;\n"
        "        if (x_in) {\n"
        "            ulong idx = ulong(y) * ulong(P.W) + x;\n"
        "            float mn = min(cur, min(left, right));\n"
        "            float c = mn + P.eps;\n"
        "            if (!isfinite(c)) { any_ovf = true; cur = W[idx]; }\n"
        "            else {\n"
        "                float z = dem[idx];\n"
        "                float nw = z >= c ? z : c;\n"
        "                float old = W[idx];\n"
        "                cur = nw < old ? nw : old;\n"
        "                W[idx] = cur;\n"
        "            }\n"
        "        } else if (x < P.W) {\n"
        "            cur = W[ulong(y) * ulong(P.W) + x];\n"
        "        }\n"
        "    }\n"
        "    cur = (x < P.W) ? W[ulong(P.H - 1u) * ulong(P.W) + x] : INFINITY;\n"
        "    for (uint y = P.H - 2u; y >= 1u; y--) {\n"
        "        float left = simd_shuffle_up(cur, 1u);\n"
        "        float right = simd_shuffle_down(cur, 1u);\n"
        "        ulong nxt = ulong(y + 1u) * ulong(P.W);\n"
        "        if (sl == 0u) left = (x > 0u && x < P.W) ? W[nxt + x - 1u] : INFINITY;\n"
        "        if (sl == 31u) right = (x + 1u < P.W) ? W[nxt + x + 1u] : INFINITY;\n"
        "        if (x_in) {\n"
        "            ulong idx = ulong(y) * ulong(P.W) + x;\n"
        "            float mn = min(cur, min(left, right));\n"
        "            float c = mn + P.eps;\n"
        "            if (!isfinite(c)) { any_ovf = true; cur = W[idx]; }\n"
        "            else {\n"
        "                float z = dem[idx];\n"
        "                float nw = z >= c ? z : c;\n"
        "                float old = W[idx];\n"
        "                cur = nw < old ? nw : old;\n"
        "                W[idx] = cur;\n"
        "            }\n"
        "        } else if (x < P.W) {\n"
        "            cur = W[ulong(y) * ulong(P.W) + x];\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(any_ovf) && sl == 0u) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, TER_ST_RANGE, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Coalesced 8-neighbor horizontal row sweep via 32x32 SRAM transpose + simd_shuffle\n"
        "kernel void ter_fill_sweep_rows_sg32(\n"
        "    device const float *dem [[buffer(0)]],\n"
        "    device float *W [[buffer(1)]],\n"
        "    device TerStat *stat [[buffer(2)]],\n"
        "    constant TerFillP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint y_base = bid * 32u;\n"
        "    uint my_y = y_base + lid;\n"
        "    bool my_in = (my_y > 0u && my_y + 1u < P.H);\n"
        "    bool any_ovf = false;\n"
        "    threadgroup float sW[32][33];\n"
        "    threadgroup float sZ[32][33];\n"
        "    uint nblk = (P.W + 31u) >> 5;\n"
        "    // Forward L->R across 32-col blocks\n"
        "    float carry = (my_y < P.H) ? W[ulong(my_y) * ulong(P.W)] : INFINITY;\n"
        "    for (uint b = 0u; b < nblk; b++) {\n"
        "        uint x0 = b * 32u;\n"
        "        for (uint r = 0u; r < 32u; r++) {\n"
        "            uint gy = y_base + r, gx = x0 + lid;\n"
        "            if (gy < P.H && gx < P.W) {\n"
        "                ulong idx = ulong(gy) * ulong(P.W) + gx;\n"
        "                sW[r][lid] = W[idx];\n"
        "                sZ[r][lid] = dem[idx];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint c = 0u; c < 32u; c++) {\n"
        "            float up = simd_shuffle_up(carry, 1u);\n"
        "            float dn = simd_shuffle_down(carry, 1u);\n"
        "            if (lid == 0u) up = carry;\n"
        "            if (lid == 31u) dn = carry;\n"
        "            uint gx = x0 + c;\n"
        "            if (my_in && gx < P.W) {\n"
        "                if (gx == 0u) { carry = sW[lid][c]; }\n"
        "                else if (gx + 1u < P.W) {\n"
        "                    float mn = min(carry, min(up, dn));\n"
        "                    float cand = mn + P.eps;\n"
        "                    if (!isfinite(cand)) { any_ovf = true; carry = sW[lid][c]; }\n"
        "                    else {\n"
        "                        float z = sZ[lid][c];\n"
        "                        float nw = z >= cand ? z : cand;\n"
        "                        float old = sW[lid][c];\n"
        "                        carry = nw < old ? nw : old;\n"
        "                        sW[lid][c] = carry;\n"
        "                    }\n"
        "                }\n"
        "            } else if (my_y < P.H && gx < P.W) {\n"
        "                carry = sW[lid][c];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint r = 0u; r < 32u; r++) {\n"
        "            uint gy = y_base + r, gx = x0 + lid;\n"
        "            if (gy > 0u && gy + 1u < P.H && gx > 0u && gx + 1u < P.W) {\n"
        "                W[ulong(gy) * ulong(P.W) + gx] = sW[r][lid];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Backward R->L across 32-col blocks\n"
        "    carry = (my_y < P.H) ? W[ulong(my_y) * ulong(P.W) + (P.W - 1u)] : INFINITY;\n"
        "    for (uint bi = nblk; bi-- > 0u;) {\n"
        "        uint x0 = bi * 32u;\n"
        "        for (uint r = 0u; r < 32u; r++) {\n"
        "            uint gy = y_base + r, gx = x0 + lid;\n"
        "            if (gy < P.H && gx < P.W) {\n"
        "                ulong idx = ulong(gy) * ulong(P.W) + gx;\n"
        "                sW[r][lid] = W[idx];\n"
        "                sZ[r][lid] = dem[idx];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint ci = 32u; ci-- > 0u;) {\n"
        "            float up = simd_shuffle_up(carry, 1u);\n"
        "            float dn = simd_shuffle_down(carry, 1u);\n"
        "            if (lid == 0u) up = carry;\n"
        "            if (lid == 31u) dn = carry;\n"
        "            uint gx = x0 + ci;\n"
        "            if (my_in && gx < P.W) {\n"
        "                if (gx + 1u == P.W) { carry = sW[lid][ci]; }\n"
        "                else if (gx > 0u) {\n"
        "                    float mn = min(carry, min(up, dn));\n"
        "                    float cand = mn + P.eps;\n"
        "                    if (!isfinite(cand)) { any_ovf = true; carry = sW[lid][ci]; }\n"
        "                    else {\n"
        "                        float z = sZ[lid][ci];\n"
        "                        float nw = z >= cand ? z : cand;\n"
        "                        float old = sW[lid][ci];\n"
        "                        carry = nw < old ? nw : old;\n"
        "                        sW[lid][ci] = carry;\n"
        "                    }\n"
        "                }\n"
        "            } else if (my_y < P.H && gx < P.W) {\n"
        "                carry = sW[lid][ci];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint r = 0u; r < 32u; r++) {\n"
        "            uint gy = y_base + r, gx = x0 + lid;\n"
        "            if (gy > 0u && gy + 1u < P.H && gx > 0u && gx + 1u < P.W) {\n"
        "                W[ulong(gy) * ulong(P.W) + gx] = sW[r][lid];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (simd_any(any_ovf) && lid == 0u) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, TER_ST_RANGE, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ter_fill_mark_all(\n"
        "    device uint *tile_mark [[buffer(0)]],\n"
        "    constant TerFillP &P [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint ntiles = P.ntx * P.nty;\n"
        "    if (gid < ntiles) tile_mark[gid] = 1u;\n"
        "}\n"
        "\n"
        "// Compacts marked tiles into 4 color queues and writes 4 IndArgs (single TG)\n"
        "kernel void ter_fill_compact(\n"
        "    device uint *tile_mark [[buffer(0)]],\n"
        "    device uint *q_tiles [[buffer(1)]], // 4 * ntiles\n"
        "    device IndArgs *ind [[buffer(2)]],  // 4 entries\n"
        "    device TerStat *stat [[buffer(3)]],\n"
        "    constant TerFillP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    threadgroup atomic_uint cnt[4];\n"
        "    if (lid < 4u) atomic_store_explicit(&cnt[lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint ntiles = P.ntx * P.nty;\n"
        "    if (fl == 0u) {\n"
        "        for (uint t = lid; t < ntiles; t += 256u) {\n"
        "            if (tile_mark[t] != 0u) {\n"
        "                tile_mark[t] = 0u;\n"
        "                uint ty = t / P.ntx, tx = t - ty * P.ntx;\n"
        "                uint c = ((ty & 1u) << 1) | (tx & 1u);\n"
        "                uint pos = atomic_fetch_add_explicit(&cnt[c], 1u, memory_order_relaxed);\n"
        "                q_tiles[c * ntiles + pos] = t;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < 4u) {\n"
        "        uint n = atomic_load_explicit(&cnt[lid], memory_order_relaxed);\n"
        "        ind[lid] = {n, 1u, 1u};\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        uint tot = atomic_load_explicit(&cnt[0], memory_order_relaxed) +\n"
        "                   atomic_load_explicit(&cnt[1], memory_order_relaxed) +\n"
        "                   atomic_load_explicit(&cnt[2], memory_order_relaxed) +\n"
        "                   atomic_load_explicit(&cnt[3], memory_order_relaxed);\n"
        "        atomic_store_explicit(&stat->active_rem, tot, memory_order_relaxed);\n"
        "        if (tot > 0u) atomic_fetch_add_explicit(&stat->iterations, 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// 256 threads (32x8 = 8 simdgroups) relax one 32x32 tile in SRAM to exact fixpoint!\n"
        "kernel void ter_fill_tile_relax_sg32(\n"
        "    device const float *dem [[buffer(0)]],\n"
        "    device float *W [[buffer(1)]],\n"
        "    device const uint *q_tiles [[buffer(2)]],\n"
        "    device atomic_uint *tile_mark [[buffer(3)]],\n"
        "    device TerStat *stat [[buffer(4)]],\n"
        "    constant TerFillP &P [[buffer(5)]],\n"
        "    constant uint &color [[buffer(6)]],\n"
        "    uint2 lid2 [[thread_position_in_threadgroup]],\n"
        "    uint2 bid2 [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint ntiles = P.ntx * P.nty;\n"
        "    uint tid = q_tiles[color * ntiles + bid2.x];\n"
        "    uint ty = tid / P.ntx, tx = tid - ty * P.ntx;\n"
        "    int x0 = int(tx * 32u), y0 = int(ty * 32u);\n"
        "    uint lx = lid2.x, ly = lid2.y, lid = ly * 32u + lx;\n"
        "    threadgroup float sW[2][34][34];\n"
        "    threadgroup atomic_uint s_any[3], s_em, s_did;\n"
        "    for (uint i = lid; i < 1156u; i += 256u) {\n"
        "        uint r = i / 34u, c = i - r * 34u;\n"
        "        int gy = y0 + int(r) - 1, gx = x0 + int(c) - 1;\n"
        "        float v = (gy >= 0 && gy < int(P.H) && gx >= 0 && gx < int(P.W))\n"
        "                      ? W[ulong(gy) * ulong(P.W) + uint(gx)]\n"
        "                      : INFINITY;\n"
        "        sW[0][r][c] = v;\n"
        "        sW[1][r][c] = v;\n"
        "    }\n"
        "    float zv[4];\n"
        "    bool act[4];\n"
        "    uint gx = uint(x0) + lx;\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        uint gy = uint(y0) + ly * 4u + k;\n"
        "        act[k] = (gy > 0u && gy + 1u < P.H && gx > 0u && gx + 1u < P.W);\n"
        "        zv[k] = (gy < P.H && gx < P.W) ? dem[ulong(gy) * ulong(P.W) + gx] : 0.0f;\n"
        "    }\n"
        "    if (lid < 3u) atomic_store_explicit(&s_any[lid], 0u, memory_order_relaxed);\n"
        "    if (lid == 0u) {\n"
        "        atomic_store_explicit(&s_em, 0u, memory_order_relaxed);\n"
        "        atomic_store_explicit(&s_did, 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    bool has_gt = false;\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        if (act[k] && sW[0][ly * 4u + k + 1u][lx + 1u] > zv[k]) has_gt = true;\n"
        "    }\n"
        "    if (simd_any(has_gt) && lx == 0u) {\n"
        "        atomic_store_explicit(&s_any[0], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&s_any[0], memory_order_relaxed) == 0u) return;\n"
        "\n"
        "    uint c_hi = min(32u, P.W > uint(x0) ? P.W - uint(x0) : 0u);\n"
        "    uint r_hi = min(32u, P.H > uint(y0) ? P.H - uint(y0) : 0u);\n"
        "    uint cbit = (lx == 0u ? 4u : 0u) | (lx + 1u == c_hi ? 8u : 0u);\n"
        "    bool any_ovf = false;\n"
        "    bool hit_cap = true;\n"
        "    uint em = 0u;\n"
        "    uint cur = 0u;\n"
        "    for (uint it = 0u; it < 48u; it++) {\n"
        "        uint c0 = it % 3u;\n"
        "        uint c1 = (c0 == 2u) ? 0u : (c0 + 1u);\n"
        "        uint c2 = (c1 == 2u) ? 0u : (c1 + 1u);\n"
        "        if (atomic_load_explicit(&s_any[c0], memory_order_relaxed) == 0u) {\n"
        "            hit_cap = false;\n"
        "            break;\n"
        "        }\n"
        "        if (lid == 0u) atomic_store_explicit(&s_any[c2], 0u, memory_order_relaxed);\n"
        "        uint nxt = cur ^ 1u;\n"
        "        bool chg = false;\n"
        "        for (uint k = 0u; k < 4u; k++) {\n"
        "            uint tr = ly * 4u + k, r = tr + 1u, c = lx + 1u;\n"
        "            float w = sW[cur][r][c];\n"
        "            float nw = w;\n"
        "            if (act[k] && w > zv[k]) {\n"
        "                float a = min(min(sW[cur][r-1u][c-1u], sW[cur][r-1u][c]),\n"
        "                              min(sW[cur][r-1u][c+1u], sW[cur][r][c-1u]));\n"
        "                float b = min(min(sW[cur][r][c+1u], sW[cur][r+1u][c-1u]),\n"
        "                              min(sW[cur][r+1u][c], sW[cur][r+1u][c+1u]));\n"
        "                float cand = min(a, b) + P.eps;\n"
        "                if (!isfinite(cand)) {\n"
        "                    any_ovf = true;\n"
        "                } else {\n"
        "                    float t = max(zv[k], cand);\n"
        "                    if (t < w) {\n"
        "                        nw = t;\n"
        "                        chg = true;\n"
        "                        em |= cbit | (tr == 0u ? 1u : 0u) | (tr + 1u == r_hi ? 2u : 0u);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            sW[nxt][r][c] = nw;\n"
        "        }\n"
        "        if (simd_any(chg) && lx == 0u) {\n"
        "            atomic_store_explicit(&s_any[c1], 1u, memory_order_relaxed);\n"
        "            atomic_store_explicit(&s_did, 1u, memory_order_relaxed);\n"
        "        }\n"
        "        cur = nxt;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (simd_any(any_ovf) && lx == 0u) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, TER_ST_RANGE, memory_order_relaxed);\n"
        "    }\n"
        "    uint em_sg = simd_or(em);\n"
        "    if (em_sg != 0u && lx == 0u) {\n"
        "        atomic_fetch_or_explicit(&s_em, em_sg, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&s_did, memory_order_relaxed) != 0u) {\n"
        "        for (uint k = 0u; k < 4u; k++) {\n"
        "            if (act[k]) {\n"
        "                uint gy = uint(y0) + ly * 4u + k;\n"
        "                W[ulong(gy) * ulong(P.W) + gx] = sW[cur][ly * 4u + k + 1u][lx + 1u];\n"
        "            }\n"
        "        }\n"
        "        uint em_all = atomic_load_explicit(&s_em, memory_order_relaxed);\n"
        "        if (lid < 9u) {\n"
        "            bool want = false;\n"
        "            if (lid == 0u) want = ((em_all & 5u) == 5u);\n"
        "            else if (lid == 1u) want = ((em_all & 1u) != 0u);\n"
        "            else if (lid == 2u) want = ((em_all & 9u) == 9u);\n"
        "            else if (lid == 3u) want = ((em_all & 4u) != 0u);\n"
        "            else if (lid == 4u) want = hit_cap;\n"
        "            else if (lid == 5u) want = ((em_all & 8u) != 0u);\n"
        "            else if (lid == 6u) want = ((em_all & 6u) == 6u);\n"
        "            else if (lid == 7u) want = ((em_all & 2u) != 0u);\n"
        "            else if (lid == 8u) want = ((em_all & 10u) == 10u);\n"
        "            if (want) {\n"
        "                int dy = int(lid / 3u) - 1, dx = int(lid % 3u) - 1;\n"
        "                int ny = int(ty) + dy, nx = int(tx) + dx;\n"
        "                if (ny >= 0 && ny < int(P.nty) && nx >= 0 && nx < int(P.ntx)) {\n"
        "                    atomic_store_explicit(&tile_mark[uint(ny) * P.ntx + uint(nx)], 1u, memory_order_relaxed);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ter_fill_summary(\n"
        "    device const float *dem [[buffer(0)]],\n"
        "    device const float *W [[buffer(1)]],\n"
        "    device TerStat *stat [[buffer(2)]],\n"
        "    device uint *sum_out [[buffer(3)]],\n"
        "    constant TerFillP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    ulong N = ulong(P.H) * ulong(P.W);\n"
        "    float ls = 0.0f, lmd = 0.0f, lpk = 0.0f; TerSsq lq = {0.0f, 0.0f};\n"
        "    uint lfc = 0u, lfl = 0u;\n"
        "    if (fl == 0u) {\n"
        "        for (ulong i = lid; i < N; i += 256u) {\n"
        "            float w = W[i];\n"
        "            if (!isfinite(w)) { lfl |= TER_ST_RANGE; continue; }\n"
        "            if (w > dem[i]) {\n"
        "                lfc++;\n"
        "                float d = w - dem[i];\n"
        "                if (!isfinite(d)) d = FLT_MAX;\n"
        "                lmd = max(lmd, d);\n"
        "            }\n"
        "            ls += w; lpk = max(lpk, fabs(w)); lq = ssq_add(lq, w);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float ts[256], tmd[256], tp[256];\n"
        "    threadgroup TerSsq tq[256];\n"
        "    threadgroup uint tfc[256], tfl[256];\n"
        "    ts[lid] = ls; tmd[lid] = lmd; tp[lid] = lpk; tq[lid] = lq; tfc[lid] = lfc; tfl[lid] = lfl;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            ts[lid] += ts[lid + s]; tmd[lid] = max(tmd[lid], tmd[lid + s]);\n"
        "            tp[lid] = max(tp[lid], tp[lid + s]); tq[lid] = ssq_merge(tq[lid], tq[lid + s]);\n"
        "            tfc[lid] += tfc[lid + s]; tfl[lid] |= tfl[lid + s];\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        fl |= tfl[0];\n"
        "        if (tfl[0] != 0u) atomic_fetch_or_explicit(&stat->status_flags, tfl[0], memory_order_relaxed);\n"
        "        stat->total = ts[0]; stat->aux = tmd[0]; stat->ssq = tq[0]; stat->peak = tp[0];\n"
        "        atomic_store_explicit(&stat->counts[0], uint(N), memory_order_relaxed);\n"
        "        atomic_store_explicit(&stat->counts[1], tfc[0], memory_order_relaxed);\n"
        "        uint iters = atomic_load_explicit(&stat->iterations, memory_order_relaxed);\n"
        "        if (P.has_sum != 0u) write_summary(sum_out, fl, ts[0], tmd[0], tp[0], uint(N), tfc[0], 0u, 0u, iters, tq[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 4. Single-CB D8 & Tarboton D-Inf Flow Accum ----------------\n"
        "struct TerFlowP {\n"
        "    uint H, W, ntx, nty;\n"
        "    float cx, cy, dmax, min_slope;\n"
        "    uint kind, has_d8, has_dinf, has_twi, has_sum;\n"
        "    uint pad0, pad1, pad2;\n"
        "};\n"
        "constant int k_fd8_dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};\n"
        "constant int k_fd8_dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};\n"
        "constant uint k_fdinf_card[8] = {0u, 2u, 2u, 4u, 4u, 6u, 6u, 0u};\n"
        "constant uint k_fdinf_diag[8] = {1u, 1u, 3u, 3u, 5u, 5u, 7u, 7u};\n"
        "constant uint k_fdinf_cx[8] = {1u, 0u, 0u, 1u, 1u, 0u, 0u, 1u};\n"
        "constant float k_fdinf_af[8] = {0.0f, 1.0f, 1.0f, 2.0f, 2.0f, 3.0f, 3.0f, 4.0f};\n"
        "constant float k_fdinf_ac[8] = {1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f};\n"
        "\n"
        "static inline void atomic_add_f32(device atomic_uint *addr, float val) {\n"
        "    uint old_u = atomic_load_explicit(addr, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        uint new_u = as_type<uint>(as_type<float>(old_u) + val);\n"
        "        if (atomic_compare_exchange_weak_explicit(addr, &old_u, new_u, memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline void atomic_add_f32_tg(threadgroup atomic_uint *addr, float val) {\n"
        "    uint old_u = atomic_load_explicit(addr, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        uint new_u = as_type<uint>(as_type<float>(old_u) + val);\n"
        "        if (atomic_compare_exchange_weak_explicit(addr, &old_u, new_u, memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ter_flow_val_dir(\n"
        "    device const float *dem [[buffer(0)]],\n"
        "    device uint *dir_pack [[buffer(1)]],\n"
        "    device float *w1_arr [[buffer(2)]],\n"
        "    device float *tan_b [[buffer(3)]],\n"
        "    device uint *dir_d8_out [[buffer(4)]],\n"
        "    device float *dir_dinf_out [[buffer(5)]],\n"
        "    device TerStat *stat [[buffer(6)]],\n"
        "    constant TerFlowP &P [[buffer(7)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x >= P.W || gid.y >= P.H) return;\n"
        "    ulong idx = ulong(gid.y) * ulong(P.W) + gid.x;\n"
        "    float zc = dem[idx];\n"
        "    if (!isfinite(zc)) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, TER_ST_NONFINITE, memory_order_relaxed);\n"
        "        dir_pack[idx] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    if (gid.x == 0u || gid.x + 1u == P.W || gid.y == 0u || gid.y + 1u == P.H) {\n"
        "        dir_pack[idx] = 0u;\n"
        "        if (P.kind == 1u) w1_arr[idx] = 0.0f;\n"
        "        if (P.has_twi != 0u) tan_b[idx] = 0.0f;\n"
        "        if (P.has_d8 != 0u) dir_d8_out[idx] = 0u;\n"
        "        if (P.has_dinf != 0u) dir_dinf_out[idx] = -1.0f;\n"
        "        return;\n"
        "    }\n"
        "    float rx = P.cx / P.dmax, ry = P.cy / P.dmax, rdiag = hypot_safe(rx, ry);\n"
        "    float rdist[8] = {rx, rdiag, ry, rdiag, rx, rdiag, ry, rdiag};\n"
        "    if (P.kind == 0u) {\n"
        "        float best_s = 0.0f; uint best_d = 0u;\n"
        "        bool ovf_dz = false;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            float zn = dem[ulong(int(gid.y) + k_fd8_dy[k]) * ulong(P.W) + uint(int(gid.x) + k_fd8_dx[k])];\n"
        "            if (zc > zn && !isfinite(zc - zn)) { ovf_dz = true; break; }\n"
        "        }\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            float zn = dem[ulong(int(gid.y) + k_fd8_dy[k]) * ulong(P.W) + uint(int(gid.x) + k_fd8_dx[k])];\n"
        "            float dz = ovf_dz ? (0.5f * zc - 0.5f * zn) : (zc - zn);\n"
        "            if (dz > 0.0f) {\n"
        "                float s = dz / rdist[k];\n"
        "                if (s > best_s) { best_s = s; best_d = k + 1u; }\n"
        "            }\n"
        "        }\n"
        "        dir_pack[idx] = best_d;\n"
        "        if (P.has_twi != 0u) {\n"
        "            float tb = ovf_dz ? (best_s / (0.5f * P.dmax)) : (best_s / P.dmax);\n"
        "            tan_b[idx] = isfinite(tb) ? tb : FLT_MAX;\n"
        "        }\n"
        "        if (P.has_d8 != 0u) dir_d8_out[idx] = best_d;\n"
        "    } else {\n"
        "        float ang_xy = atan2(ry, rx), ang_yx = atan2(rx, ry);\n"
        "        float best_s = 0.0f, best_w1 = 0.0f, best_ang = -1.0f;\n"
        "        uint best_d1 = 0u, best_d2 = 0u;\n"
        "        bool ovf_dinf = false;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            float zn = dem[ulong(int(gid.y) + k_fd8_dy[k]) * ulong(P.W) + uint(int(gid.x) + k_fd8_dx[k])];\n"
        "            uint k2 = (k + 1u) & 7u;\n"
        "            float zn2 = dem[ulong(int(gid.y) + k_fd8_dy[k2]) * ulong(P.W) + uint(int(gid.x) + k_fd8_dx[k2])];\n"
        "            if (!isfinite(zc - zn) || !isfinite(zn - zn2)) { ovf_dinf = true; break; }\n"
        "        }\n"
        "        for (uint f = 0u; f < 8u; f++) {\n"
        "            uint kc = k_fdinf_card[f], kd = k_fdinf_diag[f];\n"
        "            float e1 = dem[ulong(int(gid.y) + k_fd8_dy[kc]) * ulong(P.W) + uint(int(gid.x) + k_fd8_dx[kc])];\n"
        "            float e2 = dem[ulong(int(gid.y) + k_fd8_dy[kd]) * ulong(P.W) + uint(int(gid.x) + k_fd8_dx[kd])];\n"
        "            float d1 = k_fdinf_cx[f] != 0u ? rx : ry;\n"
        "            float d2 = k_fdinf_cx[f] != 0u ? ry : rx;\n"
        "            float amax = k_fdinf_cx[f] != 0u ? ang_xy : ang_yx;\n"
        "            float dz1 = ovf_dinf ? (0.5f * zc - 0.5f * e1) : (zc - e1);\n"
        "            float dz2 = ovf_dinf ? (0.5f * e1 - 0.5f * e2) : (e1 - e2);\n"
        "            float dze = ovf_dinf ? (0.5f * zc - 0.5f * e2) : (zc - e2);\n"
        "            float s1 = dz1 / d1, s2 = dz2 / d2;\n"
        "            float fs = 0.0f, fr = 0.0f, fw1 = 0.0f; uint fd1 = 0u, fd2 = 0u;\n"
        "            if (s1 > 0.0f && s2 > 0.0f) {\n"
        "                float r = atan2(s2, s1);\n"
        "                if (r >= amax) { fs = dze / rdiag; fr = amax; fd1 = kd + 1u; fw1 = 1.0f; }\n"
        "                else {\n"
        "                    fs = hypot_safe(s1, s2); fr = r;\n"
        "                    float wd = r / amax;\n"
        "                    if (wd <= 0.0f) { fd1 = kc + 1u; fw1 = 1.0f; }\n"
        "                    else if (wd >= 1.0f) { fd1 = kd + 1u; fw1 = 1.0f; }\n"
        "                    else { fd1 = kc + 1u; fd2 = kd + 1u; fw1 = 1.0f - wd; }\n"
        "                }\n"
        "            } else {\n"
        "                float sc = zc > e1 ? (dz1 / d1) : 0.0f;\n"
        "                float sd = zc > e2 ? (dze / rdiag) : 0.0f;\n"
        "                if (sc >= sd && sc > 0.0f) { fs = sc; fr = 0.0f; fd1 = kc + 1u; fw1 = 1.0f; }\n"
        "                else if (sd > 0.0f) { fs = sd; fr = amax; fd1 = kd + 1u; fw1 = 1.0f; }\n"
        "            }\n"
        "            if (fs > best_s) {\n"
        "                best_s = fs; best_d1 = fd1; best_d2 = fd2; best_w1 = fw1;\n"
        "                float ang = k_fdinf_af[f] * TER_HALF_PI + k_fdinf_ac[f] * fr;\n"
        "                if (ang < 0.0f) ang += TER_TWO_PI;\n"
        "                if (ang >= TER_TWO_PI) ang = 0.0f;\n"
        "                best_ang = ang;\n"
        "            }\n"
        "        }\n"
        "        dir_pack[idx] = best_d1 | (best_d2 << 8);\n"
        "        w1_arr[idx] = best_w1;\n"
        "        if (P.has_twi != 0u) {\n"
        "            float tb = ovf_dinf ? (best_s / (0.5f * P.dmax)) : (best_s / P.dmax);\n"
        "            tan_b[idx] = isfinite(tb) ? tb : FLT_MAX;\n"
        "        }\n"
        "        if (P.has_dinf != 0u) dir_dinf_out[idx] = best_ang;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ter_flow_indeg(\n"
        "    device const uint *dir_pack [[buffer(0)]],\n"
        "    device uint *indeg [[buffer(1)]],\n"
        "    device uint *acc_raw [[buffer(2)]], // uint for D8, float bits for DINF\n"
        "    device uint *ext_acc0 [[buffer(3)]],\n"
        "    device uint *ext_dec0 [[buffer(4)]],\n"
        "    device uint *ext_acc1 [[buffer(5)]],\n"
        "    device uint *ext_dec1 [[buffer(6)]],\n"
        "    device uint *act_q [[buffer(7)]],\n"
        "    device uint *tile_queued [[buffer(8)]], // 2 * ntiles\n"
        "    device IndArgs *ind [[buffer(9)]],\n"
        "    device TerStat *stat [[buffer(10)]],\n"
        "    constant TerFlowP &P [[buffer(11)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x < P.W && gid.y < P.H) {\n"
        "        uint deg = 0u;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            int nx = int(gid.x) + k_fd8_dx[k], ny = int(gid.y) + k_fd8_dy[k];\n"
        "            if (nx < 0 || ny < 0 || uint(nx) >= P.W || uint(ny) >= P.H) continue;\n"
        "            uint opp = ((k + 4u) & 7u) + 1u;\n"
        "            uint pk = dir_pack[ulong(ny) * ulong(P.W) + uint(nx)];\n"
        "            if ((pk & 0xFFu) == opp || (pk >> 8) == opp) deg++;\n"
        "        }\n"
        "        ulong idx = ulong(gid.y) * ulong(P.W) + gid.x;\n"
        "        indeg[idx] = deg;\n"
        "        acc_raw[idx] = (P.kind == 0u) ? 1u : as_type<uint>(1.0f);\n"
        "        ext_acc0[idx] = 0u;\n"
        "        ext_dec0[idx] = 0u;\n"
        "        ext_acc1[idx] = 0u;\n"
        "        ext_dec1[idx] = 0u;\n"
        "        uint ntiles = P.ntx * P.nty;\n"
        "        if (idx < ulong(ntiles)) {\n"
        "            act_q[idx] = uint(idx);\n"
        "            tile_queued[idx] = 0u;\n"
        "            tile_queued[ntiles + idx] = 0u;\n"
        "        }\n"
        "        if (idx == 0u) {\n"
        "            uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "            ind[0] = {fl == 0u ? ntiles : 0u, 1u, 1u}; // active\n"
        "            ind[1] = {0u, 0u, 0u};                     // cnts[0] = next_act_cnt\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 16x16 tile (256 threads): ping-pong ext absorb + 1-barrier/wave s_any[3] SRAM push!\n"
        "kernel void ter_flow_tile_peel(\n"
        "    device const uint *dir_pack [[buffer(0)]],\n"
        "    device const float *w1_arr [[buffer(1)]],\n"
        "    device uint *g_indeg [[buffer(2)]],\n"
        "    device uint *g_acc [[buffer(3)]],\n"
        "    device uint *ext_acc_cur [[buffer(4)]],\n"
        "    device uint *ext_dec_cur [[buffer(5)]],\n"
        "    device atomic_uint *ext_acc_nxt [[buffer(6)]],\n"
        "    device atomic_uint *ext_dec_nxt [[buffer(7)]],\n"
        "    device const uint *cur_q [[buffer(8)]],\n"
        "    device uint *nxt_q [[buffer(9)]],\n"
        "    device uint *tq_cur [[buffer(10)]],\n"
        "    device atomic_uint *tq_nxt [[buffer(11)]],\n"
        "    device atomic_uint *cnts [[buffer(12)]],\n"
        "    device TerStat *stat [[buffer(13)]],\n"
        "    constant TerFlowP &P [[buffer(14)]],\n"
        "    uint2 lid2 [[thread_position_in_threadgroup]],\n"
        "    uint2 bid2 [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint tid = cur_q[bid2.x];\n"
        "    uint ty = tid / P.ntx, tx = tid - ty * P.ntx;\n"
        "    uint x0 = tx * 16u, y0 = ty * 16u;\n"
        "    uint lx = lid2.x, ly = lid2.y, lid = ly * 16u + lx;\n"
        "    uint gx = x0 + lx, gy = y0 + ly;\n"
        "    bool inb = (gx < P.W && gy < P.H);\n"
        "    ulong gidx = inb ? (ulong(gy) * ulong(P.W) + gx) : 0ul;\n"
        "    if (lid == 0u) tq_cur[tid] = 0u;\n"
        "\n"
        "    threadgroup atomic_uint s_deg[256], s_acc[256], s_any[3];\n"
        "    uint my_dir = 0u, my_dec = 0u;\n"
        "    float my_w1 = 1.0f;\n"
        "    bool rdy = false;\n"
        "    if (inb) {\n"
        "        uint deg = g_indeg[gidx];\n"
        "        uint acc = g_acc[gidx];\n"
        "        my_dec = ext_dec_cur[gidx];\n"
        "        if (my_dec > 0u) {\n"
        "            uint ea = ext_acc_cur[gidx];\n"
        "            ext_dec_cur[gidx] = 0u;\n"
        "            ext_acc_cur[gidx] = 0u;\n"
        "            deg -= my_dec;\n"
        "            if (P.kind == 0u) acc += ea;\n"
        "            else acc = as_type<uint>(as_type<float>(acc) + as_type<float>(ea));\n"
        "        }\n"
        "        my_dir = dir_pack[gidx];\n"
        "        if (P.kind == 1u) my_w1 = w1_arr[gidx];\n"
        "        rdy = (deg == 0u);\n"
        "        atomic_store_explicit(&s_deg[lid], rdy ? 0xFFFFFFFFu : deg, memory_order_relaxed);\n"
        "        atomic_store_explicit(&s_acc[lid], acc, memory_order_relaxed);\n"
        "    } else {\n"
        "        atomic_store_explicit(&s_deg[lid], 0xFFFFFFFFu, memory_order_relaxed);\n"
        "        atomic_store_explicit(&s_acc[lid], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    if (lid < 3u) atomic_store_explicit(&s_any[lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (rdy) atomic_store_explicit(&s_any[0], 1u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint it = 0u;\n"
        "    for (; it < 256u; it++) {\n"
        "        uint c0 = it % 3u;\n"
        "        uint c1 = (c0 == 2u) ? 0u : (c0 + 1u);\n"
        "        uint c2 = (c1 == 2u) ? 0u : (c1 + 1u);\n"
        "        if (atomic_load_explicit(&s_any[c0], memory_order_relaxed) == 0u) break;\n"
        "        if (lid == 0u) atomic_store_explicit(&s_any[c2], 0u, memory_order_relaxed);\n"
        "        if (rdy) {\n"
        "            uint my_acc = atomic_load_explicit(&s_acc[lid], memory_order_relaxed);\n"
        "            if (P.kind == 0u) {\n"
        "                uint d1 = my_dir & 0xFFu;\n"
        "                if (d1 != 0u) {\n"
        "                    uint k = d1 - 1u;\n"
        "                    int nlx = int(lx) + k_fd8_dx[k], nly = int(ly) + k_fd8_dy[k];\n"
        "                    if (nlx >= 0 && nlx < 16 && nly >= 0 && nly < 16) {\n"
        "                        uint nlid = uint(nly) * 16u + uint(nlx);\n"
        "                        atomic_fetch_add_explicit(&s_acc[nlid], my_acc, memory_order_relaxed);\n"
        "                        if (atomic_fetch_sub_explicit(&s_deg[nlid], 1u, memory_order_relaxed) == 1u) {\n"
        "                            atomic_store_explicit(&s_any[c1], 1u, memory_order_relaxed);\n"
        "                        }\n"
        "                    } else {\n"
        "                        uint vx = uint(int(gx) + k_fd8_dx[k]), vy = uint(int(gy) + k_fd8_dy[k]);\n"
        "                        ulong vidx = ulong(vy) * ulong(P.W) + vx;\n"
        "                        atomic_fetch_add_explicit(&ext_acc_nxt[vidx], my_acc, memory_order_relaxed);\n"
        "                        atomic_fetch_add_explicit(&ext_dec_nxt[vidx], 1u, memory_order_relaxed);\n"
        "                        uint vtid = (vy >> 4) * P.ntx + (vx >> 4);\n"
        "                        if (atomic_exchange_explicit(&tq_nxt[vtid], 1u, memory_order_relaxed) == 0u) {\n"
        "                            uint pos = atomic_fetch_add_explicit(&cnts[0], 1u, memory_order_relaxed);\n"
        "                            nxt_q[pos] = vtid;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            } else {\n"
        "                float my_af = as_type<float>(my_acc);\n"
        "                uint ds[2] = {my_dir & 0xFFu, my_dir >> 8};\n"
        "                float ws[2] = {my_w1, 1.0f - my_w1};\n"
        "                for (uint s = 0u; s < 2u; s++) {\n"
        "                    if (ds[s] == 0u) continue;\n"
        "                    uint k = ds[s] - 1u;\n"
        "                    float contrib = ws[s] * my_af;\n"
        "                    int nlx = int(lx) + k_fd8_dx[k], nly = int(ly) + k_fd8_dy[k];\n"
        "                    if (nlx >= 0 && nlx < 16 && nly >= 0 && nly < 16) {\n"
        "                        uint nlid = uint(nly) * 16u + uint(nlx);\n"
        "                        atomic_add_f32_tg(&s_acc[nlid], contrib);\n"
        "                        if (atomic_fetch_sub_explicit(&s_deg[nlid], 1u, memory_order_relaxed) == 1u) {\n"
        "                            atomic_store_explicit(&s_any[c1], 1u, memory_order_relaxed);\n"
        "                        }\n"
        "                    } else {\n"
        "                        uint vx = uint(int(gx) + k_fd8_dx[k]), vy = uint(int(gy) + k_fd8_dy[k]);\n"
        "                        ulong vidx = ulong(vy) * ulong(P.W) + vx;\n"
        "                        atomic_add_f32(&ext_acc_nxt[vidx], contrib);\n"
        "                        atomic_fetch_add_explicit(&ext_dec_nxt[vidx], 1u, memory_order_relaxed);\n"
        "                        uint vtid = (vy >> 4) * P.ntx + (vx >> 4);\n"
        "                        if (atomic_exchange_explicit(&tq_nxt[vtid], 1u, memory_order_relaxed) == 0u) {\n"
        "                            uint pos = atomic_fetch_add_explicit(&cnts[0], 1u, memory_order_relaxed);\n"
        "                            nxt_q[pos] = vtid;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        rdy = (atomic_load_explicit(&s_deg[lid], memory_order_relaxed) == 0u);\n"
        "        if (rdy) atomic_store_explicit(&s_deg[lid], 0xFFFFFFFFu, memory_order_relaxed);\n"
        "    }\n"
        "    if (inb && (it > 0u || my_dec > 0u)) {\n"
        "        g_indeg[gidx] = atomic_load_explicit(&s_deg[lid], memory_order_relaxed);\n"
        "        g_acc[gidx] = atomic_load_explicit(&s_acc[lid], memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ter_flow_set_act_ind(\n"
        "    device IndArgs *ind [[buffer(0)]],\n"
        "    device uint *cnts [[buffer(1)]],\n"
        "    device TerStat *stat [[buffer(2)]]) {\n"
        "    uint c = cnts[0];\n"
        "    cnts[0] = 0u;\n"
        "    ind[0] = {c, 1u, 1u};\n"
        "    atomic_store_explicit(&stat->active_rem, c, memory_order_relaxed);\n"
        "    if (c > 0u) atomic_fetch_add_explicit(&stat->iterations, 1u, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void ter_flow_finalize(\n"
        "    device const uint *dir_pack [[buffer(0)]],\n"
        "    device const uint *acc_raw [[buffer(1)]],\n"
        "    device const float *tan_b [[buffer(2)]],\n"
        "    device float *accum_out [[buffer(3)]],\n"
        "    device float *twi_out [[buffer(4)]],\n"
        "    device TerStat *stat [[buffer(5)]],\n"
        "    constant TerFlowP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    ulong N = ulong(P.H) * ulong(P.W);\n"
        "    if (ulong(gid) >= N) return;\n"
        "    float a = (P.kind == 0u) ? float(acc_raw[gid]) : as_type<float>(acc_raw[gid]);\n"
        "    accum_out[gid] = a;\n"
        "    if (P.has_twi != 0u) {\n"
        "        float tb = tan_b[gid];\n"
        "        if (!isfinite(tb) || tb < P.min_slope) tb = P.min_slope;\n"
        "        twi_out[gid] = log(a) + 0.5f * log(P.cx) + 0.5f * log(P.cy) - log(tb);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ter_flow_summary(\n"
        "    device const uint *dir_pack [[buffer(0)]],\n"
        "    device const float *accum_out [[buffer(1)]],\n"
        "    device TerStat *stat [[buffer(2)]],\n"
        "    device uint *sum_out [[buffer(3)]],\n"
        "    constant TerFlowP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    ulong N = ulong(P.H) * ulong(P.W);\n"
        "    float ls = 0.0f, lom = 0.0f, lpk = 0.0f; TerSsq lq = {0.0f, 0.0f};\n"
        "    uint loc = 0u;\n"
        "    if (fl == 0u) {\n"
        "        for (ulong i = lid; i < N; i += 256u) {\n"
        "            float a = accum_out[i];\n"
        "            if (dir_pack[i] == 0u) { loc++; lom += a; }\n"
        "            ls += a; lpk = max(lpk, a); lq = ssq_add(lq, a);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float ts[256], tom[256], tp[256];\n"
        "    threadgroup TerSsq tq[256]; threadgroup uint toc[256];\n"
        "    ts[lid] = ls; tom[lid] = lom; tp[lid] = lpk; tq[lid] = lq; toc[lid] = loc;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            ts[lid] += ts[lid + s]; tom[lid] += tom[lid + s];\n"
        "            tp[lid] = max(tp[lid], tp[lid + s]); tq[lid] = ssq_merge(tq[lid], tq[lid + s]);\n"
        "            toc[lid] += toc[lid + s];\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        stat->total = ts[0]; stat->aux = tom[0]; stat->ssq = tq[0]; stat->peak = tp[0];\n"
        "        atomic_store_explicit(&stat->counts[0], uint(N), memory_order_relaxed);\n"
        "        atomic_store_explicit(&stat->counts[1], toc[0], memory_order_relaxed);\n"
        "        uint iters = atomic_load_explicit(&stat->iterations, memory_order_relaxed) + 1u;\n"
        "        atomic_store_explicit(&stat->iterations, iters, memory_order_relaxed);\n"
        "        if (P.has_sum != 0u) write_summary(sum_out, fl, ts[0], tom[0], tp[0], uint(N), toc[0], 0u, 0u, iters, tq[0]);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 3:
// Op 5 Exact Hi-Z 3D Viewshed & Op 6 Balanced 2D BVH + 48-Bit Dekker PIP Join
// ---------------------------------------------------------------------------

static NSString *terrain_metal_source_part3(void)
{
    static const char src[] =
        "// ---------------- 5. Exact Hi-Z 3D Viewshed ----------------\n"
        "struct TerViewP {\n"
        "    uint H, W, K;\n"
        "    uint y0, y1, k0, k1;\n"
        "    float cx, cy, tgt_agl, R, ref_k;\n"
        "    uint use_curv, mode, has_clr, has_sum;\n"
        "    uint lh[4], lw[4];\n"
        "};\n"
        "struct ObsPrep { float ox, oy, z_obs, max_rad; uint oix, oiy, p0, p1; };\n"
        "\n"
        "static inline float dev_curv_drop(float d, uint use_c, float R, float rk) {\n"
        "    if (use_c == 0u || R <= 0.0f) return 0.0f;\n"
        "    return 0.5f * (1.0f - rk) * (d / R) * d;\n"
        "}\n"
        "\n"
        "kernel void ter_view_val_obs(\n"
        "    device const float *dem [[buffer(0)]],\n"
        "    device const float4 *obs [[buffer(1)]],\n"
        "    device ObsPrep *prep [[buffer(2)]],\n"
        "    device TerStat *stat [[buffer(3)]],\n"
        "    constant TerViewP &P [[buffer(4)]],\n"
        "    uint k [[thread_position_in_grid]]) {\n"
        "    if (k >= P.K) return;\n"
        "    float4 o = obs[k];\n"
        "    if (!isfinite(o.x) || !isfinite(o.y) || !isfinite(o.z) || !isfinite(o.w)) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, TER_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (o.x < 0.0f || o.x > float(P.W - 1u) || o.y < 0.0f || o.y > float(P.H - 1u) ||\n"
        "        o.z < 0.0f || o.w < 0.0f) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, TER_ST_RANGE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    uint x0 = min(uint(o.x), P.W - 1u), y0 = min(uint(o.y), P.H - 1u);\n"
        "    uint x1 = min(x0 + 1u, P.W - 1u), y1 = min(y0 + 1u, P.H - 1u);\n"
        "    float fx = clamp(o.x - float(x0), 0.0f, 1.0f);\n"
        "    float fy = clamp(o.y - float(y0), 0.0f, 1.0f);\n"
        "    float z00 = dem[ulong(y0) * ulong(P.W) + x0], z10 = dem[ulong(y0) * ulong(P.W) + x1];\n"
        "    float z01 = dem[ulong(y1) * ulong(P.W) + x0], z11 = dem[ulong(y1) * ulong(P.W) + x1];\n"
        "    float zg = (1.0f - fy) * ((1.0f - fx) * z00 + fx * z10) +\n"
        "               fy * ((1.0f - fx) * z01 + fx * z11);\n"
        "    float zo = zg + o.z;\n"
        "    if (!isfinite(zo)) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, TER_ST_RANGE, memory_order_relaxed);\n"
        "        zo = 0.0f;\n"
        "    }\n"
        "    uint ix = min(uint(floor(o.x + 0.5f)), P.W - 1u);\n"
        "    uint iy = min(uint(floor(o.y + 0.5f)), P.H - 1u);\n"
        "    prep[k] = {o.x, o.y, zo, o.w, ix, iy, 0u, 0u};\n"
        "}\n"
        "\n"
        "kernel void ter_view_hiz_down(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    constant uint4 &dims [[buffer(2)]], // {sh, sw, dh, dw}\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x >= dims.w || gid.y >= dims.z) return;\n"
        "    uint sy0 = gid.y << 1, sy1 = min(sy0 + 1u, dims.x - 1u);\n"
        "    uint sx0 = gid.x << 1, sx1 = min(sx0 + 1u, dims.y - 1u);\n"
        "    float m0 = max(src[ulong(sy0) * ulong(dims.y) + sx0], src[ulong(sy0) * ulong(dims.y) + sx1]);\n"
        "    float m1 = max(src[ulong(sy1) * ulong(dims.y) + sx0], src[ulong(sy1) * ulong(dims.y) + sx1]);\n"
        "    dst[ulong(gid.y) * ulong(dims.w) + gid.x] = max(m0, m1);\n"
        "}\n"
        "\n"
        "static inline int dev_view_ray(\n"
        "    device const float *dem, device const float *hiz3, constant TerViewP &P,\n"
        "    ObsPrep o, uint tx, uint ty, thread float &clr_out, thread uint &lfl) {\n"
        "    float dx_c = float(tx) - o.ox, dy_c = float(ty) - o.oy;\n"
        "    float dist_m = hypot_safe(dx_c * P.cx, dy_c * P.cy);\n"
        "    if (!isfinite(dist_m)) { lfl |= TER_ST_RANGE; clr_out = 0.0f; return 0; }\n"
        "    if (o.max_rad > 0.0f && dist_m > o.max_rad) { clr_out = 0.0f; return 0; }\n"
        "    float z_tgt = dem[ulong(ty) * ulong(P.W) + tx] + P.tgt_agl -\n"
        "                  dev_curv_drop(dist_m, P.use_curv, P.R, P.ref_k);\n"
        "    float dz_tgt = z_tgt - o.z_obs;\n"
        "    if (!isfinite(z_tgt) || !isfinite(dz_tgt)) { lfl |= TER_ST_RANGE; clr_out = 0.0f; return 0; }\n"
        "    uint n_steps = uint(ceil(max(fabs(dx_c), fabs(dy_c))));\n"
        "    if (n_steps <= 1u) { clr_out = dz_tgt; return 1; }\n"
        "    float inv_n = 1.0f / float(n_steps);\n"
        "    float csign = (P.use_curv != 0u && P.R > 0.0f) ? (1.0f - P.ref_k) : 0.0f;\n"
        "    float max_rat = -FLT_MAX;\n"
        "    int vis = 1;\n"
        "    uint lh3 = P.lh[3], lw3 = P.lw[3];\n"
        "    uint s = 1u;\n"
        "    while (s < n_steps) {\n"
        "        uint s_end = min(s + 15u, n_steps - 1u);\n"
        "        if (s_end - s >= 7u) {\n"
        "            float t0 = float(s) * inv_n, t1 = float(s_end) * inv_n;\n"
        "            float px0 = fma(t0, dx_c, o.ox), py0 = fma(t0, dy_c, o.oy);\n"
        "            float px1 = fma(t1, dx_c, o.ox), py1 = fma(t1, dy_c, o.oy);\n"
        "            uint ix0 = min(uint(floor(min(px0, px1) + 0.5f)), P.W - 1u);\n"
        "            uint ix1 = min(uint(floor(max(px0, px1) + 0.5f)), P.W - 1u);\n"
        "            uint iy0 = min(uint(floor(min(py0, py1) + 0.5f)), P.H - 1u);\n"
        "            uint iy1 = min(uint(floor(max(py0, py1) + 0.5f)), P.H - 1u);\n"
        "            uint bx0 = min(ix0 >> 4, lw3 - 1u), bx1 = min(ix1 >> 4, lw3 - 1u);\n"
        "            uint by0 = min(iy0 >> 4, lh3 - 1u), by1 = min(iy1 >> 4, lh3 - 1u);\n"
        "            float bmax = -FLT_MAX;\n"
        "            for (uint by = by0; by <= by1; by++) {\n"
        "                for (uint bx = bx0; bx <= bx1; bx++) {\n"
        "                    bmax = max(bmax, hiz3[ulong(by) * ulong(lw3) + bx]);\n"
        "                }\n"
        "            }\n"
        "            float d0 = t0 * dist_m, d1 = t1 * dist_m;\n"
        "            float cmin = csign >= 0.0f ? dev_curv_drop(d0, P.use_curv, P.R, P.ref_k)\n"
        "                                       : dev_curv_drop(d1, P.use_curv, P.R, P.ref_k);\n"
        "            float z_hi = bmax - cmin;\n"
        "            if (P.has_clr == 0u) {\n"
        "                if (z_hi <= o.z_obs + min(t0 * dz_tgt, t1 * dz_tgt)) { s = s_end + 1u; continue; }\n"
        "            } else if (max_rat > -0.5f * FLT_MAX) {\n"
        "                float dz_hi = z_hi - o.z_obs;\n"
        "                float ru = dz_hi >= 0.0f ? (dz_hi / t0) : (dz_hi / t1);\n"
        "                if (ru <= max_rat) { s = s_end + 1u; continue; }\n"
        "            }\n"
        "        }\n"
        "        for (uint k = s; k <= s_end; k++) {\n"
        "            float t = float(k) * inv_n;\n"
        "            uint ix = min(uint(floor(fma(t, dx_c, o.ox) + 0.5f)), P.W - 1u);\n"
        "            uint iy = min(uint(floor(fma(t, dy_c, o.oy) + 0.5f)), P.H - 1u);\n"
        "            if ((ix == o.oix && iy == o.oiy) || (ix == tx && iy == ty)) continue;\n"
        "            float z_s = dem[ulong(iy) * ulong(P.W) + ix] -\n"
        "                        dev_curv_drop(t * dist_m, P.use_curv, P.R, P.ref_k);\n"
        "            float dz_s = z_s - o.z_obs;\n"
        "            if (!isfinite(dz_s)) { lfl |= TER_ST_RANGE; vis = 0; break; }\n"
        "            if (P.has_clr == 0u) {\n"
        "                if (dz_s > t * dz_tgt) { vis = 0; break; }\n"
        "            } else {\n"
        "                max_rat = max(max_rat, dz_s / t);\n"
        "                if (dz_s > t * dz_tgt) vis = 0;\n"
        "            }\n"
        "        }\n"
        "        if (P.has_clr == 0u && vis == 0) break;\n"
        "        s = s_end + 1u;\n"
        "    }\n"
        "    if (P.has_clr != 0u) {\n"
        "        float c = (max_rat <= -0.5f * FLT_MAX) ? dz_tgt : (dz_tgt - max_rat);\n"
        "        if (!isfinite(c)) { lfl |= TER_ST_RANGE; c = 0.0f; }\n"
        "        clr_out = c;\n"
        "    }\n"
        "    return vis;\n"
        "}\n"
        "\n"
        "kernel void ter_view_raymarch(\n"
        "    device const float *dem [[buffer(0)]],\n"
        "    device const float *hiz3 [[buffer(1)]],\n"
        "    device const ObsPrep *prep [[buffer(2)]],\n"
        "    device float *vis_out [[buffer(3)]],\n"
        "    device float *clr_out [[buffer(4)]],\n"
        "    device TerStat *stat [[buffer(5)]],\n"
        "    constant TerViewP &P [[buffer(6)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint tx = gid.x, ty = P.y0 + gid.y;\n"
        "    if (tx >= P.W || ty >= P.y1) return;\n"
        "    uint lfl = 0u;\n"
        "    if (P.mode == 0u) {\n"
        "        uint cnt = 0u; float best_c = -FLT_MAX;\n"
        "        for (uint k = 0u; k < P.K; k++) {\n"
        "            float c = 0.0f;\n"
        "            cnt += uint(dev_view_ray(dem, hiz3, P, prep[k], tx, ty, c, lfl));\n"
        "            if (P.has_clr != 0u && c > best_c) best_c = c;\n"
        "        }\n"
        "        ulong idx = ulong(ty) * ulong(P.W) + tx;\n"
        "        vis_out[idx] = float(cnt);\n"
        "        if (P.has_clr != 0u) clr_out[idx] = best_c;\n"
        "    } else {\n"
        "        uint k = P.k0 + gid.z;\n"
        "        if (k >= P.k1) return;\n"
        "        float c = 0.0f;\n"
        "        int v = dev_view_ray(dem, hiz3, P, prep[k], tx, ty, c, lfl);\n"
        "        ulong idx = ulong(k) * ulong(P.H) * ulong(P.W) + ulong(ty) * ulong(P.W) + tx;\n"
        "        vis_out[idx] = float(v);\n"
        "        if (P.has_clr != 0u) clr_out[idx] = c;\n"
        "    }\n"
        "    if (lfl != 0u) atomic_fetch_or_explicit(&stat->status_flags, lfl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void ter_view_summary(\n"
        "    device const float *vis_out [[buffer(0)]],\n"
        "    device TerStat *stat [[buffer(1)]],\n"
        "    device uint *sum_out [[buffer(2)]],\n"
        "    constant TerViewP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    float ls = 0.0f, lpk = 0.0f; TerSsq lq = {0.0f, 0.0f}; uint lvc = 0u;\n"
        "    ulong ny = ulong(P.y1 - P.y0), nk = P.mode == 0u ? 1ul : ulong(P.k1 - P.k0);\n"
        "    ulong tot = nk * ny * ulong(P.W);\n"
        "    if (fl == 0u) {\n"
        "        ulong plane = ulong(P.H) * ulong(P.W);\n"
        "        for (ulong i = lid; i < tot; i += 256u) {\n"
        "            ulong lk = i / (ny * ulong(P.W));\n"
        "            ulong rem = i - lk * (ny * ulong(P.W));\n"
        "            ulong ly = rem / ulong(P.W), lx = rem - ly * ulong(P.W);\n"
        "            ulong idx = (P.mode == 0u ? 0ul : ulong(P.k0 + uint(lk)) * plane) +\n"
        "                        ulong(P.y0 + uint(ly)) * ulong(P.W) + lx;\n"
        "            float v = vis_out[idx];\n"
        "            if (v > 0.0f) lvc++;\n"
        "            ls += v; lpk = max(lpk, v); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float ts[256], tp[256]; threadgroup TerSsq tq[256]; threadgroup uint tvc[256];\n"
        "    ts[lid] = ls; tp[lid] = lpk; tq[lid] = lq; tvc[lid] = lvc;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) { ts[lid] += ts[lid+s]; tp[lid] = max(tp[lid], tp[lid+s]); tq[lid] = ssq_merge(tq[lid], tq[lid+s]); tvc[lid] += tvc[lid+s]; }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        stat->total = ts[0]; stat->aux = float(tvc[0]); stat->ssq = tq[0]; stat->peak = tp[0];\n"
        "        atomic_store_explicit(&stat->counts[0], uint(tot), memory_order_relaxed);\n"
        "        atomic_store_explicit(&stat->counts[1], tvc[0], memory_order_relaxed);\n"
        "        if (P.has_sum != 0u) write_summary(sum_out, fl, ts[0], float(tvc[0]), tp[0], uint(tot), tvc[0], 0u, 0u, 0u, tq[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 6. Balanced 2D BVH + 48-Bit Dekker PIP Join ----------------\n"
        "struct TerPipP {\n"
        "    uint n_pts, n_polys, n_rings, n_verts;\n"
        "    uint p0, p1, rule, bdy_in;\n"
        "    uint has_pro, has_hit, has_bb, has_sum;\n"
        "};\n"
        "struct Bvh2Node { float4 box; uint left, right, leaf_start, leaf_count; };\n"
        "struct MortonItem { uint code; uint poly_id; };\n"
        "\n"
        "static inline uint part1by1_u16_dev(uint x) {\n"
        "    x &= 0x0000FFFFu;\n"
        "    x = (x | (x << 8)) & 0x00FF00FFu;\n"
        "    x = (x | (x << 4)) & 0x0F0F0F0Fu;\n"
        "    x = (x | (x << 2)) & 0x33333333u;\n"
        "    x = (x | (x << 1)) & 0x55555555u;\n"
        "    return x;\n"
        "}\n"
        "\n"
        "kernel void ter_pip_val_verts(\n"
        "    device const float2 *verts [[buffer(0)]],\n"
        "    device const uint *ring_off [[buffer(1)]],\n"
        "    device const uint *poly_ring_off [[buffer(2)]],\n"
        "    device float4 *rbox [[buffer(3)]],\n"
        "    device TerStat *stat [[buffer(4)]],\n"
        "    constant TerPipP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < P.n_verts) {\n"
        "        float2 v = verts[gid];\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, TER_ST_NONFINITE, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    if (gid == 0u) {\n"
        "        if (ring_off[0] != 0u || ring_off[P.n_rings] != P.n_verts) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, TER_ST_RANGE, memory_order_relaxed);\n"
        "        }\n"
        "        if (P.has_pro != 0u) {\n"
        "            if (poly_ring_off[0] != 0u || poly_ring_off[P.n_polys] != P.n_rings) {\n"
        "                atomic_fetch_or_explicit(&stat->status_flags, TER_ST_RANGE, memory_order_relaxed);\n"
        "            }\n"
        "        } else if (P.n_rings != P.n_polys) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, TER_ST_RANGE, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    if (gid < P.n_rings) {\n"
        "        uint v0 = ring_off[gid], v1 = ring_off[gid + 1u];\n"
        "        if (v1 < v0 || v1 - v0 < 3u || v1 > P.n_verts) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, TER_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        float2 a = verts[v0]; float4 bb = float4(a.x, a.y, a.x, a.y);\n"
        "        for (uint i = v0 + 1u; i < v1; i++) {\n"
        "            float2 v = verts[i];\n"
        "            bb.xy = min(bb.xy, v); bb.zw = max(bb.zw, v);\n"
        "        }\n"
        "        rbox[gid] = bb;\n"
        "    }\n"
        "    if (P.has_pro != 0u && gid < P.n_polys) {\n"
        "        uint r0 = poly_ring_off[gid], r1 = poly_ring_off[gid + 1u];\n"
        "        if (r1 <= r0 || r1 > P.n_rings) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, TER_ST_RANGE, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Single-TG balanced Morton-sorted 2D BVH builder over polygons\n"
        "kernel void ter_pip_build_bvh(\n"
        "    device const float4 *rbox [[buffer(0)]],\n"
        "    device const uint *poly_ring_off [[buffer(1)]],\n"
        "    device float4 *pbox [[buffer(2)]],\n"
        "    device MortonItem *items [[buffer(3)]],\n"
        "    device Bvh2Node *nodes [[buffer(4)]],\n"
        "    device TerStat *stat [[buffer(5)]],\n"
        "    constant TerPipP &P [[buffer(6)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint NP = P.n_polys;\n"
        "    float4 lbb = float4(FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX);\n"
        "    for (uint p = lid; p < NP; p += 256u) {\n"
        "        uint r0 = P.has_pro != 0u ? poly_ring_off[p] : p;\n"
        "        uint r1 = P.has_pro != 0u ? poly_ring_off[p + 1u] : (p + 1u);\n"
        "        float4 b = rbox[r0];\n"
        "        for (uint r = r0 + 1u; r < r1; r++) {\n"
        "            float4 rb = rbox[r];\n"
        "            b.xy = min(b.xy, rb.xy); b.zw = max(b.zw, rb.zw);\n"
        "        }\n"
        "        pbox[p] = b;\n"
        "        float2 c = 0.5f * b.xy + 0.5f * b.zw;\n"
        "        lbb.xy = min(lbb.xy, c); lbb.zw = max(lbb.zw, c);\n"
        "    }\n"
        "    threadgroup float4 tbb[256];\n"
        "    tbb[lid] = lbb;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) { tbb[lid].xy = min(tbb[lid].xy, tbb[lid+s].xy); tbb[lid].zw = max(tbb[lid].zw, tbb[lid+s].zw); }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float4 gbb = tbb[0];\n"
        "    float hsx = 0.5f * gbb.z - 0.5f * gbb.x, hsy = 0.5f * gbb.w - 0.5f * gbb.y;\n"
        "    for (uint p = lid; p < NP; p += 256u) {\n"
        "        float4 b = pbox[p];\n"
        "        float2 c = 0.5f * b.xy + 0.5f * b.zw;\n"
        "        float tx = hsx > 0.0f ? ((0.5f * c.x - 0.5f * gbb.x) / hsx) : 0.0f;\n"
        "        float ty = hsy > 0.0f ? ((0.5f * c.y - 0.5f * gbb.y) / hsy) : 0.0f;\n"
        "        tx = clamp(isfinite(tx) ? tx : 0.0f, 0.0f, 1.0f);\n"
        "        ty = clamp(isfinite(ty) ? ty : 0.0f, 0.0f, 1.0f);\n"
        "        uint code = (part1by1_u16_dev(uint(ty * 65535.0f)) << 1) | part1by1_u16_dev(uint(tx * 65535.0f));\n"
        "        items[p] = {code, p};\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    // Exact parallel Batcher odd-even mergesort on items[0..NP)\n"
        "    for (uint p = 1u; p < NP; p <<= 1u) {\n"
        "        uint mask = ~(2u * p - 1u);\n"
        "        for (uint k = p; k >= 1u; k >>= 1u) {\n"
        "            uint off = (k == p) ? 0u : k;\n"
        "            for (uint i = off + lid; i + k < NP; i += 256u) {\n"
        "                if ((((i - off) & k) == 0u) && ((i & mask) == ((i + k) & mask))) {\n"
        "                    uint j = i + k;\n"
        "                    MortonItem a = items[i], b = items[j];\n"
        "                    if (b.code < a.code || (b.code == a.code && b.poly_id < a.poly_id)) {\n"
        "                        items[i] = b; items[j] = a;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "    // Iterative top-down balanced BVH build on thread 0 (tiny O(NP log NP), < 20 us)\n"
        "    if (lid == 0u) {\n"
        "        uint st_idx[64], st_lo[64], st_hi[64];\n"
        "        uint sp = 0u, n_nodes = 1u;\n"
        "        st_idx[0] = 0u; st_lo[0] = 0u; st_hi[0] = NP; sp = 1u;\n"
        "        while (sp > 0u) {\n"
        "            sp--;\n"
        "            uint ni = st_idx[sp], lo = st_lo[sp], hi = st_hi[sp];\n"
        "            float4 bb = pbox[items[lo].poly_id];\n"
        "            for (uint i = lo + 1u; i < hi; i++) {\n"
        "                float4 pb = pbox[items[i].poly_id];\n"
        "                bb.xy = min(bb.xy, pb.xy); bb.zw = max(bb.zw, pb.zw);\n"
        "            }\n"
        "            uint cnt = hi - lo;\n"
        "            if (cnt <= 4u || sp + 2u > 64u) {\n"
        "                nodes[ni] = {bb, 0xFFFFFFFFu, 0xFFFFFFFFu, lo, cnt};\n"
        "                continue;\n"
        "            }\n"
        "            uint mid = lo + (cnt >> 1);\n"
        "            uint c_lo = items[lo].code, c_hi = items[hi - 1u].code;\n"
        "            if (c_lo != c_hi) {\n"
        "                uint bit = 1u << (31u - clz(c_lo ^ c_hi));\n"
        "                uint l = lo, r = hi;\n"
        "                while (l < r) {\n"
        "                    uint m = l + ((r - l) >> 1);\n"
        "                    if ((items[m].code & bit) == 0u) l = m + 1u; else r = m;\n"
        "                }\n"
        "                if (l > lo && l < hi && (l - lo) >= (cnt >> 2) && (hi - l) >= (cnt >> 2)) mid = l;\n"
        "            }\n"
        "            uint lc = n_nodes++, rc = n_nodes++;\n"
        "            nodes[ni] = {bb, lc, rc, 0u, 0u};\n"
        "            st_idx[sp] = rc; st_lo[sp] = mid; st_hi[sp] = hi; sp++;\n"
        "            st_idx[sp] = lc; st_lo[sp] = lo;  st_hi[sp] = mid; sp++;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 48-bit exact Dekker orientation sign matching IEEE double bit-for-bit!\n"
        "static inline int dev_cross_sign(float ax, float ay, float bx, float by, float px, float py) {\n"
        "    float ux = bx - ax, uy = by - ay, vx = px - ax, vy = py - ay;\n"
        "    if (!isfinite(ux) || !isfinite(uy) || !isfinite(vx) || !isfinite(vy)) {\n"
        "        ux = 0.5f * bx - 0.5f * ax; uy = 0.5f * by - 0.5f * ay;\n"
        "        vx = 0.5f * px - 0.5f * ax; vy = 0.5f * py - 0.5f * ay;\n"
        "    }\n"
        "    float m = max(max(fabs(ux), fabs(uy)), max(fabs(vx), fabs(vy)));\n"
        "    if (m == 0.0f) return 0;\n"
        "    if (m < 1e-15f || m > 1e15f) { ux /= m; uy /= m; vx /= m; vy /= m; }\n"
        "    float p1 = ux * vy, e1 = fma(ux, vy, -p1);\n"
        "    float p2 = uy * vx, e2 = fma(uy, vx, -p2);\n"
        "    float d = (p1 - p2) + (e1 - e2);\n"
        "    return d > 0.0f ? 1 : (d < 0.0f ? -1 : 0);\n"
        "}\n"
        "\n"
        "static inline bool dev_pip_exact(\n"
        "    float px, float py, uint pid, device const float2 *verts,\n"
        "    device const uint *ring_off, device const uint *poly_ring_off,\n"
        "    device const float4 *rbox, constant TerPipP &P) {\n"
        "    uint r0 = P.has_pro != 0u ? poly_ring_off[pid] : pid;\n"
        "    uint r1 = P.has_pro != 0u ? poly_ring_off[pid + 1u] : (pid + 1u);\n"
        "    int wn = 0;\n"
        "    for (uint r = r0; r < r1; r++) {\n"
        "        float4 rb = rbox[r];\n"
        "        if (px < rb.x || px > rb.z || py < rb.y || py > rb.w) continue;\n"
        "        uint v0 = ring_off[r], v1 = ring_off[r + 1u];\n"
        "        float2 a = verts[v1 - 1u];\n"
        "        for (uint vi = v0; vi < v1; vi++) {\n"
        "            float2 b = verts[vi];\n"
        "            float ex0 = min(a.x, b.x), ex1 = max(a.x, b.x);\n"
        "            float ey0 = min(a.y, b.y), ey1 = max(a.y, b.y);\n"
        "            if (px >= ex0 && px <= ex1 && py >= ey0 && py <= ey1) {\n"
        "                int s = dev_cross_sign(a.x, a.y, b.x, b.y, px, py);\n"
        "                if (s == 0) return P.bdy_in != 0u;\n"
        "                if (a.y <= py) { if (b.y > py && s > 0) wn++; }\n"
        "                else           { if (b.y <= py && s < 0) wn--; }\n"
        "            } else if ((a.y <= py) != (b.y <= py)) {\n"
        "                int s = dev_cross_sign(a.x, a.y, b.x, b.y, px, py);\n"
        "                if (a.y <= py) { if (b.y > py && s > 0) wn++; }\n"
        "                else           { if (b.y <= py && s < 0) wn--; }\n"
        "            }\n"
        "            a = b;\n"
        "        }\n"
        "    }\n"
        "    return P.rule == 0u ? (wn != 0) : ((wn & 1) != 0);\n"
        "}\n"
        "\n"
        "kernel void ter_pip_query(\n"
        "    device const float2 *points [[buffer(0)]],\n"
        "    device const float2 *verts [[buffer(1)]],\n"
        "    device const uint *ring_off [[buffer(2)]],\n"
        "    device const uint *poly_ring_off [[buffer(3)]],\n"
        "    device const float4 *rbox [[buffer(4)]],\n"
        "    device const float4 *pbox [[buffer(5)]],\n"
        "    device const MortonItem *items [[buffer(6)]],\n"
        "    device const Bvh2Node *nodes [[buffer(7)]],\n"
        "    device int *poly_id_out [[buffer(8)]],\n"
        "    device uint *hit_cnt_out [[buffer(9)]],\n"
        "    device uint *bb_cnt_out [[buffer(10)]],\n"
        "    device TerStat *stat [[buffer(11)]],\n"
        "    constant TerPipP &P [[buffer(12)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint np = P.p1 - P.p0;\n"
        "    if (gid >= np) return;\n"
        "    uint idx = P.p0 + gid;\n"
        "    float2 pt = points[idx];\n"
        "    if (!isfinite(pt.x) || !isfinite(pt.y)) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, TER_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    int best_id = -1; uint hits = 0u, bbh = 0u;\n"
        "    uint stack[64]; uint sp = 1u; stack[0] = 0u;\n"
        "    while (sp > 0u) {\n"
        "        Bvh2Node nd = nodes[stack[--sp]];\n"
        "        if (pt.x < nd.box.x || pt.x > nd.box.z || pt.y < nd.box.y || pt.y > nd.box.w) continue;\n"
        "        if (nd.leaf_count > 0u) {\n"
        "            for (uint k = 0u; k < nd.leaf_count; k++) {\n"
        "                uint pid = items[nd.leaf_start + k].poly_id;\n"
        "                float4 pb = pbox[pid];\n"
        "                if (pt.x < pb.x || pt.x > pb.z || pt.y < pb.y || pt.y > pb.w) continue;\n"
        "                bbh++;\n"
        "                if (dev_pip_exact(pt.x, pt.y, pid, verts, ring_off, poly_ring_off, rbox, P)) {\n"
        "                    hits++;\n"
        "                    if (best_id < 0 || int(pid) < best_id) best_id = int(pid);\n"
        "                }\n"
        "            }\n"
        "        } else if (sp + 2u <= 64u) {\n"
        "            stack[sp++] = nd.right;\n"
        "            stack[sp++] = nd.left;\n"
        "        }\n"
        "    }\n"
        "    poly_id_out[idx] = best_id;\n"
        "    if (P.has_hit != 0u) hit_cnt_out[idx] = hits;\n"
        "    if (P.has_bb != 0u) bb_cnt_out[idx] = bbh;\n"
        "}\n"
        "\n"
        "kernel void ter_pip_summary(\n"
        "    device const int *poly_id_out [[buffer(0)]],\n"
        "    device const uint *hit_cnt_out [[buffer(1)]],\n"
        "    device const uint *bb_cnt_out [[buffer(2)]],\n"
        "    device TerStat *stat [[buffer(3)]],\n"
        "    device uint *sum_out [[buffer(4)]],\n"
        "    constant TerPipP &P [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    uint np = P.p1 - P.p0;\n"
        "    uint lin = 0u, lht = 0u, lbb = 0u;\n"
        "    if (fl == 0u) {\n"
        "        for (uint i = lid; i < np; i += 256u) {\n"
        "            uint idx = P.p0 + i;\n"
        "            if (poly_id_out[idx] >= 0) lin++;\n"
        "            if (P.has_hit != 0u) lht += hit_cnt_out[idx];\n"
        "            if (P.has_bb != 0u) lbb += bb_cnt_out[idx];\n"
        "        }\n"
        "    }\n"
        "    threadgroup uint tin[256], tht[256], tbb[256];\n"
        "    tin[lid] = lin; tht[lid] = lht; tbb[lid] = lbb;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) { tin[lid] += tin[lid+s]; tht[lid] += tht[lid+s]; tbb[lid] += tbb[lid+s]; }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        uint hits = P.has_hit != 0u ? tht[0] : tin[0];\n"
        "        stat->total = float(hits); stat->aux = float(tbb[0]); stat->peak = float(tin[0]);\n"
        "        atomic_store_explicit(&stat->counts[0], np, memory_order_relaxed);\n"
        "        atomic_store_explicit(&stat->counts[1], tin[0], memory_order_relaxed);\n"
        "        atomic_store_explicit(&stat->counts[2], hits, memory_order_relaxed);\n"
        "        atomic_store_explicit(&stat->counts[3], tbb[0], memory_order_relaxed);\n"
        "        if (P.has_sum != 0u) {\n"
        "            TerSsq zq = {0.0f, 0.0f};\n"
        "            write_summary(sum_out, fl, float(hits), float(tbb[0]), float(tin[0]), np, tin[0], hits, tbb[0], 0u, zq);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Pipeline Cache, Per-Slot MTLSharedEvent Scratch Pool & HETERO Tracker
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_DEM_VALIDATE,
    K_GEOD_PREP,
    K_GEOD_TILE,
    K_GEOD_SUMMARY,
    K_MORPH_TILED,
    K_MORPH_SUMMARY,
    K_FILL_VAL_INIT,
    K_FILL_SWEEP_COLS,
    K_FILL_SWEEP_ROWS_SG32,
    K_FILL_MARK_ALL,
    K_FILL_COMPACT,
    K_FILL_TILE_RELAX_SG32,
    K_FILL_SUMMARY,
    K_FLOW_VAL_DIR,
    K_FLOW_INDEG,
    K_FLOW_TILE_PEEL,
    K_FLOW_SET_ACT_IND,
    K_FLOW_FINALIZE,
    K_FLOW_SUMMARY,
    K_VIEW_VAL_OBS,
    K_VIEW_HIZ_DOWN,
    K_VIEW_RAYMARCH,
    K_VIEW_SUMMARY,
    K_PIP_VAL_VERTS,
    K_PIP_BUILD_BVH,
    K_PIP_QUERY,
    K_PIP_SUMMARY,
    K_COUNT
};

static const char *const k_ter_names[K_COUNT] = {
    "ter_zero_u32",          "ter_dem_validate",       "ter_geod_prep",
    "ter_geod_tile",         "ter_geod_summary",       "ter_morph_tiled",
    "ter_morph_summary",     "ter_fill_val_init",      "ter_fill_sweep_cols",
    "ter_fill_sweep_rows_sg32", "ter_fill_mark_all",   "ter_fill_compact",
    "ter_fill_tile_relax_sg32", "ter_fill_summary",    "ter_flow_val_dir",
    "ter_flow_indeg",        "ter_flow_tile_peel",     "ter_flow_set_act_ind",
    "ter_flow_finalize",     "ter_flow_summary",       "ter_view_val_obs",       "ter_view_hiz_down",
    "ter_view_raymarch",     "ter_view_summary",       "ter_pip_val_verts",
    "ter_pip_build_bvh",     "ter_pip_query",          "ter_pip_summary",
};

typedef struct ter_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct ter_gpu_cache *next;
} ter_gpu_cache;

static pthread_mutex_t g_ter_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static ter_gpu_cache *g_ter_cache_head = NULL;

static void clear_ter_cache(ter_gpu_cache *c)
{
    if (c == NULL) return;
    c->lib = nil;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
}

static ter_gpu_cache *get_ter_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_ter_cache_lock);
    for (ter_gpu_cache *p = g_ter_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_ter_cache_lock);
            return p;
        }
    }
    NSString *src = [[terrain_metal_source_part1()
        stringByAppendingString:terrain_metal_source_part2()]
        stringByAppendingString:terrain_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile terrain Metal library");
        pthread_mutex_unlock(&g_ter_cache_lock);
        return NULL;
    }
    ter_gpu_cache *node = (ter_gpu_cache *)calloc(1u, sizeof(ter_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating terrain GPU cache");
        pthread_mutex_unlock(&g_ter_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_ter_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing terrain Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build terrain compute pipeline");
            ok = 0;
            break;
        }
    }
    if (!ok) {
        clear_ter_cache(node);
        free(node);
        pthread_mutex_unlock(&g_ter_cache_lock);
        return NULL;
    }
    node->next = g_ter_cache_head;
    g_ter_cache_head = node;
    pthread_mutex_unlock(&g_ter_cache_lock);
    return node;
}

static inline int pso_fits(const ter_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const ter_gpu_cache *c, int k, uint32_t tg)
{
    return pso_fits(c, k, tg) && c->pso[k].threadExecutionWidth == 32u;
}

enum {
    SC_0 = 0, SC_1, SC_2, SC_3, SC_4, SC_5, SC_6, SC_7,
    SC_8, SC_9, SC_10, SC_11, SC_12, SC_DUMMY,
    SC_PRIV_COUNT
};
enum { SH_STAT = 0, SH_COUNT };

typedef struct ter_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} ter_need;

@interface BmTerrainScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmTerrainScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmTerrainScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmTerrainScratch *> *_free;
}
- (BmTerrainScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmTerrainScratch *)sc;
@end

@implementation BmTerrainScratchPool
- (instancetype)init
{
    if ((self = [super init]) != nil) {
        pthread_mutex_init(&_lock, NULL);
        _free = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmTerrainScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmTerrainScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmTerrainScratch *cand = _free[i];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            picked = cand;
            [_free removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (picked != nil) return picked;
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (ev == nil) return nil;
    BmTerrainScratch *sc = [[BmTerrainScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmTerrainScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < TER_POOL_KEEP) {
        [_free addObject:sc];
    } else {
        for (NSUInteger i = 0u; i < _free.count; i++) {
            if (_free[i].doneEvent.signaledValue >= _free[i].doneSig) {
                _free[i] = sc;
                break;
            }
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

static int sc_prepare(BmTerrainScratch *sc, id<MTLDevice> dev,
                      const ter_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > TER_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > TER_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        size_t sz = req > 64u ? req : 64u;
        if (sc->_priv[i] == nil || sc->_priv[i].length < sz) {
            sc->_priv[i] =
                [dev newBufferWithLength:sz
                                 options:MTLResourceStorageModePrivate];
            if (sc->_priv[i] == nil) return 0;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        size_t sz = req > 64u ? req : 64u;
        if (sc->_sh[i] == nil || sc->_sh[i].length < sz) {
            sc->_sh[i] =
                [dev newBufferWithLength:sz
                                 options:MTLResourceStorageModeShared];
            if (sc->_sh[i] == nil) return 0;
        }
    }
    return 1;
}

enum {
    HOP_GEOD = 0,
    HOP_MORPH = 1,
    HOP_VIEW = 2,
    HOP_PIP = 3,
    HOP_COUNT = 4
};
#define TER_HETERO_SLOTS 8u

typedef struct ter_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} ter_hetero_track;

struct bm_gpu_terrain {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    ter_gpu_cache *cache;
    BmTerrainScratchPool *pool;
    bm_terrain_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    ter_hetero_track tracks[HOP_COUNT][TER_HETERO_SLOTS];
    uint32_t next_evict[HOP_COUNT];
};

static pthread_mutex_t g_terrain_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static ter_gpu_cache *lazy_cache_build(bm_gpu_terrain *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    ter_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_terrain_build_lock);
    if (c->cache == NULL) {
        ter_gpu_cache *built = get_ter_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    ter_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_terrain_build_lock);
    return out;
}

static ter_gpu_cache *lazy_cache_get(const bm_gpu_terrain *ctx_in)
{
    return lazy_cache_build((bm_gpu_terrain *)ctx_in, NULL, 0u);
}

static inline uint64_t ter_shape_key(uint32_t op, uint64_t a, uint64_t b,
                                     uint64_t c, uint64_t d)
{
    uint64_t h = ((uint64_t)op + 1ull) * 0x9E3779B97F4A7C15ull;
    h ^= a * 0xBF58476D1CE4E5B9ull;
    h ^= (b + 0x94D049BB133111EBull + (h << 6) + (h >> 2));
    h ^= (c + 0x517CC1B727220A95ull + (h << 6) + (h >> 2));
    h ^= (d + 0xD6E8FEB86659FD93ull + (h << 6) + (h >> 2));
    h ^= h >> 31;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static ter_hetero_track *hetero_find_locked(bm_gpu_terrain *ctx, uint32_t op,
                                            uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < TER_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % TER_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    ter_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_terrain *ctx, uint32_t op, uint64_t key,
                                 double init_frac, int *is_probe_out)
{
    *is_probe_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    ter_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    uint32_t c = tr->calls++;
    double f = tr->frac;
    if (c == 0u) {
        *is_probe_out = 0;
        f = init_frac;
    } else if (c <= TER_HETERO_CAL_CALLS) {
        *is_probe_out = 1;
        f = (c == 1u) ? init_frac : tr->frac;
    } else if ((c & (TER_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (f <= 0.0) f = TER_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (c == TER_HETERO_ALONE_TICK) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_terrain *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    ter_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = tr->gpu_rate <= 0.0
                               ? r
                               : (1.0 - TER_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     TER_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (c_items > 0u && g_items == 0u) {
        if (tr->cpu_alone_ns <= 0.0 || wall_ns < tr->cpu_alone_ns * 0.9) {
            tr->cpu_alone_ns = wall_ns;
        } else {
            tr->cpu_alone_ns = 0.5 * tr->cpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)c_items / wall_ns;
            tr->cpu_rate = tr->cpu_rate <= 0.0
                               ? r
                               : (1.0 - TER_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     TER_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    double oh = (double)TER_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * TER_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * TER_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - TER_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           TER_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * TER_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * TER_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - TER_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           TER_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < TER_HETERO_MIN_FRAC) nf = 0.0;
        else if (nf > TER_HETERO_MAX_FRAC) nf = 1.0;
        if (tr->gpu_alone_ns > 0.0 && wall_ns > tr->gpu_alone_ns * 1.03) {
            nf = 1.0;
        }
        if (fabs(nf - tr->frac) >= TER_HETERO_HYSTERESIS || tr->frac <= 0.0 ||
            tr->frac >= 1.0) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static uint32_t choose_aligned_split(uint32_t total, double frac, uint64_t step)
{
    if (total <= 1u || step == 0ull || step >= (uint64_t)total) return 0u;
    if (frac <= 0.0 || frac >= 1.0) return 0u;
    uint64_t max_k = ((uint64_t)total - 1ull) / step;
    if (max_k == 0ull) return 0u;
    double raw = (frac * (double)total) / (double)step;
    uint64_t k = (uint64_t)(raw + 0.5);
    if (k < 1ull) k = 1ull;
    if (k > max_k) k = max_k;
    return (uint32_t)(k * step);
}

bm_status bm_gpu_terrain_create(void *device, void *queue,
                                bm_terrain_mode mode, bm_gpu_terrain **out,
                                char *message, size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_terrain_mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_msg(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
        }
        if (q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device mismatch");
            return BM_ERR_ARG;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "failed to create Metal queue");
                return BM_ERR_METAL;
            }
        }
        BmTerrainScratchPool *pool = [[BmTerrainScratchPool alloc] init];
        if (pool == nil) {
            set_msg(message, message_size, "failed to create scratch pool");
            return BM_ERR_MEMORY;
        }
        bm_gpu_terrain *ctx =
            (bm_gpu_terrain *)calloc(1u, sizeof(bm_gpu_terrain));
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory allocating context");
            return BM_ERR_MEMORY;
        }
        ctx->dev = dev;
        ctx->queue = q;
        ctx->pool = pool;
        ctx->mode = mode;
        ctx->split_override = 0.0f;
        pthread_mutex_init(&ctx->cal_lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_TERRAIN_CPU && mode != BM_TERRAIN_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_terrain_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_terrain_free(bm_gpu_terrain *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->cal_lock);
        ctx->pool = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_terrain_set_split(bm_gpu_terrain *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static inline int any_private_bufs(const bm_terrain_buf *bufs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (bufs[i].buf != NULL &&
            is_private_buf((__bridge id<MTLBuffer>)bufs[i].buf)) {
            return 1;
        }
    }
    return 0;
}

static inline void *shared_ptr(bm_terrain_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint8_t *)mb.contents + b.off;
}

static bm_status wait_cb_sc(id<MTLCommandBuffer> cb, BmTerrainScratch *sc,
                            int want_gpu_ts, double *gpu_ns_out)
{
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sc.doneSig) {
        if (bm_cpu_now_ns() - t0 > TER_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    if (want_gpu_ts) {
        [cb waitUntilCompleted];
        if (gpu_ns_out != NULL) {
            CFTimeInterval s = cb.GPUStartTime, e = cb.GPUEndTime;
            *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1.0e9 : 0.0;
        }
    } else if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc,
                         const ter_gpu_cache *c, id<MTLBuffer> buf,
                         size_t off, uint32_t n)
{
    if (n == 0u) return;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n length:sizeof(n) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, TER_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Composable Single-CB _encode Implementations (Ops 1-6)
// ---------------------------------------------------------------------------

// 1. Geodesic _encode
static bm_status encode_geod_internal(
    bm_gpu_terrain *ctx, id<MTLCommandBuffer> cb, bm_terrain_buf pts_a,
    bm_terrain_buf pts_b, bm_terrain_buf dist_out, bm_terrain_buf fwd_az_out,
    bm_terrain_buf back_az_out, bm_terrain_buf summary,
    const bm_terrain_geodesic_params *params, uint32_t r0, uint32_t r1,
    int want_summary, BmTerrainScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_terrain_geodesic_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> pa_b = (__bridge id<MTLBuffer>)pts_a.buf;
    id<MTLBuffer> pb_b = (__bridge id<MTLBuffer>)pts_b.buf;
    id<MTLBuffer> d_b = (__bridge id<MTLBuffer>)dist_out.buf;
    id<MTLBuffer> fa_b = (__bridge id<MTLBuffer>)fwd_az_out.buf;
    id<MTLBuffer> ba_b = (__bridge id<MTLBuffer>)back_az_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t mn_bytes = (size_t)params->m * params->n * 4u;
    if (!check_range(pa_b, pts_a.off, (size_t)params->m * 8u) ||
        !check_range(pb_b, pts_b.off, (size_t)params->n * 8u) ||
        !check_range(d_b, dist_out.off, mn_bytes)) {
        return BM_ERR_ARG;
    }
    if (fa_b != nil && !check_range(fa_b, fwd_az_out.off, mn_bytes)) {
        return BM_ERR_ARG;
    }
    if (ba_b != nil && !check_range(ba_b, back_az_out.off, mn_bytes)) {
        return BM_ERR_ARG;
    }
    if (sm_b != nil && !check_range(sm_b, summary.off, TER_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    ter_mtl_range outs[4] = {
        {d_b, dist_out.off, mn_bytes},
        {fa_b, fwd_az_out.off, fa_b != nil ? mn_bytes : 0u},
        {ba_b, back_az_out.off, ba_b != nil ? mn_bytes : 0u},
        {sm_b, summary.off, sm_b != nil ? TER_SUM_BYTES : 0u},
    };
    ter_mtl_range ins[2] = {
        {pa_b, pts_a.off, (size_t)params->m * 8u},
        {pb_b, pts_b.off, (size_t)params->n * 8u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    const ter_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TER_TG) || !pso_fits(c, K_GEOD_PREP, TER_TG) ||
        !pso_fits(c, K_GEOD_TILE, 256u) ||
        !pso_fits(c, K_GEOD_SUMMARY, TER_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t nr = r1 - r0;
    ter_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TerStatHost);
    need.priv[SC_0] = (size_t)(nr > 0u ? nr : 1u) * 24u;       // GeodPt ta
    need.priv[SC_1] = (size_t)params->n * 24u;                 // GeodPt tb
    need.priv[SC_DUMMY] = 64u;

    BmTerrainScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const double f = params->kind == BM_TERRAIN_GEOD_WGS84 ? params->flattening : 0.0;
    const double omf = 1.0 - f;
    TerGeodP gp = {
        params->m, params->n, r0, r1,
        (uint32_t)params->kind,
        params->max_iters == 0u ? 64u : params->max_iters,
        fa_b != nil ? 1u : 0u,
        ba_b != nil ? 1u : 0u,
        sm_b != nil ? 1u : 0u,
        0u,
        (float)params->semi_major,
        (float)f,
        (float)(params->semi_major * omf),
        (float)((f * (2.0 - f)) / (omf * omf)),
        (float)(f / (2.0 - f)),
        (float)omf,
    };

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                 (uint32_t)(sizeof(TerStatHost) / 4u));

    if (nr > 0u) {
        [enc setComputePipelineState:c->pso[K_GEOD_PREP]];
        [enc setBuffer:pa_b offset:pts_a.off atIndex:0];
        [enc setBuffer:pb_b offset:pts_b.off atIndex:1];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nr + params->n, TER_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_GEOD_TILE]];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
        [enc setBuffer:d_b offset:dist_out.off atIndex:2];
        [enc setBuffer:(fa_b != nil ? fa_b : sc->_priv[SC_DUMMY])
                offset:(fa_b != nil ? fwd_az_out.off : 0u)
               atIndex:3];
        [enc setBuffer:(ba_b != nil ? ba_b : sc->_priv[SC_DUMMY])
                offset:(ba_b != nil ? back_az_out.off : 0u)
               atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(params->n, 64u),
                                              div_up(nr, 16u), 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_GEOD_SUMMARY]];
        [enc setBuffer:d_b offset:dist_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_terrain_geodesic_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf pts_a, bm_terrain_buf pts_b,
    bm_terrain_buf dist_out, bm_terrain_buf fwd_az_out,
    bm_terrain_buf back_az_out, bm_terrain_buf summary,
    const bm_terrain_geodesic_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_geod_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, pts_a, pts_b, dist_out,
            fwd_az_out, back_az_out, summary, params, 0u, params->m, 0, NULL);
    }
}

// 2. Morphometry _encode
static bm_status encode_morph_internal(
    bm_gpu_terrain *ctx, id<MTLCommandBuffer> cb, bm_terrain_buf dem,
    bm_terrain_buf slope_out, bm_terrain_buf aspect_out,
    bm_terrain_buf plan_curv_out, bm_terrain_buf prof_curv_out,
    bm_terrain_buf mean_curv_out, bm_terrain_buf hillshade_out,
    bm_terrain_buf tri_out, bm_terrain_buf summary,
    const bm_terrain_morph_params *params, uint32_t y0, uint32_t y1,
    int want_summary, BmTerrainScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_terrain_morph_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> dm_b = (__bridge id<MTLBuffer>)dem.buf;
    id<MTLBuffer> ob[7] = {
        (__bridge id<MTLBuffer>)slope_out.buf,
        (__bridge id<MTLBuffer>)aspect_out.buf,
        (__bridge id<MTLBuffer>)plan_curv_out.buf,
        (__bridge id<MTLBuffer>)prof_curv_out.buf,
        (__bridge id<MTLBuffer>)mean_curv_out.buf,
        (__bridge id<MTLBuffer>)hillshade_out.buf,
        (__bridge id<MTLBuffer>)tri_out.buf,
    };
    size_t oo[7] = {slope_out.off,     aspect_out.off, plan_curv_out.off,
                    prof_curv_out.off, mean_curv_out.off, hillshade_out.off,
                    tri_out.off};
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t nb = (size_t)params->height * params->width * 4u;
    if (!check_range(dm_b, dem.off, nb)) return BM_ERR_ARG;
    uint32_t om = 0u;
    for (int i = 0; i < 7; i++) {
        if (ob[i] != nil) {
            if (!check_range(ob[i], oo[i], nb)) return BM_ERR_ARG;
            om |= (1u << i);
        }
    }
    if (om == 0u) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(sm_b, summary.off, TER_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    ter_mtl_range outs[8];
    for (int i = 0; i < 7; i++) {
        outs[i] = (ter_mtl_range){ob[i], oo[i], ob[i] != nil ? nb : 0u};
    }
    outs[7] = (ter_mtl_range){sm_b, summary.off, sm_b != nil ? TER_SUM_BYTES : 0u};
    ter_mtl_range ins[1] = {{dm_b, dem.off, nb}};
    if (check_mtl_overlaps(outs, 8u, ins, 1u)) return BM_ERR_ARG;

    const ter_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TER_TG) ||
        !pso_fits(c, K_DEM_VALIDATE, TER_TG) ||
        !pso_fits(c, K_MORPH_TILED, 256u) ||
        !pso_fits(c, K_MORPH_SUMMARY, TER_TG)) {
        return BM_ERR_METAL;
    }

    ter_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TerStatHost);
    need.priv[SC_DUMMY] = 64u;

    BmTerrainScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const int prim = ob[0] != nil ? 0 : ob[5] != nil ? 5 : ob[1] != nil ? 1 :
                     ob[2] != nil ? 2 : ob[3] != nil ? 3 : ob[4] != nil ? 4 : 6;
    TerMorphP mp;
    memset(&mp, 0, sizeof mp);
    mp.H = params->height;
    mp.W = params->width;
    mp.y0 = y0;
    mp.y1 = y1;
    mp.cx = params->cell_x;
    mp.cy = params->cell_y;
    mp.zf = params->z_factor;
    double alt = (double)params->sun_altitude_deg * TER_DEG2RAD;
    double az = (double)params->sun_azimuth_deg * TER_DEG2RAD;
    mp.sun_e = (float)(cos(alt) * sin(az));
    mp.sun_n = (float)(cos(alt) * cos(az));
    mp.sun_u = (float)sin(alt);
    static const double k_maz[4] = {225.0, 270.0, 315.0, 360.0};
    for (int k = 0; k < 4; k++) {
        double a = k_maz[k] * TER_DEG2RAD;
        mp.m_az[k] = (float)a;
        mp.m_se[k] = (float)(cos(alt) * sin(a));
        mp.m_sn[k] = (float)(cos(alt) * cos(a));
        mp.m_su[k] = (float)sin(alt);
    }
    mp.multidir = params->multidir_hillshade;
    mp.out_mask = om;
    mp.prim_out = (uint32_t)prim;
    mp.has_sum = sm_b != nil ? 1u : 0u;

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                 (uint32_t)(sizeof(TerStatHost) / 4u));

    if (y1 > y0) {
        uint32_t vy0 = y0 > 0u ? y0 - 1u : 0u;
        uint32_t vy1 = y1 < params->height ? y1 + 1u : params->height;
        uint32_t vrange[2] = {vy0 * params->width, (vy1 - vy0) * params->width};
        uint32_t vtg = div_up(vrange[1], TER_TG);
        if (vtg > 256u) vtg = 256u;
        [enc setComputePipelineState:c->pso[K_DEM_VALIDATE]];
        [enc setBuffer:dm_b offset:dem.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBytes:vrange length:sizeof(vrange) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(vtg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_MORPH_TILED]];
        [enc setBuffer:dm_b offset:dem.off atIndex:0];
        for (int i = 0; i < 7; i++) {
            [enc setBuffer:(ob[i] != nil ? ob[i] : sc->_priv[SC_DUMMY])
                    offset:(ob[i] != nil ? oo[i] : 0u)
                   atIndex:(NSUInteger)(1 + i)];
        }
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:8];
        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(params->width, 32u),
                                              div_up(y1 - y0, 8u), 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    }

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_MORPH_SUMMARY]];
        [enc setBuffer:ob[prim] offset:oo[prim] atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_terrain_morphometry_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf dem, bm_terrain_buf slope_out,
    bm_terrain_buf aspect_out, bm_terrain_buf plan_curv_out,
    bm_terrain_buf prof_curv_out, bm_terrain_buf mean_curv_out,
    bm_terrain_buf hillshade_out, bm_terrain_buf tri_out,
    bm_terrain_buf summary, const bm_terrain_morph_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_morph_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, dem, slope_out, aspect_out,
            plan_curv_out, prof_curv_out, mean_curv_out, hillshade_out, tri_out,
            summary, params, 0u, params->height, 0, NULL);
    }
}

// 3. Single-CB Fill Sinks _encode
static bm_status encode_fill_internal(
    bm_gpu_terrain *ctx, id<MTLCommandBuffer> cb, bm_terrain_buf dem,
    bm_terrain_buf filled_out, bm_terrain_buf summary,
    const bm_terrain_fill_params *params, int continuation,
    int want_summary, uint32_t pass_budget,
    BmTerrainScratch *reuse_sc, BmTerrainScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_terrain_fill_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> dm_b = (__bridge id<MTLBuffer>)dem.buf;
    id<MTLBuffer> fo_b = (__bridge id<MTLBuffer>)filled_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t H = params->height, W = params->width;
    const size_t nb = (size_t)H * W * 4u;
    if (!check_range(dm_b, dem.off, nb) ||
        !check_range(fo_b, filled_out.off, nb)) {
        return BM_ERR_ARG;
    }
    if (sm_b != nil && !check_range(sm_b, summary.off, TER_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    ter_mtl_range outs[2] = {
        {fo_b, filled_out.off, nb},
        {sm_b, summary.off, sm_b != nil ? TER_SUM_BYTES : 0u},
    };
    ter_mtl_range ins[1] = {{dm_b, dem.off, nb}};
    if (check_mtl_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

    const ter_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TER_TG) ||
        !pso_fits(c, K_FILL_VAL_INIT, 256u) ||
        !pso_fits_sg32(c, K_FILL_SWEEP_COLS, 64u) ||
        !pso_fits_sg32(c, K_FILL_SWEEP_ROWS_SG32, 32u) ||
        !pso_fits(c, K_FILL_MARK_ALL, TER_TG) ||
        !pso_fits(c, K_FILL_COMPACT, TER_TG) ||
        !pso_fits_sg32(c, K_FILL_TILE_RELAX_SG32, 256u) ||
        !pso_fits(c, K_FILL_SUMMARY, TER_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t ntx = div_up(W, 32u), nty = div_up(H, 32u);
    const uint32_t ntiles = ntx * nty;

    BmTerrainScratch *sc = reuse_sc;
    if (sc == nil) {
        ter_need need;
        memset(&need, 0, sizeof need);
        need.sh[SH_STAT] = sizeof(TerStatHost);
        need.priv[SC_0] = (size_t)ntiles * 4u;      // tile_mark
        need.priv[SC_1] = (size_t)ntiles * 16u;     // 4-color queues
        need.priv[SC_2] = 4u * 12u;                 // 4 IndArgs
        need.priv[SC_DUMMY] = 64u;

        sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        if (reuse_sc == nil) [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    TerFillP fp = {H, W, ntx, nty, params->epsilon, sm_b != nil ? 1u : 0u, 0u, 0u};

    if (!continuation) {
        enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                     (uint32_t)(sizeof(TerStatHost) / 4u));

        [enc setComputePipelineState:c->pso[K_FILL_VAL_INIT]];
        [enc setBuffer:dm_b offset:dem.off atIndex:0];
        [enc setBuffer:fo_b offset:filled_out.off atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:&fp length:sizeof(fp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(W, 16u), div_up(H, 16u), 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        // Coalesced 8-neighbor global sweeps settle >90% of DEM immediately
        [enc setComputePipelineState:c->pso[K_FILL_SWEEP_COLS]];
        [enc setBuffer:dm_b offset:dem.off atIndex:0];
        [enc setBuffer:fo_b offset:filled_out.off atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:&fp length:sizeof(fp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(W, 64u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_FILL_SWEEP_ROWS_SG32]];
        [enc setBuffer:dm_b offset:dem.off atIndex:0];
        [enc setBuffer:fo_b offset:filled_out.off atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:&fp length:sizeof(fp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(H, 32u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_FILL_MARK_ALL]];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
        [enc setBytes:&fp length:sizeof(fp) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(ntiles, TER_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];
    }

    uint32_t max_passes = pass_budget;
    for (uint32_t p = 0u; p < max_passes; p++) {
        if (!(continuation && p == 0u)) {
            [enc setComputePipelineState:c->pso[K_FILL_COMPACT]];
            [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
            [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];
        }

        [enc setComputePipelineState:c->pso[K_FILL_TILE_RELAX_SG32]];
        [enc setBuffer:dm_b offset:dem.off atIndex:0];
        [enc setBuffer:fo_b offset:filled_out.off atIndex:1];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBytes:&fp length:sizeof(fp) atIndex:5];
        for (uint32_t col = 0u; col < 4u; col++) {
            [enc setBytes:&col length:sizeof(col) atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_2]
                                   indirectBufferOffset:(NSUInteger)col * 12u
                                  threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
        }
    }

    // Final compact to check exact remaining active count
    [enc setComputePipelineState:c->pso[K_FILL_COMPACT]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_FILL_SUMMARY]];
        [enc setBuffer:dm_b offset:dem.off atIndex:0];
        [enc setBuffer:fo_b offset:filled_out.off atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u)
               atIndex:3];
        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else if (reuse_sc == nil) [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_terrain_fill_sinks_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf dem,
    bm_terrain_buf filled_out, bm_terrain_buf summary,
    const bm_terrain_fill_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        uint32_t ntx = div_up(params->width, 32u);
        uint32_t nty = div_up(params->height, 32u);
        uint32_t pb = params->max_sweeps > 0u ? params->max_sweeps
                                              : (ntx + nty + 24u);
        if (pb > 64u) pb = 64u;
        return encode_fill_internal(ctx, (__bridge id<MTLCommandBuffer>)cb, dem,
                                    filled_out, summary, params, 0, 0, pb, nil,
                                    NULL);
    }
}

// 4. Single-CB Flow Accumulation _encode
static bm_status encode_flow_internal(
    bm_gpu_terrain *ctx, id<MTLCommandBuffer> cb, bm_terrain_buf dem,
    bm_terrain_buf accum_out, bm_terrain_buf dir_d8_out,
    bm_terrain_buf dir_dinf_out, bm_terrain_buf twi_out, bm_terrain_buf summary,
    const bm_terrain_flow_params *params, int continuation, int want_summary,
    uint32_t pass_budget, BmTerrainScratch *reuse_sc,
    BmTerrainScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_terrain_flow_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> dm_b = (__bridge id<MTLBuffer>)dem.buf;
    id<MTLBuffer> ac_b = (__bridge id<MTLBuffer>)accum_out.buf;
    id<MTLBuffer> d8_b = (__bridge id<MTLBuffer>)dir_d8_out.buf;
    id<MTLBuffer> di_b = (__bridge id<MTLBuffer>)dir_dinf_out.buf;
    id<MTLBuffer> tw_b = (__bridge id<MTLBuffer>)twi_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    if (params->kind == BM_TERRAIN_FLOW_D8 && di_b != nil) return BM_ERR_ARG;
    if (params->kind == BM_TERRAIN_FLOW_DINF && d8_b != nil) return BM_ERR_ARG;

    const uint32_t H = params->height, W = params->width;
    const size_t N = (size_t)H * W;
    const size_t nb = N * 4u;
    if (!check_range(dm_b, dem.off, nb) ||
        !check_range(ac_b, accum_out.off, nb)) {
        return BM_ERR_ARG;
    }
    if (d8_b != nil && !check_range(d8_b, dir_d8_out.off, nb)) return BM_ERR_ARG;
    if (di_b != nil && !check_range(di_b, dir_dinf_out.off, nb)) return BM_ERR_ARG;
    if (tw_b != nil && !check_range(tw_b, twi_out.off, nb)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(sm_b, summary.off, TER_SUM_BYTES)) return BM_ERR_ARG;

    ter_mtl_range outs[5] = {
        {ac_b, accum_out.off, nb},
        {d8_b, dir_d8_out.off, d8_b != nil ? nb : 0u},
        {di_b, dir_dinf_out.off, di_b != nil ? nb : 0u},
        {tw_b, twi_out.off, tw_b != nil ? nb : 0u},
        {sm_b, summary.off, sm_b != nil ? TER_SUM_BYTES : 0u},
    };
    ter_mtl_range ins[1] = {{dm_b, dem.off, nb}};
    if (check_mtl_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;

    const ter_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TER_TG) ||
        !pso_fits(c, K_FLOW_VAL_DIR, 256u) ||
        !pso_fits(c, K_FLOW_INDEG, 256u) ||
        !pso_fits(c, K_FLOW_TILE_PEEL, 256u) ||
        !pso_fits(c, K_FLOW_SET_ACT_IND, 1u) ||
        !pso_fits(c, K_FLOW_FINALIZE, TER_TG) ||
        !pso_fits(c, K_FLOW_SUMMARY, TER_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t ntx = div_up(W, 16u), nty = div_up(H, 16u);
    const uint32_t ntiles = ntx * nty;

    BmTerrainScratch *sc = reuse_sc;
    if (sc == nil) {
        ter_need need;
        memset(&need, 0, sizeof need);
        need.sh[SH_STAT] = sizeof(TerStatHost);
        need.priv[SC_0] = nb;                                       // dir_pack
        need.priv[SC_1] = params->kind == BM_TERRAIN_FLOW_DINF ? nb : 64u; // w1
        need.priv[SC_2] = tw_b != nil ? nb : 64u;                   // tan_b
        need.priv[SC_3] = nb;                                       // indeg
        need.priv[SC_4] = nb;                                       // acc_raw
        need.priv[SC_5] = nb;                                       // ext_acc0
        need.priv[SC_6] = nb;                                       // ext_dec0
        need.priv[SC_7] = nb;                                       // ext_acc1
        need.priv[SC_8] = nb;                                       // ext_dec1
        need.priv[SC_9] = (size_t)ntiles * 4u;                      // act_q_a
        need.priv[SC_10] = (size_t)ntiles * 4u;                     // act_q_b
        need.priv[SC_11] = (size_t)ntiles * 8u;                     // tq[0..1]
        need.priv[SC_12] = 64u;                                     // ind + cnts
        need.priv[SC_DUMMY] = 64u;

        sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        if (reuse_sc == nil) [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    TerFlowP fp;
    memset(&fp, 0, sizeof fp);
    fp.H = H;
    fp.W = W;
    fp.ntx = ntx;
    fp.nty = nty;
    fp.cx = params->cell_x;
    fp.cy = params->cell_y;
    fp.dmax = fmaxf(params->cell_x, params->cell_y);
    fp.min_slope = params->min_slope;
    fp.kind = (uint32_t)params->kind;
    fp.has_d8 = d8_b != nil ? 1u : 0u;
    fp.has_dinf = di_b != nil ? 1u : 0u;
    fp.has_twi = tw_b != nil ? 1u : 0u;
    fp.has_sum = sm_b != nil ? 1u : 0u;

    if (!continuation) {
        enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                     (uint32_t)(sizeof(TerStatHost) / 4u));

        [enc setComputePipelineState:c->pso[K_FLOW_VAL_DIR]];
        [enc setBuffer:dm_b offset:dem.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:3];
        [enc setBuffer:(d8_b != nil ? d8_b : sc->_priv[SC_DUMMY])
                offset:(d8_b != nil ? dir_d8_out.off : 0u)
               atIndex:4];
        [enc setBuffer:(di_b != nil ? di_b : sc->_priv[SC_DUMMY])
                offset:(di_b != nil ? dir_dinf_out.off : 0u)
               atIndex:5];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
        [enc setBytes:&fp length:sizeof(fp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(W, 16u), div_up(H, 16u), 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        [enc setComputePipelineState:c->pso[K_FLOW_INDEG]];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:7];
        [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:8];
        [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:9];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:10];
        [enc setBytes:&fp length:sizeof(fp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(W, 16u), div_up(H, 16u), 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }

    // Even number of macro-passes so continuation always starts with active in SC_9 + ext0
    uint32_t max_passes = pass_budget;
    if ((max_passes & 1u) != 0u) max_passes++;
    const NSUInteger tq_stride = (NSUInteger)ntiles * 4u;

    for (uint32_t p = 0u; p < max_passes; p++) {
        uint32_t par = p & 1u;
        id<MTLBuffer> ea_cur = par == 0u ? sc->_priv[SC_5] : sc->_priv[SC_7];
        id<MTLBuffer> ed_cur = par == 0u ? sc->_priv[SC_6] : sc->_priv[SC_8];
        id<MTLBuffer> ea_nxt = par == 0u ? sc->_priv[SC_7] : sc->_priv[SC_5];
        id<MTLBuffer> ed_nxt = par == 0u ? sc->_priv[SC_8] : sc->_priv[SC_6];
        id<MTLBuffer> cur_q = par == 0u ? sc->_priv[SC_9] : sc->_priv[SC_10];
        id<MTLBuffer> nxt_q = par == 0u ? sc->_priv[SC_10] : sc->_priv[SC_9];
        NSUInteger tq_c_off = par == 0u ? 0u : tq_stride;
        NSUInteger tq_n_off = par == 0u ? tq_stride : 0u;

        [enc setComputePipelineState:c->pso[K_FLOW_TILE_PEEL]];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:3];
        [enc setBuffer:ea_cur offset:0 atIndex:4];
        [enc setBuffer:ed_cur offset:0 atIndex:5];
        [enc setBuffer:ea_nxt offset:0 atIndex:6];
        [enc setBuffer:ed_nxt offset:0 atIndex:7];
        [enc setBuffer:cur_q offset:0 atIndex:8];
        [enc setBuffer:nxt_q offset:0 atIndex:9];
        [enc setBuffer:sc->_priv[SC_11] offset:tq_c_off atIndex:10];
        [enc setBuffer:sc->_priv[SC_11] offset:tq_n_off atIndex:11];
        [enc setBuffer:sc->_priv[SC_12] offset:12u atIndex:12];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:13];
        [enc setBytes:&fp length:sizeof(fp) atIndex:14];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_12]
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        [enc setComputePipelineState:c->pso[K_FLOW_SET_ACT_IND]];
        [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_12] offset:12u atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_FLOW_FINALIZE]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
    [enc setBuffer:ac_b offset:accum_out.off atIndex:3];
    [enc setBuffer:(tw_b != nil ? tw_b : sc->_priv[SC_DUMMY])
            offset:(tw_b != nil ? twi_out.off : 0u)
           atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:&fp length:sizeof(fp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up((uint32_t)N, TER_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_FLOW_SUMMARY]];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
        [enc setBuffer:ac_b offset:accum_out.off atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u)
               atIndex:3];
        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else if (reuse_sc == nil) [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_terrain_flow_accum_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf dem, bm_terrain_buf accum_out,
    bm_terrain_buf dir_d8_out, bm_terrain_buf dir_dinf_out,
    bm_terrain_buf twi_out, bm_terrain_buf summary,
    const bm_terrain_flow_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        uint32_t ntx = div_up(params->width, 16u);
        uint32_t nty = div_up(params->height, 16u);
        uint32_t pb = (ntx + nty) * 2u + 16u;
        if (pb > 160u) pb = 160u;
        return encode_flow_internal(ctx, (__bridge id<MTLCommandBuffer>)cb, dem,
                                    accum_out, dir_d8_out, dir_dinf_out,
                                    twi_out, summary, params, 0, 0, pb, nil,
                                    NULL);
    }
}

// 5. Viewshed _encode
static bm_status encode_view_internal(
    bm_gpu_terrain *ctx, id<MTLCommandBuffer> cb, bm_terrain_buf dem,
    bm_terrain_buf observers, bm_terrain_buf vis_out,
    bm_terrain_buf clearance_out, bm_terrain_buf summary,
    const bm_terrain_viewshed_params *params, uint32_t y0, uint32_t y1,
    uint32_t k0, uint32_t k1, int want_summary, BmTerrainScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_terrain_viewshed_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> dm_b = (__bridge id<MTLBuffer>)dem.buf;
    id<MTLBuffer> ob_b = (__bridge id<MTLBuffer>)observers.buf;
    id<MTLBuffer> vi_b = (__bridge id<MTLBuffer>)vis_out.buf;
    id<MTLBuffer> cl_b = (__bridge id<MTLBuffer>)clearance_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t H = params->height, W = params->width, K = params->n_observers;
    const size_t dem_nb = (size_t)H * W * 4u;
    const size_t layers =
        params->view_mode == BM_TERRAIN_VIEW_PER_OBSERVER ? K : 1u;
    const size_t out_nb = layers * dem_nb;
    if (!check_range(dm_b, dem.off, dem_nb) ||
        !check_range(ob_b, observers.off, (size_t)K * 16u) ||
        !check_range(vi_b, vis_out.off, out_nb)) {
        return BM_ERR_ARG;
    }
    if (cl_b != nil && !check_range(cl_b, clearance_out.off, out_nb)) {
        return BM_ERR_ARG;
    }
    if (sm_b != nil && !check_range(sm_b, summary.off, TER_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    ter_mtl_range outs[3] = {
        {vi_b, vis_out.off, out_nb},
        {cl_b, clearance_out.off, cl_b != nil ? out_nb : 0u},
        {sm_b, summary.off, sm_b != nil ? TER_SUM_BYTES : 0u},
    };
    ter_mtl_range ins[2] = {
        {dm_b, dem.off, dem_nb},
        {ob_b, observers.off, (size_t)K * 16u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    const ter_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TER_TG) ||
        !pso_fits(c, K_DEM_VALIDATE, TER_TG) ||
        !pso_fits(c, K_VIEW_VAL_OBS, TER_TG) ||
        !pso_fits(c, K_VIEW_HIZ_DOWN, 256u) ||
        !pso_fits(c, K_VIEW_RAYMARCH, 256u) ||
        !pso_fits(c, K_VIEW_SUMMARY, TER_TG)) {
        return BM_ERR_METAL;
    }

    uint32_t lh[4], lw[4];
    uint32_t ph = H, pw = W;
    for (int l = 0; l < 4; l++) {
        ph = (ph + 1u) >> 1;
        pw = (pw + 1u) >> 1;
        lh[l] = ph;
        lw[l] = pw;
    }

    ter_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TerStatHost);
    need.priv[SC_0] = (size_t)K * 32u;              // ObsPrep
    need.priv[SC_1] = (size_t)lh[0] * lw[0] * 4u;   // hiz L0 (2x2)
    need.priv[SC_2] = (size_t)lh[1] * lw[1] * 4u;   // hiz L1 (4x4)
    need.priv[SC_3] = (size_t)lh[2] * lw[2] * 4u;   // hiz L2 (8x8)
    need.priv[SC_4] = (size_t)lh[3] * lw[3] * 4u;   // hiz L3 (16x16)
    need.priv[SC_DUMMY] = 64u;

    BmTerrainScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    TerViewP vp;
    memset(&vp, 0, sizeof vp);
    vp.H = H;
    vp.W = W;
    vp.K = K;
    vp.y0 = y0;
    vp.y1 = y1;
    vp.k0 = k0;
    vp.k1 = k1;
    vp.cx = params->cell_x;
    vp.cy = params->cell_y;
    vp.tgt_agl = params->target_height_agl;
    vp.R = params->earth_radius;
    vp.ref_k = params->refraction_coeff;
    vp.use_curv = params->use_curvature;
    vp.mode = (uint32_t)params->view_mode;
    vp.has_clr = cl_b != nil ? 1u : 0u;
    vp.has_sum = sm_b != nil ? 1u : 0u;
    for (int l = 0; l < 4; l++) {
        vp.lh[l] = lh[l];
        vp.lw[l] = lw[l];
    }

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                 (uint32_t)(sizeof(TerStatHost) / 4u));

    uint32_t vrange[2] = {0u, H * W};
    uint32_t vtg = div_up(H * W, TER_TG);
    if (vtg > 256u) vtg = 256u;
    [enc setComputePipelineState:c->pso[K_DEM_VALIDATE]];
    [enc setBuffer:dm_b offset:dem.off atIndex:0];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
    [enc setBytes:vrange length:sizeof(vrange) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(vtg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_VIEW_VAL_OBS]];
    [enc setBuffer:dm_b offset:dem.off atIndex:0];
    [enc setBuffer:ob_b offset:observers.off atIndex:1];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:2];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
    [enc setBytes:&vp length:sizeof(vp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(K, TER_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];

    if (y1 > y0 && k1 > k0) {
        [enc setComputePipelineState:c->pso[K_VIEW_HIZ_DOWN]];
        id<MTLBuffer> prev_b = dm_b;
        size_t prev_off = dem.off;
        uint32_t sh = H, sw = W;
        for (int l = 0; l < 4; l++) {
            uint32_t dims[4] = {sh, sw, lh[l], lw[l]};
            [enc setBuffer:prev_b offset:prev_off atIndex:0];
            [enc setBuffer:sc->_priv[SC_1 + l] offset:0 atIndex:1];
            [enc setBytes:dims length:sizeof(dims) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(lw[l], 16u),
                                                  div_up(lh[l], 16u), 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            prev_b = sc->_priv[SC_1 + l];
            prev_off = 0u;
            sh = lh[l];
            sw = lw[l];
        }

        [enc setComputePipelineState:c->pso[K_VIEW_RAYMARCH]];
        [enc setBuffer:dm_b offset:dem.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:2];
        [enc setBuffer:vi_b offset:vis_out.off atIndex:3];
        [enc setBuffer:(cl_b != nil ? cl_b : sc->_priv[SC_DUMMY])
                offset:(cl_b != nil ? clearance_out.off : 0u)
               atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
        [enc setBytes:&vp length:sizeof(vp) atIndex:6];
        uint32_t gz = params->view_mode == BM_TERRAIN_VIEW_PER_OBSERVER
                          ? (k1 - k0)
                          : 1u;
        [enc dispatchThreadgroups:MTLSizeMake(div_up(W, 16u),
                                              div_up(y1 - y0, 16u), gz)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_VIEW_SUMMARY]];
        [enc setBuffer:vi_b offset:vis_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&vp length:sizeof(vp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_terrain_viewshed_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf dem, bm_terrain_buf observers,
    bm_terrain_buf vis_out, bm_terrain_buf clearance_out,
    bm_terrain_buf summary, const bm_terrain_viewshed_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_view_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, dem, observers, vis_out,
            clearance_out, summary, params, 0u, params->height, 0u,
            params->n_observers, 0, NULL);
    }
}

// 6. PIP Join _encode
static bm_status encode_pip_internal(
    bm_gpu_terrain *ctx, id<MTLCommandBuffer> cb, bm_terrain_buf points,
    bm_terrain_buf poly_verts, bm_terrain_buf ring_offsets,
    bm_terrain_buf poly_ring_offsets, bm_terrain_buf poly_id_out,
    bm_terrain_buf hit_count_out, bm_terrain_buf bbox_hit_count_out,
    bm_terrain_buf summary, const bm_terrain_pip_params *params, uint32_t p0,
    uint32_t p1, int want_summary, BmTerrainScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_terrain_pip_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> pt_b = (__bridge id<MTLBuffer>)points.buf;
    id<MTLBuffer> pv_b = (__bridge id<MTLBuffer>)poly_verts.buf;
    id<MTLBuffer> ro_b = (__bridge id<MTLBuffer>)ring_offsets.buf;
    id<MTLBuffer> pro_b = (__bridge id<MTLBuffer>)poly_ring_offsets.buf;
    id<MTLBuffer> pid_b = (__bridge id<MTLBuffer>)poly_id_out.buf;
    id<MTLBuffer> hc_b = (__bridge id<MTLBuffer>)hit_count_out.buf;
    id<MTLBuffer> bb_b = (__bridge id<MTLBuffer>)bbox_hit_count_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t npts = params->n_points;
    const size_t pro_len = pro_b != nil ? ((size_t)params->n_polys + 1u) * 4u : 0u;
    if (!check_range(pt_b, points.off, npts * 8u) ||
        !check_range(pv_b, poly_verts.off, (size_t)params->n_verts * 8u) ||
        !check_range(ro_b, ring_offsets.off, ((size_t)params->n_rings + 1u) * 4u) ||
        !check_range(pid_b, poly_id_out.off, npts * 4u)) {
        return BM_ERR_ARG;
    }
    if (pro_b != nil && !check_range(pro_b, poly_ring_offsets.off, pro_len)) {
        return BM_ERR_ARG;
    }
    if (hc_b != nil && !check_range(hc_b, hit_count_out.off, npts * 4u)) {
        return BM_ERR_ARG;
    }
    if (bb_b != nil && !check_range(bb_b, bbox_hit_count_out.off, npts * 4u)) {
        return BM_ERR_ARG;
    }
    if (sm_b != nil && !check_range(sm_b, summary.off, TER_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    ter_mtl_range outs[4] = {
        {pid_b, poly_id_out.off, npts * 4u},
        {hc_b, hit_count_out.off, hc_b != nil ? npts * 4u : 0u},
        {bb_b, bbox_hit_count_out.off, bb_b != nil ? npts * 4u : 0u},
        {sm_b, summary.off, sm_b != nil ? TER_SUM_BYTES : 0u},
    };
    ter_mtl_range ins[4] = {
        {pt_b, points.off, npts * 8u},
        {pv_b, poly_verts.off, (size_t)params->n_verts * 8u},
        {ro_b, ring_offsets.off, ((size_t)params->n_rings + 1u) * 4u},
        {pro_b, poly_ring_offsets.off, pro_len},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    const ter_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TER_TG) ||
        !pso_fits(c, K_PIP_VAL_VERTS, TER_TG) ||
        !pso_fits(c, K_PIP_BUILD_BVH, TER_TG) ||
        !pso_fits(c, K_PIP_QUERY, TER_TG) ||
        !pso_fits(c, K_PIP_SUMMARY, TER_TG)) {
        return BM_ERR_METAL;
    }

    ter_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TerStatHost);
    need.priv[SC_0] = (size_t)params->n_rings * 16u;               // rbox
    need.priv[SC_1] = (size_t)params->n_polys * 16u;               // pbox
    need.priv[SC_2] = (size_t)params->n_polys * 8u;                // MortonItem
    need.priv[SC_3] = (size_t)(2u * params->n_polys + 1u) * 32u;   // Bvh2Node
    need.priv[SC_DUMMY] = 64u;

    BmTerrainScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    TerPipP pp = {
        params->n_points,
        params->n_polys,
        params->n_rings,
        params->n_verts,
        p0,
        p1,
        (uint32_t)params->rule,
        params->boundary_inside,
        pro_b != nil ? 1u : 0u,
        hc_b != nil ? 1u : 0u,
        bb_b != nil ? 1u : 0u,
        sm_b != nil ? 1u : 0u,
    };

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u,
                 (uint32_t)(sizeof(TerStatHost) / 4u));

    uint32_t val_n = params->n_verts > params->n_rings ? params->n_verts : params->n_rings;
    if (params->n_polys > val_n) val_n = params->n_polys;
    [enc setComputePipelineState:c->pso[K_PIP_VAL_VERTS]];
    [enc setBuffer:pv_b offset:poly_verts.off atIndex:0];
    [enc setBuffer:ro_b offset:ring_offsets.off atIndex:1];
    [enc setBuffer:(pro_b != nil ? pro_b : sc->_priv[SC_DUMMY])
            offset:(pro_b != nil ? poly_ring_offsets.off : 0u)
           atIndex:2];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:3];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
    [enc setBytes:&pp length:sizeof(pp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(val_n, TER_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_PIP_BUILD_BVH]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:(pro_b != nil ? pro_b : sc->_priv[SC_DUMMY])
            offset:(pro_b != nil ? poly_ring_offsets.off : 0u)
           atIndex:1];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:&pp length:sizeof(pp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];

    if (p1 > p0) {
        [enc setComputePipelineState:c->pso[K_PIP_QUERY]];
        [enc setBuffer:pt_b offset:points.off atIndex:0];
        [enc setBuffer:pv_b offset:poly_verts.off atIndex:1];
        [enc setBuffer:ro_b offset:ring_offsets.off atIndex:2];
        [enc setBuffer:(pro_b != nil ? pro_b : sc->_priv[SC_DUMMY])
                offset:(pro_b != nil ? poly_ring_offsets.off : 0u)
               atIndex:3];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:7];
        [enc setBuffer:pid_b offset:poly_id_out.off atIndex:8];
        [enc setBuffer:(hc_b != nil ? hc_b : sc->_priv[SC_DUMMY])
                offset:(hc_b != nil ? hit_count_out.off : 0u)
               atIndex:9];
        [enc setBuffer:(bb_b != nil ? bb_b : sc->_priv[SC_DUMMY])
                offset:(bb_b != nil ? bbox_hit_count_out.off : 0u)
               atIndex:10];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:11];
        [enc setBytes:&pp length:sizeof(pp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(p1 - p0, TER_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];
    }

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_PIP_SUMMARY]];
        [enc setBuffer:pid_b offset:poly_id_out.off atIndex:0];
        [enc setBuffer:(hc_b != nil ? hc_b : sc->_priv[SC_DUMMY])
                offset:(hc_b != nil ? hit_count_out.off : 0u)
               atIndex:1];
        [enc setBuffer:(bb_b != nil ? bb_b : sc->_priv[SC_DUMMY])
                offset:(bb_b != nil ? bbox_hit_count_out.off : 0u)
               atIndex:2];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u)
               atIndex:4];
        [enc setBytes:&pp length:sizeof(pp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TER_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_terrain_pip_join_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf points,
    bm_terrain_buf poly_verts, bm_terrain_buf ring_offsets,
    bm_terrain_buf poly_ring_offsets, bm_terrain_buf poly_id_out,
    bm_terrain_buf hit_count_out, bm_terrain_buf bbox_hit_count_out,
    bm_terrain_buf summary, const bm_terrain_pip_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_pip_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, points, poly_verts,
            ring_offsets, poly_ring_offsets, poly_id_out, hit_count_out,
            bbox_hit_count_out, summary, params, 0u, params->n_points, 0, NULL);
    }
}

// ---------------------------------------------------------------------------
// Synchronous GPU & Whole-Machine (HETERO / AUTO / CPU) Entry Points (Ops 1-6)
// ---------------------------------------------------------------------------

// 1. Synchronous Geodesic (with BM_TERRAIN_HETERO row split)
bm_status bm_gpu_terrain_geodesic_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf pts_a, bm_terrain_buf pts_b,
    bm_terrain_buf dist_out, bm_terrain_buf fwd_az_out,
    bm_terrain_buf back_az_out, const bm_terrain_geodesic_params *params,
    bm_terrain_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_terrain_geodesic_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_terrain_buf active[5] = {pts_a, pts_b, dist_out, fwd_az_out,
                                    back_az_out};
        int has_priv = any_private_bufs(active, 5u);
        if ((ctx->mode == BM_TERRAIN_CPU || ctx->mode == BM_TERRAIN_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        const size_t mn = (size_t)params->m * params->n;
        const size_t mn_b = mn * 4u;
        if (!check_range((__bridge id<MTLBuffer>)pts_a.buf, pts_a.off,
                         (size_t)params->m * 8u) ||
            !check_range((__bridge id<MTLBuffer>)pts_b.buf, pts_b.off,
                         (size_t)params->n * 8u) ||
            !check_range((__bridge id<MTLBuffer>)dist_out.buf, dist_out.off,
                         mn_b)) {
            return BM_ERR_ARG;
        }
        if (fwd_az_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)fwd_az_out.buf, fwd_az_out.off,
                         mn_b)) {
            return BM_ERR_ARG;
        }
        if (back_az_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)back_az_out.buf,
                         back_az_out.off, mn_b)) {
            return BM_ERR_ARG;
        }
        ter_mtl_range outs[3] = {
            {(__bridge id<MTLBuffer>)dist_out.buf, dist_out.off, mn_b},
            {(__bridge id<MTLBuffer>)fwd_az_out.buf, fwd_az_out.off,
             fwd_az_out.buf != NULL ? mn_b : 0u},
            {(__bridge id<MTLBuffer>)back_az_out.buf, back_az_out.off,
             back_az_out.buf != NULL ? mn_b : 0u},
        };
        ter_mtl_range ins[2] = {
            {(__bridge id<MTLBuffer>)pts_a.buf, pts_a.off, (size_t)params->m * 8u},
            {(__bridge id<MTLBuffer>)pts_b.buf, pts_b.off, (size_t)params->n * 8u},
        };
        if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

        bm_terrain_mode eff = ctx->mode;
        if (eff == BM_TERRAIN_AUTO) {
            if (has_priv) eff = BM_TERRAIN_GPU;
            else if (mn >= 262144u && params->m >= 64u) eff = BM_TERRAIN_HETERO;
            else if (mn >= 16384u) eff = BM_TERRAIN_GPU;
            else eff = BM_TERRAIN_CPU;
        }
        if (eff == BM_TERRAIN_CPU) {
            return bm_cpu_terrain_geodesic_f32(
                (const float *)shared_ptr(pts_a),
                (const float *)shared_ptr(pts_b),
                (float *)shared_ptr(dist_out), (float *)shared_ptr(fwd_az_out),
                (float *)shared_ptr(back_az_out), params, info);
        }

        uint64_t key = ter_shape_key(
            HOP_GEOD, params->m, params->n, (uint64_t)params->kind,
            ((fwd_az_out.buf != NULL ? 1ull : 0ull) |
             (back_az_out.buf != NULL ? 2ull : 0ull)));

        if (eff == BM_TERRAIN_HETERO) {
            uint64_t step = cacheline_step_u64((uint64_t)params->n * 4ull);
            int is_probe = 0;
            double frac = hetero_choose_frac(ctx, HOP_GEOD, key, 0.84, &is_probe);
            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_terrain_geodesic_f32(
                    (const float *)shared_ptr(pts_a),
                    (const float *)shared_ptr(pts_b),
                    (float *)shared_ptr(dist_out),
                    (float *)shared_ptr(fwd_az_out),
                    (float *)shared_ptr(back_az_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_GEOD, key, 0u, params->m, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.84);
                }
                return st;
            }
            uint32_t split = choose_aligned_split(params->m, frac, step);
            if (split > 0u && split < params->m) {
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmTerrainScratch *sc = nil;
                bm_terrain_buf no_sum = {NULL, 0u};
                st = encode_geod_internal(
                    ctx, cb, pts_a, pts_b, dist_out, fwd_az_out, back_az_out,
                    no_sum, params, 0u, split, info != NULL, &sc);
                if (st != BM_OK) return st;
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                double cs = 0.0, csc = 0.0, css = 0.0, cpk = 0.0;
                bm_status cst = bm_terrain_cpu_geodesic_range(
                    (const float *)shared_ptr(pts_a),
                    (const float *)shared_ptr(pts_b),
                    (float *)shared_ptr(dist_out),
                    (float *)shared_ptr(fwd_az_out),
                    (float *)shared_ptr(back_az_out), params, split, params->m,
                    &cs, &csc, &css, &cpk);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                bm_status wst =
                    wait_cb_sc(cb, sc, info != NULL || is_probe != 0, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                TerStatHost stat =
                    *(const TerStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, HOP_GEOD, key, split, params->m - split,
                                  gpu_ns + 40000.0, (double)(tc1 - tc0),
                                  (double)(tw1 - tw0), 0.84);
                }
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = params->m - split;
                    info->counts[0] = (uint32_t)mn;
                    info->total_value = (double)stat.total + cs;
                    info->output_peak =
                        (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->aux_value = info->output_peak;
                    info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss,
                                                     csc, css, mn);
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTerrainScratch *sc = nil;
        bm_terrain_buf no_sum = {NULL, 0u};
        st = encode_geod_internal(ctx, cb, pts_a, pts_b, dist_out, fwd_az_out,
                                  back_az_out, no_sum, params, 0u, params->m,
                                  info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TerStatHost stat = *(const TerStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_TERRAIN_HETERO) {
            hetero_record(ctx, HOP_GEOD, key, params->m, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.84);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->m;
            info->counts[0] = (uint32_t)mn;
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_rms =
                merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, 0.0, 0.0, mn);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 2. Synchronous Morphometry (with BM_TERRAIN_HETERO row split)
bm_status bm_gpu_terrain_morphometry_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf dem, bm_terrain_buf slope_out,
    bm_terrain_buf aspect_out, bm_terrain_buf plan_curv_out,
    bm_terrain_buf prof_curv_out, bm_terrain_buf mean_curv_out,
    bm_terrain_buf hillshade_out, bm_terrain_buf tri_out,
    const bm_terrain_morph_params *params, bm_terrain_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_terrain_morph_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_terrain_buf active[8] = {dem,           slope_out,     aspect_out,
                                    plan_curv_out, prof_curv_out, mean_curv_out,
                                    hillshade_out, tri_out};
        int has_priv = any_private_bufs(active, 8u);
        if ((ctx->mode == BM_TERRAIN_CPU || ctx->mode == BM_TERRAIN_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        const size_t n = (size_t)params->height * params->width;
        const size_t nb = n * 4u;
        if (!check_range((__bridge id<MTLBuffer>)dem.buf, dem.off, nb)) {
            return BM_ERR_ARG;
        }
        uint32_t om = 0u;
        ter_mtl_range outs[7];
        for (int i = 0; i < 7; i++) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)active[i + 1].buf;
            if (b != nil) {
                if (!check_range(b, active[i + 1].off, nb)) return BM_ERR_ARG;
                om |= (1u << i);
            }
            outs[i] = (ter_mtl_range){b, active[i + 1].off, b != nil ? nb : 0u};
        }
        if (om == 0u) return BM_ERR_ARG;
        ter_mtl_range ins[1] = {{(__bridge id<MTLBuffer>)dem.buf, dem.off, nb}};
        if (check_mtl_overlaps(outs, 7u, ins, 1u)) return BM_ERR_ARG;

        bm_terrain_mode eff = ctx->mode;
        if (eff == BM_TERRAIN_AUTO) {
            if (has_priv) eff = BM_TERRAIN_GPU;
            else if (n >= 524288u) eff = BM_TERRAIN_HETERO;
            else if (n >= 32768u) eff = BM_TERRAIN_GPU;
            else eff = BM_TERRAIN_CPU;
        }
        if (eff == BM_TERRAIN_CPU) {
            return bm_cpu_terrain_morphometry_f32(
                (const float *)shared_ptr(dem), (float *)shared_ptr(slope_out),
                (float *)shared_ptr(aspect_out),
                (float *)shared_ptr(plan_curv_out),
                (float *)shared_ptr(prof_curv_out),
                (float *)shared_ptr(mean_curv_out),
                (float *)shared_ptr(hillshade_out),
                (float *)shared_ptr(tri_out), params, info);
        }

        uint64_t key = ter_shape_key(HOP_MORPH, params->height, params->width,
                                     om, params->multidir_hillshade);

        if (eff == BM_TERRAIN_HETERO) {
            uint64_t step = cacheline_step_u64((uint64_t)params->width * 4ull);
            int is_probe = 0;
            double frac = hetero_choose_frac(ctx, HOP_MORPH, key, 0.78, &is_probe);
            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_terrain_morphometry_f32(
                    (const float *)shared_ptr(dem),
                    (float *)shared_ptr(slope_out),
                    (float *)shared_ptr(aspect_out),
                    (float *)shared_ptr(plan_curv_out),
                    (float *)shared_ptr(prof_curv_out),
                    (float *)shared_ptr(mean_curv_out),
                    (float *)shared_ptr(hillshade_out),
                    (float *)shared_ptr(tri_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_MORPH, key, 0u, params->height, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.78);
                }
                return st;
            }
            uint32_t split = choose_aligned_split(params->height, frac, step);
            if (split > 0u && split < params->height) {
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmTerrainScratch *sc = nil;
                bm_terrain_buf no_sum = {NULL, 0u};
                st = encode_morph_internal(
                    ctx, cb, dem, slope_out, aspect_out, plan_curv_out,
                    prof_curv_out, mean_curv_out, hillshade_out, tri_out,
                    no_sum, params, 0u, split, info != NULL, &sc);
                if (st != BM_OK) return st;
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                double cs = 0.0, csc = 0.0, css = 0.0, cpk = 0.0;
                bm_status cst = bm_terrain_cpu_morph_range(
                    (const float *)shared_ptr(dem),
                    (float *)shared_ptr(slope_out),
                    (float *)shared_ptr(aspect_out),
                    (float *)shared_ptr(plan_curv_out),
                    (float *)shared_ptr(prof_curv_out),
                    (float *)shared_ptr(mean_curv_out),
                    (float *)shared_ptr(hillshade_out),
                    (float *)shared_ptr(tri_out), params, split, params->height,
                    &cs, &csc, &css, &cpk);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                bm_status wst =
                    wait_cb_sc(cb, sc, info != NULL || is_probe != 0, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                TerStatHost stat =
                    *(const TerStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, HOP_MORPH, key, split,
                                  params->height - split, gpu_ns + 40000.0,
                                  (double)(tc1 - tc0), (double)(tw1 - tw0), 0.78);
                }
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = params->height - split;
                    info->counts[0] = (uint32_t)n;
                    info->total_value = (double)stat.total + cs;
                    info->output_peak =
                        (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->aux_value = info->output_peak;
                    info->output_rms =
                        merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, csc, css, n);
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTerrainScratch *sc = nil;
        bm_terrain_buf no_sum = {NULL, 0u};
        st = encode_morph_internal(
            ctx, cb, dem, slope_out, aspect_out, plan_curv_out, prof_curv_out,
            mean_curv_out, hillshade_out, tri_out, no_sum, params, 0u,
            params->height, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TerStatHost stat = *(const TerStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_TERRAIN_HETERO) {
            hetero_record(ctx, HOP_MORPH, key, params->height, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.78);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->height;
            info->counts[0] = (uint32_t)n;
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_rms =
                merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, 0.0, 0.0, n);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 3. Synchronous Fill Sinks (single-CB GPU + continuation for giant spirals)
bm_status bm_gpu_terrain_fill_sinks_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf dem, bm_terrain_buf filled_out,
    const bm_terrain_fill_params *params, bm_terrain_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_terrain_fill_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_terrain_buf active[2] = {dem, filled_out};
        int has_priv = any_private_bufs(active, 2u);
        if ((ctx->mode == BM_TERRAIN_CPU || ctx->mode == BM_TERRAIN_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        const size_t n = (size_t)params->height * params->width;
        const size_t nb = n * 4u;
        if (!check_range((__bridge id<MTLBuffer>)dem.buf, dem.off, nb) ||
            !check_range((__bridge id<MTLBuffer>)filled_out.buf, filled_out.off,
                         nb)) {
            return BM_ERR_ARG;
        }
        ter_mtl_range outs[1] = {
            {(__bridge id<MTLBuffer>)filled_out.buf, filled_out.off, nb}};
        ter_mtl_range ins[1] = {
            {(__bridge id<MTLBuffer>)dem.buf, dem.off, nb}};
        if (check_mtl_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

        bm_terrain_mode eff = ctx->mode;
        if (eff == BM_TERRAIN_AUTO) {
            if (has_priv) eff = BM_TERRAIN_GPU;
            else if (n >= 16384u) eff = BM_TERRAIN_GPU;
            else eff = BM_TERRAIN_CPU;
        }
        if (eff == BM_TERRAIN_CPU) {
            return bm_cpu_terrain_fill_sinks_f32(
                (const float *)shared_ptr(dem), (float *)shared_ptr(filled_out),
                params, info);
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTerrainScratch *sc = nil;
        bm_terrain_buf no_sum = {NULL, 0u};
        uint32_t ntx = div_up(params->width, 32u);
        uint32_t nty = div_up(params->height, 32u);
        uint32_t chunk_cap = ntx + nty <= 16u ? 6u : (ntx + nty <= 32u ? 8u : 12u);
        uint32_t total_lim = params->max_sweeps > 0u ? params->max_sweeps
                                                     : (chunk_cap + 64u * 12u);
        uint32_t pb0 = total_lim < chunk_cap ? total_lim : chunk_cap;
        st = encode_fill_internal(ctx, cb, dem, filled_out, no_sum, params, 0,
                                  info != NULL, pb0, nil, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TerStatHost stat = *(const TerStatHost *)sc->_sh[SH_STAT].contents;

        // Continuation loop for adversarial spirals or large explicit max_sweeps
        uint32_t done_passes = pb0;
        for (uint32_t cbi = 0u;
             cbi < 64u && done_passes < total_lim && stat.status_flags == 0u &&
             stat.active_rem > 0u;
             cbi++) {
            uint32_t rem = total_lim - done_passes;
            uint32_t pbc = rem < 12u ? rem : 12u;
            id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
            if (cb2 == nil) {
                [ctx->pool recycle:sc];
                return BM_ERR_METAL;
            }
            st = encode_fill_internal(ctx, cb2, dem, filled_out, no_sum, params,
                                      1, info != NULL, pbc, sc, NULL);
            if (st != BM_OK) {
                [ctx->pool recycle:sc];
                return st;
            }
            [cb2 commit];
            double g2 = 0.0;
            st = wait_cb_sc(cb2, sc, info != NULL, &g2);
            gpu_ns += g2;
            if (st != BM_OK) {
                [ctx->pool recycle:sc];
                return st;
            }
            done_passes += pbc;
            stat = *(const TerStatHost *)sc->_sh[SH_STAT].contents;
        }
        [ctx->pool recycle:sc];

        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)n;
            info->iterations = stat.iterations;
            info->counts[0] = stat.counts[0];
            info->counts[1] = stat.counts[1];
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_rms =
                merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, 0.0, 0.0, n);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 4. Synchronous Flow Accumulation (single-CB GPU + continuation for long snakes)
bm_status bm_gpu_terrain_flow_accum_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf dem, bm_terrain_buf accum_out,
    bm_terrain_buf dir_d8_out, bm_terrain_buf dir_dinf_out,
    bm_terrain_buf twi_out, const bm_terrain_flow_params *params,
    bm_terrain_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_terrain_flow_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_terrain_buf active[5] = {dem, accum_out, dir_d8_out, dir_dinf_out,
                                    twi_out};
        int has_priv = any_private_bufs(active, 5u);
        if ((ctx->mode == BM_TERRAIN_CPU || ctx->mode == BM_TERRAIN_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        if (params->kind == BM_TERRAIN_FLOW_D8 && dir_dinf_out.buf != NULL) {
            return BM_ERR_ARG;
        }
        if (params->kind == BM_TERRAIN_FLOW_DINF && dir_d8_out.buf != NULL) {
            return BM_ERR_ARG;
        }
        const size_t n = (size_t)params->height * params->width;
        const size_t nb = n * 4u;
        if (!check_range((__bridge id<MTLBuffer>)dem.buf, dem.off, nb) ||
            !check_range((__bridge id<MTLBuffer>)accum_out.buf, accum_out.off,
                         nb)) {
            return BM_ERR_ARG;
        }
        if (dir_d8_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)dir_d8_out.buf, dir_d8_out.off,
                         nb)) {
            return BM_ERR_ARG;
        }
        if (dir_dinf_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)dir_dinf_out.buf,
                         dir_dinf_out.off, nb)) {
            return BM_ERR_ARG;
        }
        if (twi_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)twi_out.buf, twi_out.off, nb)) {
            return BM_ERR_ARG;
        }
        ter_mtl_range outs[4] = {
            {(__bridge id<MTLBuffer>)accum_out.buf, accum_out.off, nb},
            {(__bridge id<MTLBuffer>)dir_d8_out.buf, dir_d8_out.off,
             dir_d8_out.buf != NULL ? nb : 0u},
            {(__bridge id<MTLBuffer>)dir_dinf_out.buf, dir_dinf_out.off,
             dir_dinf_out.buf != NULL ? nb : 0u},
            {(__bridge id<MTLBuffer>)twi_out.buf, twi_out.off,
             twi_out.buf != NULL ? nb : 0u},
        };
        ter_mtl_range ins[1] = {
            {(__bridge id<MTLBuffer>)dem.buf, dem.off, nb}};
        if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

        bm_terrain_mode eff = ctx->mode;
        if (eff == BM_TERRAIN_AUTO) {
            if (has_priv) eff = BM_TERRAIN_GPU;
            else if (n >= 16384u) eff = BM_TERRAIN_GPU;
            else eff = BM_TERRAIN_CPU;
        }
        if (eff == BM_TERRAIN_CPU) {
            return bm_cpu_terrain_flow_accum_f32(
                (const float *)shared_ptr(dem), (float *)shared_ptr(accum_out),
                (uint32_t *)shared_ptr(dir_d8_out),
                (float *)shared_ptr(dir_dinf_out), (float *)shared_ptr(twi_out),
                params, info);
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTerrainScratch *sc = nil;
        bm_terrain_buf no_sum = {NULL, 0u};
        uint32_t ntx = div_up(params->width, 16u);
        uint32_t nty = div_up(params->height, 16u);
        uint32_t pb0 = (ntx + nty <= 32u) ? 14u
                       : (ntx + nty <= 64u) ? 20u
                       : (ntx + nty <= 128u) ? 28u : 36u;
        st = encode_flow_internal(ctx, cb, dem, accum_out, dir_d8_out,
                                  dir_dinf_out, twi_out, no_sum, params, 0,
                                  info != NULL, pb0, nil, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TerStatHost stat = *(const TerStatHost *)sc->_sh[SH_STAT].contents;

        for (uint32_t cbi = 0u;
             cbi < 128u && stat.status_flags == 0u && stat.active_rem > 0u;
             cbi++) {
            id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
            if (cb2 == nil) {
                [ctx->pool recycle:sc];
                return BM_ERR_METAL;
            }
            st = encode_flow_internal(ctx, cb2, dem, accum_out, dir_d8_out,
                                      dir_dinf_out, twi_out, no_sum, params, 1,
                                      info != NULL, 24u, sc, NULL);
            if (st != BM_OK) {
                [ctx->pool recycle:sc];
                return st;
            }
            [cb2 commit];
            double g2 = 0.0;
            st = wait_cb_sc(cb2, sc, info != NULL, &g2);
            gpu_ns += g2;
            if (st != BM_OK) {
                [ctx->pool recycle:sc];
                return st;
            }
            stat = *(const TerStatHost *)sc->_sh[SH_STAT].contents;
        }
        [ctx->pool recycle:sc];

        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)n;
            info->iterations = stat.iterations;
            info->counts[0] = stat.counts[0];
            info->counts[1] = stat.counts[1];
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_rms =
                merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, 0.0, 0.0, n);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 5. Synchronous Viewshed (with BM_TERRAIN_HETERO row or observer split)
bm_status bm_gpu_terrain_viewshed_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf dem, bm_terrain_buf observers,
    bm_terrain_buf vis_out, bm_terrain_buf clearance_out,
    const bm_terrain_viewshed_params *params, bm_terrain_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_terrain_viewshed_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_terrain_buf active[4] = {dem, observers, vis_out, clearance_out};
        int has_priv = any_private_bufs(active, 4u);
        if ((ctx->mode == BM_TERRAIN_CPU || ctx->mode == BM_TERRAIN_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t H = params->height, W = params->width,
                       K = params->n_observers;
        const size_t dem_nb = (size_t)H * W * 4u;
        const size_t layers =
            params->view_mode == BM_TERRAIN_VIEW_PER_OBSERVER ? K : 1u;
        const size_t out_n = layers * (size_t)H * W;
        const size_t out_nb = out_n * 4u;
        if (!check_range((__bridge id<MTLBuffer>)dem.buf, dem.off, dem_nb) ||
            !check_range((__bridge id<MTLBuffer>)observers.buf, observers.off,
                         (size_t)K * 16u) ||
            !check_range((__bridge id<MTLBuffer>)vis_out.buf, vis_out.off,
                         out_nb)) {
            return BM_ERR_ARG;
        }
        if (clearance_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)clearance_out.buf,
                         clearance_out.off, out_nb)) {
            return BM_ERR_ARG;
        }
        ter_mtl_range outs[2] = {
            {(__bridge id<MTLBuffer>)vis_out.buf, vis_out.off, out_nb},
            {(__bridge id<MTLBuffer>)clearance_out.buf, clearance_out.off,
             clearance_out.buf != NULL ? out_nb : 0u},
        };
        ter_mtl_range ins[2] = {
            {(__bridge id<MTLBuffer>)dem.buf, dem.off, dem_nb},
            {(__bridge id<MTLBuffer>)observers.buf, observers.off,
             (size_t)K * 16u},
        };
        if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

        bm_terrain_mode eff = ctx->mode;
        if (eff == BM_TERRAIN_AUTO) {
            if (has_priv) eff = BM_TERRAIN_GPU;
            else if ((uint64_t)H * W * K >= 262144ull) eff = BM_TERRAIN_HETERO;
            else if ((uint64_t)H * W * K >= 16384ull) eff = BM_TERRAIN_GPU;
            else eff = BM_TERRAIN_CPU;
        }
        if (eff == BM_TERRAIN_CPU) {
            return bm_cpu_terrain_viewshed_f32(
                (const float *)shared_ptr(dem),
                (const float *)shared_ptr(observers),
                (float *)shared_ptr(vis_out),
                (float *)shared_ptr(clearance_out), params, info);
        }

        uint64_t key = ter_shape_key(
            HOP_VIEW, H, W, ((uint64_t)K << 8) | (uint64_t)params->view_mode,
            ((uint64_t)params->use_curvature << 1) |
                (clearance_out.buf != NULL ? 1ull : 0ull));

        if (eff == BM_TERRAIN_HETERO) {
            const int split_obs =
                (params->view_mode == BM_TERRAIN_VIEW_PER_OBSERVER && K >= 2u);
            const uint32_t total_items = split_obs ? K : H;
            const uint64_t step = split_obs
                                      ? cacheline_step_u64((uint64_t)H * W * 4ull)
                                      : cacheline_step_u64((uint64_t)W * 4ull);
            int is_probe = 0;
            double frac = hetero_choose_frac(ctx, HOP_VIEW, key, 0.85, &is_probe);
            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_terrain_viewshed_f32(
                    (const float *)shared_ptr(dem),
                    (const float *)shared_ptr(observers),
                    (float *)shared_ptr(vis_out),
                    (float *)shared_ptr(clearance_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_VIEW, key, 0u, total_items, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.85);
                }
                return st;
            }
            uint32_t split = choose_aligned_split(total_items, frac, step);
            if (split > 0u && split < total_items) {
                uint32_t gy0 = 0u, gy1 = split_obs ? H : split;
                uint32_t gk0 = 0u, gk1 = split_obs ? split : K;
                uint32_t cy0 = split_obs ? 0u : split, cy1 = H;
                uint32_t ck0 = split_obs ? split : 0u, ck1 = K;

                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmTerrainScratch *sc = nil;
                bm_terrain_buf no_sum = {NULL, 0u};
                st = encode_view_internal(ctx, cb, dem, observers, vis_out,
                                          clearance_out, no_sum, params, gy0,
                                          gy1, gk0, gk1, info != NULL, &sc);
                if (st != BM_OK) return st;
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                uint32_t cvc = 0u;
                double cs = 0.0, csc = 0.0, css = 0.0, cpk = 0.0;
                bm_status cst = bm_terrain_cpu_viewshed_range(
                    (const float *)shared_ptr(dem),
                    (const float *)shared_ptr(observers),
                    (float *)shared_ptr(vis_out),
                    (float *)shared_ptr(clearance_out), params, cy0, cy1, ck0,
                    ck1, &cvc, &cs, &csc, &css, &cpk);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                bm_status wst =
                    wait_cb_sc(cb, sc, info != NULL || is_probe != 0, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                TerStatHost stat =
                    *(const TerStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, HOP_VIEW, key, split,
                                  total_items - split, gpu_ns + 40000.0,
                                  (double)(tc1 - tc0), (double)(tw1 - tw0), 0.85);
                }
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = total_items - split;
                    info->counts[0] = (uint32_t)out_n;
                    info->counts[1] = stat.counts[1] + cvc;
                    info->total_value = (double)stat.total + cs;
                    info->aux_value = (double)info->counts[1];
                    info->output_peak =
                        (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->output_rms =
                        merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, csc, css, out_n);
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTerrainScratch *sc = nil;
        bm_terrain_buf no_sum = {NULL, 0u};
        st = encode_view_internal(ctx, cb, dem, observers, vis_out,
                                  clearance_out, no_sum, params, 0u, H, 0u, K,
                                  info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TerStatHost stat = *(const TerStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        uint32_t view_tot =
            (params->view_mode == BM_TERRAIN_VIEW_PER_OBSERVER && K >= 2u) ? K : H;
        if (eff == BM_TERRAIN_HETERO) {
            hetero_record(ctx, HOP_VIEW, key, view_tot, 0u, (double)(tw1 - tw0),
                          0.0, (double)(tw1 - tw0), 0.85);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = view_tot;
            info->counts[0] = (uint32_t)out_n;
            info->counts[1] = stat.counts[1];
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.counts[1];
            info->output_rms =
                merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, 0.0, 0.0, out_n);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 6. Synchronous PIP Join (with BM_TERRAIN_HETERO 128B point split)
bm_status bm_gpu_terrain_pip_join_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf points, bm_terrain_buf poly_verts,
    bm_terrain_buf ring_offsets, bm_terrain_buf poly_ring_offsets,
    bm_terrain_buf poly_id_out, bm_terrain_buf hit_count_out,
    bm_terrain_buf bbox_hit_count_out, const bm_terrain_pip_params *params,
    bm_terrain_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_terrain_pip_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_terrain_buf active[7] = {
            points, poly_verts, ring_offsets, poly_ring_offsets,
            poly_id_out, hit_count_out, bbox_hit_count_out};
        int has_priv = any_private_bufs(active, 7u);
        if ((ctx->mode == BM_TERRAIN_CPU || ctx->mode == BM_TERRAIN_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        const size_t npts = params->n_points;
        const size_t pro_len = poly_ring_offsets.buf != NULL
                                   ? ((size_t)params->n_polys + 1u) * 4u
                                   : 0u;
        if (!check_range((__bridge id<MTLBuffer>)points.buf, points.off,
                         npts * 8u) ||
            !check_range((__bridge id<MTLBuffer>)poly_verts.buf, poly_verts.off,
                         (size_t)params->n_verts * 8u) ||
            !check_range((__bridge id<MTLBuffer>)ring_offsets.buf,
                         ring_offsets.off,
                         ((size_t)params->n_rings + 1u) * 4u) ||
            !check_range((__bridge id<MTLBuffer>)poly_id_out.buf,
                         poly_id_out.off, npts * 4u)) {
            return BM_ERR_ARG;
        }
        if (poly_ring_offsets.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)poly_ring_offsets.buf,
                         poly_ring_offsets.off, pro_len)) {
            return BM_ERR_ARG;
        }
        if (hit_count_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)hit_count_out.buf,
                         hit_count_out.off, npts * 4u)) {
            return BM_ERR_ARG;
        }
        if (bbox_hit_count_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)bbox_hit_count_out.buf,
                         bbox_hit_count_out.off, npts * 4u)) {
            return BM_ERR_ARG;
        }
        ter_mtl_range outs[3] = {
            {(__bridge id<MTLBuffer>)poly_id_out.buf, poly_id_out.off, npts * 4u},
            {(__bridge id<MTLBuffer>)hit_count_out.buf, hit_count_out.off,
             hit_count_out.buf != NULL ? npts * 4u : 0u},
            {(__bridge id<MTLBuffer>)bbox_hit_count_out.buf,
             bbox_hit_count_out.off,
             bbox_hit_count_out.buf != NULL ? npts * 4u : 0u},
        };
        ter_mtl_range ins[4] = {
            {(__bridge id<MTLBuffer>)points.buf, points.off, npts * 8u},
            {(__bridge id<MTLBuffer>)poly_verts.buf, poly_verts.off,
             (size_t)params->n_verts * 8u},
            {(__bridge id<MTLBuffer>)ring_offsets.buf, ring_offsets.off,
             ((size_t)params->n_rings + 1u) * 4u},
            {(__bridge id<MTLBuffer>)poly_ring_offsets.buf,
             poly_ring_offsets.off, pro_len},
        };
        if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

        bm_terrain_mode eff = ctx->mode;
        if (eff == BM_TERRAIN_AUTO) {
            if (has_priv) eff = BM_TERRAIN_GPU;
            else if (params->n_points >= 65536u) eff = BM_TERRAIN_HETERO;
            else if (params->n_points >= 8192u) eff = BM_TERRAIN_GPU;
            else eff = BM_TERRAIN_CPU;
        }
        if (eff == BM_TERRAIN_CPU) {
            return bm_cpu_terrain_pip_join_f32(
                (const float *)shared_ptr(points),
                (const float *)shared_ptr(poly_verts),
                (const uint32_t *)shared_ptr(ring_offsets),
                (const uint32_t *)shared_ptr(poly_ring_offsets),
                (int32_t *)shared_ptr(poly_id_out),
                (uint32_t *)shared_ptr(hit_count_out),
                (uint32_t *)shared_ptr(bbox_hit_count_out), params, info);
        }

        uint64_t key = ter_shape_key(
            HOP_PIP, params->n_points, params->n_polys, params->n_verts,
            ((uint64_t)params->rule << 2) | (params->boundary_inside << 1) |
                (poly_ring_offsets.buf != NULL ? 1ull : 0ull));

        if (eff == BM_TERRAIN_HETERO) {
            int is_probe = 0;
            double frac = hetero_choose_frac(ctx, HOP_PIP, key, 0.78, &is_probe);
            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_terrain_pip_join_f32(
                    (const float *)shared_ptr(points),
                    (const float *)shared_ptr(poly_verts),
                    (const uint32_t *)shared_ptr(ring_offsets),
                    (const uint32_t *)shared_ptr(poly_ring_offsets),
                    (int32_t *)shared_ptr(poly_id_out),
                    (uint32_t *)shared_ptr(hit_count_out),
                    (uint32_t *)shared_ptr(bbox_hit_count_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_PIP, key, 0u, params->n_points, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.78);
                }
                return st;
            }
            // 32 int32/uint32 elements = 128 bytes cache line disjoint
            uint32_t split = choose_aligned_split(params->n_points, frac, 32ull);
            if (split > 0u && split < params->n_points) {
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmTerrainScratch *sc = nil;
                bm_terrain_buf no_sum = {NULL, 0u};
                st = encode_pip_internal(
                    ctx, cb, points, poly_verts, ring_offsets,
                    poly_ring_offsets, poly_id_out, hit_count_out,
                    bbox_hit_count_out, no_sum, params, 0u, split,
                    info != NULL, &sc);
                if (st != BM_OK) return st;
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                uint32_t cins = 0u, chts = 0u, cbbs = 0u;
                bm_status cst = bm_terrain_cpu_pip_range(
                    (const float *)shared_ptr(points),
                    (const float *)shared_ptr(poly_verts),
                    (const uint32_t *)shared_ptr(ring_offsets),
                    (const uint32_t *)shared_ptr(poly_ring_offsets),
                    (int32_t *)shared_ptr(poly_id_out),
                    (uint32_t *)shared_ptr(hit_count_out),
                    (uint32_t *)shared_ptr(bbox_hit_count_out), params, split,
                    params->n_points, &cins, &chts, &cbbs);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                bm_status wst =
                    wait_cb_sc(cb, sc, info != NULL || is_probe != 0, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                TerStatHost stat =
                    *(const TerStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, HOP_PIP, key, split,
                                  params->n_points - split, gpu_ns + 40000.0,
                                  (double)(tc1 - tc0), (double)(tw1 - tw0), 0.78);
                }
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = params->n_points - split;
                    info->counts[0] = params->n_points;
                    info->counts[1] = stat.counts[1] + cins;
                    info->counts[2] = stat.counts[2] + chts;
                    info->counts[3] = stat.counts[3] + cbbs;
                    info->total_value = (double)info->counts[2];
                    info->aux_value = (double)info->counts[3];
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTerrainScratch *sc = nil;
        bm_terrain_buf no_sum = {NULL, 0u};
        st = encode_pip_internal(ctx, cb, points, poly_verts, ring_offsets,
                                 poly_ring_offsets, poly_id_out, hit_count_out,
                                 bbox_hit_count_out, no_sum, params, 0u,
                                 params->n_points, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        TerStatHost stat = *(const TerStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_TERRAIN_HETERO) {
            hetero_record(ctx, HOP_PIP, key, params->n_points, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.78);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_points;
            info->counts[0] = stat.counts[0];
            info->counts[1] = stat.counts[1];
            info->counts[2] = stat.counts[2];
            info->counts[3] = stat.counts[3];
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}
