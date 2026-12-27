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

#include <baremetal/bem.h>
#include <baremetal/timing.h>

// Hidden CPU workers from src/cpu_bem.c for BM_BEM_HETERO.
typedef struct bm_bem_cpu_fmm_state bm_bem_cpu_fmm_state;

__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_assemble_rows(const float *panels, float *s_out, float *d_out,
                         const bm_bem_assemble_params *p, uint32_t r0,
                         uint32_t r1);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_matvec_rows(const float *panels, const float *x, float *y,
                       const bm_bem_matvec_params *p, uint32_t r0,
                       uint32_t r1);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_eval_rows(const float *panels, const float *sigma, const float *mu,
                     const float *targets, float *value_out, float *field_out,
                     const bm_bem_eval_params *p, uint32_t t0, uint32_t t1);
__attribute__((visibility("hidden"))) uint32_t
bm_bem_fmm_slots(uint32_t n, uint32_t leaf);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_fmm_begin(const float *panels, const float *x,
                     const bm_bem_fmm_params *p, uint32_t *perm, void *nodes,
                     float *moments, bm_bem_cpu_fmm_state **out);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_fmm_groups(bm_bem_cpu_fmm_state *s, float *y_sorted, uint32_t g0,
                      uint32_t g1, uint64_t *pairs, uint64_t *exps);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_fmm_end(bm_bem_cpu_fmm_state *s, const float *y_sorted, float *y);
__attribute__((visibility("hidden"))) void
bm_bem_cpu_fmm_shape(const bm_bem_cpu_fmm_state *s, uint32_t *leaves,
                     uint32_t *levels);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_check_panels(const float *panels, uint32_t n);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_check_values(const float *v, size_t count);
__attribute__((visibility("hidden"))) bm_status
bm_bem_cpu_check_targets(const float *t, uint32_t m, int directions);

#define BEM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define BEM_HETERO_CAL_CALLS 6u
#define BEM_HETERO_RATE_WEIGHT 0.35
#define BEM_HETERO_SNAP_RATIO 1.15
#define BEM_HETERO_OH_CAP_NS 150000ull
#define BEM_HETERO_HYSTERESIS 0.015
#define BEM_HETERO_MIN_FRAC 0.08
#define BEM_HETERO_MAX_FRAC 0.96
#define BEM_TG 256u
#define BEM_RED_MAX_TGS 256u
#define BEM_DOT_MAX_TGS 64u
#define BEM_NM 35u
#define BEM_ARG_SLOTS 19u
#define BEM_SORT_BLOCK 1024u
#define BEM_MV_THREADS 131072u
// Largest dense operator a solve assembles instead of running matrix-free.
#define BEM_DENSE_BYTES (2048ull << 20)

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_bem_mode m)
{
    return m >= BM_BEM_AUTO && m <= BM_BEM_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range4(id<MTLBuffer> buf, size_t off, size_t bytes)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || bytes > buf.length - off) return 0;
    return 1;
}

typedef struct bem_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} bem_mtl_range;

static inline int mtl_ranges_overlap(bem_mtl_range a, bem_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const bem_mtl_range *outs, size_t n_outs,
                              const bem_mtl_range *ins, size_t n_ins)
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

static inline bm_status check_pso_tg(id<MTLComputePipelineState> pso,
                                     uint32_t want)
{
    if (pso == nil || (uint32_t)pso.maxTotalThreadsPerThreadgroup < want) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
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

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return a > b ? a : b;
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

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline uint32_t elem_floats(bm_bem_kernel kernel)
{
    return kernel == BM_BEM_HELMHOLTZ ? 2u : 1u;
}

static inline float resolve_near(float v)
{
    return v == 0.0f ? BM_BEM_DEFAULT_NEAR_RATIO : v;
}

static inline float resolve_far(float v)
{
    return v == 0.0f ? BM_BEM_DEFAULT_FAR_RATIO : v;
}

// ---------------------------------------------------------------------------
// Host <-> MSL Layout-Matched State & Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_bem_state {
    uint32_t err;   // bit0 = non-finite input, bit1 = input out of range
    uint32_t oflow; // output overflowed from finite inputs
    uint32_t iters, restarts;
    uint32_t converged, done, stop, kk;
    uint32_t cycles, active, brk, fixed;
    uint32_t max_iters, m, pad0, pad1;
    float rtol, last_est, rnorm, peak;
    float nrm_scale[4];
    float nrm_hi[4];
    float nrm_lo[4];
    float nrm_root[4];
    float bb[8];
    float cs[32];
    float sn[64];
    float g[68];
    float y[64];
    float hcol[64];
    float H[2u * 33u * 32u];
} gpu_bem_state;

_Static_assert(sizeof(gpu_bem_state) == 9792u, "BemState layout");

typedef struct gpu_bem_geo_p {
    uint32_t n, check, pad0, pad1;
    float near_ratio, far_ratio, pad2, pad3;
} gpu_bem_geo_p;

typedef struct gpu_bem_val_p {
    uint32_t count, pad0, pad1, pad2;
} gpu_bem_val_p;

typedef struct gpu_bem_tgt_p {
    uint32_t m, directions, pad0, pad1;
} gpu_bem_tgt_p;

typedef struct gpu_bem_w_p {
    uint32_t n, helm, use_s, use_d;
    float br, bi, gr, gi;
    uint32_t use_minv, check, write_z, pad0;
} gpu_bem_w_p;

typedef struct gpu_bem_as_p {
    uint32_t n, r0, count, helm;
    uint32_t has_s, has_d, pad0, pad1;
    float k, pad2, pad3, pad4;
} gpu_bem_as_p;

typedef struct gpu_bem_op_p {
    uint32_t n, ld, helm, pad0;
    float k, br, bi, gr;
    float gi, ar, ai, pad1;
} gpu_bem_op_p;

typedef struct gpu_bem_mv_p {
    uint32_t n, r0, count, helm;
    float k, ar, ai;
    uint32_t ns;
} gpu_bem_mv_p;

typedef struct gpu_bem_ev_p {
    uint32_t n, t0, count, helm;
    float k;
    uint32_t ns;
    float pad1, pad2;
} gpu_bem_ev_p;

typedef struct gpu_bem_red_p {
    uint32_t count, cpx, slot, write_sum;
    uint32_t n_tgs, check, skip_err, pad0;
} gpu_bem_red_p;

typedef struct gpu_bem_gate_p {
    uint32_t cond, nslots, base, pad0;
    uint32_t dims[8][4];
} gpu_bem_gate_p;

typedef struct gpu_bem_fm_p {
    uint32_t n, P, leaf, nl;
    uint32_t helm, npad, g0, gcount;
    uint32_t lo, hi, kk, jj;
    float k, theta, far_ratio;
    uint32_t ksub;
    float ar, ai, pad1, pad2;
} gpu_bem_fm_p;

typedef struct gpu_bem_gm_p {
    uint32_t n, helm, nv, chunk_tgs;
    uint32_t col, pass, op, precond;
    uint32_t max_iters, m, fixed, slot;
    float rtol, ar, ai, br;
    float bi, pad0, pad1, pad2;
} gpu_bem_gm_p;

typedef struct gpu_bem_node {
    float cx, cy, cz, r;
    float hmax;
    uint32_t first, count, pad;
} gpu_bem_node;

enum {
    GM_SETUP = 0u,
    GM_INIT = 1u,
    GM_CYCLE = 2u,
    GM_STEP = 3u,
    GM_FIN_Y = 4u,
    GM_RES = 5u,
    GM_FINAL = 6u
};

enum { GATE_OK = 0u, GATE_STEP = 1u, GATE_CYCLE = 2u };

// ---------------------------------------------------------------------------
// Metal Shading Language Part 1: State, Math, Panel Geometry & Exact Integrals
// ---------------------------------------------------------------------------

static NSString *bem_msl_part1(void)
{
    return @
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define BEM_TG 256u\n"
        "#define BEM_NM 35u\n"
        "#define BEM_MAXM 32u\n"
        "#define BEM_INV_4PI 0.0795774715459476678844f\n"
        "#define BEM_MAX_COORD 1.0e15f\n"
        "#define BEM_MIN_AREA 1.0e-30f\n"
        "#define BEM_TINY 1.17549435e-38f\n"
        "#define BEM_TWO_OVER_PI 0.636619772367581343f\n"
        "#define BEM_PIO2_1 1.5703125f\n"
        "#define BEM_PIO2_2 4.837512969970703125e-4f\n"
        "#define BEM_PIO2_3 7.54978995489188216e-8f\n"
        "#define BEM_SIN1 (-1.6666654611e-1f)\n"
        "#define BEM_SIN2 8.3321608736e-3f\n"
        "#define BEM_SIN3 (-1.9515295891e-4f)\n"
        "#define BEM_COS1 4.166664568298827e-2f\n"
        "#define BEM_COS2 (-1.388731625493765e-3f)\n"
        "#define BEM_COS3 2.443315711809948e-5f\n"
        "\n"
        "// err: bit0 non-finite input, bit1 input out of range. oflow: an output\n"
        "// overflowed from finite inputs.\n"
        "struct BemState {\n"
        "    uint err, oflow, iters, restarts;\n"
        "    uint converged, done, stop, kk;\n"
        "    uint cycles, active, brk, fixed;\n"
        "    uint max_iters, m, pad0, pad1;\n"
        "    float rtol, last_est, rnorm, peak;\n"
        "    float nrm_scale[4];\n"
        "    float nrm_hi[4];\n"
        "    float nrm_lo[4];\n"
        "    float nrm_root[4];\n"
        "    float bb[8];\n"
        "    float cs[32];\n"
        "    float2 sn[32];\n"
        "    float2 g[34];\n"
        "    float2 y[32];\n"
        "    float2 hcol[32];\n"
        "    float2 H[33 * 32];\n"
        "};\n"
        "\n"
        "struct BemNode {\n"
        "    float cx, cy, cz, r;\n"
        "    float hmax;\n"
        "    uint first, count, pad;\n"
        "};\n"
        "\n"
        "struct GeoP {\n"
        "    uint n, check, pad0, pad1;\n"
        "    float near_ratio, far_ratio, pad2, pad3;\n"
        "};\n"
        "struct ValP {\n"
        "    uint count, pad0, pad1, pad2;\n"
        "};\n"
        "struct TgtP {\n"
        "    uint m, directions, pad0, pad1;\n"
        "};\n"
        "struct WP {\n"
        "    uint n, helm, use_s, use_d;\n"
        "    float br, bi, gr, gi;\n"
        "    uint use_minv, check, write_z, pad0;\n"
        "};\n"
        "struct AsP {\n"
        "    uint n, r0, count, helm;\n"
        "    uint has_s, has_d, pad0, pad1;\n"
        "    float k, pad2, pad3, pad4;\n"
        "};\n"
        "struct OpP {\n"
        "    uint n, ld, helm, pad0;\n"
        "    float k, br, bi, gr;\n"
        "    float gi, ar, ai, pad1;\n"
        "};\n"
        "struct MvP {\n"
        "    uint n, r0, count, helm;\n"
        "    float k, ar, ai;\n"
        "    uint ns;\n"
        "};\n"
        "struct EvP {\n"
        "    uint n, t0, count, helm;\n"
        "    float k;\n"
        "    uint ns;\n"
        "    float pad1, pad2;\n"
        "};\n"
        "struct RedP {\n"
        "    uint count, cpx, slot, write_sum;\n"
        "    uint n_tgs, check, skip_err, pad0;\n"
        "};\n"
        "struct GateP {\n"
        "    uint cond, nslots, base, pad0;\n"
        "    uint4 dims[8];\n"
        "};\n"
        "\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    return float2(s, (a - (s - v)) + (b - v));\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    float2 t = df_two_sum(a.y, b.y);\n"
        "    s.y += t.x;\n"
        "    s = df_two_sum(s.x, s.y);\n"
        "    s.y += t.y;\n"
        "    return df_two_sum(s.x, s.y);\n"
        "}\n"
        "static inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 s = df_two_sum(a.x, b);\n"
        "    return df_two_sum(s.x, s.y + a.y);\n"
        "}\n"
        "static inline float safe_hypot2(float a, float b) {\n"
        "    float aa = fabs(a), ab = fabs(b);\n"
        "    float mx = max(aa, ab);\n"
        "    if (mx == 0.0f) return 0.0f;\n"
        "    float ra = aa / mx, rb = ab / mx;\n"
        "    return mx * sqrt(ra * ra + rb * rb);\n"
        "}\n"
        "static inline void mark_err(device BemState *st, uint bit) {\n"
        "    atomic_fetch_or_explicit((device atomic_uint *)&st->err, bit,\n"
        "                             memory_order_relaxed);\n"
        "}\n"
        "static inline void mark_of(device BemState *st) {\n"
        "    atomic_fetch_or_explicit((device atomic_uint *)&st->oflow, 1u,\n"
        "                             memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Same reduction and polynomials as the NEON engine.\n"
        "static inline float2 bem_sincos(float x) {\n"
        "    float j = rint(x * BEM_TWO_OVER_PI);\n"
        "    float y = ((x - j * BEM_PIO2_1) - j * BEM_PIO2_2) - j * BEM_PIO2_3;\n"
        "    y = min(max(y, -0.8f), 0.8f);\n"
        "    float z = y * y;\n"
        "    float ps = y + y * z * (BEM_SIN1 + z * (BEM_SIN2 + z * BEM_SIN3));\n"
        "    float pc = (1.0f - 0.5f * z) + z * z * (BEM_COS1 + z * (BEM_COS2 + z * BEM_COS3));\n"
        "    float jq = min(max(j - 4.0f * floor(j * 0.25f), 0.0f), 3.0f);\n"
        "    int q = int(jq);\n"
        "    float s0 = (q & 1) ? pc : ps;\n"
        "    float c0 = (q & 1) ? ps : pc;\n"
        "    return float2((q & 2) ? -s0 : s0, ((q + 1) & 2) ? -c0 : c0);\n"
        "}\n"
        "static inline float sin_minus_x(float x, float s) {\n"
        "    if (fabs(x) < 0.5f) {\n"
        "        float z = x * x;\n"
        "        return x * z * (-1.0f / 6.0f + z * (1.0f / 120.0f + z * (-1.0f / 5040.0f + z * (1.0f / 362880.0f))));\n"
        "    }\n"
        "    return s - x;\n"
        "}\n"
        "static inline float sin_minus_xcos(float x, float s, float c) {\n"
        "    if (fabs(x) < 0.5f) {\n"
        "        float z = x * x;\n"
        "        return x * z * (1.0f / 3.0f + z * (-1.0f / 30.0f + z * (1.0f / 840.0f + z * (-1.0f / 45360.0f))));\n"
        "    }\n"
        "    return s - x * c;\n"
        "}\n"
        "static inline float dot3(float3 a, float3 b) {\n"
        "    return (a.x * b.x + a.y * b.y) + a.z * b.z;\n"
        "}\n"
        "static inline float3 cross3(float3 a, float3 b) {\n"
        "    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);\n"
        "}\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);\n"
        "}\n"
        "static inline void load_tri(device const float *pv, uint j, thread float3 *v) {\n"
        "    ulong o = ulong(j) * 9ul;\n"
        "    v[0] = float3(pv[o], pv[o + 1ul], pv[o + 2ul]);\n"
        "    v[1] = float3(pv[o + 3ul], pv[o + 4ul], pv[o + 5ul]);\n"
        "    v[2] = float3(pv[o + 6ul], pv[o + 7ul], pv[o + 8ul]);\n"
        "}\n"
        "\n"
        "// ---------------- Panel geometry and input checks ----------------\n"
        "// gc = (centroid, far2), gn = (normal, area), ge = (longest edge, near2).\n"
        "kernel void bem_prep(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device float4 *gc [[buffer(1)]],\n"
        "    device float4 *gn [[buffer(2)]],\n"
        "    device float2 *ge [[buffer(3)]],\n"
        "    device BemState *st [[buffer(4)]],\n"
        "    constant GeoP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n) return;\n"
        "    ulong o = ulong(gid) * 9ul;\n"
        "    float v[9];\n"
        "    bool nf = false, rg = false;\n"
        "    for (uint a = 0u; a < 9u; a++) {\n"
        "        v[a] = pv[o + a];\n"
        "        if (!isfinite(v[a])) nf = true;\n"
        "        else if (fabs(v[a]) > BEM_MAX_COORD) rg = true;\n"
        "    }\n"
        "    if (nf) {\n"
        "        mark_err(st, 1u);\n"
        "        gc[gid] = float4(0.0f);\n"
        "        gn[gid] = float4(0.0f);\n"
        "        ge[gid] = float2(0.0f);\n"
        "        return;\n"
        "    }\n"
        "    float3 e1 = float3(v[3] - v[0], v[4] - v[1], v[5] - v[2]);\n"
        "    float3 e2 = float3(v[6] - v[0], v[7] - v[1], v[8] - v[2]);\n"
        "    float3 e3 = float3(v[6] - v[3], v[7] - v[4], v[8] - v[5]);\n"
        "    float3 cr = cross3(e1, e2);\n"
        "    float mx = max(max(fabs(cr.x), fabs(cr.y)), fabs(cr.z));\n"
        "    float a = 0.0f;\n"
        "    float3 nn = float3(0.0f);\n"
        "    if (mx > 0.0f) {\n"
        "        float3 u = cr / mx;\n"
        "        float ul = sqrt(dot3(u, u));\n"
        "        a = 0.5f * mx * ul;\n"
        "        nn = u / ul;\n"
        "    }\n"
        "    if (!(mx > 0.0f) || !isfinite(a) || !(a >= BEM_MIN_AREA)) rg = true;\n"
        "    if (rg) mark_err(st, 2u);\n"
        "    float third = 1.0f / 3.0f;\n"
        "    float3 c = float3(((v[0] + v[3]) + v[6]) * third, ((v[1] + v[4]) + v[7]) * third,\n"
        "                      ((v[2] + v[5]) + v[8]) * third);\n"
        "    float l2 = max(max(dot3(e1, e1), dot3(e2, e2)), dot3(e3, e3));\n"
        "    float h = sqrt(l2);\n"
        "    float tn = P.near_ratio * h, tf = P.far_ratio * h;\n"
        "    gc[gid] = float4(c, tf * tf);\n"
        "    gn[gid] = float4(nn, a);\n"
        "    ge[gid] = float2(h, tn * tn);\n"
        "}\n"
        "\n"
        "kernel void bem_check_values(\n"
        "    device const float *v [[buffer(0)]],\n"
        "    device BemState *st [[buffer(1)]],\n"
        "    constant ValP &P [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < P.count; i += gsz) {\n"
        "        if (!isfinite(v[i])) { bad = true; break; }\n"
        "    }\n"
        "    if (bad) mark_err(st, 1u);\n"
        "}\n"
        "\n"
        "kernel void bem_check_targets(\n"
        "    device const float *t [[buffer(0)]],\n"
        "    device BemState *st [[buffer(1)]],\n"
        "    constant TgtP &P [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.m) return;\n"
        "    ulong o = ulong(gid) * 3ul;\n"
        "    float3 p = float3(t[o], t[o + 1ul], t[o + 2ul]);\n"
        "    if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) { mark_err(st, 1u); return; }\n"
        "    if (fabs(p.x) > BEM_MAX_COORD || fabs(p.y) > BEM_MAX_COORD || fabs(p.z) > BEM_MAX_COORD) {\n"
        "        mark_err(st, 2u);\n"
        "        return;\n"
        "    }\n"
        "    if (P.directions != 0u && !(dot3(p, p) > 0.0f)) mark_err(st, 2u);\n"
        "}\n"
        "\n"
        "// Density weights: wa = (A beta z, A gamma z), wb = (beta z, gamma z) with\n"
        "// z = x or minv .* x; wz = z.\n"
        "kernel void bem_weights(\n"
        "    device const float *sig [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float4 *gn [[buffer(2)]],\n"
        "    device const float2 *minv [[buffer(3)]],\n"
        "    device float4 *wa [[buffer(4)]],\n"
        "    device float4 *wb [[buffer(5)]],\n"
        "    device float2 *wz [[buffer(6)]],\n"
        "    device BemState *st [[buffer(7)]],\n"
        "    constant WP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n) return;\n"
        "    float2 zs = float2(0.0f), zd = float2(0.0f);\n"
        "    bool bad = false;\n"
        "    if (P.use_s != 0u) {\n"
        "        zs = P.helm != 0u ? float2(sig[2ul * gid], sig[2ul * gid + 1ul]) : float2(sig[gid], 0.0f);\n"
        "        if (!isfinite(zs.x) || !isfinite(zs.y)) bad = true;\n"
        "    }\n"
        "    if (P.use_d != 0u) {\n"
        "        zd = P.helm != 0u ? float2(mu[2ul * gid], mu[2ul * gid + 1ul]) : float2(mu[gid], 0.0f);\n"
        "        if (!isfinite(zd.x) || !isfinite(zd.y)) bad = true;\n"
        "    }\n"
        "    if (P.check != 0u && bad) mark_err(st, 1u);\n"
        "    if (P.use_minv != 0u) {\n"
        "        float2 mv = minv[gid];\n"
        "        zs = cmul(mv, zs);\n"
        "        zd = cmul(mv, zd);\n"
        "    }\n"
        "    float2 bs = cmul(float2(P.br, P.bi), zs);\n"
        "    float2 gd = cmul(float2(P.gr, P.gi), zd);\n"
        "    if (P.use_s == 0u) bs = float2(0.0f);\n"
        "    if (P.use_d == 0u) gd = float2(0.0f);\n"
        "    float a = gn[gid].w;\n"
        "    wa[gid] = float4(a * bs.x, a * bs.y, a * gd.x, a * gd.y);\n"
        "    wb[gid] = float4(bs, gd);\n"
        "    if (P.write_z != 0u) wz[gid] = P.use_s != 0u ? zs : zd;\n"
        "}\n"
        "\n"
        "// ---------------- Exact flat-triangle Laplace integrals ----------------\n"
        "static void lap_exact(thread const float3 *p, float3 n, thread float &iv, thread float &om) {\n"
        "    float hh = -dot3(p[0], n);\n"
        "    float ah = fabs(hh);\n"
        "    float acc = 0.0f;\n"
        "    for (int e = 0; e < 3; e++) {\n"
        "        float3 pa = p[e];\n"
        "        float3 pb = p[e == 2 ? 0 : e + 1];\n"
        "        float3 s = pb - pa;\n"
        "        float L = sqrt(dot3(s, s));\n"
        "        if (!(L > 0.0f)) continue;\n"
        "        s = s * (1.0f / L);\n"
        "        float3 m = cross3(s, n);\n"
        "        float lp = dot3(pb, s), lm = dot3(pa, s), t0 = dot3(pa, m);\n"
        "        float r02 = t0 * t0 + hh * hh;\n"
        "        if (!(r02 > 1.0e-30f)) continue;\n"
        "        float rp = sqrt(lp * lp + r02), rm = sqrt(lm * lm + r02);\n"
        "        // asinh(lp / r0) - asinh(lm / r0) as one log of a ratio of positive terms.\n"
        "        float f;\n"
        "        if (lm >= 0.0f) f = log((lp + rp) / (lm + rm));\n"
        "        else if (lp <= 0.0f) f = log((rm - lm) / (rp - lp));\n"
        "        else f = log(((lp + rp) * (rm - lm)) / r02);\n"
        "        // atan(t0 lp / da) - atan(t0 lm / db) as one atan2, scaled by da db > 0.\n"
        "        float da = r02 + ah * rp, db = r02 + ah * rm;\n"
        "        float be = atan2(t0 * (lp * db - lm * da), da * db + (t0 * t0) * (lp * lm));\n"
        "        acc += t0 * f - ah * be;\n"
        "    }\n"
        "    iv = acc;\n"
        "    float la = sqrt(dot3(p[0], p[0]));\n"
        "    float lb = sqrt(dot3(p[1], p[1]));\n"
        "    float lc = sqrt(dot3(p[2], p[2]));\n"
        "    float3 bc = cross3(p[1], p[2]);\n"
        "    float num = dot3(p[0], bc);\n"
        "    float den = ((la * lb * lc + dot3(p[0], p[1]) * lc) + dot3(p[0], p[2]) * lb) + dot3(p[1], p[2]) * la;\n"
        "    om = 2.0f * atan2(num, den);\n"
        "}\n"
        "\n"
        "static void lap_exact_grad(thread const float3 *p, float3 n, thread float3 &gi, thread float3 &go) {\n"
        "    float hh = -dot3(p[0], n);\n"
        "    float ah = fabs(hh);\n"
        "    float3 g = float3(0.0f);\n"
        "    float bsum = 0.0f;\n"
        "    float3 o = float3(0.0f);\n"
        "    for (int e = 0; e < 3; e++) {\n"
        "        float3 pa = p[e];\n"
        "        float3 pb = p[e == 2 ? 0 : e + 1];\n"
        "        float3 s = pb - pa;\n"
        "        float L = sqrt(dot3(s, s));\n"
        "        if (L > 0.0f) {\n"
        "            s = s / L;\n"
        "            float3 m = cross3(s, n);\n"
        "            float lp = dot3(pb, s), lm = dot3(pa, s), t0 = dot3(pa, m);\n"
        "            float r02 = t0 * t0 + hh * hh;\n"
        "            if (r02 > 1.0e-30f) {\n"
        "                float r0 = sqrt(r02);\n"
        "                float rp = sqrt(lp * lp + r02), rm = sqrt(lm * lm + r02);\n"
        "                float f = asinh(lp / r0) - asinh(lm / r0);\n"
        "                float be = atan(t0 * lp / (r02 + ah * rp)) - atan(t0 * lm / (r02 + ah * rm));\n"
        "                g -= m * f;\n"
        "                bsum += be;\n"
        "            }\n"
        "        }\n"
        "        float la = sqrt(dot3(pa, pa)), lb = sqrt(dot3(pb, pb));\n"
        "        float3 ab = cross3(pa, pb);\n"
        "        float den = la * lb * (la * lb + dot3(pa, pb));\n"
        "        if (den != 0.0f) o += ab * ((la + lb) / den);\n"
        "    }\n"
        "    float sg = hh > 0.0f ? 1.0f : (hh < 0.0f ? -1.0f : 0.0f);\n"
        "    gi = g - n * (sg * bsum);\n"
        "    go = o;\n"
        "}\n"
        "\n"
        "constant float k_dun_b[7][3] = {\n"
        "    {0.333333333333333f, 0.333333333333333f, 0.333333333333333f},\n"
        "    {0.059715871789770f, 0.470142064105115f, 0.470142064105115f},\n"
        "    {0.470142064105115f, 0.059715871789770f, 0.470142064105115f},\n"
        "    {0.470142064105115f, 0.470142064105115f, 0.059715871789770f},\n"
        "    {0.797426985353087f, 0.101286507323456f, 0.101286507323456f},\n"
        "    {0.101286507323456f, 0.797426985353087f, 0.101286507323456f},\n"
        "    {0.101286507323456f, 0.101286507323456f, 0.797426985353087f}};\n"
        "constant float k_dun_w[7] = {0.225f, 0.132394152788506f, 0.132394152788506f,\n"
        "                             0.132394152788506f, 0.125939180544827f,\n"
        "                             0.125939180544827f, 0.125939180544827f};\n"
        "constant float k_tri3_b[3][3] = {{0.666666666666667f, 0.166666666666667f, 0.166666666666667f},\n"
        "                                 {0.166666666666667f, 0.666666666666667f, 0.166666666666667f},\n"
        "                                 {0.166666666666667f, 0.166666666666667f, 0.666666666666667f}};\n"
        "constant float k_gl8_x[8] = {-0.960289856497536f, -0.796666477413627f,\n"
        "                             -0.525532409916329f, -0.183434642495650f,\n"
        "                             0.183434642495650f, 0.525532409916329f,\n"
        "                             0.796666477413627f, 0.960289856497536f};\n"
        "constant float k_gl8_w[8] = {0.101228536290376f, 0.222381034453374f,\n"
        "                             0.313706645877887f, 0.362683783378362f,\n"
        "                             0.362683783378362f, 0.313706645877887f,\n"
        "                             0.222381034453374f, 0.101228536290376f};\n"
        "\n"
        "struct BemGeo {\n"
        "    device const float *pv;\n"
        "    device const float4 *gc;\n"
        "    device const float4 *gn;\n"
        "    device const float2 *ge;\n"
        "    uint helm;\n"
        "    float k;\n"
        "};\n"
        "\n"
        "static inline void scaled_local(thread const float3 *v, float3 x, thread const float3 *xv,\n"
        "                                bool use_xv, float inv_h, thread float3 *p) {\n"
        "    if (use_xv) {\n"
        "        float s = inv_h * (1.0f / 3.0f);\n"
        "        for (int k = 0; k < 3; k++) {\n"
        "            p[k] = (((v[k] - xv[0]) + (v[k] - xv[1])) + (v[k] - xv[2])) * s;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    for (int k = 0; k < 3; k++) p[k] = (v[k] - x) * inv_h;\n"
        "}\n"
        "\n"
        "static float4 pair_self(BemGeo G, uint j) {\n"
        "    float4 out = float4(0.0f);\n"
        "    float h = G.ge[j].x;\n"
        "    float inv_h = 1.0f / h;\n"
        "    float3 n = G.gn[j].xyz;\n"
        "    float3 v[3];\n"
        "    load_tri(G.pv, j, v);\n"
        "    float3 p[3];\n"
        "    scaled_local(v, float3(0.0f), v, true, inv_h, p);\n"
        "    float iv = 0.0f, om = 0.0f;\n"
        "    lap_exact(p, n, iv, om);\n"
        "    out.x = iv * h;\n"
        "    if (G.helm == 0u) return out;\n"
        "    float k = G.k;\n"
        "    float kh = k * h;\n"
        "    float inv_k = 1.0f / k;\n"
        "    float accr = 0.0f, acci = 0.0f;\n"
        "    for (int e = 0; e < 3; e++) {\n"
        "        float3 pa = p[e];\n"
        "        float3 pb = p[e == 2 ? 0 : e + 1];\n"
        "        float3 s = pb - pa;\n"
        "        float L = sqrt(dot3(s, s));\n"
        "        if (!(L > 0.0f)) continue;\n"
        "        s = s / L;\n"
        "        float3 m = cross3(s, n);\n"
        "        float lp = dot3(pb, s), lm = dot3(pa, s), t0 = dot3(pa, m);\n"
        "        if (!(t0 > 0.0f)) continue;\n"
        "        float fp = atan2(lp, t0), fm = atan2(lm, t0);\n"
        "        float half_a = 0.5f * (fp - fm), mid = 0.5f * (fp + fm);\n"
        "        for (int q = 0; q < 8; q++) {\n"
        "            float ph = mid + half_a * k_gl8_x[q];\n"
        "            float xk = kh * (t0 / cos(ph));\n"
        "            float2 sc = bem_sincos(0.5f * xk);\n"
        "            float sx = 2.0f * sc.x * sc.y;\n"
        "            float wq = half_a * k_gl8_w[q];\n"
        "            accr += wq * (sin_minus_x(xk, sx) * inv_k);\n"
        "            acci += wq * ((2.0f * sc.x * sc.x) * inv_k);\n"
        "        }\n"
        "    }\n"
        "    out.x += accr;\n"
        "    out.y = acci;\n"
        "    return out;\n"
        "}\n"
        "\n"
        "static float4 pair_near(BemGeo G, uint j, float3 x, thread const float3 *xv, bool use_xv) {\n"
        "    float4 out = float4(0.0f);\n"
        "    float h = G.ge[j].x;\n"
        "    float inv_h = 1.0f / h;\n"
        "    float4 gnj = G.gn[j];\n"
        "    float3 n = gnj.xyz;\n"
        "    float3 v[3];\n"
        "    load_tri(G.pv, j, v);\n"
        "    float3 p[3];\n"
        "    scaled_local(v, x, xv, use_xv, inv_h, p);\n"
        "    float iv = 0.0f, om = 0.0f;\n"
        "    lap_exact(p, n, iv, om);\n"
        "    out.x = iv * h;\n"
        "    out.z = -om;\n"
        "    if (G.helm == 0u) return out;\n"
        "    float kh = G.k * h;\n"
        "    float ssr = 0.0f, ssi = 0.0f, sdr = 0.0f, sdi = 0.0f;\n"
        "    for (int q = 0; q < 7; q++) {\n"
        "        float3 pq = (k_dun_b[q][0] * p[0] + k_dun_b[q][1] * p[1]) + k_dun_b[q][2] * p[2];\n"
        "        float rs = sqrt(dot3(pq, pq));\n"
        "        if (!(rs > 0.0f)) continue;\n"
        "        float inv_rs = 1.0f / rs;\n"
        "        float xk = kh * rs;\n"
        "        float2 sc = bem_sincos(0.5f * xk);\n"
        "        float sx = 2.0f * sc.x * sc.y;\n"
        "        float omc = 2.0f * sc.x * sc.x;\n"
        "        float cx = 1.0f - omc;\n"
        "        float w = k_dun_w[q];\n"
        "        ssr += w * (-omc * inv_rs);\n"
        "        ssi += w * (sx * inv_rs);\n"
        "        float cosv = -dot3(pq, n) * inv_rs;\n"
        "        float u = (cosv * inv_rs) * inv_rs;\n"
        "        sdr += w * (u * (xk * sx - omc));\n"
        "        sdi += w * (u * sin_minus_xcos(xk, sx, cx));\n"
        "    }\n"
        "    float a1 = gnj.w * inv_h;\n"
        "    float a2 = a1 * inv_h;\n"
        "    out.x += ssr * a1;\n"
        "    out.y = ssi * a1;\n"
        "    out.z += sdr * a2;\n"
        "    out.w = sdi * a2;\n"
        "    return out;\n"
        "}\n"
        "\n"
        "static inline void point_kernel(float3 R, float3 n, float w, uint helm, float k,\n"
        "                                thread float4 &acc) {\n"
        "    float r2 = dot3(R, R);\n"
        "    float inv_r = 1.0f / sqrt(r2);\n"
        "    float a = w * inv_r;\n"
        "    float u = (dot3(R, n) * inv_r) * inv_r;\n"
        "    if (helm == 0u) {\n"
        "        acc.x += a;\n"
        "        acc.z += u * a;\n"
        "        return;\n"
        "    }\n"
        "    float kr = k * (r2 * inv_r);\n"
        "    float2 sc = bem_sincos(kr);\n"
        "    acc.x += a * sc.y;\n"
        "    acc.y += a * sc.x;\n"
        "    float ua = u * a;\n"
        "    acc.z += ua * (sc.y + kr * sc.x);\n"
        "    acc.w += ua * (sc.x - kr * sc.y);\n"
        "}\n"
        "\n"
        "static float4 pair_mid3(BemGeo G, uint j, float3 x) {\n"
        "    float4 out = float4(0.0f);\n"
        "    float3 v[3];\n"
        "    load_tri(G.pv, j, v);\n"
        "    float4 gnj = G.gn[j];\n"
        "    float w = gnj.w * (1.0f / 3.0f);\n"
        "    for (int q = 0; q < 3; q++) {\n"
        "        float3 y = (k_tri3_b[q][0] * v[0] + k_tri3_b[q][1] * v[1]) + k_tri3_b[q][2] * v[2];\n"
        "        point_kernel(x - y, gnj.xyz, w, G.helm, G.k, out);\n"
        "    }\n"
        "    return out;\n"
        "}\n"
        "\n"
        "// Tier selection for panel j seen from x. xv holds the vertices of the panel\n"
        "// whose centroid x is (use_xv), and self marks x as panel j's own centroid.\n"
        "static float4 pair_eval(BemGeo G, uint j, float3 x, thread const float3 *xv,\n"
        "                        bool use_xv, bool self) {\n"
        "    if (self) return pair_self(G, j);\n"
        "    float4 c = G.gc[j];\n"
        "    float3 d = x - c.xyz;\n"
        "    float d2 = (d.x * d.x + d.y * d.y) + d.z * d.z;\n"
        "    if (d2 < G.ge[j].y) return pair_near(G, j, x, xv, use_xv);\n"
        "    if (d2 < c.w) return pair_mid3(G, j, x);\n"
        "    float4 out = float4(0.0f);\n"
        "    float4 gnj = G.gn[j];\n"
        "    point_kernel(d, gnj.xyz, gnj.w, G.helm, G.k, out);\n"
        "    return out;\n"
        "}\n"
        "\n"
        "// Gradients of the Laplace single (gs) and double (gd) layer integrals.\n"
        "static void pair_grad_lap(BemGeo G, uint j, float3 x, thread float3 &gs, thread float3 &gd) {\n"
        "    float4 c = G.gc[j];\n"
        "    float4 gnj = G.gn[j];\n"
        "    float3 n = gnj.xyz;\n"
        "    float3 dd = x - c.xyz;\n"
        "    float d2 = (dd.x * dd.x + dd.y * dd.y) + dd.z * dd.z;\n"
        "    gs = float3(0.0f);\n"
        "    gd = float3(0.0f);\n"
        "    float3 v[3];\n"
        "    if (d2 < G.ge[j].y) {\n"
        "        float h = G.ge[j].x;\n"
        "        float inv_h = 1.0f / h;\n"
        "        load_tri(G.pv, j, v);\n"
        "        float3 p[3];\n"
        "        scaled_local(v, x, v, false, inv_h, p);\n"
        "        float3 gi, go;\n"
        "        lap_exact_grad(p, n, gi, go);\n"
        "        gs = gi;\n"
        "        gd = -go * inv_h;\n"
        "        return;\n"
        "    }\n"
        "    int nq = d2 < c.w ? 3 : 1;\n"
        "    float w = nq == 3 ? gnj.w * (1.0f / 3.0f) : gnj.w;\n"
        "    if (nq == 3) load_tri(G.pv, j, v);\n"
        "    for (int q = 0; q < nq; q++) {\n"
        "        float3 y = nq == 3 ? (k_tri3_b[q][0] * v[0] + k_tri3_b[q][1] * v[1]) + k_tri3_b[q][2] * v[2]\n"
        "                           : c.xyz;\n"
        "        float3 R = x - y;\n"
        "        float r2 = dot3(R, R);\n"
        "        float inv_r = 1.0f / sqrt(r2);\n"
        "        float3 rh = R * inv_r;\n"
        "        float a = (w * inv_r) * inv_r;\n"
        "        float cosv = dot3(rh, n);\n"
        "        gs -= a * rh;\n"
        "        gd += (a * inv_r) * (n - 3.0f * cosv * rh);\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Metal Shading Language Part 2: Assembly, Operator, Evaluation & Reductions
// ---------------------------------------------------------------------------

static NSString *bem_msl_part2(void)
{
    return @
        "\n"
        "// ---------------- Dense assembly: one thread per (i, j) ----------------\n"
        "kernel void bem_assemble(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device const float4 *gc [[buffer(1)]],\n"
        "    device const float4 *gn [[buffer(2)]],\n"
        "    device const float2 *ge [[buffer(3)]],\n"
        "    device float *s_out [[buffer(4)]],\n"
        "    device float *d_out [[buffer(5)]],\n"
        "    device BemState *st [[buffer(6)]],\n"
        "    constant AsP &P [[buffer(7)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint j = gid.x;\n"
        "    if (j >= P.n || gid.y >= P.count) return;\n"
        "    uint i = P.r0 + gid.y;\n"
        "    float3 x = gc[i].xyz;\n"
        "    float4 c = gc[j];\n"
        "    float3 d = x - c.xyz;\n"
        "    float d2 = (d.x * d.x + d.y * d.y) + d.z * d.z;\n"
        "    float4 v;\n"
        "    if (d2 >= c.w && j != i) {\n"
        "        float4 g = gn[j];\n"
        "        float inv_r = 1.0f / sqrt(d2);\n"
        "        float a = g.w * inv_r;\n"
        "        float u = (dot3(d, g.xyz) * inv_r) * inv_r;\n"
        "        float ua = u * a;\n"
        "        if (P.helm == 0u) {\n"
        "            v = float4(a, 0.0f, ua, 0.0f);\n"
        "        } else {\n"
        "            float kr = P.k * (d2 * inv_r);\n"
        "            float2 sc = bem_sincos(kr);\n"
        "            v = float4(a * sc.y, a * sc.x, ua * (sc.y + kr * sc.x), ua * (sc.x - kr * sc.y));\n"
        "        }\n"
        "    } else {\n"
        "        BemGeo G = {pv, gc, gn, ge, P.helm, P.k};\n"
        "        float3 xv[3];\n"
        "        load_tri(pv, i, xv);\n"
        "        v = pair_eval(G, j, x, xv, true, j == i);\n"
        "    }\n"
        "    v *= BEM_INV_4PI;\n"
        "    if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) mark_of(st);\n"
        "    ulong e = ulong(i) * ulong(P.n) + ulong(j);\n"
        "    if (P.helm == 0u) {\n"
        "        if (P.has_s != 0u) s_out[e] = v.x;\n"
        "        if (P.has_d != 0u) d_out[e] = v.z;\n"
        "    } else {\n"
        "        if (P.has_s != 0u) { s_out[2ul * e] = v.x; s_out[2ul * e + 1ul] = v.y; }\n"
        "        if (P.has_d != 0u) { d_out[2ul * e] = v.z; d_out[2ul * e + 1ul] = v.w; }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Far-tier sum of one staged source panel into (vr, vi).\n"
        "static inline void far_add(float3 x, float4 c, float4 g, float4 w, uint helm, float k,\n"
        "                           thread float &vr, thread float &vi) {\n"
        "    float3 d = x - c.xyz;\n"
        "    float d2 = (d.x * d.x + d.y * d.y) + d.z * d.z;\n"
        "    float inv_r = 1.0f / sqrt(d2);\n"
        "    float u = (dot3(d, g.xyz) * inv_r) * inv_r;\n"
        "    if (helm == 0u) {\n"
        "        vr += inv_r * (w.x + u * w.z);\n"
        "        return;\n"
        "    }\n"
        "    float kr = k * (d2 * inv_r);\n"
        "    float2 sc = bem_sincos(kr);\n"
        "    float wdr = u * w.z, wdi = u * w.w;\n"
        "    float esr = sc.y * w.x - sc.x * w.y;\n"
        "    float esi = sc.y * w.y + sc.x * w.x;\n"
        "    float qr = sc.y + kr * sc.x, qi = sc.x - kr * sc.y;\n"
        "    vr += inv_r * (esr + (qr * wdr - qi * wdi));\n"
        "    vi += inv_r * (esi + (qr * wdi + qi * wdr));\n"
        "}\n"
        "\n"
        "// ---------------- Matrix-free operator: one thread per row ----------------\n"
        "// y_i = alpha z_i + (1/4pi) sum_j (bs_j S_ij + gd_j D_ij) for i in [r0, r0 + count).\n"
        "// y = alpha x + 1/(4 pi) (S, D) weights for one row, from its two\n"
        "// double-float partial sums.\n"
        "static inline void mv_store(float2 accr, float2 acci, device const float2 *wz,\n"
        "                            device float *y, device BemState *st,\n"
        "                            constant MvP &P, uint i) {\n"
        "    float2 z = wz[i];\n"
        "    float sr = accr.x * BEM_INV_4PI + accr.y * BEM_INV_4PI;\n"
        "    float si = acci.x * BEM_INV_4PI + acci.y * BEM_INV_4PI;\n"
        "    float yr = (P.ar * z.x - P.ai * z.y) + sr;\n"
        "    float yi = (P.ar * z.y + P.ai * z.x) + si;\n"
        "    if (P.helm == 0u) {\n"
        "        y[i] = yr;\n"
        "        if (!isfinite(yr)) mark_of(st);\n"
        "    } else {\n"
        "        y[2ul * i] = yr;\n"
        "        y[2ul * i + 1ul] = yi;\n"
        "        if (!isfinite(yr) || !isfinite(yi)) mark_of(st);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Stages tile slot tid with source j: centroid and far threshold, normal and\n"
        "// near threshold, weights, and the three mid-tier rule points.\n"
        "static inline void stage_src(device const float *pv, device const float4 *gc,\n"
        "                             device const float4 *gn, device const float2 *ge,\n"
        "                             device const float4 *wa, uint j, uint tid,\n"
        "                             threadgroup float4 *tc, threadgroup float4 *tn,\n"
        "                             threadgroup float4 *tw, threadgroup packed_float3 *tq) {\n"
        "    tc[tid] = gc[j];\n"
        "    tn[tid] = float4(gn[j].xyz, ge[j].y);\n"
        "    tw[tid] = wa[j];\n"
        "    float3 v[3];\n"
        "    load_tri(pv, j, v);\n"
        "    for (uint m = 0u; m < 3u; m++) {\n"
        "        tq[m * BEM_TG + tid] = packed_float3((k_tri3_b[m][0] * v[0] + k_tri3_b[m][1] * v[1]) + k_tri3_b[m][2] * v[2]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Mid tier: the three-point rule of pair_mid3 with the weights folded in.\n"
        "static inline void mid_add(float3 x, threadgroup const packed_float3 *tq, uint q,\n"
        "                           float4 g, float4 w, uint helm, float k,\n"
        "                           thread float &vr, thread float &vi) {\n"
        "    float4 w3 = w * (1.0f / 3.0f);\n"
        "    for (uint m = 0u; m < 3u; m++) {\n"
        "        far_add(x, float4(float3(tq[m * BEM_TG + q]), 0.0f), g, w3, helm, k, vr, vi);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Near and self pairs of each row, the costly tiers, kept apart so that\n"
        "// bem_matvec stays small. Same grid as bem_matvec; each slice's sum seeds the\n"
        "// matching slice there.\n"
        "kernel void bem_mv_near(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device const float4 *gc [[buffer(1)]],\n"
        "    device const float4 *gn [[buffer(2)]],\n"
        "    device const float2 *ge [[buffer(3)]],\n"
        "    device const float4 *wb [[buffer(4)]],\n"
        "    device float4 *np [[buffer(5)]],\n"
        "    constant MvP &P [[buffer(6)]],\n"
        "    device const float4 *tb [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 tg2 [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup float4 tc[BEM_TG];\n"
        "    uint ntile = (P.n + BEM_TG - 1u) / BEM_TG;\n"
        "    uint b0 = (tg2.y * ntile) / P.ns * BEM_TG;\n"
        "    uint b1 = min(((tg2.y + 1u) * ntile) / P.ns * BEM_TG, P.n);\n"
        "    uint li = tg2.x * BEM_TG + tid;\n"
        "    bool live = li < P.count;\n"
        "    uint i = P.r0 + (live ? li : 0u);\n"
        "    float3 x = gc[i].xyz;\n"
        "    float3 xv[3];\n"
        "    load_tri(pv, i, xv);\n"
        "    BemGeo G = {pv, gc, gn, ge, P.helm, P.k};\n"
        "    float2 accr = float2(0.0f), acci = float2(0.0f);\n"
        "    for (uint base = b0; base < b1; base += BEM_TG) {\n"
        "        uint j = base + tid;\n"
        "        if (j < P.n) tc[tid] = float4(gc[j].xyz, min(gc[j].w, ge[j].y));\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = min(BEM_TG, P.n - base);\n"
        "        float4 bs = tb[base / BEM_TG];\n"
        "        float3 dc = x - bs.xyz;\n"
        "        if (live && dot3(dc, dc) < bs.w * bs.w) {\n"
        "            for (uint q0 = 0u; q0 < cnt; q0 += 32u) {\n"
        "                uint qn = min(32u, cnt - q0);\n"
        "                uint mk = 0u;\n"
        "                for (uint s = 0u; s < qn; s++) {\n"
        "                    float4 c = tc[q0 + s];\n"
        "                    float3 d = x - c.xyz;\n"
        "                    float d2 = (d.x * d.x + d.y * d.y) + d.z * d.z;\n"
        "                    if (d2 < c.w || base + q0 + s == i) mk |= 1u << s;\n"
        "                }\n"
        "                while (mk != 0u) {\n"
        "                    uint jj = base + q0 + ctz(mk);\n"
        "                    mk &= mk - 1u;\n"
        "                    float4 pr = jj == i ? pair_self(G, jj) : pair_near(G, jj, x, xv, true);\n"
        "                    float4 w = wb[jj];\n"
        "                    float2 t = cmul(pr.xy, w.xy) + cmul(pr.zw, w.zw);\n"
        "                    accr = df_add_f(accr, t.x);\n"
        "                    acci = df_add_f(acci, t.y);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (live) np[ulong(tg2.y) * P.count + li] = float4(accr, acci);\n"
        "}\n"
        "\n"
        "// Far and mid tiers of each row, on top of the near sums in np. Grid y picks\n"
        "// one of P.ns slices of the source tiles; with more than one, part takes the\n"
        "// slice sums and bem_mv_join finishes the rows.\n"
        "kernel void bem_matvec(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device const float4 *gc [[buffer(1)]],\n"
        "    device const float4 *gn [[buffer(2)]],\n"
        "    device const float2 *ge [[buffer(3)]],\n"
        "    device const float4 *wa [[buffer(4)]],\n"
        "    device const float2 *wz [[buffer(6)]],\n"
        "    device float *y [[buffer(7)]],\n"
        "    device BemState *st [[buffer(8)]],\n"
        "    constant MvP &P [[buffer(9)]],\n"
        "    device float4 *part [[buffer(10)]],\n"
        "    device const float4 *np [[buffer(11)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 tg2 [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup float4 tc[BEM_TG];\n"
        "    threadgroup float4 tn[BEM_TG];\n"
        "    threadgroup float4 tw[BEM_TG];\n"
        "    threadgroup packed_float3 tq[3u * BEM_TG];\n"
        "    uint ntile = (P.n + BEM_TG - 1u) / BEM_TG;\n"
        "    uint b0 = (tg2.y * ntile) / P.ns * BEM_TG;\n"
        "    uint b1 = min(((tg2.y + 1u) * ntile) / P.ns * BEM_TG, P.n);\n"
        "    uint li = tg2.x * BEM_TG + tid;\n"
        "    bool live = li < P.count;\n"
        "    uint i = P.r0 + (live ? li : 0u);\n"
        "    float3 x = gc[i].xyz;\n"
        "    float4 s0 = np[ulong(tg2.y) * P.count + (live ? li : 0u)];\n"
        "    float2 accr = s0.xy, acci = s0.zw;\n"
        "    for (uint base = b0; base < b1; base += BEM_TG) {\n"
        "        uint j = base + tid;\n"
        "        if (j < P.n) stage_src(pv, gc, gn, ge, wa, j, tid, tc, tn, tw, tq);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = min(BEM_TG, P.n - base);\n"
        "        float vr = 0.0f, vi = 0.0f;\n"
        "        if (live) {\n"
        "            for (uint q0 = 0u; q0 < cnt; q0 += 32u) {\n"
        "                uint qn = min(32u, cnt - q0);\n"
        "                uint mk = 0u;\n"
        "                for (uint s = 0u; s < qn; s++) {\n"
        "                    uint q = q0 + s;\n"
        "                    float4 c = tc[q];\n"
        "                    float3 d = x - c.xyz;\n"
        "                    float d2 = (d.x * d.x + d.y * d.y) + d.z * d.z;\n"
        "                    if (d2 >= c.w) {\n"
        "                        if (base + q != i) far_add(x, c, tn[q], tw[q], P.helm, P.k, vr, vi);\n"
        "                    } else if (d2 >= tn[q].w && base + q != i) {\n"
        "                        mk |= 1u << s;\n"
        "                    }\n"
        "                }\n"
        "                while (mk != 0u) {\n"
        "                    uint q = q0 + ctz(mk);\n"
        "                    mk &= mk - 1u;\n"
        "                    float mr = 0.0f, mi = 0.0f;\n"
        "                    mid_add(x, tq, q, tn[q], tw[q], P.helm, P.k, mr, mi);\n"
        "                    accr = df_add_f(accr, mr);\n"
        "                    acci = df_add_f(acci, mi);\n"
        "                }\n"
        "            }\n"

        "        }\n"
        "        accr = df_add_f(accr, vr);\n"
        "        acci = df_add_f(acci, vi);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (!live) return;\n"
        "    if (P.ns > 1u) {\n"
        "        part[ulong(tg2.y) * P.count + li] = float4(accr, acci);\n"
        "        return;\n"
        "    }\n"
        "    mv_store(accr, acci, wz, y, st, P, i);\n"
        "}\n"
        "\n"
        "// Adds the slices of each row in order, so the result does not depend on\n"
        "// which slice finished first.\n"
        "kernel void bem_mv_join(\n"
        "    device const float4 *part [[buffer(0)]],\n"
        "    device const float2 *wz [[buffer(1)]],\n"
        "    device float *y [[buffer(2)]],\n"
        "    device BemState *st [[buffer(3)]],\n"
        "    constant MvP &P [[buffer(4)]],\n"
        "    uint li [[thread_position_in_grid]]) {\n"
        "    if (li >= P.count) return;\n"
        "    float4 q = part[li];\n"
        "    float2 accr = q.xy, acci = q.zw;\n"
        "    for (uint s = 1u; s < P.ns; s++) {\n"
        "        float4 o = part[ulong(s) * P.count + li];\n"
        "        accr = df_add(accr, o.xy);\n"
        "        acci = df_add(acci, o.zw);\n"
        "    }\n"
        "    mv_store(accr, acci, wz, y, st, P, P.r0 + li);\n"
        "}\n"
        "\n"
        "// ---------------- Exterior potential at arbitrary points ----------------\n"
        "static inline void ev_store(float2 accr, float2 acci, device float *val,\n"
        "                            device BemState *st, constant EvP &P, uint t) {\n"
        "    float yr = accr.x * BEM_INV_4PI + accr.y * BEM_INV_4PI;\n"
        "    float yi = acci.x * BEM_INV_4PI + acci.y * BEM_INV_4PI;\n"
        "    if (P.helm == 0u) {\n"
        "        val[t] = yr;\n"
        "        if (!isfinite(yr)) mark_of(st);\n"
        "    } else {\n"
        "        val[2ul * t] = yr;\n"
        "        val[2ul * t + 1ul] = yi;\n"
        "        if (!isfinite(yr) || !isfinite(yi)) mark_of(st);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Near pairs of each target, as bem_mv_near does for rows.\n"
        "kernel void bem_ev_near(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device const float4 *gc [[buffer(1)]],\n"
        "    device const float4 *gn [[buffer(2)]],\n"
        "    device const float2 *ge [[buffer(3)]],\n"
        "    device const float4 *wb [[buffer(4)]],\n"
        "    device const float *tg [[buffer(5)]],\n"
        "    device float4 *np [[buffer(6)]],\n"
        "    constant EvP &P [[buffer(7)]],\n"
        "    device const float4 *tb [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 tg2 [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup float4 tc[BEM_TG];\n"
        "    uint ntile = (P.n + BEM_TG - 1u) / BEM_TG;\n"
        "    uint b0 = (tg2.y * ntile) / P.ns * BEM_TG;\n"
        "    uint b1 = min(((tg2.y + 1u) * ntile) / P.ns * BEM_TG, P.n);\n"
        "    uint li = tg2.x * BEM_TG + tid;\n"
        "    bool live = li < P.count;\n"
        "    uint t = P.t0 + (live ? li : 0u);\n"
        "    ulong o = ulong(t) * 3ul;\n"
        "    float3 x = float3(tg[o], tg[o + 1ul], tg[o + 2ul]);\n"
        "    float3 xv[3];\n"
        "    BemGeo G = {pv, gc, gn, ge, P.helm, P.k};\n"
        "    float2 accr = float2(0.0f), acci = float2(0.0f);\n"
        "    for (uint base = b0; base < b1; base += BEM_TG) {\n"
        "        uint j = base + tid;\n"
        "        if (j < P.n) tc[tid] = float4(gc[j].xyz, min(gc[j].w, ge[j].y));\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = min(BEM_TG, P.n - base);\n"
        "        float4 bs = tb[base / BEM_TG];\n"
        "        float3 dc = x - bs.xyz;\n"
        "        if (live && dot3(dc, dc) < bs.w * bs.w) {\n"
        "            for (uint q0 = 0u; q0 < cnt; q0 += 32u) {\n"
        "                uint qn = min(32u, cnt - q0);\n"
        "                uint mk = 0u;\n"
        "                for (uint s = 0u; s < qn; s++) {\n"
        "                    float4 c = tc[q0 + s];\n"
        "                    float3 d = x - c.xyz;\n"
        "                    float d2 = (d.x * d.x + d.y * d.y) + d.z * d.z;\n"
        "                    if (d2 < c.w) mk |= 1u << s;\n"
        "                }\n"
        "                while (mk != 0u) {\n"
        "                    uint jj = base + q0 + ctz(mk);\n"
        "                    mk &= mk - 1u;\n"
        "                    float4 pr = pair_near(G, jj, x, xv, false);\n"
        "                    float4 w = wb[jj];\n"
        "                    float2 tt = cmul(pr.xy, w.xy) + cmul(pr.zw, w.zw);\n"
        "                    accr = df_add_f(accr, tt.x);\n"
        "                    acci = df_add_f(acci, tt.y);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (live) np[ulong(tg2.y) * P.count + li] = float4(accr, acci);\n"
        "}\n"
        "\n"
        "// Far and mid tiers of each target on top of the near sums, sliced as in\n"
        "// bem_matvec.\n"
        "kernel void bem_eval(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device const float4 *gc [[buffer(1)]],\n"
        "    device const float4 *gn [[buffer(2)]],\n"
        "    device const float2 *ge [[buffer(3)]],\n"
        "    device const float4 *wa [[buffer(4)]],\n"
        "    device const float *tg [[buffer(6)]],\n"
        "    device float *val [[buffer(7)]],\n"
        "    device BemState *st [[buffer(8)]],\n"
        "    constant EvP &P [[buffer(9)]],\n"
        "    device float4 *part [[buffer(10)]],\n"
        "    device const float4 *np [[buffer(11)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 tg2 [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup float4 tc[BEM_TG];\n"
        "    threadgroup float4 tn[BEM_TG];\n"
        "    threadgroup float4 tw[BEM_TG];\n"
        "    threadgroup packed_float3 tq[3u * BEM_TG];\n"
        "    uint ntile = (P.n + BEM_TG - 1u) / BEM_TG;\n"
        "    uint b0 = (tg2.y * ntile) / P.ns * BEM_TG;\n"
        "    uint b1 = min(((tg2.y + 1u) * ntile) / P.ns * BEM_TG, P.n);\n"
        "    uint li = tg2.x * BEM_TG + tid;\n"
        "    bool live = li < P.count;\n"
        "    uint t = P.t0 + (live ? li : 0u);\n"
        "    ulong o = ulong(t) * 3ul;\n"
        "    float3 x = float3(tg[o], tg[o + 1ul], tg[o + 2ul]);\n"
        "    float4 s0 = np[ulong(tg2.y) * P.count + (live ? li : 0u)];\n"
        "    float2 accr = s0.xy, acci = s0.zw;\n"
        "    for (uint base = b0; base < b1; base += BEM_TG) {\n"
        "        uint j = base + tid;\n"
        "        if (j < P.n) stage_src(pv, gc, gn, ge, wa, j, tid, tc, tn, tw, tq);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = min(BEM_TG, P.n - base);\n"
        "        float vr = 0.0f, vi = 0.0f;\n"
        "        if (live) {\n"
        "            for (uint q0 = 0u; q0 < cnt; q0 += 32u) {\n"
        "                uint qn = min(32u, cnt - q0);\n"
        "                uint mk = 0u;\n"
        "                for (uint s = 0u; s < qn; s++) {\n"
        "                    uint q = q0 + s;\n"
        "                    float4 c = tc[q];\n"
        "                    float3 d = x - c.xyz;\n"
        "                    float d2 = (d.x * d.x + d.y * d.y) + d.z * d.z;\n"
        "                    if (d2 >= c.w) {\n"
        "                        far_add(x, c, tn[q], tw[q], P.helm, P.k, vr, vi);\n"
        "                    } else if (d2 >= tn[q].w) {\n"
        "                        mk |= 1u << s;\n"
        "                    }\n"
        "                }\n"
        "                while (mk != 0u) {\n"
        "                    uint q = q0 + ctz(mk);\n"
        "                    mk &= mk - 1u;\n"
        "                    float mr = 0.0f, mi = 0.0f;\n"
        "                    mid_add(x, tq, q, tn[q], tw[q], P.helm, P.k, mr, mi);\n"
        "                    accr = df_add_f(accr, mr);\n"
        "                    acci = df_add_f(acci, mi);\n"
        "                }\n"
        "            }\n"

        "        }\n"
        "        accr = df_add_f(accr, vr);\n"
        "        acci = df_add_f(acci, vi);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (!live) return;\n"
        "    if (P.ns > 1u) {\n"
        "        part[ulong(tg2.y) * P.count + li] = float4(accr, acci);\n"
        "        return;\n"
        "    }\n"
        "    ev_store(accr, acci, val, st, P, t);\n"
        "}\n"
        "\n"
        "kernel void bem_ev_join(\n"
        "    device const float4 *part [[buffer(0)]],\n"
        "    device float *val [[buffer(1)]],\n"
        "    device BemState *st [[buffer(2)]],\n"
        "    constant EvP &P [[buffer(3)]],\n"
        "    uint li [[thread_position_in_grid]]) {\n"
        "    if (li >= P.count) return;\n"
        "    float4 q = part[li];\n"
        "    float2 accr = q.xy, acci = q.zw;\n"
        "    for (uint s = 1u; s < P.ns; s++) {\n"
        "        float4 o = part[ulong(s) * P.count + li];\n"
        "        accr = df_add(accr, o.xy);\n"
        "        acci = df_add(acci, o.zw);\n"
        "    }\n"
        "    ev_store(accr, acci, val, st, P, P.t0 + li);\n"
        "}\n"
        "\n"
        "// Laplace potential and field E = -grad u.\n"
        "kernel void bem_eval_field(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device const float4 *gc [[buffer(1)]],\n"
        "    device const float4 *gn [[buffer(2)]],\n"
        "    device const float2 *ge [[buffer(3)]],\n"
        "    device const float4 *wa [[buffer(4)]],\n"
        "    device const float4 *wb [[buffer(5)]],\n"
        "    device const float *tg [[buffer(6)]],\n"
        "    device float *val [[buffer(7)]],\n"
        "    device float *fld [[buffer(8)]],\n"
        "    device BemState *st [[buffer(9)]],\n"
        "    constant EvP &P [[buffer(10)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup float4 tc[BEM_TG];\n"
        "    threadgroup float4 tn[BEM_TG];\n"
        "    threadgroup float2 tw[BEM_TG];\n"
        "    uint li = tgid * BEM_TG + tid;\n"
        "    bool live = li < P.count;\n"
        "    uint t = P.t0 + (live ? li : 0u);\n"
        "    ulong o = ulong(t) * 3ul;\n"
        "    float3 x = float3(tg[o], tg[o + 1ul], tg[o + 2ul]);\n"
        "    float3 xv[3];\n"
        "    BemGeo G = {pv, gc, gn, ge, 0u, 0.0f};\n"
        "    float2 acc = float2(0.0f), ex = float2(0.0f), ey = float2(0.0f), ez = float2(0.0f);\n"
        "    for (uint base = 0u; base < P.n; base += BEM_TG) {\n"
        "        uint j = base + tid;\n"
        "        if (j < P.n) {\n"
        "            tc[tid] = gc[j];\n"
        "            tn[tid] = gn[j];\n"
        "            float4 w = wa[j];\n"
        "            tw[tid] = float2(w.x, w.z);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = min(BEM_TG, P.n - base);\n"
        "        float vv = 0.0f;\n"
        "        float3 vf = float3(0.0f);\n"
        "        if (live) {\n"
        "            for (uint q = 0u; q < cnt; q++) {\n"
        "                float4 c = tc[q];\n"
        "                float3 d = x - c.xyz;\n"
        "                float d2 = (d.x * d.x + d.y * d.y) + d.z * d.z;\n"
        "                if (d2 >= c.w) {\n"
        "                    float3 nn = tn[q].xyz;\n"
        "                    float2 w = tw[q];\n"
        "                    float inv_r = 1.0f / sqrt(d2);\n"
        "                    float3 r = d * inv_r;\n"
        "                    float cosv = dot3(r, nn);\n"
        "                    float u = cosv * inv_r;\n"
        "                    vv += inv_r * (w.x + u * w.y);\n"
        "                    float a1 = (w.x * inv_r) * inv_r;\n"
        "                    float b1 = ((w.y * inv_r) * inv_r) * inv_r;\n"
        "                    float c3 = 3.0f * cosv;\n"
        "                    vf += a1 * r - b1 * (nn - c3 * r);\n"
        "                } else {\n"
        "                    uint jj = base + q;\n"
        "                    float4 pr = pair_eval(G, jj, x, xv, false, false);\n"
        "                    float4 b = wb[jj];\n"
        "                    acc = df_add_f(acc, pr.x * b.x + pr.z * b.z);\n"
        "                    float3 gs, gdd;\n"
        "                    pair_grad_lap(G, jj, x, gs, gdd);\n"
        "                    float3 e = gs * b.x + gdd * b.z;\n"
        "                    ex = df_add_f(ex, -e.x);\n"
        "                    ey = df_add_f(ey, -e.y);\n"
        "                    ez = df_add_f(ez, -e.z);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        acc = df_add_f(acc, vv);\n"
        "        ex = df_add_f(ex, vf.x);\n"
        "        ey = df_add_f(ey, vf.y);\n"
        "        ez = df_add_f(ez, vf.z);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (!live) return;\n"
        "    float u = acc.x * BEM_INV_4PI + acc.y * BEM_INV_4PI;\n"
        "    float3 e = float3(ex.x * BEM_INV_4PI + ex.y * BEM_INV_4PI, ey.x * BEM_INV_4PI + ey.y * BEM_INV_4PI,\n"
        "                      ez.x * BEM_INV_4PI + ez.y * BEM_INV_4PI);\n"
        "    val[t] = u;\n"
        "    fld[o] = e.x;\n"
        "    fld[o + 1ul] = e.y;\n"
        "    fld[o + 2ul] = e.z;\n"
        "    if (!isfinite(u) || !isfinite(e.x) || !isfinite(e.y) || !isfinite(e.z)) mark_of(st);\n"
        "}\n"
        "\n"
        "// Helmholtz far-field amplitude (1/4pi) sum_j (A_j/3) sum_q exp(-ik d.y_q)\n"
        "// (bs_j - i k (d.n_j) gd_j) for directions d = targets / |targets|.\n"
        "kernel void bem_eval_far(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device const float4 *gn [[buffer(1)]],\n"
        "    device const float4 *wb [[buffer(2)]],\n"
        "    device const float *tg [[buffer(3)]],\n"
        "    device float *val [[buffer(4)]],\n"
        "    device BemState *st [[buffer(5)]],\n"
        "    constant EvP &P [[buffer(6)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup float4 tn[BEM_TG];\n"
        "    threadgroup float4 tb[BEM_TG];\n"
        "    threadgroup float tv[BEM_TG * 9u];\n"
        "    uint li = tgid * BEM_TG + tid;\n"
        "    bool live = li < P.count;\n"
        "    uint t = P.t0 + (live ? li : 0u);\n"
        "    ulong o = ulong(t) * 3ul;\n"
        "    float3 dr = float3(tg[o], tg[o + 1ul], tg[o + 2ul]);\n"
        "    float l = sqrt(dot3(dr, dr));\n"
        "    float3 dd = float3(dr.x / l, dr.y / l, dr.z / l);\n"
        "    float k = P.k;\n"
        "    float2 accr = float2(0.0f), acci = float2(0.0f);\n"
        "    for (uint base = 0u; base < P.n; base += BEM_TG) {\n"
        "        uint j = base + tid;\n"
        "        if (j < P.n) {\n"
        "            tn[tid] = gn[j];\n"
        "            tb[tid] = wb[j];\n"
        "            ulong po = ulong(j) * 9ul;\n"
        "            for (uint a = 0u; a < 9u; a++) tv[tid * 9u + a] = pv[po + a];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = min(BEM_TG, P.n - base);\n"
        "        float vr = 0.0f, vi = 0.0f;\n"
        "        if (live) {\n"
        "            for (uint q = 0u; q < cnt; q++) {\n"
        "                float4 g = tn[q];\n"
        "                float4 b = tb[q];\n"
        "                float dn = (dd.x * g.x + dd.y * g.y) + dd.z * g.z;\n"
        "                float wr = b.x + k * dn * b.w;\n"
        "                float wi = b.y - k * dn * b.z;\n"
        "                float er = 0.0f, ei = 0.0f;\n"
        "                for (int s = 0; s < 3; s++) {\n"
        "                    float3 yy;\n"
        "                    for (int a = 0; a < 3; a++) {\n"
        "                        yy[a] = (k_tri3_b[s][0] * tv[q * 9u + uint(a)] +\n"
        "                                 k_tri3_b[s][1] * tv[q * 9u + 3u + uint(a)]) +\n"
        "                                k_tri3_b[s][2] * tv[q * 9u + 6u + uint(a)];\n"
        "                    }\n"
        "                    float2 sc = bem_sincos(-k * dot3(dd, yy));\n"
        "                    er += sc.y;\n"
        "                    ei += sc.x;\n"
        "                }\n"
        "                float a3 = g.w * (1.0f / 3.0f);\n"
        "                float2 tt = cmul(float2(er * a3, ei * a3), float2(wr, wi));\n"
        "                vr += tt.x;\n"
        "                vi += tt.y;\n"
        "            }\n"
        "        }\n"
        "        accr = df_add_f(accr, vr);\n"
        "        acci = df_add_f(acci, vi);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (!live) return;\n"
        "    float yr = accr.x * BEM_INV_4PI + accr.y * BEM_INV_4PI;\n"
        "    float yi = acci.x * BEM_INV_4PI + acci.y * BEM_INV_4PI;\n"
        "    val[2ul * t] = yr;\n"
        "    val[2ul * t + 1ul] = yi;\n"
        "    if (!isfinite(yr) || !isfinite(yi)) mark_of(st);\n"
        "}\n"
        "\n"
        "// ---------------- Indirect-dispatch gate ----------------\n"
        "// cond 0: inputs valid. cond 1: GMRES step live. cond 2: GMRES cycle live.\n"
        "static inline bool gate_on(device const BemState *st, uint cond) {\n"
        "    if (st->err != 0u) return false;\n"
        "    if (cond == 0u) return true;\n"
        "    if (st->done != 0u || st->active == 0u) return false;\n"
        "    if (cond == 2u) return true;\n"
        "    return st->stop == 0u && st->iters < st->max_iters;\n"
        "}\n"
        "\n"
        "kernel void bem_gate(\n"
        "    device const BemState *st [[buffer(0)]],\n"
        "    device uint *args [[buffer(1)]],\n"
        "    constant GateP &P [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tid >= P.nslots) return;\n"
        "    bool on = gate_on(st, P.cond);\n"
        "    uint4 d = P.dims[tid];\n"
        "    uint b = (P.base + tid) * 4u;\n"
        "    args[b] = on ? d.x : 0u;\n"
        "    args[b + 1u] = on ? d.y : 0u;\n"
        "    args[b + 2u] = on ? d.z : 0u;\n"
        "    args[b + 3u] = 0u;\n"
        "}\n"
        "\n"
        "// Bounding sphere of each tile of BEM_TG centroids, widened by the largest\n"
        "// near radius in the tile: a point outside it has no near pair in the tile.\n"
        "kernel void bem_tiles(\n"
        "    device const float4 *gc [[buffer(0)]],\n"
        "    device const float2 *ge [[buffer(1)]],\n"
        "    device float4 *tb [[buffer(2)]],\n"
        "    constant uint &n [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg [[threadgroup_position_in_grid]],\n"
        "    uint sl [[thread_index_in_simdgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float red[BEM_TG / 32u][7];\n"
        "    uint j = tg * BEM_TG + tid;\n"
        "    float3 lo = float3(INFINITY), hi = float3(-INFINITY);\n"
        "    float rr = 0.0f;\n"
        "    if (j < n) {\n"
        "        float4 c = gc[j];\n"
        "        lo = c.xyz;\n"
        "        hi = c.xyz;\n"
        "        rr = sqrt(min(c.w, ge[j].y));\n"
        "    }\n"
        "    float v[7] = {simd_min(lo.x), simd_min(lo.y), simd_min(lo.z), simd_max(hi.x),\n"
        "                  simd_max(hi.y), simd_max(hi.z), simd_max(rr)};\n"
        "    if (sl == 0u) {\n"
        "        for (uint a = 0u; a < 7u; a++) red[sg][a] = v[a];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid != 0u) return;\n"
        "    for (uint g = 1u; g < BEM_TG / 32u; g++) {\n"
        "        for (uint a = 0u; a < 3u; a++) v[a] = min(v[a], red[g][a]);\n"
        "        for (uint a = 3u; a < 7u; a++) v[a] = max(v[a], red[g][a]);\n"
        "    }\n"
        "    float3 l = float3(v[0], v[1], v[2]), h = float3(v[3], v[4], v[5]);\n"
        "    float3 e = h - l;\n"
        "    float rad = 0.5f * sqrt(dot3(e, e));\n"
        "    tb[tg] = float4(0.5f * (l + h), (rad + v[6]) * 1.001f + 1.0e-30f);\n"
        "}\n"
        "\n"
        "\n"
        "// Dense operator for small solves: M_ij = (beta S_ij + gamma D_ij) / 4 pi with\n"
        "// the tiers of bem_assemble, rows ld entries apart and zero padding columns.\n"
        "kernel void bem_asm_op(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device const float4 *gc [[buffer(1)]],\n"
        "    device const float4 *gn [[buffer(2)]],\n"
        "    device const float2 *ge [[buffer(3)]],\n"
        "    device float *M [[buffer(4)]],\n"
        "    device BemState *st [[buffer(5)]],\n"
        "    constant OpP &P [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint j = gid.x, i = gid.y;\n"
        "    if (i >= P.n || j >= P.ld) return;\n"
        "    ulong e = ulong(i) * ulong(P.ld) + ulong(j);\n"
        "    float4 v = float4(0.0f);\n"
        "    if (j < P.n) {\n"
        "        float3 x = gc[i].xyz;\n"
        "        float4 c = gc[j];\n"
        "        float3 d = x - c.xyz;\n"
        "        float d2 = (d.x * d.x + d.y * d.y) + d.z * d.z;\n"
        "        if (d2 >= c.w && j != i) {\n"
        "            float4 g = gn[j];\n"
        "            point_kernel(d, g.xyz, g.w, P.helm, P.k, v);\n"
        "        } else {\n"
        "            BemGeo G = {pv, gc, gn, ge, P.helm, P.k};\n"
        "            float3 xv[3];\n"
        "            load_tri(pv, i, xv);\n"
        "            v = pair_eval(G, j, x, xv, true, j == i);\n"
        "        }\n"
        "        v *= BEM_INV_4PI;\n"
        "    }\n"
        "    if (P.helm != 0u) {\n"
        "        float2 m = cmul(float2(P.br, P.bi), v.xy) + cmul(float2(P.gr, P.gi), v.zw);\n"
        "        if (!isfinite(m.x) || !isfinite(m.y)) mark_of(st);\n"
        "        M[2ul * e] = m.x;\n"
        "        M[2ul * e + 1ul] = m.y;\n"
        "    } else {\n"
        "        float m = P.br * v.x + P.gr * v.z;\n"
        "        if (!isfinite(m)) mark_of(st);\n"
        "        M[e] = m;\n"
        "    }\n"
        "}\n"
        "\n"
        "// y = alpha z + M z over the dense operator: one simdgroup per row, threads\n"
        "// striding the row, then a fixed shuffle tree.\n"
        "kernel void bem_dense_mv(\n"
        "    device const float *M [[buffer(0)]],\n"
        "    device const float2 *wz [[buffer(1)]],\n"
        "    device float *y [[buffer(2)]],\n"
        "    device BemState *st [[buffer(3)]],\n"
        "    constant OpP &P [[buffer(4)]],\n"
        "    uint sl [[thread_index_in_simdgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint tg [[threadgroup_position_in_grid]]) {\n"
        "    uint i = tg * (BEM_TG / 32u) + sg;\n"
        "    if (i >= P.n) return;\n"
        "    float2 accr = float2(0.0f), acci = float2(0.0f);\n"
        "    if (P.helm != 0u) {\n"
        "        device const float4 *row = (device const float4 *)(M + 2ul * ulong(i) * ulong(P.ld));\n"
        "        for (uint q = sl; q < P.ld / 2u; q += 32u) {\n"
        "            float4 m = row[q];\n"
        "            uint j = 2u * q;\n"
        "            float2 z0 = j < P.n ? wz[j] : float2(0.0f);\n"
        "            float2 z1 = j + 1u < P.n ? wz[j + 1u] : float2(0.0f);\n"
        "            accr = df_add_f(accr, (m.x * z0.x - m.y * z0.y) + (m.z * z1.x - m.w * z1.y));\n"
        "            acci = df_add_f(acci, (m.x * z0.y + m.y * z0.x) + (m.z * z1.y + m.w * z1.x));\n"
        "        }\n"
        "    } else {\n"
        "        device const float4 *row = (device const float4 *)(M + ulong(i) * ulong(P.ld));\n"
        "        for (uint q = sl; q < P.ld / 4u; q += 32u) {\n"
        "            float4 m = row[q];\n"
        "            uint j = 4u * q;\n"
        "            float t = 0.0f;\n"
        "            for (uint a = 0u; a < 4u; a++) {\n"
        "                if (j + a < P.n) t += m[a] * wz[j + a].x;\n"
        "            }\n"
        "            accr = df_add_f(accr, t);\n"
        "        }\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float2 orr = float2(simd_shuffle_down(accr.x, off), simd_shuffle_down(accr.y, off));\n"
        "        float2 oi = float2(simd_shuffle_down(acci.x, off), simd_shuffle_down(acci.y, off));\n"
        "        accr = df_add(accr, orr);\n"
        "        acci = df_add(acci, oi);\n"
        "    }\n"
        "    if (sl != 0u) return;\n"
        "    float2 z = wz[i];\n"
        "    float yr = (P.ar * z.x - P.ai * z.y) + (accr.x + accr.y);\n"
        "    float yi = (P.ar * z.y + P.ai * z.x) + (acci.x + acci.y);\n"
        "    if (P.helm == 0u) {\n"
        "        y[i] = yr;\n"
        "        if (!isfinite(yr)) mark_of(st);\n"
        "    } else {\n"
        "        y[2ul * i] = yr;\n"
        "        y[2ul * i + 1ul] = yi;\n"
        "        if (!isfinite(yr) || !isfinite(yi)) mark_of(st);\n"
        "    }\n"
        "}\n"
        "\n"
        "\n"
        "kernel void bem_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                         constant uint &cnt [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < cnt) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "// ---------------- Overflow-proof scaled norms and summaries ----------------\n"
        "// Slot s receives nrm_scale (largest finite magnitude, or 1), nrm_hi/lo\n"
        "// (sum of squares of v / scale) and nrm_root = sqrt(sum).\n"
        "kernel void bem_max1(\n"
        "    device const float *buf [[buffer(0)]],\n"
        "    device float *part [[buffer(1)]],\n"
        "    device BemState *st [[buffer(2)]],\n"
        "    constant RedP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint n_tgs [[threadgroups_per_grid]]) {\n"
        "    threadgroup float sm[8];\n"
        "    float mx = 0.0f;\n"
        "    bool bad = false;\n"
        "    if (P.skip_err == 0u || st->err == 0u) {\n"
        "        for (uint i = tgid * BEM_TG + tid; i < P.count; i += n_tgs * BEM_TG) {\n"
        "            float m;\n"
        "            if (P.cpx != 0u) {\n"
        "                float2 v = float2(buf[2ul * i], buf[2ul * i + 1ul]);\n"
        "                if (!isfinite(v.x) || !isfinite(v.y)) { bad = true; m = 0.0f; }\n"
        "                else m = max(fabs(v.x), fabs(v.y));\n"
        "            } else {\n"
        "                float v = buf[i];\n"
        "                if (!isfinite(v)) { bad = true; m = 0.0f; }\n"
        "                else m = fabs(v);\n"
        "            }\n"
        "            mx = max(mx, m);\n"
        "        }\n"
        "    }\n"
        "    if (bad && P.check != 0u) mark_of(st);\n"
        "    float sg = simd_max(mx);\n"
        "    if ((tid & 31u) == 0u) sm[tid >> 5u] = sg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float g = sm[0];\n"
        "        for (uint s = 1u; s < 8u; s++) g = max(g, sm[s]);\n"
        "        part[tgid] = g;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float red_scale(device const float *part, uint n_tgs) {\n"
        "    float g = 0.0f;\n"
        "    for (uint i = 0u; i < n_tgs; i++) g = max(g, part[i]);\n"
        "    return g >= BEM_TINY ? g : 1.0f;\n"
        "}\n"
        "\n"
        "kernel void bem_sq1(\n"
        "    device const float *buf [[buffer(0)]],\n"
        "    device const float *part_mx [[buffer(1)]],\n"
        "    device float4 *part_sq [[buffer(2)]],\n"
        "    device const BemState *st [[buffer(3)]],\n"
        "    constant RedP &P [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint n_tgs [[threadgroups_per_grid]]) {\n"
        "    threadgroup float4 sm[8];\n"
        "    threadgroup float sc_s;\n"
        "    if (tid == 0u) sc_s = red_scale(part_mx, P.n_tgs);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float sc = sc_s;\n"
        "    float2 acc = float2(0.0f);\n"
        "    float pk = 0.0f;\n"
        "    if (P.skip_err == 0u || st->err == 0u) {\n"
        "        for (uint i = tgid * BEM_TG + tid; i < P.count; i += n_tgs * BEM_TG) {\n"
        "            if (P.cpx != 0u) {\n"
        "                float2 v = float2(buf[2ul * i], buf[2ul * i + 1ul]);\n"
        "                if (isfinite(v.x) && isfinite(v.y)) {\n"
        "                    float rx = v.x / sc, ry = v.y / sc;\n"
        "                    float m2 = rx * rx + ry * ry;\n"
        "                    acc = df_add_f(acc, m2);\n"
        "                    pk = max(pk, m2);\n"
        "                }\n"
        "            } else {\n"
        "                float v = buf[i];\n"
        "                if (isfinite(v)) {\n"
        "                    float rv = v / sc;\n"
        "                    float m2 = rv * rv;\n"
        "                    acc = df_add_f(acc, m2);\n"
        "                    pk = max(pk, m2);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        acc = df_add(acc, float2(simd_shuffle_down(acc.x, off), simd_shuffle_down(acc.y, off)));\n"
        "    }\n"
        "    pk = simd_max(pk);\n"
        "    if ((tid & 31u) == 0u) sm[tid >> 5u] = float4(acc, pk, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float2 g = sm[0].xy;\n"
        "        float mpk = sm[0].z;\n"
        "        for (uint s = 1u; s < 8u; s++) {\n"
        "            g = df_add(g, sm[s].xy);\n"
        "            mpk = max(mpk, sm[s].z);\n"
        "        }\n"
        "        part_sq[tgid] = float4(g, mpk, 0.0f);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bem_sq2(\n"
        "    device const float4 *part_sq [[buffer(0)]],\n"
        "    device const float *part_mx [[buffer(1)]],\n"
        "    device BemState *st [[buffer(2)]],\n"
        "    device float *sum_out [[buffer(3)]],\n"
        "    constant RedP &P [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float4 sm[8];\n"
        "    float2 acc = float2(0.0f);\n"
        "    float pk = 0.0f;\n"
        "    for (uint i = tid; i < P.n_tgs; i += BEM_TG) {\n"
        "        float4 p = part_sq[i];\n"
        "        acc = df_add(acc, p.xy);\n"
        "        pk = max(pk, p.z);\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        acc = df_add(acc, float2(simd_shuffle_down(acc.x, off), simd_shuffle_down(acc.y, off)));\n"
        "    }\n"
        "    pk = simd_max(pk);\n"
        "    if ((tid & 31u) == 0u) sm[tid >> 5u] = float4(acc, pk, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid != 0u) return;\n"
        "    float2 g = sm[0].xy;\n"
        "    float mpk = sm[0].z;\n"
        "    for (uint s = 1u; s < 8u; s++) {\n"
        "        g = df_add(g, sm[s].xy);\n"
        "        mpk = max(mpk, sm[s].z);\n"
        "    }\n"
        "    float cmax = 0.0f;\n"
        "    for (uint i = 0u; i < P.n_tgs; i++) cmax = max(cmax, part_mx[i]);\n"
        "    float sc = cmax >= BEM_TINY ? cmax : 1.0f;\n"
        "    float peak_u = sqrt(max(0.0f, mpk));\n"
        "    uint s = P.slot;\n"
        "    st->nrm_scale[s] = sc;\n"
        "    st->nrm_hi[s] = g.x;\n"
        "    st->nrm_lo[s] = g.y;\n"
        "    st->nrm_root[s] = sqrt(max(0.0f, g.x + g.y));\n"
        "    if (s == 0u) st->peak = peak_u;\n"
        "    if (P.write_sum != 0u) {\n"
        "        uint ef = st->err;\n"
        "        uint code = (ef & 1u) != 0u ? 1u : (((ef & 2u) != 0u || st->oflow != 0u) ? 2u : 0u);\n"
        "        float rms = 0.0f, peak = 0.0f;\n"
        "        if (ef == 0u) {\n"
        "            rms = sc * sqrt(max(0.0f, (g.x + g.y) / max(1.0f, float(P.count))));\n"
        "            peak = sc * peak_u;\n"
        "        }\n"
        "        sum_out[0] = rms;\n"
        "        sum_out[1] = peak;\n"
        "        sum_out[2] = float(st->iters);\n"
        "        sum_out[3] = float(code);\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Metal Shading Language Part 3: Morton Treecode
// ---------------------------------------------------------------------------

static NSString *bem_msl_part3(void)
{
    return @
        "\n"
        "// ---------------- Morton-ordered treecode ----------------\n"
        "struct FmP {\n"
        "    uint n, P, leaf, nl;\n"
        "    uint helm, npad, g0, gcount;\n"
        "    uint lo, hi, kk, jj;\n"
        "    float k, theta, far_ratio;\n"
        "    uint ksub;\n"
        "    float ar, ai, pad1, pad2;\n"
        "};\n"
        "\n"
        "template <typename T>\n"
        "static inline void p2m(thread T *C, float dx, float dy, float dz, float nx, float ny,\n"
        "                       float nz, T s, T d) {\n"
        "    float t100 = dx;\n"
        "    float t010 = dy;\n"
        "    float t001 = dz;\n"
        "    float t200 = t100 * dx * 0.5f;\n"
        "    float t110 = t010 * dx;\n"
        "    float t101 = t001 * dx;\n"
        "    float t020 = t010 * dy * 0.5f;\n"
        "    float t011 = t001 * dy;\n"
        "    float t002 = t001 * dz * 0.5f;\n"
        "    float t300 = t200 * dx * 0.3333333333333333f;\n"
        "    float t210 = t110 * dx * 0.5f;\n"
        "    float t201 = t101 * dx * 0.5f;\n"
        "    float t120 = t020 * dx;\n"
        "    float t111 = t011 * dx;\n"
        "    float t102 = t002 * dx;\n"
        "    float t030 = t020 * dy * 0.3333333333333333f;\n"
        "    float t021 = t011 * dy * 0.5f;\n"
        "    float t012 = t002 * dy;\n"
        "    float t003 = t002 * dz * 0.3333333333333333f;\n"
        "    float t400 = t300 * dx * 0.25f;\n"
        "    float t310 = t210 * dx * 0.3333333333333333f;\n"
        "    float t301 = t201 * dx * 0.3333333333333333f;\n"
        "    float t220 = t120 * dx * 0.5f;\n"
        "    float t211 = t111 * dx * 0.5f;\n"
        "    float t202 = t102 * dx * 0.5f;\n"
        "    float t130 = t030 * dx;\n"
        "    float t121 = t021 * dx;\n"
        "    float t112 = t012 * dx;\n"
        "    float t103 = t003 * dx;\n"
        "    float t040 = t030 * dy * 0.25f;\n"
        "    float t031 = t021 * dy * 0.3333333333333333f;\n"
        "    float t022 = t012 * dy * 0.5f;\n"
        "    float t013 = t003 * dy;\n"
        "    float t004 = t003 * dz * 0.25f;\n"
        "    C[0] += s;\n"
        "    { float u = nx; C[1] += s * t100 + d * u; }\n"
        "    { float u = ny; C[2] += s * t010 + d * u; }\n"
        "    { float u = nz; C[3] += s * t001 + d * u; }\n"
        "    { float u = nx * t100; C[4] += s * t200 + d * u; }\n"
        "    { float u = nx * t010 + ny * t100; C[5] += s * t110 + d * u; }\n"
        "    { float u = nx * t001 + nz * t100; C[6] += s * t101 + d * u; }\n"
        "    { float u = ny * t010; C[7] += s * t020 + d * u; }\n"
        "    { float u = ny * t001 + nz * t010; C[8] += s * t011 + d * u; }\n"
        "    { float u = nz * t001; C[9] += s * t002 + d * u; }\n"
        "    { float u = nx * t200; C[10] += s * t300 + d * u; }\n"
        "    { float u = nx * t110 + ny * t200; C[11] += s * t210 + d * u; }\n"
        "    { float u = nx * t101 + nz * t200; C[12] += s * t201 + d * u; }\n"
        "    { float u = nx * t020 + ny * t110; C[13] += s * t120 + d * u; }\n"
        "    { float u = nx * t011 + ny * t101 + nz * t110; C[14] += s * t111 + d * u; }\n"
        "    { float u = nx * t002 + nz * t101; C[15] += s * t102 + d * u; }\n"
        "    { float u = ny * t020; C[16] += s * t030 + d * u; }\n"
        "    { float u = ny * t011 + nz * t020; C[17] += s * t021 + d * u; }\n"
        "    { float u = ny * t002 + nz * t011; C[18] += s * t012 + d * u; }\n"
        "    { float u = nz * t002; C[19] += s * t003 + d * u; }\n"
        "    { float u = nx * t300; C[20] += s * t400 + d * u; }\n"
        "    { float u = nx * t210 + ny * t300; C[21] += s * t310 + d * u; }\n"
        "    { float u = nx * t201 + nz * t300; C[22] += s * t301 + d * u; }\n"
        "    { float u = nx * t120 + ny * t210; C[23] += s * t220 + d * u; }\n"
        "    { float u = nx * t111 + ny * t201 + nz * t210; C[24] += s * t211 + d * u; }\n"
        "    { float u = nx * t102 + nz * t201; C[25] += s * t202 + d * u; }\n"
        "    { float u = nx * t030 + ny * t120; C[26] += s * t130 + d * u; }\n"
        "    { float u = nx * t021 + ny * t111 + nz * t120; C[27] += s * t121 + d * u; }\n"
        "    { float u = nx * t012 + ny * t102 + nz * t111; C[28] += s * t112 + d * u; }\n"
        "    { float u = nx * t003 + nz * t102; C[29] += s * t103 + d * u; }\n"
        "    { float u = ny * t030; C[30] += s * t040 + d * u; }\n"
        "    { float u = ny * t021 + nz * t030; C[31] += s * t031 + d * u; }\n"
        "    { float u = ny * t012 + nz * t021; C[32] += s * t022 + d * u; }\n"
        "    { float u = ny * t003 + nz * t012; C[33] += s * t013 + d * u; }\n"
        "    { float u = nz * t003; C[34] += s * t004 + d * u; }\n"
        "}\n"
        "\n"
        "template <typename T>\n"
        "static inline void m2m(thread T *C, thread const T *Q, float tx, float ty, float tz) {\n"
        "    float t100 = tx;\n"
        "    float t010 = ty;\n"
        "    float t001 = tz;\n"
        "    float t200 = t100 * tx * 0.5f;\n"
        "    float t110 = t010 * tx;\n"
        "    float t101 = t001 * tx;\n"
        "    float t020 = t010 * ty * 0.5f;\n"
        "    float t011 = t001 * ty;\n"
        "    float t002 = t001 * tz * 0.5f;\n"
        "    float t300 = t200 * tx * 0.3333333333333333f;\n"
        "    float t210 = t110 * tx * 0.5f;\n"
        "    float t201 = t101 * tx * 0.5f;\n"
        "    float t120 = t020 * tx;\n"
        "    float t111 = t011 * tx;\n"
        "    float t102 = t002 * tx;\n"
        "    float t030 = t020 * ty * 0.3333333333333333f;\n"
        "    float t021 = t011 * ty * 0.5f;\n"
        "    float t012 = t002 * ty;\n"
        "    float t003 = t002 * tz * 0.3333333333333333f;\n"
        "    float t400 = t300 * tx * 0.25f;\n"
        "    float t310 = t210 * tx * 0.3333333333333333f;\n"
        "    float t301 = t201 * tx * 0.3333333333333333f;\n"
        "    float t220 = t120 * tx * 0.5f;\n"
        "    float t211 = t111 * tx * 0.5f;\n"
        "    float t202 = t102 * tx * 0.5f;\n"
        "    float t130 = t030 * tx;\n"
        "    float t121 = t021 * tx;\n"
        "    float t112 = t012 * tx;\n"
        "    float t103 = t003 * tx;\n"
        "    float t040 = t030 * ty * 0.25f;\n"
        "    float t031 = t021 * ty * 0.3333333333333333f;\n"
        "    float t022 = t012 * ty * 0.5f;\n"
        "    float t013 = t003 * ty;\n"
        "    float t004 = t003 * tz * 0.25f;\n"
        "    C[0] += Q[0];\n"
        "    C[1] += Q[0] * t100 + Q[1];\n"
        "    C[2] += Q[0] * t010 + Q[2];\n"
        "    C[3] += Q[0] * t001 + Q[3];\n"
        "    C[4] += Q[0] * t200 + Q[1] * t100 + Q[4];\n"
        "    C[5] += Q[0] * t110 + Q[1] * t010 + Q[2] * t100 + Q[5];\n"
        "    C[6] += Q[0] * t101 + Q[1] * t001 + Q[3] * t100 + Q[6];\n"
        "    C[7] += Q[0] * t020 + Q[2] * t010 + Q[7];\n"
        "    C[8] += Q[0] * t011 + Q[2] * t001 + Q[3] * t010 + Q[8];\n"
        "    C[9] += Q[0] * t002 + Q[3] * t001 + Q[9];\n"
        "    C[10] += Q[0] * t300 + Q[1] * t200 + Q[4] * t100 + Q[10];\n"
        "    C[11] += Q[0] * t210 + Q[1] * t110 + Q[2] * t200 + Q[4] * t010 + Q[5] * t100 + Q[11];\n"
        "    C[12] += Q[0] * t201 + Q[1] * t101 + Q[3] * t200 + Q[4] * t001 + Q[6] * t100 + Q[12];\n"
        "    C[13] += Q[0] * t120 + Q[1] * t020 + Q[2] * t110 + Q[5] * t010 + Q[7] * t100 + Q[13];\n"
        "    C[14] += Q[0] * t111 + Q[1] * t011 + Q[2] * t101 + Q[3] * t110 + Q[5] * t001 + Q[6] * t010 + Q[8] * t100 + Q[14];\n"
        "    C[15] += Q[0] * t102 + Q[1] * t002 + Q[3] * t101 + Q[6] * t001 + Q[9] * t100 + Q[15];\n"
        "    C[16] += Q[0] * t030 + Q[2] * t020 + Q[7] * t010 + Q[16];\n"
        "    C[17] += Q[0] * t021 + Q[2] * t011 + Q[3] * t020 + Q[7] * t001 + Q[8] * t010 + Q[17];\n"
        "    C[18] += Q[0] * t012 + Q[2] * t002 + Q[3] * t011 + Q[8] * t001 + Q[9] * t010 + Q[18];\n"
        "    C[19] += Q[0] * t003 + Q[3] * t002 + Q[9] * t001 + Q[19];\n"
        "    C[20] += Q[0] * t400 + Q[1] * t300 + Q[4] * t200 + Q[10] * t100 + Q[20];\n"
        "    C[21] += Q[0] * t310 + Q[1] * t210 + Q[2] * t300 + Q[4] * t110 + Q[5] * t200 + Q[10] * t010 + Q[11] * t100 + Q[21];\n"
        "    C[22] += Q[0] * t301 + Q[1] * t201 + Q[3] * t300 + Q[4] * t101 + Q[6] * t200 + Q[10] * t001 + Q[12] * t100 + Q[22];\n"
        "    C[23] += Q[0] * t220 + Q[1] * t120 + Q[2] * t210 + Q[4] * t020 + Q[5] * t110 + Q[7] * t200 + Q[11] * t010 + Q[13] * t100 + Q[23];\n"
        "    C[24] += Q[0] * t211 + Q[1] * t111 + Q[2] * t201 + Q[3] * t210 + Q[4] * t011 + Q[5] * t101 + Q[6] * t110 + Q[8] * t200 + Q[11] * t001 + Q[12] * t010 + Q[14] * t100 + Q[24];\n"
        "    C[25] += Q[0] * t202 + Q[1] * t102 + Q[3] * t201 + Q[4] * t002 + Q[6] * t101 + Q[9] * t200 + Q[12] * t001 + Q[15] * t100 + Q[25];\n"
        "    C[26] += Q[0] * t130 + Q[1] * t030 + Q[2] * t120 + Q[5] * t020 + Q[7] * t110 + Q[13] * t010 + Q[16] * t100 + Q[26];\n"
        "    C[27] += Q[0] * t121 + Q[1] * t021 + Q[2] * t111 + Q[3] * t120 + Q[5] * t011 + Q[6] * t020 + Q[7] * t101 + Q[8] * t110 + Q[13] * t001 + Q[14] * t010 + Q[17] * t100 + Q[27];\n"
        "    C[28] += Q[0] * t112 + Q[1] * t012 + Q[2] * t102 + Q[3] * t111 + Q[5] * t002 + Q[6] * t011 + Q[8] * t101 + Q[9] * t110 + Q[14] * t001 + Q[15] * t010 + Q[18] * t100 + Q[28];\n"
        "    C[29] += Q[0] * t103 + Q[1] * t003 + Q[3] * t102 + Q[6] * t002 + Q[9] * t101 + Q[15] * t001 + Q[19] * t100 + Q[29];\n"
        "    C[30] += Q[0] * t040 + Q[2] * t030 + Q[7] * t020 + Q[16] * t010 + Q[30];\n"
        "    C[31] += Q[0] * t031 + Q[2] * t021 + Q[3] * t030 + Q[7] * t011 + Q[8] * t020 + Q[16] * t001 + Q[17] * t010 + Q[31];\n"
        "    C[32] += Q[0] * t022 + Q[2] * t012 + Q[3] * t021 + Q[7] * t002 + Q[8] * t011 + Q[9] * t020 + Q[17] * t001 + Q[18] * t010 + Q[32];\n"
        "    C[33] += Q[0] * t013 + Q[2] * t003 + Q[3] * t012 + Q[8] * t002 + Q[9] * t011 + Q[18] * t001 + Q[19] * t010 + Q[33];\n"
        "    C[34] += Q[0] * t004 + Q[3] * t003 + Q[9] * t002 + Q[19] * t001 + Q[34];\n"
        "}\n"
        "\n"
        "static float m2p_lap(device const float *C, float rc, float3 R) {\n"
        "    float r2 = dot3(R, R);\n"
        "    float rinv = 1.0f / sqrt(r2);\n"
        "    float rx = R.x * rinv, ry = R.y * rinv, rz = R.z * rinv;\n"
        "    float ro1 = rc * rinv;\n"
        "    float ro2 = ro1 * ro1;\n"
        "    float ro3 = ro2 * ro1;\n"
        "    float ro4 = ro2 * ro2;\n"
        "    float m010 = ry;\n"
        "    float m001 = rz;\n"
        "    float m100 = rx;\n"
        "    float m101 = m001 * rx;\n"
        "    float m110 = m010 * rx;\n"
        "    float m020 = m010 * ry;\n"
        "    float m200 = m100 * rx;\n"
        "    float m011 = m001 * ry;\n"
        "    float m002 = m001 * rz;\n"
        "    float m210 = m110 * rx;\n"
        "    float m030 = m020 * ry;\n"
        "    float m021 = m011 * ry;\n"
        "    float m300 = m200 * rx;\n"
        "    float m201 = m101 * rx;\n"
        "    float m012 = m002 * ry;\n"
        "    float m003 = m002 * rz;\n"
        "    float m120 = m020 * rx;\n"
        "    float m102 = m002 * rx;\n"
        "    float m111 = m011 * rx;\n"
        "    float m202 = m102 * rx;\n"
        "    float m013 = m003 * ry;\n"
        "    float m130 = m030 * rx;\n"
        "    float m004 = m003 * rz;\n"
        "    float m022 = m012 * ry;\n"
        "    float m400 = m300 * rx;\n"
        "    float m121 = m021 * rx;\n"
        "    float m040 = m030 * ry;\n"
        "    float m112 = m012 * rx;\n"
        "    float m103 = m003 * rx;\n"
        "    float m220 = m120 * rx;\n"
        "    float m211 = m111 * rx;\n"
        "    float m031 = m021 * ry;\n"
        "    float m310 = m210 * rx;\n"
        "    float m301 = m201 * rx;\n"
        "    float w0 = C[0];\n"
        "    float w1 = ro1 * (m100 * (-C[1]) + m010 * (-C[2]) + m001 * (-C[3])) + ro2 * ((C[4] + C[7] + C[9]));\n"
        "    float w2 = ro2 * (m200 * C[4] + m110 * C[5] + m101 * C[6] + m020 * C[7] + m011 * C[8] + m002 * C[9]) + ro3 * (m100 * (-3.0f * C[10] - C[13] - C[15]) + m010 * (-C[11] - 3.0f * C[16] - C[18]) + m001 * (-C[12] - C[17] - 3.0f * C[19])) + ro4 * ((3.0f * C[20] + C[23] + C[25] + 3.0f * C[30] + C[32] + 3.0f * C[34]));\n"
        "    float w3 = ro3 * (m300 * (-C[10]) + m210 * (-C[11]) + m201 * (-C[12]) + m120 * (-C[13]) + m111 * (-C[14]) + m102 * (-C[15]) + m030 * (-C[16]) + m021 * (-C[17]) + m012 * (-C[18]) + m003 * (-C[19])) + ro4 * (m200 * (6.0f * C[20] + C[23] + C[25]) + m110 * (3.0f * C[21] + 3.0f * C[26] + C[28]) + m101 * (3.0f * C[22] + C[27] + 3.0f * C[29]) + m020 * (C[23] + 6.0f * C[30] + C[32]) + m011 * (C[24] + 3.0f * C[31] + 3.0f * C[33]) + m002 * (C[25] + C[32] + 6.0f * C[34]));\n"
        "    float w4 = ro4 * (m400 * C[20] + m310 * C[21] + m301 * C[22] + m220 * C[23] + m211 * C[24] + m202 * C[25] + m130 * C[26] + m121 * C[27] + m112 * C[28] + m103 * C[29] + m040 * C[30] + m031 * C[31] + m022 * C[32] + m013 * C[33] + m004 * C[34]);\n"
        "    return rinv * ((((w0 - w1) + 3.0f * w2) - 15.0f * w3) + 105.0f * w4);\n"
        "}\n"
        "\n"
        "static float2 m2p_helm(device const float2 *C, float rc, float k, float3 R) {\n"
        "    float r2 = dot3(R, R);\n"
        "    float rinv = 1.0f / sqrt(r2);\n"
        "    float rx = R.x * rinv, ry = R.y * rinv, rz = R.z * rinv;\n"
        "    float ro1 = rc * rinv;\n"
        "    float ro2 = ro1 * ro1;\n"
        "    float ro3 = ro2 * ro1;\n"
        "    float ro4 = ro2 * ro2;\n"
        "    float m010 = ry;\n"
        "    float m001 = rz;\n"
        "    float m100 = rx;\n"
        "    float m101 = m001 * rx;\n"
        "    float m110 = m010 * rx;\n"
        "    float m020 = m010 * ry;\n"
        "    float m200 = m100 * rx;\n"
        "    float m011 = m001 * ry;\n"
        "    float m002 = m001 * rz;\n"
        "    float m210 = m110 * rx;\n"
        "    float m030 = m020 * ry;\n"
        "    float m021 = m011 * ry;\n"
        "    float m300 = m200 * rx;\n"
        "    float m201 = m101 * rx;\n"
        "    float m012 = m002 * ry;\n"
        "    float m003 = m002 * rz;\n"
        "    float m120 = m020 * rx;\n"
        "    float m102 = m002 * rx;\n"
        "    float m111 = m011 * rx;\n"
        "    float m202 = m102 * rx;\n"
        "    float m013 = m003 * ry;\n"
        "    float m130 = m030 * rx;\n"
        "    float m004 = m003 * rz;\n"
        "    float m022 = m012 * ry;\n"
        "    float m400 = m300 * rx;\n"
        "    float m121 = m021 * rx;\n"
        "    float m040 = m030 * ry;\n"
        "    float m112 = m012 * rx;\n"
        "    float m103 = m003 * rx;\n"
        "    float m220 = m120 * rx;\n"
        "    float m211 = m111 * rx;\n"
        "    float m031 = m021 * ry;\n"
        "    float m310 = m210 * rx;\n"
        "    float m301 = m201 * rx;\n"
        "    float w0r = C[0].x;\n"
        "    float w0i = C[0].y;\n"
        "    float w1r = ro1 * (m100 * (-C[1].x) + m010 * (-C[2].x) + m001 * (-C[3].x)) + ro2 * ((C[4].x + C[7].x + C[9].x));\n"
        "    float w1i = ro1 * (m100 * (-C[1].y) + m010 * (-C[2].y) + m001 * (-C[3].y)) + ro2 * ((C[4].y + C[7].y + C[9].y));\n"
        "    float w2r = ro2 * (m200 * C[4].x + m110 * C[5].x + m101 * C[6].x + m020 * C[7].x + m011 * C[8].x + m002 * C[9].x) + ro3 * (m100 * (-3.0f * C[10].x - C[13].x - C[15].x) + m010 * (-C[11].x - 3.0f * C[16].x - C[18].x) + m001 * (-C[12].x - C[17].x - 3.0f * C[19].x)) + ro4 * ((3.0f * C[20].x + C[23].x + C[25].x + 3.0f * C[30].x + C[32].x + 3.0f * C[34].x));\n"
        "    float w2i = ro2 * (m200 * C[4].y + m110 * C[5].y + m101 * C[6].y + m020 * C[7].y + m011 * C[8].y + m002 * C[9].y) + ro3 * (m100 * (-3.0f * C[10].y - C[13].y - C[15].y) + m010 * (-C[11].y - 3.0f * C[16].y - C[18].y) + m001 * (-C[12].y - C[17].y - 3.0f * C[19].y)) + ro4 * ((3.0f * C[20].y + C[23].y + C[25].y + 3.0f * C[30].y + C[32].y + 3.0f * C[34].y));\n"
        "    float w3r = ro3 * (m300 * (-C[10].x) + m210 * (-C[11].x) + m201 * (-C[12].x) + m120 * (-C[13].x) + m111 * (-C[14].x) + m102 * (-C[15].x) + m030 * (-C[16].x) + m021 * (-C[17].x) + m012 * (-C[18].x) + m003 * (-C[19].x)) + ro4 * (m200 * (6.0f * C[20].x + C[23].x + C[25].x) + m110 * (3.0f * C[21].x + 3.0f * C[26].x + C[28].x) + m101 * (3.0f * C[22].x + C[27].x + 3.0f * C[29].x) + m020 * (C[23].x + 6.0f * C[30].x + C[32].x) + m011 * (C[24].x + 3.0f * C[31].x + 3.0f * C[33].x) + m002 * (C[25].x + C[32].x + 6.0f * C[34].x));\n"
        "    float w3i = ro3 * (m300 * (-C[10].y) + m210 * (-C[11].y) + m201 * (-C[12].y) + m120 * (-C[13].y) + m111 * (-C[14].y) + m102 * (-C[15].y) + m030 * (-C[16].y) + m021 * (-C[17].y) + m012 * (-C[18].y) + m003 * (-C[19].y)) + ro4 * (m200 * (6.0f * C[20].y + C[23].y + C[25].y) + m110 * (3.0f * C[21].y + 3.0f * C[26].y + C[28].y) + m101 * (3.0f * C[22].y + C[27].y + 3.0f * C[29].y) + m020 * (C[23].y + 6.0f * C[30].y + C[32].y) + m011 * (C[24].y + 3.0f * C[31].y + 3.0f * C[33].y) + m002 * (C[25].y + C[32].y + 6.0f * C[34].y));\n"
        "    float w4r = ro4 * (m400 * C[20].x + m310 * C[21].x + m301 * C[22].x + m220 * C[23].x + m211 * C[24].x + m202 * C[25].x + m130 * C[26].x + m121 * C[27].x + m112 * C[28].x + m103 * C[29].x + m040 * C[30].x + m031 * C[31].x + m022 * C[32].x + m013 * C[33].x + m004 * C[34].x);\n"
        "    float w4i = ro4 * (m400 * C[20].y + m310 * C[21].y + m301 * C[22].y + m220 * C[23].y + m211 * C[24].y + m202 * C[25].y + m130 * C[26].y + m121 * C[27].y + m112 * C[28].y + m103 * C[29].y + m040 * C[30].y + m031 * C[31].y + m022 * C[32].y + m013 * C[33].y + m004 * C[34].y);\n"
        "    float x = k * (r2 * rinv);\n"
        "    float x2 = x * x;\n"
        "    float p1r = -1.0f, p1i = x;\n"
        "    float p2r = 3.0f - x2, p2i = -3.0f * x;\n"
        "    float p3r = -15.0f + 6.0f * x2, p3i = x * (15.0f - x2);\n"
        "    float p4r = (105.0f - 45.0f * x2) + x2 * x2, p4i = x * (-105.0f + 10.0f * x2);\n"
        "    float sr = w0r, si = w0i;\n"
        "    sr += p1r * w1r - p1i * w1i;\n"
        "    si += p1r * w1i + p1i * w1r;\n"
        "    sr += p2r * w2r - p2i * w2i;\n"
        "    si += p2r * w2i + p2i * w2r;\n"
        "    sr += p3r * w3r - p3i * w3i;\n"
        "    si += p3r * w3i + p3i * w3r;\n"
        "    sr += p4r * w4r - p4i * w4i;\n"
        "    si += p4r * w4i + p4i * w4r;\n"
        "    float2 sc = bem_sincos(x);\n"
        "    return float2(rinv * (sc.y * sr - sc.x * si), rinv * (sc.y * si + sc.x * sr));\n"
        "}\n"
        "\n"
        "static inline uint spread10(uint v) {\n"
        "    v &= 1023u;\n"
        "    v = (v | (v << 16)) & 0x030000FFu;\n"
        "    v = (v | (v << 8)) & 0x0300F00Fu;\n"
        "    v = (v | (v << 4)) & 0x030C30C3u;\n"
        "    v = (v | (v << 2)) & 0x09249249u;\n"
        "    return v;\n"
        "}\n"
        "\n"
        "static inline uint mi_order(uint i) {\n"
        "    return i == 0u ? 0u : (i < 4u ? 1u : (i < 10u ? 2u : (i < 20u ? 3u : 4u)));\n"
        "}\n"
        "\n"
        "kernel void bem_bbox1(\n"
        "    device const float4 *gc [[buffer(0)]],\n"
        "    device float *part [[buffer(1)]],\n"
        "    device const BemState *st [[buffer(2)]],\n"
        "    constant FmP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint n_tgs [[threadgroups_per_grid]]) {\n"
        "    threadgroup float sm[6][8];\n"
        "    float3 mn = float3(INFINITY), mx = float3(-INFINITY);\n"
        "    if (st->err == 0u) {\n"
        "        for (uint i = tgid * BEM_TG + tid; i < P.n; i += n_tgs * BEM_TG) {\n"
        "            float3 c = gc[i].xyz;\n"
        "            mn = min(mn, c);\n"
        "            mx = max(mx, c);\n"
        "        }\n"
        "    }\n"
        "    float v[6] = {simd_min(mn.x), simd_min(mn.y), simd_min(mn.z),\n"
        "                  simd_max(mx.x), simd_max(mx.y), simd_max(mx.z)};\n"
        "    if ((tid & 31u) == 0u) {\n"
        "        for (uint a = 0u; a < 6u; a++) sm[a][tid >> 5u] = v[a];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        for (uint a = 0u; a < 6u; a++) {\n"
        "            float g = sm[a][0];\n"
        "            for (uint s = 1u; s < 8u; s++) g = a < 3u ? min(g, sm[a][s]) : max(g, sm[a][s]);\n"
        "            part[tgid * 8u + a] = g;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bem_bbox2(\n"
        "    device const float *part [[buffer(0)]],\n"
        "    device BemState *st [[buffer(1)]],\n"
        "    constant uint &n_tgs [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tid != 0u) return;\n"
        "    float3 mn = float3(INFINITY), mx = float3(-INFINITY);\n"
        "    for (uint t = 0u; t < n_tgs; t++) {\n"
        "        mn = min(mn, float3(part[t * 8u], part[t * 8u + 1u], part[t * 8u + 2u]));\n"
        "        mx = max(mx, float3(part[t * 8u + 3u], part[t * 8u + 4u], part[t * 8u + 5u]));\n"
        "    }\n"
        "    float ext = max(max(mx.x - mn.x, mx.y - mn.y), mx.z - mn.z);\n"
        "    float sc = 0.0f;\n"
        "    if (ext >= 1.0e-30f) {\n"
        "        int e = 0;\n"
        "        (void)frexp(ext, e);\n"
        "        sc = ldexp(1.0f, 10 - e);\n"
        "    }\n"
        "    st->bb[0] = mn.x;\n"
        "    st->bb[1] = mn.y;\n"
        "    st->bb[2] = mn.z;\n"
        "    st->bb[3] = sc;\n"
        "}\n"
        "\n"
        "kernel void bem_morton(\n"
        "    device const float4 *gc [[buffer(0)]],\n"
        "    device ulong *keys [[buffer(1)]],\n"
        "    device const BemState *st [[buffer(2)]],\n"
        "    constant FmP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.npad || st->err != 0u) return;\n"
        "    if (gid >= P.n) {\n"
        "        keys[gid] = 0xFFFFFFFFFFFFFFFFul;\n"
        "        return;\n"
        "    }\n"
        "    float3 c = gc[gid].xyz;\n"
        "    float sc = st->bb[3];\n"
        "    float3 mn = float3(st->bb[0], st->bb[1], st->bb[2]);\n"
        "    uint q[3];\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        float t = min(floor((c[a] - mn[a]) * sc), 1023.0f);\n"
        "        q[a] = uint(max(t, 0.0f));\n"
        "    }\n"
        "    uint code = (spread10(q[0]) << 2) | (spread10(q[1]) << 1) | spread10(q[2]);\n"
        "    keys[gid] = (ulong(code) << 32) | ulong(gid);\n"
        "}\n"
        "\n"
        "static inline void cswap(threadgroup ulong *s, uint a, uint b, bool asc) {\n"
        "    ulong x = s[a], y = s[b];\n"
        "    if ((x > y) == asc) {\n"
        "        s[a] = y;\n"
        "        s[b] = x;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Full bitonic sort of each 1024-key block (512 threads).\n"
        "kernel void bem_sort_local(\n"
        "    device ulong *keys [[buffer(0)]],\n"
        "    device const BemState *st [[buffer(1)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup ulong s[1024];\n"
        "    if (st->err != 0u) return;\n"
        "    uint base = tgid * 1024u;\n"
        "    s[tid] = keys[base + tid];\n"
        "    s[tid + 512u] = keys[base + tid + 512u];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = 2u; k <= 1024u; k <<= 1u) {\n"
        "        for (uint j = k >> 1u; j > 0u; j >>= 1u) {\n"
        "            uint i = 2u * tid - (tid & (j - 1u));\n"
        "            cswap(s, i, i + j, ((base + i) & k) == 0u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    keys[base + tid] = s[tid];\n"
        "    keys[base + tid + 512u] = s[tid + 512u];\n"
        "}\n"
        "\n"
        "kernel void bem_sort_global(\n"
        "    device ulong *keys [[buffer(0)]],\n"
        "    device const BemState *st [[buffer(1)]],\n"
        "    constant FmP &P [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->err != 0u || gid >= (P.npad >> 1u)) return;\n"
        "    uint j = P.jj, k = P.kk;\n"
        "    uint i = 2u * gid - (gid & (j - 1u));\n"
        "    ulong x = keys[i], y = keys[i + j];\n"
        "    bool asc = (i & k) == 0u;\n"
        "    if ((x > y) == asc) {\n"
        "        keys[i] = y;\n"
        "        keys[i + j] = x;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bem_sort_merge(\n"
        "    device ulong *keys [[buffer(0)]],\n"
        "    device const BemState *st [[buffer(1)]],\n"
        "    constant FmP &P [[buffer(2)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup ulong s[1024];\n"
        "    if (st->err != 0u) return;\n"
        "    uint base = tgid * 1024u;\n"
        "    s[tid] = keys[base + tid];\n"
        "    s[tid + 512u] = keys[base + tid + 512u];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint j = 512u; j > 0u; j >>= 1u) {\n"
        "        uint i = 2u * tid - (tid & (j - 1u));\n"
        "        cswap(s, i, i + j, ((base + i) & P.kk) == 0u);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    keys[base + tid] = s[tid];\n"
        "    keys[base + tid + 512u] = s[tid + 512u];\n"
        "}\n"
        "\n"
        "kernel void bem_perm(\n"
        "    device const ulong *keys [[buffer(0)]],\n"
        "    device uint *perm [[buffer(1)]],\n"
        "    device const BemState *st [[buffer(2)]],\n"
        "    constant FmP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n || st->err != 0u) return;\n"
        "    perm[gid] = uint(keys[gid] & 0xFFFFFFFFul);\n"
        "}\n"
        "\n"
        "static inline void p2m_weights(float4 w, float inv_rc, thread float &s, thread float &d) {\n"
        "    s = w.x;\n"
        "    d = w.z * inv_rc;\n"
        "}\n"
        "static inline void p2m_weights(float4 w, float inv_rc, thread float2 &s, thread float2 &d) {\n"
        "    s = w.xy;\n"
        "    d = w.zw * inv_rc;\n"
        "}\n"
        "\n"
        "template <typename T>\n"
        "static void leaf_build(device const float *pv, device const float4 *gc,\n"
        "                       device const float4 *gn, device const float2 *ge,\n"
        "                       device const float4 *wa, device const uint *perm,\n"
        "                       device BemNode *nodes, device float *bbox, device T *mom,\n"
        "                       constant FmP &P, uint b) {\n"
        "    uint node = P.P + b;\n"
        "    T C[BEM_NM];\n"
        "    for (uint i = 0u; i < BEM_NM; i++) C[i] = T(0.0f);\n"
        "    BemNode nd = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u, 0u};\n"
        "    ulong f0 = ulong(b) * ulong(P.leaf);\n"
        "    nd.first = f0 < ulong(P.n) ? uint(f0) : P.n;\n"
        "    nd.count = b < P.nl ? uint(min(ulong(P.n) - f0, ulong(P.leaf))) : 0u;\n"
        "    float3 mn = float3(INFINITY), mx = float3(-INFINITY);\n"
        "    if (nd.count > 0u) {\n"
        "        float hmax = 0.0f;\n"
        "        for (uint q = 0u; q < nd.count; q++) {\n"
        "            uint j = perm[nd.first + q];\n"
        "            float3 v[3];\n"
        "            load_tri(pv, j, v);\n"
        "            for (int k = 0; k < 3; k++) {\n"
        "                mn = min(mn, v[k]);\n"
        "                mx = max(mx, v[k]);\n"
        "            }\n"
        "            hmax = max(hmax, ge[j].x);\n"
        "        }\n"
        "        float3 c = (mn + mx) * 0.5f;\n"
        "        float r2 = 0.0f;\n"
        "        for (uint q = 0u; q < nd.count; q++) {\n"
        "            float3 v[3];\n"
        "            load_tri(pv, perm[nd.first + q], v);\n"
        "            for (int k = 0; k < 3; k++) {\n"
        "                float3 d = v[k] - c;\n"
        "                r2 = max(r2, (d.x * d.x + d.y * d.y) + d.z * d.z);\n"
        "            }\n"
        "        }\n"
        "        nd.cx = c.x;\n"
        "        nd.cy = c.y;\n"
        "        nd.cz = c.z;\n"
        "        nd.r = sqrt(r2);\n"
        "        nd.hmax = hmax;\n"
        "        float inv_rc = 1.0f / nd.r;\n"
        "        for (uint q = 0u; q < nd.count; q++) {\n"
        "            uint j = perm[nd.first + q];\n"
        "            float3 dd = (gc[j].xyz - c) * inv_rc;\n"
        "            float3 nn = gn[j].xyz;\n"
        "            float4 w = wa[j];\n"
        "            T s, d;\n"
        "            p2m_weights(w, inv_rc, s, d);\n"
        "            p2m<T>(C, dd.x, dd.y, dd.z, nn.x, nn.y, nn.z, s, d);\n"
        "        }\n"
        "    } else {\n"
        "        mn = float3(0.0f);\n"
        "        mx = float3(0.0f);\n"
        "    }\n"
        "    nodes[node] = nd;\n"
        "    bbox[node * 6u] = mn.x;\n"
        "    bbox[node * 6u + 1u] = mn.y;\n"
        "    bbox[node * 6u + 2u] = mn.z;\n"
        "    bbox[node * 6u + 3u] = mx.x;\n"
        "    bbox[node * 6u + 4u] = mx.y;\n"
        "    bbox[node * 6u + 5u] = mx.z;\n"
        "    for (uint i = 0u; i < BEM_NM; i++) mom[node * BEM_NM + i] = C[i];\n"
        "}\n"
        "\n"
        "kernel void bem_leaf(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device const float4 *gc [[buffer(1)]],\n"
        "    device const float4 *gn [[buffer(2)]],\n"
        "    device const float2 *ge [[buffer(3)]],\n"
        "    device const float4 *wa [[buffer(4)]],\n"
        "    device const uint *perm [[buffer(5)]],\n"
        "    device BemNode *nodes [[buffer(6)]],\n"
        "    device float *bbox [[buffer(7)]],\n"
        "    device float *mom [[buffer(8)]],\n"
        "    device const BemState *st [[buffer(9)]],\n"
        "    constant FmP &P [[buffer(10)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.P || st->err != 0u) return;\n"
        "    if (P.helm != 0u) {\n"
        "        leaf_build<float2>(pv, gc, gn, ge, wa, perm, nodes, bbox, (device float2 *)mom, P, gid);\n"
        "    } else {\n"
        "        leaf_build<float>(pv, gc, gn, ge, wa, perm, nodes, bbox, mom, P, gid);\n"
        "    }\n"
        "}\n"
        "\n"
        "template <typename T>\n"
        "static void up_build(device BemNode *nodes, device float *bbox, device T *mom, uint n) {\n"
        "    T C[BEM_NM];\n"
        "    for (uint i = 0u; i < BEM_NM; i++) C[i] = T(0.0f);\n"
        "    BemNode nd = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u, 0u};\n"
        "    BemNode ch[2] = {nodes[2u * n], nodes[2u * n + 1u]};\n"
        "    nd.first = ch[0].first;\n"
        "    nd.count = ch[0].count + ch[1].count;\n"
        "    float3 mn = float3(0.0f), mx = float3(0.0f);\n"
        "    if (nd.count > 0u) {\n"
        "        mn = float3(INFINITY);\n"
        "        mx = float3(-INFINITY);\n"
        "        float hmax = 0.0f;\n"
        "        for (uint c = 0u; c < 2u; c++) {\n"
        "            if (ch[c].count == 0u) continue;\n"
        "            uint cn = 2u * n + c;\n"
        "            mn = min(mn, float3(bbox[cn * 6u], bbox[cn * 6u + 1u], bbox[cn * 6u + 2u]));\n"
        "            mx = max(mx, float3(bbox[cn * 6u + 3u], bbox[cn * 6u + 4u], bbox[cn * 6u + 5u]));\n"
        "            hmax = max(hmax, ch[c].hmax);\n"
        "        }\n"
        "        float3 ctr = (mn + mx) * 0.5f;\n"
        "        float r = 0.0f;\n"
        "        for (uint c = 0u; c < 2u; c++) {\n"
        "            if (ch[c].count == 0u) continue;\n"
        "            float3 d = float3(ch[c].cx, ch[c].cy, ch[c].cz) - ctr;\n"
        "            r = max(r, sqrt((d.x * d.x + d.y * d.y) + d.z * d.z) + ch[c].r);\n"
        "        }\n"
        "        nd.cx = ctr.x;\n"
        "        nd.cy = ctr.y;\n"
        "        nd.cz = ctr.z;\n"
        "        nd.r = r;\n"
        "        nd.hmax = hmax;\n"
        "        float inv_r = 1.0f / r;\n"
        "        for (uint c = 0u; c < 2u; c++) {\n"
        "            if (ch[c].count == 0u) continue;\n"
        "            uint cn = 2u * n + c;\n"
        "            float sg = ch[c].r * inv_r;\n"
        "            float pw[5];\n"
        "            pw[0] = 1.0f;\n"
        "            for (int o = 1; o < 5; o++) pw[o] = pw[o - 1] * sg;\n"
        "            T Q[BEM_NM];\n"
        "            for (uint i = 0u; i < BEM_NM; i++) Q[i] = mom[cn * BEM_NM + i] * pw[mi_order(i)];\n"
        "            float tx = (ch[c].cx - ctr.x) * inv_r;\n"
        "            float ty = (ch[c].cy - ctr.y) * inv_r;\n"
        "            float tz = (ch[c].cz - ctr.z) * inv_r;\n"
        "            m2m<T>(C, Q, tx, ty, tz);\n"
        "        }\n"
        "    }\n"
        "    nodes[n] = nd;\n"
        "    bbox[n * 6u] = mn.x;\n"
        "    bbox[n * 6u + 1u] = mn.y;\n"
        "    bbox[n * 6u + 2u] = mn.z;\n"
        "    bbox[n * 6u + 3u] = mx.x;\n"
        "    bbox[n * 6u + 4u] = mx.y;\n"
        "    bbox[n * 6u + 5u] = mx.z;\n"
        "    for (uint i = 0u; i < BEM_NM; i++) mom[n * BEM_NM + i] = C[i];\n"
        "}\n"
        "\n"
        "// One level of the upward pass: nodes [lo, hi).\n"
        "kernel void bem_up(\n"
        "    device BemNode *nodes [[buffer(0)]],\n"
        "    device float *bbox [[buffer(1)]],\n"
        "    device float *mom [[buffer(2)]],\n"
        "    device const BemState *st [[buffer(3)]],\n"
        "    constant FmP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = P.lo + gid;\n"
        "    if (n >= P.hi || st->err != 0u) return;\n"
        "    if (P.helm != 0u) {\n"
        "        up_build<float2>(nodes, bbox, (device float2 *)mom, n);\n"
        "    } else {\n"
        "        up_build<float>(nodes, bbox, mom, n);\n"
        "    }\n"
        "}\n"
        "\n"
        "// One threadgroup per target leaf: the group walks the tree once with a\n"
        "// shared acceptance test; each thread owns one target of the leaf.\n"
        "kernel void bem_trav(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device const float4 *gc [[buffer(1)]],\n"
        "    device const float4 *gn [[buffer(2)]],\n"
        "    device const float2 *ge [[buffer(3)]],\n"
        "    device const float4 *wb [[buffer(4)]],\n"
        "    device const uint *perm [[buffer(5)]],\n"
        "    device const BemNode *nodes [[buffer(6)]],\n"
        "    device const float *mom [[buffer(7)]],\n"
        "    device float *ys [[buffer(8)]],\n"
        "    device uint2 *cnts [[buffer(9)]],\n"
        "    device const BemState *st [[buffer(10)]],\n"
        "    constant FmP &P [[buffer(11)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tsz [[threads_per_threadgroup]]) {\n"
        "    threadgroup float4 part[BEM_TG];\n"
        "    if (st->err != 0u) return;\n"
        "    uint b = P.g0 + tgid;\n"
        "    if (b >= P.nl) return;\n"
        "    BemNode gnd = nodes[P.P + b];\n"
        "    uint cnt = gnd.count;\n"
        "    if (cnt == 0u) return;\n"
        "    // ksub threads share each target and take every ksub-th accepted\n"
        "    // cluster or direct leaf of the group's walk.\n"
        "    uint lw = tsz / P.ksub;\n"
        "    uint sub = tid / lw, tl = tid - sub * lw;\n"
        "    bool live = tl < cnt;\n"
        "    uint i = perm[gnd.first + (live ? tl : 0u)];\n"
        "    float3 x = gc[i].xyz;\n"
        "    float3 xv[3];\n"
        "    load_tri(pv, i, xv);\n"
        "    BemGeo G = {pv, gc, gn, ge, P.helm, P.k};\n"
        "    float3 gctr = float3(gnd.cx, gnd.cy, gnd.cz);\n"
        "    float2 accr = float2(0.0f), acci = float2(0.0f);\n"
        "    uint np = 0u, ne = 0u, item = 0u;\n"
        "    float two_theta = 2.0f * P.theta;\n"
        "    uint nidx = 1u;\n"
        "    while (nidx != 0u) {\n"
        "        BemNode nd = nodes[nidx];\n"
        "        bool descend = false;\n"
        "        if (nd.count > 0u) {\n"
        "            float3 nc = float3(nd.cx, nd.cy, nd.cz);\n"
        "            float3 dd = gctr - nc;\n"
        "            float dmin = sqrt((dd.x * dd.x + dd.y * dd.y) + dd.z * dd.z) - gnd.r;\n"
        "            bool accept = dmin > 0.0f && nd.r < P.theta * dmin &&\n"
        "                          (dmin - nd.r) >= P.far_ratio * nd.hmax &&\n"
        "                          (P.helm == 0u || P.k * nd.r < two_theta);\n"
        "            if (accept) {\n"
        "                if (live && item % P.ksub == sub) {\n"
        "                    float3 R = x - nc;\n"
        "                    if (P.helm != 0u) {\n"
        "                        float2 v = m2p_helm((device const float2 *)mom + ulong(nidx) * BEM_NM, nd.r, P.k, R);\n"
        "                        accr = df_add_f(accr, v.x);\n"
        "                        acci = df_add_f(acci, v.y);\n"
        "                    } else {\n"
        "                        accr = df_add_f(accr, m2p_lap(mom + ulong(nidx) * BEM_NM, nd.r, R));\n"
        "                    }\n"
        "                }\n"
        "                item++;\n"
        "                ne += cnt;\n"
        "            } else if (nidx >= P.P) {\n"
        "                if (item % P.ksub == sub) {\n"
        "                    float pr = 0.0f, pi = 0.0f;\n"
        "                    // Far pairs at once; mid, then near and self pairs after\n"
        "                    // each 32 sources, so a simdgroup runs each tier's code\n"
        "                    // once per pair that needs it.\n"
        "                    for (uint u0 = 0u; live && u0 < nd.count; u0 += 32u) {\n"
        "                        uint un = min(32u, nd.count - u0);\n"
        "                        uint mm = 0u, mn = 0u;\n"
        "                        for (uint s = 0u; s < un; s++) {\n"
        "                            uint j = perm[nd.first + u0 + s];\n"
        "                            float4 c = gc[j];\n"
        "                            float3 d = x - c.xyz;\n"
        "                            float d2 = (d.x * d.x + d.y * d.y) + d.z * d.z;\n"
        "                            if (j == i || (d2 < c.w && d2 < ge[j].y)) {\n"
        "                                mn |= 1u << s;\n"
        "                            } else if (d2 < c.w) {\n"
        "                                mm |= 1u << s;\n"
        "                            } else {\n"
        "                                float4 g = gn[j];\n"
        "                                float4 pe = float4(0.0f);\n"
        "                                point_kernel(d, g.xyz, g.w, P.helm, P.k, pe);\n"
        "                                float4 w = wb[j];\n"
        "                                float2 t = cmul(pe.xy, w.xy) + cmul(pe.zw, w.zw);\n"
        "                                pr += t.x;\n"
        "                                pi += t.y;\n"
        "                            }\n"
        "                        }\n"
        "                        while (mm != 0u) {\n"
        "                            uint j = perm[nd.first + u0 + ctz(mm)];\n"
        "                            mm &= mm - 1u;\n"
        "                            float4 pe = pair_mid3(G, j, x);\n"
        "                            float4 w = wb[j];\n"
        "                            float2 t = cmul(pe.xy, w.xy) + cmul(pe.zw, w.zw);\n"
        "                            pr += t.x;\n"
        "                            pi += t.y;\n"
        "                        }\n"
        "                        while (mn != 0u) {\n"
        "                            uint j = perm[nd.first + u0 + ctz(mn)];\n"
        "                            mn &= mn - 1u;\n"
        "                            float4 pe = j == i ? pair_self(G, j) : pair_near(G, j, x, xv, true);\n"
        "                            float4 w = wb[j];\n"
        "                            float2 t = cmul(pe.xy, w.xy) + cmul(pe.zw, w.zw);\n"
        "                            pr += t.x;\n"
        "                            pi += t.y;\n"
        "                        }\n"
        "                    }\n"

        "                    accr = df_add_f(accr, pr);\n"
        "                    acci = df_add_f(acci, pi);\n"
        "                }\n"
        "                item++;\n"
        "                np += cnt * nd.count;\n"
        "            } else {\n"
        "                descend = true;\n"
        "            }\n"
        "        }\n"
        "        if (descend) {\n"
        "            nidx <<= 1u;\n"
        "        } else {\n"
        "            while ((nidx & 1u) != 0u) nidx >>= 1u;\n"
        "            if (nidx != 0u) nidx++;\n"
        "        }\n"
        "    }\n"
        "    part[tid] = float4(accr, acci);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sub == 0u && live) {\n"
        "        for (uint q = 1u; q < P.ksub; q++) {\n"
        "            float4 o = part[q * lw + tl];\n"
        "            accr = df_add(accr, o.xy);\n"
        "            acci = df_add(acci, o.zw);\n"
        "        }\n"
        "        uint t = gnd.first + tl;\n"
        "        float yr = accr.x * BEM_INV_4PI + accr.y * BEM_INV_4PI;\n"
        "        if (P.helm != 0u) {\n"
        "            float yi = acci.x * BEM_INV_4PI + acci.y * BEM_INV_4PI;\n"
        "            ys[2ul * t] = yr;\n"
        "            ys[2ul * t + 1ul] = yi;\n"
        "        } else {\n"
        "            ys[t] = yr;\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) cnts[b] = uint2(np, ne);\n"
        "}\n"
        "\n"
        "// y[perm[t]] = alpha x[perm[t]] + ys[t].\n"
        "kernel void bem_unperm(\n"
        "    device const float *xin [[buffer(0)]],\n"
        "    device const float *ys [[buffer(1)]],\n"
        "    device const uint *perm [[buffer(2)]],\n"
        "    device float *y [[buffer(3)]],\n"
        "    device BemState *st [[buffer(4)]],\n"
        "    constant FmP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n || st->err != 0u) return;\n"
        "    uint i = perm[gid];\n"
        "    if (P.helm != 0u) {\n"
        "        float2 t = cmul(float2(P.ar, P.ai), float2(xin[2ul * i], xin[2ul * i + 1ul]));\n"
        "        float yr = t.x + ys[2ul * gid], yi = t.y + ys[2ul * gid + 1ul];\n"
        "        y[2ul * i] = yr;\n"
        "        y[2ul * i + 1ul] = yi;\n"
        "        if (!isfinite(yr) || !isfinite(yi)) mark_of(st);\n"
        "    } else {\n"
        "        float yr = P.ar * xin[i] + ys[gid];\n"
        "        y[i] = yr;\n"
        "        if (!isfinite(yr)) mark_of(st);\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Metal Shading Language Part 4: Single-Command-Buffer GMRES
// ---------------------------------------------------------------------------

static NSString *bem_msl_part4(void)
{
    return @
        "\n"
        "// ---------------- Single-command-buffer restarted GMRES(m) ----------------\n"
        "// The right-hand side is normalized to b / ||b|| (slot 3 keeps ||b||) so the\n"
        "// whole iteration works with O(1) values; x is scaled back at the end.\n"
        "// Slots: 0 summary, 1 residual, 2 new Krylov vector, 3 right-hand side.\n"
        "struct GmP {\n"
        "    uint n, helm, nv, chunk_tgs;\n"
        "    uint col, pass, op, precond;\n"
        "    uint max_iters, m, fixed, slot;\n"
        "    float rtol, ar, ai, br;\n"
        "    float bi, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "enum { GM_SETUP = 0u, GM_INIT = 1u, GM_CYCLE = 2u, GM_STEP = 3u, GM_FIN_Y = 4u,\n"
        "       GM_RES = 5u, GM_FINAL = 6u };\n"
        "\n"
        "static inline float2 cdiv(float2 a, float2 b) {\n"
        "    float s = max(fabs(b.x), fabs(b.y));\n"
        "    if (!(s > 0.0f)) return float2(0.0f);\n"
        "    float2 bs = b / s;\n"
        "    float m2 = bs.x * bs.x + bs.y * bs.y;\n"
        "    float2 as = a / s;\n"
        "    return float2((as.x * bs.x + as.y * bs.y) / m2, (as.y * bs.x - as.x * bs.y) / m2);\n"
        "}\n"
        "static inline float cabs2(float2 a) { return safe_hypot2(a.x, a.y); }\n"
        "static inline float2 cconj(float2 a) { return float2(a.x, -a.y); }\n"
        "\n"
        "// Diagonal right preconditioner minv_i = 1 / (alpha + beta S_ii), or 1.\n"
        "kernel void gm_minv(\n"
        "    device const float *pv [[buffer(0)]],\n"
        "    device const float4 *gc [[buffer(1)]],\n"
        "    device const float4 *gn [[buffer(2)]],\n"
        "    device const float2 *ge [[buffer(3)]],\n"
        "    device float2 *minv [[buffer(4)]],\n"
        "    device const BemState *st [[buffer(5)]],\n"
        "    constant GmP &P [[buffer(6)]],\n"
        "    constant float &k [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n || st->err != 0u) return;\n"
        "    float2 r = float2(1.0f, 0.0f);\n"
        "    if (P.precond != 0u) {\n"
        "        BemGeo G = {pv, gc, gn, ge, P.helm, k};\n"
        "        float4 p = pair_self(G, gid);\n"
        "        float2 s = float2(p.x * BEM_INV_4PI, p.y * BEM_INV_4PI);\n"
        "        float2 a = float2(P.ar, P.ai) + cmul(float2(P.br, P.bi), s);\n"
        "        float2 q = cdiv(float2(1.0f, 0.0f), a);\n"
        "        if (isfinite(q.x) && isfinite(q.y) && (q.x != 0.0f || q.y != 0.0f)) r = q;\n"
        "    }\n"
        "    minv[gid] = r;\n"
        "}\n"
        "\n"
        "// bn = b / ||b|| (zero when b = 0) and xs = 0.\n"
        "kernel void gm_init_vec(\n"
        "    device const float *b [[buffer(0)]],\n"
        "    device float *bn [[buffer(1)]],\n"
        "    device float *r [[buffer(2)]],\n"
        "    device float *xs [[buffer(3)]],\n"
        "    device const BemState *st [[buffer(4)]],\n"
        "    constant GmP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint vl = P.helm != 0u ? 2u * P.n : P.n;\n"
        "    if (gid >= vl) return;\n"
        "    float root = st->nrm_root[3];\n"
        "    float v = 0.0f;\n"
        "    if (root > 0.0f) v = (b[gid] / st->nrm_scale[3]) / root;\n"
        "    bn[gid] = v;\n"
        "    r[gid] = v;\n"
        "    xs[gid] = 0.0f;\n"
        "}\n"
        "\n"
        "// dst = src / ||src|| using the norm in P.slot.\n"
        "kernel void gm_scale(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device const BemState *st [[buffer(2)]],\n"
        "    constant GmP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint vl = P.helm != 0u ? 2u * P.n : P.n;\n"
        "    if (gid >= vl) return;\n"
        "    float root = st->nrm_root[P.slot];\n"
        "    float v = 0.0f;\n"
        "    if (root > 0.0f) v = (src[gid] / st->nrm_scale[P.slot]) / root;\n"
        "    dst[gid] = v;\n"
        "}\n"
        "\n"
        "// Partial sums of conj(V_l) . w over element chunks.\n"
        "kernel void gm_dots(\n"
        "    device const float *V [[buffer(0)]],\n"
        "    device const float *w [[buffer(1)]],\n"
        "    device float4 *part [[buffer(2)]],\n"
        "    constant GmP &P [[buffer(3)]],\n"
        "    uint2 tg2 [[threadgroup_position_in_grid]],\n"
        "    uint2 ng2 [[threadgroups_per_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float4 sm[8];\n"
        "    uint l = tg2.y;\n"
        "    ulong vl = P.helm != 0u ? 2ul * ulong(P.n) : ulong(P.n);\n"
        "    device const float *vb = V + ulong(l) * vl;\n"
        "    float2 re = float2(0.0f), im = float2(0.0f);\n"
        "    for (uint i = tg2.x * BEM_TG + tid; i < P.n; i += ng2.x * BEM_TG) {\n"
        "        if (P.helm != 0u) {\n"
        "            float ar = vb[2ul * i], ai = vb[2ul * i + 1ul];\n"
        "            float br = w[2ul * i], bi = w[2ul * i + 1ul];\n"
        "            re = df_add_f(re, ar * br + ai * bi);\n"
        "            im = df_add_f(im, ar * bi - ai * br);\n"
        "        } else {\n"
        "            re = df_add_f(re, vb[i] * w[i]);\n"
        "        }\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        re = df_add(re, float2(simd_shuffle_down(re.x, off), simd_shuffle_down(re.y, off)));\n"
        "        im = df_add(im, float2(simd_shuffle_down(im.x, off), simd_shuffle_down(im.y, off)));\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) sm[tid >> 5u] = float4(re, im);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float2 a = sm[0].xy, c = sm[0].zw;\n"
        "        for (uint s = 1u; s < 8u; s++) {\n"
        "            a = df_add(a, sm[s].xy);\n"
        "            c = df_add(c, sm[s].zw);\n"
        "        }\n"
        "        part[l * P.chunk_tgs + tg2.x] = float4(a, c);\n"
        "    }\n"
        "}\n"
        "\n"
        "// h_l = sum of partials; column col of H gets h (pass 0) or += h (pass 1).\n"
        "kernel void gm_dred(\n"
        "    device const float4 *part [[buffer(0)]],\n"
        "    device BemState *st [[buffer(1)]],\n"
        "    constant GmP &P [[buffer(2)]],\n"
        "    uint l [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tid != 0u) return;\n"
        "    float2 a = float2(0.0f), c = float2(0.0f);\n"
        "    for (uint t = 0u; t < P.chunk_tgs; t++) {\n"
        "        float4 p = part[l * P.chunk_tgs + t];\n"
        "        a = df_add(a, p.xy);\n"
        "        c = df_add(c, p.zw);\n"
        "    }\n"
        "    float2 h = float2(a.x + a.y, c.x + c.y);\n"
        "    st->hcol[l] = h;\n"
        "    uint e = l * BEM_MAXM + P.col;\n"
        "    st->H[e] = P.pass == 0u ? h : st->H[e] + h;\n"
        "}\n"
        "\n"
        "// w -= sum_l h_l V_l.\n"
        "kernel void gm_axpy(\n"
        "    device const float *V [[buffer(0)]],\n"
        "    device float *w [[buffer(1)]],\n"
        "    device const BemState *st [[buffer(2)]],\n"
        "    constant GmP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n) return;\n"
        "    ulong vl = P.helm != 0u ? 2ul * ulong(P.n) : ulong(P.n);\n"
        "    if (P.helm != 0u) {\n"
        "        float2 acc = float2(0.0f);\n"
        "        for (uint l = 0u; l < P.nv; l++) {\n"
        "            device const float *vb = V + ulong(l) * vl;\n"
        "            acc += cmul(st->hcol[l], float2(vb[2ul * gid], vb[2ul * gid + 1ul]));\n"
        "        }\n"
        "        w[2ul * gid] -= acc.x;\n"
        "        w[2ul * gid + 1ul] -= acc.y;\n"
        "    } else {\n"
        "        float acc = 0.0f;\n"
        "        for (uint l = 0u; l < P.nv; l++) acc += st->hcol[l].x * V[ulong(l) * vl + gid];\n"
        "        w[gid] -= acc;\n"
        "    }\n"
        "}\n"
        "\n"
        "// xs += minv .* (sum_{l < kk} y_l V_l).\n"
        "kernel void gm_fin_x(\n"
        "    device const float *V [[buffer(0)]],\n"
        "    device const float2 *minv [[buffer(1)]],\n"
        "    device float *xs [[buffer(2)]],\n"
        "    device const BemState *st [[buffer(3)]],\n"
        "    constant GmP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n) return;\n"
        "    ulong vl = P.helm != 0u ? 2ul * ulong(P.n) : ulong(P.n);\n"
        "    uint kk = st->kk;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint l = 0u; l < kk; l++) {\n"
        "        device const float *vb = V + ulong(l) * vl;\n"
        "        float2 v = P.helm != 0u ? float2(vb[2ul * gid], vb[2ul * gid + 1ul]) : float2(vb[gid], 0.0f);\n"
        "        acc += cmul(st->y[l], v);\n"
        "    }\n"
        "    float2 dx = cmul(minv[gid], acc);\n"
        "    if (P.helm != 0u) {\n"
        "        xs[2ul * gid] += dx.x;\n"
        "        xs[2ul * gid + 1ul] += dx.y;\n"
        "    } else {\n"
        "        xs[gid] += dx.x;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gm_resid(\n"
        "    device const float *bn [[buffer(0)]],\n"
        "    device const float *ax [[buffer(1)]],\n"
        "    device float *r [[buffer(2)]],\n"
        "    constant GmP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint vl = P.helm != 0u ? 2u * P.n : P.n;\n"
        "    if (gid < vl) r[gid] = bn[gid] - ax[gid];\n"
        "}\n"
        "\n"
        "// x = xs ||b||.\n"
        "kernel void gm_final_x(\n"
        "    device const float *xs [[buffer(0)]],\n"
        "    device float *x [[buffer(1)]],\n"
        "    device BemState *st [[buffer(2)]],\n"
        "    constant GmP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint vl = P.helm != 0u ? 2u * P.n : P.n;\n"
        "    if (gid >= vl) return;\n"
        "    float v = (xs[gid] * st->nrm_root[3]) * st->nrm_scale[3];\n"
        "    x[gid] = v;\n"
        "    if (!isfinite(v)) mark_of(st);\n"
        "}\n"
        "\n"
        "kernel void gm_ctrl(\n"
        "    device BemState *st [[buffer(0)]],\n"
        "    constant GmP &P [[buffer(1)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tid != 0u) return;\n"
        "    uint op = P.op;\n"
        "    if (op == GM_SETUP) {\n"
        "        st->m = P.m;\n"
        "        st->max_iters = P.max_iters;\n"
        "        st->fixed = P.fixed;\n"
        "        st->rtol = P.rtol;\n"
        "        return;\n"
        "    }\n"
        "    if (st->err != 0u) {\n"
        "        st->done = 1u;\n"
        "        return;\n"
        "    }\n"
        "    if (op == GM_INIT) {\n"
        "        if (!(st->nrm_root[3] > 0.0f)) {\n"
        "            st->converged = 1u;\n"
        "            st->done = 1u;\n"
        "            st->rnorm = 0.0f;\n"
        "            st->last_est = 0.0f;\n"
        "            return;\n"
        "        }\n"
        "        float rn = st->nrm_scale[1] * st->nrm_root[1];\n"
        "        st->rnorm = rn;\n"
        "        st->last_est = rn;\n"
        "        return;\n"
        "    }\n"
        "    if (op == GM_CYCLE) {\n"
        "        if (st->done != 0u) return;\n"
        "        if (st->fixed == 0u && st->rnorm <= st->rtol) {\n"
        "            st->converged = 1u;\n"
        "            st->done = 1u;\n"
        "            return;\n"
        "        }\n"
        "        if (st->iters >= st->max_iters || !(st->rnorm > 0.0f)) {\n"
        "            st->done = 1u;\n"
        "            return;\n"
        "        }\n"
        "        st->cycles += 1u;\n"
        "        st->active = 1u;\n"
        "        st->stop = 0u;\n"
        "        st->kk = 0u;\n"
        "        for (uint i = 0u; i <= BEM_MAXM; i++) st->g[i] = float2(0.0f);\n"
        "        st->g[0] = float2(st->rnorm, 0.0f);\n"
        "        return;\n"
        "    }\n"
        "    if (op == GM_STEP) {\n"
        "        if (st->done != 0u || st->active == 0u || st->stop != 0u || st->iters >= st->max_iters) return;\n"
        "        uint k = st->kk;\n"
        "        float hn = st->nrm_scale[2] * st->nrm_root[2];\n"
        "        if (!(st->nrm_root[2] > 0.0f)) hn = 0.0f;\n"
        "        for (uint l = 0u; l < k; l++) {\n"
        "            float2 a = st->H[l * BEM_MAXM + k], bb = st->H[(l + 1u) * BEM_MAXM + k];\n"
        "            float2 t0 = cmul(st->sn[l], bb);\n"
        "            st->H[l * BEM_MAXM + k] = st->cs[l] * a + t0;\n"
        "            float2 t1 = cmul(cconj(st->sn[l]), a);\n"
        "            st->H[(l + 1u) * BEM_MAXM + k] = st->cs[l] * bb - t1;\n"
        "        }\n"
        "        float2 a = st->H[k * BEM_MAXM + k];\n"
        "        float aa = cabs2(a);\n"
        "        float t = safe_hypot2(aa, hn);\n"
        "        if (aa == 0.0f) {\n"
        "            st->cs[k] = 0.0f;\n"
        "            st->sn[k] = float2(1.0f, 0.0f);\n"
        "            st->H[k * BEM_MAXM + k] = float2(hn, 0.0f);\n"
        "        } else {\n"
        "            float2 ua = a / aa;\n"
        "            st->cs[k] = aa / t;\n"
        "            st->sn[k] = ua * (hn / t);\n"
        "            st->H[k * BEM_MAXM + k] = ua * t;\n"
        "        }\n"
        "        float2 gk = st->g[k];\n"
        "        st->g[k + 1u] = -cmul(cconj(st->sn[k]), gk);\n"
        "        st->g[k] = st->cs[k] * gk;\n"
        "        st->iters += 1u;\n"
        "        st->kk = k + 1u;\n"
        "        float est = cabs2(st->g[k + 1u]);\n"
        "        st->last_est = est;\n"
        "        if (!(hn > 0.0f)) {\n"
        "            st->stop = 1u;\n"
        "            st->brk = 1u;\n"
        "        } else if (st->fixed == 0u && est <= st->rtol) {\n"
        "            st->stop = 1u;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (op == GM_FIN_Y) {\n"
        "        if (st->done != 0u || st->active == 0u) return;\n"
        "        int k = int(st->kk);\n"
        "        for (int i = k - 1; i >= 0; i--) {\n"
        "            float2 s = st->g[i];\n"
        "            for (int l = i + 1; l < k; l++) s -= cmul(st->H[uint(i) * BEM_MAXM + uint(l)], st->y[l]);\n"
        "            st->y[i] = cdiv(s, st->H[uint(i) * BEM_MAXM + uint(i)]);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (op == GM_RES) {\n"
        "        if (st->done != 0u || st->active == 0u) return;\n"
        "        st->rnorm = st->nrm_scale[1] * st->nrm_root[1];\n"
        "        st->active = 0u;\n"
        "        if (st->stop != 0u) {\n"
        "            if (st->brk == 0u || st->rnorm <= st->rtol) st->converged = 1u;\n"
        "            st->done = 1u;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (op == GM_FINAL) {\n"
        "        if (st->converged == 0u && st->last_est <= st->rtol) st->converged = 1u;\n"
        "        st->restarts = st->cycles > 0u ? st->cycles - 1u : 0u;\n"
        "        st->done = 1u;\n"
        "        return;\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Compute Pipelines (ARC-Safe Cleanup)
// ---------------------------------------------------------------------------

enum {
    PSO_PREP = 0,
    PSO_CHECK_VALUES,
    PSO_CHECK_TARGETS,
    PSO_WEIGHTS,
    PSO_ASSEMBLE,
    PSO_MATVEC,
    PSO_EVAL,
    PSO_EVAL_FIELD,
    PSO_EVAL_FAR,
    PSO_GATE,
    PSO_ZERO,
    PSO_MAX1,
    PSO_SQ1,
    PSO_SQ2,
    PSO_BBOX1,
    PSO_BBOX2,
    PSO_MORTON,
    PSO_SORT_LOCAL,
    PSO_SORT_GLOBAL,
    PSO_SORT_MERGE,
    PSO_PERM,
    PSO_LEAF,
    PSO_UP,
    PSO_TRAV,
    PSO_UNPERM,
    PSO_GM_MINV,
    PSO_GM_INIT_VEC,
    PSO_GM_SCALE,
    PSO_GM_DOTS,
    PSO_GM_DRED,
    PSO_GM_AXPY,
    PSO_GM_FIN_X,
    PSO_GM_RESID,
    PSO_GM_FINAL_X,
    PSO_GM_CTRL,
    PSO_MV_JOIN,
    PSO_EV_JOIN,
    PSO_MV_NEAR,
    PSO_EV_NEAR,
    PSO_TILES,
    PSO_ASM_OP,
    PSO_DENSE_MV,
    PSO_COUNT
};

static const char *const k_pso_names[PSO_COUNT] = {
    "bem_prep",        "bem_check_values", "bem_check_targets", "bem_weights",
    "bem_assemble",    "bem_matvec",       "bem_eval",          "bem_eval_field",
    "bem_eval_far",    "bem_gate",         "bem_zero_u32",      "bem_max1",
    "bem_sq1",         "bem_sq2",          "bem_bbox1",         "bem_bbox2",
    "bem_morton",      "bem_sort_local",   "bem_sort_global",   "bem_sort_merge",
    "bem_perm",        "bem_leaf",         "bem_up",            "bem_trav",
    "bem_unperm",      "gm_minv",          "gm_init_vec",       "gm_scale",
    "gm_dots",         "gm_dred",          "gm_axpy",           "gm_fin_x",
    "gm_resid",        "gm_final_x",       "gm_ctrl",          "bem_mv_join",
    "bem_ev_join",     "bem_mv_near",      "bem_ev_near",      "bem_tiles",
    "bem_asm_op",      "bem_dense_mv"};

// Threads per threadgroup each pipeline is dispatched with.
static const uint32_t k_pso_tg[PSO_COUNT] = {
    BEM_TG, BEM_TG, BEM_TG, BEM_TG, BEM_TG, BEM_TG, BEM_TG, BEM_TG,
    BEM_TG, 32u,    BEM_TG, BEM_TG, BEM_TG, BEM_TG, BEM_TG, 32u,
    BEM_TG, 512u,   BEM_TG, 512u,   BEM_TG, 64u,    64u,    64u,
    BEM_TG, 64u,    BEM_TG, BEM_TG, BEM_TG, 32u,    BEM_TG, BEM_TG,
    BEM_TG, BEM_TG, 32u,    BEM_TG, BEM_TG, BEM_TG, BEM_TG, BEM_TG,
    BEM_TG, BEM_TG};

typedef struct bem_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[PSO_COUNT];
} bem_gpu_cache;

static pthread_mutex_t g_bem_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static bem_gpu_cache *g_bem_caches[8];
static size_t g_bem_cache_count = 0u;

static void free_bem_cache(bem_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < PSO_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
    free(c);
}

static __attribute__((destructor)) void gpu_bem_cache_cleanup(void)
{
    pthread_mutex_lock(&g_bem_cache_lock);
    for (size_t i = 0u; i < g_bem_cache_count; i++) {
        free_bem_cache(g_bem_caches[i]);
        g_bem_caches[i] = NULL;
    }
    g_bem_cache_count = 0u;
    pthread_mutex_unlock(&g_bem_cache_lock);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "missing Metal function %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg && msz > 0u) {
        snprintf(msg, msz, "pipeline %s failed: %s", name.UTF8String,
                 err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static bem_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                         size_t msz)
{
    pthread_mutex_lock(&g_bem_cache_lock);
    for (size_t i = 0u; i < g_bem_cache_count; i++) {
        if (g_bem_caches[i] != NULL && g_bem_caches[i]->dev == dev) {
            bem_gpu_cache *hit = g_bem_caches[i];
            pthread_mutex_unlock(&g_bem_cache_lock);
            return hit;
        }
    }
    if (g_bem_cache_count >= 8u) {
        set_msg(msg, msz, "too many Metal devices for the BEM cache");
        pthread_mutex_unlock(&g_bem_cache_lock);
        return NULL;
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSString *src = [NSString stringWithFormat:@"%@%@%@%@", bem_msl_part1(),
                                               bem_msl_part2(), bem_msl_part3(),
                                               bem_msl_part4()];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_bem_cache_lock);
        return NULL;
    }
    bem_gpu_cache *c = (bem_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for BEM GPU cache");
        pthread_mutex_unlock(&g_bem_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    for (int i = 0; i < PSO_COUNT; i++) {
        c->pso[i] = make_pso(dev, lib, @(k_pso_names[i]), msg, msz);
        if (c->pso[i] == nil) {
            free_bem_cache(c);
            pthread_mutex_unlock(&g_bem_cache_lock);
            return NULL;
        }
    }
    g_bem_caches[g_bem_cache_count++] = c;
    pthread_mutex_unlock(&g_bem_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent-Gated Scratch Pool (no completion handlers)
// ---------------------------------------------------------------------------

enum {
    SC_GC = 0,
    SC_GN,
    SC_GE,
    SC_WA,
    SC_WB,
    SC_WZ,
    SC_RED_MX,
    SC_RED_SQ,
    SC_ARGS,
    SC_KEYS,
    SC_PERM,
    SC_NODES,
    SC_BBOX,
    SC_MOM,
    SC_YS,
    SC_V,
    SC_TMP,
    SC_R,
    SC_BN,
    SC_XS,
    SC_MINV,
    SC_DOTP,
    SC_FMM_PART,
    SC_MV_PART,
    SC_MV_NEAR,
    SC_TILE,
    SC_DENSE,
    SC_DUMMY,
    SC_PRIV_CNT
};

enum {
    SC_SH_STATE = 0,
    SC_SH_CNTS,
    SC_SH_PERM,
    SC_SH_NODES,
    SC_SH_MOM,
    SC_SH_YS,
    SC_SH_CNT
};

@interface BmBemScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_PRIV_CNT];
    id<MTLBuffer> _sh[SC_SH_CNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmBemScratch
@end

static int ensure_priv(BmBemScratch *sc, id<MTLDevice> dev, int idx,
                       size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) return 1;
    sc->_priv[idx] = nil;
    sc->_priv[idx] = [dev newBufferWithLength:bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx] != nil;
}

static int ensure_sh(BmBemScratch *sc, id<MTLDevice> dev, int idx, size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_sh[idx] != nil && sc->_sh[idx].length >= bytes) return 1;
    sc->_sh[idx] = nil;
    sc->_sh[idx] = [dev newBufferWithLength:bytes
                                    options:MTLResourceStorageModeShared];
    return sc->_sh[idx] != nil;
}

@interface BmBemScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmBemScratch *> *_slots;
}
- (BmBemScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmBemScratch *)sc;
@end

@implementation BmBemScratchPool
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
- (BmBemScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmBemScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmBemScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmBemScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmBemScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle & Adaptive Shape-Key-Aware Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    BEM_OP_ASM = 0,
    BEM_OP_MV = 1,
    BEM_OP_FMM = 2,
    BEM_OP_EVAL = 3,
    BEM_OP_COUNT = 4
};

typedef struct bem_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} bem_hetero_state;

struct bm_gpu_bem {
    bm_bem_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    bem_gpu_cache *cache;
    BmBemScratch *sync_scratch;
    BmBemScratchPool *encode_pool;
    float user_split_frac;
    bem_hetero_state hetero[BEM_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_bem_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static bem_gpu_cache *lazy_cache_build(bm_gpu_bem *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    bem_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_bem_build_lock);
    if (c->cache == NULL) {
        bem_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    bem_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_bem_build_lock);
    return out;
}

static bem_gpu_cache *lazy_cache_get(const bm_gpu_bem *ctx_in)
{
    return lazy_cache_build((bm_gpu_bem *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_bem *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + BEM_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_bem *eng, id<MTLCommandBuffer> cb,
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
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

// Validation failures win over output overflow; NONFINITE wins over RANGE.
static inline bm_status state_to_status(const gpu_bem_state *s)
{
    if ((s->err & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((s->err & 2u) != 0u) return BM_ERR_RANGE;
    if (s->oflow != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * BEM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = BEM_HETERO_RATE_WEIGHT * cur +
                (1.0 - BEM_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > BEM_HETERO_OH_CAP_NS) ns = BEM_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_bem *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    bem_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < BEM_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_bem *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    bem_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0 && total_work > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) {
                tr->gpu_frac = BEM_HETERO_MIN_FRAC;
                return BEM_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < BEM_HETERO_MIN_FRAC) f = BEM_HETERO_MIN_FRAC;
        if (f > BEM_HETERO_MAX_FRAC) f = BEM_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= BEM_HETERO_HYSTERESIS) tr->gpu_frac = f;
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
        if (d > 0.0 && d < (double)BEM_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 25000ull;
}

static void hetero_record(bm_gpu_bem *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    bem_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    // Calls 0 and 1 run cold (verification, wake-up from GPU idle); the warm
    // calls that follow calibrate at steady-state clocks.
    if (used_wait_ts && gpu_ns > 0ull && tr->calls >= 2u) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static void hetero_record_cpu_fallback(bm_gpu_bem *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return;
    bem_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static uint32_t choose_hetero_gpu_items(uint32_t total, double frac,
                                        uint64_t step, uint32_t min_cpu)
{
    if (step == 0ull) step = 1ull;
    if (frac <= 0.0 || (uint64_t)total < step + (uint64_t)min_cpu) return 0u;
    uint64_t max_gpu = ((uint64_t)total - (uint64_t)min_cpu) / step * step;
    if (max_gpu < step) return 0u;
    uint64_t raw = (uint64_t)llround((double)total * frac);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_bem_mode resolve_sync_mode(bm_bem_mode req, int any_priv,
                                     uint64_t work, uint64_t min_gpu_work,
                                     uint64_t min_hetero_work)
{
    if (req == BM_BEM_GPU) return BM_BEM_GPU;
    if (req == BM_BEM_CPU) return BM_BEM_CPU;
    if (req == BM_BEM_HETERO) return BM_BEM_HETERO;
    if (any_priv) return BM_BEM_GPU;
    if (work < min_gpu_work) return BM_BEM_CPU;
    if (work >= min_hetero_work) return BM_BEM_HETERO;
    return BM_BEM_GPU;
}

static void finish_encode_scratch(bm_gpu_bem *eng, id<MTLCommandBuffer> cb,
                                  BmBemScratch *sc, bm_status st)
{
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        sc.doneSig = next_sig;
    }
    [eng->encode_pool recycle:sc];
}

bm_status bm_gpu_bem_create(void *device, void *queue, bm_bem_mode mode,
                            bm_gpu_bem **out, char *message,
                            size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_bem_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "command queue device does not match device");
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
                set_msg(message, message_size,
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size,
                    "failed to create Metal shared event");
            return BM_ERR_METAL;
        }
        bm_gpu_bem *eng = (bm_gpu_bem *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_bem");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->sync_scratch = [[BmBemScratch alloc] init];
        eng->encode_pool = [[BmBemScratchPool alloc] init];
        if (eng->sync_scratch == nil || eng->encode_pool == nil) {
            eng->dev = nil;
            eng->queue = nil;
            eng->event = nil;
            eng->sync_scratch = nil;
            eng->encode_pool = nil;
            free(eng);
            set_msg(message, message_size, "out of memory for BEM scratch pool");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_BEM_CPU && mode != BM_BEM_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_bem_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_bem_free(bm_gpu_bem *ctx)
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

bm_status bm_gpu_bem_set_split(bm_gpu_bem *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Encoding Helpers (zero-wait single-command-buffer primitives)
// ---------------------------------------------------------------------------

static inline uint32_t ceil_div_u32(uint64_t a, uint32_t b)
{
    return (uint32_t)((a + (uint64_t)b - 1ull) / (uint64_t)b);
}

static inline uint32_t choose_red_tgs(uint64_t count)
{
    uint64_t t = (count + BEM_TG - 1u) / BEM_TG;
    if (t < 1u) t = 1u;
    if (t > BEM_RED_MAX_TGS) t = BEM_RED_MAX_TGS;
    return (uint32_t)t;
}

static inline uint32_t choose_dot_tgs(uint32_t n)
{
    uint32_t t = ceil_div_u32(n, BEM_TG);
    if (t < 1u) t = 1u;
    if (t > BEM_DOT_MAX_TGS) t = BEM_DOT_MAX_TGS;
    return t;
}

static inline uint32_t pow2_at_least(uint32_t v)
{
    uint32_t p = 1u;
    while (p < v) p <<= 1u;
    return p;
}

static int check_all_psos(const bem_gpu_cache *c)
{
    for (int i = 0; i < PSO_COUNT; i++) {
        if (check_pso_tg(c->pso[i], k_pso_tg[i]) != BM_OK) return 0;
    }
    return 1;
}

static void enc_direct(id<MTLComputeCommandEncoder> enc, int pso, uint32_t tgx,
                       uint32_t tgy)
{
    [enc dispatchThreadgroups:MTLSizeMake(tgx > 0u ? tgx : 1u,
                                          tgy > 0u ? tgy : 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(k_pso_tg[pso], 1u, 1u)];
}

static void enc_indirect(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> args,
                         uint32_t slot, uint32_t tpg)
{
    [enc dispatchThreadgroupsWithIndirectBuffer:args
                           indirectBufferOffset:(NSUInteger)slot * 16u
                          threadsPerThreadgroup:MTLSizeMake(tpg, 1u, 1u)];
}

// Writes nslots indirect threadgroup counts at args slots base.., or zeros
// when the gate condition does not hold.
static void enc_gate(id<MTLComputeCommandEncoder> enc, const bem_gpu_cache *c,
                     id<MTLBuffer> st_b, id<MTLBuffer> args_b, uint32_t cond,
                     uint32_t base, const uint32_t (*dims)[2], uint32_t nslots)
{
    gpu_bem_gate_p gp;
    memset(&gp, 0, sizeof gp);
    gp.cond = cond;
    gp.nslots = nslots;
    gp.base = base;
    for (uint32_t s = 0u; s < nslots; s++) {
        gp.dims[s][0] = dims[s][0];
        gp.dims[s][1] = dims[s][1];
        gp.dims[s][2] = 1u;
    }
    [enc setComputePipelineState:c->pso[PSO_GATE]];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBuffer:args_b offset:0u atIndex:1];
    [enc setBytes:&gp length:sizeof gp atIndex:2];
    enc_direct(enc, PSO_GATE, 1u, 1u);
}

static int ensure_geo(BmBemScratch *sc, id<MTLDevice> dev, uint32_t n)
{
    const size_t nn = (size_t)n;
    return ensure_priv(sc, dev, SC_GC, nn * 16u) &&
           ensure_priv(sc, dev, SC_GN, nn * 16u) &&
           ensure_priv(sc, dev, SC_GE, nn * 8u) &&
           ensure_priv(sc, dev, SC_WA, nn * 16u) &&
           ensure_priv(sc, dev, SC_WB, nn * 16u) &&
           ensure_priv(sc, dev, SC_WZ, nn * 8u) &&
           ensure_priv(sc, dev, SC_TILE, (size_t)ceil_div_u32(n, BEM_TG) * 16u) &&
           ensure_priv(sc, dev, SC_RED_MX, BEM_RED_MAX_TGS * 4u) &&
           ensure_priv(sc, dev, SC_RED_SQ, BEM_RED_MAX_TGS * 16u) &&
           ensure_priv(sc, dev, SC_ARGS, BEM_ARG_SLOTS * 16u) &&
           ensure_priv(sc, dev, SC_DUMMY, 64u) &&
           ensure_sh(sc, dev, SC_SH_STATE, sizeof(gpu_bem_state));
}

// Zeroes the shared state and computes (and validates) panel geometry.
static void enc_geometry(id<MTLComputeCommandEncoder> enc,
                         const bem_gpu_cache *c, BmBemScratch *sc,
                         id<MTLBuffer> pan_b, size_t pan_off, uint32_t n,
                         float near_ratio, float far_ratio)
{
    id<MTLBuffer> st_b = sc->_sh[SC_SH_STATE];
    uint32_t cnt = (uint32_t)(sizeof(gpu_bem_state) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[PSO_ZERO]];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBytes:&cnt length:sizeof cnt atIndex:1];
    enc_direct(enc, PSO_ZERO, ceil_div_u32(cnt, BEM_TG), 1u);

    gpu_bem_geo_p gp = {n, 1u, 0u, 0u, resolve_near(near_ratio),
                        resolve_far(far_ratio), 0.0f, 0.0f};
    [enc setComputePipelineState:c->pso[PSO_PREP]];
    [enc setBuffer:pan_b offset:pan_off atIndex:0];
    [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_GE] offset:0u atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:&gp length:sizeof gp atIndex:5];
    enc_direct(enc, PSO_PREP, ceil_div_u32(n, BEM_TG), 1u);
    [enc setComputePipelineState:c->pso[PSO_TILES]];
    [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_GE] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_TILE] offset:0u atIndex:2];
    [enc setBytes:&n length:sizeof n atIndex:3];
    enc_direct(enc, PSO_TILES, ceil_div_u32(n, BEM_TG), 1u);
}

typedef struct bem_wsrc {
    __unsafe_unretained id<MTLBuffer> sig;
    size_t sig_off;
    __unsafe_unretained id<MTLBuffer> mu;
    size_t mu_off;
    int use_minv;
    int check;
    int write_z;
} bem_wsrc;

static void enc_weights(id<MTLComputeCommandEncoder> enc,
                        const bem_gpu_cache *c, BmBemScratch *sc, uint32_t n,
                        int helm, const float beta[2], const float gamma[2],
                        bem_wsrc w, int slot)
{
    gpu_bem_w_p wp = {n,
                      helm ? 1u : 0u,
                      w.sig != nil ? 1u : 0u,
                      w.mu != nil ? 1u : 0u,
                      beta[0],
                      beta[1],
                      gamma[0],
                      gamma[1],
                      w.use_minv ? 1u : 0u,
                      w.check ? 1u : 0u,
                      w.write_z ? 1u : 0u,
                      0u};
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    [enc setComputePipelineState:c->pso[PSO_WEIGHTS]];
    [enc setBuffer:(w.sig != nil ? w.sig : dummy)
            offset:(w.sig != nil ? w.sig_off : 0u)
           atIndex:0];
    [enc setBuffer:(w.mu != nil ? w.mu : dummy)
            offset:(w.mu != nil ? w.mu_off : 0u)
           atIndex:1];
    [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:2];
    [enc setBuffer:(w.use_minv ? sc->_priv[SC_MINV] : dummy) offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_WA] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_WB] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_WZ] offset:0u atIndex:6];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:7];
    [enc setBytes:&wp length:sizeof wp atIndex:8];
    if (slot < 0) {
        enc_direct(enc, PSO_WEIGHTS, ceil_div_u32(n, BEM_TG), 1u);
    } else {
        enc_indirect(enc, sc->_priv[SC_ARGS], (uint32_t)slot, BEM_TG);
    }
}

static void enc_check_values(id<MTLComputeCommandEncoder> enc,
                             const bem_gpu_cache *c, BmBemScratch *sc,
                             id<MTLBuffer> buf, size_t off, uint32_t count)
{
    gpu_bem_val_p vp = {count, 0u, 0u, 0u};
    [enc setComputePipelineState:c->pso[PSO_CHECK_VALUES]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:1];
    [enc setBytes:&vp length:sizeof vp atIndex:2];
    enc_direct(enc, PSO_CHECK_VALUES, choose_red_tgs(count), 1u);
}

// Source slices per row for an operator over count rows: enough rows times
// slices to fill the GPU, at most 16, and at least one 256-panel tile each.
static uint32_t mv_slices(uint32_t n, uint32_t count)
{
    if (count == 0u || count >= BEM_MV_THREADS) return 1u;
    uint32_t ns = (BEM_MV_THREADS + count - 1u) / count;
    const uint32_t by_tiles = ceil_div_u32(n, BEM_TG);
    if (ns > by_tiles) ns = by_tiles;
    if (ns > 16u) ns = 16u;
    return ns < 1u ? 1u : ns;
}

// slot < 0 dispatches directly; otherwise slot, and join_slot when ns > 1,
// hold gated indirect threadgroup counts.
static void enc_matvec_k(id<MTLComputeCommandEncoder> enc,
                         const bem_gpu_cache *c, BmBemScratch *sc,
                         id<MTLBuffer> pan_b, size_t pan_off, id<MTLBuffer> y_b,
                         size_t y_off, uint32_t n, uint32_t r0, uint32_t count,
                         int helm, float k, const float alpha[2], uint32_t ns,
                         int slot, uint32_t join_slot)
{
    gpu_bem_mv_p mp = {n, r0, count, helm ? 1u : 0u, k, alpha[0], alpha[1], ns};
    id<MTLBuffer> part = ns > 1u ? sc->_priv[SC_MV_PART] : sc->_priv[SC_DUMMY];
    id<MTLBuffer> near = sc->_priv[SC_MV_NEAR];
    [enc setComputePipelineState:c->pso[PSO_MV_NEAR]];
    [enc setBuffer:pan_b offset:pan_off atIndex:0];
    [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_GE] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_WB] offset:0u atIndex:4];
    [enc setBuffer:near offset:0u atIndex:5];
    [enc setBytes:&mp length:sizeof mp atIndex:6];
    [enc setBuffer:sc->_priv[SC_TILE] offset:0u atIndex:7];
    if (slot < 0) {
        enc_direct(enc, PSO_MV_NEAR, ceil_div_u32(count, BEM_TG), ns);
    } else {
        enc_indirect(enc, sc->_priv[SC_ARGS], (uint32_t)slot, BEM_TG);
    }
    [enc setComputePipelineState:c->pso[PSO_MATVEC]];
    [enc setBuffer:pan_b offset:pan_off atIndex:0];
    [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_GE] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_WA] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_WZ] offset:0u atIndex:6];
    [enc setBuffer:y_b offset:y_off atIndex:7];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:8];
    [enc setBytes:&mp length:sizeof mp atIndex:9];
    [enc setBuffer:part offset:0u atIndex:10];
    [enc setBuffer:near offset:0u atIndex:11];
    if (slot < 0) {
        enc_direct(enc, PSO_MATVEC, ceil_div_u32(count, BEM_TG), ns);
    } else {
        enc_indirect(enc, sc->_priv[SC_ARGS], (uint32_t)slot, BEM_TG);
    }
    if (ns <= 1u) return;
    [enc setComputePipelineState:c->pso[PSO_MV_JOIN]];
    [enc setBuffer:part offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_WZ] offset:0u atIndex:1];
    [enc setBuffer:y_b offset:y_off atIndex:2];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:3];
    [enc setBytes:&mp length:sizeof mp atIndex:4];
    if (slot < 0) {
        enc_direct(enc, PSO_MV_JOIN, ceil_div_u32(count, BEM_TG), 1u);
    } else {
        enc_indirect(enc, sc->_priv[SC_ARGS], join_slot, BEM_TG);
    }
}

// Two-pass overflow-proof norm of count (complex when cpx) values into state
// slot; slot 0 with sum_b writes the 16-byte summary.
static void enc_norm(id<MTLComputeCommandEncoder> enc, const bem_gpu_cache *c,
                     BmBemScratch *sc, id<MTLBuffer> buf, size_t off,
                     uint32_t count, int cpx, uint32_t slot,
                     id<MTLBuffer> sum_b, size_t sum_off, int skip_err,
                     int args_base)
{
    const uint32_t nt = choose_red_tgs(count);
    gpu_bem_red_p rp = {count, cpx ? 1u : 0u, slot, sum_b != nil ? 1u : 0u,
                        nt,    0u,           skip_err ? 1u : 0u, 0u};
    id<MTLBuffer> st_b = sc->_sh[SC_SH_STATE];
    id<MTLBuffer> args = sc->_priv[SC_ARGS];
    [enc setComputePipelineState:c->pso[PSO_MAX1]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBuffer:sc->_priv[SC_RED_MX] offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&rp length:sizeof rp atIndex:3];
    if (args_base < 0) {
        enc_direct(enc, PSO_MAX1, nt, 1u);
    } else {
        enc_indirect(enc, args, (uint32_t)args_base, BEM_TG);
    }
    [enc setComputePipelineState:c->pso[PSO_SQ1]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBuffer:sc->_priv[SC_RED_MX] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_RED_SQ] offset:0u atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&rp length:sizeof rp atIndex:4];
    if (args_base < 0) {
        enc_direct(enc, PSO_SQ1, nt, 1u);
    } else {
        enc_indirect(enc, args, (uint32_t)args_base + 1u, BEM_TG);
    }
    [enc setComputePipelineState:c->pso[PSO_SQ2]];
    [enc setBuffer:sc->_priv[SC_RED_SQ] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_RED_MX] offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[SC_DUMMY])
            offset:(sum_b != nil ? sum_off : 0u)
           atIndex:3];
    [enc setBytes:&rp length:sizeof rp atIndex:4];
    if (args_base < 0) {
        enc_direct(enc, PSO_SQ2, 1u, 1u);
    } else {
        enc_indirect(enc, args, (uint32_t)args_base + 2u, BEM_TG);
    }
}

// ---------------------------------------------------------------------------
// Operation Encoders
// ---------------------------------------------------------------------------

static bm_status enc_assemble_impl(bm_gpu_bem *eng, id<MTLCommandBuffer> cb,
                                   BmBemScratch *sc, id<MTLBuffer> pan_b,
                                   size_t pan_off, id<MTLBuffer> s_b,
                                   size_t s_off, id<MTLBuffer> d_b,
                                   size_t d_off, id<MTLBuffer> sum_b,
                                   size_t sum_off,
                                   const bm_bem_assemble_params *p, uint32_t r0,
                                   uint32_t count, int want_stats)
{
    const bem_gpu_cache *c = lazy_cache_get(eng);
    if (!check_all_psos(c)) return BM_ERR_UNSUPPORTED;
    const uint32_t n = p->n_panels;
    const int helm = p->kernel == BM_BEM_HELMHOLTZ;
    const uint32_t e = elem_floats(p->kernel);
    if (!ensure_geo(sc, eng->dev, n)) return BM_ERR_MEMORY;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_geometry(enc, c, sc, pan_b, pan_off, n, p->near_ratio, p->far_ratio);
    id<MTLBuffer> st_b = sc->_sh[SC_SH_STATE];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    for (uint32_t done = 0u; done < count;) {
        const uint32_t rows = count - done < 65535u ? count - done : 65535u;
        const uint32_t dims[1][2] = {{ceil_div_u32(n, BEM_TG), rows}};
        enc_gate(enc, c, st_b, sc->_priv[SC_ARGS], GATE_OK, 0u, dims, 1u);
        gpu_bem_as_p ap = {n,
                           r0 + done,
                           rows,
                           helm ? 1u : 0u,
                           s_b != nil ? 1u : 0u,
                           d_b != nil ? 1u : 0u,
                           0u,
                           0u,
                           p->wavenumber,
                           0.0f,
                           0.0f,
                           0.0f};
        [enc setComputePipelineState:c->pso[PSO_ASSEMBLE]];
        [enc setBuffer:pan_b offset:pan_off atIndex:0];
        [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_GE] offset:0u atIndex:3];
        [enc setBuffer:(s_b != nil ? s_b : dummy)
                offset:(s_b != nil ? s_off : 0u)
               atIndex:4];
        [enc setBuffer:(d_b != nil ? d_b : dummy)
                offset:(d_b != nil ? d_off : 0u)
               atIndex:5];
        [enc setBuffer:st_b offset:0u atIndex:6];
        [enc setBytes:&ap length:sizeof ap atIndex:7];
        enc_indirect(enc, sc->_priv[SC_ARGS], 0u, BEM_TG);
        done += rows;
    }
    if (want_stats || sum_b != nil) {
        id<MTLBuffer> ob = s_b != nil ? s_b : d_b;
        const size_t ooff = (s_b != nil ? s_off : d_off) +
                            (size_t)r0 * (size_t)n * (size_t)e * 4u;
        const uint64_t cnt = (uint64_t)count * (uint64_t)n;
        enc_norm(enc, c, sc, ob, ooff, cnt > UINT32_MAX ? UINT32_MAX : (uint32_t)cnt,
                 helm, 0u, sum_b, sum_off, 1, -1);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status enc_matvec_impl(bm_gpu_bem *eng, id<MTLCommandBuffer> cb,
                                 BmBemScratch *sc, id<MTLBuffer> pan_b,
                                 size_t pan_off, id<MTLBuffer> x_b, size_t x_off,
                                 id<MTLBuffer> y_b, size_t y_off,
                                 id<MTLBuffer> sum_b, size_t sum_off,
                                 const bm_bem_matvec_params *p, uint32_t r0,
                                 uint32_t count, int want_stats)
{
    const bem_gpu_cache *c = lazy_cache_get(eng);
    if (!check_all_psos(c)) return BM_ERR_UNSUPPORTED;
    const uint32_t n = p->n_panels;
    const int helm = p->kernel == BM_BEM_HELMHOLTZ;
    const uint32_t e = elem_floats(p->kernel);
    const uint32_t ns = mv_slices(n, count);
    if (!ensure_geo(sc, eng->dev, n)) return BM_ERR_MEMORY;
    if (!ensure_priv(sc, eng->dev, SC_MV_NEAR, (size_t)ns * count * 16u) ||
        (ns > 1u && !ensure_priv(sc, eng->dev, SC_MV_PART, (size_t)ns * count * 16u))) {
        return BM_ERR_MEMORY;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_geometry(enc, c, sc, pan_b, pan_off, n, p->near_ratio, p->far_ratio);
    bem_wsrc w = {x_b, x_off, x_b, x_off, 0, 1, 1};
    enc_weights(enc, c, sc, n, helm, p->beta, p->gamma, w, -1);
    const uint32_t dims[2][2] = {{ceil_div_u32(count, BEM_TG), ns},
                                 {ceil_div_u32(count, BEM_TG), 1u}};
    enc_gate(enc, c, sc->_sh[SC_SH_STATE], sc->_priv[SC_ARGS], GATE_OK, 0u,
             dims, ns > 1u ? 2u : 1u);
    enc_matvec_k(enc, c, sc, pan_b, pan_off, y_b, y_off, n, r0, count, helm,
                 p->wavenumber, p->alpha, ns, 0, 1u);
    if (want_stats || sum_b != nil) {
        enc_norm(enc, c, sc, y_b, y_off + (size_t)r0 * e * 4u, count, helm, 0u,
                 sum_b, sum_off, 1, -1);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status enc_eval_impl(bm_gpu_bem *eng, id<MTLCommandBuffer> cb,
                               BmBemScratch *sc, id<MTLBuffer> pan_b,
                               size_t pan_off, id<MTLBuffer> sig_b,
                               size_t sig_off, id<MTLBuffer> mu_b, size_t mu_off,
                               id<MTLBuffer> tgt_b, size_t tgt_off,
                               id<MTLBuffer> val_b, size_t val_off,
                               id<MTLBuffer> fld_b, size_t fld_off,
                               id<MTLBuffer> sum_b, size_t sum_off,
                               const bm_bem_eval_params *p, uint32_t t0,
                               uint32_t count, int want_stats)
{
    const bem_gpu_cache *c = lazy_cache_get(eng);
    if (!check_all_psos(c)) return BM_ERR_UNSUPPORTED;
    const uint32_t n = p->n_panels;
    const int helm = p->kernel == BM_BEM_HELMHOLTZ;
    const uint32_t e = elem_floats(p->kernel);
    const int want_s = p->beta[0] != 0.0f || p->beta[1] != 0.0f;
    const int want_d = p->gamma[0] != 0.0f || p->gamma[1] != 0.0f;
    const int far = (p->flags & BM_BEM_FLAG_FAR_FIELD) != 0u;
    const int field = (p->flags & BM_BEM_FLAG_FIELD) != 0u;
    const uint32_t ns = (far || field) ? 1u : mv_slices(n, count);
    if (!ensure_geo(sc, eng->dev, n)) return BM_ERR_MEMORY;
    if ((!far && !field && !ensure_priv(sc, eng->dev, SC_MV_NEAR, (size_t)ns * count * 16u)) ||
        (ns > 1u && !ensure_priv(sc, eng->dev, SC_MV_PART, (size_t)ns * count * 16u))) {
        return BM_ERR_MEMORY;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_geometry(enc, c, sc, pan_b, pan_off, n, p->near_ratio, p->far_ratio);
    bem_wsrc w = {want_s ? sig_b : nil, sig_off, want_d ? mu_b : nil, mu_off,
                  0,                    1,       0};
    enc_weights(enc, c, sc, n, helm, p->beta, p->gamma, w, -1);
    id<MTLBuffer> st_b = sc->_sh[SC_SH_STATE];
    gpu_bem_tgt_p tp = {p->n_targets, far ? 1u : 0u, 0u, 0u};
    [enc setComputePipelineState:c->pso[PSO_CHECK_TARGETS]];
    [enc setBuffer:tgt_b offset:tgt_off atIndex:0];
    [enc setBuffer:st_b offset:0u atIndex:1];
    [enc setBytes:&tp length:sizeof tp atIndex:2];
    enc_direct(enc, PSO_CHECK_TARGETS, ceil_div_u32(p->n_targets, BEM_TG), 1u);

    const uint32_t dims[2][2] = {{ceil_div_u32(count, BEM_TG), ns},
                                 {ceil_div_u32(count, BEM_TG), 1u}};
    enc_gate(enc, c, st_b, sc->_priv[SC_ARGS], GATE_OK, 0u, dims, ns > 1u ? 2u : 1u);
    gpu_bem_ev_p ep = {n, t0, count, helm ? 1u : 0u, p->wavenumber, ns, 0.0f, 0.0f};
    id<MTLBuffer> part = ns > 1u ? sc->_priv[SC_MV_PART] : sc->_priv[SC_DUMMY];
    if (far) {
        [enc setComputePipelineState:c->pso[PSO_EVAL_FAR]];
        [enc setBuffer:pan_b offset:pan_off atIndex:0];
        [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_WB] offset:0u atIndex:2];
        [enc setBuffer:tgt_b offset:tgt_off atIndex:3];
        [enc setBuffer:val_b offset:val_off atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&ep length:sizeof ep atIndex:6];
    } else {
        if (!field) {
            [enc setComputePipelineState:c->pso[PSO_EV_NEAR]];
            [enc setBuffer:pan_b offset:pan_off atIndex:0];
            [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SC_GE] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[SC_WB] offset:0u atIndex:4];
            [enc setBuffer:tgt_b offset:tgt_off atIndex:5];
            [enc setBuffer:sc->_priv[SC_MV_NEAR] offset:0u atIndex:6];
            [enc setBytes:&ep length:sizeof ep atIndex:7];
            [enc setBuffer:sc->_priv[SC_TILE] offset:0u atIndex:8];
            enc_indirect(enc, sc->_priv[SC_ARGS], 0u, BEM_TG);
        }
        [enc setComputePipelineState:c->pso[field ? PSO_EVAL_FIELD : PSO_EVAL]];
        [enc setBuffer:pan_b offset:pan_off atIndex:0];
        [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_GE] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_WA] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_WB] offset:0u atIndex:5];
        [enc setBuffer:tgt_b offset:tgt_off atIndex:6];
        [enc setBuffer:val_b offset:val_off atIndex:7];
        if (field) {
            [enc setBuffer:fld_b offset:fld_off atIndex:8];
            [enc setBuffer:st_b offset:0u atIndex:9];
            [enc setBytes:&ep length:sizeof ep atIndex:10];
        } else {
            [enc setBuffer:st_b offset:0u atIndex:8];
            [enc setBytes:&ep length:sizeof ep atIndex:9];
            [enc setBuffer:part offset:0u atIndex:10];
            [enc setBuffer:sc->_priv[SC_MV_NEAR] offset:0u atIndex:11];
        }
    }
    enc_indirect(enc, sc->_priv[SC_ARGS], 0u, BEM_TG);
    if (ns > 1u) {
        [enc setComputePipelineState:c->pso[PSO_EV_JOIN]];
        [enc setBuffer:part offset:0u atIndex:0];
        [enc setBuffer:val_b offset:val_off atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&ep length:sizeof ep atIndex:3];
        enc_indirect(enc, sc->_priv[SC_ARGS], 1u, BEM_TG);
    }
    if (want_stats || sum_b != nil) {
        enc_norm(enc, c, sc, val_b, val_off + (size_t)t0 * e * 4u, count, helm,
                 0u, sum_b, sum_off, 1, -1);
    }
    [enc endEncoding];
    return BM_OK;
}

typedef struct bem_fmm_shape {
    uint32_t n, leaf, nl, P, npad, levels, tq;
} bem_fmm_shape;

static bem_fmm_shape fmm_shape(const bm_bem_fmm_params *p)
{
    bem_fmm_shape s;
    s.n = p->n_panels;
    s.leaf = p->leaf_size == 0u ? BM_BEM_DEFAULT_LEAF : p->leaf_size;
    s.nl = ceil_div_u32(s.n, s.leaf);
    s.P = bm_bem_fmm_slots(s.n, s.leaf);
    s.npad = pow2_at_least(s.n);
    if (s.npad < BEM_SORT_BLOCK) s.npad = BEM_SORT_BLOCK;
    s.levels = 1u;
    for (uint32_t q = s.P; q > 1u; q >>= 1u) s.levels++;
    s.tq = s.leaf <= 32u ? 32u : 64u;
    return s;
}

static gpu_bem_fm_p fmm_params(const bm_bem_fmm_params *p, bem_fmm_shape s)
{
    gpu_bem_fm_p fp;
    memset(&fp, 0, sizeof fp);
    fp.n = s.n;
    fp.P = s.P;
    fp.leaf = s.leaf;
    fp.nl = s.nl;
    fp.helm = p->kernel == BM_BEM_HELMHOLTZ ? 1u : 0u;
    fp.npad = s.npad;
    fp.k = p->wavenumber;
    fp.theta = p->theta == 0.0f ? BM_BEM_DEFAULT_THETA : p->theta;
    fp.far_ratio = resolve_far(p->far_ratio);
    fp.ar = p->alpha[0];
    fp.ai = p->alpha[1];
    return fp;
}

static void enc_trav(id<MTLComputeCommandEncoder> enc, const bem_gpu_cache *c,
                     BmBemScratch *sc, id<MTLBuffer> pan_b, size_t pan_off,
                     id<MTLBuffer> perm_b, id<MTLBuffer> nodes_b,
                     id<MTLBuffer> mom_b, id<MTLBuffer> ys_b,
                     gpu_bem_fm_p fp, uint32_t tq, uint32_t slot)
{
    [enc setComputePipelineState:c->pso[PSO_TRAV]];
    [enc setBuffer:pan_b offset:pan_off atIndex:0];
    [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_GE] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_WB] offset:0u atIndex:4];
    [enc setBuffer:perm_b offset:0u atIndex:5];
    [enc setBuffer:nodes_b offset:0u atIndex:6];
    [enc setBuffer:mom_b offset:0u atIndex:7];
    [enc setBuffer:ys_b offset:0u atIndex:8];
    [enc setBuffer:sc->_sh[SC_SH_CNTS] offset:0u atIndex:9];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:10];
    // Several threads share each target's walk, each evaluating every K-th
    // accepted cluster or direct leaf, which hides the latency of the walk.
    // Four for Laplace and two for Helmholtz measured fastest from 16,384 to
    // 131,072 panels.
    uint32_t ksub = fp.helm != 0u ? 2u : 4u;
    const uint32_t kmax = (uint32_t)c->pso[PSO_TRAV].maxTotalThreadsPerThreadgroup / tq;
    if (ksub > kmax) ksub = kmax;
    if (ksub > BEM_TG / tq) ksub = BEM_TG / tq;
    if (ksub < 1u) ksub = 1u;
    fp.ksub = ksub;
    [enc setBytes:&fp length:sizeof fp atIndex:11];
    enc_indirect(enc, sc->_priv[SC_ARGS], slot, tq * ksub);
}

static bm_status enc_fmm_impl(bm_gpu_bem *eng, id<MTLCommandBuffer> cb,
                              BmBemScratch *sc, id<MTLBuffer> pan_b,
                              size_t pan_off, id<MTLBuffer> x_b, size_t x_off,
                              id<MTLBuffer> y_b, size_t y_off,
                              id<MTLBuffer> sum_b, size_t sum_off,
                              const bm_bem_fmm_params *p, int want_stats)
{
    const bem_gpu_cache *c = lazy_cache_get(eng);
    if (!check_all_psos(c)) return BM_ERR_UNSUPPORTED;
    const bem_fmm_shape s = fmm_shape(p);
    const int helm = p->kernel == BM_BEM_HELMHOLTZ;
    const uint32_t e = elem_floats(p->kernel);
    const size_t slots2 = 2u * (size_t)s.P;
    if (!ensure_geo(sc, eng->dev, s.n) ||
        !ensure_priv(sc, eng->dev, SC_KEYS, (size_t)s.npad * 8u) ||
        !ensure_priv(sc, eng->dev, SC_PERM, (size_t)s.n * 4u) ||
        !ensure_priv(sc, eng->dev, SC_NODES, slots2 * sizeof(gpu_bem_node)) ||
        !ensure_priv(sc, eng->dev, SC_BBOX, slots2 * 24u) ||
        !ensure_priv(sc, eng->dev, SC_MOM, slots2 * BEM_NM * 4u * e) ||
        !ensure_priv(sc, eng->dev, SC_YS, (size_t)s.n * 4u * e) ||
        !ensure_priv(sc, eng->dev, SC_FMM_PART, BEM_RED_MAX_TGS * 32u) ||
        !ensure_sh(sc, eng->dev, SC_SH_CNTS, (size_t)s.nl * 8u)) {
        return BM_ERR_MEMORY;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_geometry(enc, c, sc, pan_b, pan_off, s.n, p->near_ratio, p->far_ratio);
    bem_wsrc w = {x_b, x_off, x_b, x_off, 0, 1, 0};
    enc_weights(enc, c, sc, s.n, helm, p->beta, p->gamma, w, -1);
    id<MTLBuffer> st_b = sc->_sh[SC_SH_STATE];
    const uint32_t dims[2][2] = {{ceil_div_u32(s.P, 64u), 1u}, {s.nl, 1u}};
    enc_gate(enc, c, st_b, sc->_priv[SC_ARGS], GATE_OK, 0u, dims, 2u);

    gpu_bem_fm_p fp = fmm_params(p, s);
    const uint32_t bt = choose_red_tgs(s.n);
    [enc setComputePipelineState:c->pso[PSO_BBOX1]];
    [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_FMM_PART] offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&fp length:sizeof fp atIndex:3];
    enc_direct(enc, PSO_BBOX1, bt, 1u);
    [enc setComputePipelineState:c->pso[PSO_BBOX2]];
    [enc setBuffer:sc->_priv[SC_FMM_PART] offset:0u atIndex:0];
    [enc setBuffer:st_b offset:0u atIndex:1];
    [enc setBytes:&bt length:sizeof bt atIndex:2];
    enc_direct(enc, PSO_BBOX2, 1u, 1u);

    id<MTLBuffer> keys = sc->_priv[SC_KEYS];
    [enc setComputePipelineState:c->pso[PSO_MORTON]];
    [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:0];
    [enc setBuffer:keys offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&fp length:sizeof fp atIndex:3];
    enc_direct(enc, PSO_MORTON, ceil_div_u32(s.npad, BEM_TG), 1u);

    [enc setComputePipelineState:c->pso[PSO_SORT_LOCAL]];
    [enc setBuffer:keys offset:0u atIndex:0];
    [enc setBuffer:st_b offset:0u atIndex:1];
    enc_direct(enc, PSO_SORT_LOCAL, s.npad / BEM_SORT_BLOCK, 1u);
    for (uint32_t k = 2u * BEM_SORT_BLOCK; k <= s.npad; k <<= 1u) {
        for (uint32_t j = k >> 1u; j >= BEM_SORT_BLOCK; j >>= 1u) {
            fp.kk = k;
            fp.jj = j;
            [enc setComputePipelineState:c->pso[PSO_SORT_GLOBAL]];
            [enc setBuffer:keys offset:0u atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBytes:&fp length:sizeof fp atIndex:2];
            enc_direct(enc, PSO_SORT_GLOBAL, ceil_div_u32(s.npad / 2u, BEM_TG), 1u);
        }
        fp.kk = k;
        [enc setComputePipelineState:c->pso[PSO_SORT_MERGE]];
        [enc setBuffer:keys offset:0u atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBytes:&fp length:sizeof fp atIndex:2];
        enc_direct(enc, PSO_SORT_MERGE, s.npad / BEM_SORT_BLOCK, 1u);
    }
    [enc setComputePipelineState:c->pso[PSO_PERM]];
    [enc setBuffer:keys offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_PERM] offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&fp length:sizeof fp atIndex:3];
    enc_direct(enc, PSO_PERM, ceil_div_u32(s.n, BEM_TG), 1u);

    [enc setComputePipelineState:c->pso[PSO_LEAF]];
    [enc setBuffer:pan_b offset:pan_off atIndex:0];
    [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_GE] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_WA] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_PERM] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_NODES] offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SC_BBOX] offset:0u atIndex:7];
    [enc setBuffer:sc->_priv[SC_MOM] offset:0u atIndex:8];
    [enc setBuffer:st_b offset:0u atIndex:9];
    [enc setBytes:&fp length:sizeof fp atIndex:10];
    enc_indirect(enc, sc->_priv[SC_ARGS], 0u, 64u);

    for (uint32_t lo = s.P >> 1u; lo >= 1u; lo >>= 1u) {
        fp.lo = lo;
        fp.hi = 2u * lo;
        [enc setComputePipelineState:c->pso[PSO_UP]];
        [enc setBuffer:sc->_priv[SC_NODES] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_BBOX] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_MOM] offset:0u atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&fp length:sizeof fp atIndex:4];
        enc_direct(enc, PSO_UP, ceil_div_u32(lo, 64u), 1u);
    }
    fp.g0 = 0u;
    fp.gcount = s.nl;
    enc_trav(enc, c, sc, pan_b, pan_off, sc->_priv[SC_PERM],
             sc->_priv[SC_NODES], sc->_priv[SC_MOM], sc->_priv[SC_YS], fp, s.tq,
             1u);

    [enc setComputePipelineState:c->pso[PSO_UNPERM]];
    [enc setBuffer:x_b offset:x_off atIndex:0];
    [enc setBuffer:sc->_priv[SC_YS] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_PERM] offset:0u atIndex:2];
    [enc setBuffer:y_b offset:y_off atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:&fp length:sizeof fp atIndex:5];
    enc_direct(enc, PSO_UNPERM, ceil_div_u32(s.n, BEM_TG), 1u);
    if (want_stats || sum_b != nil) {
        enc_norm(enc, c, sc, y_b, y_off, s.n, helm, 0u, sum_b, sum_off, 1, -1);
    }
    [enc endEncoding];
    return BM_OK;
}

// Target groups [0, g_count) against a tree built on the CPU into shared
// perm / nodes / moments; results land in the shared sorted buffer ys.
static bm_status enc_fmm_groups_impl(bm_gpu_bem *eng, id<MTLCommandBuffer> cb,
                                     BmBemScratch *sc, id<MTLBuffer> pan_b,
                                     id<MTLBuffer> x_b,
                                     const bm_bem_fmm_params *p,
                                     uint32_t g_count)
{
    const bem_gpu_cache *c = lazy_cache_get(eng);
    if (!check_all_psos(c)) return BM_ERR_UNSUPPORTED;
    const bem_fmm_shape s = fmm_shape(p);
    const int helm = p->kernel == BM_BEM_HELMHOLTZ;
    if (!ensure_geo(sc, eng->dev, s.n)) return BM_ERR_MEMORY;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_geometry(enc, c, sc, pan_b, 0u, s.n, p->near_ratio, p->far_ratio);
    bem_wsrc w = {x_b, 0u, x_b, 0u, 0, 1, 0};
    enc_weights(enc, c, sc, s.n, helm, p->beta, p->gamma, w, -1);
    const uint32_t dims[1][2] = {{g_count, 1u}};
    enc_gate(enc, c, sc->_sh[SC_SH_STATE], sc->_priv[SC_ARGS], GATE_OK, 0u,
             dims, 1u);
    gpu_bem_fm_p fp = fmm_params(p, s);
    fp.g0 = 0u;
    fp.gcount = g_count;
    enc_trav(enc, c, sc, pan_b, 0u, sc->_sh[SC_SH_PERM], sc->_sh[SC_SH_NODES],
             sc->_sh[SC_SH_MOM], sc->_sh[SC_SH_YS], fp, s.tq, 0u);
    [enc endEncoding];
    return BM_OK;
}

static void enc_ctrl(id<MTLComputeCommandEncoder> enc, const bem_gpu_cache *c,
                     BmBemScratch *sc, gpu_bem_gm_p gp, uint32_t op)
{
    gp.op = op;
    [enc setComputePipelineState:c->pso[PSO_GM_CTRL]];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:0];
    [enc setBytes:&gp length:sizeof gp atIndex:1];
    enc_direct(enc, PSO_GM_CTRL, 1u, 1u);
}

static void enc_gm_vec(id<MTLComputeCommandEncoder> enc, const bem_gpu_cache *c,
                       BmBemScratch *sc, int pso, gpu_bem_gm_p gp,
                       id<MTLBuffer> b0, size_t o0, id<MTLBuffer> b1, size_t o1,
                       id<MTLBuffer> b2, size_t o2, int with_state,
                       uint32_t slot)
{
    uint32_t idx = 0u;
    [enc setComputePipelineState:c->pso[pso]];
    if (b0 != nil) [enc setBuffer:b0 offset:o0 atIndex:idx++];
    if (b1 != nil) [enc setBuffer:b1 offset:o1 atIndex:idx++];
    if (b2 != nil) [enc setBuffer:b2 offset:o2 atIndex:idx++];
    if (with_state) [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:idx++];
    [enc setBytes:&gp length:sizeof gp atIndex:idx];
    enc_indirect(enc, sc->_priv[SC_ARGS], slot, k_pso_tg[pso]);
}

static void enc_dense_mv(id<MTLComputeCommandEncoder> enc,
                         const bem_gpu_cache *c, BmBemScratch *sc,
                         id<MTLBuffer> y_b, size_t y_off, const gpu_bem_op_p *op,
                         uint32_t slot)
{
    [enc setComputePipelineState:c->pso[PSO_DENSE_MV]];
    [enc setBuffer:sc->_priv[SC_DENSE] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_WZ] offset:0u atIndex:1];
    [enc setBuffer:y_b offset:y_off atIndex:2];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:3];
    [enc setBytes:op length:sizeof *op atIndex:4];
    enc_indirect(enc, sc->_priv[SC_ARGS], slot, BEM_TG);
}

static bm_status enc_solve_impl(bm_gpu_bem *eng, id<MTLCommandBuffer> cb,
                                BmBemScratch *sc, id<MTLBuffer> pan_b,
                                size_t pan_off, id<MTLBuffer> b_b, size_t b_off,
                                id<MTLBuffer> x_b, size_t x_off,
                                id<MTLBuffer> sum_b, size_t sum_off,
                                const bm_bem_solve_params *p, int want_stats)
{
    const bem_gpu_cache *c = lazy_cache_get(eng);
    if (!check_all_psos(c)) return BM_ERR_UNSUPPORTED;
    const uint32_t n = p->n_panels;
    const int helm = p->kernel == BM_BEM_HELMHOLTZ;
    const uint32_t e = elem_floats(p->kernel);
    const uint32_t m = p->restart == 0u ? BM_BEM_DEFAULT_RESTART : p->restart;
    const uint64_t vl = (uint64_t)n * e;
    if (vl > UINT32_MAX) return BM_ERR_RANGE;
    const size_t vb = (size_t)vl * 4u;
    if (!ensure_geo(sc, eng->dev, n) ||
        !ensure_priv(sc, eng->dev, SC_V, vb * ((size_t)m + 1u)) ||
        !ensure_priv(sc, eng->dev, SC_TMP, vb) ||
        !ensure_priv(sc, eng->dev, SC_R, vb) ||
        !ensure_priv(sc, eng->dev, SC_BN, vb) ||
        !ensure_priv(sc, eng->dev, SC_XS, vb) ||
        !ensure_priv(sc, eng->dev, SC_MINV, (size_t)n * 8u) ||
        !ensure_priv(sc, eng->dev, SC_DOTP,
                     (size_t)(BM_BEM_MAX_RESTART + 1u) * BEM_DOT_MAX_TGS * 16u)) {
        return BM_ERR_MEMORY;
    }
    // An operator that fits in BEM_DENSE_BYTES is assembled once and GMRES
    // runs on it; otherwise, or when the buffer cannot be had, matrix-free.
    const uint32_t ld = (n + 3u) & ~3u;
    const uint64_t dbytes = (uint64_t)n * ld * e * 4u;
    int dense = dbytes <= BEM_DENSE_BYTES && dbytes <= eng->dev.maxBufferLength;
    if (dense && !ensure_priv(sc, eng->dev, SC_DENSE, (size_t)dbytes)) dense = 0;
    const uint32_t ns = dense ? 1u : mv_slices(n, n);
    if (!dense && (!ensure_priv(sc, eng->dev, SC_MV_NEAR, (size_t)ns * n * 16u) ||
                   (ns > 1u && !ensure_priv(sc, eng->dev, SC_MV_PART,
                                            (size_t)ns * n * 16u)))) {
        return BM_ERR_MEMORY;
    }
    const gpu_bem_op_p op = {n,           ld,          helm ? 1u : 0u, 0u,
                             p->wavenumber, p->beta[0], p->beta[1],   p->gamma[0],
                             p->gamma[1], p->alpha[0], p->alpha[1],   0.0f};
    const uint32_t mvd[2] = {dense ? ceil_div_u32(n, BEM_TG / 32u) : ceil_div_u32(n, BEM_TG),
                             ns};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_geometry(enc, c, sc, pan_b, pan_off, n, p->near_ratio, p->far_ratio);
    enc_check_values(enc, c, sc, b_b, b_off, (uint32_t)vl);

    id<MTLBuffer> st_b = sc->_sh[SC_SH_STATE];
    id<MTLBuffer> args = sc->_priv[SC_ARGS];
    id<MTLBuffer> V = sc->_priv[SC_V];
    id<MTLBuffer> R = sc->_priv[SC_R];
    id<MTLBuffer> BN = sc->_priv[SC_BN];
    id<MTLBuffer> XS = sc->_priv[SC_XS];
    id<MTLBuffer> TMP = sc->_priv[SC_TMP];
    id<MTLBuffer> MINV = sc->_priv[SC_MINV];
    id<MTLBuffer> DOTP = sc->_priv[SC_DOTP];

    gpu_bem_gm_p gp;
    memset(&gp, 0, sizeof gp);
    gp.n = n;
    gp.helm = helm ? 1u : 0u;
    gp.precond = (p->flags & BM_BEM_FLAG_NO_PRECOND) == 0u ? 1u : 0u;
    gp.max_iters = p->max_iters;
    gp.m = m;
    gp.fixed = (p->flags & BM_BEM_FLAG_FIXED_ITERS) != 0u ? 1u : 0u;
    gp.rtol = p->rtol == 0.0f ? BM_BEM_DEFAULT_RTOL : p->rtol;
    gp.ar = p->alpha[0];
    gp.ai = p->alpha[1];
    gp.br = p->beta[0];
    gp.bi = p->beta[1];
    gp.chunk_tgs = choose_dot_tgs(n);
    enc_ctrl(enc, c, sc, gp, GM_SETUP);

    const uint32_t vt = ceil_div_u32(vl, BEM_TG);
    const uint32_t nt = ceil_div_u32(n, BEM_TG);
    const uint32_t rv = choose_red_tgs(n);
    {
        const uint32_t dims[8][2] = {{ceil_div_u32(n, 64u), 1u}, {rv, 1u}, {rv, 1u},
                                     {1u, 1u},                   {vt, 1u}, {rv, 1u},
                                     {rv, 1u},                   {1u, 1u}};
        enc_gate(enc, c, st_b, args, GATE_OK, 0u, dims, 8u);
    }
    [enc setComputePipelineState:c->pso[PSO_GM_MINV]];
    [enc setBuffer:pan_b offset:pan_off atIndex:0];
    [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_GE] offset:0u atIndex:3];
    [enc setBuffer:MINV offset:0u atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&gp length:sizeof gp atIndex:6];
    [enc setBytes:&p->wavenumber length:sizeof(float) atIndex:7];
    enc_indirect(enc, args, 0u, 64u);
    if (dense) {
        const uint32_t dims[1][2] = {{ceil_div_u32(ld, BEM_TG), n}};
        enc_gate(enc, c, st_b, args, GATE_OK, 18u, dims, 1u);
        [enc setComputePipelineState:c->pso[PSO_ASM_OP]];
        [enc setBuffer:pan_b offset:pan_off atIndex:0];
        [enc setBuffer:sc->_priv[SC_GC] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_GN] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_GE] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_DENSE] offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&op length:sizeof op atIndex:6];
        enc_indirect(enc, args, 18u, BEM_TG);
    }
    enc_norm(enc, c, sc, b_b, b_off, n, helm, 3u, nil, 0u, 0, 1);
    [enc setComputePipelineState:c->pso[PSO_GM_INIT_VEC]];
    [enc setBuffer:b_b offset:b_off atIndex:0];
    [enc setBuffer:BN offset:0u atIndex:1];
    [enc setBuffer:R offset:0u atIndex:2];
    [enc setBuffer:XS offset:0u atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:&gp length:sizeof gp atIndex:5];
    enc_indirect(enc, args, 4u, BEM_TG);
    enc_norm(enc, c, sc, R, 0u, n, helm, 1u, nil, 0u, 0, 5);
    enc_ctrl(enc, c, sc, gp, GM_INIT);

    const uint32_t cycles = ceil_div_u32(p->max_iters, m);
    const bem_wsrc vw = {nil, 0u, nil, 0u, 1, 0, 1};
    for (uint32_t cy = 0u; cy < cycles; cy++) {
        enc_ctrl(enc, c, sc, gp, GM_CYCLE);
        {
            const uint32_t dims[1][2] = {{vt, 1u}};
            enc_gate(enc, c, st_b, args, GATE_CYCLE, 8u, dims, 1u);
        }
        gp.slot = 1u;
        enc_gm_vec(enc, c, sc, PSO_GM_SCALE, gp, R, 0u, V, 0u, nil, 0u, 1, 8u);
        const uint32_t left = p->max_iters - cy * m;
        const uint32_t steps = left < m ? left : m;
        for (uint32_t s = 0u; s < steps; s++) {
            const uint32_t nv = s + 1u;
            const size_t vs_off = (size_t)s * vb;
            const size_t w_off = (size_t)nv * vb;
            {
                const uint32_t dims[8][2] = {{nt, 1u}, {mvd[0], mvd[1]},
                                             {gp.chunk_tgs, nv}, {nv, 1u},
                                             {nt, 1u}, {rv, 1u},
                                             {rv, 1u}, {1u, 1u}};
                enc_gate(enc, c, st_b, args, GATE_STEP, 0u, dims, 8u);
                const uint32_t join[1][2] = {{nt, 1u}};
                if (ns > 1u) enc_gate(enc, c, st_b, args, GATE_STEP, 16u, join, 1u);
            }
            bem_wsrc w = vw;
            w.sig = V;
            w.sig_off = vs_off;
            w.mu = V;
            w.mu_off = vs_off;
            const float alpha[2] = {p->alpha[0], p->alpha[1]};
            enc_weights(enc, c, sc, n, helm, p->beta, p->gamma, w, 0);
            if (dense) {
                enc_dense_mv(enc, c, sc, V, w_off, &op, 1u);
            } else {
                enc_matvec_k(enc, c, sc, pan_b, pan_off, V, w_off, n, 0u, n, helm,
                             p->wavenumber, alpha, ns, 1, 16u);
            }
            gp.nv = nv;
            gp.col = s;
            for (uint32_t pass = 0u; pass < 2u; pass++) {
                gp.pass = pass;
                [enc setComputePipelineState:c->pso[PSO_GM_DOTS]];
                [enc setBuffer:V offset:0u atIndex:0];
                [enc setBuffer:V offset:w_off atIndex:1];
                [enc setBuffer:DOTP offset:0u atIndex:2];
                [enc setBytes:&gp length:sizeof gp atIndex:3];
                enc_indirect(enc, args, 2u, BEM_TG);
                [enc setComputePipelineState:c->pso[PSO_GM_DRED]];
                [enc setBuffer:DOTP offset:0u atIndex:0];
                [enc setBuffer:st_b offset:0u atIndex:1];
                [enc setBytes:&gp length:sizeof gp atIndex:2];
                enc_indirect(enc, args, 3u, k_pso_tg[PSO_GM_DRED]);
                [enc setComputePipelineState:c->pso[PSO_GM_AXPY]];
                [enc setBuffer:V offset:0u atIndex:0];
                [enc setBuffer:V offset:w_off atIndex:1];
                [enc setBuffer:st_b offset:0u atIndex:2];
                [enc setBytes:&gp length:sizeof gp atIndex:3];
                enc_indirect(enc, args, 4u, BEM_TG);
            }
            enc_norm(enc, c, sc, V, w_off, n, helm, 2u, nil, 0u, 0, 5);
            enc_ctrl(enc, c, sc, gp, GM_STEP);
            {
                const uint32_t dims[1][2] = {{vt, 1u}};
                enc_gate(enc, c, st_b, args, GATE_STEP, 8u, dims, 1u);
            }
            gp.slot = 2u;
            enc_gm_vec(enc, c, sc, PSO_GM_SCALE, gp, V, w_off, V, w_off, nil, 0u,
                       1, 8u);
        }
        enc_ctrl(enc, c, sc, gp, GM_FIN_Y);
        {
            const uint32_t dims[7][2] = {{nt, 1u}, {nt, 1u}, {mvd[0], mvd[1]}, {vt, 1u},
                                         {rv, 1u}, {rv, 1u}, {1u, 1u}};
            enc_gate(enc, c, st_b, args, GATE_CYCLE, 9u, dims, 7u);
            const uint32_t join[1][2] = {{nt, 1u}};
            if (ns > 1u) enc_gate(enc, c, st_b, args, GATE_CYCLE, 17u, join, 1u);
        }
        enc_gm_vec(enc, c, sc, PSO_GM_FIN_X, gp, V, 0u, MINV, 0u, XS, 0u, 1, 9u);
        bem_wsrc xw = {XS, 0u, XS, 0u, 0, 0, 1};
        enc_weights(enc, c, sc, n, helm, p->beta, p->gamma, xw, 10);
        {
            const float alpha[2] = {p->alpha[0], p->alpha[1]};
            if (dense) {
                enc_dense_mv(enc, c, sc, TMP, 0u, &op, 11u);
            } else {
                enc_matvec_k(enc, c, sc, pan_b, pan_off, TMP, 0u, n, 0u, n, helm,
                             p->wavenumber, alpha, ns, 11, 17u);
            }
        }
        enc_gm_vec(enc, c, sc, PSO_GM_RESID, gp, BN, 0u, TMP, 0u, R, 0u, 0, 12u);
        enc_norm(enc, c, sc, R, 0u, n, helm, 1u, nil, 0u, 0, 13);
        enc_ctrl(enc, c, sc, gp, GM_RES);
    }
    enc_ctrl(enc, c, sc, gp, GM_FINAL);
    {
        const uint32_t dims[1][2] = {{vt, 1u}};
        enc_gate(enc, c, st_b, args, GATE_OK, 0u, dims, 1u);
    }
    enc_gm_vec(enc, c, sc, PSO_GM_FINAL_X, gp, XS, 0u, x_b, x_off, nil, 0u, 1, 0u);
    if (want_stats || sum_b != nil) {
        enc_norm(enc, c, sc, x_b, x_off, n, helm, 0u, sum_b, sum_off, 1, -1);
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Encoders
// ---------------------------------------------------------------------------

static const size_t k_sum_bytes = BM_BEM_SUMMARY_FLOATS * sizeof(float);

bm_status bm_gpu_bem_assemble_f32_encode(
    bm_gpu_bem *ctx, void *cb_v, void *pan_v, size_t pan_off, void *s_v,
    size_t s_off, void *d_v, size_t d_off, void *sum_v, size_t sum_off,
    const bm_bem_assemble_params *params)
{
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_bem_assemble_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        id<MTLBuffer> pan_b = (__bridge id<MTLBuffer>)pan_v;
        id<MTLBuffer> s_b = (__bridge id<MTLBuffer>)s_v;
        id<MTLBuffer> d_b = (__bridge id<MTLBuffer>)d_v;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        if (s_b == nil && d_b == nil) return BM_ERR_ARG;
        const size_t n = params->n_panels;
        const size_t pb = n * 36u;
        const size_t ob = n * n * 4u * elem_floats(params->kernel);
        if (!check_range4(pan_b, pan_off, pb) ||
            (s_b != nil && !check_range4(s_b, s_off, ob)) ||
            (d_b != nil && !check_range4(d_b, d_off, ob)) ||
            (sum_b != nil && !check_range4(sum_b, sum_off, k_sum_bytes))) {
            return BM_ERR_ARG;
        }
        bem_mtl_range outs[3] = {{s_b, s_off, s_b != nil ? ob : 0u},
                                 {d_b, d_off, d_b != nil ? ob : 0u},
                                 {sum_b, sum_off, sum_b != nil ? k_sum_bytes : 0u}};
        bem_mtl_range ins[1] = {{pan_b, pan_off, pb}};
        if (check_mtl_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;
        BmBemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = enc_assemble_impl(ctx, cb, sc, pan_b, pan_off, s_b, s_off, d_b,
                               d_off, sum_b, sum_off, params, 0u,
                               params->n_panels, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_bem_matvec_f32_encode(bm_gpu_bem *ctx, void *cb_v,
                                       void *pan_v, size_t pan_off, void *x_v,
                                       size_t x_off, void *y_v, size_t y_off,
                                       void *sum_v, size_t sum_off,
                                       const bm_bem_matvec_params *params)
{
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_bem_matvec_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        id<MTLBuffer> pan_b = (__bridge id<MTLBuffer>)pan_v;
        id<MTLBuffer> x_b = (__bridge id<MTLBuffer>)x_v;
        id<MTLBuffer> y_b = (__bridge id<MTLBuffer>)y_v;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        const size_t n = params->n_panels;
        const size_t pb = n * 36u, vb = n * 4u * elem_floats(params->kernel);
        if (!check_range4(pan_b, pan_off, pb) || !check_range4(x_b, x_off, vb) ||
            !check_range4(y_b, y_off, vb) ||
            (sum_b != nil && !check_range4(sum_b, sum_off, k_sum_bytes))) {
            return BM_ERR_ARG;
        }
        bem_mtl_range outs[2] = {{y_b, y_off, vb},
                                 {sum_b, sum_off, sum_b != nil ? k_sum_bytes : 0u}};
        bem_mtl_range ins[2] = {{pan_b, pan_off, pb}, {x_b, x_off, vb}};
        if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;
        BmBemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = enc_matvec_impl(ctx, cb, sc, pan_b, pan_off, x_b, x_off, y_b, y_off,
                             sum_b, sum_off, params, 0u, params->n_panels, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_bem_fmm_f32_encode(bm_gpu_bem *ctx, void *cb_v, void *pan_v,
                                    size_t pan_off, void *x_v, size_t x_off,
                                    void *y_v, size_t y_off, void *sum_v,
                                    size_t sum_off,
                                    const bm_bem_fmm_params *params)
{
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_bem_fmm_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        id<MTLBuffer> pan_b = (__bridge id<MTLBuffer>)pan_v;
        id<MTLBuffer> x_b = (__bridge id<MTLBuffer>)x_v;
        id<MTLBuffer> y_b = (__bridge id<MTLBuffer>)y_v;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        const size_t n = params->n_panels;
        const size_t pb = n * 36u, vb = n * 4u * elem_floats(params->kernel);
        if (!check_range4(pan_b, pan_off, pb) || !check_range4(x_b, x_off, vb) ||
            !check_range4(y_b, y_off, vb) ||
            (sum_b != nil && !check_range4(sum_b, sum_off, k_sum_bytes))) {
            return BM_ERR_ARG;
        }
        bem_mtl_range outs[2] = {{y_b, y_off, vb},
                                 {sum_b, sum_off, sum_b != nil ? k_sum_bytes : 0u}};
        bem_mtl_range ins[2] = {{pan_b, pan_off, pb}, {x_b, x_off, vb}};
        if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;
        BmBemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = enc_fmm_impl(ctx, cb, sc, pan_b, pan_off, x_b, x_off, y_b, y_off,
                          sum_b, sum_off, params, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_bem_solve_f32_encode(bm_gpu_bem *ctx, void *cb_v, void *pan_v,
                                      size_t pan_off, void *b_v, size_t b_off,
                                      void *x_v, size_t x_off, void *sum_v,
                                      size_t sum_off,
                                      const bm_bem_solve_params *params)
{
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_bem_solve_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        id<MTLBuffer> pan_b = (__bridge id<MTLBuffer>)pan_v;
        id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)b_v;
        id<MTLBuffer> x_b = (__bridge id<MTLBuffer>)x_v;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        const size_t n = params->n_panels;
        const size_t pb = n * 36u, vb = n * 4u * elem_floats(params->kernel);
        if (!check_range4(pan_b, pan_off, pb) || !check_range4(b_b, b_off, vb) ||
            !check_range4(x_b, x_off, vb) ||
            (sum_b != nil && !check_range4(sum_b, sum_off, k_sum_bytes))) {
            return BM_ERR_ARG;
        }
        bem_mtl_range outs[2] = {{x_b, x_off, vb},
                                 {sum_b, sum_off, sum_b != nil ? k_sum_bytes : 0u}};
        bem_mtl_range ins[2] = {{pan_b, pan_off, pb}, {b_b, b_off, vb}};
        if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;
        BmBemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = enc_solve_impl(ctx, cb, sc, pan_b, pan_off, b_b, b_off, x_b, x_off,
                            sum_b, sum_off, params, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_bem_eval_field_f32_encode(
    bm_gpu_bem *ctx, void *cb_v, void *pan_v, size_t pan_off, void *sig_v,
    size_t sig_off, void *mu_v, size_t mu_off, void *tgt_v, size_t tgt_off,
    void *val_v, size_t val_off, void *fld_v, size_t fld_off, void *sum_v,
    size_t sum_off, const bm_bem_eval_params *params)
{
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_bem_eval_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        id<MTLBuffer> pan_b = (__bridge id<MTLBuffer>)pan_v;
        id<MTLBuffer> sig_b = (__bridge id<MTLBuffer>)sig_v;
        id<MTLBuffer> mu_b = (__bridge id<MTLBuffer>)mu_v;
        id<MTLBuffer> tgt_b = (__bridge id<MTLBuffer>)tgt_v;
        id<MTLBuffer> val_b = (__bridge id<MTLBuffer>)val_v;
        id<MTLBuffer> fld_b = (__bridge id<MTLBuffer>)fld_v;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        const int want_s = params->beta[0] != 0.0f || params->beta[1] != 0.0f;
        const int want_d = params->gamma[0] != 0.0f || params->gamma[1] != 0.0f;
        const int field = (params->flags & BM_BEM_FLAG_FIELD) != 0u;
        if ((want_s && sig_b == nil) || (want_d && mu_b == nil)) return BM_ERR_ARG;
        if (field != (fld_b != nil)) return BM_ERR_ARG;
        const size_t n = params->n_panels, m = params->n_targets;
        const size_t e4 = 4u * elem_floats(params->kernel);
        const size_t pb = n * 36u, db = n * e4, tb = m * 12u, vb = m * e4;
        if (!check_range4(pan_b, pan_off, pb) || !check_range4(tgt_b, tgt_off, tb) ||
            !check_range4(val_b, val_off, vb) ||
            (want_s && !check_range4(sig_b, sig_off, db)) ||
            (want_d && !check_range4(mu_b, mu_off, db)) ||
            (field && !check_range4(fld_b, fld_off, tb)) ||
            (sum_b != nil && !check_range4(sum_b, sum_off, k_sum_bytes))) {
            return BM_ERR_ARG;
        }
        bem_mtl_range outs[3] = {{val_b, val_off, vb},
                                 {fld_b, fld_off, field ? tb : 0u},
                                 {sum_b, sum_off, sum_b != nil ? k_sum_bytes : 0u}};
        bem_mtl_range ins[4] = {{pan_b, pan_off, pb},
                                {sig_b, sig_off, want_s ? db : 0u},
                                {mu_b, mu_off, want_d ? db : 0u},
                                {tgt_b, tgt_off, tb}};
        if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;
        BmBemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = enc_eval_impl(ctx, cb, sc, pan_b, pan_off, sig_b, sig_off, mu_b,
                           mu_off, tgt_b, tgt_off, val_b, val_off, fld_b, fld_off,
                           sum_b, sum_off, params, 0u, params->n_targets, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Synchronous Operations (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

static void host_stats(const float *v, size_t count, int cpx, double *sumsq,
                       double *peak)
{
    double s = 0.0, pk = 0.0;
    for (size_t i = 0u; i < count; i++) {
        double m2 = (double)v[cpx ? 2u * i : i] * (double)v[cpx ? 2u * i : i];
        if (cpx) m2 += (double)v[2u * i + 1u] * (double)v[2u * i + 1u];
        s += m2;
        if (m2 > pk) pk = m2;
    }
    *sumsq = s;
    *peak = sqrt(pk);
}

static void info_host_output(bm_bem_info *info, const float *v, size_t count,
                             int cpx)
{
    double s = 0.0, pk = 0.0;
    host_stats(v, count, cpx, &s, &pk);
    info->output_norm = count > 0u ? sqrt(s / (double)count) : 0.0;
    info->output_peak = pk;
}

static void info_gpu_output(bm_bem_info *info, const gpu_bem_state *s,
                            uint64_t count)
{
    const double sc = (double)s->nrm_scale[0];
    const double q = (double)s->nrm_hi[0] + (double)s->nrm_lo[0];
    info->output_norm = count > 0u ? sc * sqrt(q / (double)count) : 0.0;
    info->output_peak = sc * (double)s->peak;
}

static bm_status info_finite(const bm_bem_info *info, bm_status st)
{
    if (info == NULL || st != BM_OK) return st;
    if (!isfinite(info->output_norm) || !isfinite(info->output_peak) ||
        !isfinite(info->final_rel_res)) {
        return BM_ERR_RANGE;
    }
    return st;
}

static void read_state(const BmBemScratch *sc, gpu_bem_state *out)
{
    memcpy(out, sc->_sh[SC_SH_STATE].contents, sizeof *out);
}

// Commits cb, runs cpu_fn on the CPU slice, then waits. Returns the merged
// GPU status; *gpu_ns_out and *cpu_ns_out receive the measured times.
typedef bm_status (*bem_cpu_slice_fn)(void *arg);

static bm_status run_hetero(bm_gpu_bem *ctx, id<MTLCommandBuffer> cb,
                            int use_wait_ts, bem_cpu_slice_fn fn, void *arg,
                            bm_status *cpu_st, uint64_t *gpu_ns_out,
                            uint64_t *cpu_ns_out, uint64_t *wall_ns_out)
{
    const uint64_t sig = use_wait_ts ? 0ull : ++ctx->signal;
    if (!use_wait_ts) [cb encodeSignalEvent:ctx->event value:sig];
    const uint64_t t0 = bm_cpu_now_ns();
    [cb commit];
    const uint64_t tc0 = bm_cpu_now_ns();
    *cpu_st = fn(arg);
    *cpu_ns_out = bm_cpu_now_ns() - tc0;
    bm_status gst = BM_OK;
    *gpu_ns_out = 0ull;
    if (use_wait_ts) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            gst = BM_ERR_GPU;
        } else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
            *gpu_ns_out = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
        }
    } else {
        gst = wait_event_spin(ctx, sig);
        if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
            gst = BM_ERR_GPU;
        }
    }
    *wall_ns_out = bm_cpu_now_ns() - t0;
    return gst;
}

static void hetero_finish(bm_gpu_bem *ctx, int op, uint64_t key,
                          id<MTLCommandBuffer> cb, int use_wait_ts,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t wall_ns)
{
    const uint64_t lns =
        use_wait_ts ? measure_gpu_launch_ns(cb, wall_ns, gpu_ns, cpu_ns) : 0ull;
    hetero_record(ctx, op, key, gpu_work, cpu_work, gpu_ns, cpu_ns, lns,
                  use_wait_ts);
}

static uint64_t float_bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

// ---- assemble ----

typedef struct asm_slice {
    const float *pan;
    float *s, *d;
    const bm_bem_assemble_params *p;
    uint32_t r0, r1;
} asm_slice;

static bm_status asm_slice_fn(void *arg)
{
    asm_slice *a = (asm_slice *)arg;
    return bm_bem_cpu_assemble_rows(a->pan, a->s, a->d, a->p, a->r0, a->r1);
}

bm_status bm_gpu_bem_assemble_f32(bm_gpu_bem *ctx, void *pan_v, void *s_v,
                                  void *d_v,
                                  const bm_bem_assemble_params *params,
                                  bm_bem_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_bem_assemble_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> pan_b = (__bridge id<MTLBuffer>)pan_v;
        id<MTLBuffer> s_b = (__bridge id<MTLBuffer>)s_v;
        id<MTLBuffer> d_b = (__bridge id<MTLBuffer>)d_v;
        if (s_b == nil && d_b == nil) return BM_ERR_ARG;
        const uint32_t n = params->n_panels;
        const int helm = params->kernel == BM_BEM_HELMHOLTZ;
        const size_t pb = (size_t)n * 36u;
        const size_t ob = (size_t)n * n * 4u * elem_floats(params->kernel);
        if (!check_range4(pan_b, 0u, pb) ||
            (s_b != nil && !check_range4(s_b, 0u, ob)) ||
            (d_b != nil && !check_range4(d_b, 0u, ob))) {
            return BM_ERR_ARG;
        }
        if (s_b == pan_b || d_b == pan_b || (s_b != nil && s_b == d_b)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(pan_b) || is_private_buf(s_b) ||
                             is_private_buf(d_b);
        if (any_priv && (ctx->mode == BM_BEM_CPU || ctx->mode == BM_BEM_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)n * n;
        const bm_bem_mode eff = resolve_sync_mode(ctx->mode, any_priv, work,
                                                  65536ull, 1ull << 28);
        float *s_host = s_b != nil ? (float *)s_b.contents : NULL;
        float *d_host = d_b != nil ? (float *)d_b.contents : NULL;
        if (eff == BM_BEM_CPU) {
            return bm_cpu_bem_assemble_f32((const float *)pan_b.contents, s_host,
                                           d_host, params, info);
        }
        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_BEM_HETERO) {
            st = bm_bem_cpu_check_panels((const float *)pan_b.contents, n);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t key =
                mix_key(n, (uint64_t)params->kernel,
                        (s_b != nil ? 1u : 0u) | (d_b != nil ? 2u : 0u),
                        float_bits(params->wavenumber));
            const uint64_t step =
                cacheline_step_u64((uint64_t)n * 4ull * elem_floats(params->kernel));
            const double frac =
                hetero_choose_frac(ctx, BEM_OP_ASM, key, (double)n, 0.85);
            const uint32_t g = choose_hetero_gpu_items(n, frac, step, 1u);
            if (g == 0u) {
                hetero_record_cpu_fallback(ctx, BEM_OP_ASM, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_bem_assemble_f32((const float *)pan_b.contents,
                                               s_host, d_host, params, info);
            }
            const int cal_wait = want_hetero_cal_wait(ctx, BEM_OP_ASM, key);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = enc_assemble_impl(ctx, cb, ctx->sync_scratch, pan_b, 0u, s_b, 0u,
                                   d_b, 0u, nil, 0u, params, 0u, g, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const int use_wait_ts = (cal_wait || info != NULL) ? 1 : 0;
            asm_slice sl = {(const float *)pan_b.contents, s_host, d_host, params,
                            g, n};
            bm_status cst = BM_OK;
            uint64_t gns = 0u, cns = 0u, wns = 0u;
            bm_status gst = run_hetero(ctx, cb, use_wait_ts, asm_slice_fn, &sl,
                                       &cst, &gns, &cns, &wns);
            gpu_bem_state sc;
            read_state(ctx->sync_scratch, &sc);
            if (gst == BM_OK) gst = state_to_status(&sc);
            bm_status fst = merge_err(gst, cst);
            if (fst == BM_OK || fst == BM_ERR_RANGE) {
                hetero_finish(ctx, BEM_OP_ASM, key, cb, use_wait_ts, (double)g,
                              (double)(n - g), gns, cns, wns);
                if (info != NULL) {
                    info->gpu_items = g;
                    info->cpu_items = n - g;
                    info->mean_direct_pairs = (double)n;
                    info->gpu_ns = (double)gns;
                    info_host_output(info, s_host != NULL ? s_host : d_host,
                                     (size_t)n * n, helm);
                    fst = info_finite(info, fst);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = enc_assemble_impl(ctx, cb, ctx->sync_scratch, pan_b, 0u, s_b, 0u, d_b,
                               0u, nil, 0u, params, 0u, n, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            gpu_bem_state sc;
            read_state(ctx->sync_scratch, &sc);
            st = state_to_status(&sc);
            if (info != NULL && sc.err == 0u) {
                info->gpu_items = n;
                info->mean_direct_pairs = (double)n;
                info->gpu_ns = gns;
                info_gpu_output(info, &sc, (uint64_t)n * n);
                st = info_finite(info, st);
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---- matvec ----

typedef struct mv_slice {
    const float *pan, *x;
    float *y;
    const bm_bem_matvec_params *p;
    uint32_t r0, r1;
} mv_slice;

static bm_status mv_slice_fn(void *arg)
{
    mv_slice *a = (mv_slice *)arg;
    return bm_bem_cpu_matvec_rows(a->pan, a->x, a->y, a->p, a->r0, a->r1);
}

bm_status bm_gpu_bem_matvec_f32(bm_gpu_bem *ctx, void *pan_v, void *x_v,
                                void *y_v, const bm_bem_matvec_params *params,
                                bm_bem_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_bem_matvec_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> pan_b = (__bridge id<MTLBuffer>)pan_v;
        id<MTLBuffer> x_b = (__bridge id<MTLBuffer>)x_v;
        id<MTLBuffer> y_b = (__bridge id<MTLBuffer>)y_v;
        const uint32_t n = params->n_panels;
        const int helm = params->kernel == BM_BEM_HELMHOLTZ;
        const uint32_t e = elem_floats(params->kernel);
        const size_t pb = (size_t)n * 36u, vb = (size_t)n * 4u * e;
        if (!check_range4(pan_b, 0u, pb) || !check_range4(x_b, 0u, vb) ||
            !check_range4(y_b, 0u, vb)) {
            return BM_ERR_ARG;
        }
        if (y_b == pan_b || y_b == x_b) return BM_ERR_ARG;
        const int any_priv =
            is_private_buf(pan_b) || is_private_buf(x_b) || is_private_buf(y_b);
        if (any_priv && (ctx->mode == BM_BEM_CPU || ctx->mode == BM_BEM_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)n * n;
        const bm_bem_mode eff = resolve_sync_mode(ctx->mode, any_priv, work,
                                                  65536ull, 1ull << 28);
        if (eff == BM_BEM_CPU) {
            return bm_cpu_bem_matvec_f32((const float *)pan_b.contents,
                                         (const float *)x_b.contents,
                                         (float *)y_b.contents, params, info);
        }
        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_BEM_HETERO) {
            const float *pan_h = (const float *)pan_b.contents;
            const float *x_h = (const float *)x_b.contents;
            float *y_h = (float *)y_b.contents;
            st = merge_err(bm_bem_cpu_check_panels(pan_h, n),
                           bm_bem_cpu_check_values(x_h, (size_t)n * e));
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t key = mix_key(n, (uint64_t)params->kernel,
                                         float_bits(params->wavenumber),
                                         float_bits(params->far_ratio));
            const uint64_t step = cacheline_step_u64(4ull * e);
            const double frac =
                hetero_choose_frac(ctx, BEM_OP_MV, key, (double)n, 0.9);
            const uint32_t g = choose_hetero_gpu_items(n, frac, step, 1u);
            if (g == 0u) {
                hetero_record_cpu_fallback(ctx, BEM_OP_MV, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_bem_matvec_f32(pan_h, x_h, y_h, params, info);
            }
            const int cal_wait = want_hetero_cal_wait(ctx, BEM_OP_MV, key);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = enc_matvec_impl(ctx, cb, ctx->sync_scratch, pan_b, 0u, x_b, 0u,
                                 y_b, 0u, nil, 0u, params, 0u, g, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const int use_wait_ts = (cal_wait || info != NULL) ? 1 : 0;
            mv_slice sl = {pan_h, x_h, y_h, params, g, n};
            bm_status cst = BM_OK;
            uint64_t gns = 0u, cns = 0u, wns = 0u;
            bm_status gst = run_hetero(ctx, cb, use_wait_ts, mv_slice_fn, &sl,
                                       &cst, &gns, &cns, &wns);
            gpu_bem_state sc;
            read_state(ctx->sync_scratch, &sc);
            if (gst == BM_OK) gst = state_to_status(&sc);
            bm_status fst = merge_err(gst, cst);
            if (fst == BM_OK || fst == BM_ERR_RANGE) {
                hetero_finish(ctx, BEM_OP_MV, key, cb, use_wait_ts, (double)g,
                              (double)(n - g), gns, cns, wns);
                if (info != NULL) {
                    info->gpu_items = g;
                    info->cpu_items = n - g;
                    info->mean_direct_pairs = (double)n;
                    info->gpu_ns = (double)gns;
                    info_host_output(info, y_h, n, helm);
                    fst = info_finite(info, fst);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = enc_matvec_impl(ctx, cb, ctx->sync_scratch, pan_b, 0u, x_b, 0u, y_b,
                             0u, nil, 0u, params, 0u, n, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            gpu_bem_state sc;
            read_state(ctx->sync_scratch, &sc);
            st = state_to_status(&sc);
            if (info != NULL && sc.err == 0u) {
                info->gpu_items = n;
                info->mean_direct_pairs = (double)n;
                info->gpu_ns = gns;
                info_gpu_output(info, &sc, n);
                st = info_finite(info, st);
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---- treecode ----

typedef struct fmm_slice {
    bm_bem_cpu_fmm_state *s;
    float *ys;
    uint32_t g0, g1;
    uint64_t pairs, exps;
} fmm_slice;

static bm_status fmm_slice_fn(void *arg)
{
    fmm_slice *a = (fmm_slice *)arg;
    return bm_bem_cpu_fmm_groups(a->s, a->ys, a->g0, a->g1, &a->pairs, &a->exps);
}

static void fmm_gpu_counts(const BmBemScratch *sc, uint32_t g0, uint32_t g1,
                           uint64_t *pairs, uint64_t *exps)
{
    const uint32_t *c = (const uint32_t *)sc->_sh[SC_SH_CNTS].contents;
    uint64_t p = 0u, e = 0u;
    for (uint32_t b = g0; b < g1; b++) {
        p += c[2u * b];
        e += c[2u * b + 1u];
    }
    *pairs = p;
    *exps = e;
}

bm_status bm_gpu_bem_fmm_f32(bm_gpu_bem *ctx, void *pan_v, void *x_v, void *y_v,
                             const bm_bem_fmm_params *params, bm_bem_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_bem_fmm_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> pan_b = (__bridge id<MTLBuffer>)pan_v;
        id<MTLBuffer> x_b = (__bridge id<MTLBuffer>)x_v;
        id<MTLBuffer> y_b = (__bridge id<MTLBuffer>)y_v;
        const uint32_t n = params->n_panels;
        const int helm = params->kernel == BM_BEM_HELMHOLTZ;
        const uint32_t e = elem_floats(params->kernel);
        const size_t pb = (size_t)n * 36u, vb = (size_t)n * 4u * e;
        if (!check_range4(pan_b, 0u, pb) || !check_range4(x_b, 0u, vb) ||
            !check_range4(y_b, 0u, vb)) {
            return BM_ERR_ARG;
        }
        if (y_b == pan_b || y_b == x_b) return BM_ERR_ARG;
        const int any_priv =
            is_private_buf(pan_b) || is_private_buf(x_b) || is_private_buf(y_b);
        if (any_priv && (ctx->mode == BM_BEM_CPU || ctx->mode == BM_BEM_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_bem_mode eff =
            resolve_sync_mode(ctx->mode, any_priv, n, 4096ull, 1ull << 22);
        if (eff == BM_BEM_CPU) {
            return bm_cpu_bem_fmm_f32((const float *)pan_b.contents,
                                      (const float *)x_b.contents,
                                      (float *)y_b.contents, params, info);
        }
        const bem_fmm_shape shp = fmm_shape(params);
        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_BEM_HETERO) {
            const float *pan_h = (const float *)pan_b.contents;
            const float *x_h = (const float *)x_b.contents;
            float *y_h = (float *)y_b.contents;
            st = merge_err(bm_bem_cpu_check_panels(pan_h, n),
                           bm_bem_cpu_check_values(x_h, (size_t)n * e));
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            BmBemScratch *sc = ctx->sync_scratch;
            const size_t slots2 = 2u * (size_t)shp.P;
            if (!ensure_sh(sc, ctx->dev, SC_SH_PERM, (size_t)n * 4u) ||
                !ensure_sh(sc, ctx->dev, SC_SH_NODES, slots2 * sizeof(gpu_bem_node)) ||
                !ensure_sh(sc, ctx->dev, SC_SH_MOM, slots2 * BEM_NM * 4u * e) ||
                !ensure_sh(sc, ctx->dev, SC_SH_YS, vb) ||
                !ensure_sh(sc, ctx->dev, SC_SH_CNTS, (size_t)shp.nl * 8u)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            float *ys = (float *)sc->_sh[SC_SH_YS].contents;
            bm_bem_cpu_fmm_state *fs = NULL;
            st = bm_bem_cpu_fmm_begin(pan_h, x_h, params,
                                      (uint32_t *)sc->_sh[SC_SH_PERM].contents,
                                      sc->_sh[SC_SH_NODES].contents,
                                      (float *)sc->_sh[SC_SH_MOM].contents, &fs);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t key =
                mix_key(n, ((uint64_t)params->kernel << 8) | shp.leaf,
                        float_bits(params->wavenumber),
                        float_bits(params->theta) ^ (float_bits(params->far_ratio) << 32));
            const uint64_t step = cacheline_step_u64((uint64_t)shp.leaf * 4ull * e);
            const double frac =
                hetero_choose_frac(ctx, BEM_OP_FMM, key, (double)shp.nl, 0.85);
            const uint32_t g = choose_hetero_gpu_items(shp.nl, frac, step, 1u);
            fmm_slice sl = {fs, ys, g, shp.nl, 0u, 0u};
            uint64_t gp = 0u, ge = 0u, gns = 0u, cns = 0u, wns = 0u;
            bm_status fst = BM_OK;
            if (g == 0u) {
                hetero_record_cpu_fallback(ctx, BEM_OP_FMM, key);
                fst = fmm_slice_fn(&sl);
            } else {
                const int cal_wait = want_hetero_cal_wait(ctx, BEM_OP_FMM, key);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    bm_bem_cpu_fmm_end(fs, NULL, NULL);
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = enc_fmm_groups_impl(ctx, cb, sc, pan_b, x_b, params, g);
                if (st != BM_OK) {
                    bm_bem_cpu_fmm_end(fs, NULL, NULL);
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int use_wait_ts = (cal_wait || info != NULL) ? 1 : 0;
                bm_status cst = BM_OK;
                bm_status gst = run_hetero(ctx, cb, use_wait_ts, fmm_slice_fn, &sl,
                                           &cst, &gns, &cns, &wns);
                gpu_bem_state stc;
                read_state(sc, &stc);
                if (gst == BM_OK) gst = state_to_status(&stc);
                fst = merge_err(gst, cst);
                if (fst == BM_OK) {
                    hetero_finish(ctx, BEM_OP_FMM, key, cb, use_wait_ts, (double)g,
                                  (double)(shp.nl - g), gns, cns, wns);
                    fmm_gpu_counts(sc, 0u, g, &gp, &ge);
                }
            }
            if (fst == BM_OK) {
                fst = bm_bem_cpu_fmm_end(fs, ys, y_h);
            } else {
                bm_bem_cpu_fmm_end(fs, NULL, NULL);
            }
            if (info != NULL && (fst == BM_OK || fst == BM_ERR_RANGE)) {
                info->gpu_items = g;
                info->cpu_items = shp.nl - g;
                info->tree_leaves = shp.nl;
                info->tree_levels = shp.levels;
                info->mean_direct_pairs = (double)(gp + sl.pairs) / (double)n;
                info->mean_expansions = (double)(ge + sl.exps) / (double)n;
                info->gpu_ns = (double)gns;
                info_host_output(info, y_h, n, helm);
                fst = info_finite(info, fst);
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = enc_fmm_impl(ctx, cb, ctx->sync_scratch, pan_b, 0u, x_b, 0u, y_b, 0u,
                          nil, 0u, params, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            gpu_bem_state sc;
            read_state(ctx->sync_scratch, &sc);
            st = state_to_status(&sc);
            if (info != NULL && sc.err == 0u) {
                uint64_t gp = 0u, ge = 0u;
                fmm_gpu_counts(ctx->sync_scratch, 0u, shp.nl, &gp, &ge);
                info->gpu_items = shp.nl;
                info->tree_leaves = shp.nl;
                info->tree_levels = shp.levels;
                info->mean_direct_pairs = (double)gp / (double)n;
                info->mean_expansions = (double)ge / (double)n;
                info->gpu_ns = gns;
                info_gpu_output(info, &sc, n);
                st = info_finite(info, st);
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---- solve (GPU; HETERO runs on the GPU) ----

bm_status bm_gpu_bem_solve_f32(bm_gpu_bem *ctx, void *pan_v, void *b_v,
                               void *x_v, const bm_bem_solve_params *params,
                               bm_bem_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_bem_solve_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> pan_b = (__bridge id<MTLBuffer>)pan_v;
        id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)b_v;
        id<MTLBuffer> x_b = (__bridge id<MTLBuffer>)x_v;
        const uint32_t n = params->n_panels;
        const size_t pb = (size_t)n * 36u;
        const size_t vb = (size_t)n * 4u * elem_floats(params->kernel);
        if (!check_range4(pan_b, 0u, pb) || !check_range4(b_b, 0u, vb) ||
            !check_range4(x_b, 0u, vb)) {
            return BM_ERR_ARG;
        }
        if (x_b == pan_b || x_b == b_b) return BM_ERR_ARG;
        const int any_priv =
            is_private_buf(pan_b) || is_private_buf(b_b) || is_private_buf(x_b);
        if (any_priv && (ctx->mode == BM_BEM_CPU || ctx->mode == BM_BEM_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_bem_mode eff = resolve_sync_mode(ctx->mode, any_priv,
                                                  (uint64_t)n * n, 65536ull,
                                                  UINT64_MAX);
        if (eff == BM_BEM_CPU) {
            return bm_cpu_bem_solve_f32((const float *)pan_b.contents,
                                        (const float *)b_b.contents,
                                        (float *)x_b.contents, params, info);
        }
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = enc_solve_impl(ctx, cb, ctx->sync_scratch, pan_b, 0u, b_b, 0u, x_b,
                            0u, nil, 0u, params, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            gpu_bem_state sc;
            read_state(ctx->sync_scratch, &sc);
            st = state_to_status(&sc);
            if (info != NULL && sc.err == 0u) {
                info->gpu_items = n;
                info->iters_used = sc.iters;
                info->restarts = sc.restarts;
                info->converged = sc.converged;
                info->final_rel_res = (double)sc.rnorm;
                info->mean_direct_pairs = (double)n;
                info->gpu_ns = gns;
                info_gpu_output(info, &sc, n);
                st = info_finite(info, st);
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---- evaluation ----

typedef struct ev_slice {
    const float *pan, *sig, *mu, *tgt;
    float *val, *fld;
    const bm_bem_eval_params *p;
    uint32_t t0, t1;
} ev_slice;

static bm_status ev_slice_fn(void *arg)
{
    ev_slice *a = (ev_slice *)arg;
    return bm_bem_cpu_eval_rows(a->pan, a->sig, a->mu, a->tgt, a->val, a->fld,
                                a->p, a->t0, a->t1);
}

bm_status bm_gpu_bem_eval_field_f32(bm_gpu_bem *ctx, void *pan_v, void *sig_v,
                                    void *mu_v, void *tgt_v, void *val_v,
                                    void *fld_v,
                                    const bm_bem_eval_params *params,
                                    bm_bem_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_bem_eval_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> pan_b = (__bridge id<MTLBuffer>)pan_v;
        id<MTLBuffer> sig_b = (__bridge id<MTLBuffer>)sig_v;
        id<MTLBuffer> mu_b = (__bridge id<MTLBuffer>)mu_v;
        id<MTLBuffer> tgt_b = (__bridge id<MTLBuffer>)tgt_v;
        id<MTLBuffer> val_b = (__bridge id<MTLBuffer>)val_v;
        id<MTLBuffer> fld_b = (__bridge id<MTLBuffer>)fld_v;
        const int want_s = params->beta[0] != 0.0f || params->beta[1] != 0.0f;
        const int want_d = params->gamma[0] != 0.0f || params->gamma[1] != 0.0f;
        const int field = (params->flags & BM_BEM_FLAG_FIELD) != 0u;
        const int far = (params->flags & BM_BEM_FLAG_FAR_FIELD) != 0u;
        if ((want_s && sig_b == nil) || (want_d && mu_b == nil)) return BM_ERR_ARG;
        if (field != (fld_b != nil)) return BM_ERR_ARG;
        if (!want_s) sig_b = nil;
        if (!want_d) mu_b = nil;
        const uint32_t n = params->n_panels, m = params->n_targets;
        const int helm = params->kernel == BM_BEM_HELMHOLTZ;
        const uint32_t e = elem_floats(params->kernel);
        const size_t pb = (size_t)n * 36u, db = (size_t)n * 4u * e;
        const size_t tb = (size_t)m * 12u, vb = (size_t)m * 4u * e;
        if (!check_range4(pan_b, 0u, pb) || !check_range4(tgt_b, 0u, tb) ||
            !check_range4(val_b, 0u, vb) ||
            (sig_b != nil && !check_range4(sig_b, 0u, db)) ||
            (mu_b != nil && !check_range4(mu_b, 0u, db)) ||
            (fld_b != nil && !check_range4(fld_b, 0u, tb))) {
            return BM_ERR_ARG;
        }
        if (val_b == pan_b || val_b == tgt_b || val_b == sig_b || val_b == mu_b ||
            (fld_b != nil && (fld_b == val_b || fld_b == pan_b || fld_b == tgt_b ||
                              fld_b == sig_b || fld_b == mu_b))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(pan_b) || is_private_buf(sig_b) ||
                             is_private_buf(mu_b) || is_private_buf(tgt_b) ||
                             is_private_buf(val_b) || is_private_buf(fld_b);
        if (any_priv && (ctx->mode == BM_BEM_CPU || ctx->mode == BM_BEM_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)n * m;
        const bm_bem_mode eff = resolve_sync_mode(ctx->mode, any_priv, work,
                                                  65536ull, 1ull << 28);
        const float *pan_h = (const float *)pan_b.contents;
        const float *sig_h = sig_b != nil ? (const float *)sig_b.contents : NULL;
        const float *mu_h = mu_b != nil ? (const float *)mu_b.contents : NULL;
        const float *tgt_h = (const float *)tgt_b.contents;
        float *val_h = (float *)val_b.contents;
        float *fld_h = fld_b != nil ? (float *)fld_b.contents : NULL;
        if (eff == BM_BEM_CPU) {
            return bm_cpu_bem_eval_field_f32(pan_h, sig_h, mu_h, tgt_h, val_h,
                                             fld_h, params, info);
        }
        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_BEM_HETERO) {
            st = bm_bem_cpu_check_panels(pan_h, n);
            if (sig_h != NULL) {
                st = merge_err(st, bm_bem_cpu_check_values(sig_h, (size_t)n * e));
            }
            if (mu_h != NULL) {
                st = merge_err(st, bm_bem_cpu_check_values(mu_h, (size_t)n * e));
            }
            st = merge_err(st, bm_bem_cpu_check_targets(tgt_h, m, far));
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t key = mix_key(((uint64_t)n << 32) | m,
                                         ((uint64_t)params->kernel << 8) | params->flags,
                                         float_bits(params->wavenumber),
                                         (want_s ? 1u : 0u) | (want_d ? 2u : 0u));
            uint64_t step = cacheline_step_u64(4ull * e);
            if (field) step = lcm_u64(step, cacheline_step_u64(12ull));
            const double frac =
                hetero_choose_frac(ctx, BEM_OP_EVAL, key, (double)m, 0.9);
            const uint32_t g = choose_hetero_gpu_items(m, frac, step, 1u);
            if (g == 0u) {
                hetero_record_cpu_fallback(ctx, BEM_OP_EVAL, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_bem_eval_field_f32(pan_h, sig_h, mu_h, tgt_h, val_h,
                                                 fld_h, params, info);
            }
            const int cal_wait = want_hetero_cal_wait(ctx, BEM_OP_EVAL, key);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = enc_eval_impl(ctx, cb, ctx->sync_scratch, pan_b, 0u, sig_b, 0u,
                               mu_b, 0u, tgt_b, 0u, val_b, 0u, fld_b, 0u, nil, 0u,
                               params, 0u, g, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const int use_wait_ts = (cal_wait || info != NULL) ? 1 : 0;
            ev_slice sl = {pan_h, sig_h, mu_h, tgt_h, val_h, fld_h, params, g, m};
            bm_status cst = BM_OK;
            uint64_t gns = 0u, cns = 0u, wns = 0u;
            bm_status gst = run_hetero(ctx, cb, use_wait_ts, ev_slice_fn, &sl,
                                       &cst, &gns, &cns, &wns);
            gpu_bem_state sc;
            read_state(ctx->sync_scratch, &sc);
            if (gst == BM_OK) gst = state_to_status(&sc);
            bm_status fst = merge_err(gst, cst);
            if (fst == BM_OK || fst == BM_ERR_RANGE) {
                hetero_finish(ctx, BEM_OP_EVAL, key, cb, use_wait_ts, (double)g,
                              (double)(m - g), gns, cns, wns);
                if (info != NULL) {
                    info->gpu_items = g;
                    info->cpu_items = m - g;
                    info->mean_direct_pairs = (double)n;
                    info->gpu_ns = (double)gns;
                    info_host_output(info, val_h, m, helm);
                    fst = info_finite(info, fst);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = enc_eval_impl(ctx, cb, ctx->sync_scratch, pan_b, 0u, sig_b, 0u, mu_b,
                           0u, tgt_b, 0u, val_b, 0u, fld_b, 0u, nil, 0u, params,
                           0u, m, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            gpu_bem_state sc;
            read_state(ctx->sync_scratch, &sc);
            st = state_to_status(&sc);
            if (info != NULL && sc.err == 0u) {
                info->gpu_items = m;
                info->mean_direct_pairs = (double)n;
                info->gpu_ns = gns;
                info_gpu_output(info, &sc, m);
                st = info_finite(info, st);
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
