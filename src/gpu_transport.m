// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/timing.h>
#include <baremetal/transport.h>

// Hidden CPU workers from src/cpu_transport.c for BM_TRANSPORT_HETERO.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_transport_ray_range(const float *rays, const float *sig, float *out,
                           const bm_transport_ray_params *p, uint32_t r0,
                           uint32_t r1, int check_grid, double *sums);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_transport_mc_range(uint32_t n, const float *med, float *acc,
                          const bm_transport_mc_params *p, uint32_t i0,
                          uint32_t i1, int check_medium, double *t,
                          uint32_t *truncated);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_transport_sn_range(const float *sigt, const float *sigs, const float *q,
                          const float *phi_old, float *psi,
                          const bm_transport_sn_params *p, uint32_t a0,
                          uint32_t a1, float *acc, double *leak);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_transport_sn_check(const float *sigt, const float *sigs, const float *q,
                          const float *phi, const bm_transport_sn_params *p);
__attribute__((visibility("hidden"))) void
bm_cpu_transport_sn_balance(const float *sigt, const float *sigs,
                            const float *q, const float *phi,
                            const float *prev, const bm_transport_sn_params *p,
                            double *out);

#define TR_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define TR_HETERO_SPLIT_CALLS 4u
#define TR_HETERO_GPU_CALLS 8u
#define TR_HETERO_CPU_CALLS 4u
#define TR_HETERO_WINDOW_CALLS 64u
#define TR_HETERO_RECENT 4u
#define TR_HETERO_RATE_WEIGHT 0.5
#define TR_HETERO_SNAP_RATIO 1.15
#define TR_HETERO_OH_CAP_NS 80000ull
#define TR_HETERO_HYSTERESIS 0.02
#define TR_HETERO_PLAN_MARGIN 0.97
#define TR_HETERO_CPU_PROBE 1.25
#define TR_HETERO_CPU_GUESS 8.0
#define TR_HETERO_CPU_AGE 0.95
#define TR_HETERO_MIN_FRAC 0.05
#define TR_HETERO_MAX_FRAC 0.97
#define TR_AUTO_GPU_MIN_WORK (1u << 15)
#define TR_EW_TG 256u
#define TR_RED_TG 256u
#define TR_BIG_TG 1024u
#define TR_GRID_CAP (1u << 20)
#define TR_PART_ALIGN 32u
#define TR_ACC_WORDS 32u
#define TR_SUM_BYTES ((size_t)BM_TRANSPORT_SUMMARY_WORDS * sizeof(uint32_t))
#define TR_POOL_KEEP 8u
#define TR_TAG_COMB 0x434f4d31u
#define TR_KEFF_STATE_BYTES (16u * 4u + 4u * 8u + 512u * 4u)
#define TR_FLD_STATE_BYTES (6u * 8u * 4u)
#define TR_ACC_ITMAX 10u
#define TR_FLD_BUDGETS 8u
#define TR_FLD_FIRST_BUDGET 64u
#define TR_FLD_MIN_SIGMA 1.0e-6f
#define TR_G_MAX 0.99f

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_transport_mode m)
{
    return m >= BM_TRANSPORT_AUTO && m <= BM_TRANSPORT_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need)
{
    if (buf == nil || (off % 4u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline int check_tg_fit(id<MTLComputePipelineState> pso, uint32_t tg)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= tg;
}

// Threadgroup width: pref clamped to the pipeline limit, a multiple of 32.
static uint32_t tg_width(id<MTLComputePipelineState> pso, uint32_t pref)
{
    const uint32_t mx =
        pso != nil ? (uint32_t)pso.maxTotalThreadsPerThreadgroup : 0u;
    uint32_t w = mx < pref ? mx : pref;
    w &= ~31u;
    return w < 32u ? 32u : w;
}

static inline uint64_t shape_key(uint32_t a, uint32_t b, uint32_t c,
                                 uint32_t d, uint32_t e, uint32_t f)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0xD6E8FEB86659FD93ull;
    h = (h ^ (h >> 29)) * 0xFF51AFD7ED558CCDull;
    h ^= (uint64_t)e * 0xC4CEB9FE1A85EC53ull;
    h ^= (uint64_t)f * 0x2545F4914F6CDD1Dull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static uint64_t f64_to_u64_nearest(double v)
{
    if (!isfinite(v) || v <= 0.0) return 0ull;
    return (uint64_t)(v + 0.5);
}

static inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

static inline size_t cells_of(const bm_transport_grid *g)
{
    return (size_t)g->nx * g->ny * g->nz;
}

static float bits_f32(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

// ---------------------------------------------------------------------------
// Host / MSL layout-matched parameter struct
// ---------------------------------------------------------------------------

typedef struct tr_gp {
    uint32_t nx, ny, nz, cells;
    uint32_t n, i0, i1, flags;
    uint32_t key0, key1, kind, max_events;
    uint32_t G, row, reflect, nmat;
    uint32_t n_gen, gen, per_oct, na;
    uint32_t dd, aniso, lim, periodic;
    uint32_t a0, a1, stats, count;
    uint32_t stride, fields, mode, aux;
    uint32_t ntg, has_q, has_psi, x24;
    float dx, dy, dz, hmin;
    float invx, invy, invz, inv_vol;
    float lenx, leny, lenz, maj;
    float inv_maj, w0, w_rr, tol;
    float srcx, srcy, srcz, c;
    float bmx, bmy, bmz, dt;
    float detx, dety, detz, dtc;
    float cdx, cdy, cdz, pad0;
    float chx, chy, chz, pad1;
    float lo0, lo1, lo2, lo3;
    float hi0, hi1, hi2, hi3;
} tr_gp;

// Matches the CPU geometry rounding (src/cpu_transport.c tgeo_init).
static void gp_geo(tr_gp *g, const bm_transport_grid *gr)
{
    g->nx = gr->nx;
    g->ny = gr->ny;
    g->nz = gr->nz;
    g->cells = (uint32_t)cells_of(gr);
    g->dx = gr->dx;
    g->dy = gr->dy;
    g->dz = gr->dz;
    g->invx = (float)(1.0 / (double)gr->dx);
    g->invy = (float)(1.0 / (double)gr->dy);
    g->invz = (float)(1.0 / (double)gr->dz);
    g->lenx = (float)((double)gr->nx * gr->dx);
    g->leny = (float)((double)gr->ny * gr->dy);
    g->lenz = (float)((double)gr->nz * gr->dz);
    g->inv_vol = (float)(1.0 / ((double)gr->dx * gr->dy * gr->dz));
    g->hmin = fminf(gr->dx, fminf(gr->dy, gr->dz));
}

static void gp_seed(tr_gp *g, uint64_t seed)
{
    g->key0 = (uint32_t)seed;
    g->key1 = (uint32_t)(seed >> 32);
}

static uint32_t philox_x0(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                          uint32_t k0, uint32_t k1)
{
    for (int r = 0; r < 10; r++) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * c2;
        const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c1 = (uint32_t)p1;
        c3 = (uint32_t)p0;
        c0 = n0;
        c2 = n2;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

static double sacc_value(const float *s)
{
    return (double)s[0] * ((double)s[1] + (double)s[2]);
}

static void pair_store(float *dst, double v)
{
    const float hi = (float)v;
    dst[0] = hi;
    dst[1] = (float)(v - (double)hi);
}

// ---------------------------------------------------------------------------
// Metal source (runtime compiled, MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *tr_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define TR_NONFINITE 1u\n"
        "#define TR_RANGE 2u\n"
        "#define TR_FMAX 3.40282347e+38f\n"
        "#define TR_TENTATIVE_CAP 1048576u\n"
        "#define TR_BOUNCE_CAP 4096u\n"
        "#define TR_MAX_EVENTS 65536u\n"
        "#define TR_TWO_PI 6.28318530717958647692f\n"
        "#define TR_INV_4PI 0.0795774715459476679f\n"
        "#define TR_RATIO_FLOOR 1.0e-30f\n"
        "#define TR_MAX_SIGMA 1.0e6f\n"
        "#define TR_MAX_ABS 1.0e9f\n"
        "#define TR_FLD_MAX_KAPPA 1.0e12f\n"
        "#define TR_SITE_SCALE 1024.0f\n"
        "#define TR_SITE_QMAX 2147483648.0f\n"
        "#define TR_EMIT_LEVELS 1048576.0f\n"
        "#define TR_TAG_RAY 0x52415931u\n"
        "#define TR_TAG_PHOTON 0x50484f31u\n"
        "#define TR_TAG_KEFF 0x4b454631u\n"
        "#define TR_TAG_COMB 0x434f4d31u\n"
        "#define TR_MAXG 8u\n"
        "#define TR_BINS 8u\n"
        "\n"
        "// acc words\n"
        "#define A_FLAGS 0u\n"
        "#define A_NANS 1u\n"
        "#define A_EVENTS 2u\n"
        "#define A_ITERS 3u\n"
        "#define A_RES 4u\n"
        "#define A_DONE 5u\n"
        "#define A_MAX0 6u\n"
        "#define A_MAX1 7u\n"
        "#define A_LEAKS 8u\n"
        "#define A_FIT0 9u\n"
        "#define A_ITMAX 10u\n"
        "#define A_GMAX 16u\n"
        "\n"
        "struct tr_gp {\n"
        "    uint nx, ny, nz, cells;\n"
        "    uint n, i0, i1, flags;\n"
        "    uint key0, key1, kind, max_events;\n"
        "    uint G, row, reflect, nmat;\n"
        "    uint n_gen, gen, per_oct, na;\n"
        "    uint dd, aniso, lim, periodic;\n"
        "    uint a0, a1, stats, count;\n"
        "    uint stride, fields, mode, aux;\n"
        "    uint ntg, has_q, has_psi, x24;\n"
        "    float dx, dy, dz, hmin;\n"
        "    float invx, invy, invz, inv_vol;\n"
        "    float lenx, leny, lenz, maj;\n"
        "    float inv_maj, w0, w_rr, tol;\n"
        "    float srcx, srcy, srcz, c;\n"
        "    float bmx, bmy, bmz, dt;\n"
        "    float detx, dety, detz, dtc;\n"
        "    float cdx, cdy, cdz, pad0;\n"
        "    float chx, chy, chz, pad1;\n"
        "    float lo0, lo1, lo2, lo3;\n"
        "    float hi0, hi1, hi2, hi3;\n"
        "};\n"
        "\n"
        "struct keff_state {\n"
        "    float maj[TR_MAXG];\n"
        "    float inv_maj[TR_MAXG];\n"
        "    ulong step, rem, off, total;\n"
        "    uint bins[TR_BINS * TR_BINS * TR_BINS];\n"
        "};\n"
        "\n"
        "struct fld_state {\n"
        "    float scal[TR_MAXG];\n"
        "    float rz[TR_MAXG];\n"
        "    float bn[TR_MAXG];\n"
        "    float alpha[TR_MAXG];\n"
        "    float beta[TR_MAXG];\n"
        "    uint active[TR_MAXG];\n"
        "};\n"
        "\n"
        "// ---- Flags, sums and reductions ----\n"
        "\n"
        "static inline bool fin(float x) { return fabs(x) <= TR_FMAX; }\n"
        "\n"
        "static inline uint val_flags(float v, float lo, float hi)\n"
        "{\n"
        "    if (!fin(v)) return TR_NONFINITE;\n"
        "    return (v >= lo && v <= hi) ? 0u : TR_RANGE;\n"
        "}\n"
        "\n"
        "static inline void report(device atomic_uint *acc, uint f)\n"
        "{\n"
        "    if (f == 0u) return;\n"
        "    atomic_fetch_or_explicit(&acc[A_FLAGS], f, memory_order_relaxed);\n"
        "    if ((f & TR_NONFINITE) != 0u) {\n"
        "        atomic_fetch_add_explicit(&acc[A_NANS], 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline uint acc_get(device atomic_uint *acc, uint i)\n"
        "{\n"
        "    return atomic_load_explicit(&acc[i], memory_order_relaxed);\n"
        "}\n"
        "\n"
        "static inline void acc_set(device atomic_uint *acc, uint i, uint v)\n"
        "{\n"
        "    atomic_store_explicit(&acc[i], v, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Maximum of non-negative floats through their bits; -0 and NaN map to 0.\n"
        "static inline void amax(device atomic_uint *a, float v)\n"
        "{\n"
        "    if (v > 0.0f) {\n"
        "        atomic_fetch_max_explicit(a, as_type<uint>(v), memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void two_add(thread float &hi, thread float &lo, float v)\n"
        "{\n"
        "    const float s = hi + v;\n"
        "    const float bb = s - hi;\n"
        "    const float err = (hi - (s - bb)) + (v - bb);\n"
        "    hi = s;\n"
        "    lo += err;\n"
        "}\n"
        "\n"
        "// A sum kept as m (hi + lo) with m the largest magnitude seen, so it cannot\n"
        "// overflow; the host adds m (hi + lo) in double.\n"
        "struct sacc {\n"
        "    float m, hi, lo;\n"
        "};\n"
        "\n"
        "static inline sacc sacc_zero()\n"
        "{\n"
        "    sacc a;\n"
        "    a.m = 0.0f;\n"
        "    a.hi = 0.0f;\n"
        "    a.lo = 0.0f;\n"
        "    return a;\n"
        "}\n"
        "\n"
        "static inline void sacc_add(thread sacc &a, float v)\n"
        "{\n"
        "    const float av = fabs(v);\n"
        "    if (av > a.m) {\n"
        "        const float r = a.m / av;\n"
        "        a.hi *= r;\n"
        "        a.lo *= r;\n"
        "        a.m = av;\n"
        "    }\n"
        "    if (a.m > 0.0f) two_add(a.hi, a.lo, v / a.m);\n"
        "}\n"
        "\n"
        "static inline sacc sacc_merge(sacc a, sacc b)\n"
        "{\n"
        "    const float m = max(a.m, b.m);\n"
        "    if (!(m > 0.0f)) return a;\n"
        "    sacc r;\n"
        "    r.m = m;\n"
        "    const float ra = a.m / m, rb = b.m / m;\n"
        "    r.hi = a.hi * ra;\n"
        "    r.lo = a.lo * ra;\n"
        "    two_add(r.hi, r.lo, b.hi * rb);\n"
        "    r.lo += b.lo * rb;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "// Threadgroup reduction of K (hi, lo) pairs into out[0 .. 2K); every\n"
        "// thread of the threadgroup must call it.\n"
        "template <uint K>\n"
        "static void tg_pairs(thread float *hi, thread float *lo, threadgroup float *tmp,\n"
        "                     uint tid, uint sl, uint sg, uint nsg, device float *out)\n"
        "{\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        float h = hi[k], l = lo[k];\n"
        "        for (ushort off = 16; off > 0; off >>= 1) {\n"
        "            const float h2 = simd_shuffle_down(h, off);\n"
        "            const float l2 = simd_shuffle_down(l, off);\n"
        "            two_add(h, l, h2);\n"
        "            l += l2;\n"
        "        }\n"
        "        if (sl == 0u) {\n"
        "            tmp[(sg * K + k) * 2u] = h;\n"
        "            tmp[(sg * K + k) * 2u + 1u] = l;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            float h = sl < nsg ? tmp[(sl * K + k) * 2u] : 0.0f;\n"
        "            float l = sl < nsg ? tmp[(sl * K + k) * 2u + 1u] : 0.0f;\n"
        "            for (ushort off = 16; off > 0; off >>= 1) {\n"
        "                const float h2 = simd_shuffle_down(h, off);\n"
        "                const float l2 = simd_shuffle_down(l, off);\n"
        "                two_add(h, l, h2);\n"
        "                l += l2;\n"
        "            }\n"
        "            if (sl == 0u) {\n"
        "                out[2u * k] = h;\n"
        "                out[2u * k + 1u] = l;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    (void)tid;\n"
        "}\n"
        "\n"
        "template <uint K>\n"
        "static void tg_saccs(thread sacc *v, threadgroup float *tmp, uint sl, uint sg,\n"
        "                     uint nsg, device float *out)\n"
        "{\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        sacc a = v[k];\n"
        "        for (ushort off = 16; off > 0; off >>= 1) {\n"
        "            sacc b;\n"
        "            b.m = simd_shuffle_down(a.m, off);\n"
        "            b.hi = simd_shuffle_down(a.hi, off);\n"
        "            b.lo = simd_shuffle_down(a.lo, off);\n"
        "            a = sacc_merge(a, b);\n"
        "        }\n"
        "        if (sl == 0u) {\n"
        "            tmp[(sg * K + k) * 3u] = a.m;\n"
        "            tmp[(sg * K + k) * 3u + 1u] = a.hi;\n"
        "            tmp[(sg * K + k) * 3u + 2u] = a.lo;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            sacc a = sacc_zero();\n"
        "            if (sl < nsg) {\n"
        "                a.m = tmp[(sl * K + k) * 3u];\n"
        "                a.hi = tmp[(sl * K + k) * 3u + 1u];\n"
        "                a.lo = tmp[(sl * K + k) * 3u + 2u];\n"
        "            }\n"
        "            for (ushort off = 16; off > 0; off >>= 1) {\n"
        "                sacc b;\n"
        "                b.m = simd_shuffle_down(a.m, off);\n"
        "                b.hi = simd_shuffle_down(a.hi, off);\n"
        "                b.lo = simd_shuffle_down(a.lo, off);\n"
        "                a = sacc_merge(a, b);\n"
        "            }\n"
        "            if (sl == 0u) {\n"
        "                out[3u * k] = a.m;\n"
        "                out[3u * k + 1u] = a.hi;\n"
        "                out[3u * k + 2u] = a.lo;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Philox-4x32-10 ----\n"
        "\n"
        "static inline uint4 philox(uint4 c, uint2 k)\n"
        "{\n"
        "    for (int r = 0; r < 10; r++) {\n"
        "        const uint hi0 = mulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;\n"
        "        const uint hi1 = mulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;\n"
        "        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);\n"
        "        k += uint2(0x9E3779B9u, 0xBB67AE85u);\n"
        "    }\n"
        "    return c;\n"
        "}\n"
        "\n"
        "struct rng {\n"
        "    uint k0, k1, c0, c2, c3, ctr, used;\n"
        "    uint4 buf;\n"
        "};\n"
        "\n"
        "static inline rng rng_make(uint k0, uint k1, uint index, uint aux, uint tag)\n"
        "{\n"
        "    rng r;\n"
        "    r.k0 = k0;\n"
        "    r.k1 = k1;\n"
        "    r.c0 = index;\n"
        "    r.c2 = aux;\n"
        "    r.c3 = tag;\n"
        "    r.ctr = 0u;\n"
        "    r.used = 4u;\n"
        "    r.buf = uint4(0u);\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline uint rng_u32(thread rng &r)\n"
        "{\n"
        "    if (r.used >= 4u) {\n"
        "        r.buf = philox(uint4(r.c0, r.ctr, r.c2, r.c3), uint2(r.k0, r.k1));\n"
        "        r.ctr++;\n"
        "        r.used = 0u;\n"
        "    }\n"
        "    const uint v = r.buf[r.used];\n"
        "    r.used++;\n"
        "    return v;\n"
        "}\n"
        "\n"
        "static inline float u_open(uint x) { return float((x >> 8) + 1u) * 5.9604644775390625e-8f; }\n"
        "static inline float u_half(uint x) { return float(x >> 8) * 5.9604644775390625e-8f; }\n"
        "static inline float exp_draw(thread rng &r) { return -log(u_open(rng_u32(r))); }\n"
        "\n"
        "static inline ulong comb_off(uint x24, ulong step)\n"
        "{\n"
        "    return ulong(x24) * (step >> 24) + ((ulong(x24) * (step & 0xFFFFFFul)) >> 24);\n"
        "}\n"
        "\n"
        "static inline ulong comb_at(ulong j, ulong step, ulong rem, ulong n, ulong off)\n"
        "{\n"
        "    return j * step + (j * rem) / n + off;\n"
        "}\n"
        "\n"
        "static inline uint prefix_find(device const ulong *pre, uint cnt, ulong t)\n"
        "{\n"
        "    uint lo = 0u, hi = cnt;\n"
        "    while (hi - lo > 1u) {\n"
        "        const uint mid = lo + (hi - lo) / 2u;\n"
        "        if (pre[mid] <= t) {\n"
        "            lo = mid;\n"
        "        } else {\n"
        "            hi = mid;\n"
        "        }\n"
        "    }\n"
        "    return lo;\n"
        "}\n"
        "\n"
        "// ---- Geometry and voxel walks (mirror src/cpu_transport.c) ----\n"
        "\n"
        "struct geo {\n"
        "    int3 n;\n"
        "    float3 h, invh, len;\n"
        "    uint nx, nxy, cells;\n"
        "    float inv_vol, hmin;\n"
        "};\n"
        "\n"
        "static inline geo geo_of(constant tr_gp &p)\n"
        "{\n"
        "    geo g;\n"
        "    g.n = int3(int(p.nx), int(p.ny), int(p.nz));\n"
        "    g.h = float3(p.dx, p.dy, p.dz);\n"
        "    g.invh = float3(p.invx, p.invy, p.invz);\n"
        "    g.len = float3(p.lenx, p.leny, p.lenz);\n"
        "    g.nx = p.nx;\n"
        "    g.nxy = p.nx * p.ny;\n"
        "    g.cells = p.cells;\n"
        "    g.inv_vol = p.inv_vol;\n"
        "    g.hmin = p.hmin;\n"
        "    return g;\n"
        "}\n"
        "\n"
        "static inline int axis_cell(geo g, int a, float x)\n"
        "{\n"
        "    float f = floor(x * g.invh[a]);\n"
        "    f = max(f, 0.0f);\n"
        "    f = min(f, float(g.n[a] - 1));\n"
        "    return int(f);\n"
        "}\n"
        "\n"
        "static inline uint cell_at(geo g, float3 x)\n"
        "{\n"
        "    return uint(axis_cell(g, 2, x.z)) * g.nxy + uint(axis_cell(g, 1, x.y)) * g.nx +\n"
        "           uint(axis_cell(g, 0, x.x));\n"
        "}\n"
        "\n"
        "struct dda {\n"
        "    int3 i, st, up;\n"
        "    float3 inv, org;\n"
        "};\n"
        "\n"
        "static inline dda dda_make(geo g, float3 org, float3 d, float3 p)\n"
        "{\n"
        "    dda w;\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        w.i[a] = axis_cell(g, a, p[a]);\n"
        "        w.st[a] = d[a] > 0.0f ? 1 : (d[a] < 0.0f ? -1 : 0);\n"
        "        w.up[a] = d[a] > 0.0f ? 1 : 0;\n"
        "        w.inv[a] = w.st[a] != 0 ? 1.0f / d[a] : 0.0f;\n"
        "    }\n"
        "    w.org = org;\n"
        "    return w;\n"
        "}\n"
        "\n"
        "static inline float dda_next(thread const dda &w, geo g, float lim, thread int &ax)\n"
        "{\n"
        "    float tn = lim;\n"
        "    ax = -1;\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        if (w.st[a] == 0) continue;\n"
        "        const float tb = fma(float(w.i[a] + w.up[a]), g.h[a], -w.org[a]) * w.inv[a];\n"
        "        if (tb < tn) {\n"
        "            tn = tb;\n"
        "            ax = a;\n"
        "        }\n"
        "    }\n"
        "    return tn;\n"
        "}\n"
        "\n"
        "static inline uint dda_cell(thread const dda &w, geo g)\n"
        "{\n"
        "    return uint(w.i.z) * g.nxy + uint(w.i.y) * g.nx + uint(w.i.x);\n"
        "}\n"
        "\n"
        "static inline bool dda_step(thread dda &w, geo g, int ax)\n"
        "{\n"
        "    w.i[ax] += w.st[ax];\n"
        "    return w.i[ax] >= 0 && w.i[ax] < g.n[ax];\n"
        "}\n"
        "\n"
        "static inline bool clip_box(geo g, float3 o, float3 d, thread float &t0, thread float &t1)\n"
        "{\n"
        "    float a = t0, b = t1;\n"
        "    for (int ax = 0; ax < 3; ax++) {\n"
        "        if (d[ax] != 0.0f) {\n"
        "            const float inv = 1.0f / d[ax];\n"
        "            float ta = (0.0f - o[ax]) * inv, tb = (g.len[ax] - o[ax]) * inv;\n"
        "            if (ta > tb) {\n"
        "                const float s = ta;\n"
        "                ta = tb;\n"
        "                tb = s;\n"
        "            }\n"
        "            a = max(a, ta);\n"
        "            b = min(b, tb);\n"
        "        } else if (o[ax] < 0.0f || o[ax] > g.len[ax]) {\n"
        "            return false;\n"
        "        }\n"
        "    }\n"
        "    t0 = a;\n"
        "    t1 = b;\n"
        "    return a < b;\n"
        "}\n"
        "\n"
        "// Integral of sigma over o + t d, t in [t0, t1] clipped to the box; med\n"
        "// selects the (sigma_a + sigma_s) of a [cells, 4] medium.\n"
        "static float tau_walk(geo g, device const float *sig, bool med, float3 o, float3 d,\n"
        "                      float t0, float t1)\n"
        "{\n"
        "    if (!clip_box(g, o, d, t0, t1)) return 0.0f;\n"
        "    const float3 p = fma(float3(t0), d, o);\n"
        "    dda w = dda_make(g, o, d, p);\n"
        "    float hi = 0.0f, lo = 0.0f, t = t0;\n"
        "    for (;;) {\n"
        "        int ax;\n"
        "        const float tn = dda_next(w, g, t1, ax);\n"
        "        const uint c = dda_cell(w, g);\n"
        "        const float s = med ? sig[4u * c] + sig[4u * c + 1u] : sig[c];\n"
        "        if (tn > t) two_add(hi, lo, s * (tn - t));\n"
        "        if (ax < 0 || !dda_step(w, g, ax)) break;\n"
        "        t = max(t, tn);\n"
        "    }\n"
        "    return hi + lo;\n"
        "}\n"
        "\n"
        "static inline float3 normalize3(float3 v)\n"
        "{\n"
        "    const float m = max(fabs(v.x), max(fabs(v.y), fabs(v.z)));\n"
        "    const float x = v.x / m, y = v.y / m, z = v.z / m;\n"
        "    const float inv = 1.0f / sqrt(x * x + y * y + z * z);\n"
        "    return float3(x * inv, y * inv, z * inv);\n"
        "}\n"
        "\n"
        "// ---- Validation ----\n"
        "\n"
        "// p.count records p.stride floats apart; field q in [lo_q, hi_q]. mode 1:\n"
        "// a medium (sigma_a + sigma_s <= maj, and the largest eta into acc[A_MAX0]);\n"
        "// mode 2: v <= w elementwise.\n"
        "kernel void tr_check(device const float *v [[buffer(0)]],\n"
        "                     device atomic_uint *acc [[buffer(1)]],\n"
        "                     constant tr_gp &p [[buffer(2)]],\n"
        "                     device const float *w [[buffer(3)]],\n"
        "                     uint gid [[thread_position_in_grid]],\n"
        "                     uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    const float lo[4] = {p.lo0, p.lo1, p.lo2, p.lo3};\n"
        "    const float hi[4] = {p.hi0, p.hi1, p.hi2, p.hi3};\n"
        "    uint f = 0u;\n"
        "    float em = 0.0f;\n"
        "    for (uint c = gid; c < p.count; c += gsz) {\n"
        "        const uint b = c * p.stride;\n"
        "        for (uint q = 0u; q < p.fields; q++) f |= val_flags(v[b + q], lo[q], hi[q]);\n"
        "        if (p.mode == 1u) {\n"
        "            if (v[b] + v[b + 1u] > p.maj) f |= TR_RANGE;\n"
        "            em = max(em, v[b + 3u]);\n"
        "        } else if (p.mode == 2u) {\n"
        "            if (v[c] > w[c]) f |= TR_RANGE;\n"
        "        }\n"
        "    }\n"
        "    report(acc, f);\n"
        "    if (p.mode == 1u) amax(&acc[A_MAX0], em);\n"
        "}\n"
        "\n"
        "kernel void tr_zero_u32(device uint *d [[buffer(0)]],\n"
        "                        constant uint &count [[buffer(1)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    for (uint i = gid; i < count; i += gsz) d[i] = 0u;\n"
        "}\n"
        "\n"
        "kernel void tr_copy_u32(device const uint *s [[buffer(0)]],\n"
        "                        device uint *d [[buffer(1)]],\n"
        "                        constant uint &count [[buffer(2)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    for (uint i = gid; i < count; i += gsz) d[i] = s[i];\n"
        "}\n"
        "\n"
        "kernel void tr_add_f32(device const float *s [[buffer(0)]],\n"
        "                       device float *d [[buffer(1)]],\n"
        "                       constant uint &count [[buffer(2)]],\n"
        "                       uint gid [[thread_position_in_grid]],\n"
        "                       uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    for (uint i = gid; i < count; i += gsz) d[i] = d[i] + s[i];\n"
        "}\n"
        "\n"
        "kernel void tr_finalize(device atomic_uint *acc [[buffer(0)]],\n"
        "                        device uint *sum [[buffer(1)]],\n"
        "                        constant tr_gp &p [[buffer(2)]])\n"
        "{\n"
        "    const uint f = acc_get(acc, A_FLAGS);\n"
        "    sum[0] = p.count;\n"
        "    sum[1] = acc_get(acc, A_NANS);\n"
        "    sum[2] = (f & TR_NONFINITE) != 0u ? 1u : ((f & TR_RANGE) != 0u ? 2u : 0u);\n"
        "    sum[3] = acc_get(acc, A_ITERS);\n"
        "    sum[4] = acc_get(acc, A_RES);\n"
        "    sum[5] = acc_get(acc, A_EVENTS);\n"
        "}\n"
        "\n"
        "// ---- Exclusive prefix sums in blocks of 4 x threadgroup width ----\n"
        "\n"
        "static void scan_block(thread ulong *v, threadgroup ulong *tmp, uint tid, uint tpg,\n"
        "                       thread ulong &excl, thread ulong &total)\n"
        "{\n"
        "    const ulong s = v[0] + v[1] + v[2] + v[3];\n"
        "    tmp[tid] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 1u; off < tpg; off <<= 1) {\n"
        "        const ulong add = tid >= off ? tmp[tid - off] : 0ul;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tmp[tid] += add;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    excl = tmp[tid] - s;\n"
        "    total = tmp[tpg - 1u];\n"
        "}\n"
        "\n"
        "kernel void tr_scan_u32(device const uint *src [[buffer(0)]],\n"
        "                        device ulong *dst [[buffer(1)]],\n"
        "                        device ulong *sums [[buffer(2)]],\n"
        "                        constant uint &count [[buffer(3)]],\n"
        "                        uint tid [[thread_index_in_threadgroup]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint tpg [[threads_per_threadgroup]])\n"
        "{\n"
        "    threadgroup ulong tmp[1024];\n"
        "    const uint base = (tgid * tpg + tid) * 4u;\n"
        "    ulong v[4];\n"
        "    for (uint k = 0u; k < 4u; k++) v[k] = base + k < count ? ulong(src[base + k]) : 0ul;\n"
        "    ulong run, total;\n"
        "    scan_block(v, tmp, tid, tpg, run, total);\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        if (base + k < count) dst[base + k] = run;\n"
        "        run += v[k];\n"
        "    }\n"
        "    if (tid == 0u) sums[tgid] = total;\n"
        "}\n"
        "\n"
        "kernel void tr_scan_u64(device ulong *a [[buffer(0)]],\n"
        "                        device ulong *sums [[buffer(1)]],\n"
        "                        constant uint &count [[buffer(2)]],\n"
        "                        uint tid [[thread_index_in_threadgroup]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint tpg [[threads_per_threadgroup]])\n"
        "{\n"
        "    threadgroup ulong tmp[1024];\n"
        "    const uint base = (tgid * tpg + tid) * 4u;\n"
        "    ulong v[4];\n"
        "    for (uint k = 0u; k < 4u; k++) v[k] = base + k < count ? a[base + k] : 0ul;\n"
        "    ulong run, total;\n"
        "    scan_block(v, tmp, tid, tpg, run, total);\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        if (base + k < count) a[base + k] = run;\n"
        "        run += v[k];\n"
        "    }\n"
        "    if (tid == 0u) sums[tgid] = total;\n"
        "}\n"
        "\n"
        "kernel void tr_scan_add(device ulong *a [[buffer(0)]],\n"
        "                        device const ulong *sums [[buffer(1)]],\n"
        "                        constant uint2 &cb [[buffer(2)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    for (uint i = gid; i < cb.x; i += gsz) a[i] += sums[i / cb.y];\n"
        "}\n"
        "\n"
        "// ---- 1. Ray optical depth ----\n"
        "\n"
        "static inline uint ray_flags(thread const float *r)\n"
        "{\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        if (!fin(r[i])) return TR_NONFINITE;\n"
        "    }\n"
        "    uint f = 0u;\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        if (fabs(r[a]) > TR_MAX_ABS || fabs(r[4 + a]) > TR_MAX_ABS) f |= TR_RANGE;\n"
        "    }\n"
        "    if (!(r[3] >= 0.0f && r[3] <= r[7] && r[7] <= TR_MAX_ABS)) f |= TR_RANGE;\n"
        "    const float m = max(fabs(r[4]), max(fabs(r[5]), fabs(r[6])));\n"
        "    if (!(m > 0.0f)) f |= TR_RANGE;\n"
        "    return f;\n"
        "}\n"
        "\n"
        "kernel void tr_ray(device const float *rays [[buffer(0)]],\n"
        "                   device const float *sig [[buffer(1)]],\n"
        "                   device float *out [[buffer(2)]],\n"
        "                   device atomic_uint *acc [[buffer(3)]],\n"
        "                   device float *part [[buffer(4)]],\n"
        "                   constant tr_gp &p [[buffer(5)]],\n"
        "                   uint gid [[thread_position_in_grid]],\n"
        "                   uint tid [[thread_index_in_threadgroup]],\n"
        "                   uint tgid [[threadgroup_position_in_grid]],\n"
        "                   uint sl [[thread_index_in_simdgroup]],\n"
        "                   uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                   uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float tmp[32u * 9u];\n"
        "    const geo g = geo_of(p);\n"
        "    sacc s[3] = {sacc_zero(), sacc_zero(), sacc_zero()};\n"
        "    uint hit = 0u;\n"
        "    const uint i = p.i0 + gid;\n"
        "    if (i < p.i1) {\n"
        "        float r[8];\n"
        "        for (uint k = 0u; k < 8u; k++) r[k] = rays[8u * i + k];\n"
        "        const uint f = ray_flags(r);\n"
        "        report(acc, f);\n"
        "        if (f == 0u && acc_get(acc, A_FLAGS) == 0u) {\n"
        "            const float3 o = float3(r[0], r[1], r[2]);\n"
        "            const float3 d = normalize3(float3(r[4], r[5], r[6]));\n"
        "            float t0 = r[3], t1 = r[7];\n"
        "            const float tau = tau_walk(g, sig, false, o, d, t0, t1);\n"
        "            const float tr = exp(-tau);\n"
        "            float ratio = tr, hp = -1.0f;\n"
        "            if ((p.flags & 1u) != 0u) {\n"
        "                ratio = 1.0f;\n"
        "                if (clip_box(g, o, d, t0, t1)) {\n"
        "                    rng R = rng_make(p.key0, p.key1, i, 0u, TR_TAG_RAY);\n"
        "                    float t = t0;\n"
        "                    for (uint ev = 0u; ev < TR_TENTATIVE_CAP; ev++) {\n"
        "                        t += exp_draw(R) * p.inv_maj;\n"
        "                        const float v = u_half(rng_u32(R));\n"
        "                        if (!(t < t1)) break;\n"
        "                        const float sv = sig[cell_at(g, fma(float3(t), d, o))];\n"
        "                        if (hp < 0.0f && v * p.maj < sv) hp = t;\n"
        "                        ratio *= (p.maj - sv) * p.inv_maj;\n"
        "                        if (ratio < TR_RATIO_FLOOR) {\n"
        "                            ratio = 0.0f;\n"
        "                            if (hp >= 0.0f) break;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            out[4u * i] = tau;\n"
        "            out[4u * i + 1u] = tr;\n"
        "            out[4u * i + 2u] = ratio;\n"
        "            out[4u * i + 3u] = hp;\n"
        "            hit = hp >= 0.0f ? 1u : 0u;\n"
        "            sacc_add(s[0], tau);\n"
        "            sacc_add(s[1], tr);\n"
        "            sacc_add(s[2], ratio);\n"
        "        }\n"
        "    }\n"
        "    const uint hs = simd_sum(hit);\n"
        "    if (sl == 0u && hs > 0u) atomic_fetch_add_explicit(&acc[A_EVENTS], hs, memory_order_relaxed);\n"
        "    if (p.stats != 0u) tg_saccs<3>(s, tmp, sl, sg, nsg, part + 9u * tgid);\n"
        "    (void)tid;\n"
        "}\n"
        "\n"
        "// ---- 2. Monte Carlo photon transport ----\n"
        "\n"
        "static inline float3 iso_dir(thread rng &R)\n"
        "{\n"
        "    const float mu = 1.0f - 2.0f * u_half(rng_u32(R));\n"
        "    const float ph = TR_TWO_PI * u_half(rng_u32(R));\n"
        "    const float s = sqrt(max(0.0f, 1.0f - mu * mu));\n"
        "    return float3(s * cos(ph), s * sin(ph), mu);\n"
        "}\n"
        "\n"
        "static inline float hg_cos(float g, float xi)\n"
        "{\n"
        "    if (fabs(g) < 1.0e-3f) return 1.0f - 2.0f * xi;\n"
        "    const float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * xi);\n"
        "    const float c = (1.0f + g * g - s * s) / (2.0f * g);\n"
        "    return min(1.0f, max(-1.0f, c));\n"
        "}\n"
        "\n"
        "static inline float hg_pdf(float g, float mu)\n"
        "{\n"
        "    const float den = 1.0f + g * g - 2.0f * g * mu;\n"
        "    return TR_INV_4PI * (1.0f - g * g) / (den * sqrt(den));\n"
        "}\n"
        "\n"
        "static inline float3 rotate_dir(float3 d, float ct, float ph)\n"
        "{\n"
        "    const float st = sqrt(max(0.0f, 1.0f - ct * ct));\n"
        "    const float cp = cos(ph), sp = sin(ph);\n"
        "    float3 n;\n"
        "    if (fabs(d.z) > 0.99999f) {\n"
        "        n = float3(st * cp, st * sp, d.z > 0.0f ? ct : -ct);\n"
        "    } else {\n"
        "        const float t = sqrt(1.0f - d.z * d.z);\n"
        "        n.x = st * (d.x * d.z * cp - d.y * sp) / t + d.x * ct;\n"
        "        n.y = st * (d.y * d.z * cp + d.x * sp) / t + d.y * ct;\n"
        "        n.z = -st * cp * t + d.z * ct;\n"
        "    }\n"
        "    const float inv = 1.0f / sqrt(n.x * n.x + n.y * n.y + n.z * n.z);\n"
        "    return n * inv;\n"
        "}\n"
        "\n"
        "// Each score goes into flux with an atomic add; the add's exact rounding\n"
        "// error, recovered from the value it replaced by two-sum, goes into flo,\n"
        "// so flux + flo keeps the sum to about twice float precision.\n"
        "static bool walk_tally(geo g, float3 x, float3 d, float s, float wv,\n"
        "                       device atomic_float *flux, device atomic_float *flo)\n"
        "{\n"
        "    dda w = dda_make(g, x, d, x);\n"
        "    float t = 0.0f;\n"
        "    for (;;) {\n"
        "        int ax;\n"
        "        const float tn = dda_next(w, g, s, ax);\n"
        "        if (tn > t) {\n"
        "            const uint cell = dda_cell(w, g);\n"
        "            const float v = wv * (tn - t);\n"
        "            const float o = atomic_fetch_add_explicit(&flux[cell], v, memory_order_relaxed);\n"
        "            const float sm = o + v;\n"
        "            const float bp = sm - o;\n"
        "            const float er = (o - (sm - bp)) + (v - bp);\n"
        "            if (er != 0.0f) atomic_fetch_add_explicit(&flo[cell], er, memory_order_relaxed);\n"
        "        }\n"
        "        if (ax < 0) return false;\n"
        "        if (!dda_step(w, g, ax)) return true;\n"
        "        t = max(t, tn);\n"
        "    }\n"
        "}\n"
        "\n"
        "static float nee_term(geo g, device const float *med, float3 det, float3 x, float w, float pv)\n"
        "{\n"
        "    const float3 v = det - x;\n"
        "    const float m = max(fabs(v.x), max(fabs(v.y), fabs(v.z)));\n"
        "    if (!(m > 0.0f)) return w * pv * 4.0f / (g.hmin * g.hmin);\n"
        "    const float3 d = normalize3(v);\n"
        "    const float r = sqrt(v.x * v.x + v.y * v.y + v.z * v.z);\n"
        "    const float tau = tau_walk(g, med, true, x, d, 0.0f, r);\n"
        "    const float re = max(r, 0.5f * g.hmin);\n"
        "    return w * pv * exp(-tau) / (re * re);\n"
        "}\n"
        "\n"
        "static inline float3 det_dir(float3 det, float3 x)\n"
        "{\n"
        "    const float3 v = det - x;\n"
        "    const float m = max(fabs(v.x), max(fabs(v.y), fabs(v.z)));\n"
        "    if (!(m > 0.0f)) return float3(0.0f, 0.0f, 1.0f);\n"
        "    return normalize3(v);\n"
        "}\n"
        "\n"
        "static inline void tadd(thread float *th, thread float *tl, uint k, float v)\n"
        "{\n"
        "    two_add(th[k], tl[k], v);\n"
        "}\n"
        "\n"
        "kernel void tr_emit_levels(device const float *med [[buffer(0)]],\n"
        "                           device uint *lev [[buffer(1)]],\n"
        "                           device atomic_uint *acc [[buffer(2)]],\n"
        "                           constant tr_gp &p [[buffer(3)]],\n"
        "                           uint gid [[thread_position_in_grid]],\n"
        "                           uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    const float mx = as_type<float>(acc_get(acc, A_MAX0));\n"
        "    const float scale = mx > 0.0f ? TR_EMIT_LEVELS / mx : 0.0f;\n"
        "    for (uint c = gid; c < p.cells; c += gsz) {\n"
        "        lev[c] = mx > 0.0f ? uint(floor(med[4u * c + 3u] * scale + 0.5f)) : 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Systematic sampling over n draws from the prefix of cnt weights.\n"
        "kernel void tr_comb_setup(device const ulong *pre [[buffer(0)]],\n"
        "                          device const uint *w [[buffer(1)]],\n"
        "                          device ulong *st [[buffer(2)]],\n"
        "                          device atomic_uint *acc [[buffer(3)]],\n"
        "                          constant tr_gp &p [[buffer(4)]])\n"
        "{\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    const ulong q = pre[p.count - 1u] + ulong(w[p.count - 1u]);\n"
        "    st[3] = q;\n"
        "    if (q == 0ul) {\n"
        "        report(acc, TR_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    const ulong n = ulong(p.n);\n"
        "    st[0] = q / n;\n"
        "    st[1] = q % n;\n"
        "    st[2] = comb_off(p.x24, st[0]);\n"
        "}\n"
        "\n"
        "kernel void tr_photon(device const float *med [[buffer(0)]],\n"
        "                      device atomic_float *flux [[buffer(1)]],\n"
        "                      device atomic_uint *acc [[buffer(2)]],\n"
        "                      device float *part [[buffer(3)]],\n"
        "                      device const ulong *pre [[buffer(4)]],\n"
        "                      device const ulong *st [[buffer(5)]],\n"
        "                      constant tr_gp &p [[buffer(6)]],\n"
        "                      device atomic_float *flo [[buffer(7)]],\n"
        "                      uint gid [[thread_position_in_grid]],\n"
        "                      uint tid [[thread_index_in_threadgroup]],\n"
        "                      uint tgid [[threadgroup_position_in_grid]],\n"
        "                      uint sl [[thread_index_in_simdgroup]],\n"
        "                      uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                      uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float tmp[32u * 16u];\n"
        "    const geo g = geo_of(p);\n"
        "    float th[8], tl[8];\n"
        "    for (uint k = 0u; k < 8u; k++) {\n"
        "        th[k] = 0.0f;\n"
        "        tl[k] = 0.0f;\n"
        "    }\n"
        "    uint trunc = 0u;\n"
        "    const uint i = p.i0 + gid;\n"
        "    if (i < p.i1 && acc_get(acc, A_FLAGS) == 0u) {\n"
        "        rng R = rng_make(p.key0, p.key1, i, 0u, TR_TAG_PHOTON);\n"
        "        float3 x, d;\n"
        "        if (p.kind == 2u) {\n"
        "            const ulong t = comb_at(ulong(i), st[0], st[1], ulong(p.n), st[2]);\n"
        "            const uint c = prefix_find(pre, p.cells, t);\n"
        "            const uint ix = c % p.nx, iy = (c / p.nx) % p.ny, iz = c / (p.nx * p.ny);\n"
        "            x.x = (float(ix) + u_half(rng_u32(R))) * g.h.x;\n"
        "            x.y = (float(iy) + u_half(rng_u32(R))) * g.h.y;\n"
        "            x.z = (float(iz) + u_half(rng_u32(R))) * g.h.z;\n"
        "            d = iso_dir(R);\n"
        "        } else {\n"
        "            x = float3(p.srcx, p.srcy, p.srcz);\n"
        "            d = p.kind == 1u ? float3(p.bmx, p.bmy, p.bmz) : iso_dir(R);\n"
        "        }\n"
        "        const float3 det = float3(p.detx, p.dety, p.detz);\n"
        "        const bool nee = (p.flags & 1u) != 0u;\n"
        "        float w = p.w0;\n"
        "        tadd(th, tl, 0u, w);\n"
        "        if (nee && p.kind != 1u) tadd(th, tl, 5u, nee_term(g, med, det, x, w, TR_INV_4PI));\n"
        "        uint real = 0u;\n"
        "        for (uint ev = 0u;; ev++) {\n"
        "            if (ev >= TR_TENTATIVE_CAP) {\n"
        "                tadd(th, tl, 3u, w);\n"
        "                trunc++;\n"
        "                break;\n"
        "            }\n"
        "            const float s = exp_draw(R) * p.inv_maj;\n"
        "            const float v = u_half(rng_u32(R));\n"
        "            if (walk_tally(g, x, d, s, w * g.inv_vol, flux, flo)) {\n"
        "                tadd(th, tl, 2u, w);\n"
        "                break;\n"
        "            }\n"
        "            x = fma(float3(s), d, x);\n"
        "            const uint c = cell_at(g, x);\n"
        "            const float sa = med[4u * c], ss = med[4u * c + 1u], gg = med[4u * c + 2u];\n"
        "            const float stt = sa + ss;\n"
        "            if (!(v * p.maj < stt)) continue;\n"
        "            real++;\n"
        "            const float wn = w * (ss / stt);\n"
        "            tadd(th, tl, 1u, w);\n"
        "            tadd(th, tl, 1u, -wn);\n"
        "            w = wn;\n"
        "            if (!(w > 0.0f)) break;\n"
        "            if (nee) {\n"
        "                const float3 dd = det_dir(det, x);\n"
        "                const float mu = d.x * dd.x + d.y * dd.y + d.z * dd.z;\n"
        "                tadd(th, tl, 5u, nee_term(g, med, det, x, w, hg_pdf(gg, mu)));\n"
        "            }\n"
        "            const float ct = hg_cos(gg, u_half(rng_u32(R)));\n"
        "            const float ph = TR_TWO_PI * u_half(rng_u32(R));\n"
        "            d = rotate_dir(d, ct, ph);\n"
        "            tadd(th, tl, 6u, ct);\n"
        "            tadd(th, tl, 7u, 1.0f);\n"
        "            if (p.w_rr > 0.0f && w < p.w_rr) {\n"
        "                const float u = u_half(rng_u32(R));\n"
        "                if (u * p.w_rr < w) {\n"
        "                    tadd(th, tl, 4u, p.w_rr);\n"
        "                    tadd(th, tl, 4u, -w);\n"
        "                    w = p.w_rr;\n"
        "                } else {\n"
        "                    tadd(th, tl, 4u, -w);\n"
        "                    break;\n"
        "                }\n"
        "            }\n"
        "            if (real >= p.max_events) {\n"
        "                tadd(th, tl, 3u, w);\n"
        "                trunc++;\n"
        "                break;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    const uint ts = simd_sum(trunc);\n"
        "    if (sl == 0u && ts > 0u) atomic_fetch_add_explicit(&acc[A_EVENTS], ts, memory_order_relaxed);\n"
        "    tg_pairs<8>(th, tl, tmp, tid, sl, sg, nsg, part + 16u * tgid);\n"
        "}\n"
        "\n"
        "// Sums p.count threadgroup partials of K (hi, lo) pairs into out (one\n"
        "// threadgroup).\n"
        "kernel void tr_pairs_final(device const float *part [[buffer(0)]],\n"
        "                           device float *out [[buffer(1)]],\n"
        "                           device atomic_uint *acc [[buffer(2)]],\n"
        "                           constant tr_gp &p [[buffer(3)]],\n"
        "                           uint tid [[thread_index_in_threadgroup]],\n"
        "                           uint tpg [[threads_per_threadgroup]],\n"
        "                           uint sl [[thread_index_in_simdgroup]],\n"
        "                           uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                           uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float tmp[32u * 16u];\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    float th[8], tl[8];\n"
        "    for (uint k = 0u; k < 8u; k++) {\n"
        "        th[k] = 0.0f;\n"
        "        tl[k] = 0.0f;\n"
        "    }\n"
        "    for (uint t = tid; t < p.count; t += tpg) {\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            two_add(th[k], tl[k], part[16u * t + 2u * k]);\n"
        "            tl[k] += part[16u * t + 2u * k + 1u];\n"
        "        }\n"
        "    }\n"
        "    tg_pairs<8>(th, tl, tmp, tid, sl, sg, nsg, out);\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (tid == 0u) {\n"
        "        uint f = 0u;\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            float h = out[2u * k], l = out[2u * k + 1u];\n"
        "            const float s = h + l;\n"
        "            l = l - (s - h);\n"
        "            out[2u * k] = s;\n"
        "            out[2u * k + 1u] = l;\n"
        "            if (!fin(s) || !fin(l)) f |= TR_NONFINITE;\n"
        "        }\n"
        "        report(acc, f);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- 3. Monte Carlo k-eigenvalue ----\n"
        "\n"
        "struct keff_k {\n"
        "    geo g;\n"
        "    device const uint *mat;\n"
        "    device const float *xs;\n"
        "    uint G, row, reflect;\n"
        "};\n"
        "\n"
        "static inline device const float *mat_row(thread const keff_k &k, uint m)\n"
        "{\n"
        "    return k.xs + m * k.row;\n"
        "}\n"
        "\n"
        "static uint sample_chi(thread const keff_k &k, device const float *row, float xi)\n"
        "{\n"
        "    device const float *chi = row + 2u * k.G;\n"
        "    float tot = 0.0f;\n"
        "    for (uint g = 0u; g < k.G; g++) tot += chi[g];\n"
        "    if (!(tot > 0.0f)) return 0u;\n"
        "    const float target = xi * tot;\n"
        "    float cum = 0.0f;\n"
        "    uint last = 0u;\n"
        "    for (uint g = 0u; g < k.G; g++) {\n"
        "        if (chi[g] > 0.0f) last = g;\n"
        "        cum += chi[g];\n"
        "        if (target < cum) return g;\n"
        "    }\n"
        "    return last;\n"
        "}\n"
        "\n"
        "static uint sample_scatter(thread const keff_k &k, device const float *row, uint g,\n"
        "                           float tot, float xi)\n"
        "{\n"
        "    device const float *ss = row + 3u * k.G + g * k.G;\n"
        "    const float target = xi * tot;\n"
        "    float cum = 0.0f;\n"
        "    uint last = g;\n"
        "    for (uint h = 0u; h < k.G; h++) {\n"
        "        if (ss[h] > 0.0f) last = h;\n"
        "        cum += ss[h];\n"
        "        if (target < cum) return h;\n"
        "    }\n"
        "    return last;\n"
        "}\n"
        "\n"
        "static inline float scat_total(thread const keff_k &k, device const float *row, uint g)\n"
        "{\n"
        "    device const float *ss = row + 3u * k.G + g * k.G;\n"
        "    float s = 0.0f;\n"
        "    for (uint h = 0u; h < k.G; h++) s += ss[h];\n"
        "    return s;\n"
        "}\n"
        "\n"
        "static int keff_fly(thread const keff_k &k, thread float3 &x, thread float3 &d, float s,\n"
        "                    uint g, thread float &kth, thread float &ktl)\n"
        "{\n"
        "    const geo G = k.g;\n"
        "    for (uint b = 0u; b < TR_BOUNCE_CAP; b++) {\n"
        "        dda w = dda_make(G, x, d, x);\n"
        "        float t = 0.0f, a = 0.0f;\n"
        "        bool left = false;\n"
        "        int wall = -1;\n"
        "        float tw = s;\n"
        "        for (;;) {\n"
        "            int ax;\n"
        "            const float tn = dda_next(w, G, s, ax);\n"
        "            if (tn > t) {\n"
        "                device const float *row = mat_row(k, k.mat[dda_cell(w, G)]);\n"
        "                a = fma(row[k.G + g], tn - t, a);\n"
        "            }\n"
        "            if (ax < 0) break;\n"
        "            if (!dda_step(w, G, ax)) {\n"
        "                left = true;\n"
        "                wall = ax;\n"
        "                tw = tn;\n"
        "                break;\n"
        "            }\n"
        "            t = max(t, tn);\n"
        "        }\n"
        "        two_add(kth, ktl, a);\n"
        "        if (!left) {\n"
        "            x = min(max(fma(float3(s), d, x), float3(0.0f)), G.len);\n"
        "            return 0;\n"
        "        }\n"
        "        if (k.reflect == 0u) return 1;\n"
        "        x = min(max(fma(float3(tw), d, x), float3(0.0f)), G.len);\n"
        "        x[wall] = d[wall] > 0.0f ? G.len[wall] : 0.0f;\n"
        "        d[wall] = -d[wall];\n"
        "        s -= tw;\n"
        "        if (!(s > 0.0f)) return 0;\n"
        "    }\n"
        "    return 2;\n"
        "}\n"
        "\n"
        "kernel void tr_keff_setup(device const float *xs [[buffer(0)]],\n"
        "                          device keff_state *ks [[buffer(1)]],\n"
        "                          device atomic_uint *acc [[buffer(2)]],\n"
        "                          constant tr_gp &p [[buffer(3)]],\n"
        "                          uint tid [[thread_index_in_threadgroup]],\n"
        "                          uint tpg [[threads_per_threadgroup]])\n"
        "{\n"
        "    threadgroup atomic_uint mj[TR_MAXG];\n"
        "    if (tid < TR_MAXG) atomic_store_explicit(&mj[tid], 0u, memory_order_relaxed);\n"
        "    for (uint b = tid; b < TR_BINS * TR_BINS * TR_BINS; b += tpg) ks->bins[b] = 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint G = p.G, row = p.row;\n"
        "    uint f = 0u;\n"
        "    for (uint m = tid; m < p.nmat; m += tpg) {\n"
        "        device const float *r = xs + m * row;\n"
        "        uint fm = 0u;\n"
        "        for (uint i = 0u; i < row; i++) fm |= val_flags(r[i], 0.0f, TR_MAX_SIGMA);\n"
        "        f |= fm;\n"
        "        if ((fm & TR_NONFINITE) != 0u) continue;\n"
        "        for (uint g = 0u; g < G; g++) {\n"
        "            float hi = 0.0f, lo = 0.0f;\n"
        "            for (uint h = 0u; h < G; h++) two_add(hi, lo, r[3u * G + g * G + h]);\n"
        "            if (hi > r[g] || (hi == r[g] && lo > 0.0f)) f |= TR_RANGE;\n"
        "            if (r[g] > 0.0f) {\n"
        "                atomic_fetch_max_explicit(&mj[g], as_type<uint>(r[g]), memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    report(acc, f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint fz = 0u;\n"
        "        for (uint g = 0u; g < G; g++) {\n"
        "            const float m = as_type<float>(atomic_load_explicit(&mj[g], memory_order_relaxed));\n"
        "            ks->maj[g] = m;\n"
        "            ks->inv_maj[g] = m > 0.0f ? 1.0f / m : 0.0f;\n"
        "            if (!(m > 0.0f)) fz = TR_RANGE;\n"
        "        }\n"
        "        report(acc, fz);\n"
        "    }\n"
        "}\n"
        "\n"
        "// mat ids below p.nmat (mode 0) or sites finite inside the box (mode 1).\n"
        "kernel void tr_keff_check(device const uint *mat [[buffer(0)]],\n"
        "                          device const float *src [[buffer(1)]],\n"
        "                          device atomic_uint *acc [[buffer(2)]],\n"
        "                          constant tr_gp &p [[buffer(3)]],\n"
        "                          uint gid [[thread_position_in_grid]],\n"
        "                          uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    uint f = 0u;\n"
        "    if (p.mode == 0u) {\n"
        "        for (uint c = gid; c < p.cells; c += gsz) {\n"
        "            if (mat[c] >= p.nmat) f |= TR_RANGE;\n"
        "        }\n"
        "    } else {\n"
        "        const float3 len = float3(p.lenx, p.leny, p.lenz);\n"
        "        for (uint i = gid; i < p.n; i += gsz) {\n"
        "            for (uint a = 0u; a < 3u; a++) {\n"
        "                const float v = src[3u * i + a];\n"
        "                if (!fin(v)) {\n"
        "                    f |= TR_NONFINITE;\n"
        "                } else if (!(v >= 0.0f && v <= len[a])) {\n"
        "                    f |= TR_RANGE;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    report(acc, f);\n"
        "}\n"
        "\n"
        "kernel void tr_keff_bins(device const float *cur [[buffer(0)]],\n"
        "                         device keff_state *ks [[buffer(1)]],\n"
        "                         device atomic_uint *acc [[buffer(2)]],\n"
        "                         constant tr_gp &p [[buffer(3)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    const uint nb[3] = {min(p.nx, TR_BINS), min(p.ny, TR_BINS), min(p.nz, TR_BINS)};\n"
        "    const float len[3] = {p.lenx, p.leny, p.lenz};\n"
        "    device atomic_uint *bins = (device atomic_uint *)ks->bins;\n"
        "    for (uint i = gid; i < p.n; i += gsz) {\n"
        "        uint b[3];\n"
        "        for (uint a = 0u; a < 3u; a++) {\n"
        "            float f = floor(cur[3u * i + a] / len[a] * float(nb[a]));\n"
        "            f = min(max(f, 0.0f), float(nb[a] - 1u));\n"
        "            b[a] = uint(f);\n"
        "        }\n"
        "        atomic_fetch_add_explicit(&bins[(b[2] * nb[1] + b[1]) * nb[0] + b[0]], 1u,\n"
        "                                  memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tr_keff_track(device const uint *mat [[buffer(0)]],\n"
        "                          device const float *xs [[buffer(1)]],\n"
        "                          device const float *cur [[buffer(2)]],\n"
        "                          device float *sites [[buffer(3)]],\n"
        "                          device uint *qw [[buffer(4)]],\n"
        "                          device const keff_state *ks [[buffer(5)]],\n"
        "                          device atomic_uint *acc [[buffer(6)]],\n"
        "                          device float *part [[buffer(7)]],\n"
        "                          constant tr_gp &p [[buffer(8)]],\n"
        "                          uint gid [[thread_position_in_grid]],\n"
        "                          uint tid [[thread_index_in_threadgroup]],\n"
        "                          uint tgid [[threadgroup_position_in_grid]],\n"
        "                          uint sl [[thread_index_in_simdgroup]],\n"
        "                          uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                          uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float tmp[32u * 4u];\n"
        "    const bool live = acc_get(acc, A_FLAGS) == 0u;\n"
        "    float th[2] = {0.0f, 0.0f}, tl[2] = {0.0f, 0.0f};\n"
        "    uint leak = 0u, trunc = 0u;\n"
        "    const uint i = gid;\n"
        "    if (live && i < p.n) {\n"
        "        keff_k k;\n"
        "        k.g = geo_of(p);\n"
        "        k.mat = mat;\n"
        "        k.xs = xs;\n"
        "        k.G = p.G;\n"
        "        k.row = p.row;\n"
        "        k.reflect = p.reflect;\n"
        "        rng R = rng_make(p.key0, p.key1, i, p.gen, TR_TAG_KEFF);\n"
        "        float3 x = float3(cur[3u * i], cur[3u * i + 1u], cur[3u * i + 2u]);\n"
        "        device const float *row = mat_row(k, mat[cell_at(k.g, x)]);\n"
        "        uint g = sample_chi(k, row, u_half(rng_u32(R)));\n"
        "        float3 d = iso_dir(R);\n"
        "        float W = 0.0f;\n"
        "        float3 site = x;\n"
        "        uint real = 0u, ev = 0u;\n"
        "        for (;;) {\n"
        "            if (ev++ >= TR_TENTATIVE_CAP) {\n"
        "                trunc++;\n"
        "                break;\n"
        "            }\n"
        "            const float s = exp_draw(R) * ks->inv_maj[g];\n"
        "            const float v = u_half(rng_u32(R));\n"
        "            const int fl = keff_fly(k, x, d, s, g, th[1], tl[1]);\n"
        "            if (fl == 1) {\n"
        "                leak++;\n"
        "                break;\n"
        "            }\n"
        "            if (fl == 2) {\n"
        "                trunc++;\n"
        "                break;\n"
        "            }\n"
        "            row = mat_row(k, mat[cell_at(k.g, x)]);\n"
        "            const float st = row[g];\n"
        "            if (!(v * ks->maj[g] < st)) continue;\n"
        "            const float f = row[k.G + g] / st;\n"
        "            if (f > 0.0f) {\n"
        "                W += f;\n"
        "                if (u_half(rng_u32(R)) * W < f) site = x;\n"
        "            }\n"
        "            const float sst = scat_total(k, row, g);\n"
        "            if (!(u_half(rng_u32(R)) * st < sst)) break;\n"
        "            g = sample_scatter(k, row, g, sst, u_half(rng_u32(R)));\n"
        "            d = iso_dir(R);\n"
        "            if (++real >= TR_MAX_EVENTS) {\n"
        "                trunc++;\n"
        "                break;\n"
        "            }\n"
        "        }\n"
        "        two_add(th[0], tl[0], W);\n"
        "        sites[3u * i] = site.x;\n"
        "        sites[3u * i + 1u] = site.y;\n"
        "        sites[3u * i + 2u] = site.z;\n"
        "        const float qf = min(floor(W * TR_SITE_SCALE + u_half(rng_u32(R))), TR_SITE_QMAX);\n"
        "        qw[i] = uint(qf);\n"
        "    }\n"
        "    const uint ls = simd_sum(leak), ts = simd_sum(trunc);\n"
        "    if (sl == 0u && ls > 0u) atomic_fetch_add_explicit(&acc[A_LEAKS], ls, memory_order_relaxed);\n"
        "    if (sl == 0u && ts > 0u) atomic_fetch_add_explicit(&acc[A_EVENTS], ts, memory_order_relaxed);\n"
        "    tg_pairs<2>(th, tl, tmp, tid, sl, sg, nsg, part + 4u * tgid);\n"
        "}\n"
        "\n"
        "kernel void tr_keff_final(device const float *part [[buffer(0)]],\n"
        "                          device keff_state *ks [[buffer(1)]],\n"
        "                          device const ulong *pre [[buffer(2)]],\n"
        "                          device const uint *qw [[buffer(3)]],\n"
        "                          device float *gen_out [[buffer(4)]],\n"
        "                          device float *rows [[buffer(5)]],\n"
        "                          device atomic_uint *acc [[buffer(6)]],\n"
        "                          constant tr_gp &p [[buffer(7)]],\n"
        "                          uint tid [[thread_index_in_threadgroup]],\n"
        "                          uint tpg [[threads_per_threadgroup]],\n"
        "                          uint sl [[thread_index_in_simdgroup]],\n"
        "                          uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                          uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float tmp[32u * 4u];\n"
        "    threadgroup float hs[32];\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    float th[2] = {0.0f, 0.0f}, tl[2] = {0.0f, 0.0f};\n"
        "    for (uint t = tid; t < p.count; t += tpg) {\n"
        "        for (uint k = 0u; k < 2u; k++) {\n"
        "            two_add(th[k], tl[k], part[4u * t + 2u * k]);\n"
        "            tl[k] += part[4u * t + 2u * k + 1u];\n"
        "        }\n"
        "    }\n"
        "    const uint nb = min(p.nx, TR_BINS) * min(p.ny, TR_BINS) * min(p.nz, TR_BINS);\n"
        "    const float inv_n = 1.0f / float(p.n);\n"
        "    float h = 0.0f;\n"
        "    for (uint b = tid; b < nb; b += tpg) {\n"
        "        const uint cnt = ks->bins[b];\n"
        "        if (cnt > 0u) {\n"
        "            const float pr = float(cnt) * inv_n;\n"
        "            h -= pr * log2(pr);\n"
        "        }\n"
        "    }\n"
        "    h = simd_sum(h);\n"
        "    if (sl == 0u) hs[sg] = h;\n"
        "    device float *red_out = rows + 4u * p.n_gen;\n"
        "    tg_pairs<2>(th, tl, tmp, tid, sl, sg, nsg, red_out);\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    for (uint b = tid; b < nb; b += tpg) ks->bins[b] = 0u;\n"
        "    if (tid == 0u) {\n"
        "        float hh = 0.0f;\n"
        "        for (uint s = 0u; s < nsg; s++) hh += hs[s];\n"
        "        const float fn = float(p.n);\n"
        "        const float kc = (red_out[0] + red_out[1]) / fn;\n"
        "        const float kt = (red_out[2] + red_out[3]) / fn;\n"
        "        const uint leaks = acc_get(acc, A_LEAKS);\n"
        "        acc_set(acc, A_LEAKS, 0u);\n"
        "        const float lf = float(leaks) / fn;\n"
        "        gen_out[4u * p.gen] = kc;\n"
        "        gen_out[4u * p.gen + 1u] = kt;\n"
        "        gen_out[4u * p.gen + 2u] = hh;\n"
        "        gen_out[4u * p.gen + 3u] = lf;\n"
        "        rows[4u * p.gen] = kc;\n"
        "        rows[4u * p.gen + 1u] = kt;\n"
        "        rows[4u * p.gen + 2u] = hh;\n"
        "        rows[4u * p.gen + 3u] = lf;\n"
        "        uint f = (fin(kc) && fin(kt)) ? 0u : TR_NONFINITE;\n"
        "        atomic_fetch_add_explicit(&acc[A_ITERS], 1u, memory_order_relaxed);\n"
        "        const ulong q = pre[p.n - 1u] + ulong(qw[p.n - 1u]);\n"
        "        ks->total = q;\n"
        "        if (q == 0ul) {\n"
        "            f |= TR_RANGE;\n"
        "        } else {\n"
        "            const uint4 r = philox(uint4(0xFFFFFFFFu, 0u, p.gen, TR_TAG_COMB),\n"
        "                                   uint2(p.key0, p.key1));\n"
        "            const ulong n = ulong(p.n);\n"
        "            ks->step = q / n;\n"
        "            ks->rem = q % n;\n"
        "            ks->off = comb_off(r.x >> 8, ks->step);\n"
        "        }\n"
        "        report(acc, f);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tr_keff_resample(device const float *sites [[buffer(0)]],\n"
        "                             device const ulong *pre [[buffer(1)]],\n"
        "                             device const keff_state *ks [[buffer(2)]],\n"
        "                             device float *next [[buffer(3)]],\n"
        "                             device atomic_uint *acc [[buffer(4)]],\n"
        "                             constant tr_gp &p [[buffer(5)]],\n"
        "                             uint gid [[thread_position_in_grid]],\n"
        "                             uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    for (uint j = gid; j < p.n; j += gsz) {\n"
        "        const ulong t = comb_at(ulong(j), ks->step, ks->rem, ulong(p.n), ks->off);\n"
        "        const uint h = prefix_find(pre, p.n, t);\n"
        "        next[3u * j] = sites[3u * h];\n"
        "        next[3u * j + 1u] = sites[3u * h + 1u];\n"
        "        next[3u * j + 2u] = sites[3u * h + 2u];\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- 4. Discrete ordinates ----\n"
        "\n"
        "// One direction per threadgroup: the hyperplanes i + j + k = pl of its\n"
        "// octant in order, the cells of a plane in parallel. FP is where the three\n"
        "// face planes live: threadgroup memory when they fit, device memory else.\n"
        "template <typename FP, bool TG>\n"
        "static void sn_sweep_run(device const float *sigt, device const float *sigs,\n"
        "                         device const float *q, device const float *phi,\n"
        "                         device atomic_float *phin, device float *psi,\n"
        "                         device float *leak, constant tr_gp &p,\n"
        "                         device const float4 *dirs, FP xf, FP yf, FP zf,\n"
        "                         threadgroup float *tmp, uint tid, uint tgid, uint tpg,\n"
        "                         uint sl, uint sg, uint nsg)\n"
        "{\n"
        "    const uint a = p.a0 + tgid;\n"
        "    const float4 dw = dirs[a];\n"
        "    const uint oct = a / p.per_oct;\n"
        "    const int nx = int(p.nx), ny = int(p.ny), nz = int(p.nz);\n"
        "    const uint cells = p.cells;\n"
        "    const float cf = p.dd != 0u ? 2.0f : 1.0f;\n"
        "    const float cx = fabs(dw.x) * (cf * p.invx);\n"
        "    const float cy = fabs(dw.y) * (cf * p.invy);\n"
        "    const float cz = fabs(dw.z) * (cf * p.invz);\n"
        "    const float cs = cx + (cy + cz);\n"
        "    const uint fsz = p.ny * p.nz + p.nx * p.nz + p.nx * p.ny;\n"
        "    for (uint e = tid; e < fsz; e += tpg) xf[e] = 0.0f;\n"
        "    if (TG) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "    sacc lk[3] = {sacc_zero(), sacc_zero(), sacc_zero()};\n"
        "    const int np = nx + ny + nz - 2;\n"
        "    for (int pl = 0; pl < np; pl++) {\n"
        "        const int kmin = max(0, pl - (nx - 1) - (ny - 1));\n"
        "        const int kmax = min(nz - 1, pl);\n"
        "        const int jmin = max(0, pl - kmax - (nx - 1));\n"
        "        const int jmax = min(ny - 1, pl - kmin);\n"
        "        const uint nj = uint(jmax - jmin + 1);\n"
        "        const uint box = nj * uint(kmax - kmin + 1);\n"
        "        for (uint e = tid; e < box; e += tpg) {\n"
        "            const int jj = jmin + int(e % nj);\n"
        "            const int kk = kmin + int(e / nj);\n"
        "            const int ii = pl - jj - kk;\n"
        "            if (ii < 0 || ii >= nx) continue;\n"
        "            const int ix = (oct & 1u) != 0u ? nx - 1 - ii : ii;\n"
        "            const int jy = (oct & 2u) != 0u ? ny - 1 - jj : jj;\n"
        "            const int kz = (oct & 4u) != 0u ? nz - 1 - kk : kk;\n"
        "            const uint c = (uint(kz) * p.ny + uint(jy)) * p.nx + uint(ix);\n"
        "            const float qv = p.aniso != 0u ? q[a * cells + c] + sigs[c] * phi[c]\n"
        "                                           : fma(sigs[c], phi[c], q[c]);\n"
        "            const uint xi = uint(jj) * p.nz + uint(kk);\n"
        "            const uint yi = uint(ii) * p.nz + uint(kk);\n"
        "            const uint zi = uint(ii) * p.ny + uint(jj);\n"
        "            const float xin = xf[xi], yin = yf[yi], zin = zf[zi];\n"
        "            float num = fma(cx, xin, qv);\n"
        "            num = fma(cy, yin, num);\n"
        "            num = fma(cz, zin, num);\n"
        "            const float ps = num / (sigt[c] + cs);\n"
        "            float xo = ps, yo = ps, zo = ps;\n"
        "            if (p.dd != 0u) {\n"
        "                xo = fma(2.0f, ps, -xin);\n"
        "                yo = fma(2.0f, ps, -yin);\n"
        "                zo = fma(2.0f, ps, -zin);\n"
        "            }\n"
        "            xf[xi] = xo;\n"
        "            yf[yi] = yo;\n"
        "            zf[zi] = zo;\n"
        "            atomic_fetch_add_explicit(&phin[c], dw.w * ps, memory_order_relaxed);\n"
        "            if (p.has_psi != 0u) psi[a * cells + c] = ps;\n"
        "            if (ii == nx - 1) sacc_add(lk[0], xo);\n"
        "            if (jj == ny - 1) sacc_add(lk[1], yo);\n"
        "            if (kk == nz - 1) sacc_add(lk[2], zo);\n"
        "        }\n"
        "        if (TG) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        } else {\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "    tg_saccs<3>(lk, tmp, sl, sg, nsg, leak + 9u * tgid);\n"
        "}\n"
        "\n"
        "kernel void tr_sn_sweep(device const float *sigt [[buffer(0)]],\n"
        "                        device const float *sigs [[buffer(1)]],\n"
        "                        device const float *q [[buffer(2)]],\n"
        "                        device const float *phi [[buffer(3)]],\n"
        "                        device atomic_float *phin [[buffer(4)]],\n"
        "                        device float *psi [[buffer(5)]],\n"
        "                        device float *faces [[buffer(6)]],\n"
        "                        device float *leak [[buffer(7)]],\n"
        "                        device atomic_uint *acc [[buffer(8)]],\n"
        "                        constant tr_gp &p [[buffer(9)]],\n"
        "                        device const float4 *dirs [[buffer(10)]],\n"
        "                        uint tid [[thread_index_in_threadgroup]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint tpg [[threads_per_threadgroup]],\n"
        "                        uint sl [[thread_index_in_simdgroup]],\n"
        "                        uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                        uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float tmp[32u * 9u];\n"
        "    if ((acc_get(acc, A_FLAGS) | acc_get(acc, A_DONE)) != 0u) return;\n"
        "    const uint fsz = p.ny * p.nz + p.nx * p.nz + p.nx * p.ny;\n"
        "    device float *xf = faces + tgid * fsz;\n"
        "    device float *yf = xf + p.ny * p.nz;\n"
        "    device float *zf = yf + p.nx * p.nz;\n"
        "    sn_sweep_run<device float *, false>(sigt, sigs, q, phi, phin, psi, leak, p, dirs,\n"
        "                                        xf, yf, zf, tmp, tid, tgid, tpg, sl, sg, nsg);\n"
        "}\n"
        "\n"
        "kernel void tr_sn_sweep_tg(device const float *sigt [[buffer(0)]],\n"
        "                           device const float *sigs [[buffer(1)]],\n"
        "                           device const float *q [[buffer(2)]],\n"
        "                           device const float *phi [[buffer(3)]],\n"
        "                           device atomic_float *phin [[buffer(4)]],\n"
        "                           device float *psi [[buffer(5)]],\n"
        "                           device float *leak [[buffer(7)]],\n"
        "                           device atomic_uint *acc [[buffer(8)]],\n"
        "                           constant tr_gp &p [[buffer(9)]],\n"
        "                           device const float4 *dirs [[buffer(10)]],\n"
        "                           threadgroup float *faces [[threadgroup(0)]],\n"
        "                           uint tid [[thread_index_in_threadgroup]],\n"
        "                           uint tgid [[threadgroup_position_in_grid]],\n"
        "                           uint tpg [[threads_per_threadgroup]],\n"
        "                           uint sl [[thread_index_in_simdgroup]],\n"
        "                           uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                           uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float tmp[32u * 9u];\n"
        "    if ((acc_get(acc, A_FLAGS) | acc_get(acc, A_DONE)) != 0u) return;\n"
        "    threadgroup float *yf = faces + p.ny * p.nz;\n"
        "    threadgroup float *zf = yf + p.nx * p.nz;\n"
        "    sn_sweep_run<threadgroup float *, true>(sigt, sigs, q, phi, phin, psi, leak, p,\n"
        "                                            dirs, faces, yf, zf, tmp, tid, tgid, tpg,\n"
        "                                            sl, sg, nsg);\n"
        "}\n"
        "\n"
        "kernel void tr_sn_update(device float *phi [[buffer(0)]],\n"
        "                         device float *phin [[buffer(1)]],\n"
        "                         device float *prev [[buffer(2)]],\n"
        "                         device atomic_uint *acc [[buffer(3)]],\n"
        "                         constant tr_gp &p [[buffer(4)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint gsz [[threads_per_grid]],\n"
        "                         uint sl [[thread_index_in_simdgroup]])\n"
        "{\n"
        "    if ((acc_get(acc, A_FLAGS) | acc_get(acc, A_DONE)) != 0u) return;\n"
        "    float dm = 0.0f, pm = 0.0f;\n"
        "    uint f = 0u;\n"
        "    for (uint c = gid; c < p.cells; c += gsz) {\n"
        "        const float nw = phin[c], old = phi[c];\n"
        "        if (p.aux != 0u) prev[c] = old;\n"
        "        phi[c] = nw;\n"
        "        phin[c] = 0.0f;\n"
        "        if (!fin(nw)) f = TR_NONFINITE;\n"
        "        dm = max(dm, fabs(nw - old));\n"
        "        pm = max(pm, fabs(nw));\n"
        "    }\n"
        "    report(acc, f);\n"
        "    dm = simd_max(dm);\n"
        "    pm = simd_max(pm);\n"
        "    if (sl == 0u) {\n"
        "        amax(&acc[A_MAX0], dm);\n"
        "        amax(&acc[A_MAX1], pm);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tr_sn_conv(device atomic_uint *acc [[buffer(0)]],\n"
        "                       constant tr_gp &p [[buffer(1)]])\n"
        "{\n"
        "    if ((acc_get(acc, A_FLAGS) | acc_get(acc, A_DONE)) != 0u) return;\n"
        "    const float dm = as_type<float>(acc_get(acc, A_MAX0));\n"
        "    const float pm = as_type<float>(acc_get(acc, A_MAX1));\n"
        "    acc_set(acc, A_MAX0, 0u);\n"
        "    acc_set(acc, A_MAX1, 0u);\n"
        "    const float res = pm > 0.0f ? dm / pm : 0.0f;\n"
        "    acc_set(acc, A_RES, as_type<uint>(res));\n"
        "    atomic_fetch_add_explicit(&acc[A_ITERS], 1u, memory_order_relaxed);\n"
        "    if (p.tol > 0.0f && dm <= p.tol * pm) acc_set(acc, A_DONE, 1u);\n"
        "}\n"
        "\n"
        "kernel void tr_sn_balance(device const float *sigt [[buffer(0)]],\n"
        "                          device const float *sigs [[buffer(1)]],\n"
        "                          device const float *q [[buffer(2)]],\n"
        "                          device const float *phi [[buffer(3)]],\n"
        "                          device const float *prev [[buffer(4)]],\n"
        "                          device float *part [[buffer(5)]],\n"
        "                          device atomic_uint *acc [[buffer(6)]],\n"
        "                          constant tr_gp &p [[buffer(7)]],\n"
        "                          device const float4 *dirs [[buffer(8)]],\n"
        "                          uint gid [[thread_position_in_grid]],\n"
        "                          uint tgid [[threadgroup_position_in_grid]],\n"
        "                          uint sl [[thread_index_in_simdgroup]],\n"
        "                          uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                          uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float tmp[32u * 9u];\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    sacc s[3] = {sacc_zero(), sacc_zero(), sacc_zero()};\n"
        "    const uint c = gid;\n"
        "    if (c < p.cells) {\n"
        "        sacc_add(s[0], (sigt[c] - sigs[c]) * phi[c]);\n"
        "        float src = 0.0f;\n"
        "        if (p.aniso != 0u) {\n"
        "            for (uint a = 0u; a < p.na; a++) src = fma(dirs[a].w, q[a * p.cells + c], src);\n"
        "        } else {\n"
        "            src = q[c];\n"
        "        }\n"
        "        sacc_add(s[1], src);\n"
        "        sacc_add(s[2], sigs[c] * (prev[c] - phi[c]));\n"
        "    }\n"
        "    tg_saccs<3>(s, tmp, sl, sg, nsg, part + 9u * tgid);\n"
        "}\n"
        "\n"
        "// ---- 5. Flux-limited diffusion ----\n"
        "\n"
        "static inline int fld_nb(constant tr_gp &p, int a, int dir, int3 ijk, uint c)\n"
        "{\n"
        "    const int n = a == 0 ? int(p.nx) : (a == 1 ? int(p.ny) : int(p.nz));\n"
        "    const int stride = a == 0 ? 1 : (a == 1 ? int(p.nx) : int(p.nx * p.ny));\n"
        "    const int v = ijk[a] + dir;\n"
        "    if (v >= 0 && v < n) return int(c) + dir * stride;\n"
        "    if (p.periodic == 0u) return -1;\n"
        "    return int(c) + (dir > 0 ? -(n - 1) : (n - 1)) * stride;\n"
        "}\n"
        "\n"
        "static inline float fld_kappa(uint lim, float scale, float s0, float s1, float e0,\n"
        "                              float e1, float h)\n"
        "{\n"
        "    const float sf = 0.5f * (s0 + s1);\n"
        "    const float ef = 0.5f * (e0 + e1);\n"
        "    const float de = fabs(e1 - e0);\n"
        "    const float gr = (de > 0.0f && ef > 0.0f) ? de / (h * ef) : 0.0f;\n"
        "    float lam;\n"
        "    if (lim == 2u) {\n"
        "        return scale / sqrt(9.0f * sf * sf + gr * gr);\n"
        "    } else if (lim == 1u) {\n"
        "        const float r = gr / sf;\n"
        "        if (r < 0.5f) {\n"
        "            const float r2 = r * r;\n"
        "            lam = 1.0f / 3.0f +\n"
        "                  r2 * (-1.0f / 45.0f +\n"
        "                        r2 * (2.0f / 945.0f + r2 * (-1.0f / 4725.0f + r2 * (2.0f / 93555.0f))));\n"
        "        } else if (r > 20.0f) {\n"
        "            lam = (1.0f - 1.0f / r) / r;\n"
        "        } else {\n"
        "            const float ct = 1.0f + 2.0f / (exp(2.0f * r) - 1.0f);\n"
        "            lam = (ct - 1.0f / r) / r;\n"
        "        }\n"
        "    } else {\n"
        "        lam = 1.0f / 3.0f;\n"
        "    }\n"
        "    return scale * (lam / sf);\n"
        "}\n"
        "\n"
        "static inline int3 cell_ijk(constant tr_gp &p, uint c)\n"
        "{\n"
        "    return int3(int(c % p.nx), int((c / p.nx) % p.ny), int(c / (p.nx * p.ny)));\n"
        "}\n"
        "\n"
        "static inline float fld_lap(constant tr_gp &p, device const float *kap,\n"
        "                            device const float *v, uint c, int3 ijk, thread float &dg)\n"
        "{\n"
        "    float s = 0.0f;\n"
        "    dg = 0.0f;\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        const int up = fld_nb(p, a, 1, ijk, c);\n"
        "        const int dn = fld_nb(p, a, -1, ijk, c);\n"
        "        if (up >= 0) {\n"
        "            const float kf = kap[uint(a) * p.cells + c];\n"
        "            s = fma(kf, v[c] - v[up], s);\n"
        "            dg += kf;\n"
        "        }\n"
        "        if (dn >= 0) {\n"
        "            const float kf = kap[uint(a) * p.cells + uint(dn)];\n"
        "            s = fma(kf, v[c] - v[dn], s);\n"
        "            dg += kf;\n"
        "        }\n"
        "    }\n"
        "    return s;\n"
        "}\n"
        "\n"
        "static inline float fld_diag(constant tr_gp &p, device const float *kap, uint c, int3 ijk)\n"
        "{\n"
        "    float dg = 0.0f;\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        const int up = fld_nb(p, a, 1, ijk, c);\n"
        "        const int dn = fld_nb(p, a, -1, ijk, c);\n"
        "        if (up >= 0) dg += kap[uint(a) * p.cells + c];\n"
        "        if (dn >= 0) dg += kap[uint(a) * p.cells + uint(dn)];\n"
        "    }\n"
        "    return dg;\n"
        "}\n"
        "\n"
        "kernel void tr_fld_coef(device const float *e [[buffer(0)]],\n"
        "                        device const float *sa [[buffer(1)]],\n"
        "                        device const float *sg [[buffer(2)]],\n"
        "                        device const float *q [[buffer(3)]],\n"
        "                        device float *kap [[buffer(4)]],\n"
        "                        device atomic_uint *acc [[buffer(5)]],\n"
        "                        constant tr_gp &p [[buffer(6)]],\n"
        "                        uint2 gid [[thread_position_in_grid]],\n"
        "                        uint2 tgp [[threadgroup_position_in_grid]],\n"
        "                        uint sl [[thread_index_in_simdgroup]])\n"
        "{\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    const uint g = tgp.y, c = gid.x;\n"
        "    float mx = 0.0f;\n"
        "    uint f = 0u;\n"
        "    if (c < p.cells) {\n"
        "        const uint o = g * p.cells;\n"
        "        const int3 ijk = cell_ijk(p, c);\n"
        "        const float cd[3] = {p.cdx, p.cdy, p.cdz};\n"
        "        const float h[3] = {p.dx, p.dy, p.dz};\n"
        "        for (int ax = 0; ax < 3; ax++) {\n"
        "            const int up = fld_nb(p, ax, 1, ijk, c);\n"
        "            float kv = 0.0f;\n"
        "            if (up >= 0) {\n"
        "                kv = fld_kappa(p.lim, cd[ax], sg[o + c], sg[o + uint(up)], e[o + c],\n"
        "                               e[o + uint(up)], h[ax]);\n"
        "                if (!(kv <= TR_FLD_MAX_KAPPA)) f |= TR_RANGE;\n"
        "            }\n"
        "            kap[3u * o + uint(ax) * p.cells + c] = kv;\n"
        "        }\n"
        "        if (!(p.dtc * sa[o + c] <= TR_FLD_MAX_KAPPA)) f |= TR_RANGE;\n"
        "        mx = p.has_q != 0u ? fma(p.dt, q[o + c], e[o + c]) : e[o + c];\n"
        "    }\n"
        "    report(acc, f);\n"
        "    mx = simd_max(mx);\n"
        "    if (sl == 0u) amax(&acc[A_GMAX + g], mx);\n"
        "}\n"
        "\n"
        "kernel void tr_fld_scale(device fld_state *fs [[buffer(0)]],\n"
        "                         device uint *args [[buffer(1)]],\n"
        "                         device atomic_uint *acc [[buffer(2)]],\n"
        "                         constant tr_gp &p [[buffer(3)]])\n"
        "{\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) {\n"
        "        for (uint k = 0u; k < 6u; k++) args[k] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    for (uint g = 0u; g < p.G; g++) {\n"
        "        fs->scal[g] = as_type<float>(acc_get(acc, A_GMAX + g));\n"
        "        acc_set(acc, A_GMAX + g, 0u);\n"
        "        fs->active[g] = 1u;\n"
        "    }\n"
        "    args[0] = p.ntg;\n"
        "    args[1] = p.G;\n"
        "    args[2] = 1u;\n"
        "    args[3] = 1u;\n"
        "    args[4] = 1u;\n"
        "    args[5] = 1u;\n"
        "}\n"
        "\n"
        "kernel void tr_fld_vec(device float *e [[buffer(0)]],\n"
        "                       device const float *sa [[buffer(1)]],\n"
        "                       device const float *q [[buffer(2)]],\n"
        "                       device const float *kap [[buffer(3)]],\n"
        "                       device float *vec [[buffer(4)]],\n"
        "                       device const fld_state *fs [[buffer(5)]],\n"
        "                       device float *part [[buffer(6)]],\n"
        "                       device atomic_uint *acc [[buffer(7)]],\n"
        "                       constant tr_gp &p [[buffer(8)]],\n"
        "                       uint2 gid [[thread_position_in_grid]],\n"
        "                       uint2 tgp [[threadgroup_position_in_grid]],\n"
        "                       uint tid [[thread_index_in_threadgroup]],\n"
        "                       uint sl [[thread_index_in_simdgroup]],\n"
        "                       uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                       uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float tmp[32u * 4u];\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    const uint g = tgp.y;\n"
        "    const uint mode = p.mode;\n"
        "    if (mode >= 2u && mode <= 4u && fs->active[g] == 0u) return;\n"
        "    const uint gc = p.G * p.cells, o = g * p.cells, c = gid.x;\n"
        "    device float *x = vec + o;\n"
        "    device float *r = vec + gc + o;\n"
        "    device float *z = vec + 2u * gc + o;\n"
        "    device float *pv = vec + 3u * gc + o;\n"
        "    device float *ap = vec + 4u * gc + o;\n"
        "    device const float *kp = kap + 3u * o;\n"
        "    const float s = fs->scal[g];\n"
        "    const float inv_s = s > 0.0f ? 1.0f / s : 0.0f;\n"
        "    float th[2] = {0.0f, 0.0f}, tl[2] = {0.0f, 0.0f};\n"
        "    if (c < p.cells) {\n"
        "        const int3 ijk = cell_ijk(p, c);\n"
        "        const float dtcs = p.dtc * sa[o + c];\n"
        "        if (mode == 0u) {\n"
        "            x[c] = e[o + c] * inv_s;\n"
        "        } else if (mode == 1u) {\n"
        "            const float bb = (p.has_q != 0u ? fma(p.dt, q[o + c], e[o + c]) : e[o + c]) * inv_s;\n"
        "            float dg;\n"
        "            const float lx = fld_lap(p, kp, x, c, ijk, dg);\n"
        "            const float dia = 1.0f + dtcs + dg;\n"
        "            const float rv = bb - ((1.0f + dtcs) * x[c] + lx);\n"
        "            r[c] = rv;\n"
        "            z[c] = rv / dia;\n"
        "            pv[c] = z[c];\n"
        "            two_add(th[0], tl[0], rv * z[c]);\n"
        "            two_add(th[1], tl[1], bb * bb / dia);\n"
        "        } else if (mode == 2u) {\n"
        "            float dg;\n"
        "            const float lp = fld_lap(p, kp, pv, c, ijk, dg);\n"
        "            ap[c] = (1.0f + dtcs) * pv[c] + lp;\n"
        "            two_add(th[0], tl[0], pv[c] * ap[c]);\n"
        "        } else if (mode == 3u) {\n"
        "            const float al = fs->alpha[g];\n"
        "            x[c] = fma(al, pv[c], x[c]);\n"
        "            r[c] = fma(-al, ap[c], r[c]);\n"
        "            z[c] = r[c] / (1.0f + dtcs + fld_diag(p, kp, c, ijk));\n"
        "            two_add(th[0], tl[0], r[c] * z[c]);\n"
        "        } else if (mode == 4u) {\n"
        "            pv[c] = fma(fs->beta[g], pv[c], z[c]);\n"
        "        } else {\n"
        "            const float sx = s * x[c];\n"
        "            if (!fin(sx)) report(acc, TR_NONFINITE);\n"
        "            e[o + c] = sx > 0.0f ? sx : 0.0f;\n"
        "        }\n"
        "    }\n"
        "    if (mode >= 1u && mode <= 3u) {\n"
        "        tg_pairs<2>(th, tl, tmp, tid, sl, sg, nsg, part + 4u * (g * p.ntg + tgp.x));\n"
        "    }\n"
        "}\n"
        "\n"
        "// One threadgroup: mode 0 starts the PCG of every group, 1 sets alpha, 2\n"
        "// sets beta and retires converged groups, 3 records the step's residual,\n"
        "// its iteration count, and whether a group ran out of iterations.\n"
        "kernel void tr_fld_scalar(device float *part [[buffer(0)]],\n"
        "                          device fld_state *fs [[buffer(1)]],\n"
        "                          device uint *args [[buffer(2)]],\n"
        "                          device atomic_uint *acc [[buffer(3)]],\n"
        "                          constant tr_gp &p [[buffer(4)]],\n"
        "                          uint tid [[thread_index_in_threadgroup]],\n"
        "                          uint tpg [[threads_per_threadgroup]],\n"
        "                          uint sl [[thread_index_in_simdgroup]],\n"
        "                          uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                          uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float tmp[32u * 32u];\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    const uint mode = p.mode;\n"
        "    if (mode == 3u) {\n"
        "        if (tid == 0u) {\n"
        "            float worst = 0.0f;\n"
        "            uint open = 0u;\n"
        "            for (uint g = 0u; g < p.G; g++) {\n"
        "                if (fs->scal[g] > 0.0f && fs->bn[g] > 0.0f) {\n"
        "                    worst = max(worst, sqrt(max(fs->rz[g], 0.0f) / fs->bn[g]));\n"
        "                }\n"
        "                open |= fs->active[g];\n"
        "            }\n"
        "            acc_set(acc, A_RES, as_type<uint>(worst));\n"
        "            const uint its = acc_get(acc, A_ITERS) - acc_get(acc, A_FIT0);\n"
        "            atomic_fetch_max_explicit(&acc[A_ITMAX], its, memory_order_relaxed);\n"
        "            if (open != 0u) atomic_fetch_add_explicit(&acc[A_EVENTS], 1u, memory_order_relaxed);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float th[16], tl[16];\n"
        "    for (uint k = 0u; k < 16u; k++) {\n"
        "        th[k] = 0.0f;\n"
        "        tl[k] = 0.0f;\n"
        "    }\n"
        "    for (uint g = 0u; g < p.G; g++) {\n"
        "        if (mode != 0u && fs->active[g] == 0u) continue;\n"
        "        for (uint t = tid; t < p.ntg; t += tpg) {\n"
        "            device const float *q = part + 4u * (g * p.ntg + t);\n"
        "            two_add(th[2u * g], tl[2u * g], q[0]);\n"
        "            tl[2u * g] += q[1];\n"
        "            two_add(th[2u * g + 1u], tl[2u * g + 1u], q[2]);\n"
        "            tl[2u * g + 1u] += q[3];\n"
        "        }\n"
        "    }\n"
        "    tg_pairs<16>(th, tl, tmp, tid, sl, sg, nsg, part + 4u * p.G * p.ntg);\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (tid != 0u) return;\n"
        "    device const float *sums = part + 4u * p.G * p.ntg;\n"
        "    const float tol2 = p.tol * p.tol;\n"
        "    uint any = 0u;\n"
        "    for (uint g = 0u; g < p.G; g++) {\n"
        "        const float d0 = sums[4u * g] + sums[4u * g + 1u];\n"
        "        const float d1 = sums[4u * g + 2u] + sums[4u * g + 3u];\n"
        "        if (mode == 0u) {\n"
        "            fs->rz[g] = d0;\n"
        "            fs->bn[g] = d1;\n"
        "            fs->active[g] = (fs->scal[g] > 0.0f && d0 > tol2 * d1) ? 1u : 0u;\n"
        "        } else if (fs->active[g] != 0u) {\n"
        "            if (mode == 1u) {\n"
        "                fs->alpha[g] = d0 > 0.0f ? fs->rz[g] / d0 : 0.0f;\n"
        "            } else {\n"
        "                fs->beta[g] = fs->rz[g] > 0.0f ? d0 / fs->rz[g] : 0.0f;\n"
        "                fs->rz[g] = d0;\n"
        "                if (!(d0 > tol2 * fs->bn[g]) || !(fs->alpha[g] > 0.0f)) fs->active[g] = 0u;\n"
        "            }\n"
        "        }\n"
        "        any |= fs->active[g];\n"
        "    }\n"
        "    if (mode == 0u) acc_set(acc, A_FIT0, acc_get(acc, A_ITERS));\n"
        "    if (mode == 2u) atomic_fetch_add_explicit(&acc[A_ITERS], 1u, memory_order_relaxed);\n"
        "    if (mode != 1u) {\n"
        "        args[0] = any != 0u ? p.ntg : 0u;\n"
        "        args[3] = any != 0u ? 1u : 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void tr_fld_flux(device const float *e [[buffer(0)]],\n"
        "                        device const float *sg [[buffer(1)]],\n"
        "                        device float *flux [[buffer(2)]],\n"
        "                        device atomic_uint *acc [[buffer(3)]],\n"
        "                        constant tr_gp &p [[buffer(4)]],\n"
        "                        uint2 gid [[thread_position_in_grid]],\n"
        "                        uint2 tgp [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    if (acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    const uint g = tgp.y, c = gid.x;\n"
        "    if (c >= p.cells) return;\n"
        "    const uint o = g * p.cells;\n"
        "    const int3 ijk = cell_ijk(p, c);\n"
        "    const float ch[3] = {p.chx, p.chy, p.chz};\n"
        "    const float h[3] = {p.dx, p.dy, p.dz};\n"
        "    uint f = 0u;\n"
        "    for (int ax = 0; ax < 3; ax++) {\n"
        "        const int up = fld_nb(p, ax, 1, ijk, c);\n"
        "        float fv = 0.0f;\n"
        "        if (up >= 0) {\n"
        "            const float dh = fld_kappa(p.lim, ch[ax], sg[o + c], sg[o + uint(up)], e[o + c],\n"
        "                                       e[o + uint(up)], h[ax]);\n"
        "            fv = -dh * (e[o + uint(up)] - e[o + c]);\n"
        "            if (!fin(fv)) f |= TR_NONFINITE;\n"
        "        }\n"
        "        flux[3u * o + uint(ax) * p.cells + c] = fv;\n"
        "    }\n"
        "    if (f != 0u) report(acc, f);\n"
        "}\n"
        "\n"
        "kernel void tr_sum_cells(device const float *v [[buffer(0)]],\n"
        "                         device float *part [[buffer(1)]],\n"
        "                         device atomic_uint *acc [[buffer(2)]],\n"
        "                         constant tr_gp &p [[buffer(3)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint tgid [[threadgroup_position_in_grid]],\n"
        "                         uint sl [[thread_index_in_simdgroup]],\n"
        "                         uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                         uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float tmp[32u * 3u];\n"
        "    if (p.mode != 0u && acc_get(acc, A_FLAGS) != 0u) return;\n"
        "    sacc s[1] = {sacc_zero()};\n"
        "    if (gid < p.count) sacc_add(s[0], v[gid]);\n"
        "    tg_saccs<1>(s, tmp, sl, sg, nsg, part + 3u * tgid);\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-device shader and pipeline cache
// ---------------------------------------------------------------------------

enum {
    P_CHECK, P_ZERO, P_COPY, P_FIN, P_SCAN32, P_SCAN64, P_SCANADD,
    P_RAY, P_EMIT, P_COMB, P_PHOTON, P_PAIRS,
    P_KSETUP, P_KCHECK, P_KBINS, P_KTRACK, P_KFINAL, P_KRESAMPLE,
    P_SWEEP, P_SNUPD, P_SNCONV, P_SNBAL,
    P_FCOEF, P_FSCALE, P_FVEC, P_FSCALAR, P_FFLUX, P_SUMC, P_ADD, P_SWEEPTG,
    P_NUM
};

static const char *const g_tr_pso_names[P_NUM] = {
    "tr_check",       "tr_zero_u32",    "tr_copy_u32",   "tr_finalize",
    "tr_scan_u32",    "tr_scan_u64",    "tr_scan_add",   "tr_ray",
    "tr_emit_levels", "tr_comb_setup",  "tr_photon",     "tr_pairs_final",
    "tr_keff_setup",  "tr_keff_check",  "tr_keff_bins",  "tr_keff_track",
    "tr_keff_final",  "tr_keff_resample", "tr_sn_sweep", "tr_sn_update",
    "tr_sn_conv",     "tr_sn_balance",  "tr_fld_coef",   "tr_fld_scale",
    "tr_fld_vec",     "tr_fld_scalar",  "tr_fld_flux",   "tr_sum_cells",
    "tr_add_f32",     "tr_sn_sweep_tg"};

typedef struct tr_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[P_NUM];
    struct tr_gpu_cache *next;
} tr_gpu_cache;

static pthread_mutex_t g_tr_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static tr_gpu_cache *g_tr_cache_head = NULL;

static void clear_tr_cache(tr_gpu_cache *n)
{
    n->dev = nil;
    n->lib = nil;
    for (int i = 0; i < P_NUM; i++) n->pso[i] = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            const char *name, char *msg,
                                            size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    if (fn == nil) {
        if (msg != NULL && msz > 0u && msg[0] == '\0') {
            snprintf(msg, msz, "missing Metal kernel %s", name);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msz > 0u && msg[0] == '\0') {
        snprintf(msg, msz, "PSO build failed for %s: %s", name,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static tr_gpu_cache *get_tr_gpu_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_tr_cache_lock);
    for (tr_gpu_cache *c = g_tr_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_tr_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:tr_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_tr_cache_lock);
        return NULL;
    }
    tr_gpu_cache *n = (tr_gpu_cache *)calloc(1u, sizeof(tr_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating transport GPU cache");
        pthread_mutex_unlock(&g_tr_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    int ok = 1;
    for (int i = 0; i < P_NUM && ok; i++) {
        n->pso[i] = make_pso(dev, lib, g_tr_pso_names[i], msg, msz);
        ok = n->pso[i] != nil;
    }
    if (!ok) {
        clear_tr_cache(n);
        free(n);
        pthread_mutex_unlock(&g_tr_cache_lock);
        return NULL;
    }
    n->next = g_tr_cache_head;
    g_tr_cache_head = n;
    pthread_mutex_unlock(&g_tr_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent scratch pool (no completion handlers)
// ---------------------------------------------------------------------------

enum {
    SC_ACC = 0,  // flags, counters, maxima, convergence state
    SC_SINK = 1, // private writable sink for absent outputs
    SC_A = 2,    // partials / sites / face fluxes / coefficients
    SC_B = 3,    // levels / weights / directions / PCG vectors
    SC_C = 4,    // prefixes / previous iterate / PCG state
    SC_D = 5,    // scan block sums / indirect arguments
    SC_E = 6,    // comb state / next sites / PCG partials
    SC_F = 7,    // k-eigenvalue state / flux low parts / saved E
    SC_G = 8,    // k-eigenvalue partials
    SC_PRIV_COUNT = 9
};

enum { SH_STAT = 0, SH_PART = 1, SH_AUX = 2, SH_COUNT = 3 };

typedef struct tr_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} tr_need;

@interface BmTransportScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmTransportScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmTransportScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] = nil;
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

static int ensure_sh(BmTransportScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] = nil;
        sc->_sh[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

static int sc_prepare(BmTransportScratch *sc, id<MTLDevice> dev,
                      const tr_need *need)
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need->priv[i] > 0u && !ensure_priv(sc, dev, i, need->priv[i])) {
            return 0;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        if (need->sh[i] > 0u && !ensure_sh(sc, dev, i, need->sh[i])) return 0;
    }
    return 1;
}

// Slots stay in the pool while the GPU may still use them, so a command
// buffer that does not retain its references never sees one freed; idle
// slots beyond TR_POOL_KEEP are dropped.
@interface BmTransportScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmTransportScratch *> *_slots;
}
- (BmTransportScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmTransportScratch *)sc;
@end

@implementation BmTransportScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmTransportScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmTransportScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmTransportScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmTransportScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmTransportScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    [_slots addObject:sc];
    NSUInteger i = 0u;
    while (_slots.count > TR_POOL_KEEP && i < _slots.count) {
        BmTransportScratch *cand = _slots[i];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            [_slots removeObjectAtIndex:i];
        } else {
            i++;
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine lifecycle and the shape-keyed adaptive split
// ---------------------------------------------------------------------------

enum { OP_RAY = 0, OP_MC = 1, OP_SN = 2, OP_COUNT = 3 };
enum { PLAN_SPLIT = 0, PLAN_GPU = 1, PLAN_CPU = 2, PLAN_COUNT = 3 };

typedef struct tr_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double wall[PLAN_COUNT];
    double recent[PLAN_COUNT][TR_HETERO_RECENT];
    uint32_t nrecent[PLAN_COUNT];
    double cpu_alone_ns;
    uint32_t plan;
    uint32_t ph;
} tr_hetero_state;

// PCG iterations a synchronous diffusion call encodes per step, per shape.
typedef struct tr_fld_budget {
    uint64_t key;
    uint32_t iters;
} tr_fld_budget;

struct bm_gpu_transport {
    bm_transport_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    tr_gpu_cache *cache;
    BmTransportScratch *sync_scratch;
    BmTransportScratchPool *encode_pool;
    float user_split_frac;
    tr_hetero_state hetero[OP_COUNT];
    tr_fld_budget fld_budget[TR_FLD_BUDGETS];
    float *host_tmp;
    size_t host_tmp_cap;
    pthread_mutex_t lock;
};

static pthread_mutex_t g_transport_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static tr_gpu_cache *lazy_cache_build(bm_gpu_transport *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    tr_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_transport_build_lock);
    if (c->cache == NULL) {
        tr_gpu_cache *built = get_tr_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    tr_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_transport_build_lock);
    return out;
}

static tr_gpu_cache *lazy_cache_get(const bm_gpu_transport *ctx_in)
{
    return lazy_cache_build((bm_gpu_transport *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_transport *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + TR_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_transport *eng,
                                        id<MTLCommandBuffer> cb,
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

static bm_status summary_status(uint32_t code)
{
    if (code == 1u) return BM_ERR_NONFINITE;
    if (code == 2u) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * TR_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = TR_HETERO_RATE_WEIGHT * cur +
                (1.0 - TR_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > TR_HETERO_OH_CAP_NS) ns = TR_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

// A plan's call time is the fastest of its last TR_HETERO_RECENT timed
// calls (fresh drops the older ones): a GPU waking from idle slows a call
// or two, not the plan, and a slowdown counts once it lasts that long.
static void plan_sample(tr_hetero_state *tr, uint32_t plan, uint64_t ns,
                        int fresh)
{
    if (fresh) tr->nrecent[plan] = 0u;
    tr->recent[plan][tr->nrecent[plan] % TR_HETERO_RECENT] = (double)ns;
    tr->nrecent[plan]++;
    const uint32_t k = tr->nrecent[plan] < TR_HETERO_RECENT
                           ? tr->nrecent[plan]
                           : TR_HETERO_RECENT;
    double m = tr->recent[plan][0];
    for (uint32_t i = 1u; i < k; i++) {
        if (tr->recent[plan][i] < m) m = tr->recent[plan][i];
    }
    tr->wall[plan] = m;
}

// Every window of TR_HETERO_WINDOW_CALLS calls on one shape: the first 4 run
// the split (the first of them waits for GPU timestamps and refits the
// rates), the next 8 the GPU alone, the next 4 the CPU alone when its last
// time or its rate puts it within reach of the faster of the other two, and
// the rest the plan with the lowest call time. The CPU alone competes only
// in a window that timed it, and its last time ages by TR_HETERO_CPU_AGE in
// every window that does not.
static int hetero_cpu_worth_probing(const tr_hetero_state *tr, double work)
{
    if (tr->plan == PLAN_CPU) return 1;
    const double a = tr->wall[PLAN_SPLIT], b = tr->wall[PLAN_GPU];
    const double best = (b > 0.0 && (a <= 0.0 || b < a)) ? b : a;
    if (best <= 0.0) return 0;
    if (tr->cpu_alone_ns > 0.0 &&
        tr->cpu_alone_ns <= TR_HETERO_CPU_PROBE * best) {
        return 1;
    }
    if (tr->cpu_rate <= 0.0) return 0;
    const double bound = tr->cpu_alone_ns > 0.0 ? TR_HETERO_CPU_PROBE
                                                : TR_HETERO_CPU_GUESS;
    return work / tr->cpu_rate <= bound * best;
}

static int hetero_plan_for_call(const bm_gpu_transport *eng, int op,
                                uint64_t key, double work)
{
    if (eng->user_split_frac > 0.0f) return PLAN_SPLIT;
    const tr_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return PLAN_SPLIT;
    const uint32_t ph = tr->ph;
    const uint32_t gpu_end = TR_HETERO_SPLIT_CALLS + TR_HETERO_GPU_CALLS;
    if (ph < TR_HETERO_SPLIT_CALLS) return PLAN_SPLIT;
    if (ph < gpu_end) return PLAN_GPU;
    if (ph < gpu_end + TR_HETERO_CPU_CALLS &&
        hetero_cpu_worth_probing(tr, work)) {
        return PLAN_CPU;
    }
    return (int)tr->plan;
}

static void hetero_pick_plan(tr_hetero_state *tr)
{
    uint32_t best = tr->plan;
    if (tr->wall[best] <= 0.0) {
        for (uint32_t k = 0u; k < PLAN_COUNT; k++) {
            if (tr->wall[k] > 0.0 &&
                (tr->wall[best] <= 0.0 || tr->wall[k] < tr->wall[best])) {
                best = k;
            }
        }
        if (tr->wall[best] <= 0.0) return;
    }
    for (uint32_t k = 0u; k < PLAN_COUNT; k++) {
        if (tr->wall[k] > 0.0 &&
            tr->wall[k] < TR_HETERO_PLAN_MARGIN * tr->wall[best]) {
            best = k;
        }
    }
    tr->plan = best;
}

static void hetero_next_call(tr_hetero_state *tr)
{
    tr->calls++;
    tr->ph++;
    tr->recal = 0u;
    if (tr->ph < TR_HETERO_WINDOW_CALLS) return;
    tr->ph = 0u;
    tr->recal = 1u;
    if (tr->plan != PLAN_CPU) {
        tr->wall[PLAN_CPU] = 0.0;
        tr->nrecent[PLAN_CPU] = 0u;
        tr->cpu_alone_ns *= TR_HETERO_CPU_AGE;
    }
}

static void hetero_record_plan(bm_gpu_transport *eng, int op, uint64_t key,
                               int plan, uint64_t wall_ns)
{
    tr_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    // A probe's first half also pays for leaving the plan before it (and
    // gives a GPU time to raise its clock), so only its second half is
    // timed, and it starts the plan's record afresh.
    const uint32_t ph = tr->ph;
    const uint32_t start = TR_HETERO_SPLIT_CALLS +
                           (plan == PLAN_CPU ? TR_HETERO_GPU_CALLS : 0u);
    const uint32_t settle = (plan == PLAN_CPU ? TR_HETERO_CPU_CALLS
                                              : TR_HETERO_GPU_CALLS) / 2u;
    if (ph < start || ph >= start + settle) {
        plan_sample(tr, (uint32_t)plan, wall_ns, ph == start + settle);
        if (plan == PLAN_CPU) tr->cpu_alone_ns = tr->wall[PLAN_CPU];
        hetero_pick_plan(tr);
    }
    hetero_next_call(tr);
}

static int want_hetero_cal_wait(bm_gpu_transport *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    tr_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls == 0u || tr->recal != 0u) ? 1 : 0;
}

static double hetero_choose_frac(bm_gpu_transport *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    tr_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) {
                tr->gpu_frac = TR_HETERO_MIN_FRAC;
                return TR_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < TR_HETERO_MIN_FRAC) f = TR_HETERO_MIN_FRAC;
        if (f > TR_HETERO_MAX_FRAC) f = TR_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= TR_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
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
        if (d > 0.0 && d < (double)TR_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_transport *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts, int record_wall, uint64_t wall_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    tr_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    if (record_wall) {
        plan_sample(tr, PLAN_SPLIT, wall_ns, tr->ph <= 1u);
        hetero_pick_plan(tr);
    }
    hetero_next_call(tr);
}

// GPU item count: a multiple of align in [align, total - align], or 0 when
// total is too small to split.
static uint32_t compute_aligned_gpu_count(uint32_t total, uint64_t align,
                                          double frac)
{
    if (align == 0ull) align = 1ull;
    if ((uint64_t)total < 2ull * align) return 0u;
    const uint64_t max_gpu = (((uint64_t)total - 1ull) / align) * align;
    uint64_t g = f64_to_u64_nearest((double)total * frac);
    g = ((g + align / 2ull) / align) * align;
    if (g < align) g = align;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_transport_mode resolve_mode(bm_gpu_transport *eng, int any_priv,
                                      uint64_t work)
{
    if (eng->mode == BM_TRANSPORT_CPU) return BM_TRANSPORT_CPU;
    if (eng->mode == BM_TRANSPORT_GPU) return BM_TRANSPORT_GPU;
    if (eng->mode == BM_TRANSPORT_HETERO) return BM_TRANSPORT_HETERO;
    if (any_priv) return BM_TRANSPORT_GPU;
    if (work < TR_AUTO_GPU_MIN_WORK) return BM_TRANSPORT_CPU;
    return BM_TRANSPORT_GPU;
}

bm_status bm_gpu_transport_create(void *device, void *queue,
                                  bm_transport_mode mode,
                                  bm_gpu_transport **out, char *message,
                                  size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid bm_gpu_transport_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "queue.device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create MTLCommandQueue");
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmTransportScratch *sync_sc = [[BmTransportScratch alloc] init];
        BmTransportScratchPool *pool = [[BmTransportScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_transport *eng =
            (bm_gpu_transport *)calloc(1u, sizeof(bm_gpu_transport));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_TRANSPORT_CPU && mode != BM_TRANSPORT_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_transport_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_transport_free(bm_gpu_transport *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        free(ctx->host_tmp);
        ctx->host_tmp = NULL;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_transport_set_split(bm_gpu_transport *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// Host scratch for the CPU share of a whole-machine call (lock held).
static float *host_tmp(bm_gpu_transport *ctx, size_t floats)
{
    const size_t bytes = (floats > 16u ? floats : 16u) * sizeof(float);
    if (ctx->host_tmp_cap < bytes) {
        float *np = (float *)realloc(ctx->host_tmp, bytes);
        if (np == NULL) return NULL;
        ctx->host_tmp = np;
        ctx->host_tmp_cap = bytes;
    }
    return ctx->host_tmp;
}

// ---------------------------------------------------------------------------
// Encoding helpers. Every op checks pipeline limits before it opens an
// encoder; the dispatches of one compute encoder run in order.
// ---------------------------------------------------------------------------

static void need_base(tr_need *need)
{
    memset(need, 0, sizeof *need);
    need->priv[SC_ACC] = TR_ACC_WORDS * 4u;
    need->priv[SC_SINK] = 64u;
    need->sh[SH_STAT] = TR_SUM_BYTES;
}

static int all_fit(tr_gpu_cache *c, const int *idx, int n)
{
    for (int i = 0; i < n; i++) {
        if (!check_tg_fit(c->pso[idx[i]], 32u)) return 0;
    }
    return 1;
}

static uint32_t width_of(tr_gpu_cache *c, int idx, uint32_t pref)
{
    return tg_width(c->pso[idx], pref);
}

// Grid-stride dispatch of at most TR_GRID_CAP threads.
static void enc_grid(id<MTLComputeCommandEncoder> enc,
                     id<MTLComputePipelineState> pso, uint64_t count)
{
    const uint32_t w = tg_width(pso, TR_EW_TG);
    uint64_t t = count < TR_GRID_CAP ? count : TR_GRID_CAP;
    if (t == 0u) t = 1u;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)t, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(w, 1u, 1u)];
}

static void enc_groups(id<MTLComputeCommandEncoder> enc, uint32_t groups,
                       uint32_t gy, uint32_t w)
{
    [enc dispatchThreadgroups:MTLSizeMake(groups, gy, 1u)
        threadsPerThreadgroup:MTLSizeMake(w, 1u, 1u)];
}

static void enc_one(id<MTLComputeCommandEncoder> enc)
{
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void enc_zero(id<MTLComputeCommandEncoder> enc, tr_gpu_cache *c,
                     id<MTLBuffer> buf, size_t off, uint32_t words)
{
    if (words == 0u) return;
    [enc setComputePipelineState:c->pso[P_ZERO]];
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBytes:&words length:sizeof words atIndex:1u];
    enc_grid(enc, c->pso[P_ZERO], words);
}

static void enc_copy(id<MTLComputeCommandEncoder> enc, tr_gpu_cache *c,
                     id<MTLBuffer> src, size_t so, id<MTLBuffer> dst,
                     size_t dof, uint32_t words)
{
    if (words == 0u) return;
    [enc setComputePipelineState:c->pso[P_COPY]];
    [enc setBuffer:src offset:so atIndex:0u];
    [enc setBuffer:dst offset:dof atIndex:1u];
    [enc setBytes:&words length:sizeof words atIndex:2u];
    enc_grid(enc, c->pso[P_COPY], words);
}

// count records stride floats apart; fields checked against lo/hi; mode 1
// medium sums and emission maximum, mode 2 v <= w.
static void enc_check(id<MTLComputeCommandEncoder> enc, tr_gpu_cache *c,
                      BmTransportScratch *sc, id<MTLBuffer> buf, size_t off,
                      uint32_t count, uint32_t stride, uint32_t fields,
                      const float *lo, const float *hi, uint32_t mode,
                      float maj, id<MTLBuffer> wbuf, size_t woff)
{
    if (count == 0u) return;
    tr_gp gp;
    memset(&gp, 0, sizeof gp);
    gp.count = count;
    gp.stride = stride;
    gp.fields = fields;
    gp.mode = mode;
    gp.maj = maj;
    float *l = &gp.lo0, *h = &gp.hi0;
    for (uint32_t q = 0u; q < fields; q++) {
        l[q] = lo[q];
        h[q] = hi[q];
    }
    [enc setComputePipelineState:c->pso[P_CHECK]];
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:1u];
    [enc setBytes:&gp length:sizeof gp atIndex:2u];
    [enc setBuffer:(wbuf != nil ? wbuf : buf)
            offset:(wbuf != nil ? woff : off)
           atIndex:3u];
    enc_grid(enc, c->pso[P_CHECK], count);
}

static void enc_check1(id<MTLComputeCommandEncoder> enc, tr_gpu_cache *c,
                       BmTransportScratch *sc, id<MTLBuffer> buf, size_t off,
                       uint32_t count, float lo, float hi)
{
    enc_check(enc, c, sc, buf, off, count, 1u, 1u, &lo, &hi, 0u, 0.0f, nil,
              0u);
}

static void enc_fin(id<MTLComputeCommandEncoder> enc, tr_gpu_cache *c,
                    BmTransportScratch *sc, id<MTLBuffer> sum, size_t so,
                    uint32_t items)
{
    if (sum == nil) return;
    tr_gp gp;
    memset(&gp, 0, sizeof gp);
    gp.count = items;
    [enc setComputePipelineState:c->pso[P_FIN]];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:0u];
    [enc setBuffer:sum offset:so atIndex:1u];
    [enc setBytes:&gp length:sizeof gp atIndex:2u];
    enc_one(enc);
}

static uint32_t scan_width(tr_gpu_cache *c)
{
    const uint32_t a = width_of(c, P_SCAN32, TR_BIG_TG);
    const uint32_t b = width_of(c, P_SCAN64, TR_BIG_TG);
    return a < b ? a : b;
}

// 64-bit words of block sums a scan of count values needs.
static size_t scan_sums_words(tr_gpu_cache *c, uint32_t count)
{
    const uint32_t B = 4u * scan_width(c);
    size_t total = 0u;
    uint32_t n = count > 0u ? count : 1u;
    do {
        n = div_up(n, B);
        total += n;
    } while (n > 1u);
    return total;
}

// Exclusive 64-bit prefix of count uint32 values: per-block scans, the
// block sums scanned recursively, then added back level by level.
static void enc_scan(id<MTLComputeCommandEncoder> enc, tr_gpu_cache *c,
                     id<MTLBuffer> src, size_t so, uint32_t count,
                     id<MTLBuffer> dst, id<MTLBuffer> sums)
{
    if (count == 0u) return;
    const uint32_t W = scan_width(c), B = 4u * W;
    size_t off[8];
    uint32_t cnt[8];
    int L = 0;
    cnt[0] = count;
    off[1] = 0u;
    cnt[1] = div_up(count, B);
    [enc setComputePipelineState:c->pso[P_SCAN32]];
    [enc setBuffer:src offset:so atIndex:0u];
    [enc setBuffer:dst offset:0u atIndex:1u];
    [enc setBuffer:sums offset:0u atIndex:2u];
    [enc setBytes:&count length:sizeof count atIndex:3u];
    enc_groups(enc, cnt[1], 1u, W);
    L = 1;
    while (cnt[L] > 1u && L < 7) {
        off[L + 1] = off[L] + (size_t)cnt[L] * 8u;
        cnt[L + 1] = div_up(cnt[L], B);
        [enc setComputePipelineState:c->pso[P_SCAN64]];
        [enc setBuffer:sums offset:off[L] atIndex:0u];
        [enc setBuffer:sums offset:off[L + 1] atIndex:1u];
        [enc setBytes:&cnt[L] length:sizeof cnt[L] atIndex:2u];
        enc_groups(enc, cnt[L + 1], 1u, W);
        L++;
    }
    for (int k = L - 2; k >= 0; k--) {
        const uint32_t cb[2] = {cnt[k], B};
        [enc setComputePipelineState:c->pso[P_SCANADD]];
        if (k == 0) {
            [enc setBuffer:dst offset:0u atIndex:0u];
        } else {
            [enc setBuffer:sums offset:off[k] atIndex:0u];
        }
        [enc setBuffer:sums offset:off[k + 1] atIndex:1u];
        [enc setBytes:cb length:sizeof cb atIndex:2u];
        enc_grid(enc, c->pso[P_SCANADD], cnt[k]);
    }
}

// A buffer slot: buffer, byte offset, and the bytes the op touches.
typedef struct mref {
    __unsafe_unretained id<MTLBuffer> b;
    size_t off, len;
} mref;

static inline mref mr(id<MTLBuffer> b, size_t off, size_t len)
{
    mref r = {b, off, len};
    return r;
}

static inline int ref_ok(mref r)
{
    return r.b == nil || check_range(r.b, r.off, r.len);
}

static inline int ref_req(mref r) { return check_range(r.b, r.off, r.len); }

static inline int ref_same(mref a, mref b)
{
    return a.b != nil && a.b == b.b && a.off == b.off && a.len == b.len;
}

// Every output pair is disjoint, and an output meets an input only as the
// exact in-place pair same[o] (an input index, or -1).
static bm_status check_alias(const mref *outs, const int *same, int no,
                             const mref *ins, int ni)
{
    for (int o = 0; o < no; o++) {
        for (int q = o + 1; q < no; q++) {
            if (bufs_overlap(outs[o].b, outs[o].off, outs[o].len, outs[q].b,
                             outs[q].off, outs[q].len)) {
                return BM_ERR_ARG;
            }
        }
        for (int i = 0; i < ni; i++) {
            if (!bufs_overlap(outs[o].b, outs[o].off, outs[o].len, ins[i].b,
                              ins[i].off, ins[i].len)) {
                continue;
            }
            if (same != NULL && same[o] == i && ref_same(outs[o], ins[i])) {
                continue;
            }
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

static inline const float *fptr(id<MTLBuffer> b)
{
    return b != nil ? (const float *)b.contents : NULL;
}

static inline float *fptr_w(id<MTLBuffer> b)
{
    return b != nil ? (float *)b.contents : NULL;
}

static inline const float *fptr_at(mref r)
{
    return r.b != nil ? (const float *)((const uint8_t *)r.b.contents + r.off)
                      : NULL;
}

static inline float *fptr_wat(mref r)
{
    return r.b != nil ? (float *)((uint8_t *)r.b.contents + r.off) : NULL;
}

// ---------------------------------------------------------------------------
// 1. Ray optical depth
// ---------------------------------------------------------------------------

typedef struct ray_args {
    mref rays, sig, out;
} ray_args;

static void gp_ray(tr_gp *gp, const bm_transport_ray_params *p)
{
    memset(gp, 0, sizeof *gp);
    gp_geo(gp, &p->grid);
    gp_seed(gp, p->seed);
    gp->flags = p->flags;
    const int track = (p->flags & BM_TRANSPORT_RAY_TRACK) != 0u;
    gp->maj = track ? p->sigma_major : 1.0f;
    gp->inv_maj = 1.0f / gp->maj;
}

static uint32_t ray_groups(tr_gpu_cache *c, uint32_t rays)
{
    return div_up(rays > 0u ? rays : 1u, width_of(c, P_RAY, TR_RED_TG));
}

static void need_ray(tr_gpu_cache *c, tr_need *need, uint32_t rays, int stats)
{
    need_base(need);
    if (stats) need->sh[SH_PART] = (size_t)ray_groups(c, rays) * 9u * 4u;
}

static bm_status ray_core(bm_gpu_transport *ctx, id<MTLCommandBuffer> cb,
                          BmTransportScratch *sc, uint32_t n, uint32_t i1,
                          const ray_args *a, const bm_transport_ray_params *p,
                          int stats, id<MTLBuffer> sum, size_t so)
{
    tr_gpu_cache *c = lazy_cache_get(ctx);
    const int need_psos[] = {P_ZERO, P_CHECK, P_RAY, P_FIN};
    if (!all_fit(c, need_psos, 4)) return BM_ERR_METAL;
    tr_gp gp;
    gp_ray(&gp, p);
    gp.n = n;
    gp.i0 = 0u;
    gp.i1 = i1;
    gp.stats = stats ? 1u : 0u;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, TR_ACC_WORDS);
    const int track = (p->flags & BM_TRANSPORT_RAY_TRACK) != 0u;
    enc_check1(enc, c, sc, a->sig.b, a->sig.off, gp.cells, 0.0f,
               track ? p->sigma_major : BM_TRANSPORT_MAX_SIGMA);
    if (i1 > 0u) {
        const uint32_t w = width_of(c, P_RAY, TR_RED_TG);
        [enc setComputePipelineState:c->pso[P_RAY]];
        [enc setBuffer:a->rays.b offset:a->rays.off atIndex:0u];
        [enc setBuffer:a->sig.b offset:a->sig.off atIndex:1u];
        [enc setBuffer:a->out.b offset:a->out.off atIndex:2u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:3u];
        [enc setBuffer:(stats ? sc->_sh[SH_PART] : sc->_priv[SC_SINK])
                offset:0u
               atIndex:4u];
        [enc setBytes:&gp length:sizeof gp atIndex:5u];
        enc_groups(enc, div_up(i1, w), 1u, w);
    }
    enc_fin(enc, c, sc, sum, so, i1);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Monte Carlo photon transport
// ---------------------------------------------------------------------------

typedef struct mc_args {
    mref med, flux, tally;
} mc_args;

static uint32_t photon_groups(tr_gpu_cache *c, uint32_t photons)
{
    return div_up(photons > 0u ? photons : 1u,
                  width_of(c, P_PHOTON, TR_RED_TG));
}

static void need_mc(tr_gpu_cache *c, tr_need *need, uint32_t photons,
                    const bm_transport_mc_params *p, int stats)
{
    need_base(need);
    const size_t cells = cells_of(&p->grid);
    need->priv[SC_A] = (size_t)photon_groups(c, photons) * 16u * 4u;
    need->priv[SC_F] = cells * 4u;
    if (p->source_kind == BM_TRANSPORT_SOURCE_VOLUME) {
        need->priv[SC_B] = cells * 4u;
        need->priv[SC_C] = cells * 8u;
        need->priv[SC_D] = scan_sums_words(c, (uint32_t)cells) * 8u;
        need->priv[SC_E] = 4u * 8u;
    }
    if (stats) need->sh[SH_PART] = 16u * 4u;
}

static void gp_mc(tr_gp *gp, const bm_transport_mc_params *p, uint32_t n)
{
    memset(gp, 0, sizeof *gp);
    gp_geo(gp, &p->grid);
    gp_seed(gp, p->seed);
    gp->n = n;
    gp->flags = p->flags;
    gp->kind = (uint32_t)p->source_kind;
    gp->max_events = p->max_events;
    gp->maj = p->sigma_major;
    gp->inv_maj = 1.0f / p->sigma_major;
    gp->w0 = n > 0u ? (float)((double)p->power / (double)n) : 0.0f;
    gp->w_rr = p->rr_weight > 0.0f ? p->rr_weight * gp->w0 : 0.0f;
    gp->srcx = p->source[0];
    gp->srcy = p->source[1];
    gp->srcz = p->source[2];
    gp->detx = p->detector[0];
    gp->dety = p->detector[1];
    gp->detz = p->detector[2];
    if (p->source_kind == BM_TRANSPORT_SOURCE_BEAM) {
        const float *v = p->beam_dir;
        const float m = fmaxf(fabsf(v[0]), fmaxf(fabsf(v[1]), fabsf(v[2])));
        const float x = v[0] / m, y = v[1] / m, z = v[2] / m;
        const float inv = 1.0f / sqrtf(x * x + y * y + z * z);
        gp->bmx = x * inv;
        gp->bmy = y * inv;
        gp->bmz = z * inv;
    }
    gp->x24 = philox_x0(0u, 0u, 0u, TR_TAG_COMB, (uint32_t)p->seed,
                        (uint32_t)(p->seed >> 32)) >>
              8;
}

// Photons [0, i1) of n: flux (zeroed first) and tally from the GPU share.
static bm_status mc_core(bm_gpu_transport *ctx, id<MTLCommandBuffer> cb,
                         BmTransportScratch *sc, uint32_t n, uint32_t i1,
                         const mc_args *a, const bm_transport_mc_params *p,
                         int stats, id<MTLBuffer> sum, size_t so)
{
    tr_gpu_cache *c = lazy_cache_get(ctx);
    const int need_psos[] = {P_ZERO, P_CHECK, P_EMIT, P_SCAN32, P_SCAN64,
                             P_SCANADD, P_COMB, P_PHOTON, P_PAIRS, P_COPY,
                             P_FIN, P_ADD};
    if (!all_fit(c, need_psos, 12)) return BM_ERR_METAL;
    tr_gp gp;
    gp_mc(&gp, p, n);
    gp.i0 = 0u;
    gp.i1 = i1;
    const uint32_t cells = gp.cells;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, TR_ACC_WORDS);
    const float lo[4] = {0.0f, 0.0f, -TR_G_MAX, 0.0f};
    const float hi[4] = {BM_TRANSPORT_MAX_SIGMA, BM_TRANSPORT_MAX_SIGMA,
                         TR_G_MAX, BM_TRANSPORT_MAX_VALUE};
    enc_check(enc, c, sc, a->med.b, a->med.off, cells, 4u, 4u, lo, hi, 1u,
              p->sigma_major, nil, 0u);
    const int volume = p->source_kind == BM_TRANSPORT_SOURCE_VOLUME;
    if (volume && i1 > 0u) {
        [enc setComputePipelineState:c->pso[P_EMIT]];
        [enc setBuffer:a->med.b offset:a->med.off atIndex:0u];
        [enc setBuffer:sc->_priv[SC_B] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:2u];
        [enc setBytes:&gp length:sizeof gp atIndex:3u];
        enc_grid(enc, c->pso[P_EMIT], cells);
        enc_scan(enc, c, sc->_priv[SC_B], 0u, cells, sc->_priv[SC_C],
                 sc->_priv[SC_D]);
        tr_gp cg = gp;
        cg.count = cells;
        [enc setComputePipelineState:c->pso[P_COMB]];
        [enc setBuffer:sc->_priv[SC_C] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SC_B] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SC_E] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:3u];
        [enc setBytes:&cg length:sizeof cg atIndex:4u];
        enc_one(enc);
    }
    enc_zero(enc, c, a->flux.b, a->flux.off, cells);
    enc_zero(enc, c, sc->_priv[SC_F], 0u, cells);
    uint32_t groups = 0u;
    if (i1 > 0u) {
        const uint32_t w = width_of(c, P_PHOTON, TR_RED_TG);
        groups = div_up(i1, w);
        [enc setComputePipelineState:c->pso[P_PHOTON]];
        [enc setBuffer:a->med.b offset:a->med.off atIndex:0u];
        [enc setBuffer:a->flux.b offset:a->flux.off atIndex:1u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SC_A] offset:0u atIndex:3u];
        [enc setBuffer:(volume ? sc->_priv[SC_C] : sc->_priv[SC_SINK])
                offset:0u
               atIndex:4u];
        [enc setBuffer:(volume ? sc->_priv[SC_E] : sc->_priv[SC_SINK])
                offset:0u
               atIndex:5u];
        [enc setBytes:&gp length:sizeof gp atIndex:6u];
        [enc setBuffer:sc->_priv[SC_F] offset:0u atIndex:7u];
        enc_groups(enc, groups, 1u, w);
        [enc setComputePipelineState:c->pso[P_ADD]];
        [enc setBuffer:sc->_priv[SC_F] offset:0u atIndex:0u];
        [enc setBuffer:a->flux.b offset:a->flux.off atIndex:1u];
        [enc setBytes:&cells length:sizeof cells atIndex:2u];
        enc_grid(enc, c->pso[P_ADD], cells);
    }
    tr_gp fg = gp;
    fg.count = groups;
    [enc setComputePipelineState:c->pso[P_PAIRS]];
    [enc setBuffer:sc->_priv[SC_A] offset:0u atIndex:0u];
    [enc setBuffer:a->tally.b offset:a->tally.off atIndex:1u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:2u];
    [enc setBytes:&fg length:sizeof fg atIndex:3u];
    enc_groups(enc, 1u, 1u, width_of(c, P_PAIRS, TR_RED_TG));
    enc_check1(enc, c, sc, a->flux.b, a->flux.off, cells, -FLT_MAX, FLT_MAX);
    if (stats) {
        enc_copy(enc, c, a->tally.b, a->tally.off, sc->_sh[SH_PART], 0u,
                 BM_TRANSPORT_TALLY_FLOATS);
    }
    enc_fin(enc, c, sc, sum, so, i1);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. Monte Carlo k-eigenvalue
// ---------------------------------------------------------------------------

typedef struct keff_args {
    mref mat, xs, src, gen;
} keff_args;

static uint32_t keff_groups(tr_gpu_cache *c, uint32_t n)
{
    return div_up(n, width_of(c, P_KTRACK, TR_RED_TG));
}

static void need_keff(tr_gpu_cache *c, tr_need *need, uint32_t n,
                      const bm_transport_keff_params *p)
{
    need_base(need);
    need->priv[SC_A] = (size_t)n * 12u;
    need->priv[SC_B] = (size_t)n * 4u;
    need->priv[SC_C] = (size_t)n * 8u;
    need->priv[SC_D] = scan_sums_words(c, n) * 8u;
    need->priv[SC_E] = (size_t)n * 12u;
    need->priv[SC_F] = TR_KEFF_STATE_BYTES;
    need->priv[SC_G] = (size_t)keff_groups(c, n) * 16u;
    need->sh[SH_AUX] = ((size_t)p->n_gen * 4u + 4u) * 4u;
}

static bm_status keff_core(bm_gpu_transport *ctx, id<MTLCommandBuffer> cb,
                           BmTransportScratch *sc, uint32_t n,
                           const keff_args *a,
                           const bm_transport_keff_params *p,
                           id<MTLBuffer> sum, size_t so)
{
    tr_gpu_cache *c = lazy_cache_get(ctx);
    const int need_psos[] = {P_ZERO, P_KSETUP, P_KCHECK, P_KBINS, P_KTRACK,
                             P_SCAN32, P_SCAN64, P_SCANADD, P_KFINAL,
                             P_KRESAMPLE, P_COPY, P_FIN};
    if (!all_fit(c, need_psos, 12)) return BM_ERR_METAL;
    tr_gp gp;
    memset(&gp, 0, sizeof gp);
    gp_geo(&gp, &p->grid);
    gp_seed(&gp, p->seed);
    gp.n = n;
    gp.G = p->n_groups;
    gp.row = 3u * p->n_groups + p->n_groups * p->n_groups;
    gp.nmat = p->n_materials;
    gp.reflect = p->bc == BM_TRANSPORT_REFLECT ? 1u : 0u;
    gp.n_gen = p->n_gen;
    const uint32_t groups = keff_groups(c, n);
    gp.count = groups;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    enc_zero(enc, c, acc, 0u, TR_ACC_WORDS);
    [enc setComputePipelineState:c->pso[P_KSETUP]];
    [enc setBuffer:a->xs.b offset:a->xs.off atIndex:0u];
    [enc setBuffer:sc->_priv[SC_F] offset:0u atIndex:1u];
    [enc setBuffer:acc offset:0u atIndex:2u];
    [enc setBytes:&gp length:sizeof gp atIndex:3u];
    enc_groups(enc, 1u, 1u, width_of(c, P_KSETUP, TR_RED_TG));
    for (uint32_t mode = 0u; mode < 2u; mode++) {
        tr_gp kg = gp;
        kg.mode = mode;
        [enc setComputePipelineState:c->pso[P_KCHECK]];
        [enc setBuffer:a->mat.b offset:a->mat.off atIndex:0u];
        [enc setBuffer:a->src.b offset:a->src.off atIndex:1u];
        [enc setBuffer:acc offset:0u atIndex:2u];
        [enc setBytes:&kg length:sizeof kg atIndex:3u];
        enc_grid(enc, c->pso[P_KCHECK], mode == 0u ? gp.cells : n);
    }
    const uint32_t wt = width_of(c, P_KTRACK, TR_RED_TG);
    for (uint32_t g = 0u; g < p->n_gen; g++) {
        id<MTLBuffer> cur = (g & 1u) == 0u ? a->src.b : sc->_priv[SC_E];
        const size_t co = (g & 1u) == 0u ? a->src.off : 0u;
        id<MTLBuffer> nxt = (g & 1u) == 0u ? sc->_priv[SC_E] : a->src.b;
        const size_t no = (g & 1u) == 0u ? 0u : a->src.off;
        tr_gp kg = gp;
        kg.gen = g;
        [enc setComputePipelineState:c->pso[P_KBINS]];
        [enc setBuffer:cur offset:co atIndex:0u];
        [enc setBuffer:sc->_priv[SC_F] offset:0u atIndex:1u];
        [enc setBuffer:acc offset:0u atIndex:2u];
        [enc setBytes:&kg length:sizeof kg atIndex:3u];
        enc_grid(enc, c->pso[P_KBINS], n);
        [enc setComputePipelineState:c->pso[P_KTRACK]];
        [enc setBuffer:a->mat.b offset:a->mat.off atIndex:0u];
        [enc setBuffer:a->xs.b offset:a->xs.off atIndex:1u];
        [enc setBuffer:cur offset:co atIndex:2u];
        [enc setBuffer:sc->_priv[SC_A] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[SC_B] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[SC_F] offset:0u atIndex:5u];
        [enc setBuffer:acc offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[SC_G] offset:0u atIndex:7u];
        [enc setBytes:&kg length:sizeof kg atIndex:8u];
        enc_groups(enc, groups, 1u, wt);
        enc_scan(enc, c, sc->_priv[SC_B], 0u, n, sc->_priv[SC_C],
                 sc->_priv[SC_D]);
        [enc setComputePipelineState:c->pso[P_KFINAL]];
        [enc setBuffer:sc->_priv[SC_G] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SC_F] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SC_C] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SC_B] offset:0u atIndex:3u];
        [enc setBuffer:a->gen.b offset:a->gen.off atIndex:4u];
        [enc setBuffer:sc->_sh[SH_AUX] offset:0u atIndex:5u];
        [enc setBuffer:acc offset:0u atIndex:6u];
        [enc setBytes:&kg length:sizeof kg atIndex:7u];
        enc_groups(enc, 1u, 1u, width_of(c, P_KFINAL, TR_RED_TG));
        [enc setComputePipelineState:c->pso[P_KRESAMPLE]];
        [enc setBuffer:sc->_priv[SC_A] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SC_C] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SC_F] offset:0u atIndex:2u];
        [enc setBuffer:nxt offset:no atIndex:3u];
        [enc setBuffer:acc offset:0u atIndex:4u];
        [enc setBytes:&kg length:sizeof kg atIndex:5u];
        enc_grid(enc, c->pso[P_KRESAMPLE], n);
    }
    if ((p->n_gen & 1u) != 0u) {
        enc_copy(enc, c, sc->_priv[SC_E], 0u, a->src.b, a->src.off, 3u * n);
    }
    enc_fin(enc, c, sc, sum, so, n);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. Discrete ordinates
// ---------------------------------------------------------------------------

typedef struct sn_args {
    mref sigt, sigs, q, phi, psi;
} sn_args;

typedef struct sn_quad {
    float dirs[4u * BM_TRANSPORT_MAX_ANGLES];
    uint32_t na;
} sn_quad;

static size_t sn_face_floats(const bm_transport_grid *g)
{
    return (size_t)g->ny * g->nz + (size_t)g->nx * g->nz +
           (size_t)g->nx * g->ny;
}

static uint32_t sn_bal_groups(tr_gpu_cache *c, uint32_t cells)
{
    return div_up(cells, width_of(c, P_SNBAL, TR_RED_TG));
}

static void gp_sn(tr_gp *gp, const bm_transport_sn_params *p,
                  const sn_quad *qd)
{
    memset(gp, 0, sizeof *gp);
    gp_geo(gp, &p->grid);
    gp->per_oct = qd->na / 8u;
    gp->na = qd->na;
    gp->dd = p->scheme == BM_TRANSPORT_SN_DD ? 1u : 0u;
    gp->aniso = (p->flags & BM_TRANSPORT_SN_ANISO) != 0u ? 1u : 0u;
    gp->tol = p->tol;
}

static void need_sn(tr_gpu_cache *c, tr_need *need,
                    const bm_transport_sn_params *p, uint32_t gpu_angles,
                    int stats, int shared_phin)
{
    need_base(need);
    const size_t cells = cells_of(&p->grid);
    if (shared_phin) {
        need->sh[SH_AUX] = cells * 4u;
    } else {
        need->priv[SC_A] = cells * 4u;
    }
    need->priv[SC_B] = (size_t)gpu_angles * sn_face_floats(&p->grid) * 4u;
    if (stats) need->priv[SC_C] = cells * 4u;
    need->sh[SH_PART] =
        ((size_t)gpu_angles * 9u +
         (size_t)sn_bal_groups(c, (uint32_t)cells) * 9u) * 4u;
}

static void enc_sweep(id<MTLComputeCommandEncoder> enc, tr_gpu_cache *c,
                      BmTransportScratch *sc, const sn_args *a,
                      const tr_gp *gp, id<MTLBuffer> phin, size_t pno,
                      const sn_quad *qd)
{
    const size_t fbytes =
        ((size_t)gp->ny * gp->nz + (size_t)gp->nx * gp->nz +
         (size_t)gp->nx * gp->ny) * 4u;
    const size_t fpad = (fbytes + 15u) & ~(size_t)15u;
    id<MTLComputePipelineState> tgp = c->pso[P_SWEEPTG];
    const int in_tg =
        tgp != nil && check_tg_fit(tgp, 32u) &&
        tgp.staticThreadgroupMemoryLength + fpad <=
            c->dev.maxThreadgroupMemoryLength;
    const int idx = in_tg ? P_SWEEPTG : P_SWEEP;
    [enc setComputePipelineState:c->pso[idx]];
    if (in_tg) [enc setThreadgroupMemoryLength:fpad atIndex:0u];
    [enc setBuffer:a->sigt.b offset:a->sigt.off atIndex:0u];
    [enc setBuffer:a->sigs.b offset:a->sigs.off atIndex:1u];
    [enc setBuffer:a->q.b offset:a->q.off atIndex:2u];
    [enc setBuffer:a->phi.b offset:a->phi.off atIndex:3u];
    [enc setBuffer:phin offset:pno atIndex:4u];
    [enc setBuffer:(a->psi.b != nil ? a->psi.b : sc->_priv[SC_SINK])
            offset:(a->psi.b != nil ? a->psi.off : 0u)
           atIndex:5u];
    [enc setBuffer:sc->_priv[SC_B] offset:0u atIndex:6u];
    [enc setBuffer:sc->_sh[SH_PART] offset:0u atIndex:7u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:8u];
    [enc setBytes:gp length:sizeof *gp atIndex:9u];
    [enc setBytes:qd->dirs length:(size_t)qd->na * 16u atIndex:10u];
    enc_groups(enc, gp->a1 - gp->a0, 1u, width_of(c, idx, TR_BIG_TG));
}

static void enc_sn_check(id<MTLComputeCommandEncoder> enc, tr_gpu_cache *c,
                         BmTransportScratch *sc, const sn_args *a,
                         const tr_gp *gp)
{
    const uint32_t cells = gp->cells;
    const float ms = BM_TRANSPORT_MAX_SIGMA, mv = BM_TRANSPORT_MAX_VALUE;
    const float z = 0.0f, nmv = -BM_TRANSPORT_MAX_VALUE;
    enc_check1(enc, c, sc, a->sigt.b, a->sigt.off, cells, 0.0f, ms);
    enc_check(enc, c, sc, a->sigs.b, a->sigs.off, cells, 1u, 1u, &z, &ms, 2u,
              0.0f, a->sigt.b, a->sigt.off);
    enc_check1(enc, c, sc, a->q.b, a->q.off,
               gp->aniso != 0u ? cells * gp->na : cells, nmv, mv);
    enc_check1(enc, c, sc, a->phi.b, a->phi.off, cells, nmv, mv);
}

// The whole source iteration on the GPU.
static bm_status sn_core(bm_gpu_transport *ctx, id<MTLCommandBuffer> cb,
                         BmTransportScratch *sc, const sn_args *a,
                         const bm_transport_sn_params *p, const sn_quad *qd,
                         int stats, id<MTLBuffer> sum, size_t so)
{
    tr_gpu_cache *c = lazy_cache_get(ctx);
    const int need_psos[] = {P_ZERO, P_CHECK, P_SWEEP, P_SNUPD, P_SNCONV,
                             P_SNBAL, P_FIN};
    if (!all_fit(c, need_psos, 7)) return BM_ERR_METAL;
    tr_gp gp;
    gp_sn(&gp, p, qd);
    gp.a0 = 0u;
    gp.a1 = qd->na;
    gp.has_psi = a->psi.b != nil ? 1u : 0u;
    gp.aux = stats ? 1u : 0u;
    const uint32_t cells = gp.cells;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    enc_zero(enc, c, acc, 0u, TR_ACC_WORDS);
    enc_sn_check(enc, c, sc, a, &gp);
    enc_zero(enc, c, sc->_priv[SC_A], 0u, cells);
    id<MTLBuffer> prev = stats ? sc->_priv[SC_C] : sc->_priv[SC_SINK];
    for (uint32_t it = 0u; it < p->n_iters; it++) {
        enc_sweep(enc, c, sc, a, &gp, sc->_priv[SC_A], 0u, qd);
        [enc setComputePipelineState:c->pso[P_SNUPD]];
        [enc setBuffer:a->phi.b offset:a->phi.off atIndex:0u];
        [enc setBuffer:sc->_priv[SC_A] offset:0u atIndex:1u];
        [enc setBuffer:prev offset:0u atIndex:2u];
        [enc setBuffer:acc offset:0u atIndex:3u];
        [enc setBytes:&gp length:sizeof gp atIndex:4u];
        enc_grid(enc, c->pso[P_SNUPD], cells);
        [enc setComputePipelineState:c->pso[P_SNCONV]];
        [enc setBuffer:acc offset:0u atIndex:0u];
        [enc setBytes:&gp length:sizeof gp atIndex:1u];
        enc_one(enc);
    }
    if (stats) {
        const uint32_t w = width_of(c, P_SNBAL, TR_RED_TG);
        [enc setComputePipelineState:c->pso[P_SNBAL]];
        [enc setBuffer:a->sigt.b offset:a->sigt.off atIndex:0u];
        [enc setBuffer:a->sigs.b offset:a->sigs.off atIndex:1u];
        [enc setBuffer:a->q.b offset:a->q.off atIndex:2u];
        [enc setBuffer:a->phi.b offset:a->phi.off atIndex:3u];
        [enc setBuffer:prev offset:0u atIndex:4u];
        [enc setBuffer:sc->_sh[SH_PART]
                offset:(size_t)qd->na * 9u * 4u
               atIndex:5u];
        [enc setBuffer:acc offset:0u atIndex:6u];
        [enc setBytes:&gp length:sizeof gp atIndex:7u];
        [enc setBytes:qd->dirs length:(size_t)qd->na * 16u atIndex:8u];
        enc_groups(enc, div_up(cells, w), 1u, w);
    }
    enc_fin(enc, c, sc, sum, so, cells);
    [enc endEncoding];
    return BM_OK;
}

// Wall outflow of directions [a0, a1) from their threadgroup partials.
static double sn_leak_sum(const float *part, const sn_quad *qd, uint32_t a0,
                          uint32_t a1, const bm_transport_grid *g)
{
    const double ax = (double)g->dy * g->dz, ay = (double)g->dx * g->dz;
    const double az = (double)g->dx * g->dy;
    double s = 0.0;
    for (uint32_t a = a0; a < a1; a++) {
        const float *pp = part + 9u * (a - a0);
        const float *d = qd->dirs + 4u * a;
        s += (double)d[3] * (fabs((double)d[0]) * ax * sacc_value(pp) +
                             fabs((double)d[1]) * ay * sacc_value(pp + 3) +
                             fabs((double)d[2]) * az * sacc_value(pp + 6));
    }
    return s;
}

// ---------------------------------------------------------------------------
// 5. Flux-limited diffusion
// ---------------------------------------------------------------------------

typedef struct fld_args {
    mref e, sa, st, q, flux;
} fld_args;

static uint32_t fld_groups(tr_gpu_cache *c, uint32_t cells)
{
    return div_up(cells, width_of(c, P_FVEC, TR_RED_TG));
}

static uint32_t sum_groups(tr_gpu_cache *c, uint32_t count)
{
    return div_up(count > 0u ? count : 1u, width_of(c, P_SUMC, TR_RED_TG));
}

// Diffusion call options: FLD_SAVE copies e aside before the steps,
// FLD_RESTORE copies it back first, and FLD_EXPORT copies out the most PCG
// iterations any step took.
enum { FLD_PLAIN = 0, FLD_SAVE = 1, FLD_RESTORE = 2, FLD_EXPORT = 4 };

static void need_fld(tr_gpu_cache *c, tr_need *need,
                     const bm_transport_fld_params *p, int stats, int spec)
{
    need_base(need);
    const size_t cells = cells_of(&p->grid), gc = cells * p->n_groups;
    const uint32_t ntg = fld_groups(c, (uint32_t)cells);
    need->priv[SC_A] = 3u * gc * 4u;
    need->priv[SC_B] = 5u * gc * 4u;
    need->priv[SC_C] = TR_FLD_STATE_BYTES;
    need->priv[SC_D] = 6u * 4u;
    need->priv[SC_E] = ((size_t)4u * p->n_groups * ntg + 32u) * 4u;
    if (stats) {
        need->sh[SH_PART] = (size_t)2u * sum_groups(c, (uint32_t)gc) * 3u * 4u;
    }
    if ((spec & (FLD_SAVE | FLD_RESTORE)) != 0) need->priv[SC_F] = gc * 4u;
    if ((spec & FLD_EXPORT) != 0) need->sh[SH_AUX] = 16u;
}

static void enc_sum_cells(id<MTLComputeCommandEncoder> enc, tr_gpu_cache *c,
                          BmTransportScratch *sc, id<MTLBuffer> v, size_t vo,
                          uint32_t count, size_t part_off, uint32_t mode)
{
    tr_gp gp;
    memset(&gp, 0, sizeof gp);
    gp.count = count;
    gp.mode = mode;
    const uint32_t w = width_of(c, P_SUMC, TR_RED_TG);
    [enc setComputePipelineState:c->pso[P_SUMC]];
    [enc setBuffer:v offset:vo atIndex:0u];
    [enc setBuffer:sc->_sh[SH_PART] offset:part_off atIndex:1u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:2u];
    [enc setBytes:&gp length:sizeof gp atIndex:3u];
    enc_groups(enc, sum_groups(c, count), 1u, w);
}

static bm_status fld_core(bm_gpu_transport *ctx, id<MTLCommandBuffer> cb,
                          BmTransportScratch *sc, const fld_args *a,
                          const bm_transport_fld_params *p, int stats,
                          id<MTLBuffer> sum, size_t so, uint32_t iters,
                          int spec)
{
    tr_gpu_cache *c = lazy_cache_get(ctx);
    const int need_psos[] = {P_ZERO, P_CHECK, P_FCOEF, P_FSCALE, P_FVEC,
                             P_FSCALAR, P_FFLUX, P_SUMC, P_FIN};
    if (!all_fit(c, need_psos, 9)) return BM_ERR_METAL;
    const size_t ebytes = cells_of(&p->grid) * p->n_groups * 4u;
    if ((spec & (FLD_SAVE | FLD_RESTORE)) != 0) {
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (bl == nil) return BM_ERR_METAL;
        if ((spec & FLD_SAVE) != 0) {
            [bl copyFromBuffer:a->e.b sourceOffset:a->e.off
                      toBuffer:sc->_priv[SC_F] destinationOffset:0u
                          size:ebytes];
        } else {
            [bl copyFromBuffer:sc->_priv[SC_F] sourceOffset:0u
                      toBuffer:a->e.b destinationOffset:a->e.off
                          size:ebytes];
        }
        [bl endEncoding];
    }
    tr_gp gp;
    memset(&gp, 0, sizeof gp);
    gp_geo(&gp, &p->grid);
    const uint32_t cells = gp.cells, G = p->n_groups, gc = cells * G;
    const uint32_t w = width_of(c, P_FVEC, TR_RED_TG);
    const uint32_t ntg = div_up(cells, w);
    gp.G = G;
    gp.ntg = ntg;
    gp.lim = (uint32_t)p->limiter;
    gp.periodic = p->bc == BM_TRANSPORT_PERIODIC ? 1u : 0u;
    gp.has_q = a->q.b != nil ? 1u : 0u;
    gp.c = p->c;
    gp.dt = p->dt;
    gp.dtc = p->dt * p->c;
    gp.tol = p->tol;
    const double dtc = (double)p->dt * p->c;
    const double h[3] = {p->grid.dx, p->grid.dy, p->grid.dz};
    float *cd = &gp.cdx, *ch = &gp.chx;
    for (int ax = 0; ax < 3; ax++) {
        cd[ax] = (float)(dtc / (h[ax] * h[ax]));
        ch[ax] = (float)((double)p->c / h[ax]);
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    id<MTLBuffer> qb = a->q.b != nil ? a->q.b : sc->_priv[SC_SINK];
    const size_t qo = a->q.b != nil ? a->q.off : 0u;
    enc_zero(enc, c, acc, 0u, TR_ACC_WORDS);
    enc_zero(enc, c, sc->_priv[SC_D], 0u, 6u);
    const float z = 0.0f, mv = BM_TRANSPORT_MAX_VALUE;
    const float ms = BM_TRANSPORT_MAX_SIGMA, smin = TR_FLD_MIN_SIGMA;
    enc_check1(enc, c, sc, a->e.b, a->e.off, gc, 0.0f, mv);
    enc_check(enc, c, sc, a->sa.b, a->sa.off, gc, 1u, 1u, &z, &ms, 2u, 0.0f,
              a->st.b, a->st.off);
    enc_check1(enc, c, sc, a->st.b, a->st.off, gc, smin, ms);
    if (a->q.b != nil) enc_check1(enc, c, sc, a->q.b, a->q.off, gc, 0.0f, mv);
    const uint32_t ns = sum_groups(c, gc);
    if (stats) enc_sum_cells(enc, c, sc, a->e.b, a->e.off, gc, 0u, 1u);
    id<MTLBuffer> fs = sc->_priv[SC_C], args = sc->_priv[SC_D];
    id<MTLBuffer> part = sc->_priv[SC_E];
    const uint32_t ws = width_of(c, P_FSCALAR, TR_RED_TG);
#define FLD_VEC(MODE, INDIRECT)                                                \
    do {                                                                       \
        tr_gp vg = gp;                                                         \
        vg.mode = (MODE);                                                      \
        [enc setComputePipelineState:c->pso[P_FVEC]];                          \
        [enc setBuffer:a->e.b offset:a->e.off atIndex:0u];                     \
        [enc setBuffer:a->sa.b offset:a->sa.off atIndex:1u];                   \
        [enc setBuffer:qb offset:qo atIndex:2u];                               \
        [enc setBuffer:sc->_priv[SC_A] offset:0u atIndex:3u];                  \
        [enc setBuffer:sc->_priv[SC_B] offset:0u atIndex:4u];                  \
        [enc setBuffer:fs offset:0u atIndex:5u];                               \
        [enc setBuffer:part offset:0u atIndex:6u];                             \
        [enc setBuffer:acc offset:0u atIndex:7u];                              \
        [enc setBytes:&vg length:sizeof vg atIndex:8u];                        \
        if (INDIRECT) {                                                        \
            [enc dispatchThreadgroupsWithIndirectBuffer:args                   \
                                   indirectBufferOffset:0u                     \
                                  threadsPerThreadgroup:MTLSizeMake(w, 1u,     \
                                                                    1u)];      \
        } else {                                                               \
            enc_groups(enc, ntg, G, w);                                        \
        }                                                                      \
    } while (0)
#define FLD_SCALAR(MODE, INDIRECT)                                             \
    do {                                                                       \
        tr_gp vg = gp;                                                         \
        vg.mode = (MODE);                                                      \
        [enc setComputePipelineState:c->pso[P_FSCALAR]];                       \
        [enc setBuffer:part offset:0u atIndex:0u];                             \
        [enc setBuffer:fs offset:0u atIndex:1u];                               \
        [enc setBuffer:args offset:0u atIndex:2u];                             \
        [enc setBuffer:acc offset:0u atIndex:3u];                              \
        [enc setBytes:&vg length:sizeof vg atIndex:4u];                        \
        if (INDIRECT) {                                                        \
            [enc dispatchThreadgroupsWithIndirectBuffer:args                   \
                                   indirectBufferOffset:12u                    \
                                  threadsPerThreadgroup:MTLSizeMake(ws, 1u,    \
                                                                    1u)];      \
        } else {                                                               \
            enc_groups(enc, 1u, 1u, ws);                                       \
        }                                                                      \
    } while (0)
    for (uint32_t step = 0u; step < p->n_steps; step++) {
        [enc setComputePipelineState:c->pso[P_FCOEF]];
        [enc setBuffer:a->e.b offset:a->e.off atIndex:0u];
        [enc setBuffer:a->sa.b offset:a->sa.off atIndex:1u];
        [enc setBuffer:a->st.b offset:a->st.off atIndex:2u];
        [enc setBuffer:qb offset:qo atIndex:3u];
        [enc setBuffer:sc->_priv[SC_A] offset:0u atIndex:4u];
        [enc setBuffer:acc offset:0u atIndex:5u];
        [enc setBytes:&gp length:sizeof gp atIndex:6u];
        const uint32_t wc = width_of(c, P_FCOEF, TR_RED_TG);
        enc_groups(enc, div_up(cells, wc), G, wc);
        [enc setComputePipelineState:c->pso[P_FSCALE]];
        [enc setBuffer:fs offset:0u atIndex:0u];
        [enc setBuffer:args offset:0u atIndex:1u];
        [enc setBuffer:acc offset:0u atIndex:2u];
        [enc setBytes:&gp length:sizeof gp atIndex:3u];
        enc_one(enc);
        FLD_VEC(0u, 0);
        FLD_VEC(1u, 0);
        FLD_SCALAR(0u, 0);
        for (uint32_t it = 0u; it < iters; it++) {
            FLD_VEC(2u, 1);
            FLD_SCALAR(1u, 1);
            FLD_VEC(3u, 1);
            FLD_SCALAR(2u, 1);
            FLD_VEC(4u, 1);
        }
        FLD_SCALAR(3u, 0);
        FLD_VEC(5u, 0);
    }
#undef FLD_VEC
#undef FLD_SCALAR
    if (a->flux.b != nil) {
        [enc setComputePipelineState:c->pso[P_FFLUX]];
        [enc setBuffer:a->e.b offset:a->e.off atIndex:0u];
        [enc setBuffer:a->st.b offset:a->st.off atIndex:1u];
        [enc setBuffer:a->flux.b offset:a->flux.off atIndex:2u];
        [enc setBuffer:acc offset:0u atIndex:3u];
        [enc setBytes:&gp length:sizeof gp atIndex:4u];
        const uint32_t wf = width_of(c, P_FFLUX, TR_RED_TG);
        enc_groups(enc, div_up(cells, wf), G, wf);
    }
    if (stats) {
        enc_sum_cells(enc, c, sc, a->e.b, a->e.off, gc,
                      (size_t)ns * 3u * 4u, 1u);
    }
    enc_fin(enc, c, sc, sum, so, cells);
    [enc endEncoding];
    if ((spec & FLD_EXPORT) != 0) {
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (bl == nil) return BM_ERR_METAL;
        [bl copyFromBuffer:acc sourceOffset:TR_ACC_ITMAX * 4u
                  toBuffer:sc->_sh[SH_AUX] destinationOffset:0u
                      size:4u];
        [bl endEncoding];
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

static bm_status ray_validate(uint32_t n, const ray_args *a, mref sum)
{
    if (!ref_ok(sum) || !ref_req(a->sig)) return BM_ERR_ARG;
    if (n > 0u && (!ref_req(a->rays) || !ref_req(a->out))) return BM_ERR_ARG;
    const mref outs[2] = {n > 0u ? a->out : mr(nil, 0u, 0u), sum};
    const mref ins[2] = {n > 0u ? a->rays : mr(nil, 0u, 0u), a->sig};
    return check_alias(outs, NULL, 2, ins, 2);
}

static bm_status mc_validate(const mc_args *a, mref sum)
{
    if (!ref_ok(sum) || !ref_req(a->med) || !ref_req(a->flux) ||
        !ref_req(a->tally)) {
        return BM_ERR_ARG;
    }
    const mref outs[3] = {a->flux, a->tally, sum};
    const mref ins[1] = {a->med};
    return check_alias(outs, NULL, 3, ins, 1);
}

static bm_status keff_validate(const keff_args *a, mref sum)
{
    if (!ref_ok(sum) || !ref_req(a->mat) || !ref_req(a->xs) ||
        !ref_req(a->src) || !ref_req(a->gen)) {
        return BM_ERR_ARG;
    }
    const mref outs[3] = {a->src, a->gen, sum};
    const int same[3] = {2, -1, -1};
    const mref ins[3] = {a->mat, a->xs, a->src};
    return check_alias(outs, same, 3, ins, 3);
}

static bm_status sn_validate(const sn_args *a, mref sum)
{
    if (!ref_ok(sum) || !ref_req(a->sigt) || !ref_req(a->sigs) ||
        !ref_req(a->q) || !ref_req(a->phi) || !ref_ok(a->psi)) {
        return BM_ERR_ARG;
    }
    const mref outs[3] = {a->phi, a->psi, sum};
    const mref ins[3] = {a->sigt, a->sigs, a->q};
    return check_alias(outs, NULL, 3, ins, 3);
}

static bm_status fld_validate(const fld_args *a, mref sum)
{
    if (!ref_ok(sum) || !ref_req(a->e) || !ref_req(a->sa) ||
        !ref_req(a->st) || !ref_ok(a->q) || !ref_ok(a->flux)) {
        return BM_ERR_ARG;
    }
    const mref outs[3] = {a->e, a->flux, sum};
    const int same[3] = {0, -1, -1};
    const mref ins[4] = {a->e, a->sa, a->st, a->q};
    return check_alias(outs, same, 3, ins, 4);
}

// ---------------------------------------------------------------------------
// Synchronous drivers
// ---------------------------------------------------------------------------

typedef uint32_t (^tr_split_fn)(double frac);
typedef bm_status (^tr_need_fn)(uint32_t split, tr_need *need);
typedef bm_status (^tr_enc_fn)(id<MTLCommandBuffer> cb, BmTransportScratch *sc,
                               uint32_t split);
typedef bm_status (^tr_cpu_fn)(uint32_t split);
typedef bm_status (^tr_post_fn)(uint32_t split, BmTransportScratch *sc);

typedef struct tr_run {
    int op;
    uint64_t key;
    uint32_t total;
    double init_frac;
    bm_transport_mode eff;
    int timing;
} tr_run;

// One command buffer for the GPU share, the CPU share on the calling thread
// meanwhile, then one merged status. split_fn returns the GPU item count
// (0: no aligned split, so the GPU runs alone); a chosen fraction <= 0 runs
// the CPU alone. post_fn runs with the lock held after the GPU and the CPU
// share finish. sum_out receives the GPU summary words.
static bm_status tr_drive(bm_gpu_transport *ctx, const tr_run *r,
                          NS_NOESCAPE tr_split_fn split_fn,
                          NS_NOESCAPE tr_need_fn need_fn,
                          NS_NOESCAPE tr_enc_fn enc_fn,
                          NS_NOESCAPE tr_cpu_fn cpu_fn,
                          NS_NOESCAPE tr_post_fn post_fn,
                          uint32_t *split_out, double *gpu_ns_out,
                          uint32_t *sum_out)
{
    *split_out = r->total;
    *gpu_ns_out = 0.0;
    memset(sum_out, 0, TR_SUM_BYTES);
    pthread_mutex_lock(&ctx->lock);
    BmTransportScratch *sc = ctx->sync_scratch;
    uint32_t split = r->total;
    int cal_wait = 0, gpu_alone = 0, cpu_alone = 0;
    if (r->eff == BM_TRANSPORT_HETERO) {
        cal_wait = want_hetero_cal_wait(ctx, r->op, r->key);
        const double work = (double)r->total;
        const double frac =
            hetero_choose_frac(ctx, r->op, r->key, work, r->init_frac);
        const int plan = hetero_plan_for_call(ctx, r->op, r->key, work);
        if ((frac <= 0.0 || plan == PLAN_CPU) &&
            ctx->user_split_frac == 0.0f) {
            cpu_alone = 1;
        } else if (plan == PLAN_GPU) {
            gpu_alone = 1;
        } else {
            split = split_fn(frac);
            if (split == 0u) split = r->total;
        }
    }
    if (cpu_alone) {
        const int adaptive = ctx->user_split_frac == 0.0f;
        *split_out = 0u;
        pthread_mutex_unlock(&ctx->lock);
        const uint64_t t_c0 = bm_cpu_now_ns();
        bm_status cst = cpu_fn(0u);
        const uint64_t wall = bm_cpu_now_ns() - t_c0;
        if (cst == BM_OK && post_fn != nil) cst = post_fn(0u, nil);
        if (adaptive) {
            pthread_mutex_lock(&ctx->lock);
            if (ctx->user_split_frac == 0.0f) {
                tr_hetero_state *tr = &ctx->hetero[r->op];
                if (cst != BM_OK) {
                    if (tr->key == r->key) hetero_next_call(tr);
                } else {
                    hetero_record_plan(ctx, r->op, r->key, PLAN_CPU, wall);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
        }
        return cst;
    }
    tr_need need;
    bm_status st = need_fn(split, &need);
    if (st == BM_OK && !sc_prepare(sc, ctx->dev, &need)) st = BM_ERR_MEMORY;
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = enc_fn(cb, sc, split);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    const uint32_t *stat = (const uint32_t *)sc->_sh[SH_STAT].contents;
    if (split < r->total) {
        const int need_wait = (cal_wait || r->timing);
        uint64_t sig = 0ull;
        if (!need_wait) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t t_wall0 = bm_cpu_now_ns();
        [cb commit];
        const uint64_t t_c0 = bm_cpu_now_ns();
        bm_status cst = cpu_fn(split);
        const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
        double gpu_ns = 0.0;
        bm_status gst = BM_OK;
        if (need_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else if (cb.GPUEndTime > cb.GPUStartTime &&
                       cb.GPUStartTime > 0.0) {
                gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
            }
        } else {
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_GPU;
            }
        }
        const uint64_t wall = bm_cpu_now_ns() - t_wall0;
        if (gst == BM_OK) {
            memcpy(sum_out, stat, TR_SUM_BYTES);
            gst = summary_status(stat[2]);
        }
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK && post_fn != nil) fst = post_fn(split, sc);
        if (fst == BM_OK) {
            const int used_wait_ts = (sig == 0ull);
            const uint64_t lns =
                (used_wait_ts && gpu_ns > 0.0)
                    ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns, cpu_ns)
                    : 0ull;
            hetero_record(ctx, r->op, r->key, (double)split,
                          (double)(r->total - split), (uint64_t)gpu_ns,
                          cpu_ns, lns, used_wait_ts, !cal_wait || r->timing,
                          wall);
        } else if (r->eff == BM_TRANSPORT_HETERO &&
                   ctx->user_split_frac == 0.0f &&
                   ctx->hetero[r->op].key == r->key) {
            hetero_next_call(&ctx->hetero[r->op]);
        }
        *split_out = split;
        *gpu_ns_out = gpu_ns;
        pthread_mutex_unlock(&ctx->lock);
        return fst;
    }
    double gpu_ns = 0.0;
    const uint64_t t_g0 = bm_cpu_now_ns();
    st = commit_and_wait_locked(ctx, cb, r->timing ? &gpu_ns : NULL);
    if (st == BM_OK) {
        memcpy(sum_out, stat, TR_SUM_BYTES);
        st = summary_status(stat[2]);
    }
    if (st == BM_OK && post_fn != nil) st = post_fn(split, sc);
    if (r->eff == BM_TRANSPORT_HETERO && ctx->user_split_frac == 0.0f) {
        if (st == BM_OK && gpu_alone) {
            hetero_record_plan(ctx, r->op, r->key, PLAN_GPU,
                               bm_cpu_now_ns() - t_g0);
        } else if (ctx->hetero[r->op].key == r->key) {
            hetero_next_call(&ctx->hetero[r->op]);
        }
    }
    *gpu_ns_out = gpu_ns;
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

// One command buffer on the GPU alone (lock held throughout); post_fn reads
// the scratch after a successful run.
static bm_status tr_gpu_only(bm_gpu_transport *ctx, const tr_need *need,
                             NS_NOESCAPE tr_enc_fn enc_fn, int timing,
                             NS_NOESCAPE tr_post_fn post_fn,
                             double *gpu_ns_out, uint32_t *sum_out)
{
    *gpu_ns_out = 0.0;
    memset(sum_out, 0, TR_SUM_BYTES);
    pthread_mutex_lock(&ctx->lock);
    BmTransportScratch *sc = ctx->sync_scratch;
    bm_status st = sc_prepare(sc, ctx->dev, need) ? BM_OK : BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = nil;
    if (st == BM_OK) {
        cb = [ctx->queue commandBuffer];
        if (cb == nil) st = BM_ERR_METAL;
    }
    if (st == BM_OK) st = enc_fn(cb, sc, 0u);
    double gpu_ns = 0.0;
    if (st == BM_OK) st = commit_and_wait_locked(ctx, cb, timing ? &gpu_ns : NULL);
    if (st == BM_OK) {
        const uint32_t *stat = (const uint32_t *)sc->_sh[SH_STAT].contents;
        memcpy(sum_out, stat, TR_SUM_BYTES);
        st = summary_status(stat[2]);
    }
    if (st == BM_OK && post_fn != nil) st = post_fn(0u, sc);
    *gpu_ns_out = gpu_ns;
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

// Mode gate shared by every synchronous call: private data never reaches
// the CPU.
static bm_status pick_mode(bm_gpu_transport *ctx, const mref *refs, int n,
                           uint64_t work, bm_transport_mode *eff)
{
    int priv = 0;
    for (int i = 0; i < n; i++) priv |= is_private_buf(refs[i].b);
    if ((ctx->mode == BM_TRANSPORT_CPU || ctx->mode == BM_TRANSPORT_HETERO) &&
        priv) {
        return BM_ERR_ARG;
    }
    *eff = resolve_mode(ctx, priv, work);
    return BM_OK;
}

static void info_split(bm_transport_info *info, uint32_t gpu, uint32_t cpu,
                       double gpu_ns)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->gpu_items = gpu;
    info->cpu_items = cpu;
    info->gpu_ns = gpu_ns;
}

static bm_status info_finite_status(const bm_transport_info *info)
{
    if (!isfinite(info->residual) || !isfinite(info->gpu_ns)) {
        return BM_ERR_NONFINITE;
    }
    for (int i = 0; i < 8; i++) {
        if (!isfinite(info->totals[i])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

static inline id<MTLBuffer> bb(void *p) { return (__bridge id<MTLBuffer>)p; }

// ---------------------------------------------------------------------------
// Synchronous API
// ---------------------------------------------------------------------------

bm_status bm_gpu_transport_ray_tau_f32(bm_gpu_transport *ctx, uint32_t n,
                                       void *rays_buf, void *sigma_buf,
                                       void *out_buf,
                                       const bm_transport_ray_params *p,
                                       bm_transport_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_transport_ray_params_check(p);
    if (st != BM_OK) return st;
    if (n > BM_TRANSPORT_MAX_ITEMS) return BM_ERR_RANGE;
    @autoreleasepool {
        const ray_args a = {mr(bb(rays_buf), 0u, (size_t)n * 32u),
                            mr(bb(sigma_buf), 0u, cells_of(&p->grid) * 4u),
                            mr(bb(out_buf), 0u, (size_t)n * 16u)};
        st = ray_validate(n, &a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        bm_transport_mode eff;
        const mref refs[3] = {a.rays, a.sig, a.out};
        st = pick_mode(ctx, refs, 3, n, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_TRANSPORT_CPU) {
            return bm_cpu_transport_ray_tau_f32(n, fptr(a.rays.b),
                                                fptr(a.sig.b),
                                                fptr_w(a.out.b), p, info);
        }
        tr_gpu_cache *c = lazy_cache_get(ctx);
        const int stats = info != NULL;
        const tr_run r = {OP_RAY,
                          shape_key(n, p->grid.nx, p->grid.ny, p->grid.nz,
                                    p->flags, 0u),
                          n, 0.75, eff, info != NULL};
        double cs[4] = {0.0, 0.0, 0.0, 0.0};
        double *csp = cs;
        double gs[3] = {0.0, 0.0, 0.0};
        double *gsp = gs;
        uint32_t split = n, sw[BM_TRANSPORT_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = tr_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(n, TR_PART_ALIGN, fr);
            },
            ^bm_status(uint32_t sp, tr_need *need) {
                need_ray(c, need, sp, stats);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmTransportScratch *sc,
                       uint32_t sp) {
                return ray_core(ctx, cb, sc, n, sp, &a, p, stats,
                                sc->_sh[SH_STAT], 0u);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_transport_ray_range(fptr(a.rays.b),
                                                  fptr(a.sig.b),
                                                  fptr_w(a.out.b), p, sp, n,
                                                  sp == 0u, csp);
            },
            ^bm_status(uint32_t sp, BmTransportScratch *sc) {
                if (stats && sp > 0u && sc != nil) {
                    const float *pp = (const float *)sc->_sh[SH_PART].contents;
                    const uint32_t ng = ray_groups(c, sp);
                    for (uint32_t t = 0u; t < ng; t++) {
                        for (int k = 0; k < 3; k++) {
                            gsp[k] += sacc_value(pp + 9u * t + 3u * k);
                        }
                    }
                }
                return BM_OK;
            },
            &split, &gpu_ns, sw);
        if (st == BM_OK && info != NULL) {
            info_split(info, split, n - split, gpu_ns);
            info->events = (split > 0u ? sw[5] : 0u) + (uint32_t)cs[3];
            for (int k = 0; k < 3; k++) info->totals[k] = gs[k] + cs[k];
            st = info_finite_status(info);
        }
        return st;
    }
}

bm_status bm_gpu_transport_mc_radiative_f32(
    bm_gpu_transport *ctx, uint32_t n, void *medium_buf, void *flux_buf,
    void *tally_buf, const bm_transport_mc_params *p, bm_transport_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_transport_mc_params_check(p);
    if (st != BM_OK) return st;
    if (n > BM_TRANSPORT_MAX_ITEMS) return BM_ERR_RANGE;
    @autoreleasepool {
        const size_t cells = cells_of(&p->grid);
        const mc_args a = {mr(bb(medium_buf), 0u, cells * 16u),
                           mr(bb(flux_buf), 0u, cells * 4u),
                           mr(bb(tally_buf), 0u,
                              BM_TRANSPORT_TALLY_FLOATS * 4u)};
        st = mc_validate(&a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        bm_transport_mode eff;
        const mref refs[3] = {a.med, a.flux, a.tally};
        st = pick_mode(ctx, refs, 3, n, &eff);
        if (st != BM_OK) return st;
        const int any_private = is_private_buf(a.med.b) ||
                                is_private_buf(a.flux.b) ||
                                is_private_buf(a.tally.b);
        if (eff == BM_TRANSPORT_CPU || (n == 0u && !any_private)) {
            return bm_cpu_transport_mc_radiative_f32(
                n, fptr(a.med.b), fptr_w(a.flux.b), fptr_w(a.tally.b), p,
                info);
        }
        tr_gpu_cache *c = lazy_cache_get(ctx);
        const int stats = info != NULL;
        const tr_run r = {OP_MC,
                          shape_key(n, p->grid.nx, p->grid.ny, p->grid.nz,
                                    (uint32_t)p->source_kind |
                                        (p->flags << 4),
                                    p->max_events),
                          n, 0.75, eff, info != NULL};
        double ct[8];
        memset(ct, 0, sizeof ct);
        double *ctp = ct;
        double tot[8];
        memset(tot, 0, sizeof tot);
        double *totp = tot;
        uint32_t ctrunc = 0u;
        uint32_t *ctrp = &ctrunc;
        uint32_t split = n, sw[BM_TRANSPORT_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = tr_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(n, TR_PART_ALIGN, fr);
            },
            ^bm_status(uint32_t sp, tr_need *need) {
                need_mc(c, need, sp, p, stats || sp < n);
                if (sp < n && host_tmp(ctx, cells) == NULL) return BM_ERR_MEMORY;
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmTransportScratch *sc,
                       uint32_t sp) {
                return mc_core(ctx, cb, sc, n, sp, &a, p, stats || sp < n,
                               sc->_sh[SH_STAT], 0u);
            },
            ^bm_status(uint32_t sp) {
                if (sp == 0u) {
                    bm_transport_info ci;
                    const bm_status cs = bm_cpu_transport_mc_radiative_f32(
                        n, fptr(a.med.b), fptr_w(a.flux.b), fptr_w(a.tally.b),
                        p, &ci);
                    if (cs == BM_OK) {
                        *ctrp = ci.events;
                        memcpy(ctp, ci.totals, 8u * sizeof(double));
                    }
                    return cs;
                }
                return bm_cpu_transport_mc_range(n, fptr(a.med.b),
                                                 ctx->host_tmp, p, sp, n, 0,
                                                 ctp, ctrp);
            },
            ^bm_status(uint32_t sp, BmTransportScratch *sc) {
                float *tl = fptr_w(a.tally.b);
                if (sp == 0u) {
                    memcpy(totp, ctp, 8u * sizeof(double));
                    return BM_OK;
                }
                const float *gt =
                    sc != nil ? (const float *)sc->_sh[SH_PART].contents : NULL;
                if (gt != NULL && (stats || sp < n)) {
                    for (int k = 0; k < 8; k++) {
                        totp[k] = (double)gt[2 * k] + gt[2 * k + 1];
                    }
                }
                if (sp < n) {
                    float *fl = fptr_w(a.flux.b);
                    const float *hf = ctx->host_tmp;
                    int bad = 0;
                    for (size_t q = 0u; q < cells; q++) {
                        const float v = fl[q] + hf[q];
                        fl[q] = v;
                        if (!(fabsf(v) <= FLT_MAX)) bad = 1;
                    }
                    for (int k = 0; k < 8; k++) {
                        totp[k] += ctp[k];
                        pair_store(tl + 2 * k, totp[k]);
                        if (!isfinite(totp[k])) bad = 1;
                    }
                    if (bad) return BM_ERR_NONFINITE;
                }
                return BM_OK;
            },
            &split, &gpu_ns, sw);
        if (st == BM_OK && info != NULL) {
            info_split(info, split, n - split, gpu_ns);
            info->events = (split > 0u ? sw[5] : 0u) + ctrunc;
            memcpy(info->totals, tot, sizeof tot);
            st = info_finite_status(info);
        }
        return st;
    }
}

bm_status bm_gpu_transport_mc_keff_f32(bm_gpu_transport *ctx, uint32_t n,
                                       void *mat_buf, void *xs_buf,
                                       void *src_buf, void *gen_buf,
                                       const bm_transport_keff_params *p,
                                       bm_transport_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_transport_keff_params_check(p);
    if (st != BM_OK) return st;
    if (n < 1u || n > BM_TRANSPORT_MAX_ITEMS) return BM_ERR_RANGE;
    @autoreleasepool {
        const uint32_t G = p->n_groups;
        const size_t row = 3u * G + (size_t)G * G;
        const keff_args a = {
            mr(bb(mat_buf), 0u, cells_of(&p->grid) * 4u),
            mr(bb(xs_buf), 0u, (size_t)p->n_materials * row * 4u),
            mr(bb(src_buf), 0u, (size_t)n * 12u),
            mr(bb(gen_buf), 0u, (size_t)p->n_gen * 16u)};
        st = keff_validate(&a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        bm_transport_mode eff;
        const mref refs[4] = {a.mat, a.xs, a.src, a.gen};
        st = pick_mode(ctx, refs, 4, (uint64_t)n * p->n_gen, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_TRANSPORT_CPU) {
            return bm_cpu_transport_mc_keff_f32(
                n, (const uint32_t *)a.mat.b.contents, fptr(a.xs.b),
                fptr_w(a.src.b), fptr_w(a.gen.b), p, info);
        }
        tr_gpu_cache *c = lazy_cache_get(ctx);
        tr_need need;
        need_keff(c, &need, n, p);
        double rows_tot[6];
        memset(rows_tot, 0, sizeof rows_tot);
        double *rtp = rows_tot;
        const int stats = info != NULL;
        uint32_t sw[BM_TRANSPORT_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = tr_gpu_only(
            ctx, &need,
            ^bm_status(id<MTLCommandBuffer> cb, BmTransportScratch *sc,
                       uint32_t sp) {
                (void)sp;
                return keff_core(ctx, cb, sc, n, &a, p, sc->_sh[SH_STAT], 0u);
            },
            stats,
            ^bm_status(uint32_t sp, BmTransportScratch *sc) {
                (void)sp;
                if (!stats) return BM_OK;
                const float *rw = (const float *)sc->_sh[SH_AUX].contents;
                const float *last = rw + 4u * (size_t)(p->n_gen - 1u);
                for (int k = 0; k < 4; k++) rtp[k] = last[k];
                double kc = 0.0, kt = 0.0;
                for (uint32_t g = 0u; g < p->n_gen; g++) {
                    kc += rw[4u * g];
                    kt += rw[4u * g + 1u];
                }
                rtp[4] = kc / p->n_gen;
                rtp[5] = kt / p->n_gen;
                return BM_OK;
            },
            &gpu_ns, sw);
        if (st == BM_OK && info != NULL) {
            info_split(info, n, 0u, gpu_ns);
            info->iterations = sw[3];
            info->events = sw[5];
            for (int k = 0; k < 6; k++) info->totals[k] = rows_tot[k];
            st = info_finite_status(info);
        }
        return st;
    }
}

static bm_status sn_quad_of(const bm_transport_sn_params *p, sn_quad *qd)
{
    return bm_transport_sn_quadrature(p->order, qd->dirs, &qd->na);
}

// Directions split between the GPU ([0, sa)) and the CPU ([sa, na)) for
// every source iteration; the CPU merges the scalar fluxes.
static bm_status sn_split_run(bm_gpu_transport *ctx, const sn_args *a,
                              const bm_transport_sn_params *p,
                              const sn_quad *qd, uint32_t sa, int cal_wait,
                              int stats, uint64_t *cpu_ns_out,
                              double *gpu_ns_out, uint32_t *iters_out,
                              float *res_out, double *leak_out)
{
    tr_gpu_cache *c = lazy_cache_get(ctx);
    const size_t cells = cells_of(&p->grid);
    BmTransportScratch *sc = ctx->sync_scratch;
    tr_need need;
    need_sn(c, &need, p, sa, 0, 1);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;
    float *cacc = host_tmp(ctx, 2u * cells);
    if (cacc == NULL) return BM_ERR_MEMORY;
    float *prev = cacc + cells;
    const int need_psos[] = {P_ZERO, P_SWEEP, P_FIN};
    if (!all_fit(c, need_psos, 3)) return BM_ERR_METAL;
    tr_gp gp;
    gp_sn(&gp, p, qd);
    gp.a0 = 0u;
    gp.a1 = sa;
    float *phi = fptr_wat(a->phi);
    const float *gphi = (const float *)sc->_sh[SH_AUX].contents;
    const float *lpart = (const float *)sc->_sh[SH_PART].contents;
    const uint32_t *stat = (const uint32_t *)sc->_sh[SH_STAT].contents;
    uint64_t cpu_ns = 0u;
    double gpu_ns = 0.0, leak = 0.0;
    float res = 0.0f;
    uint32_t it = 0u;
    bm_status st = BM_OK;
    while (it < p->n_iters && st == BM_OK) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        enc_zero(enc, c, sc->_priv[SC_ACC], 0u, TR_ACC_WORDS);
        enc_zero(enc, c, sc->_sh[SH_AUX], 0u, (uint32_t)cells);
        enc_sweep(enc, c, sc, a, &gp, sc->_sh[SH_AUX], 0u, qd);
        enc_fin(enc, c, sc, sc->_sh[SH_STAT], 0u, (uint32_t)cells);
        [enc endEncoding];
        uint64_t sig = 0ull;
        if (!cal_wait) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        double cleak = 0.0;
        bm_status cst = bm_cpu_transport_sn_range(
            fptr_at(a->sigt), fptr_at(a->sigs), fptr_at(a->q), phi, NULL, p,
            sa, qd->na, cacc, &cleak);
        cpu_ns += bm_cpu_now_ns() - t0;
        bm_status gst = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else if (cb.GPUEndTime > cb.GPUStartTime &&
                       cb.GPUStartTime > 0.0) {
                gpu_ns += (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
            }
        } else {
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_GPU;
            }
        }
        if (gst == BM_OK) gst = summary_status(stat[2]);
        st = merge_err(gst, cst);
        if (st != BM_OK) break;
        float dmax = 0.0f, pmax = 0.0f;
        for (size_t q = 0u; q < cells; q++) {
            const float nw = gphi[q] + cacc[q];
            dmax = fmaxf(dmax, fabsf(nw - phi[q]));
            pmax = fmaxf(pmax, fabsf(nw));
            prev[q] = phi[q];
            phi[q] = nw;
        }
        leak = cleak + sn_leak_sum(lpart, qd, 0u, sa, &p->grid);
        res = pmax > 0.0f ? dmax / pmax : 0.0f;
        it++;
        if (p->tol > 0.0f && dmax <= p->tol * pmax) break;
    }
    if (st == BM_OK) {
        for (size_t q = 0u; q < cells; q++) {
            if (!(fabsf(phi[q]) <= FLT_MAX)) {
                st = BM_ERR_NONFINITE;
                break;
            }
        }
    }
    *cpu_ns_out = cpu_ns;
    *gpu_ns_out = gpu_ns;
    *iters_out = it;
    *res_out = res;
    *leak_out = leak;
    (void)stats;
    return st;
}

bm_status bm_gpu_transport_sn_sweep_f32(bm_gpu_transport *ctx,
                                        void *sigt_buf, void *sigs_buf,
                                        void *q_buf, void *phi_buf,
                                        void *psi_buf,
                                        const bm_transport_sn_params *p,
                                        bm_transport_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_transport_sn_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        sn_quad qd;
        st = sn_quad_of(p, &qd);
        if (st != BM_OK) return st;
        const size_t cells = cells_of(&p->grid);
        const int aniso = (p->flags & BM_TRANSPORT_SN_ANISO) != 0u;
        const sn_args a = {
            mr(bb(sigt_buf), 0u, cells * 4u), mr(bb(sigs_buf), 0u, cells * 4u),
            mr(bb(q_buf), 0u, (aniso ? cells * qd.na : cells) * 4u),
            mr(bb(phi_buf), 0u, cells * 4u),
            mr(bb(psi_buf), 0u, psi_buf != NULL ? cells * qd.na * 4u : 0u)};
        st = sn_validate(&a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        bm_transport_mode eff;
        const mref refs[5] = {a.sigt, a.sigs, a.q, a.phi, a.psi};
        st = pick_mode(ctx, refs, 5, (uint64_t)cells * qd.na, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_TRANSPORT_CPU) {
            return bm_cpu_transport_sn_sweep_f32(
                fptr(a.sigt.b), fptr(a.sigs.b), fptr(a.q.b), fptr_w(a.phi.b),
                fptr_w(a.psi.b), p, info);
        }
        tr_gpu_cache *c = lazy_cache_get(ctx);
        const int stats = info != NULL;
        const sn_quad *qdp = &qd;
        double bal[4] = {0.0, 0.0, 0.0, 0.0};
        double *balp = bal;
        uint32_t sw[BM_TRANSPORT_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        const uint64_t key =
            shape_key(p->grid.nx, p->grid.ny, p->grid.nz, p->order,
                      (uint32_t)p->scheme | (p->flags << 4), p->n_iters);
        int plan = PLAN_GPU;
        double frac = 1.0;
        int cal_wait = 0;
        if (eff == BM_TRANSPORT_HETERO && a.psi.b == nil) {
            pthread_mutex_lock(&ctx->lock);
            cal_wait = want_hetero_cal_wait(ctx, OP_SN, key);
            const double work = (double)cells * qd.na;
            frac = hetero_choose_frac(ctx, OP_SN, key, work, 0.75);
            plan = hetero_plan_for_call(ctx, OP_SN, key, work);
            if ((frac <= 0.0 || plan == PLAN_CPU) &&
                ctx->user_split_frac == 0.0f) {
                plan = PLAN_CPU;
            }
            pthread_mutex_unlock(&ctx->lock);
        }
        if (plan == PLAN_CPU) {
            const uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_transport_sn_sweep_f32(
                fptr(a.sigt.b), fptr(a.sigs.b), fptr(a.q.b), fptr_w(a.phi.b),
                NULL, p, info);
            const uint64_t wall = bm_cpu_now_ns() - t0;
            pthread_mutex_lock(&ctx->lock);
            if (ctx->user_split_frac == 0.0f) {
                if (st == BM_OK) {
                    hetero_record_plan(ctx, OP_SN, key, PLAN_CPU, wall);
                } else if (ctx->hetero[OP_SN].key == key) {
                    hetero_next_call(&ctx->hetero[OP_SN]);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        uint32_t sa = qd.na;
        if (eff == BM_TRANSPORT_HETERO && plan == PLAN_SPLIT &&
            a.psi.b == nil) {
            sa = compute_aligned_gpu_count(qd.na, 1u, frac);
            if (sa == 0u) sa = qd.na;
        }
        if (sa < qd.na) {
            st = bm_cpu_transport_sn_check(fptr(a.sigt.b), fptr(a.sigs.b),
                                           fptr(a.q.b), fptr(a.phi.b), p);
            if (st != BM_OK) return st;
            pthread_mutex_lock(&ctx->lock);
            uint64_t cpu_ns = 0u;
            uint32_t iters = 0u;
            float res = 0.0f;
            double leak = 0.0;
            const uint64_t t0 = bm_cpu_now_ns();
            st = sn_split_run(ctx, &a, p, &qd, sa, cal_wait || stats, stats,
                              &cpu_ns, &gpu_ns, &iters, &res, &leak);
            const uint64_t wall = bm_cpu_now_ns() - t0;
            if (st == BM_OK) {
                const double per = (double)cells * iters;
                hetero_record(ctx, OP_SN, key, per * sa,
                              per * (qd.na - sa), (uint64_t)gpu_ns, cpu_ns,
                              0u, cal_wait || stats, !cal_wait || stats,
                              wall);
            } else if (ctx->user_split_frac == 0.0f &&
                       ctx->hetero[OP_SN].key == key) {
                hetero_next_call(&ctx->hetero[OP_SN]);
            }
            if (st == BM_OK && info != NULL) {
                info_split(info, sa, qd.na - sa, gpu_ns);
                info->iterations = iters;
                info->residual = res;
                info->totals[0] = leak;
                double b[3];
                bm_cpu_transport_sn_balance(fptr(a.sigt.b), fptr(a.sigs.b),
                                            fptr(a.q.b), fptr(a.phi.b),
                                            ctx->host_tmp + cells, p, b);
                for (int k = 0; k < 3; k++) info->totals[1 + k] = b[k];
                st = info_finite_status(info);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        tr_need need;
        need_sn(c, &need, p, qd.na, stats, 0);
        const uint64_t t0 = bm_cpu_now_ns();
        st = tr_gpu_only(
            ctx, &need,
            ^bm_status(id<MTLCommandBuffer> cb, BmTransportScratch *sc,
                       uint32_t sp) {
                (void)sp;
                return sn_core(ctx, cb, sc, &a, p, qdp, stats,
                               sc->_sh[SH_STAT], 0u);
            },
            stats,
            ^bm_status(uint32_t sp, BmTransportScratch *sc) {
                (void)sp;
                if (!stats) return BM_OK;
                const float *pp = (const float *)sc->_sh[SH_PART].contents;
                balp[0] = sn_leak_sum(pp, qdp, 0u, qdp->na, &p->grid);
                const uint32_t nb = sn_bal_groups(c, (uint32_t)cells);
                const float *bp = pp + 9u * qdp->na;
                const double v =
                    (double)p->grid.dx * p->grid.dy * p->grid.dz;
                for (uint32_t t = 0u; t < nb; t++) {
                    for (int k = 0; k < 3; k++) {
                        balp[1 + k] += sacc_value(bp + 9u * t + 3u * k) * v;
                    }
                }
                return BM_OK;
            },
            &gpu_ns, sw);
        if (eff == BM_TRANSPORT_HETERO && a.psi.b == nil) {
            pthread_mutex_lock(&ctx->lock);
            if (ctx->user_split_frac == 0.0f) {
                if (st == BM_OK) {
                    hetero_record_plan(ctx, OP_SN, key, PLAN_GPU,
                                       bm_cpu_now_ns() - t0);
                } else if (ctx->hetero[OP_SN].key == key) {
                    hetero_next_call(&ctx->hetero[OP_SN]);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
        }
        if (st == BM_OK && info != NULL) {
            info_split(info, qd.na, 0u, gpu_ns);
            info->iterations = sw[3];
            info->residual = bits_f32(sw[4]);
            for (int k = 0; k < 4; k++) info->totals[k] = bal[k];
            st = info_finite_status(info);
        }
        return st;
    }
}

static uint64_t fld_key(const bm_transport_fld_params *p)
{
    uint32_t w[13] = {p->grid.nx, p->grid.ny, p->grid.nz, p->n_groups,
                      p->max_iters, (uint32_t)p->limiter, (uint32_t)p->bc};
    const float f[6] = {p->c, p->dt, p->tol, p->grid.dx, p->grid.dy,
                        p->grid.dz};
    memcpy(w + 7, f, sizeof f);
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < 13; i++) {
        h ^= w[i];
        h *= 1099511628211ull;
    }
    return h | 1u;
}

// A synchronous diffusion call encodes, per step, the PCG iterations the
// slowest step of the last call of this shape needed plus a quarter. Empty
// iterations still cost a dispatch each, so encoding max_iters every step
// would dominate small grids. If a step ends before its PCG converges, e is
// restored and the call runs again with max_iters, so the result never
// depends on the guess.
static bm_status fld_sync(bm_gpu_transport *ctx, const fld_args *a,
                          const bm_transport_fld_params *p, int stats,
                          double *en, double *gpu_ns_out, uint32_t *sw)
{
    tr_gpu_cache *c = lazy_cache_get(ctx);
    const size_t gc = cells_of(&p->grid) * p->n_groups;
    const uint64_t key = fld_key(p);
    *gpu_ns_out = 0.0;
    memset(sw, 0, TR_SUM_BYTES);
    pthread_mutex_lock(&ctx->lock);
    tr_fld_budget *b = &ctx->fld_budget[key % TR_FLD_BUDGETS];
    uint32_t iters = b->key == key ? b->iters : TR_FLD_FIRST_BUDGET;
    if (iters > p->max_iters || iters == 0u) iters = p->max_iters;
    int spec = FLD_EXPORT | (iters < p->max_iters ? FLD_SAVE : 0);
    BmTransportScratch *sc = ctx->sync_scratch;
    bm_status st = BM_OK;
    for (;;) {
        tr_need need;
        need_fld(c, &need, p, stats, spec);
        if (!sc_prepare(sc, ctx->dev, &need)) {
            st = BM_ERR_MEMORY;
            break;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            st = BM_ERR_METAL;
            break;
        }
        st = fld_core(ctx, cb, sc, a, p, stats, sc->_sh[SH_STAT], 0u, iters,
                      spec);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, stats ? gpu_ns_out : NULL);
        }
        if (st != BM_OK) break;
        const uint32_t *stat = (const uint32_t *)sc->_sh[SH_STAT].contents;
        memcpy(sw, stat, TR_SUM_BYTES);
        st = summary_status(stat[2]);
        if (st != BM_OK || stat[5] == 0u || iters >= p->max_iters) break;
        iters = p->max_iters;
        spec = FLD_EXPORT | FLD_RESTORE;
    }
    if (st == BM_OK) {
        const uint32_t most = *(const uint32_t *)sc->_sh[SH_AUX].contents;
        const uint32_t pad = most / 4u > 8u ? most / 4u : 8u;
        b->key = key;
        b->iters = most + pad < p->max_iters ? most + pad : p->max_iters;
        if (stats) {
            const float *pp = (const float *)sc->_sh[SH_PART].contents;
            const uint32_t ns = sum_groups(c, (uint32_t)gc);
            const double v = (double)p->grid.dx * p->grid.dy * p->grid.dz;
            for (uint32_t t = 0u; t < ns; t++) {
                en[1] += sacc_value(pp + 3u * t) * v;
                en[0] += sacc_value(pp + 3u * (ns + t)) * v;
            }
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_transport_fld_step_f32(bm_gpu_transport *ctx, void *e_buf,
                                        void *siga_buf, void *sigt_buf,
                                        void *q_buf, void *flux_buf,
                                        const bm_transport_fld_params *p,
                                        bm_transport_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_transport_fld_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const size_t gc = cells_of(&p->grid) * p->n_groups;
        const fld_args a = {mr(bb(e_buf), 0u, gc * 4u),
                            mr(bb(siga_buf), 0u, gc * 4u),
                            mr(bb(sigt_buf), 0u, gc * 4u),
                            mr(bb(q_buf), 0u, q_buf != NULL ? gc * 4u : 0u),
                            mr(bb(flux_buf), 0u,
                               flux_buf != NULL ? gc * 12u : 0u)};
        st = fld_validate(&a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        bm_transport_mode eff;
        const mref refs[5] = {a.e, a.sa, a.st, a.q, a.flux};
        st = pick_mode(ctx, refs, 5, gc, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_TRANSPORT_CPU) {
            return bm_cpu_transport_fld_step_f32(
                fptr_w(a.e.b), fptr(a.sa.b), fptr(a.st.b), fptr(a.q.b),
                fptr_w(a.flux.b), p, info);
        }
        const int stats = info != NULL;
        double en[2] = {0.0, 0.0};
        uint32_t sw[BM_TRANSPORT_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = fld_sync(ctx, &a, p, stats, en, &gpu_ns, sw);
        if (st == BM_OK && info != NULL) {
            info_split(info, (uint32_t)cells_of(&p->grid), 0u, gpu_ns);
            info->iterations = sw[3];
            info->events = sw[5];
            info->residual = bits_f32(sw[4]);
            info->totals[0] = en[0];
            info->totals[1] = en[1];
            st = info_finite_status(info);
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// Encode API: validate, take a pool slot, size its scratch, encode, then
// signal the slot's event so the pool reuses it only after the GPU is done.
// ---------------------------------------------------------------------------

typedef bm_status (^tr_slot_enc_fn)(BmTransportScratch *sc);

static bm_status encode_with_slot(bm_gpu_transport *ctx,
                                  id<MTLCommandBuffer> cb,
                                  const tr_need *need,
                                  NS_NOESCAPE tr_slot_enc_fn fn)
{
    BmTransportScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    bm_status st = sc_prepare(sc, ctx->dev, need) ? BM_OK : BM_ERR_MEMORY;
    if (st == BM_OK) st = fn(sc);
    if (st == BM_OK) {
        sc.doneSig += 1u;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_transport_ray_tau_f32_encode(
    bm_gpu_transport *ctx, void *cb_ptr, uint32_t n, void *rays_buf,
    size_t rays_off, void *sigma_buf, size_t sigma_off, void *out_buf,
    size_t out_off, void *summary_buf, size_t summary_off,
    const bm_transport_ray_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_transport_ray_params_check(p);
    if (st != BM_OK) return st;
    if (n > BM_TRANSPORT_MAX_ITEMS) return BM_ERR_RANGE;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const ray_args a = {mr(bb(rays_buf), rays_off, (size_t)n * 32u),
                            mr(bb(sigma_buf), sigma_off,
                               cells_of(&p->grid) * 4u),
                            mr(bb(out_buf), out_off, (size_t)n * 16u)};
        const mref sum = mr(bb(summary_buf), summary_off, TR_SUM_BYTES);
        st = ray_validate(n, &a, sum);
        if (st != BM_OK) return st;
        tr_need need;
        need_ray(lazy_cache_get(ctx), &need, n, 0);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmTransportScratch *sc) {
            return ray_core(ctx, cb, sc, n, n, &a, p, 0, sum.b, sum.off);
        });
    }
}

bm_status bm_gpu_transport_mc_radiative_f32_encode(
    bm_gpu_transport *ctx, void *cb_ptr, uint32_t n, void *medium_buf,
    size_t medium_off, void *flux_buf, size_t flux_off, void *tally_buf,
    size_t tally_off, void *summary_buf, size_t summary_off,
    const bm_transport_mc_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_transport_mc_params_check(p);
    if (st != BM_OK) return st;
    if (n > BM_TRANSPORT_MAX_ITEMS) return BM_ERR_RANGE;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t cells = cells_of(&p->grid);
        const mc_args a = {mr(bb(medium_buf), medium_off, cells * 16u),
                           mr(bb(flux_buf), flux_off, cells * 4u),
                           mr(bb(tally_buf), tally_off,
                              BM_TRANSPORT_TALLY_FLOATS * 4u)};
        const mref sum = mr(bb(summary_buf), summary_off, TR_SUM_BYTES);
        st = mc_validate(&a, sum);
        if (st != BM_OK) return st;
        tr_need need;
        need_mc(lazy_cache_get(ctx), &need, n, p, 0);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmTransportScratch *sc) {
            return mc_core(ctx, cb, sc, n, n, &a, p, 0, sum.b, sum.off);
        });
    }
}

bm_status bm_gpu_transport_mc_keff_f32_encode(
    bm_gpu_transport *ctx, void *cb_ptr, uint32_t n, void *mat_buf,
    size_t mat_off, void *xs_buf, size_t xs_off, void *src_buf,
    size_t src_off, void *gen_buf, size_t gen_off, void *summary_buf,
    size_t summary_off, const bm_transport_keff_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_transport_keff_params_check(p);
    if (st != BM_OK) return st;
    if (n < 1u || n > BM_TRANSPORT_MAX_ITEMS) return BM_ERR_RANGE;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const uint32_t G = p->n_groups;
        const size_t row = 3u * G + (size_t)G * G;
        const keff_args a = {
            mr(bb(mat_buf), mat_off, cells_of(&p->grid) * 4u),
            mr(bb(xs_buf), xs_off, (size_t)p->n_materials * row * 4u),
            mr(bb(src_buf), src_off, (size_t)n * 12u),
            mr(bb(gen_buf), gen_off, (size_t)p->n_gen * 16u)};
        const mref sum = mr(bb(summary_buf), summary_off, TR_SUM_BYTES);
        st = keff_validate(&a, sum);
        if (st != BM_OK) return st;
        tr_need need;
        need_keff(lazy_cache_get(ctx), &need, n, p);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmTransportScratch *sc) {
            return keff_core(ctx, cb, sc, n, &a, p, sum.b, sum.off);
        });
    }
}

bm_status bm_gpu_transport_sn_sweep_f32_encode(
    bm_gpu_transport *ctx, void *cb_ptr, void *sigt_buf, size_t sigt_off,
    void *sigs_buf, size_t sigs_off, void *q_buf, size_t q_off,
    void *phi_buf, size_t phi_off, void *psi_buf, size_t psi_off,
    void *summary_buf, size_t summary_off,
    const bm_transport_sn_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_transport_sn_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        sn_quad qd;
        st = sn_quad_of(p, &qd);
        if (st != BM_OK) return st;
        const size_t cells = cells_of(&p->grid);
        const int aniso = (p->flags & BM_TRANSPORT_SN_ANISO) != 0u;
        const sn_args a = {
            mr(bb(sigt_buf), sigt_off, cells * 4u),
            mr(bb(sigs_buf), sigs_off, cells * 4u),
            mr(bb(q_buf), q_off, (aniso ? cells * qd.na : cells) * 4u),
            mr(bb(phi_buf), phi_off, cells * 4u),
            mr(bb(psi_buf), psi_off,
               psi_buf != NULL ? cells * qd.na * 4u : 0u)};
        const mref sum = mr(bb(summary_buf), summary_off, TR_SUM_BYTES);
        st = sn_validate(&a, sum);
        if (st != BM_OK) return st;
        tr_need need;
        need_sn(lazy_cache_get(ctx), &need, p, qd.na, 0, 0);
        const sn_quad *qdp = &qd;
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmTransportScratch *sc) {
            return sn_core(ctx, cb, sc, &a, p, qdp, 0, sum.b, sum.off);
        });
    }
}

bm_status bm_gpu_transport_fld_step_f32_encode(
    bm_gpu_transport *ctx, void *cb_ptr, void *e_buf, size_t e_off,
    void *siga_buf, size_t siga_off, void *sigt_buf, size_t sigt_off,
    void *q_buf, size_t q_off, void *flux_buf, size_t flux_off,
    void *summary_buf, size_t summary_off,
    const bm_transport_fld_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_transport_fld_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t gc = cells_of(&p->grid) * p->n_groups;
        const fld_args a = {
            mr(bb(e_buf), e_off, gc * 4u), mr(bb(siga_buf), siga_off, gc * 4u),
            mr(bb(sigt_buf), sigt_off, gc * 4u),
            mr(bb(q_buf), q_off, q_buf != NULL ? gc * 4u : 0u),
            mr(bb(flux_buf), flux_off, flux_buf != NULL ? gc * 12u : 0u)};
        const mref sum = mr(bb(summary_buf), summary_off, TR_SUM_BYTES);
        st = fld_validate(&a, sum);
        if (st != BM_OK) return st;
        tr_need need;
        need_fld(lazy_cache_get(ctx), &need, p, 0, FLD_PLAIN);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmTransportScratch *sc) {
            return fld_core(ctx, cb, sc, &a, p, 0, sum.b, sum.off,
                            p->max_iters, FLD_PLAIN);
        });
    }
}
