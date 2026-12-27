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

#include <baremetal/grid3d.h>
#include <baremetal/plasma.h>
#include <baremetal/timing.h>

// Hidden CPU workers from src/cpu_plasma.c for BM_PLASMA_HETERO.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_plasma_gather_range(const float *x, const float *e, const float *b,
                           float *ep, float *bp,
                           const bm_plasma_gather_params *p, uint32_t p0,
                           uint32_t p1, float *stats);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_plasma_push_range(const float *x, const float *u, const float *e,
                         const float *b, float *xo, float *uo,
                         const bm_plasma_push_params *p, uint32_t p0,
                         uint32_t p1, float *stats);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_plasma_collide_range(uint32_t n, const float *x, const float *u,
                            float *uo, const bm_plasma_collide_params *p,
                            uint32_t p0, uint32_t p1);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_plasma_collide_seam(uint32_t n, const float *x, const float *u,
                           float *uo, const bm_plasma_collide_params *p,
                           uint32_t s);

#define PL_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define PL_HETERO_SPLIT_CALLS 4u
#define PL_HETERO_GPU_CALLS 8u
#define PL_HETERO_CPU_CALLS 4u
#define PL_HETERO_WINDOW_CALLS 64u
#define PL_HETERO_RECENT 4u
#define PL_HETERO_RATE_WEIGHT 0.5
#define PL_HETERO_SNAP_RATIO 1.15
#define PL_HETERO_OH_CAP_NS 80000ull
#define PL_HETERO_HYSTERESIS 0.02
#define PL_HETERO_PLAN_MARGIN 0.97
#define PL_HETERO_CPU_PROBE 1.25
#define PL_HETERO_CPU_GUESS 8.0
#define PL_HETERO_CPU_AGE 0.95
#define PL_HETERO_MIN_FRAC 0.05
#define PL_HETERO_MAX_FRAC 0.97
#define PL_AUTO_GPU_MIN_WORK (1u << 15)
#define PL_EW_TG 256u
#define PL_RED_TG 256u
#define PL_SCAN_TG 1024u
#define PL_BRICK_TG 128u
#define PL_KCHUNK_PER_THREAD 2u
#define PL_PART_ALIGN 32u
#define PL_ACC_WORDS 8u
#define PL_SUM_BYTES ((size_t)BM_PLASMA_SUMMARY_WORDS * sizeof(uint32_t))
#define PL_ES_SCRATCH_CAP ((size_t)2u << 30)
#define PL_FFT_SLAB_CAP ((size_t)16u << 20)
#define PL_POOL_KEEP 8u
#define PL_BIG_NORM 1.0e18f
#define PL_PI 3.14159265358979323846

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_plasma_mode m)
{
    return m >= BM_PLASMA_AUTO && m <= BM_PLASMA_HETERO;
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

static inline size_t cells_of(const bm_plasma_grid *g)
{
    return (size_t)g->nx * g->ny * g->nz;
}

static float bits_f32(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static uint32_t f32_bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

static float hypot3_host(float a, float b, float c)
{
    const float m = fmaxf(fabsf(a), fmaxf(fabsf(b), fabsf(c)));
    if (m > PL_BIG_NORM) {
        const float x = a / m, y = b / m, z = c / m;
        return m * sqrtf(x * x + y * y + z * z);
    }
    return sqrtf(a * a + b * b + c * c);
}

// ---------------------------------------------------------------------------
// Host / MSL layout-matched parameter struct
// ---------------------------------------------------------------------------

typedef struct pl_gp {
    uint32_t n, nx, ny, nz;
    uint32_t tsc, periodic, vay, classical;
    uint32_t mode, has_rho, has_j, items;
    uint32_t nbx, nby, nbz, nbricks;
    uint32_t kchunk, ntot, step, cells;
    uint32_t key0, key1, save_old, inplace;
    uint32_t mb_set, mb_bits, hx, has_b;
    float dx, dy, dz, h2;
    float invx, invy, invz, dt;
    float lenx, leny, lenz, inv_c;
    float ilx, ily, ilz, qr;
    float qjx, qjy, qjz, c2;
    float bux, buy, buz, k0;
    float cbx, cby, cbz, cj;
    float cex, cey, cez, c0;
    float flog, ieps, sp0, sp1;
} pl_gp;

_Static_assert(sizeof(pl_gp) == 64u * 4u, "pl_gp layout");

static void gp_geo(pl_gp *g, const bm_plasma_grid *grid, bm_plasma_shape s)
{
    g->nx = grid->nx;
    g->ny = grid->ny;
    g->nz = grid->nz;
    g->cells = (uint32_t)cells_of(grid);
    g->tsc = s == BM_PLASMA_TSC ? 1u : 0u;
    g->periodic = grid->bc == BM_PLASMA_PERIODIC ? 1u : 0u;
    g->dx = grid->dx;
    g->dy = grid->dy;
    g->dz = grid->dz;
    const uint32_t n[3] = {grid->nx, grid->ny, grid->nz};
    const double d[3] = {grid->dx, grid->dy, grid->dz};
    float *inv[3] = {&g->invx, &g->invy, &g->invz};
    float *len[3] = {&g->lenx, &g->leny, &g->lenz};
    float *il[3] = {&g->ilx, &g->ily, &g->ilz};
    for (int a = 0; a < 3; a++) {
        *inv[a] = (float)(1.0 / d[a]);
        const double l = (double)n[a] * d[a];
        *len[a] = (float)l;
        *il[a] = (float)(1.0 / l);
    }
    g->nbx = div_up(grid->nx, BM_PLASMA_BRICK);
    g->nby = div_up(grid->ny, BM_PLASMA_BRICK);
    g->nbz = div_up(grid->nz, BM_PLASMA_BRICK);
    g->nbricks = g->nbx * g->nby * g->nbz;
}

static void gp_species(pl_gp *g, float q, float m, float dt, float c,
                       bm_plasma_pusher pusher)
{
    g->h2 = (float)((double)q * dt / (2.0 * m));
    g->dt = dt;
    g->classical = c <= 0.0f ? 1u : 0u;
    g->inv_c = c > 0.0f ? (float)(1.0 / (double)c) : 0.0f;
    g->c2 = c > 0.0f ? (float)(1.0 / ((double)c * c)) : 0.0f;
    g->vay = pusher == BM_PLASMA_VAY ? 1u : 0u;
}

static void gp_dep(pl_gp *g, const bm_plasma_grid *grid, float q, float dt,
                   int has_rho, int has_j)
{
    const double dv = (double)grid->dx * grid->dy * grid->dz;
    g->qr = (float)(q / dv);
    g->qjx = (float)(-(double)q / ((double)grid->dy * grid->dz * dt));
    g->qjy = (float)(-(double)q / ((double)grid->dx * grid->dz * dt));
    g->qjz = (float)(-(double)q / ((double)grid->dx * grid->dy * dt));
    g->has_rho = has_rho ? 1u : 0u;
    g->has_j = has_j ? 1u : 0u;
}

// Largest single-particle contribution to any cell times n, against
// FLT_MAX / 4: below it no accumulated value can overflow.
static int dep_bounded(const pl_gp *g, uint32_t n)
{
    double m = g->has_rho ? fabs((double)g->qr) : 0.0;
    if (g->has_j) {
        m = fmax(m, fabs((double)g->qjx));
        m = fmax(m, fabs((double)g->qjy));
        m = fmax(m, fabs((double)g->qjz));
    }
    return m * (double)n * 4.0 < (double)FLT_MAX / 4.0;
}

// ---------------------------------------------------------------------------
// Metal source
// ---------------------------------------------------------------------------

static NSString *pl_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define PL_NONFINITE 1u\n"
        "#define PL_RANGE 2u\n"
        "#define PL_MAX_ABS 1.0e18f\n"
        "#define PL_FMAX 3.40282347e+38f\n"
        "#define PL_BIG 1.0e18f\n"
        "#define PL_VAR_CAP 1.0e30f\n"
        "#define PL_MIN_LOG 2.0f\n"
        "#define PL_NO 0xFFFFFFFFu\n"
        "#define PL_TILE 7u\n"
        "#define PL_TILE_CELLS 343u\n"
        "#define PL_TWO_PI 6.28318530717958647692f\n"
        "\n"
        "struct pl_gp {\n"
        "    uint n, nx, ny, nz;\n"
        "    uint tsc, periodic, vay, classical;\n"
        "    uint mode, has_rho, has_j, items;\n"
        "    uint nbx, nby, nbz, nbricks;\n"
        "    uint kchunk, ntot, step, cells;\n"
        "    uint key0, key1, save_old, inplace;\n"
        "    uint mb_set, mb_bits, hx, has_b;\n"
        "    float dx, dy, dz, h2;\n"
        "    float invx, invy, invz, dt;\n"
        "    float lenx, leny, lenz, inv_c;\n"
        "    float ilx, ily, ilz, qr;\n"
        "    float qjx, qjy, qjz, c2;\n"
        "    float bux, buy, buz, k0;\n"
        "    float cbx, cby, cbz, cj;\n"
        "    float cex, cey, cez, c0;\n"
        "    float flog, ieps, sp0, sp1;\n"
        "};\n"
        "\n"
        "// ---- Small helpers (mirror src/cpu_plasma.c) ----\n"
        "\n"
        "static inline bool fin(float x) { return fabs(x) <= PL_FMAX; }\n"
        "\n"
        "static inline uint fin3(float3 v)\n"
        "{\n"
        "    return (fin(v.x) && fin(v.y) && fin(v.z)) ? 0u : PL_NONFINITE;\n"
        "}\n"
        "\n"
        "static inline void report(device atomic_uint *acc, uint f)\n"
        "{\n"
        "    if (f == 0u) return;\n"
        "    atomic_fetch_or_explicit(&acc[0], f, memory_order_relaxed);\n"
        "    if ((f & PL_NONFINITE) != 0u) {\n"
        "        atomic_fetch_add_explicit(&acc[1], 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void amax(device atomic_uint *a, float v)\n"
        "{\n"
        "    if (v > 0.0f) {\n"
        "        atomic_fetch_max_explicit(a, as_type<uint>(v), memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float3 load3(device const float *a, uint i)\n"
        "{\n"
        "    return float3(a[i * 3u], a[i * 3u + 1u], a[i * 3u + 2u]);\n"
        "}\n"
        "\n"
        "static inline void store3(device float *a, uint i, float3 v)\n"
        "{\n"
        "    a[i * 3u] = v.x;\n"
        "    a[i * 3u + 1u] = v.y;\n"
        "    a[i * 3u + 2u] = v.z;\n"
        "}\n"
        "\n"
        "static inline float dot3(float3 a, float3 b)\n"
        "{\n"
        "    return fma(a.z, b.z, fma(a.y, b.y, a.x * b.x));\n"
        "}\n"
        "\n"
        "static inline float3 cross3(float3 a, float3 b)\n"
        "{\n"
        "    return float3(fma(-a.z, b.y, a.y * b.z), fma(-a.x, b.z, a.z * b.x),\n"
        "                  fma(-a.y, b.x, a.x * b.y));\n"
        "}\n"
        "\n"
        "// Overflow-proof |v|.\n"
        "static inline float hyp3(float3 v)\n"
        "{\n"
        "    const float m = max(fabs(v.x), max(fabs(v.y), fabs(v.z)));\n"
        "    if (m > PL_BIG) {\n"
        "        const float3 s = float3(v.x / m, v.y / m, v.z / m);\n"
        "        return m * sqrt(dot3(s, s));\n"
        "    }\n"
        "    return sqrt(dot3(v, v));\n"
        "}\n"
        "\n"
        "static inline uint pn(constant pl_gp &p, int a)\n"
        "{\n"
        "    return a == 0 ? p.nx : (a == 1 ? p.ny : p.nz);\n"
        "}\n"
        "\n"
        "static inline float pinv(constant pl_gp &p, int a)\n"
        "{\n"
        "    return a == 0 ? p.invx : (a == 1 ? p.invy : p.invz);\n"
        "}\n"
        "\n"
        "static inline float plen(constant pl_gp &p, int a)\n"
        "{\n"
        "    return a == 0 ? p.lenx : (a == 1 ? p.leny : p.lenz);\n"
        "}\n"
        "\n"
        "static inline float pil(constant pl_gp &p, int a)\n"
        "{\n"
        "    return a == 0 ? p.ilx : (a == 1 ? p.ily : p.ilz);\n"
        "}\n"
        "\n"
        "static inline int wrapi(int i, int n)\n"
        "{\n"
        "    return i < 0 ? i + n : (i >= n ? i - n : i);\n"
        "}\n"
        "\n"
        "static inline int clampi(int i, int n)\n"
        "{\n"
        "    return i < 0 ? 0 : (i >= n ? n - 1 : i);\n"
        "}\n"
        "\n"
        "static inline uint pos_flags(float3 x, constant pl_gp &p)\n"
        "{\n"
        "    uint f = 0u;\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        if (!fin(x[a])) return PL_NONFINITE;\n"
        "        if (!(x[a] >= 0.0f && x[a] <= plen(p, a))) f |= PL_RANGE;\n"
        "    }\n"
        "    return f;\n"
        "}\n"
        "\n"
        "static inline uint vel_flags(float3 u)\n"
        "{\n"
        "    uint f = 0u;\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        if (!fin(u[a])) return PL_NONFINITE;\n"
        "        if (fabs(u[a]) > PL_MAX_ABS) f |= PL_RANGE;\n"
        "    }\n"
        "    return f;\n"
        "}\n"
        "\n"
        "// 1D weights at grid coordinate s: nodes b, b + 1 (CIC) or b .. b + 2 (TSC).\n"
        "static inline int shape_w(float s, bool tsc, thread float *w)\n"
        "{\n"
        "    if (!tsc) {\n"
        "        const float fl = floor(s);\n"
        "        const float f = s - fl;\n"
        "        w[0] = 1.0f - f;\n"
        "        w[1] = f;\n"
        "        w[2] = 0.0f;\n"
        "        return int(fl);\n"
        "    }\n"
        "    const float r = floor(s + 0.5f);\n"
        "    const float f = s - r;\n"
        "    const float a = 0.5f - f, c = 0.5f + f;\n"
        "    w[0] = 0.5f * a * a;\n"
        "    w[1] = fma(-f, f, 0.75f);\n"
        "    w[2] = 0.5f * c * c;\n"
        "    return int(r) - 1;\n"
        "}\n"
        "\n"
        "// Threadgroup reductions whose result every thread receives (at most 32\n"
        "// simdgroups).\n"
        "static inline float tg_sum(float v, threadgroup float *sh, uint sl, uint sg,\n"
        "                           uint nsg)\n"
        "{\n"
        "    v = simd_sum(v);\n"
        "    if (sl == 0u) sh[sg] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const float r = simd_sum(sl < nsg ? sh[sl] : 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline float tg_max(float v, threadgroup float *sh, uint sl, uint sg,\n"
        "                           uint nsg)\n"
        "{\n"
        "    v = simd_max(v);\n"
        "    if (sl == 0u) sh[sg] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const float r = simd_max(sl < nsg ? sh[sl] : 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline void tg_add(threadgroup atomic_uint *a, float v)\n"
        "{\n"
        "    uint old = atomic_load_explicit(a, memory_order_relaxed);\n"
        "    while (!atomic_compare_exchange_weak_explicit(\n"
        "        a, &old, as_type<uint>(as_type<float>(old) + v),\n"
        "        memory_order_relaxed, memory_order_relaxed)) {\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Yee gather ----\n"
        "\n"
        "struct st6 {\n"
        "    float w[2][3][3];\n"
        "    int i[2][3][3];\n"
        "};\n"
        "\n"
        "// W = 2 (CIC) or 3 (TSC) is a template argument so the stencil loops\n"
        "// unroll and st stays in registers.\n"
        "template <int W>\n"
        "static inline void stencil_make(float3 x, constant pl_gp &p, thread st6 &st)\n"
        "{\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        const float s = x[a] * pinv(p, a);\n"
        "        const int n = int(pn(p, a));\n"
        "        for (int h = 0; h < 2; h++) {\n"
        "            const int b = shape_w(h != 0 ? s - 0.5f : s, W == 3, st.w[h][a]);\n"
        "            for (int t = 0; t < W; t++) {\n"
        "                const int ii = b + t;\n"
        "                st.i[h][a][t] = p.periodic != 0u ? wrapi(ii, n) : clampi(ii, n);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "template <int W>\n"
        "static inline float comp(device const float *f, constant pl_gp &p,\n"
        "                         thread const st6 &st, int hx, int hy, int hz)\n"
        "{\n"
        "    float acc = 0.0f;\n"
        "    for (int k = 0; k < W; k++) {\n"
        "        float az = 0.0f;\n"
        "        for (int j = 0; j < W; j++) {\n"
        "            device const float *row =\n"
        "                f + (uint(st.i[hz][2][k]) * p.ny + uint(st.i[hy][1][j])) * p.nx;\n"
        "            float ax = 0.0f;\n"
        "            for (int i = 0; i < W; i++) {\n"
        "                ax = fma(st.w[hx][0][i], row[st.i[hx][0][i]], ax);\n"
        "            }\n"
        "            az = fma(st.w[hy][1][j], ax, az);\n"
        "        }\n"
        "        acc = fma(st.w[hz][2][k], az, acc);\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
        "\n"
        "template <int W>\n"
        "static inline void fields_at_w(float3 x, device const float *e,\n"
        "                               device const float *b, bool grid_b,\n"
        "                               constant pl_gp &p, thread float3 &ep,\n"
        "                               thread float3 &bp)\n"
        "{\n"
        "    st6 st;\n"
        "    stencil_make<W>(x, p, st);\n"
        "    const uint C = p.cells;\n"
        "    ep = float3(comp<W>(e, p, st, 1, 0, 0), comp<W>(e + C, p, st, 0, 1, 0),\n"
        "                comp<W>(e + 2u * C, p, st, 0, 0, 1));\n"
        "    if (!grid_b) {\n"
        "        bp = float3(p.bux, p.buy, p.buz);\n"
        "        return;\n"
        "    }\n"
        "    bp = float3(comp<W>(b, p, st, 0, 1, 1), comp<W>(b + C, p, st, 1, 0, 1),\n"
        "                comp<W>(b + 2u * C, p, st, 1, 1, 0));\n"
        "}\n"
        "\n"
        "static inline void fields_at(float3 x, device const float *e,\n"
        "                             device const float *b, bool grid_b,\n"
        "                             constant pl_gp &p, thread float3 &ep,\n"
        "                             thread float3 &bp)\n"
        "{\n"
        "    if (p.tsc != 0u) {\n"
        "        fields_at_w<3>(x, e, b, grid_b, p, ep, bp);\n"
        "    } else {\n"
        "        fields_at_w<2>(x, e, b, grid_b, p, ep, bp);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pushers ----\n"
        "\n"
        "static inline float gam(float3 u, constant pl_gp &p)\n"
        "{\n"
        "    if (p.classical != 0u) return 1.0f;\n"
        "    const float3 w = u * p.inv_c;\n"
        "    const float m = max(fabs(w.x), max(fabs(w.y), fabs(w.z)));\n"
        "    if (m > PL_BIG) return hyp3(w);\n"
        "    return sqrt(1.0f + dot3(w, w));\n"
        "}\n"
        "\n"
        "// u <- u^(n+1/2); returns gamma(u^(n+1/2)).\n"
        "static inline float push_u(thread float3 &u, float3 e, float3 b,\n"
        "                           constant pl_gp &p)\n"
        "{\n"
        "    const float h2 = p.h2;\n"
        "    if (p.vay == 0u) {\n"
        "        const float3 um = fma(e, float3(h2), u);\n"
        "        const float th = h2 / gam(um, p);\n"
        "        const float3 t = b * th;\n"
        "        const float sf = 2.0f / (1.0f + dot3(t, t));\n"
        "        const float3 s = t * sf;\n"
        "        const float3 w = um + cross3(um, t);\n"
        "        u = fma(e, float3(h2), um + cross3(w, s));\n"
        "        return gam(u, p);\n"
        "    }\n"
        "    const float ig = 1.0f / gam(u, p);\n"
        "    const float3 v = u * ig;\n"
        "    const float3 vb = cross3(v, b);\n"
        "    const float h = 2.0f * h2;\n"
        "    const float3 w = fma(vb, float3(h2), fma(e, float3(h), u));\n"
        "    const float3 tau = b * h2;\n"
        "    const float tau2 = dot3(tau, tau);\n"
        "    float gn = 1.0f;\n"
        "    if (p.classical == 0u) {\n"
        "        const float gw = gam(w, p);\n"
        "        const float sigma = fma(-1.0f, tau2, gw * gw);\n"
        "        const float ws = dot3(w, tau) * p.inv_c;\n"
        "        const float x4 = 4.0f * fma(ws, ws, tau2);\n"
        "        const float as = fabs(sigma);\n"
        "        float r;\n"
        "        if (as > 1.0e15f) {\n"
        "            const float q = (x4 / as) / as;\n"
        "            r = as * sqrt(1.0f + q);\n"
        "        } else {\n"
        "            r = sqrt(fma(sigma, sigma, x4));\n"
        "        }\n"
        "        const float g2 = sigma >= 0.0f ? 0.5f * (sigma + r)\n"
        "                                       : (0.5f * x4) / (r - sigma);\n"
        "        gn = sqrt(g2);\n"
        "    }\n"
        "    const float ign = 1.0f / gn;\n"
        "    const float3 t = tau * ign;\n"
        "    const float sc = 1.0f / (1.0f + dot3(t, t));\n"
        "    u = w + cross3(w + cross3(w, t), t * sc);\n"
        "    return gam(u, p);\n"
        "}\n"
        "\n"
        "// mode 0: per-particle fields; 1: Yee E and B; 2: Yee E and uniform B.\n"
        "kernel void pl_push(device const float *x [[buffer(0)]],\n"
        "                    device const float *u [[buffer(1)]],\n"
        "                    device const float *e [[buffer(2)]],\n"
        "                    device const float *b [[buffer(3)]],\n"
        "                    device float *xo [[buffer(4)]],\n"
        "                    device float *uo [[buffer(5)]],\n"
        "                    device float *xs [[buffer(6)]],\n"
        "                    device atomic_uint *acc [[buffer(7)]],\n"
        "                    constant pl_gp &p [[buffer(8)]],\n"
        "                    uint gid [[thread_position_in_grid]],\n"
        "                    uint sl [[thread_index_in_simdgroup]],\n"
        "                    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                    uint nsg [[simdgroups_per_threadgroup]],\n"
        "                    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sh[32];\n"
        "    float mu = 0.0f;\n"
        "    if (gid < p.n) {\n"
        "        float3 xp = load3(x, gid), up = load3(u, gid);\n"
        "        if (p.save_old != 0u) store3(xs, gid, xp);\n"
        "        const uint pf = pos_flags(xp, p);\n"
        "        uint fl = pf | vel_flags(up);\n"
        "        float3 ev = float3(0.0f), bv = float3(0.0f);\n"
        "        if (p.mode == 0u) {\n"
        "            ev = load3(e, gid);\n"
        "            bv = load3(b, gid);\n"
        "            fl |= fin3(ev) | fin3(bv);\n"
        "        } else if (pf == 0u && (fl & PL_NONFINITE) == 0u) {\n"
        "            fields_at(xp, e, b, p.mode == 1u, p, ev, bv);\n"
        "            fl |= fin3(ev) | fin3(bv);\n"
        "        }\n"
        "        if (fl == 0u) {\n"
        "            const float gm = push_u(up, ev, bv, p);\n"
        "            const float f = p.dt / gm;\n"
        "            uint nf = fin(gm) ? 0u : 1u, rg = 0u;\n"
        "            for (int a = 0; a < 3; a++) {\n"
        "                float xa = fma(up[a], f, xp[a]);\n"
        "                nf |= (fin(up[a]) && fin(xa)) ? 0u : 1u;\n"
        "                const float L = plen(p, a);\n"
        "                if (p.periodic != 0u) {\n"
        "                    const float q = xa * pil(p, a);\n"
        "                    nf |= fin(q) ? 0u : 1u;\n"
        "                    const float w = fma(-L, floor(q), xa);\n"
        "                    xa = (w >= L || w < 0.0f) ? 0.0f : w;\n"
        "                } else {\n"
        "                    if (xa < 0.0f) {\n"
        "                        xa = -xa;\n"
        "                        up[a] = -up[a];\n"
        "                    }\n"
        "                    if (xa > L) {\n"
        "                        xa = -fma(-2.0f, L, xa);\n"
        "                        up[a] = -up[a];\n"
        "                    }\n"
        "                    rg |= (xa < 0.0f || xa > L) ? 1u : 0u;\n"
        "                }\n"
        "                xp[a] = xa;\n"
        "            }\n"
        "            fl = nf != 0u ? PL_NONFINITE : (rg != 0u ? PL_RANGE : 0u);\n"
        "            if (fl == 0u) {\n"
        "                store3(xo, gid, xp);\n"
        "                store3(uo, gid, up);\n"
        "                mu = hyp3(up);\n"
        "            }\n"
        "        }\n"
        "        report(acc, fl);\n"
        "    }\n"
        "    mu = tg_max(mu, sh, sl, sg, nsg);\n"
        "    if (tid == 0u) amax(&acc[2], mu);\n"
        "}\n"
        "\n"
        "kernel void pl_gather(device const float *x [[buffer(0)]],\n"
        "                      device const float *e [[buffer(1)]],\n"
        "                      device const float *b [[buffer(2)]],\n"
        "                      device float *ep [[buffer(3)]],\n"
        "                      device float *bp [[buffer(4)]],\n"
        "                      device atomic_uint *acc [[buffer(5)]],\n"
        "                      constant pl_gp &p [[buffer(6)]],\n"
        "                      uint gid [[thread_position_in_grid]],\n"
        "                      uint sl [[thread_index_in_simdgroup]],\n"
        "                      uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                      uint nsg [[simdgroups_per_threadgroup]],\n"
        "                      uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sh[32];\n"
        "    float me = 0.0f, mb = 0.0f;\n"
        "    if (gid < p.n) {\n"
        "        const float3 xp = load3(x, gid);\n"
        "        uint fl = pos_flags(xp, p);\n"
        "        if (fl == 0u) {\n"
        "            float3 ev, bv;\n"
        "            fields_at(xp, e, b, true, p, ev, bv);\n"
        "            fl = fin3(ev) | fin3(bv);\n"
        "            if (fl == 0u) {\n"
        "                store3(ep, gid, ev);\n"
        "                store3(bp, gid, bv);\n"
        "                me = hyp3(ev);\n"
        "                mb = hyp3(bv);\n"
        "            }\n"
        "        }\n"
        "        report(acc, fl);\n"
        "    }\n"
        "    me = tg_max(me, sh, sl, sg, nsg);\n"
        "    if (tid == 0u) amax(&acc[3], me);\n"
        "    mb = tg_max(mb, sh, sl, sg, nsg);\n"
        "    if (tid == 0u) amax(&acc[4], mb);\n"
        "}\n"
        "\n"
        "// ---- Charge and Esirkepov current deposition ----\n"
        "\n"
        "struct dep_st {\n"
        "    int b[3];\n"
        "    int b1[3];\n"
        "    float w1[3][3];\n"
        "    float s0[3][4];\n"
        "    float s1[3][4];\n"
        "};\n"
        "\n"
        "// W = 2 (CIC) or 3 (TSC) as a template argument keeps st in registers: the\n"
        "// shapes move onto the common base by selects, not dynamic indices.\n"
        "template <int W>\n"
        "static inline uint dep_stencil_t(device const float *x0, device const float *x1,\n"
        "                                 uint pi, constant pl_gp &p, thread dep_st &st)\n"
        "{\n"
        "    const float3 xn = load3(x1, pi);\n"
        "    uint f = pos_flags(xn, p);\n"
        "    float3 xo = float3(0.0f);\n"
        "    if (p.has_j != 0u) {\n"
        "        xo = load3(x0, pi);\n"
        "        f |= pos_flags(xo, p);\n"
        "    }\n"
        "    if (f != 0u) return f;\n"
        "    const bool tsc = W == 3;\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        st.b1[a] = shape_w(xn[a] * pinv(p, a), tsc, st.w1[a]);\n"
        "        if (p.has_j == 0u) {\n"
        "            st.b[a] = st.b1[a];\n"
        "            continue;\n"
        "        }\n"
        "        float w0[3];\n"
        "        int b0 = shape_w(xo[a] * pinv(p, a), tsc, w0);\n"
        "        const float dl = xn[a] - xo[a];\n"
        "        const float L = plen(p, a);\n"
        "        const int n = int(pn(p, a));\n"
        "        if (dl < -0.5f * L) b0 -= n;\n"
        "        if (dl > 0.5f * L) b0 += n;\n"
        "        const int df = st.b1[a] - b0;\n"
        "        if (df < -1 || df > 1) return PL_RANGE;\n"
        "        const int bb = min(b0, st.b1[a]);\n"
        "        st.b[a] = bb;\n"
        "        const bool o0 = b0 != bb, o1 = st.b1[a] != bb;\n"
        "        for (int t = 0; t < 4; t++) {\n"
        "            const int tl = t > 0 ? t - 1 : 0;\n"
        "            const float l0 = t < W ? w0[t < W ? t : 0] : 0.0f;\n"
        "            const float h0 = (t > 0 && tl < W) ? w0[tl < W ? tl : 0] : 0.0f;\n"
        "            const float l1 = t < W ? st.w1[a][t < W ? t : 0] : 0.0f;\n"
        "            const float h1 = (t > 0 && tl < W) ? st.w1[a][tl < W ? tl : 0] : 0.0f;\n"
        "            st.s0[a][t] = o0 ? h0 : l0;\n"
        "            st.s1[a][t] = o1 ? h1 : l1;\n"
        "        }\n"
        "    }\n"
        "    return 0u;\n"
        "}\n"
        "\n"
        "static inline uint dep_stencil(device const float *x0, device const float *x1,\n"
        "                               uint pi, constant pl_gp &p, thread dep_st &st)\n"
        "{\n"
        "    return p.tsc != 0u ? dep_stencil_t<3>(x0, x1, pi, p, st)\n"
        "                       : dep_stencil_t<2>(x0, x1, pi, p, st);\n"
        "}\n"
        "\n"
        "kernel void pl_zero_u32(device uint *b [[buffer(0)]],\n"
        "                        constant uint &cnt [[buffer(1)]],\n"
        "                        uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    const uint i = gid * 4u;\n"
        "    if (i >= cnt) return;\n"
        "    if (cnt - i >= 4u) {\n"
        "        ((device packed_uint4 *)b)[gid] = packed_uint4(0u);\n"
        "        return;\n"
        "    }\n"
        "    for (uint k = i; k < cnt; k++) b[k] = 0u;\n"
        "}\n"
        "\n"
        "// Bins particles into bricks of 4^3 cells by the wrapped base of their\n"
        "// stencil and flags every invalid one.\n"
        "kernel void pl_dep_count(device const float *x0 [[buffer(0)]],\n"
        "                         device const float *x1 [[buffer(1)]],\n"
        "                         device uint2 *br [[buffer(2)]],\n"
        "                         device atomic_uint *cnt [[buffer(3)]],\n"
        "                         device atomic_uint *acc [[buffer(4)]],\n"
        "                         constant pl_gp &p [[buffer(5)]],\n"
        "                         uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    dep_st st;\n"
        "    const uint f = dep_stencil(x0, x1, gid, p, st);\n"
        "    uint2 r = uint2(PL_NO, 0u);\n"
        "    if (f == 0u) {\n"
        "        const uint bx = uint(wrapi(st.b[0], int(p.nx))) >> 2;\n"
        "        const uint by = uint(wrapi(st.b[1], int(p.ny))) >> 2;\n"
        "        const uint bz = uint(wrapi(st.b[2], int(p.nz))) >> 2;\n"
        "        const uint bid = (bz * p.nby + by) * p.nbx + bx;\n"
        "        r = uint2(bid, atomic_fetch_add_explicit(&cnt[bid], 1u,\n"
        "                                                 memory_order_relaxed));\n"
        "    }\n"
        "    br[gid] = r;\n"
        "    report(acc, f);\n"
        "}\n"
        "\n"
        "// One threadgroup: brick offsets, work-item offsets (kchunk particles per\n"
        "// item), and the indirect dispatch arguments, in offs[0 .. 2 nb + 5).\n"
        "kernel void pl_scan(device const uint *cnt [[buffer(0)]],\n"
        "                    device uint *offs [[buffer(1)]],\n"
        "                    constant pl_gp &p [[buffer(2)]],\n"
        "                    uint tid [[thread_index_in_threadgroup]],\n"
        "                    uint tgs [[threads_per_threadgroup]],\n"
        "                    uint sl [[thread_index_in_simdgroup]],\n"
        "                    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                    uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup uint sa[32], sb[32], xa[32], xb[32];\n"
        "    const uint nb = p.nbricks, K = p.kchunk;\n"
        "    const uint per = (nb + tgs - 1u) / tgs;\n"
        "    const uint b0 = min(tid * per, nb), b1 = min(b0 + per, nb);\n"
        "    uint a = 0u, w = 0u;\n"
        "    for (uint b = b0; b < b1; b++) {\n"
        "        const uint c = cnt[b];\n"
        "        a += c;\n"
        "        w += (c + K - 1u) / K;\n"
        "    }\n"
        "    const uint ea = simd_prefix_exclusive_sum(a);\n"
        "    const uint ew = simd_prefix_exclusive_sum(w);\n"
        "    const uint ta = simd_sum(a), tw = simd_sum(w);\n"
        "    if (sl == 0u) {\n"
        "        sa[sg] = ta;\n"
        "        sb[sg] = tw;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        const uint va = sl < nsg ? sa[sl] : 0u;\n"
        "        const uint vw = sl < nsg ? sb[sl] : 0u;\n"
        "        xa[sl] = simd_prefix_exclusive_sum(va);\n"
        "        xb[sl] = simd_prefix_exclusive_sum(vw);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    a = ea + xa[sg];\n"
        "    w = ew + xb[sg];\n"
        "    for (uint b = b0; b < b1; b++) {\n"
        "        const uint c = cnt[b];\n"
        "        offs[b] = a;\n"
        "        offs[nb + 1u + b] = w;\n"
        "        a += c;\n"
        "        w += (c + K - 1u) / K;\n"
        "    }\n"
        "    if (tid == tgs - 1u) {\n"
        "        offs[nb] = a;\n"
        "        offs[2u * nb + 1u] = w;\n"
        "        offs[2u * nb + 2u] = max(w, 1u);\n"
        "        offs[2u * nb + 3u] = 1u;\n"
        "        offs[2u * nb + 4u] = 1u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pl_scatter(device const uint2 *br [[buffer(0)]],\n"
        "                       device const uint *offs [[buffer(1)]],\n"
        "                       device uint *sidx [[buffer(2)]],\n"
        "                       constant pl_gp &p [[buffer(3)]],\n"
        "                       uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    const uint2 r = br[gid];\n"
        "    if (r.x != PL_NO) sidx[offs[r.x] + r.y] = gid;\n"
        "}\n"
        "\n"
        "template <int W>\n"
        "static inline void dep_brick_particles(device const float *x0,\n"
        "                                       device const float *x1,\n"
        "                                       device const uint *sidx, uint pbeg,\n"
        "                                       uint pend, uint tid, uint tgs, int ox,\n"
        "                                       int oy, int oz, constant pl_gp &p,\n"
        "                                       threadgroup atomic_uint *tile)\n"
        "{\n"
        "    const int E = W + 1;\n"
        "    const float third = 1.0f / 3.0f;\n"
        "    for (uint q = pbeg + tid; q < pend; q += tgs) {\n"
        "        const uint pi = sidx[q];\n"
        "        dep_st st;\n"
        "        dep_stencil_t<W>(x0, x1, pi, p, st);\n"
        "        const int lx = wrapi(st.b[0], int(p.nx)) - ox;\n"
        "        const int ly = wrapi(st.b[1], int(p.ny)) - oy;\n"
        "        const int lz = wrapi(st.b[2], int(p.nz)) - oz;\n"
        "        if (p.has_rho != 0u) {\n"
        "            const int rx = lx + st.b1[0] - st.b[0];\n"
        "            const int ry = ly + st.b1[1] - st.b[1];\n"
        "            const int rz = lz + st.b1[2] - st.b[2];\n"
        "            for (int kk = 0; kk < W; kk++) {\n"
        "                const float wz = p.qr * st.w1[2][kk];\n"
        "                for (int jj = 0; jj < W; jj++) {\n"
        "                    const float wyz = wz * st.w1[1][jj];\n"
        "                    const int row = ((rz + kk) * 7 + (ry + jj)) * 7 + rx;\n"
        "                    for (int ii = 0; ii < W; ii++) {\n"
        "                        tg_add(&tile[uint(row + ii) * 4u], wyz * st.w1[0][ii]);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (p.has_j != 0u) {\n"
        "            float ds[3][4], pc[3][4];\n"
        "            for (int a = 0; a < 3; a++) {\n"
        "                float s = 0.0f;\n"
        "                for (int t = 0; t < 4; t++) {\n"
        "                    ds[a][t] = st.s1[a][t] - st.s0[a][t];\n"
        "                    s += t < E ? ds[a][t] : 0.0f;\n"
        "                    pc[a][t] = s;\n"
        "                }\n"
        "            }\n"
        "            for (int kk = 0; kk < E; kk++) {\n"
        "                for (int jj = 0; jj < E; jj++) {\n"
        "                    const int row = ((lz + kk) * 7 + (ly + jj)) * 7 + lx;\n"
        "                    const float ayz =\n"
        "                        fma(third * ds[1][jj], ds[2][kk],\n"
        "                            fma(0.5f, fma(ds[1][jj], st.s0[2][kk],\n"
        "                                          st.s0[1][jj] * ds[2][kk]),\n"
        "                                st.s0[1][jj] * st.s0[2][kk]));\n"
        "                    const float cx = p.qjx * ayz;\n"
        "                    for (int ii = 0; ii < E; ii++) {\n"
        "                        const float axz =\n"
        "                            fma(third * ds[0][ii], ds[2][kk],\n"
        "                                fma(0.5f, fma(ds[0][ii], st.s0[2][kk],\n"
        "                                              st.s0[0][ii] * ds[2][kk]),\n"
        "                                    st.s0[0][ii] * st.s0[2][kk]));\n"
        "                        const float axy =\n"
        "                            fma(third * ds[0][ii], ds[1][jj],\n"
        "                                fma(0.5f, fma(ds[0][ii], st.s0[1][jj],\n"
        "                                              st.s0[0][ii] * ds[1][jj]),\n"
        "                                    st.s0[0][ii] * st.s0[1][jj]));\n"
        "                        threadgroup atomic_uint *t = &tile[uint(row + ii) * 4u];\n"
        "                        tg_add(t + 1, cx * pc[0][ii]);\n"
        "                        tg_add(t + 2, p.qjy * axz * pc[1][jj]);\n"
        "                        tg_add(t + 3, p.qjz * axy * pc[2][kk]);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// One threadgroup per work item (up to kchunk particles of one brick): rho\n"
        "// and the three current components accumulate in a 7^3-cell threadgroup tile\n"
        "// that then flushes to the grids with one device atomic per touched value.\n"
        "kernel void pl_dep_brick(device const float *x0 [[buffer(0)]],\n"
        "                         device const float *x1 [[buffer(1)]],\n"
        "                         device const uint *sidx [[buffer(2)]],\n"
        "                         device const uint *offs [[buffer(3)]],\n"
        "                         device atomic_float *rho [[buffer(4)]],\n"
        "                         device atomic_float *jg [[buffer(5)]],\n"
        "                         constant pl_gp &p [[buffer(6)]],\n"
        "                         uint item [[threadgroup_position_in_grid]],\n"
        "                         uint tid [[thread_index_in_threadgroup]],\n"
        "                         uint tgs [[threads_per_threadgroup]])\n"
        "{\n"
        "    threadgroup atomic_uint tile[PL_TILE_CELLS * 4u];\n"
        "    const uint nb = p.nbricks;\n"
        "    device const uint *woff = offs + nb + 1u;\n"
        "    if (item >= woff[nb]) return;\n"
        "    uint lo = 0u, hi = nb;\n"
        "    while (hi - lo > 1u) {\n"
        "        const uint mid = (lo + hi) >> 1;\n"
        "        if (woff[mid] <= item) {\n"
        "            lo = mid;\n"
        "        } else {\n"
        "            hi = mid;\n"
        "        }\n"
        "    }\n"
        "    const uint bk = lo;\n"
        "    const uint pbeg = offs[bk] + (item - woff[bk]) * p.kchunk;\n"
        "    const uint pend = min(pbeg + p.kchunk, offs[bk + 1u]);\n"
        "    const uint plane_b = p.nbx * p.nby;\n"
        "    const uint bz = bk / plane_b, rem = bk - bz * plane_b;\n"
        "    const uint by = rem / p.nbx, bx = rem - by * p.nbx;\n"
        "    const int ox = int(bx * 4u), oy = int(by * 4u), oz = int(bz * 4u);\n"
        "    for (uint i = tid; i < PL_TILE_CELLS * 4u; i += tgs) {\n"
        "        atomic_store_explicit(&tile[i], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (p.tsc != 0u) {\n"
        "        dep_brick_particles<3>(x0, x1, sidx, pbeg, pend, tid, tgs, ox, oy, oz, p,\n"
        "                               tile);\n"
        "    } else {\n"
        "        dep_brick_particles<2>(x0, x1, sidx, pbeg, pend, tid, tgs, ox, oy, oz, p,\n"
        "                               tile);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint C = p.cells;\n"
        "    for (uint i = tid; i < PL_TILE_CELLS; i += tgs) {\n"
        "        float v[4];\n"
        "        bool any = false;\n"
        "        for (uint k = 0u; k < 4u; k++) {\n"
        "            v[k] = as_type<float>(\n"
        "                atomic_load_explicit(&tile[i * 4u + k], memory_order_relaxed));\n"
        "            any = any || v[k] != 0.0f;\n"
        "        }\n"
        "        if (!any) continue;\n"
        "        const uint lz = i / 49u, ly = (i / 7u) % 7u, lx = i % 7u;\n"
        "        const uint gx = (uint(ox) + lx) % p.nx;\n"
        "        const uint gy = (uint(oy) + ly) % p.ny;\n"
        "        const uint gz = (uint(oz) + lz) % p.nz;\n"
        "        const uint c = (gz * p.ny + gy) * p.nx + gx;\n"
        "        if (v[0] != 0.0f) {\n"
        "            atomic_fetch_add_explicit(&rho[c], v[0], memory_order_relaxed);\n"
        "        }\n"
        "        for (uint k = 1u; k < 4u; k++) {\n"
        "            if (v[k] != 0.0f) {\n"
        "                atomic_fetch_add_explicit(&jg[(k - 1u) * C + c], v[k],\n"
        "                                          memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pl_finite(device const float *a [[buffer(0)]],\n"
        "                      device atomic_uint *acc [[buffer(1)]],\n"
        "                      constant uint &cnt [[buffer(2)]],\n"
        "                      uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= cnt) return;\n"
        "    if (!fin(a[gid])) report(acc, PL_NONFINITE);\n"
        "}\n"
        "\n"
        "// ---- Yee updates ----\n"
        "\n"
        "kernel void pl_yee_b(device const float *e [[buffer(0)]],\n"
        "                     device float *b [[buffer(1)]],\n"
        "                     device atomic_uint *acc [[buffer(2)]],\n"
        "                     constant pl_gp &p [[buffer(3)]],\n"
        "                     uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.cells) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz, C = p.cells;\n"
        "    const uint i = gid % nx, t = gid / nx, j = t % ny, k = t / ny;\n"
        "    const uint ip = i + 1u == nx ? 0u : i + 1u;\n"
        "    const uint jp = j + 1u == ny ? 0u : j + 1u;\n"
        "    const uint kp = k + 1u == nz ? 0u : k + 1u;\n"
        "    const uint c = gid;\n"
        "    const uint ci = (k * ny + j) * nx + ip;\n"
        "    const uint cj = (k * ny + jp) * nx + i;\n"
        "    const uint ck = (kp * ny + j) * nx + i;\n"
        "    device const float *ex = e, *ey = e + C, *ez = e + 2u * C;\n"
        "    const float cx = p.cby * (ez[cj] - ez[c]) - p.cbz * (ey[ck] - ey[c]);\n"
        "    const float cy = p.cbz * (ex[ck] - ex[c]) - p.cbx * (ez[ci] - ez[c]);\n"
        "    const float cz = p.cbx * (ey[ci] - ey[c]) - p.cby * (ex[cj] - ex[c]);\n"
        "    const float3 nb = float3(b[c] - cx, b[C + c] - cy, b[2u * C + c] - cz);\n"
        "    b[c] = nb.x;\n"
        "    b[C + c] = nb.y;\n"
        "    b[2u * C + c] = nb.z;\n"
        "    report(acc, fin3(nb));\n"
        "}\n"
        "\n"
        "kernel void pl_yee_e(device float *e [[buffer(0)]],\n"
        "                     device const float *b [[buffer(1)]],\n"
        "                     device const float *jc [[buffer(2)]],\n"
        "                     device atomic_uint *acc [[buffer(3)]],\n"
        "                     constant pl_gp &p [[buffer(4)]],\n"
        "                     uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.cells) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz, C = p.cells;\n"
        "    const uint i = gid % nx, t = gid / nx, j = t % ny, k = t / ny;\n"
        "    const uint im = i == 0u ? nx - 1u : i - 1u;\n"
        "    const uint jm = j == 0u ? ny - 1u : j - 1u;\n"
        "    const uint km = k == 0u ? nz - 1u : k - 1u;\n"
        "    const uint c = gid;\n"
        "    const uint ci = (k * ny + j) * nx + im;\n"
        "    const uint cj = (k * ny + jm) * nx + i;\n"
        "    const uint ck = (km * ny + j) * nx + i;\n"
        "    device const float *bx = b, *by = b + C, *bz = b + 2u * C;\n"
        "    const float cx = p.cey * (bz[c] - bz[cj]) - p.cez * (by[c] - by[ck]);\n"
        "    const float cy = p.cez * (bx[c] - bx[ck]) - p.cex * (bz[c] - bz[ci]);\n"
        "    const float cz = p.cex * (by[c] - by[ci]) - p.cey * (bx[c] - bx[cj]);\n"
        "    const float3 ne = float3(e[c] + (cx - p.cj * jc[c]),\n"
        "                             e[C + c] + (cy - p.cj * jc[C + c]),\n"
        "                             e[2u * C + c] + (cz - p.cj * jc[2u * C + c]));\n"
        "    e[c] = ne.x;\n"
        "    e[C + c] = ne.y;\n"
        "    e[2u * C + c] = ne.z;\n"
        "    report(acc, fin3(ne));\n"
        "}\n"
        "\n"
        "// ---- Electrostatic solve ----\n"
        "\n"
        "// spec [nz, ny, hx] complex *= 1 / (eps0 K^2), K^2 = 0 -> 0.\n"
        "kernel void pl_pois(device float2 *spec [[buffer(0)]],\n"
        "                    device const float *kt [[buffer(1)]],\n"
        "                    constant pl_gp &p [[buffer(2)]],\n"
        "                    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    const uint hx = p.hx;\n"
        "    if (gid >= hx * p.ny * p.nz) return;\n"
        "    const uint i = gid % hx, t = gid / hx, j = t % p.ny, k = t / p.ny;\n"
        "    const float kyz = kt[hx + j] + kt[hx + p.ny + k];\n"
        "    const float k2 = kt[i] + kyz;\n"
        "    const float s = k2 > 0.0f ? p.ieps / k2 : 0.0f;\n"
        "    spec[gid] = spec[gid] * s;\n"
        "}\n"
        "\n"
        "kernel void pl_grad(device const float *phi [[buffer(0)]],\n"
        "                    device float *e [[buffer(1)]],\n"
        "                    device atomic_uint *acc [[buffer(2)]],\n"
        "                    constant pl_gp &p [[buffer(3)]],\n"
        "                    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.cells) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz, C = p.cells;\n"
        "    const uint i = gid % nx, t = gid / nx, j = t % ny, k = t / ny;\n"
        "    const uint ip = i + 1u == nx ? 0u : i + 1u;\n"
        "    const uint jp = j + 1u == ny ? 0u : j + 1u;\n"
        "    const uint kp = k + 1u == nz ? 0u : k + 1u;\n"
        "    const float p0 = phi[gid];\n"
        "    const float3 ev = float3((p0 - phi[(k * ny + j) * nx + ip]) * p.invx,\n"
        "                             (p0 - phi[(k * ny + jp) * nx + i]) * p.invy,\n"
        "                             (p0 - phi[(kp * ny + j) * nx + i]) * p.invz);\n"
        "    e[gid] = ev.x;\n"
        "    e[C + gid] = ev.y;\n"
        "    e[2u * C + gid] = ev.z;\n"
        "    report(acc, fin3(ev));\n"
        "}\n"
        "\n"
        "// ---- Diagnostics: per-threadgroup partial sums, maxima by atomics ----\n"
        "\n"
        "// Each threadgroup stores (max, sum of value / max) pairs so no partial\n"
        "// overflows: particles sum |u|^2 / (gamma + 1), the grid |E|^2 and |B|^2.\n"
        "kernel void pl_ke(device const float *u [[buffer(0)]],\n"
        "                  device float *part [[buffer(1)]],\n"
        "                  device atomic_uint *acc [[buffer(2)]],\n"
        "                  constant pl_gp &p [[buffer(3)]],\n"
        "                  uint gid [[thread_position_in_grid]],\n"
        "                  uint tg [[threadgroup_position_in_grid]],\n"
        "                  uint sl [[thread_index_in_simdgroup]],\n"
        "                  uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                  uint nsg [[simdgroups_per_threadgroup]],\n"
        "                  uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sh[32];\n"
        "    float mu = 0.0f, g = 1.0f;\n"
        "    if (gid < p.n) {\n"
        "        const float3 w = load3(u, gid);\n"
        "        mu = hyp3(w);\n"
        "        g = gam(w, p);\n"
        "    }\n"
        "    const float m = tg_max(mu, sh, sl, sg, nsg);\n"
        "    const float r = m > 0.0f ? mu / m : 0.0f;\n"
        "    const float s = tg_sum((r * r) / (g + 1.0f), sh, sl, sg, nsg);\n"
        "    if (tid == 0u) {\n"
        "        part[2u * tg] = m;\n"
        "        part[2u * tg + 1u] = s;\n"
        "        amax(&acc[2], m);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pl_fe(device const float *e [[buffer(0)]],\n"
        "                  device const float *b [[buffer(1)]],\n"
        "                  device float *part [[buffer(2)]],\n"
        "                  device atomic_uint *acc [[buffer(3)]],\n"
        "                  constant pl_gp &p [[buffer(4)]],\n"
        "                  uint gid [[thread_position_in_grid]],\n"
        "                  uint tg [[threadgroup_position_in_grid]],\n"
        "                  uint sl [[thread_index_in_simdgroup]],\n"
        "                  uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                  uint nsg [[simdgroups_per_threadgroup]],\n"
        "                  uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float sh[32];\n"
        "    float me = 0.0f, mb = 0.0f;\n"
        "    const uint C = p.cells;\n"
        "    if (gid < C) {\n"
        "        me = hyp3(float3(e[gid], e[C + gid], e[2u * C + gid]));\n"
        "        if (p.has_b != 0u) {\n"
        "            mb = hyp3(float3(b[gid], b[C + gid], b[2u * C + gid]));\n"
        "        }\n"
        "    }\n"
        "    const float ME = tg_max(me, sh, sl, sg, nsg);\n"
        "    const float re = ME > 0.0f ? me / ME : 0.0f;\n"
        "    const float se = tg_sum(re * re, sh, sl, sg, nsg);\n"
        "    const float MB = tg_max(mb, sh, sl, sg, nsg);\n"
        "    const float rb = MB > 0.0f ? mb / MB : 0.0f;\n"
        "    const float sb = tg_sum(rb * rb, sh, sl, sg, nsg);\n"
        "    if (tid == 0u) {\n"
        "        part[4u * tg] = ME;\n"
        "        part[4u * tg + 1u] = se;\n"
        "        part[4u * tg + 2u] = MB;\n"
        "        part[4u * tg + 3u] = sb;\n"
        "        amax(&acc[3], ME);\n"
        "        amax(&acc[4], MB);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Takizuka-Abe collisions ----\n"
        "\n"
        "static inline uint4 philox(uint4 c, uint2 k)\n"
        "{\n"
        "    for (int r = 0; r < 10; r++) {\n"
        "        const uint lo0 = 0xD2511F53u * c.x, hi0 = mulhi(0xD2511F53u, c.x);\n"
        "        const uint lo1 = 0xCD9E8D57u * c.z, hi1 = mulhi(0xCD9E8D57u, c.z);\n"
        "        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);\n"
        "        k += uint2(0x9E3779B9u, 0xBB67AE85u);\n"
        "    }\n"
        "    return c;\n"
        "}\n"
        "\n"
        "static inline uint gcd32(uint a, uint b)\n"
        "{\n"
        "    while (b != 0u) {\n"
        "        const uint t = a % b;\n"
        "        a = b;\n"
        "        b = t;\n"
        "    }\n"
        "    return a;\n"
        "}\n"
        "\n"
        "static inline uint cell_of(float3 x, constant pl_gp &p, thread uint &f)\n"
        "{\n"
        "    const uint pf = pos_flags(x, p);\n"
        "    if (pf != 0u) {\n"
        "        f |= pf;\n"
        "        return PL_NO;\n"
        "    }\n"
        "    uint c[3];\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        const int i = int(floor(x[a] * pinv(p, a)));\n"
        "        const int n = int(pn(p, a));\n"
        "        c[a] = uint(i >= n ? n - 1 : (i < 0 ? 0 : i));\n"
        "    }\n"
        "    return (c[2] * p.ny + c[1]) * p.nx + c[0];\n"
        "}\n"
        "\n"
        "static inline void ta_pair(device float *a, device float *b, float vs, uint4 r)\n"
        "{\n"
        "    const float gx = a[0] - b[0], gy = a[1] - b[1], gz = a[2] - b[2];\n"
        "    const float g = sqrt(fma(gz, gz, fma(gy, gy, gx * gx)));\n"
        "    if (!(g > 0.0f)) return;\n"
        "    float var = vs / g / g / g;\n"
        "    if (!(var <= PL_VAR_CAP)) var = PL_VAR_CAP;\n"
        "    const float u1 = float((r.x >> 8) + 1u) * 0x1.0p-24f;\n"
        "    const float u2 = float(r.y >> 8) * 0x1.0p-24f;\n"
        "    const float u3 = float(r.z >> 8) * 0x1.0p-24f;\n"
        "    const float z = sqrt(-2.0f * log(u1)) * cos(PL_TWO_PI * u2);\n"
        "    const float dl = z * sqrt(var);\n"
        "    const float d2 = dl * dl;\n"
        "    const float st = 2.0f * dl / (1.0f + d2);\n"
        "    const float omc = 2.0f * d2 / (1.0f + d2);\n"
        "    const float ph = PL_TWO_PI * u3;\n"
        "    const float sc = st * cos(ph), ss = st * sin(ph);\n"
        "    const float gp = sqrt(fma(gy, gy, gx * gx));\n"
        "    float3 dg;\n"
        "    if (gp > 0.0f) {\n"
        "        dg.x = fma(-gx, omc, fma(gx * gz / gp, sc, -(gy * g / gp) * ss));\n"
        "        dg.y = fma(-gy, omc, fma(gy * gz / gp, sc, (gx * g / gp) * ss));\n"
        "        dg.z = fma(-gp, sc, -gz * omc);\n"
        "    } else {\n"
        "        dg = float3(g * sc, g * ss, -g * omc);\n"
        "    }\n"
        "    for (int k = 0; k < 3; k++) {\n"
        "        a[k] = fma(0.5f, dg[k], a[k]);\n"
        "        b[k] = fma(-0.5f, dg[k], b[k]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Debye-screened Coulomb logarithm of a cell's cnt velocities, reduced\n"
        "// across the simdgroup that owns the cell.\n"
        "static inline float cell_log(device const float *u, uint cnt, uint sl,\n"
        "                             constant pl_gp &p)\n"
        "{\n"
        "    if (p.flog > 0.0f) return p.flog;\n"
        "    float3 m = float3(0.0f);\n"
        "    for (uint i = sl; i < cnt; i += 32u) m += load3(u, i);\n"
        "    const float inv = 1.0f / float(cnt);\n"
        "    m = float3(simd_sum(m.x), simd_sum(m.y), simd_sum(m.z)) * inv;\n"
        "    float mx = 0.0f;\n"
        "    for (uint i = sl; i < cnt; i += 32u) {\n"
        "        const float3 d = fabs(load3(u, i) - m);\n"
        "        mx = max(mx, max(d.x, max(d.y, d.z)));\n"
        "    }\n"
        "    mx = simd_max(mx);\n"
        "    float ln = PL_MIN_LOG;\n"
        "    if (mx > 0.0f) {\n"
        "        const float im = 1.0f / mx;\n"
        "        float s = 0.0f;\n"
        "        for (uint i = sl; i < cnt; i += 32u) {\n"
        "            const float3 d = (load3(u, i) - m) * im;\n"
        "            s = fma(d.x, d.x, s);\n"
        "            s = fma(d.y, d.y, s);\n"
        "            s = fma(d.z, d.z, s);\n"
        "        }\n"
        "        s = simd_sum(s);\n"
        "        const float lv2 = 2.0f * log(mx) + log(s * inv);\n"
        "        ln = fma(-0.5f, log(float(cnt)), fma(1.5f, lv2, p.c0));\n"
        "        if (!(ln >= PL_MIN_LOG)) ln = PL_MIN_LOG;\n"
        "    }\n"
        "    return ln;\n"
        "}\n"
        "\n"
        "// (a q + b) mod cnt for q < cnt: 32-bit while a q + b cannot overflow, as\n"
        "// 64-bit division costs far more on the GPU.\n"
        "static inline uint perm_rank(uint a, uint q, uint bo, uint cnt)\n"
        "{\n"
        "    if (cnt <= 65535u) return (a * q + bo) % cnt;\n"
        "    return uint((ulong(a) * q + bo) % cnt);\n"
        "}\n"
        "\n"
        "// The pairs of one cell, spread over the 32 threads of its simdgroup.\n"
        "// Ranks of different pairs never repeat, so the threads touch disjoint\n"
        "// particles; an odd cell's triplet (ranks 0-2, three dependent\n"
        "// collisions) runs on thread 0 while the others take the pairs from\n"
        "// rank 3 on.\n"
        "static inline void collide_cell(device float *uo, uint cnt, uint c, uint sl,\n"
        "                                constant pl_gp &p)\n"
        "{\n"
        "    const float vs = p.k0 * float(cnt) * cell_log(uo, cnt, sl, p);\n"
        "    const uint2 key = uint2(p.key0, p.key1);\n"
        "    const uint4 r0 = philox(uint4(c, 0xFFFFFFFFu, p.step, 0u), key);\n"
        "    uint a = 1u + r0.x % (cnt - 1u);\n"
        "    while (gcd32(a, cnt) != 1u) a = a + 1u == cnt ? 1u : a + 1u;\n"
        "    const uint bo = r0.y % cnt;\n"
        "    const uint first = (cnt & 1u) != 0u ? 3u : 0u;\n"
        "    if (first != 0u && sl == 0u) {\n"
        "        const uint t0[3] = {0u, 1u, 2u}, t1[3] = {1u, 2u, 0u};\n"
        "        for (uint t = 0u; t < 3u; t++) {\n"
        "            const uint4 r = philox(uint4(c, t, p.step, 0u), key);\n"
        "            const uint ra = perm_rank(a, t0[t], bo, cnt);\n"
        "            const uint rb = perm_rank(a, t1[t], bo, cnt);\n"
        "            ta_pair(uo + 3u * ra, uo + 3u * rb, 0.5f * vs, r);\n"
        "        }\n"
        "    }\n"
        "    const uint np = (cnt - first) / 2u;\n"
        "    for (uint k = sl; k < np; k += 32u) {\n"
        "        const uint rank = first + 2u * k;\n"
        "        const uint4 r = philox(uint4(c, first + k, p.step, 0u), key);\n"
        "        const uint ra = perm_rank(a, rank, bo, cnt);\n"
        "        const uint rb = perm_rank(a, rank + 1u, bo, cnt);\n"
        "        ta_pair(uo + 3u * ra, uo + 3u * rb, vs, r);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Cell heads among particles [0, n): the first particle of each cell. Flags\n"
        "// invalid positions, velocities on invalid positions, and cells out of order.\n"
        "kernel void pl_col_head(device const float *x [[buffer(0)]],\n"
        "                        device const float *u [[buffer(1)]],\n"
        "                        device uint *heads [[buffer(2)]],\n"
        "                        device atomic_uint *acc [[buffer(3)]],\n"
        "                        constant pl_gp &p [[buffer(4)]],\n"
        "                        uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    uint f = 0u;\n"
        "    const uint c = cell_of(load3(x, gid), p, f);\n"
        "    if (c != PL_NO) {\n"
        "        uint prev = PL_NO;\n"
        "        if (gid > 0u) {\n"
        "            uint ff = 0u;\n"
        "            prev = cell_of(load3(x, gid - 1u), p, ff);\n"
        "        }\n"
        "        if (prev != PL_NO && prev > c) f |= PL_RANGE;\n"
        "        if (gid == 0u || prev != c) {\n"
        "            const uint k = atomic_fetch_add_explicit(&acc[5], 1u,\n"
        "                                                     memory_order_relaxed);\n"
        "            heads[k] = gid;\n"
        "        }\n"
        "    } else {\n"
        "        f |= vel_flags(load3(u, gid));\n"
        "    }\n"
        "    report(acc, f);\n"
        "}\n"
        "\n"
        "// One simdgroup per head (grid-strided when unsorted inputs produce more\n"
        "// heads than cells): the cell's particles copy from u to uo and collide\n"
        "// there. A cell that runs past n (the GPU share) is left for the CPU.\n"
        "kernel void pl_col_cell(device const float *x [[buffer(0)]],\n"
        "                        device const float *u [[buffer(1)]],\n"
        "                        device float *uo [[buffer(2)]],\n"
        "                        device const uint *heads [[buffer(3)]],\n"
        "                        device atomic_uint *acc [[buffer(4)]],\n"
        "                        constant pl_gp &p [[buffer(5)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint sl [[thread_index_in_simdgroup]],\n"
        "                        uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    const uint nh = atomic_load_explicit(&acc[5], memory_order_relaxed);\n"
        "    const uint step = max(gsz >> 5, 1u);\n"
        "    for (uint cell = gid >> 5; cell < nh; cell += step) {\n"
        "        const uint h = heads[cell];\n"
        "        uint ff = 0u;\n"
        "        const uint c = cell_of(load3(x, h), p, ff);\n"
        "        uint e = p.ntot;\n"
        "        for (uint base = h + 1u; base < p.ntot; base += 32u) {\n"
        "            const uint q = base + sl;\n"
        "            uint f2 = 0u;\n"
        "            const bool out = q >= p.ntot || cell_of(load3(x, q), p, f2) != c;\n"
        "            const ulong m = ulong(simd_vote::vote_t(simd_ballot(out)));\n"
        "            if (m != 0ul) {\n"
        "                e = min(base + uint(ctz(m)), p.ntot);\n"
        "                break;\n"
        "            }\n"
        "        }\n"
        "        if (e > p.n) continue;\n"
        "        const uint cnt = e - h;\n"
        "        uint vf = 0u;\n"
        "        for (uint q = h + sl; q < e; q += 32u) vf |= vel_flags(load3(u, q));\n"
        "        vf = simd_or(vf);\n"
        "        if (vf != 0u) {\n"
        "            if (sl == 0u) report(acc, vf);\n"
        "            continue;\n"
        "        }\n"
        "        if (p.inplace == 0u) {\n"
        "            for (uint q = h + sl; q < e; q += 32u) store3(uo, q, load3(u, q));\n"
        "        }\n"
        "        if (cnt >= 2u) {\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "            collide_cell(uo + 3u * h, cnt, c, sl, p);\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "        uint f = 0u;\n"
        "        for (uint q = h + sl; q < e; q += 32u) f |= fin3(load3(uo, q));\n"
        "        f = simd_or(f);\n"
        "        if (sl == 0u) report(acc, f);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pl_finalize(device const uint *acc [[buffer(0)]],\n"
        "                        device uint *sum [[buffer(1)]],\n"
        "                        constant pl_gp &p [[buffer(2)]])\n"
        "{\n"
        "    const uint f = acc[0];\n"
        "    sum[0] = p.items;\n"
        "    sum[1] = acc[1];\n"
        "    sum[2] = acc[2];\n"
        "    sum[3] = (f & PL_NONFINITE) != 0u ? 1u : ((f & PL_RANGE) != 0u ? 2u : 0u);\n"
        "    sum[4] = acc[3];\n"
        "    sum[5] = p.mb_set != 0u ? p.mb_bits : acc[4];\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-device shader and pipeline cache
// ---------------------------------------------------------------------------

enum {
    P_ZERO, P_GATHER, P_PUSH, P_DCOUNT, P_SCAN, P_SCATTER, P_DBRICK,
    P_FINITE, P_YEE_B, P_YEE_E, P_POIS, P_GRAD, P_KE, P_FE, P_CHEAD,
    P_CCELL, P_FIN, P_NUM
};

static const char *const g_pl_pso_names[P_NUM] = {
    "pl_zero_u32", "pl_gather",   "pl_push",     "pl_dep_count",
    "pl_scan",     "pl_scatter",  "pl_dep_brick", "pl_finite",
    "pl_yee_b",    "pl_yee_e",    "pl_pois",     "pl_grad",
    "pl_ke",       "pl_fe",       "pl_col_head", "pl_col_cell",
    "pl_finalize"};

typedef struct pl_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> pso[P_NUM];
    struct pl_gpu_cache *next;
} pl_gpu_cache;

static pthread_mutex_t g_pl_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static pl_gpu_cache *g_pl_cache_head = NULL;

static void clear_pl_cache(pl_gpu_cache *n)
{
    n->dev = nil;
    n->lib = nil;
    n->ro_dummy = nil;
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

static pl_gpu_cache *get_pl_gpu_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_pl_cache_lock);
    for (pl_gpu_cache *c = g_pl_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_pl_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:pl_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_pl_cache_lock);
        return NULL;
    }
    pl_gpu_cache *n = (pl_gpu_cache *)calloc(1u, sizeof(pl_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating plasma GPU cache");
        pthread_mutex_unlock(&g_pl_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) {
        memset(n->ro_dummy.contents, 0, 256u);
    } else {
        set_msg(msg, msz, "failed to allocate plasma dummy buffer");
    }
    int ok = n->ro_dummy != nil;
    for (int i = 0; i < P_NUM && ok; i++) {
        n->pso[i] = make_pso(dev, lib, g_pl_pso_names[i], msg, msz);
        ok = n->pso[i] != nil;
    }
    if (!ok) {
        clear_pl_cache(n);
        free(n);
        pthread_mutex_unlock(&g_pl_cache_lock);
        return NULL;
    }
    n->next = g_pl_cache_head;
    g_pl_cache_head = n;
    pthread_mutex_unlock(&g_pl_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent scratch pool (no completion handlers)
// ---------------------------------------------------------------------------

enum {
    SC_ACC = 0,   // flags, non-finite count, maxima, head count
    SC_CNT = 1,   // particles per brick
    SC_OFF = 2,   // brick offsets, work-item offsets, indirect arguments
    SC_BR = 3,    // (brick, rank) per particle
    SC_SIDX = 4,  // binned particle order
    SC_XOLD = 5,  // positions before the push of an electromagnetic step
    SC_SPEC = 6,  // half spectrum of the electrostatic solve
    SC_HEADS = 7, // cell heads of the collision
    SC_SINK = 8,  // private writable sink for absent outputs
    SC_PRIV_COUNT = 9
};

enum { SC_SH_STAT = 0, SC_SH_PART = 1, SC_SH_KT = 2, SC_SH_COUNT = 3 };

typedef struct pl_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SC_SH_COUNT];
} pl_need;

@interface BmPlasmaScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmPlasmaScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmPlasmaScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmPlasmaScratch *sc, id<MTLDevice> dev, int slot,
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

static int sc_prepare(BmPlasmaScratch *sc, id<MTLDevice> dev,
                      const pl_need *need)
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need->priv[i] > 0u && !ensure_priv(sc, dev, i, need->priv[i])) {
            return 0;
        }
    }
    for (int i = 0; i < SC_SH_COUNT; i++) {
        if (need->sh[i] > 0u && !ensure_sh(sc, dev, i, need->sh[i])) return 0;
    }
    return 1;
}

// Slots stay in the pool while the GPU may still use them, so a command
// buffer that does not retain its references never sees one freed; idle
// slots beyond PL_POOL_KEEP are dropped.
@interface BmPlasmaScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmPlasmaScratch *> *_slots;
}
- (BmPlasmaScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmPlasmaScratch *)sc;
@end

@implementation BmPlasmaScratchPool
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
- (BmPlasmaScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmPlasmaScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmPlasmaScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmPlasmaScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmPlasmaScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    [_slots addObject:sc];
    NSUInteger i = 0u;
    while (_slots.count > PL_POOL_KEEP && i < _slots.count) {
        BmPlasmaScratch *cand = _slots[i];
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

enum { OP_GATHER = 0, OP_PUSH = 1, OP_COLLIDE = 2, OP_COUNT = 3 };
enum { PLAN_SPLIT = 0, PLAN_GPU = 1, PLAN_CPU = 2, PLAN_COUNT = 3 };

typedef struct pl_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double wall[PLAN_COUNT];
    double recent[PLAN_COUNT][PL_HETERO_RECENT];
    uint32_t nrecent[PLAN_COUNT];
    double cpu_alone_ns;
    uint32_t plan;
    uint32_t ph;
} pl_hetero_state;

struct bm_gpu_plasma {
    bm_plasma_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    pl_gpu_cache *cache;
    bm_gpu_grid3d *g3;
    BmPlasmaScratch *sync_scratch;
    BmPlasmaScratchPool *encode_pool;
    float user_split_frac;
    pl_hetero_state hetero[OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_plasma_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static pl_gpu_cache *lazy_cache_build(bm_gpu_plasma *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    pl_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_plasma_build_lock);
    if (c->cache == NULL) {
        pl_gpu_cache *built = get_pl_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    pl_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_plasma_build_lock);
    return out;
}

static pl_gpu_cache *lazy_cache_get(const bm_gpu_plasma *ctx_in)
{
    return lazy_cache_build((bm_gpu_plasma *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_plasma *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + PL_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_plasma *eng,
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
    if (*slot <= 0.0 || cur > (*slot) * PL_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = PL_HETERO_RATE_WEIGHT * cur +
                (1.0 - PL_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > PL_HETERO_OH_CAP_NS) ns = PL_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

// A plan's call time is the fastest of its last PL_HETERO_RECENT timed
// calls (fresh drops the older ones): a GPU waking from idle slows a call
// or two, not the plan, and a slowdown counts once it lasts that long.
static void plan_sample(pl_hetero_state *tr, uint32_t plan, uint64_t ns,
                        int fresh)
{
    if (fresh) tr->nrecent[plan] = 0u;
    tr->recent[plan][tr->nrecent[plan] % PL_HETERO_RECENT] = (double)ns;
    tr->nrecent[plan]++;
    const uint32_t k = tr->nrecent[plan] < PL_HETERO_RECENT
                           ? tr->nrecent[plan]
                           : PL_HETERO_RECENT;
    double m = tr->recent[plan][0];
    for (uint32_t i = 1u; i < k; i++) {
        if (tr->recent[plan][i] < m) m = tr->recent[plan][i];
    }
    tr->wall[plan] = m;
}

// Every window of PL_HETERO_WINDOW_CALLS calls on one shape: the first 4 run
// the split (the first of them waits for GPU timestamps and refits the
// rates), the next 8 the GPU alone, the next 4 the CPU alone when its last
// time or its rate puts it within reach of the faster of the other two, and
// the rest the plan with the lowest call time. The CPU alone competes only
// in a window that timed it, and its last time ages by PL_HETERO_CPU_AGE in
// every window that does not.
static int hetero_cpu_worth_probing(const pl_hetero_state *tr, double work)
{
    if (tr->plan == PLAN_CPU) return 1;
    const double a = tr->wall[PLAN_SPLIT], b = tr->wall[PLAN_GPU];
    const double best = (b > 0.0 && (a <= 0.0 || b < a)) ? b : a;
    if (best <= 0.0) return 0;
    if (tr->cpu_alone_ns > 0.0 &&
        tr->cpu_alone_ns <= PL_HETERO_CPU_PROBE * best) {
        return 1;
    }
    if (tr->cpu_rate <= 0.0) return 0;
    const double bound = tr->cpu_alone_ns > 0.0 ? PL_HETERO_CPU_PROBE
                                                : PL_HETERO_CPU_GUESS;
    return work / tr->cpu_rate <= bound * best;
}

static int hetero_plan_for_call(const bm_gpu_plasma *eng, int op,
                                uint64_t key, double work)
{
    if (eng->user_split_frac > 0.0f) return PLAN_SPLIT;
    const pl_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return PLAN_SPLIT;
    const uint32_t ph = tr->ph;
    const uint32_t gpu_end = PL_HETERO_SPLIT_CALLS + PL_HETERO_GPU_CALLS;
    if (ph < PL_HETERO_SPLIT_CALLS) return PLAN_SPLIT;
    if (ph < gpu_end) return PLAN_GPU;
    if (ph < gpu_end + PL_HETERO_CPU_CALLS &&
        hetero_cpu_worth_probing(tr, work)) {
        return PLAN_CPU;
    }
    return (int)tr->plan;
}

static void hetero_pick_plan(pl_hetero_state *tr)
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
            tr->wall[k] < PL_HETERO_PLAN_MARGIN * tr->wall[best]) {
            best = k;
        }
    }
    tr->plan = best;
}

static void hetero_next_call(pl_hetero_state *tr)
{
    tr->calls++;
    tr->ph++;
    tr->recal = 0u;
    if (tr->ph < PL_HETERO_WINDOW_CALLS) return;
    tr->ph = 0u;
    tr->recal = 1u;
    if (tr->plan != PLAN_CPU) {
        tr->wall[PLAN_CPU] = 0.0;
        tr->nrecent[PLAN_CPU] = 0u;
        tr->cpu_alone_ns *= PL_HETERO_CPU_AGE;
    }
}

static void hetero_record_plan(bm_gpu_plasma *eng, int op, uint64_t key,
                               int plan, uint64_t wall_ns)
{
    pl_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    // A probe's first half also pays for leaving the plan before it (and
    // gives a GPU time to raise its clock), so only its second half is
    // timed, and it starts the plan's record afresh.
    const uint32_t ph = tr->ph;
    const uint32_t start = PL_HETERO_SPLIT_CALLS +
                           (plan == PLAN_CPU ? PL_HETERO_GPU_CALLS : 0u);
    const uint32_t settle = (plan == PLAN_CPU ? PL_HETERO_CPU_CALLS
                                              : PL_HETERO_GPU_CALLS) / 2u;
    if (ph < start || ph >= start + settle) {
        plan_sample(tr, (uint32_t)plan, wall_ns, ph == start + settle);
        if (plan == PLAN_CPU) tr->cpu_alone_ns = tr->wall[PLAN_CPU];
        hetero_pick_plan(tr);
    }
    hetero_next_call(tr);
}

static int want_hetero_cal_wait(bm_gpu_plasma *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    pl_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls == 0u || tr->recal != 0u) ? 1 : 0;
}

static double hetero_choose_frac(bm_gpu_plasma *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    pl_hetero_state *tr = &eng->hetero[op];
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
                tr->gpu_frac = PL_HETERO_MIN_FRAC;
                return PL_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < PL_HETERO_MIN_FRAC) f = PL_HETERO_MIN_FRAC;
        if (f > PL_HETERO_MAX_FRAC) f = PL_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= PL_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)PL_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_plasma *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts, int record_wall, uint64_t wall_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    pl_hetero_state *tr = &eng->hetero[op];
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

// GPU particle count: a multiple of align in [align, total - align], or 0
// when total is too small to split.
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

static bm_plasma_mode resolve_mode(bm_gpu_plasma *eng, int any_priv,
                                   uint64_t work)
{
    if (eng->mode == BM_PLASMA_CPU) return BM_PLASMA_CPU;
    if (eng->mode == BM_PLASMA_GPU) return BM_PLASMA_GPU;
    if (eng->mode == BM_PLASMA_HETERO) return BM_PLASMA_HETERO;
    if (any_priv) return BM_PLASMA_GPU;
    if (work < PL_AUTO_GPU_MIN_WORK) return BM_PLASMA_CPU;
    return BM_PLASMA_GPU;
}

bm_status bm_gpu_plasma_create(void *device, void *queue, bm_plasma_mode mode,
                               bm_gpu_plasma **out, char *message,
                               size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid bm_gpu_plasma_create arguments");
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
        BmPlasmaScratch *sync_sc = [[BmPlasmaScratch alloc] init];
        BmPlasmaScratchPool *pool = [[BmPlasmaScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_grid3d *g3 = NULL;
        const bm_status gst =
            bm_gpu_grid3d_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_GRID3D_GPU, &g3, message, message_size);
        if (gst != BM_OK) {
            if (message != NULL && message_size > 0u && message[0] == '\0') {
                set_msg(message, message_size,
                        "failed to create the grid3d FFT engine");
            }
            return gst;
        }
        bm_gpu_plasma *eng = (bm_gpu_plasma *)calloc(1u, sizeof(bm_gpu_plasma));
        if (eng == NULL) {
            bm_gpu_grid3d_free(g3);
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->g3 = g3;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_PLASMA_CPU && mode != BM_PLASMA_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_plasma_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_plasma_free(bm_gpu_plasma *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        bm_gpu_grid3d_free(ctx->g3);
        ctx->g3 = NULL;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_plasma_set_split(bm_gpu_plasma *ctx, float gpu_frac)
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

// ---------------------------------------------------------------------------
// Encoding. Every op checks pipeline limits before it opens an encoder; the
// dispatches of one compute encoder run in order.
// ---------------------------------------------------------------------------

static void need_base(pl_need *need)
{
    memset(need, 0, sizeof *need);
    need->priv[SC_ACC] = PL_ACC_WORDS * 4u;
    need->priv[SC_SINK] = 64u;
}

static void need_dep(pl_need *need, uint32_t n, const bm_plasma_grid *g)
{
    const size_t nb = (size_t)div_up(g->nx, BM_PLASMA_BRICK) *
                      div_up(g->ny, BM_PLASMA_BRICK) *
                      div_up(g->nz, BM_PLASMA_BRICK);
    need->priv[SC_CNT] = nb * 4u;
    need->priv[SC_OFF] = (nb * 2u + 5u) * 4u;
    need->priv[SC_BR] = (size_t)n * 8u;
    need->priv[SC_SIDX] = (size_t)n * 4u;
}

static void need_stats(pl_need *need, uint32_t n, size_t cells)
{
    const size_t pk = ((size_t)n + PL_RED_TG - 1u) / PL_RED_TG;
    const size_t pf = (cells + PL_RED_TG - 1u) / PL_RED_TG;
    need->sh[SC_SH_PART] = (2u * pk + 4u * pf + 8u) * sizeof(float);
}

static int fits(pl_gpu_cache *c, int idx, uint32_t pref)
{
    return check_tg_fit(c->pso[idx], tg_width(c->pso[idx], pref));
}

static int base_fits(pl_gpu_cache *c)
{
    return fits(c, P_ZERO, PL_EW_TG) && check_tg_fit(c->pso[P_FIN], 1u);
}

static int dep_fits(pl_gpu_cache *c)
{
    return fits(c, P_DCOUNT, PL_EW_TG) && fits(c, P_SCAN, PL_SCAN_TG) &&
           fits(c, P_SCATTER, PL_EW_TG) && fits(c, P_DBRICK, PL_BRICK_TG) &&
           fits(c, P_FINITE, PL_EW_TG);
}

// The reductions need whole threadgroups of PL_RED_TG threads.
static int stats_fits(pl_gpu_cache *c)
{
    return check_tg_fit(c->pso[P_KE], PL_RED_TG) &&
           check_tg_fit(c->pso[P_FE], PL_RED_TG);
}

static void enc_1d(id<MTLComputeCommandEncoder> enc,
                   id<MTLComputePipelineState> pso, uint32_t count)
{
    const uint32_t w = tg_width(pso, PL_EW_TG);
    [enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(w, 1u, 1u)];
}

static void enc_zero(id<MTLComputeCommandEncoder> enc, pl_gpu_cache *c,
                     id<MTLBuffer> buf, size_t off, uint32_t words)
{
    if (words == 0u) return;
    [enc setComputePipelineState:c->pso[P_ZERO]];
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBytes:&words length:sizeof words atIndex:1u];
    enc_1d(enc, c->pso[P_ZERO], div_up(words, 4u));
}

static void enc_finite(id<MTLComputeCommandEncoder> enc, pl_gpu_cache *c,
                       BmPlasmaScratch *sc, id<MTLBuffer> buf, size_t off,
                       uint32_t count)
{
    if (count == 0u) return;
    [enc setComputePipelineState:c->pso[P_FINITE]];
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:1u];
    [enc setBytes:&count length:sizeof count atIndex:2u];
    enc_1d(enc, c->pso[P_FINITE], count);
}

static void enc_fin(id<MTLComputeCommandEncoder> enc, pl_gpu_cache *c,
                    BmPlasmaScratch *sc, id<MTLBuffer> sum, size_t so,
                    uint32_t items, int mb_set, float mb)
{
    if (sum == nil) return;
    pl_gp gp;
    memset(&gp, 0, sizeof gp);
    gp.items = items;
    gp.mb_set = mb_set ? 1u : 0u;
    gp.mb_bits = f32_bits(mb);
    [enc setComputePipelineState:c->pso[P_FIN]];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:0u];
    [enc setBuffer:sum offset:so atIndex:1u];
    [enc setBytes:&gp length:sizeof gp atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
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

static inline id<MTLBuffer> rd_or(pl_gpu_cache *c, mref r)
{
    return r.b != nil ? r.b : c->ro_dummy;
}

static inline size_t rd_off(mref r) { return r.b != nil ? r.off : 0u; }

static inline id<MTLBuffer> wr_or(BmPlasmaScratch *sc, mref r)
{
    return r.b != nil ? r.b : sc->_priv[SC_SINK];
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

// Particle diagnostics of u [n, 3]: partials of sum |u|^2 / (gamma + 1) and
// max |u|.
static void enc_ke(id<MTLComputeCommandEncoder> enc, pl_gpu_cache *c,
                   BmPlasmaScratch *sc, mref u, uint32_t n, float cval)
{
    if (n == 0u) return;
    pl_gp gp;
    memset(&gp, 0, sizeof gp);
    gp.n = n;
    gp.classical = cval > 0.0f ? 0u : 1u;
    gp.inv_c = cval > 0.0f ? (float)(1.0 / (double)cval) : 0.0f;
    [enc setComputePipelineState:c->pso[P_KE]];
    [enc setBuffer:u.b offset:u.off atIndex:0u];
    [enc setBuffer:sc->_sh[SC_SH_PART] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:2u];
    [enc setBytes:&gp length:sizeof gp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, PL_RED_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PL_RED_TG, 1u, 1u)];
}

// Grid diagnostics of E (and B) after the particle partials.
static void enc_fe(id<MTLComputeCommandEncoder> enc, pl_gpu_cache *c,
                   BmPlasmaScratch *sc, mref e, mref b, uint32_t n,
                   uint32_t cells)
{
    pl_gp gp;
    memset(&gp, 0, sizeof gp);
    gp.cells = cells;
    gp.has_b = b.b != nil ? 1u : 0u;
    const size_t pk = ((size_t)n + PL_RED_TG - 1u) / PL_RED_TG;
    [enc setComputePipelineState:c->pso[P_FE]];
    [enc setBuffer:e.b offset:e.off atIndex:0u];
    [enc setBuffer:rd_or(c, b) offset:rd_off(b) atIndex:1u];
    [enc setBuffer:sc->_sh[SC_SH_PART]
            offset:2u * pk * sizeof(float)
           atIndex:2u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:3u];
    [enc setBytes:&gp length:sizeof gp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(cells, PL_RED_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PL_RED_TG, 1u, 1u)];
}

// Sums of the (max, scaled sum) partials in double: [0] particles,
// [1] |E|^2, [2] |B|^2.
static void read_stats(BmPlasmaScratch *sc, uint32_t n, uint32_t cells,
                       double *out)
{
    const float *p = (const float *)sc->_sh[SC_SH_PART].contents;
    const size_t pk = ((size_t)n + PL_RED_TG - 1u) / PL_RED_TG;
    const size_t pf = ((size_t)cells + PL_RED_TG - 1u) / PL_RED_TG;
    out[0] = out[1] = out[2] = 0.0;
    for (size_t i = 0u; i < pk; i++) {
        const double mk = p[2u * i];
        out[0] += mk * mk * p[2u * i + 1u];
    }
    const float *f = p + 2u * pk;
    for (size_t i = 0u; i < pf; i++) {
        const double me = f[4u * i], mb = f[4u * i + 2u];
        out[1] += me * me * f[4u * i + 1u];
        out[2] += mb * mb * f[4u * i + 3u];
    }
}

// ---- Gather ----

typedef struct gather_args {
    mref x, e, b, ep, bp;
} gather_args;

static bm_status gather_core(bm_gpu_plasma *ctx, id<MTLCommandBuffer> cb,
                             BmPlasmaScratch *sc, uint32_t n,
                             const gather_args *a,
                             const bm_plasma_gather_params *p,
                             id<MTLBuffer> sum, size_t so)
{
    pl_gpu_cache *c = lazy_cache_get(ctx);
    if (!base_fits(c) || !fits(c, P_GATHER, PL_EW_TG)) return BM_ERR_METAL;
    pl_gp gp;
    memset(&gp, 0, sizeof gp);
    gp_geo(&gp, &p->grid, p->shape);
    gp.n = n;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, PL_ACC_WORDS);
    if (n > 0u) {
        [enc setComputePipelineState:c->pso[P_GATHER]];
        [enc setBuffer:a->x.b offset:a->x.off atIndex:0u];
        [enc setBuffer:a->e.b offset:a->e.off atIndex:1u];
        [enc setBuffer:a->b.b offset:a->b.off atIndex:2u];
        [enc setBuffer:a->ep.b offset:a->ep.off atIndex:3u];
        [enc setBuffer:a->bp.b offset:a->bp.off atIndex:4u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:5u];
        [enc setBytes:&gp length:sizeof gp atIndex:6u];
        enc_1d(enc, c->pso[P_GATHER], n);
    }
    enc_fin(enc, c, sc, sum, so, n, 0, 0.0f);
    [enc endEncoding];
    return BM_OK;
}

// ---- Push ----

typedef struct push_args {
    mref x, u, e, b, xo, uo;
} push_args;

// One push dispatch: mode 0 per-particle fields, 1 Yee grids, 2 Yee E and
// uniform B; xs (optional) receives the input positions.
static void enc_push(id<MTLComputeCommandEncoder> enc, pl_gpu_cache *c,
                     BmPlasmaScratch *sc, const pl_gp *gp, mref x, mref u,
                     mref e, mref b, mref xo, mref uo, id<MTLBuffer> xs)
{
    [enc setComputePipelineState:c->pso[P_PUSH]];
    [enc setBuffer:x.b offset:x.off atIndex:0u];
    [enc setBuffer:u.b offset:u.off atIndex:1u];
    [enc setBuffer:e.b offset:e.off atIndex:2u];
    [enc setBuffer:rd_or(c, b) offset:rd_off(b) atIndex:3u];
    [enc setBuffer:xo.b offset:xo.off atIndex:4u];
    [enc setBuffer:uo.b offset:uo.off atIndex:5u];
    [enc setBuffer:xs != nil ? xs : sc->_priv[SC_SINK] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:7u];
    [enc setBytes:gp length:sizeof *gp atIndex:8u];
    enc_1d(enc, c->pso[P_PUSH], gp->n);
}

static bm_status push_core(bm_gpu_plasma *ctx, id<MTLCommandBuffer> cb,
                           BmPlasmaScratch *sc, uint32_t n,
                           const push_args *a, const bm_plasma_push_params *p,
                           id<MTLBuffer> sum, size_t so)
{
    pl_gpu_cache *c = lazy_cache_get(ctx);
    if (!base_fits(c) || !fits(c, P_PUSH, PL_EW_TG)) return BM_ERR_METAL;
    pl_gp gp;
    memset(&gp, 0, sizeof gp);
    gp_geo(&gp, &p->grid, p->shape);
    gp_species(&gp, p->q, p->m, p->dt, p->c, p->pusher);
    gp.n = n;
    gp.mode = (p->flags & BM_PLASMA_PUSH_GATHER) != 0u ? 1u : 0u;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, PL_ACC_WORDS);
    if (n > 0u) enc_push(enc, c, sc, &gp, a->x, a->u, a->e, a->b, a->xo,
                         a->uo, nil);
    enc_fin(enc, c, sc, sum, so, n, 0, 0.0f);
    [enc endEncoding];
    return BM_OK;
}

// ---- Deposition ----

// Bins the particles of gp (n, has_rho, has_j) into bricks and scatters
// them through threadgroup tiles into rho and j, which must be zero.
static void enc_dep_body(id<MTLComputeCommandEncoder> enc, pl_gpu_cache *c,
                         BmPlasmaScratch *sc, pl_gp *gp, mref x0, mref x1,
                         mref rho, mref j)
{
    const uint32_t nb = gp->nbricks;
    const uint32_t wb = tg_width(c->pso[P_DBRICK], PL_BRICK_TG);
    const uint32_t ws = tg_width(c->pso[P_SCAN], PL_SCAN_TG);
    gp->kchunk = wb * PL_KCHUNK_PER_THREAD;
    enc_zero(enc, c, sc->_priv[SC_CNT], 0u, nb);
    if (gp->n == 0u) return;
    id<MTLBuffer> x0b = rd_or(c, x0);
    const size_t x0o = rd_off(x0);
    [enc setComputePipelineState:c->pso[P_DCOUNT]];
    [enc setBuffer:x0b offset:x0o atIndex:0u];
    [enc setBuffer:x1.b offset:x1.off atIndex:1u];
    [enc setBuffer:sc->_priv[SC_BR] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[SC_CNT] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:4u];
    [enc setBytes:gp length:sizeof *gp atIndex:5u];
    enc_1d(enc, c->pso[P_DCOUNT], gp->n);
    [enc setComputePipelineState:c->pso[P_SCAN]];
    [enc setBuffer:sc->_priv[SC_CNT] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[SC_OFF] offset:0u atIndex:1u];
    [enc setBytes:gp length:sizeof *gp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ws, 1u, 1u)];
    [enc setComputePipelineState:c->pso[P_SCATTER]];
    [enc setBuffer:sc->_priv[SC_BR] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[SC_OFF] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[SC_SIDX] offset:0u atIndex:2u];
    [enc setBytes:gp length:sizeof *gp atIndex:3u];
    enc_1d(enc, c->pso[P_SCATTER], gp->n);
    [enc setComputePipelineState:c->pso[P_DBRICK]];
    [enc setBuffer:x0b offset:x0o atIndex:0u];
    [enc setBuffer:x1.b offset:x1.off atIndex:1u];
    [enc setBuffer:sc->_priv[SC_SIDX] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[SC_OFF] offset:0u atIndex:3u];
    [enc setBuffer:wr_or(sc, rho) offset:rd_off(rho) atIndex:4u];
    [enc setBuffer:wr_or(sc, j) offset:rd_off(j) atIndex:5u];
    [enc setBytes:gp length:sizeof *gp atIndex:6u];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_OFF]
                           indirectBufferOffset:((size_t)nb * 2u + 2u) * 4u
                          threadsPerThreadgroup:MTLSizeMake(wb, 1u, 1u)];
}

// Zeroes rho and j, deposits, and scans them for non-finite values when the
// deposit could overflow.
static void enc_deposit(id<MTLComputeCommandEncoder> enc, pl_gpu_cache *c,
                        BmPlasmaScratch *sc, pl_gp *gp, mref x0, mref x1,
                        mref rho, mref j)
{
    const uint32_t cells = gp->cells;
    if (rho.b != nil) enc_zero(enc, c, rho.b, rho.off, cells);
    if (j.b != nil) enc_zero(enc, c, j.b, j.off, 3u * cells);
    enc_dep_body(enc, c, sc, gp, x0, x1, rho, j);
    if (gp->n > 0u && !dep_bounded(gp, gp->n)) {
        if (rho.b != nil) enc_finite(enc, c, sc, rho.b, rho.off, cells);
        if (j.b != nil) enc_finite(enc, c, sc, j.b, j.off, 3u * cells);
    }
}

typedef struct dep_args {
    mref xo, xn, rho, j;
} dep_args;

static bm_status deposit_core(bm_gpu_plasma *ctx, id<MTLCommandBuffer> cb,
                              BmPlasmaScratch *sc, uint32_t n,
                              const dep_args *a,
                              const bm_plasma_deposit_params *p,
                              id<MTLBuffer> sum, size_t so)
{
    pl_gpu_cache *c = lazy_cache_get(ctx);
    if (!base_fits(c) || !dep_fits(c)) return BM_ERR_METAL;
    pl_gp gp;
    memset(&gp, 0, sizeof gp);
    gp_geo(&gp, &p->grid, p->shape);
    gp_dep(&gp, &p->grid, p->q, p->dt, a->rho.b != nil, a->j.b != nil);
    gp.n = n;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, PL_ACC_WORDS);
    enc_deposit(enc, c, sc, &gp, a->j.b != nil ? a->xo : mr(nil, 0u, 0u),
                a->xn, a->rho, a->j);
    enc_fin(enc, c, sc, sum, so, n, 0, 0.0f);
    [enc endEncoding];
    return BM_OK;
}

// ---- Electromagnetic step ----

typedef struct em_args {
    mref x, u, e, b, j;
} em_args;

static void enc_yee(id<MTLComputeCommandEncoder> enc, pl_gpu_cache *c,
                    BmPlasmaScratch *sc, const pl_gp *gp, mref e, mref b,
                    mref j, int which)
{
    if (which == 0) {
        [enc setComputePipelineState:c->pso[P_YEE_B]];
        [enc setBuffer:e.b offset:e.off atIndex:0u];
        [enc setBuffer:b.b offset:b.off atIndex:1u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:2u];
        [enc setBytes:gp length:sizeof *gp atIndex:3u];
        enc_1d(enc, c->pso[P_YEE_B], gp->cells);
        return;
    }
    [enc setComputePipelineState:c->pso[P_YEE_E]];
    [enc setBuffer:e.b offset:e.off atIndex:0u];
    [enc setBuffer:b.b offset:b.off atIndex:1u];
    [enc setBuffer:j.b offset:j.off atIndex:2u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:3u];
    [enc setBytes:gp length:sizeof *gp atIndex:4u];
    enc_1d(enc, c->pso[P_YEE_E], gp->cells);
}

static void gp_em(pl_gp *gp, uint32_t n, const bm_plasma_em_params *p)
{
    memset(gp, 0, sizeof *gp);
    gp_geo(gp, &p->grid, p->shape);
    gp_species(gp, p->q, p->m, p->dt, p->c, p->pusher);
    gp_dep(gp, &p->grid, p->q, p->dt, 0, 1);
    gp->n = n;
    gp->mode = 1u;
    gp->save_old = 1u;
    const double hdt = 0.5 * p->dt, c2dt = (double)p->c * p->c * p->dt;
    const double d[3] = {p->grid.dx, p->grid.dy, p->grid.dz};
    gp->cbx = (float)(hdt / d[0]);
    gp->cby = (float)(hdt / d[1]);
    gp->cbz = (float)(hdt / d[2]);
    gp->cex = (float)(c2dt / d[0]);
    gp->cey = (float)(c2dt / d[1]);
    gp->cez = (float)(c2dt / d[2]);
    gp->cj = (float)((double)p->dt / p->eps0);
}

static bm_status em_core(bm_gpu_plasma *ctx, id<MTLCommandBuffer> cb,
                         BmPlasmaScratch *sc, uint32_t n, const em_args *a,
                         const bm_plasma_em_params *p, int stats,
                         id<MTLBuffer> sum, size_t so)
{
    pl_gpu_cache *c = lazy_cache_get(ctx);
    if (!base_fits(c) || !dep_fits(c) || !fits(c, P_PUSH, PL_EW_TG) ||
        !fits(c, P_YEE_B, PL_EW_TG) || !fits(c, P_YEE_E, PL_EW_TG) ||
        (stats && !stats_fits(c))) {
        return BM_ERR_METAL;
    }
    pl_gp gp;
    gp_em(&gp, n, p);
    const mref xold = mr(sc->_priv[SC_XOLD], 0u, (size_t)n * 12u);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, PL_ACC_WORDS);
    for (uint32_t s = 0u; s < p->n_substeps; s++) {
        if (n > 0u) {
            enc_push(enc, c, sc, &gp, a->x, a->u, a->e, a->b, a->x, a->u,
                     sc->_priv[SC_XOLD]);
        }
        enc_deposit(enc, c, sc, &gp, xold, a->x, mr(nil, 0u, 0u), a->j);
        enc_yee(enc, c, sc, &gp, a->e, a->b, a->j, 0);
        enc_yee(enc, c, sc, &gp, a->e, a->b, a->j, 1);
        enc_yee(enc, c, sc, &gp, a->e, a->b, a->j, 0);
    }
    if (stats) {
        enc_zero(enc, c, sc->_priv[SC_ACC], 2u * sizeof(uint32_t), 1u);
        enc_ke(enc, c, sc, a->u, n, p->c);
        enc_fe(enc, c, sc, a->e, a->b, n, gp.cells);
    }
    enc_fin(enc, c, sc, sum, so, n, 0, 0.0f);
    [enc endEncoding];
    return BM_OK;
}

// ---- Electrostatic step ----

typedef struct es_args {
    mref x, u, rho, phi, e;
} es_args;

static size_t es_spec_bytes(const bm_plasma_grid *g)
{
    return (size_t)g->nz * g->ny * (g->nx / 2u + 1u) * 8u;
}

// Upper bound of the grid3d scratch one substep holds until its command
// buffer completes: two transforms, each a half spectrum and a slab.
static size_t es_substep_fft_bytes(const bm_plasma_grid *g)
{
    const size_t s = es_spec_bytes(g);
    return 2u * (s + (s < PL_FFT_SLAB_CAP ? s : PL_FFT_SLAB_CAP));
}

static uint32_t es_chunk_substeps(const bm_plasma_grid *g)
{
    const size_t per = es_substep_fft_bytes(g);
    const size_t k = per > 0u ? PL_ES_SCRATCH_CAP / per : 1u;
    if (k < 1u) return 1u;
    return k > BM_PLASMA_MAX_SUBSTEPS ? BM_PLASMA_MAX_SUBSTEPS : (uint32_t)k;
}

static void es_kterms(const bm_plasma_grid *g, float *kt)
{
    const uint32_t n[3] = {g->nx, g->ny, g->nz};
    const double d[3] = {g->dx, g->dy, g->dz};
    const uint32_t cnt[3] = {g->nx / 2u + 1u, g->ny, g->nz};
    size_t o = 0u;
    for (int a = 0; a < 3; a++) {
        for (uint32_t k = 0u; k < cnt[a]; k++) {
            const double s = 2.0 * sin(PL_PI * (double)k / n[a]) / d[a];
            kt[o++] = (float)(s * s);
        }
    }
}

static void need_es(pl_need *need, uint32_t n, const bm_plasma_grid *g)
{
    need_base(need);
    need_dep(need, n, g);
    need_stats(need, n, cells_of(g));
    need->priv[SC_SPEC] = es_spec_bytes(g);
    need->sh[SC_SH_KT] =
        ((size_t)g->nx / 2u + 1u + g->ny + g->nz) * sizeof(float);
}

// Substeps [s0, s1) of the step; first zeroes the flags, last writes the
// diagnostics and the summary. The slot's k-term table is filled here.
static bm_status es_core(bm_gpu_plasma *ctx, id<MTLCommandBuffer> cb,
                         BmPlasmaScratch *sc, uint32_t n, const es_args *a,
                         const bm_plasma_es_params *p, uint32_t s0,
                         uint32_t s1, int first, int last, int stats,
                         id<MTLBuffer> sum, size_t so)
{
    pl_gpu_cache *c = lazy_cache_get(ctx);
    if (!base_fits(c) || !dep_fits(c) || !fits(c, P_PUSH, PL_EW_TG) ||
        !fits(c, P_POIS, PL_EW_TG) || !fits(c, P_GRAD, PL_EW_TG) ||
        (stats && !stats_fits(c))) {
        return BM_ERR_METAL;
    }
    const bm_plasma_grid *g = &p->grid;
    if (first) es_kterms(g, (float *)sc->_sh[SC_SH_KT].contents);
    pl_gp gp;
    memset(&gp, 0, sizeof gp);
    gp_geo(&gp, g, p->shape);
    gp_species(&gp, p->q, p->m, p->dt, p->c, p->pusher);
    gp_dep(&gp, g, p->q, p->dt, 1, 0);
    gp.n = n;
    gp.mode = 2u;
    gp.bux = p->b_ext[0];
    gp.buy = p->b_ext[1];
    gp.buz = p->b_ext[2];
    gp.hx = g->nx / 2u + 1u;
    gp.ieps = (float)(1.0 / (double)p->eps0);
    const bm_grid3d_fft_desc fwd = {g->nz, g->ny, g->nx, BM_GRID3D_FFT_FORWARD,
                                    BM_GRID3D_FFT_SCALE_NONE};
    const bm_grid3d_fft_desc inv = {g->nz, g->ny, g->nx, BM_GRID3D_FFT_INVERSE,
                                    BM_GRID3D_FFT_SCALE_INV_N};
    id<MTLBuffer> spec = sc->_priv[SC_SPEC];
    const uint32_t nspec = gp.hx * g->ny * g->nz;
    void *cbp = (__bridge void *)cb;
    for (uint32_t s = s0; s < s1; s++) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        if (first && s == s0) {
            enc_zero(enc, c, sc->_priv[SC_ACC], 0u, PL_ACC_WORDS);
        }
        enc_deposit(enc, c, sc, &gp, mr(nil, 0u, 0u), a->x, a->rho,
                    mr(nil, 0u, 0u));
        [enc endEncoding];
        bm_status st = bm_gpu_grid3d_fft_r2c_encode(
            ctx->g3, cbp, &fwd, (__bridge void *)a->rho.b, a->rho.off,
            (__bridge void *)spec, 0u);
        if (st != BM_OK) return st;
        enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:c->pso[P_POIS]];
        [enc setBuffer:spec offset:0u atIndex:0u];
        [enc setBuffer:sc->_sh[SC_SH_KT] offset:0u atIndex:1u];
        [enc setBytes:&gp length:sizeof gp atIndex:2u];
        enc_1d(enc, c->pso[P_POIS], nspec);
        [enc endEncoding];
        st = bm_gpu_grid3d_fft_c2r_encode(ctx->g3, cbp, &inv,
                                          (__bridge void *)spec, 0u,
                                          (__bridge void *)a->phi.b,
                                          a->phi.off);
        if (st != BM_OK) return st;
        enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:c->pso[P_GRAD]];
        [enc setBuffer:a->phi.b offset:a->phi.off atIndex:0u];
        [enc setBuffer:a->e.b offset:a->e.off atIndex:1u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:2u];
        [enc setBytes:&gp length:sizeof gp atIndex:3u];
        enc_1d(enc, c->pso[P_GRAD], gp.cells);
        if (n > 0u) {
            enc_push(enc, c, sc, &gp, a->x, a->u, a->e, mr(nil, 0u, 0u),
                     a->x, a->u, nil);
        }
        [enc endEncoding];
    }
    if (last) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        if (stats) {
            enc_zero(enc, c, sc->_priv[SC_ACC], 2u * sizeof(uint32_t), 1u);
            enc_ke(enc, c, sc, a->u, n, p->c);
            enc_fe(enc, c, sc, a->e, mr(nil, 0u, 0u), n, gp.cells);
        }
        enc_fin(enc, c, sc, sum, so, n, 1,
                hypot3_host(p->b_ext[0], p->b_ext[1], p->b_ext[2]));
        [enc endEncoding];
    }
    return BM_OK;
}

// ---- Collisions ----

typedef struct col_args {
    mref x, u, uo;
} col_args;

static void gp_col(pl_gp *gp, const bm_plasma_collide_params *p)
{
    memset(gp, 0, sizeof *gp);
    gp_geo(gp, &p->grid, BM_PLASMA_CIC);
    const bm_plasma_grid *g = &p->grid;
    const double dv = (double)g->dx * g->dy * g->dz;
    const double q = fabs((double)p->q), m = p->m, e = p->eps0;
    const double k0 =
        q * q * q * q * p->weight * p->dt / (2.0 * PL_PI * e * e * m * m * dv);
    const double c0 = log(12.0 * PL_PI) + 1.5 * log(e) + 1.5 * log(m / 3.0) -
                      3.0 * log(q) - 0.5 * log((double)p->weight / dv);
    gp->k0 = (float)k0;
    gp->c0 = (float)c0;
    gp->flog = p->coulomb_log;
    gp->key0 = (uint32_t)p->seed;
    gp->key1 = (uint32_t)(p->seed >> 32);
    gp->step = p->step;
}

// Cells wholly inside particles [0, nb) of ntot collide on the GPU.
static bm_status collide_core(bm_gpu_plasma *ctx, id<MTLCommandBuffer> cb,
                              BmPlasmaScratch *sc, uint32_t nb, uint32_t ntot,
                              const col_args *a,
                              const bm_plasma_collide_params *p, int stats,
                              id<MTLBuffer> sum, size_t so)
{
    pl_gpu_cache *c = lazy_cache_get(ctx);
    if (!base_fits(c) || !fits(c, P_CHEAD, PL_EW_TG) ||
        !fits(c, P_CCELL, PL_EW_TG) || (stats && !stats_fits(c))) {
        return BM_ERR_METAL;
    }
    pl_gp gp;
    gp_col(&gp, p);
    gp.n = nb;
    gp.ntot = ntot;
    gp.inplace = ref_same(a->u, a->uo) ? 1u : 0u;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, PL_ACC_WORDS);
    if (nb > 0u) {
        [enc setComputePipelineState:c->pso[P_CHEAD]];
        [enc setBuffer:a->x.b offset:a->x.off atIndex:0u];
        [enc setBuffer:a->u.b offset:a->u.off atIndex:1u];
        [enc setBuffer:sc->_priv[SC_HEADS] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:3u];
        [enc setBytes:&gp length:sizeof gp atIndex:4u];
        enc_1d(enc, c->pso[P_CHEAD], nb);
        [enc setComputePipelineState:c->pso[P_CCELL]];
        [enc setBuffer:a->x.b offset:a->x.off atIndex:0u];
        [enc setBuffer:a->u.b offset:a->u.off atIndex:1u];
        [enc setBuffer:a->uo.b offset:a->uo.off atIndex:2u];
        [enc setBuffer:sc->_priv[SC_HEADS] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:4u];
        [enc setBytes:&gp length:sizeof gp atIndex:5u];
        const uint32_t cells = gp.cells;
        enc_1d(enc, c->pso[P_CCELL], (nb < cells ? nb : cells) * 32u);
    }
    if (stats && nb == ntot) enc_ke(enc, c, sc, a->uo, ntot, 0.0f);
    enc_fin(enc, c, sc, sum, so, ntot, 0, 0.0f);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

static bm_status gather_validate(uint32_t n, const gather_args *a, mref sum)
{
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (!ref_ok(sum)) return BM_ERR_ARG;
    if (n == 0u) return BM_OK;
    if (!ref_req(a->x) || !ref_req(a->e) || !ref_req(a->b) ||
        !ref_req(a->ep) || !ref_req(a->bp)) {
        return BM_ERR_ARG;
    }
    const mref outs[3] = {a->ep, a->bp, sum};
    const mref ins[3] = {a->x, a->e, a->b};
    return check_alias(outs, NULL, 3, ins, 3);
}

static bm_status push_validate(uint32_t n, const push_args *a, mref sum)
{
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (!ref_ok(sum)) return BM_ERR_ARG;
    if (n == 0u) return BM_OK;
    if (!ref_req(a->x) || !ref_req(a->u) || !ref_req(a->e) ||
        !ref_req(a->b) || !ref_req(a->xo) || !ref_req(a->uo)) {
        return BM_ERR_ARG;
    }
    const mref outs[3] = {a->xo, a->uo, sum};
    const int same[3] = {0, 1, -1};
    const mref ins[4] = {a->x, a->u, a->e, a->b};
    return check_alias(outs, same, 3, ins, 4);
}

static bm_status deposit_validate(uint32_t n, const dep_args *a, mref sum)
{
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (!ref_ok(sum) || (a->rho.b == nil && a->j.b == nil) ||
        !ref_ok(a->rho) || !ref_ok(a->j)) {
        return BM_ERR_ARG;
    }
    if (n > 0u && (!ref_req(a->xn) || (a->j.b != nil && !ref_req(a->xo)))) {
        return BM_ERR_ARG;
    }
    const mref outs[3] = {a->rho, a->j, sum};
    const mref ins[2] = {a->j.b != nil ? a->xo : mr(nil, 0u, 0u), a->xn};
    return check_alias(outs, NULL, 3, ins, n > 0u ? 2 : 0);
}

static bm_status em_validate(uint32_t n, const em_args *a, mref sum)
{
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (!ref_ok(sum) || !ref_req(a->e) || !ref_req(a->b) || !ref_req(a->j)) {
        return BM_ERR_ARG;
    }
    if (n > 0u && (!ref_req(a->x) || !ref_req(a->u))) return BM_ERR_ARG;
    const mref outs[6] = {n > 0u ? a->x : mr(nil, 0u, 0u),
                          n > 0u ? a->u : mr(nil, 0u, 0u),
                          a->e, a->b, a->j, sum};
    return check_alias(outs, NULL, 6, NULL, 0);
}

static bm_status es_validate(uint32_t n, const es_args *a, mref sum)
{
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (!ref_ok(sum) || !ref_req(a->rho) || !ref_req(a->phi) ||
        !ref_req(a->e)) {
        return BM_ERR_ARG;
    }
    if (n > 0u && (!ref_req(a->x) || !ref_req(a->u))) return BM_ERR_ARG;
    const mref outs[6] = {n > 0u ? a->x : mr(nil, 0u, 0u),
                          n > 0u ? a->u : mr(nil, 0u, 0u),
                          a->rho, a->phi, a->e, sum};
    return check_alias(outs, NULL, 6, NULL, 0);
}

static bm_status collide_validate(uint32_t n, const col_args *a, mref sum)
{
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (!ref_ok(sum)) return BM_ERR_ARG;
    if (n == 0u) return BM_OK;
    if (!ref_req(a->x) || !ref_req(a->u) || !ref_req(a->uo)) {
        return BM_ERR_ARG;
    }
    const mref outs[2] = {a->uo, sum};
    const int same[2] = {1, -1};
    const mref ins[2] = {a->x, a->u};
    return check_alias(outs, same, 2, ins, 2);
}

// ---------------------------------------------------------------------------
// Synchronous driver: one command buffer for the GPU share, the CPU share on
// the calling thread meanwhile, then one merged status.
// ---------------------------------------------------------------------------

typedef uint32_t (^pl_split_fn)(double frac);
typedef bm_status (^pl_need_fn)(uint32_t split, pl_need *need);
typedef bm_status (^pl_enc_fn)(id<MTLCommandBuffer> cb, BmPlasmaScratch *sc,
                               uint32_t split);
typedef bm_status (^pl_cpu_fn)(uint32_t split);
typedef bm_status (^pl_post_fn)(uint32_t split, BmPlasmaScratch *sc);

typedef struct pl_run {
    int op;
    uint64_t key;
    uint32_t total;
    double init_frac;
    bm_plasma_mode eff;
    int timing;
} pl_run;

// split_fn returns the GPU particle count (0: no aligned split, so the GPU
// runs alone); a chosen fraction <= 0 runs the CPU alone. post_fn runs with
// the lock held after the GPU and the CPU share finish without error.
// sum_out receives the GPU summary words.
static bm_status pl_drive(bm_gpu_plasma *ctx, const pl_run *r,
                          NS_NOESCAPE pl_split_fn split_fn,
                          NS_NOESCAPE pl_need_fn need_fn,
                          NS_NOESCAPE pl_enc_fn enc_fn,
                          NS_NOESCAPE pl_cpu_fn cpu_fn,
                          NS_NOESCAPE pl_post_fn post_fn,
                          uint32_t *split_out, double *gpu_ns_out,
                          uint32_t *sum_out)
{
    *split_out = r->total;
    *gpu_ns_out = 0.0;
    memset(sum_out, 0, PL_SUM_BYTES);
    pthread_mutex_lock(&ctx->lock);
    BmPlasmaScratch *sc = ctx->sync_scratch;
    if (!ensure_sh(sc, ctx->dev, SC_SH_STAT, PL_SUM_BYTES)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    uint32_t split = r->total;
    int cal_wait = 0, gpu_alone = 0, cpu_alone = 0;
    if (r->eff == BM_PLASMA_HETERO) {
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
                pl_hetero_state *tr = &ctx->hetero[r->op];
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
    pl_need need;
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
    const uint32_t *stat = (const uint32_t *)sc->_sh[SC_SH_STAT].contents;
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
            memcpy(sum_out, stat, PL_SUM_BYTES);
            gst = summary_status(stat[3]);
        }
        bm_status fst = merge_err(gst, cst);
        if ((fst == BM_OK || fst == BM_ERR_RANGE) && post_fn != nil) {
            fst = merge_err(fst, post_fn(split, sc));
        }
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
        } else if (r->eff == BM_PLASMA_HETERO &&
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
        memcpy(sum_out, stat, PL_SUM_BYTES);
        st = summary_status(stat[3]);
    }
    if (st == BM_OK && post_fn != nil) st = post_fn(split, sc);
    if (r->eff == BM_PLASMA_HETERO && ctx->user_split_frac == 0.0f) {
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

static inline const float *fptr(id<MTLBuffer> b)
{
    return b != nil ? (const float *)b.contents : NULL;
}

static inline float *fptr_w(id<MTLBuffer> b)
{
    return b != nil ? (float *)b.contents : NULL;
}

// Mode gate shared by every synchronous call: private data never reaches
// the CPU.
static bm_status pick_mode(bm_gpu_plasma *ctx, const mref *refs, int n,
                           uint64_t work, bm_plasma_mode *eff)
{
    int priv = 0;
    for (int i = 0; i < n; i++) priv |= is_private_buf(refs[i].b);
    if ((ctx->mode == BM_PLASMA_CPU || ctx->mode == BM_PLASMA_HETERO) &&
        priv) {
        return BM_ERR_ARG;
    }
    *eff = resolve_mode(ctx, priv, work);
    return BM_OK;
}

static void info_split(bm_plasma_info *info, uint32_t gpu, uint32_t cpu,
                       double gpu_ns)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->gpu_items = gpu;
    info->cpu_items = cpu;
    info->gpu_ns = gpu_ns;
}

static int info_finite(const bm_plasma_info *info)
{
    return isfinite(info->max_u) && isfinite(info->max_e) &&
           isfinite(info->max_b) && isfinite(info->kinetic_energy) &&
           isfinite(info->field_energy);
}

// m sum |u|^2 / 2 and max |u| of classical velocities in host memory.
static void host_ke(const float *u, uint32_t n, float m, double *ke,
                    float *mu)
{
    double s = 0.0;
    float mx = 0.0f;
    for (uint32_t p = 0u; p < n; p++) {
        const double x = u[3u * p], y = u[3u * p + 1u], z = u[3u * p + 2u];
        s += x * x + y * y + z * z;
        const float h = hypot3_host(u[3u * p], u[3u * p + 1u], u[3u * p + 2u]);
        if (h > mx || !(h == h)) mx = h;
    }
    *ke = 0.5 * (double)m * s;
    *mu = mx;
}

// ---------------------------------------------------------------------------
// Synchronous API
// ---------------------------------------------------------------------------

bm_status bm_gpu_plasma_gather_fields_f32(bm_gpu_plasma *ctx, uint32_t n,
                                          void *x_buf, void *e_buf,
                                          void *b_buf, void *ep_buf,
                                          void *bp_buf,
                                          const bm_plasma_gather_params *p,
                                          bm_plasma_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_gather_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const size_t m3 = (size_t)n * 12u, g3 = cells_of(&p->grid) * 12u;
        const gather_args a = {mr((__bridge id<MTLBuffer>)x_buf, 0u, m3),
                               mr((__bridge id<MTLBuffer>)e_buf, 0u, g3),
                               mr((__bridge id<MTLBuffer>)b_buf, 0u, g3),
                               mr((__bridge id<MTLBuffer>)ep_buf, 0u, m3),
                               mr((__bridge id<MTLBuffer>)bp_buf, 0u, m3)};
        st = gather_validate(n, &a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        if (n == 0u) return BM_OK;
        bm_plasma_mode eff;
        const mref refs[5] = {a.x, a.e, a.b, a.ep, a.bp};
        st = pick_mode(ctx, refs, 5, n, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_PLASMA_CPU) {
            return bm_cpu_plasma_gather_fields_f32(
                n, fptr(a.x.b), fptr(a.e.b), fptr(a.b.b), fptr_w(a.ep.b),
                fptr_w(a.bp.b), p, info);
        }
        const pl_run r = {OP_GATHER,
                          shape_key(n, p->grid.nx, p->grid.ny, p->grid.nz,
                                    (uint32_t)p->shape |
                                        ((uint32_t)p->grid.bc << 4),
                                    0u),
                          n, 0.75, eff, info != NULL};
        float cs[3] = {0.0f, 0.0f, 0.0f};
        float *csp = cs;
        uint32_t split = n, sw[BM_PLASMA_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = pl_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(n, PL_PART_ALIGN, fr);
            },
            ^bm_status(uint32_t sp, pl_need *need) {
                (void)sp;
                need_base(need);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmPlasmaScratch *sc,
                       uint32_t sp) {
                return gather_core(ctx, cb, sc, sp, &a, p,
                                   sc->_sh[SC_SH_STAT], 0u);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_plasma_gather_range(
                    fptr(a.x.b), fptr(a.e.b), fptr(a.b.b), fptr_w(a.ep.b),
                    fptr_w(a.bp.b), p, sp, n, csp);
            },
            nil, &split, &gpu_ns, sw);
        if (st == BM_OK && info != NULL) {
            info_split(info, split, n - split, gpu_ns);
            info->max_e = fmaxf(bits_f32(sw[4]), cs[1]);
            info->max_b = fmaxf(bits_f32(sw[5]), cs[2]);
        }
        return st;
    }
}

bm_status bm_gpu_plasma_boris_push_f32(bm_gpu_plasma *ctx, uint32_t n,
                                       void *x_buf, void *u_buf, void *e_buf,
                                       void *b_buf, void *xo_buf,
                                       void *uo_buf,
                                       const bm_plasma_push_params *p,
                                       bm_plasma_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_push_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const int fused = (p->flags & BM_PLASMA_PUSH_GATHER) != 0u;
        const size_t m3 = (size_t)n * 12u;
        const size_t f3 = fused ? cells_of(&p->grid) * 12u : m3;
        const push_args a = {mr((__bridge id<MTLBuffer>)x_buf, 0u, m3),
                             mr((__bridge id<MTLBuffer>)u_buf, 0u, m3),
                             mr((__bridge id<MTLBuffer>)e_buf, 0u, f3),
                             mr((__bridge id<MTLBuffer>)b_buf, 0u, f3),
                             mr((__bridge id<MTLBuffer>)xo_buf, 0u, m3),
                             mr((__bridge id<MTLBuffer>)uo_buf, 0u, m3)};
        st = push_validate(n, &a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        if (n == 0u) return BM_OK;
        bm_plasma_mode eff;
        const mref refs[6] = {a.x, a.u, a.e, a.b, a.xo, a.uo};
        st = pick_mode(ctx, refs, 6, n, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_PLASMA_CPU) {
            return bm_cpu_plasma_boris_push_f32(
                n, fptr(a.x.b), fptr(a.u.b), fptr(a.e.b), fptr(a.b.b),
                fptr_w(a.xo.b), fptr_w(a.uo.b), p, info);
        }
        const pl_run r = {
            OP_PUSH,
            shape_key(n, p->grid.nx, p->grid.ny, p->grid.nz,
                      (uint32_t)p->shape | ((uint32_t)p->grid.bc << 4) |
                          ((uint32_t)p->pusher << 8) |
                          ((uint32_t)fused << 12) |
                          ((p->c > 0.0f ? 1u : 0u) << 16),
                      0u),
            n, 0.75, eff, info != NULL};
        float cs[3] = {0.0f, 0.0f, 0.0f};
        float *csp = cs;
        uint32_t split = n, sw[BM_PLASMA_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = pl_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(n, PL_PART_ALIGN, fr);
            },
            ^bm_status(uint32_t sp, pl_need *need) {
                (void)sp;
                need_base(need);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmPlasmaScratch *sc,
                       uint32_t sp) {
                return push_core(ctx, cb, sc, sp, &a, p, sc->_sh[SC_SH_STAT],
                                 0u);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_plasma_push_range(
                    fptr(a.x.b), fptr(a.u.b), fptr(a.e.b), fptr(a.b.b),
                    fptr_w(a.xo.b), fptr_w(a.uo.b), p, sp, n, csp);
            },
            nil, &split, &gpu_ns, sw);
        if (st == BM_OK && info != NULL) {
            info_split(info, split, n - split, gpu_ns);
            info->max_u = fmaxf(bits_f32(sw[2]), cs[0]);
        }
        return st;
    }
}

bm_status bm_gpu_plasma_deposit_f32(bm_gpu_plasma *ctx, uint32_t n,
                                    void *xo_buf, void *xn_buf, void *rho_buf,
                                    void *j_buf,
                                    const bm_plasma_deposit_params *p,
                                    bm_plasma_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_deposit_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const size_t m3 = (size_t)n * 12u, cells = cells_of(&p->grid);
        const dep_args a = {mr((__bridge id<MTLBuffer>)xo_buf, 0u, m3),
                            mr((__bridge id<MTLBuffer>)xn_buf, 0u, m3),
                            mr((__bridge id<MTLBuffer>)rho_buf, 0u, cells * 4u),
                            mr((__bridge id<MTLBuffer>)j_buf, 0u, cells * 12u)};
        st = deposit_validate(n, &a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        bm_plasma_mode eff;
        const mref refs[4] = {a.j.b != nil ? a.xo : mr(nil, 0u, 0u), a.xn,
                              a.rho, a.j};
        st = pick_mode(ctx, refs, 4, (uint64_t)n + cells, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_PLASMA_CPU) {
            st = bm_cpu_plasma_deposit_f32(
                n, a.j.b != nil ? fptr(a.xo.b) : NULL, fptr(a.xn.b),
                fptr_w(a.rho.b), fptr_w(a.j.b), p);
            if (st == BM_OK) info_split(info, 0u, n, 0.0);
            return st;
        }
        const pl_run r = {OP_GATHER, 0u, n, 1.0, BM_PLASMA_GPU, info != NULL};
        uint32_t split = n, sw[BM_PLASMA_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = pl_drive(
            ctx, &r, ^uint32_t(double fr) {
                (void)fr;
                return n;
            },
            ^bm_status(uint32_t sp, pl_need *need) {
                need_base(need);
                need_dep(need, sp, &p->grid);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmPlasmaScratch *sc,
                       uint32_t sp) {
                return deposit_core(ctx, cb, sc, sp, &a, p,
                                    sc->_sh[SC_SH_STAT], 0u);
            },
            ^bm_status(uint32_t sp) {
                (void)sp;
                return BM_ERR_ARG;
            },
            nil, &split, &gpu_ns, sw);
        if (st == BM_OK) info_split(info, n, 0u, gpu_ns);
        return st;
    }
}

bm_status bm_gpu_plasma_em_pic_step_f32(bm_gpu_plasma *ctx, uint32_t n,
                                        void *x_buf, void *u_buf, void *e_buf,
                                        void *b_buf, void *j_buf,
                                        const bm_plasma_em_params *p,
                                        bm_plasma_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_em_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const size_t m3 = (size_t)n * 12u, g3 = cells_of(&p->grid) * 12u;
        const em_args a = {mr((__bridge id<MTLBuffer>)x_buf, 0u, m3),
                           mr((__bridge id<MTLBuffer>)u_buf, 0u, m3),
                           mr((__bridge id<MTLBuffer>)e_buf, 0u, g3),
                           mr((__bridge id<MTLBuffer>)b_buf, 0u, g3),
                           mr((__bridge id<MTLBuffer>)j_buf, 0u, g3)};
        st = em_validate(n, &a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        bm_plasma_mode eff;
        const mref refs[5] = {a.x, a.u, a.e, a.b, a.j};
        st = pick_mode(ctx, refs, 5, (uint64_t)n + g3 / 12u, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_PLASMA_CPU) {
            return bm_cpu_plasma_em_pic_step_f32(
                n, fptr_w(a.x.b), fptr_w(a.u.b), fptr_w(a.e.b),
                fptr_w(a.b.b), fptr_w(a.j.b), p, info);
        }
        const uint32_t cells = (uint32_t)cells_of(&p->grid);
        const int stats = info != NULL;
        const pl_run r = {OP_GATHER, 0u, n, 1.0, BM_PLASMA_GPU, info != NULL};
        double sums[3] = {0.0, 0.0, 0.0};
        double *sums_p = sums;
        uint32_t split = n, sw[BM_PLASMA_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = pl_drive(
            ctx, &r, ^uint32_t(double fr) {
                (void)fr;
                return n;
            },
            ^bm_status(uint32_t sp, pl_need *need) {
                need_base(need);
                need_dep(need, sp, &p->grid);
                need_stats(need, sp, cells);
                need->priv[SC_XOLD] = (size_t)sp * 12u;
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmPlasmaScratch *sc,
                       uint32_t sp) {
                return em_core(ctx, cb, sc, sp, &a, p, stats,
                               sc->_sh[SC_SH_STAT], 0u);
            },
            ^bm_status(uint32_t sp) {
                (void)sp;
                return BM_ERR_ARG;
            },
            ^bm_status(uint32_t sp, BmPlasmaScratch *sc) {
                if (stats) read_stats(sc, sp, cells, sums_p);
                return BM_OK;
            },
            &split, &gpu_ns, sw);
        if (st == BM_OK && info != NULL) {
            info_split(info, n, 0u, gpu_ns);
            const bm_plasma_grid *g = &p->grid;
            const double dv = (double)g->dx * g->dy * g->dz;
            info->max_u = bits_f32(sw[2]);
            info->max_e = bits_f32(sw[4]);
            info->max_b = bits_f32(sw[5]);
            info->kinetic_energy = (double)p->m * sums[0];
            info->field_energy = 0.5 * (double)p->eps0 * dv *
                                 (sums[1] + (double)p->c * p->c * sums[2]);
            if (!info_finite(info)) st = BM_ERR_NONFINITE;
        }
        return st;
    }
}

bm_status bm_gpu_plasma_es_pic_step_f32(bm_gpu_plasma *ctx, uint32_t n,
                                        void *x_buf, void *u_buf,
                                        void *rho_buf, void *phi_buf,
                                        void *e_buf,
                                        const bm_plasma_es_params *p,
                                        bm_plasma_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_es_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const bm_plasma_grid *g = &p->grid;
        const size_t m3 = (size_t)n * 12u, cells = cells_of(g);
        const es_args a = {mr((__bridge id<MTLBuffer>)x_buf, 0u, m3),
                           mr((__bridge id<MTLBuffer>)u_buf, 0u, m3),
                           mr((__bridge id<MTLBuffer>)rho_buf, 0u, cells * 4u),
                           mr((__bridge id<MTLBuffer>)phi_buf, 0u, cells * 4u),
                           mr((__bridge id<MTLBuffer>)e_buf, 0u, cells * 12u)};
        st = es_validate(n, &a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        bm_plasma_mode eff;
        const mref refs[5] = {a.x, a.u, a.rho, a.phi, a.e};
        st = pick_mode(ctx, refs, 5, (uint64_t)n + cells, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_PLASMA_CPU) {
            return bm_cpu_plasma_es_pic_step_f32(
                n, fptr_w(a.x.b), fptr_w(a.u.b), fptr_w(a.rho.b),
                fptr_w(a.phi.b), fptr_w(a.e.b), p, info);
        }
        const int stats = info != NULL;
        const uint32_t chunk = es_chunk_substeps(g);
        pthread_mutex_lock(&ctx->lock);
        BmPlasmaScratch *sc = ctx->sync_scratch;
        pl_need need;
        need_es(&need, n, g);
        need.sh[SC_SH_STAT] = PL_SUM_BYTES;
        if (!sc_prepare(sc, ctx->dev, &need)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        double gpu_ns = 0.0;
        for (uint32_t s0 = 0u; s0 < p->n_substeps && st == BM_OK;
             s0 += chunk) {
            const uint32_t s1 =
                p->n_substeps - s0 < chunk ? p->n_substeps : s0 + chunk;
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                st = BM_ERR_METAL;
                break;
            }
            st = es_core(ctx, cb, sc, n, &a, p, s0, s1, s0 == 0u,
                         s1 == p->n_substeps, stats, sc->_sh[SC_SH_STAT], 0u);
            if (st != BM_OK) break;
            st = commit_and_wait_locked(ctx, cb, stats ? &gpu_ns : NULL);
        }
        uint32_t sw[BM_PLASMA_SUMMARY_WORDS];
        double sums[3] = {0.0, 0.0, 0.0};
        if (st == BM_OK) {
            memcpy(sw, sc->_sh[SC_SH_STAT].contents, PL_SUM_BYTES);
            st = summary_status(sw[3]);
            if (st == BM_OK && stats) read_stats(sc, n, (uint32_t)cells, sums);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            info_split(info, n, 0u, gpu_ns);
            const double dv = (double)g->dx * g->dy * g->dz;
            info->max_u = bits_f32(sw[2]);
            info->max_e = bits_f32(sw[4]);
            info->max_b = bits_f32(sw[5]);
            info->kinetic_energy = (double)p->m * sums[0];
            info->field_energy = 0.5 * (double)p->eps0 * dv * sums[1];
            if (!info_finite(info)) st = BM_ERR_NONFINITE;
        }
        return st;
    }
}

bm_status bm_gpu_plasma_coulomb_collide_f32(
    bm_gpu_plasma *ctx, uint32_t n, void *x_buf, void *u_buf, void *uo_buf,
    const bm_plasma_collide_params *p, bm_plasma_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_collide_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const size_t m3 = (size_t)n * 12u;
        const col_args a = {mr((__bridge id<MTLBuffer>)x_buf, 0u, m3),
                            mr((__bridge id<MTLBuffer>)u_buf, 0u, m3),
                            mr((__bridge id<MTLBuffer>)uo_buf, 0u, m3)};
        st = collide_validate(n, &a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        if (n == 0u) return BM_OK;
        bm_plasma_mode eff;
        const mref refs[3] = {a.x, a.u, a.uo};
        st = pick_mode(ctx, refs, 3, n, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_PLASMA_CPU) {
            return bm_cpu_plasma_coulomb_collide_f32(
                n, fptr(a.x.b), fptr(a.u.b), fptr_w(a.uo.b), p, info);
        }
        const int stats = info != NULL;
        const pl_run r = {OP_COLLIDE,
                          shape_key(n, p->grid.nx, p->grid.ny, p->grid.nz,
                                    p->coulomb_log > 0.0f ? 1u : 0u,
                                    ref_same(a.u, a.uo) ? 1u : 0u),
                          n, 0.75, eff, info != NULL};
        double gsum[3] = {0.0, 0.0, 0.0};
        double *gsum_p = gsum;
        uint32_t split = n, sw[BM_PLASMA_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = pl_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(n, PL_PART_ALIGN, fr);
            },
            ^bm_status(uint32_t sp, pl_need *need) {
                need_base(need);
                need->priv[SC_HEADS] = (size_t)sp * 4u;
                need_stats(need, n, 0u);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmPlasmaScratch *sc,
                       uint32_t sp) {
                return collide_core(ctx, cb, sc, sp, n, &a, p, stats,
                                    sc->_sh[SC_SH_STAT], 0u);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_plasma_collide_range(n, fptr(a.x.b),
                                                   fptr(a.u.b),
                                                   fptr_w(a.uo.b), p, sp, n);
            },
            ^bm_status(uint32_t sp, BmPlasmaScratch *sc) {
                if (sp > 0u && sp < n) {
                    return bm_cpu_plasma_collide_seam(n, fptr(a.x.b),
                                                      fptr(a.u.b),
                                                      fptr_w(a.uo.b), p, sp);
                }
                if (stats && sp == n && sc != nil) {
                    read_stats(sc, n, 0u, gsum_p);
                }
                return BM_OK;
            },
            &split, &gpu_ns, sw);
        if (st == BM_OK && info != NULL) {
            info_split(info, split, n - split, gpu_ns);
            if (split == n) {
                info->kinetic_energy = (double)p->m * gsum[0];
                info->max_u = bits_f32(sw[2]);
            } else {
                host_ke(fptr(a.uo.b), n, p->m, &info->kinetic_energy,
                        &info->max_u);
            }
            if (!info_finite(info)) st = BM_ERR_NONFINITE;
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// Encode API: validate, take a pool slot, size its scratch, encode, then
// signal the slot's event so the pool reuses it only after the GPU is done.
// ---------------------------------------------------------------------------

typedef bm_status (^pl_slot_enc_fn)(BmPlasmaScratch *sc);

static bm_status encode_with_slot(bm_gpu_plasma *ctx, id<MTLCommandBuffer> cb,
                                  const pl_need *need,
                                  NS_NOESCAPE pl_slot_enc_fn fn)
{
    BmPlasmaScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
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

static inline id<MTLBuffer> bb(void *p) { return (__bridge id<MTLBuffer>)p; }

bm_status bm_gpu_plasma_gather_fields_f32_encode(
    bm_gpu_plasma *ctx, void *cb_ptr, uint32_t n, void *x_buf, size_t x_off,
    void *e_buf, size_t e_off, void *b_buf, size_t b_off, void *ep_buf,
    size_t ep_off, void *bp_buf, size_t bp_off, void *summary_buf,
    size_t summary_off, const bm_plasma_gather_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_gather_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t m3 = (size_t)n * 12u, g3 = cells_of(&p->grid) * 12u;
        const gather_args a = {mr(bb(x_buf), x_off, m3), mr(bb(e_buf), e_off, g3),
                               mr(bb(b_buf), b_off, g3),
                               mr(bb(ep_buf), ep_off, m3),
                               mr(bb(bp_buf), bp_off, m3)};
        const mref sum = mr(bb(summary_buf), summary_off, PL_SUM_BYTES);
        st = gather_validate(n, &a, sum);
        if (st != BM_OK) return st;
        pl_need need;
        need_base(&need);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmPlasmaScratch *sc) {
            return gather_core(ctx, cb, sc, n, &a, p, sum.b, sum.off);
        });
    }
}

bm_status bm_gpu_plasma_boris_push_f32_encode(
    bm_gpu_plasma *ctx, void *cb_ptr, uint32_t n, void *x_buf, size_t x_off,
    void *u_buf, size_t u_off, void *e_buf, size_t e_off, void *b_buf,
    size_t b_off, void *xo_buf, size_t xo_off, void *uo_buf, size_t uo_off,
    void *summary_buf, size_t summary_off, const bm_plasma_push_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_push_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t m3 = (size_t)n * 12u;
        const size_t f3 = (p->flags & BM_PLASMA_PUSH_GATHER) != 0u
                              ? cells_of(&p->grid) * 12u
                              : m3;
        const push_args a = {mr(bb(x_buf), x_off, m3), mr(bb(u_buf), u_off, m3),
                             mr(bb(e_buf), e_off, f3), mr(bb(b_buf), b_off, f3),
                             mr(bb(xo_buf), xo_off, m3),
                             mr(bb(uo_buf), uo_off, m3)};
        const mref sum = mr(bb(summary_buf), summary_off, PL_SUM_BYTES);
        st = push_validate(n, &a, sum);
        if (st != BM_OK) return st;
        pl_need need;
        need_base(&need);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmPlasmaScratch *sc) {
            return push_core(ctx, cb, sc, n, &a, p, sum.b, sum.off);
        });
    }
}

bm_status bm_gpu_plasma_deposit_f32_encode(
    bm_gpu_plasma *ctx, void *cb_ptr, uint32_t n, void *xo_buf, size_t xo_off,
    void *xn_buf, size_t xn_off, void *rho_buf, size_t rho_off, void *j_buf,
    size_t j_off, void *summary_buf, size_t summary_off,
    const bm_plasma_deposit_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_deposit_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t m3 = (size_t)n * 12u, cells = cells_of(&p->grid);
        const dep_args a = {mr(bb(xo_buf), xo_off, m3),
                            mr(bb(xn_buf), xn_off, m3),
                            mr(bb(rho_buf), rho_off, cells * 4u),
                            mr(bb(j_buf), j_off, cells * 12u)};
        const mref sum = mr(bb(summary_buf), summary_off, PL_SUM_BYTES);
        st = deposit_validate(n, &a, sum);
        if (st != BM_OK) return st;
        pl_need need;
        need_base(&need);
        need_dep(&need, n, &p->grid);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmPlasmaScratch *sc) {
            return deposit_core(ctx, cb, sc, n, &a, p, sum.b, sum.off);
        });
    }
}

bm_status bm_gpu_plasma_em_pic_step_f32_encode(
    bm_gpu_plasma *ctx, void *cb_ptr, uint32_t n, void *x_buf, size_t x_off,
    void *u_buf, size_t u_off, void *e_buf, size_t e_off, void *b_buf,
    size_t b_off, void *j_buf, size_t j_off, void *summary_buf,
    size_t summary_off, const bm_plasma_em_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_em_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t m3 = (size_t)n * 12u, cells = cells_of(&p->grid);
        const size_t g3 = cells * 12u;
        const em_args a = {mr(bb(x_buf), x_off, m3), mr(bb(u_buf), u_off, m3),
                           mr(bb(e_buf), e_off, g3), mr(bb(b_buf), b_off, g3),
                           mr(bb(j_buf), j_off, g3)};
        const mref sum = mr(bb(summary_buf), summary_off, PL_SUM_BYTES);
        st = em_validate(n, &a, sum);
        if (st != BM_OK) return st;
        const int stats = sum.b != nil;
        pl_need need;
        need_base(&need);
        need_dep(&need, n, &p->grid);
        need.priv[SC_XOLD] = m3;
        if (stats) need_stats(&need, n, cells);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmPlasmaScratch *sc) {
            return em_core(ctx, cb, sc, n, &a, p, stats, sum.b, sum.off);
        });
    }
}

bm_status bm_gpu_plasma_es_pic_step_f32_encode(
    bm_gpu_plasma *ctx, void *cb_ptr, uint32_t n, void *x_buf, size_t x_off,
    void *u_buf, size_t u_off, void *rho_buf, size_t rho_off, void *phi_buf,
    size_t phi_off, void *e_buf, size_t e_off, void *summary_buf,
    size_t summary_off, const bm_plasma_es_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_es_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const bm_plasma_grid *g = &p->grid;
        const size_t m3 = (size_t)n * 12u, cells = cells_of(g);
        const es_args a = {mr(bb(x_buf), x_off, m3), mr(bb(u_buf), u_off, m3),
                           mr(bb(rho_buf), rho_off, cells * 4u),
                           mr(bb(phi_buf), phi_off, cells * 4u),
                           mr(bb(e_buf), e_off, cells * 12u)};
        const mref sum = mr(bb(summary_buf), summary_off, PL_SUM_BYTES);
        st = es_validate(n, &a, sum);
        if (st != BM_OK) return st;
        if (p->n_substeps > es_chunk_substeps(g)) return BM_ERR_MEMORY;
        const int stats = sum.b != nil;
        pl_need need;
        need_es(&need, n, g);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmPlasmaScratch *sc) {
            return es_core(ctx, cb, sc, n, &a, p, 0u, p->n_substeps, 1, 1,
                           stats, sum.b, sum.off);
        });
    }
}

bm_status bm_gpu_plasma_coulomb_collide_f32_encode(
    bm_gpu_plasma *ctx, void *cb_ptr, uint32_t n, void *x_buf, size_t x_off,
    void *u_buf, size_t u_off, void *uo_buf, size_t uo_off,
    void *summary_buf, size_t summary_off,
    const bm_plasma_collide_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_plasma_collide_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t m3 = (size_t)n * 12u;
        const col_args a = {mr(bb(x_buf), x_off, m3), mr(bb(u_buf), u_off, m3),
                            mr(bb(uo_buf), uo_off, m3)};
        const mref sum = mr(bb(summary_buf), summary_off, PL_SUM_BYTES);
        st = collide_validate(n, &a, sum);
        if (st != BM_OK) return st;
        const int stats = sum.b != nil;
        pl_need need;
        need_base(&need);
        need.priv[SC_HEADS] = (size_t)n * 4u;
        if (stats) need_stats(&need, n, 0u);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmPlasmaScratch *sc) {
            return collide_core(ctx, cb, sc, n, n, &a, p, stats, sum.b,
                                sum.off);
        });
    }
}
