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

#include <baremetal/dg.h>
#include <baremetal/timing.h>

// Library-internal pieces of src/cpu_dg.c.
__attribute__((visibility("hidden"))) void bm_dg_basis_tables(uint32_t p,
                                                              float *out);
__attribute__((visibility("hidden"))) void
bm_dg_filter_sigma(const bm_dg_filter_params *p, float *sig);
__attribute__((visibility("hidden"))) void
bm_dg_cpu_range(int op, const void *params, const float *a, const float *b,
                const float *c, float *o1, float *o2, uint32_t e0, uint32_t e1,
                uint32_t threads, uint32_t *flags, double *t);

#define DG_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define DG_HETERO_SPLIT_CALLS 4u
#define DG_HETERO_GPU_CALLS 8u
#define DG_HETERO_CPU_CALLS 4u
#define DG_HETERO_WINDOW_CALLS 64u
#define DG_HETERO_RECENT 4u
#define DG_HETERO_RATE_WEIGHT 0.5
#define DG_HETERO_SNAP_RATIO 1.15
#define DG_HETERO_OH_CAP_NS 80000ull
#define DG_HETERO_HYSTERESIS 0.02
#define DG_HETERO_PLAN_MARGIN 0.97
#define DG_HETERO_CPU_PROBE 1.25
#define DG_HETERO_CPU_GUESS 8.0
#define DG_HETERO_CPU_AGE 0.95
#define DG_HETERO_MIN_FRAC 0.05
#define DG_HETERO_MAX_FRAC 0.97
#define DG_SOLO_PROBE_AT 3u
#define DG_SOLO_PROBE_CALLS 3u
#define DG_AUTO_GPU_MIN_WORK (1u << 15)
#define DG_EW_TG 256u
#define DG_GRID_CAP (1u << 20)
#define DG_ACC_WORDS 16u
#define DG_SUM_BYTES ((size_t)BM_DG_SUMMARY_WORDS * sizeof(uint32_t))
#define DG_RAW_WORDS 12u
#define DG_POOL_KEEP 8u
#define DG_FLT_MAX_BITS 0x7f7fffffu
#define DG_NODE_TG 256u

enum { F_NF = 1u, F_RG = 2u };

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_dg_mode m)
{
    return m >= BM_DG_AUTO && m <= BM_DG_HETERO;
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

static uint64_t f64_to_u64_nearest(double v)
{
    if (!isfinite(v) || v <= 0.0) return 0ull;
    return (uint64_t)(v + 0.5);
}

static inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

static float bits_f32(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline bm_status flag_status(uint32_t f)
{
    if (f & F_NF) return BM_ERR_NONFINITE;
    if (f & F_RG) return BM_ERR_RANGE;
    return BM_OK;
}

// Input flags decide the status when any is set; otherwise computed ones.
static inline bm_status flags_status(uint32_t fin_, uint32_t fout)
{
    return fin_ != 0u ? flag_status(fin_) : flag_status(fout);
}

static inline size_t nodes_of(uint32_t p)
{
    return (size_t)(p + 1u) * (p + 1u) * (p + 1u);
}

static inline size_t elems_of(const bm_dg_mesh *m)
{
    return (size_t)m->nex * m->ney * m->nez;
}

static uint64_t gcd64(uint64_t a, uint64_t b)
{
    while (b != 0u) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Elements per 128-byte step of an output with bytes_per_elem bytes each.
static uint64_t line_step(uint64_t bytes_per_elem)
{
    const uint64_t r = bytes_per_elem & 127u;
    return r == 0u ? 1u : 128u / gcd64(r, 128u);
}

static uint64_t lcm64(uint64_t a, uint64_t b) { return a / gcd64(a, b) * b; }

// ---------------------------------------------------------------------------
// Metal source (runtime compiled, MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *dg_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint FC_NP [[function_constant(0)]];\n"
        "\n"
        "#define DG_NF 1u\n"
        "#define DG_RG 2u\n"
        "#define DG_FMAX 3.40282347e+38f\n"
        "#define DG_MAX_ABS 1.0e15f\n"
        "#define DG_FLT_MIN 1.17549435e-38f // smallest normal float; G16 flushes below\n"
        "#define DG_MAX_GEOM 1.0e8f\n"
        "#define DG_MIN_JAC 1.0e-18f\n"
        "#define DG_MAX_JAC 1.0e12f\n"
        "#define DG_MIN_COEF 1.0e-6f\n"
        "#define DG_MAX_COEF 1.0e6f\n"
        "#define DG_FLOOR (-10.0f)\n"
        "#define DG_XA_EMPTY (-4000)\n"
        "\n"
        "// acc words\n"
        "#define A_FIN 0u\n"
        "#define A_FOUT 1u\n"
        "#define A_EVENTS 2u\n"
        "#define A_ITERS 3u\n"
        "#define A_STOP 4u\n"
        "#define A_MAX0 5u\n"
        "#define A_MAX1 6u\n"
        "#define A_MIN0 7u\n"
        "#define A_MIN1 8u\n"
        "#define A_RES 9u\n"
        "\n"
        "// boundary conditions\n"
        "#define BC_PERIODIC 0u\n"
        "#define BC_DIRICHLET 1u\n"
        "#define BC_FREE 2u\n"
        "#define BC_RIGID 3u\n"
        "#define BC_ABSORBING 4u\n"
        "\n"
        "struct dg_basis {\n"
        "    float D[64];\n"
        "    float V[64];\n"
        "    float Vi[64];\n"
        "    float w[8];\n"
        "    float DD[8];\n"
        "    float gam[8];\n"
        "    float sig[8];\n"
        "};\n"
        "\n"
        "struct dg_gp {\n"
        "    uint n_elem, e0, e1, E;\n"
        "    uint nex, ney, nez, nc;\n"
        "    uint bc0, bc1, bc2, sc;\n"
        "    uint mode, stats, upwind, pir;\n"
        "    uint hll, record, has_sensor, ntg;\n"
        "    uint np, nn, count, nte;\n"
        "    uint ntv, pad2, pad3, pad4;\n"
        "    float vx, vy, vz, dt;\n"
        "    float hx, hy, hz, J;\n"
        "    float sx, sy, sz, lam;\n"
        "    float arx, ary, arz, pen;\n"
        "    float ra, rb, ca, cb;\n"
        "    float gamma, gm1, av_max, s0;\n"
        "    float skap, tol, pad0, pad1;\n"
        "};\n"
        "\n"
        "struct sipg_state {\n"
        "    float bb_m, rz_m, rr_m, alpha;\n"
        "    int bb_e, rz_e, rr_e, pad0;\n"
        "    float beta, res;\n"
        "    uint zero, conv;\n"
        "};\n"
        "\n"
        "// ---- Flags ----\n"
        "\n"
        "static inline bool fin(float x) { return fabs(x) <= DG_FMAX; }\n"
        "\n"
        "static inline uint val_flags(float v, float lo, float hi)\n"
        "{\n"
        "    if (!fin(v)) return DG_NF;\n"
        "    return (v >= lo && v <= hi) ? 0u : DG_RG;\n"
        "}\n"
        "\n"
        "static inline uint abs_flags(float v, float hi)\n"
        "{\n"
        "    if (!fin(v)) return DG_NF;\n"
        "    return fabs(v) <= hi ? 0u : DG_RG;\n"
        "}\n"
        "\n"
        "static inline uint out_flags(float v) { return fin(v) ? 0u : DG_NF; }\n"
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
        "static inline void report(device atomic_uint *acc, uint word, uint f, uint sl)\n"
        "{\n"
        "    f = simd_or(f);\n"
        "    if (sl == 0u && f != 0u) {\n"
        "        atomic_fetch_or_explicit(&acc[word], f, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Largest non-negative float through its bits; NaN and values <= 0 skip.\n"
        "static inline void amax(device atomic_uint *acc, uint word, float v, uint sl)\n"
        "{\n"
        "    v = simd_max(v);\n"
        "    if (sl == 0u && v > 0.0f) {\n"
        "        atomic_fetch_max_explicit(&acc[word], as_type<uint>(v), memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Smallest positive float through its bits (word starts at FLT_MAX bits);\n"
        "// non-positive values clamp to 0.\n"
        "static inline void amin(device atomic_uint *acc, uint word, float v, uint sl)\n"
        "{\n"
        "    v = simd_min(v);\n"
        "    if (sl == 0u) {\n"
        "        const float c = (v > 0.0f) ? v : 0.0f;\n"
        "        atomic_fetch_min_explicit(&acc[word], as_type<uint>(c), memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void count_events(device atomic_uint *acc, uint c, uint sl)\n"
        "{\n"
        "    c = simd_sum(c);\n"
        "    if (sl == 0u && c != 0u) {\n"
        "        atomic_fetch_add_explicit(&acc[A_EVENTS], c, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Overflow-proof sums: (hi + lo) 2^e ----\n"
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
        "struct xacc {\n"
        "    float hi, lo;\n"
        "    int e;\n"
        "};\n"
        "\n"
        "static inline xacc xa_zero()\n"
        "{\n"
        "    xacc a;\n"
        "    a.hi = 0.0f;\n"
        "    a.lo = 0.0f;\n"
        "    a.e = DG_XA_EMPTY;\n"
        "    return a;\n"
        "}\n"
        "\n"
        "static inline void xa_add_me(thread xacc &a, float m, int e)\n"
        "{\n"
        "    if (m == 0.0f) return;\n"
        "    if (!fin(m)) {\n"
        "        a.hi += m;\n"
        "        return;\n"
        "    }\n"
        "    if (e > a.e) {\n"
        "        const int d = max(a.e - e, -200);\n"
        "        a.hi = ldexp(a.hi, d);\n"
        "        a.lo = ldexp(a.lo, d);\n"
        "        a.e = e;\n"
        "    }\n"
        "    two_add(a.hi, a.lo, ldexp(m, max(e - a.e, -200)));\n"
        "}\n"
        "\n"
        "static inline void xa_add(thread xacc &a, float v)\n"
        "{\n"
        "    int e;\n"
        "    const float m = frexp(v, e);\n"
        "    xa_add_me(a, m, e);\n"
        "}\n"
        "\n"
        "static inline void xa_mul(thread xacc &a, float x, float y)\n"
        "{\n"
        "    int ex, ey;\n"
        "    const float mx = frexp(x, ex), my = frexp(y, ey);\n"
        "    xa_add_me(a, mx * my, ex + ey);\n"
        "}\n"
        "\n"
        "static inline void xa_sq(thread xacc &a, float x)\n"
        "{\n"
        "    int ex;\n"
        "    const float mx = frexp(x, ex);\n"
        "    xa_add_me(a, mx * mx, 2 * ex);\n"
        "}\n"
        "\n"
        "static inline void xa_mul3(thread xacc &a, float x, float y, float w)\n"
        "{\n"
        "    int ex, ey, ew;\n"
        "    const float mx = frexp(x, ex), my = frexp(y, ey), mw = frexp(w, ew);\n"
        "    xa_add_me(a, (mx * my) * mw, ex + ey + ew);\n"
        "}\n"
        "\n"
        "static inline void xa_mul_ratio(thread xacc &a, float x, float y, float num, float den)\n"
        "{\n"
        "    int ex, ey, en, ed;\n"
        "    const float mx = frexp(x, ex), my = frexp(y, ey);\n"
        "    const float mn = frexp(num, en), md = frexp(den, ed);\n"
        "    xa_add_me(a, (mx * my) * (mn / md), ex + ey + en - ed);\n"
        "}\n"
        "\n"
        "static inline xacc xa_merge(xacc a, xacc b)\n"
        "{\n"
        "    if (b.hi == 0.0f && b.lo == 0.0f) return a;\n"
        "    if (a.hi == 0.0f && a.lo == 0.0f) return b;\n"
        "    const int e = max(a.e, b.e);\n"
        "    const int da = max(a.e - e, -200), db = max(b.e - e, -200);\n"
        "    xacc r;\n"
        "    r.e = e;\n"
        "    r.hi = ldexp(a.hi, da);\n"
        "    r.lo = ldexp(a.lo, da);\n"
        "    two_add(r.hi, r.lo, ldexp(b.hi, db));\n"
        "    r.lo += ldexp(b.lo, db);\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline xacc xa_shuffle(xacc a, ushort off)\n"
        "{\n"
        "    xacc b;\n"
        "    b.hi = simd_shuffle_down(a.hi, off);\n"
        "    b.lo = simd_shuffle_down(a.lo, off);\n"
        "    b.e = simd_shuffle_down(a.e, off);\n"
        "    return b;\n"
        "}\n"
        "\n"
        "// Threadgroup reduction of K accumulators into out[3K] (hi, lo, e as float);\n"
        "// every thread of the threadgroup calls it.\n"
        "template <uint K>\n"
        "static void tg_xaccs(thread xacc *v, threadgroup float *tmp, uint sl, uint sg,\n"
        "                     uint nsg, device float *out)\n"
        "{\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        xacc a = v[k];\n"
        "        for (ushort off = 16; off > 0; off >>= 1) a = xa_merge(a, xa_shuffle(a, off));\n"
        "        if (sl == 0u) {\n"
        "            tmp[(sg * K + k) * 3u] = a.hi;\n"
        "            tmp[(sg * K + k) * 3u + 1u] = a.lo;\n"
        "            tmp[(sg * K + k) * 3u + 2u] = float(a.e);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            xacc a = xa_zero();\n"
        "            if (sl < nsg) {\n"
        "                a.hi = tmp[(sl * K + k) * 3u];\n"
        "                a.lo = tmp[(sl * K + k) * 3u + 1u];\n"
        "                a.e = int(tmp[(sl * K + k) * 3u + 2u]);\n"
        "            }\n"
        "            for (ushort off = 16; off > 0; off >>= 1) a = xa_merge(a, xa_shuffle(a, off));\n"
        "            if (sl == 0u) {\n"
        "                out[3u * k] = a.hi;\n"
        "                out[3u * k + 1u] = a.lo;\n"
        "                out[3u * k + 2u] = float(a.e);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "static inline xacc xa_load(device const float *p)\n"
        "{\n"
        "    xacc a;\n"
        "    a.hi = p[0];\n"
        "    a.lo = p[1];\n"
        "    a.e = int(p[2]);\n"
        "    return a;\n"
        "}\n"
        "\n"
        "// (hi + lo) 2^e as a mantissa in [0.5, 1) and exponent.\n"
        "static inline float xa_norm(xacc a, thread int &e)\n"
        "{\n"
        "    int ee;\n"
        "    const float m = frexp(a.hi + a.lo, ee);\n"
        "    e = (m == 0.0f) ? 0 : a.e + ee;\n"
        "    return m;\n"
        "}\n"
        "\n"
        "// ---- Element layout ----\n"
        "\n"
        "struct elem_ix {\n"
        "    uint NP, NN, P, le, n, e, i, j, k, lb;\n"
        "    bool live, act;\n"
        "};\n"
        "\n"
        "static inline elem_ix elem_of(constant dg_gp &p, uint tid, uint tg)\n"
        "{\n"
        "    elem_ix x;\n"
        "    x.NP = FC_NP;\n"
        "    x.NN = x.NP * x.NP * x.NP;\n"
        "    x.P = x.NP - 1u;\n"
        "    x.le = tid / x.NN;\n"
        "    x.n = tid - x.le * x.NN;\n"
        "    x.e = p.e0 + tg * p.E + x.le;\n"
        "    x.live = x.le < p.E;\n"
        "    x.act = x.live && x.e < p.e1;\n"
        "    x.i = x.n % x.NP;\n"
        "    x.j = (x.n / x.NP) % x.NP;\n"
        "    x.k = x.n / (x.NP * x.NP);\n"
        "    x.lb = x.le * x.NN;\n"
        "    return x;\n"
        "}\n"
        "\n"
        "static inline uint axis_idx(thread const elem_ix &x, uint a)\n"
        "{\n"
        "    return a == 0u ? x.i : (a == 1u ? x.j : x.k);\n"
        "}\n"
        "\n"
        "static inline uint axis_stride(thread const elem_ix &x, uint a)\n"
        "{\n"
        "    return a == 0u ? 1u : (a == 1u ? x.NP : x.NP * x.NP);\n"
        "}\n"
        "\n"
        "// Neighbor of element e across axis a, side s (0 lower, 1 upper), or -1.\n"
        "static inline int neighbor(constant dg_gp &p, uint e, uint a, uint s)\n"
        "{\n"
        "    uint c[3];\n"
        "    c[0] = e % p.nex;\n"
        "    c[1] = (e / p.nex) % p.ney;\n"
        "    c[2] = e / (p.nex * p.ney);\n"
        "    const uint ne[3] = {p.nex, p.ney, p.nez};\n"
        "    const uint bc[3] = {p.bc0, p.bc1, p.bc2};\n"
        "    if (s == 1u) {\n"
        "        if (c[a] + 1u < ne[a]) {\n"
        "            c[a]++;\n"
        "        } else if (bc[a] == BC_PERIODIC) {\n"
        "            c[a] = 0u;\n"
        "        } else {\n"
        "            return -1;\n"
        "        }\n"
        "    } else {\n"
        "        if (c[a] > 0u) {\n"
        "            c[a]--;\n"
        "        } else if (bc[a] == BC_PERIODIC) {\n"
        "            c[a] = ne[a] - 1u;\n"
        "        } else {\n"
        "            return -1;\n"
        "        }\n"
        "    }\n"
        "    return int((c[2] * p.ney + c[1]) * p.nex + c[0]);\n"
        "}\n"
        "\n"
        "static inline uint bc_of(constant dg_gp &p, uint a)\n"
        "{\n"
        "    return a == 0u ? p.bc0 : (a == 1u ? p.bc1 : p.bc2);\n"
        "}\n"
        "\n"
        "// out[n] = sum_m M[idx_a(n)][m] in[line m] along axis a.\n"
        "static inline float line_apply(constant float *M, threadgroup const float *in,\n"
        "                               thread const elem_ix &x, uint a)\n"
        "{\n"
        "    const uint st = axis_stride(x, a), idx = axis_idx(x, a);\n"
        "    const uint base = x.lb + x.n - idx * st;\n"
        "    float s = 0.0f;\n"
        "    for (uint m = 0u; m < x.NP; m++) s += M[idx * 8u + m] * in[base + m * st];\n"
        "    return s;\n"
        "}\n"
        "\n"
        "// sum over axes of D_a f_a, f_a at tg + a EN.\n"
        "static inline float deriv3(constant dg_basis &B, threadgroup const float *f,\n"
        "                           uint EN, thread const elem_ix &x)\n"
        "{\n"
        "    float o = 0.0f;\n"
        "    const uint NP = x.NP;\n"
        "    const uint b0 = x.lb + (x.k * NP + x.j) * NP;\n"
        "    const uint b1 = x.lb + x.k * NP * NP + x.i;\n"
        "    const uint b2 = x.lb + x.j * NP + x.i;\n"
        "    for (uint m = 0u; m < NP; m++) {\n"
        "        o += B.D[x.i * 8u + m] * f[b0 + m];\n"
        "        o += B.D[x.j * 8u + m] * f[EN + b1 + m * NP];\n"
        "        o += B.D[x.k * 8u + m] * f[2u * EN + b2 + m * NP * NP];\n"
        "    }\n"
        "    return o;\n"
        "}\n"
        "\n"
        "// t <- (M x M x M) t in place through scratch s (three axis passes).\n"
        "static inline void tensor3(constant float *M, threadgroup float *t, threadgroup float *s,\n"
        "                           thread const elem_ix &x)\n"
        "{\n"
        "    float v = x.live ? line_apply(M, t, x, 0u) : 0.0f;\n"
        "    if (x.live) s[x.lb + x.n] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    v = x.live ? line_apply(M, s, x, 1u) : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (x.live) t[x.lb + x.n] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    v = x.live ? line_apply(M, t, x, 2u) : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (x.live) t[x.lb + x.n] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "static inline uint pow2_at_least(uint n)\n"
        "{\n"
        "    uint q = 1u;\n"
        "    while (q < n) q <<= 1;\n"
        "    return q;\n"
        "}\n"
        "\n"
        "// Per-element sums of a, b, c over the element's nodes into slot lb.\n"
        "static inline void seg_sum3(threadgroup float *a, threadgroup float *b, threadgroup float *c,\n"
        "                            thread const elem_ix &x)\n"
        "{\n"
        "    for (uint st = pow2_at_least(x.NN) >> 1; st > 0u; st >>= 1) {\n"
        "        if (x.live && x.n < st && x.n + st < x.NN) {\n"
        "            a[x.lb + x.n] += a[x.lb + x.n + st];\n"
        "            b[x.lb + x.n] += b[x.lb + x.n + st];\n"
        "            c[x.lb + x.n] += c[x.lb + x.n + st];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void seg_max(threadgroup float *a, thread const elem_ix &x)\n"
        "{\n"
        "    for (uint st = pow2_at_least(x.NN) >> 1; st > 0u; st >>= 1) {\n"
        "        if (x.live && x.n < st && x.n + st < x.NN) {\n"
        "            a[x.lb + x.n] = max(a[x.lb + x.n], a[x.lb + x.n + st]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float gam3(constant dg_basis &B, thread const elem_ix &x)\n"
        "{\n"
        "    return B.gam[x.i] * B.gam[x.j] * B.gam[x.k];\n"
        "}\n"
        "\n"
        "static inline bool is_high(thread const elem_ix &x)\n"
        "{\n"
        "    return x.i == x.P || x.j == x.P || x.k == x.P;\n"
        "}\n"
        "\n"
        "// Persson-Peraire indicator of the hat values in t (scratch a, b, c), for\n"
        "// every element of the threadgroup; returns this thread's element value\n"
        "// and its scale m (max |hat|) and scaled total sum (hat / m)^2 gamma.\n"
        "static inline float sensor_of(constant dg_basis &B, threadgroup float *t, threadgroup float *a,\n"
        "                              threadgroup float *b, threadgroup float *c, thread const elem_ix &x,\n"
        "                              thread float &m_out, thread float &tot_out, thread uint &fo)\n"
        "{\n"
        "    const float h = x.live ? t[x.lb + x.n] : 0.0f;\n"
        "    if (x.live) a[x.lb + x.n] = fabs(h);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    seg_max(a, x);\n"
        "    const float m = x.live ? a[x.lb] : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const float y = m > 0.0f ? h / m : 0.0f;\n"
        "    const float g = gam3(B, x);\n"
        "    if (x.live) {\n"
        "        a[x.lb + x.n] = y * y * g;\n"
        "        b[x.lb + x.n] = is_high(x) ? y * y * g : 0.0f;\n"
        "        c[x.lb + x.n] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    seg_sum3(a, b, c, x);\n"
        "    const float tot = x.live ? a[x.lb] : 0.0f;\n"
        "    const float high = x.live ? b[x.lb] : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    m_out = m;\n"
        "    tot_out = tot;\n"
        "    if (!(tot > 0.0f)) return DG_FLOOR;\n"
        "    const float ratio = high / tot;\n"
        "    if (!fin(ratio)) {\n"
        "        fo |= DG_NF;\n"
        "        return NAN;\n"
        "    }\n"
        "    if (!(ratio > 0.0f)) return DG_FLOOR;\n"
        "    const float s = log10(ratio);\n"
        "    return s > DG_FLOOR ? s : DG_FLOOR;\n"
        "}\n"
        "\n"
        "// ---- Utility kernels ----\n"
        "\n"
        "kernel void dg_zero_u32(device uint *a [[buffer(0)]],\n"
        "                        constant uint &n [[buffer(1)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    for (uint q = gid; q < n; q += gsz) a[q] = 0u;\n"
        "}\n"
        "\n"
        "kernel void dg_copy_u32(device const uint *s [[buffer(0)]],\n"
        "                        device uint *d [[buffer(1)]],\n"
        "                        constant uint &n [[buffer(2)]],\n"
        "                        device atomic_uint *acc [[buffer(3)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]])\n"
        "{\n"
        "    if (acc_get(acc, A_STOP) != 0u) return;\n"
        "    for (uint q = gid; q < n; q += gsz) d[q] = s[q];\n"
        "}\n"
        "\n"
        "// Between dispatches: stop every later stage once any flag is set;\n"
        "// otherwise count a finished step when asked.\n"
        "kernel void dg_gate(device atomic_uint *acc [[buffer(0)]],\n"
        "                    constant uint &count [[buffer(1)]])\n"
        "{\n"
        "    if ((acc_get(acc, A_FIN) | acc_get(acc, A_FOUT)) != 0u) {\n"
        "        acc_set(acc, A_STOP, 1u);\n"
        "    } else if (count != 0u && acc_get(acc, A_STOP) == 0u) {\n"
        "        atomic_fetch_add_explicit(&acc[A_ITERS], 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void dg_acc_init(device uint *acc [[buffer(0)]])\n"
        "{\n"
        "    for (uint q = 0u; q < 16u; q++) acc[q] = 0u;\n"
        "    acc[A_MIN0] = 0x7f7fffffu;\n"
        "    acc[A_MIN1] = 0x7f7fffffu;\n"
        "}\n"
        "\n"
        "// Summary words; raw != 0 also writes the two flag words after them.\n"
        "kernel void dg_finalize(device atomic_uint *acc [[buffer(0)]],\n"
        "                        device uint *sum [[buffer(1)]],\n"
        "                        constant uint4 &q [[buffer(2)]])\n"
        "{\n"
        "    const uint fi = acc_get(acc, A_FIN), fo = acc_get(acc, A_FOUT);\n"
        "    const uint f = fi != 0u ? fi : fo;\n"
        "    sum[0] = q.x;\n"
        "    sum[1] = 0u;\n"
        "    sum[2] = (f & DG_NF) != 0u ? 1u : ((f & DG_RG) != 0u ? 2u : 0u);\n"
        "    sum[3] = acc_get(acc, A_ITERS);\n"
        "    sum[4] = acc_get(acc, A_RES);\n"
        "    sum[5] = acc_get(acc, A_EVENTS);\n"
        "    if (q.y != 0u) {\n"
        "        sum[6] = fi;\n"
        "        sum[7] = fo;\n"
        "        sum[8] = acc_get(acc, A_MAX0);\n"
        "        sum[9] = acc_get(acc, A_MAX1);\n"
        "        sum[10] = acc_get(acc, A_MIN0);\n"
        "        sum[11] = acc_get(acc, A_MIN1);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- 1. Volume operator ----\n"
        "\n"
        "kernel void dg_volume(device const float *u [[buffer(0)]],\n"
        "                      device const float *g [[buffer(1)]],\n"
        "                      device float *r [[buffer(2)]],\n"
        "                      device atomic_uint *acc [[buffer(3)]],\n"
        "                      device float *part [[buffer(4)]],\n"
        "                      constant dg_gp &p [[buffer(5)]],\n"
        "                      constant dg_basis &B [[buffer(6)]],\n"
        "                      threadgroup float *f [[threadgroup(0)]],\n"
        "                      threadgroup float *red [[threadgroup(1)]],\n"
        "                      uint tid [[thread_index_in_threadgroup]],\n"
        "                      uint tg [[threadgroup_position_in_grid]],\n"
        "                      uint sl [[thread_index_in_simdgroup]],\n"
        "                      uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                      uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    const elem_ix x = elem_of(p, tid, tg);\n"
        "    const uint NN = x.NN, EN = p.E * NN;\n"
        "    uint fi = 0u, fo = 0u;\n"
        "    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f, ij = 0.0f, jw = 0.0f;\n"
        "    if (x.act) {\n"
        "        device const float *ge = g + ulong(x.e) * 10ul * NN;\n"
        "        float gv[9];\n"
        "        for (uint q = 0u; q < 9u; q++) {\n"
        "            gv[q] = ge[q * NN + x.n];\n"
        "            fi |= abs_flags(gv[q], DG_MAX_GEOM);\n"
        "        }\n"
        "        const float J = ge[9u * NN + x.n];\n"
        "        fi |= val_flags(J, DG_MIN_JAC, DG_MAX_JAC);\n"
        "        ij = 1.0f / J;\n"
        "        C0 = gv[0] * p.vx + gv[1] * p.vy + gv[2] * p.vz;\n"
        "        C1 = gv[3] * p.vx + gv[4] * p.vy + gv[5] * p.vz;\n"
        "        C2 = gv[6] * p.vx + gv[7] * p.vy + gv[8] * p.vz;\n"
        "        jw = J * B.w[x.i] * B.w[x.j] * B.w[x.k];\n"
        "    }\n"
        "    xacc s[1] = {xa_zero()};\n"
        "    float mx = 0.0f;\n"
        "    for (uint c = 0u; c < p.nc; c++) {\n"
        "        const ulong off = (ulong(x.e) * p.nc + c) * NN + x.n;\n"
        "        float uv = 0.0f;\n"
        "        if (x.act) {\n"
        "            uv = u[off];\n"
        "            fi |= abs_flags(uv, DG_MAX_ABS);\n"
        "        }\n"
        "        if (x.live) {\n"
        "            f[x.lb + x.n] = C0 * uv;\n"
        "            f[EN + x.lb + x.n] = C1 * uv;\n"
        "            f[2u * EN + x.lb + x.n] = C2 * uv;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (x.act) {\n"
        "            const float v = -deriv3(B, f, EN, x) * ij;\n"
        "            r[off] = v;\n"
        "            fo |= out_flags(v);\n"
        "            if (p.stats != 0u) {\n"
        "                xa_mul(s[0], jw, v);\n"
        "                mx = max(mx, fabs(v));\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    report(acc, A_FIN, fi, sl);\n"
        "    report(acc, A_FOUT, fo, sl);\n"
        "    if (p.stats != 0u) {\n"
        "        amax(acc, A_MAX0, mx, sl);\n"
        "        tg_xaccs<1>(s, red, sl, sg, nsg, part + 3u * tg);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- 5. Modal filter ----\n"
        "\n"
        "kernel void dg_filter(device const float *u [[buffer(0)]],\n"
        "                      device float *out [[buffer(1)]],\n"
        "                      device float *sensor [[buffer(2)]],\n"
        "                      device atomic_uint *acc [[buffer(3)]],\n"
        "                      device float *part [[buffer(4)]],\n"
        "                      constant dg_gp &p [[buffer(5)]],\n"
        "                      constant dg_basis &B [[buffer(6)]],\n"
        "                      threadgroup float *t [[threadgroup(0)]],\n"
        "                      threadgroup float *red [[threadgroup(1)]],\n"
        "                      uint tid [[thread_index_in_threadgroup]],\n"
        "                      uint tg [[threadgroup_position_in_grid]],\n"
        "                      uint sl [[thread_index_in_simdgroup]],\n"
        "                      uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                      uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    const elem_ix x = elem_of(p, tid, tg);\n"
        "    const uint NN = x.NN, EN = p.E * NN;\n"
        "    threadgroup float *h = t, *s = t + EN, *a = t + 2u * EN, *b = t + 3u * EN;\n"
        "    uint fi = 0u, fo = 0u, ev = 0u;\n"
        "    xacc acc3[3] = {xa_zero(), xa_zero(), xa_zero()};\n"
        "    float smax = 0.0f;\n"
        "    const float sig3 = B.sig[x.i] * B.sig[x.j] * B.sig[x.k];\n"
        "    for (uint c = 0u; c < p.nc; c++) {\n"
        "        const ulong off = (ulong(x.e) * p.nc + c) * NN + x.n;\n"
        "        float uv = 0.0f;\n"
        "        if (x.act) {\n"
        "            uv = u[off];\n"
        "            fi |= abs_flags(uv, DG_MAX_ABS);\n"
        "        }\n"
        "        if (x.live) h[x.lb + x.n] = uv;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tensor3(B.Vi, h, s, x);\n"
        "        float m, tot;\n"
        "        const float sv = sensor_of(B, h, a, s, b, x, m, tot, fo);\n"
        "        const float hv = x.live ? h[x.lb + x.n] : 0.0f;\n"
        "        const float y = hv * sig3;\n"
        "        const float ym = m > 0.0f ? y / m : 0.0f;\n"
        "        if (x.live) {\n"
        "            a[x.lb + x.n] = ym * ym * gam3(B, x);\n"
        "            b[x.lb + x.n] = 0.0f;\n"
        "            s[x.lb + x.n] = 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        seg_sum3(a, b, s, x);\n"
        "        const float after = x.live ? a[x.lb] : 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (x.act && x.n == 0u) {\n"
        "            int em;\n"
        "            const float mm = frexp(m, em);\n"
        "            xa_add_me(acc3[0], mm * mm * tot, 2 * em);\n"
        "            xa_add_me(acc3[1], mm * mm * after, 2 * em);\n"
        "            if (c == p.sc) {\n"
        "                if (p.has_sensor != 0u) sensor[x.e] = sv;\n"
        "                fo |= out_flags(sv);\n"
        "                xa_add(acc3[2], sv);\n"
        "                smax = max(smax, sv - DG_FLOOR);\n"
        "                if (sv > DG_FLOOR) ev++;\n"
        "            }\n"
        "        }\n"
        "        if (x.live) h[x.lb + x.n] = y;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tensor3(B.V, h, s, x);\n"
        "        if (x.act) {\n"
        "            const float o = h[x.lb + x.n];\n"
        "            out[off] = o;\n"
        "            fo |= out_flags(o);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    report(acc, A_FIN, fi, sl);\n"
        "    report(acc, A_FOUT, fo, sl);\n"
        "    count_events(acc, ev, sl);\n"
        "    if (p.stats != 0u) {\n"
        "        amax(acc, A_MAX0, smax, sl);\n"
        "        tg_xaccs<3>(acc3, red, sl, sg, nsg, part + 9u * tg);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- 3. Acoustics ----\n"
        "\n"
        "static inline void ac_riemann(bool upwind, float pl, float vl, float zl, float pr, float vr,\n"
        "                              float zr, thread float &ps, thread float &vs)\n"
        "{\n"
        "    if (upwind) {\n"
        "        const float iz = 1.0f / (zl + zr);\n"
        "        ps = (zr * pl + zl * pr + zl * zr * (vl - vr)) * iz;\n"
        "        vs = (zl * vl + zr * vr + pl - pr) * iz;\n"
        "    } else {\n"
        "        ps = 0.5f * (pl + pr);\n"
        "        vs = 0.5f * (vl + vr);\n"
        "    }\n"
        "}\n"
        "\n"
        "// mode 0 rhs, 1 LSERK stage, 2 input check (+ energy), 3 energy (+ finite).\n"
        "kernel void dg_acoustic(device const float *q [[buffer(0)]],\n"
        "                        device const float *mat [[buffer(1)]],\n"
        "                        device const float *g [[buffer(2)]],\n"
        "                        device float *out [[buffer(3)]],\n"
        "                        device float *res [[buffer(4)]],\n"
        "                        device atomic_uint *acc [[buffer(5)]],\n"
        "                        device float *part [[buffer(6)]],\n"
        "                        constant dg_gp &p [[buffer(7)]],\n"
        "                        constant dg_basis &B [[buffer(8)]],\n"
        "                        threadgroup float *F [[threadgroup(0)]],\n"
        "                        threadgroup float *red [[threadgroup(1)]],\n"
        "                        uint tid [[thread_index_in_threadgroup]],\n"
        "                        uint tg [[threadgroup_position_in_grid]],\n"
        "                        uint sl [[thread_index_in_simdgroup]],\n"
        "                        uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                        uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    if (p.mode != 2u && acc_get(acc, A_STOP) != 0u) return;\n"
        "    const elem_ix x = elem_of(p, tid, tg);\n"
        "    const uint NN = x.NN, EN = p.E * NN, P = x.P;\n"
        "    uint fi = 0u, fo = 0u;\n"
        "    float pv = 0.0f, v[3] = {0.0f, 0.0f, 0.0f}, gv[9], J = 1.0f, ij = 0.0f;\n"
        "    float rho = 1.0f, cs = 1.0f;\n"
        "    device const float *ge = g + ulong(x.act ? x.e : 0u) * 10ul * NN;\n"
        "    device const float *qe = q + ulong(x.act ? x.e : 0u) * 4ul * NN;\n"
        "    for (uint b = 0u; b < 9u; b++) gv[b] = 0.0f;\n"
        "    if (x.act) {\n"
        "        for (uint b = 0u; b < 9u; b++) gv[b] = ge[b * NN + x.n];\n"
        "        J = ge[9u * NN + x.n];\n"
        "        ij = 1.0f / J;\n"
        "        rho = mat[2u * x.e];\n"
        "        cs = mat[2u * x.e + 1u];\n"
        "        pv = qe[x.n];\n"
        "        for (uint b = 0u; b < 3u; b++) v[b] = qe[(1u + b) * NN + x.n];\n"
        "        if (p.mode == 0u || p.mode == 2u) {\n"
        "            for (uint b = 0u; b < 9u; b++) fi |= abs_flags(gv[b], DG_MAX_GEOM);\n"
        "            fi |= val_flags(J, DG_MIN_JAC, DG_MAX_JAC);\n"
        "            fi |= val_flags(rho, DG_MIN_COEF, DG_MAX_COEF);\n"
        "            fi |= val_flags(cs, DG_MIN_COEF, DG_MAX_COEF);\n"
        "            fi |= abs_flags(pv, DG_MAX_ABS);\n"
        "            for (uint b = 0u; b < 3u; b++) fi |= abs_flags(v[b], DG_MAX_ABS);\n"
        "        }\n"
        "    }\n"
        "    const float K = rho * cs * cs, Z = rho * cs, ir = 1.0f / rho;\n"
        "    const float jw = J * B.w[x.i] * B.w[x.j] * B.w[x.k];\n"
        "    xacc s2[2] = {xa_zero(), xa_zero()};\n"
        "    if (p.mode >= 2u) {\n"
        "        if (x.act) {\n"
        "            if (p.mode == 3u) {\n"
        "                fo |= out_flags(pv);\n"
        "                for (uint b = 0u; b < 3u; b++) fo |= out_flags(v[b]);\n"
        "            }\n"
        "            if (p.stats != 0u) {\n"
        "                xa_mul_ratio(s2[0], pv, pv, jw, K);\n"
        "                const float jr = jw * rho;\n"
        "                for (uint b = 0u; b < 3u; b++) xa_mul3(s2[0], v[b], v[b], jr);\n"
        "            }\n"
        "        }\n"
        "        report(acc, p.mode == 2u ? A_FIN : A_FOUT, p.mode == 2u ? fi : fo, sl);\n"
        "        if (p.stats != 0u) tg_xaccs<1>(s2, red, sl, sg, nsg, part + 3u * tg);\n"
        "        return;\n"
        "    }\n"
        "    float L[4];\n"
        "    for (uint a = 0u; a < 3u; a++) {\n"
        "        const float fv = K * (gv[3u * a] * v[0] + gv[3u * a + 1u] * v[1] + gv[3u * a + 2u] * v[2]);\n"
        "        if (x.live) F[a * EN + x.lb + x.n] = fv;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    L[0] = x.live ? -deriv3(B, F, EN, x) : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint c = 0u; c < 3u; c++) {\n"
        "        for (uint a = 0u; a < 3u; a++) {\n"
        "            if (x.live) F[a * EN + x.lb + x.n] = pv * ir * gv[3u * a + c];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        L[1u + c] = x.live ? -deriv3(B, F, EN, x) : 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (x.act) {\n"
        "        const float iw = 1.0f / B.w[0];\n"
        "        for (uint a = 0u; a < 3u; a++) {\n"
        "            const uint idx = axis_idx(x, a);\n"
        "            if (idx != 0u && idx != P) continue;\n"
        "            const uint side = idx == P ? 1u : 0u;\n"
        "            const int nb = neighbor(p, x.e, a, side);\n"
        "            const float sgn = side != 0u ? 1.0f : -1.0f;\n"
        "            float N[3], nh[3], ps, vs;\n"
        "            if (nb >= 0) {\n"
        "                const uint st = axis_stride(x, a);\n"
        "                const uint nn_ = side != 0u ? x.n - P * st : x.n + P * st;\n"
        "                device const float *gn = g + ulong(nb) * 10ul * NN;\n"
        "                device const float *qn = q + ulong(nb) * 4ul * NN;\n"
        "                for (uint b = 0u; b < 3u; b++) {\n"
        "                    N[b] = side != 0u ? 0.5f * (gv[3u * a + b] + gn[(3u * a + b) * NN + nn_])\n"
        "                                      : 0.5f * (gn[(3u * a + b) * NN + nn_] + gv[3u * a + b]);\n"
        "                }\n"
        "                const float sm = sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);\n"
        "                if (!(sm > 0.0f)) continue;\n"
        "                for (uint b = 0u; b < 3u; b++) nh[b] = N[b] / sm;\n"
        "                const float Zn = mat[2u * uint(nb)] * mat[2u * uint(nb) + 1u];\n"
        "                const float pn = qn[nn_];\n"
        "                const float vn3 = qn[NN + nn_] * nh[0] + qn[2u * NN + nn_] * nh[1] +\n"
        "                                  qn[3u * NN + nn_] * nh[2];\n"
        "                const float vo3 = v[0] * nh[0] + v[1] * nh[1] + v[2] * nh[2];\n"
        "                if (side != 0u) {\n"
        "                    ac_riemann(p.upwind != 0u, pv, vo3, Z, pn, vn3, Zn, ps, vs);\n"
        "                } else {\n"
        "                    ac_riemann(p.upwind != 0u, pn, vn3, Zn, pv, vo3, Z, ps, vs);\n"
        "                }\n"
        "                const float fac = sm * iw;\n"
        "                L[0] -= fac * K * (sgn * vs - sgn * vo3);\n"
        "                const float dp = fac * ir * (ps - pv) * sgn;\n"
        "                for (uint b = 0u; b < 3u; b++) L[1u + b] -= dp * nh[b];\n"
        "            } else {\n"
        "                for (uint b = 0u; b < 3u; b++) N[b] = sgn * gv[3u * a + b];\n"
        "                const float sm = sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);\n"
        "                if (!(sm > 0.0f)) continue;\n"
        "                for (uint b = 0u; b < 3u; b++) nh[b] = N[b] / sm;\n"
        "                const float vo3 = v[0] * nh[0] + v[1] * nh[1] + v[2] * nh[2];\n"
        "                const uint bc = bc_of(p, a);\n"
        "                bool up = p.upwind != 0u;\n"
        "                float pr, vnr;\n"
        "                if (bc == BC_FREE) {\n"
        "                    pr = -pv;\n"
        "                    vnr = vo3;\n"
        "                } else if (bc == BC_RIGID) {\n"
        "                    pr = pv;\n"
        "                    vnr = -vo3;\n"
        "                } else {\n"
        "                    pr = 0.0f;\n"
        "                    vnr = 0.0f;\n"
        "                    up = true;\n"
        "                }\n"
        "                ac_riemann(up, pv, vo3, Z, pr, vnr, Z, ps, vs);\n"
        "                const float fac = sm * iw;\n"
        "                L[0] -= fac * K * (vs - vo3);\n"
        "                const float dp = fac * ir * (ps - pv);\n"
        "                for (uint b = 0u; b < 3u; b++) L[1u + b] -= dp * nh[b];\n"
        "            }\n"
        "        }\n"
        "        for (uint c = 0u; c < 4u; c++) L[c] *= ij;\n"
        "        const ulong base = ulong(x.e) * 4ul * NN + x.n;\n"
        "        if (p.mode == 0u) {\n"
        "            for (uint c = 0u; c < 4u; c++) {\n"
        "                out[base + c * NN] = L[c];\n"
        "                fo |= out_flags(L[c]);\n"
        "            }\n"
        "            if (p.stats != 0u) {\n"
        "                xa_mul_ratio(s2[0], pv, pv, jw, K);\n"
        "                xa_mul_ratio(s2[1], pv, L[0], jw, K);\n"
        "                const float jr = jw * rho;\n"
        "                for (uint b = 0u; b < 3u; b++) {\n"
        "                    xa_mul3(s2[0], v[b], v[b], jr);\n"
        "                    xa_mul3(s2[1], v[b], L[1u + b], jr);\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            const float qv[4] = {pv, v[0], v[1], v[2]};\n"
        "            for (uint c = 0u; c < 4u; c++) {\n"
        "                const float rr = p.ra * res[base + c * NN] + p.dt * L[c];\n"
        "                res[base + c * NN] = rr;\n"
        "                const float xv = qv[c] + p.rb * rr;\n"
        "                out[base + c * NN] = xv;\n"
        "                fo |= abs_flags(xv, DG_MAX_ABS);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (p.mode == 0u) report(acc, A_FIN, fi, sl);\n"
        "    report(acc, A_FOUT, fo, sl);\n"
        "    if (p.mode == 0u && p.stats != 0u) tg_xaccs<2>(s2, red, sl, sg, nsg, part + 6u * tg);\n"
        "}\n"
        "\n"
        "// ---- 4. Euler ----\n"
        "\n"
        "struct eu_pt {\n"
        "    float r, v[3], p, x, E, m[3];\n"
        "};\n"
        "\n"
        "static inline uint eu_prim(float r, float m0, float m1, float m2, float E, float gm1, bool pir,\n"
        "                           thread eu_pt &s)\n"
        "{\n"
        "    s.r = r;\n"
        "    s.m[0] = m0;\n"
        "    s.m[1] = m1;\n"
        "    s.m[2] = m2;\n"
        "    s.E = E;\n"
        "    if (!(r >= DG_FLT_MIN)) {\n"
        "        for (uint b = 0u; b < 3u; b++) s.v[b] = 0.0f;\n"
        "        s.p = 0.0f;\n"
        "        s.x = 0.0f;\n"
        "        return DG_RG;\n"
        "    }\n"
        "    const float ir = 1.0f / r;\n"
        "    for (uint b = 0u; b < 3u; b++) s.v[b] = s.m[b] * ir;\n"
        "    s.p = gm1 * (E - 0.5f * (s.m[0] * s.v[0] + s.m[1] * s.v[1] + s.m[2] * s.v[2]));\n"
        "    s.x = pir ? (E + s.p) * ir : E * ir;\n"
        "    if (!fin(s.p) || !fin(s.x) || !fin(s.v[0]) || !fin(s.v[1]) || !fin(s.v[2])) {\n"
        "        return DG_NF;\n"
        "    }\n"
        "    return s.p >= DG_FLT_MIN ? 0u : DG_RG;\n"
        "}\n"
        "\n"
        "static inline void eu_flux_n(thread const eu_pt &s, thread const float *N, thread float *f)\n"
        "{\n"
        "    const float vn = s.v[0] * N[0] + s.v[1] * N[1] + s.v[2] * N[2];\n"
        "    f[0] = s.r * vn;\n"
        "    for (uint b = 0u; b < 3u; b++) f[1u + b] = s.m[b] * vn + s.p * N[b];\n"
        "    f[4] = (s.E + s.p) * vn;\n"
        "}\n"
        "\n"
        "static inline void eu_riemann(thread const eu_pt &l, thread const eu_pt &r, thread const float *N,\n"
        "                              float gamma, bool hll, thread float *f)\n"
        "{\n"
        "    float fl[5], fr[5];\n"
        "    eu_flux_n(l, N, fl);\n"
        "    eu_flux_n(r, N, fr);\n"
        "    const float sm = sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);\n"
        "    const float cl = sqrt(gamma * l.p / l.r) * sm;\n"
        "    const float cr = sqrt(gamma * r.p / r.r) * sm;\n"
        "    const float vl = l.v[0] * N[0] + l.v[1] * N[1] + l.v[2] * N[2];\n"
        "    const float vr = r.v[0] * N[0] + r.v[1] * N[1] + r.v[2] * N[2];\n"
        "    const float ul[5] = {l.r, l.m[0], l.m[1], l.m[2], l.E};\n"
        "    const float ur[5] = {r.r, r.m[0], r.m[1], r.m[2], r.E};\n"
        "    if (!hll) {\n"
        "        const float al = fabs(vl) + cl, ar = fabs(vr) + cr;\n"
        "        const float lam = al > ar ? al : ar;\n"
        "        for (uint c = 0u; c < 5u; c++) f[c] = 0.5f * (fl[c] + fr[c]) - 0.5f * lam * (ur[c] - ul[c]);\n"
        "        return;\n"
        "    }\n"
        "    const float a1 = vl - cl, a2 = vr - cr, b1 = vl + cl, b2 = vr + cr;\n"
        "    const float sL = a1 < a2 ? a1 : a2, sR = b1 > b2 ? b1 : b2;\n"
        "    if (sL >= 0.0f) {\n"
        "        for (uint c = 0u; c < 5u; c++) f[c] = fl[c];\n"
        "    } else if (sR <= 0.0f) {\n"
        "        for (uint c = 0u; c < 5u; c++) f[c] = fr[c];\n"
        "    } else {\n"
        "        const float id = 1.0f / (sR - sL);\n"
        "        for (uint c = 0u; c < 5u; c++) f[c] = (sR * fl[c] - sL * fr[c] + sL * sR * (ur[c] - ul[c])) * id;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float eu_eps(float s, float av_max, float s0, float kap)\n"
        "{\n"
        "    if (av_max == 0.0f) return 0.0f;\n"
        "    if (s <= s0 - kap) return 0.0f;\n"
        "    if (s >= s0 + kap) return av_max;\n"
        "    return 0.5f * av_max * (1.0f + sinpi((s - s0) / (2.0f * kap)));\n"
        "}\n"
        "\n"
        "// mode 0 rhs, 1 SSP-RK3 stage, 2 input check, 3 final state (+ sums).\n"
        "kernel void dg_euler(device const float *src [[buffer(0)]],\n"
        "                     device const float *g [[buffer(1)]],\n"
        "                     device float *dst [[buffer(2)]],\n"
        "                     device const float *u0 [[buffer(3)]],\n"
        "                     device atomic_uint *acc [[buffer(4)]],\n"
        "                     device float *part [[buffer(5)]],\n"
        "                     constant dg_gp &p [[buffer(6)]],\n"
        "                     constant dg_basis &B [[buffer(7)]],\n"
        "                     threadgroup float *T [[threadgroup(0)]],\n"
        "                     threadgroup float *red [[threadgroup(1)]],\n"
        "                     uint tid [[thread_index_in_threadgroup]],\n"
        "                     uint tg [[threadgroup_position_in_grid]],\n"
        "                     uint sl [[thread_index_in_simdgroup]],\n"
        "                     uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                     uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    if (p.mode != 2u && acc_get(acc, A_STOP) != 0u) return;\n"
        "    const elem_ix x = elem_of(p, tid, tg);\n"
        "    const uint NN = x.NN, EN = p.E * NN, P = x.P, NP = x.NP;\n"
        "    const bool pir = p.pir != 0u;\n"
        "    uint fs = 0u, fo = 0u, ev = 0u;\n"
        "    float U[5] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f}, gv[9], J = 1.0f, ij = 0.0f;\n"
        "    for (uint b = 0u; b < 9u; b++) gv[b] = 0.0f;\n"
        "    device const float *ge = g + ulong(x.act ? x.e : 0u) * 10ul * NN;\n"
        "    device const float *se = src + ulong(x.act ? x.e : 0u) * 5ul * NN;\n"
        "    eu_pt S;\n"
        "    if (x.act) {\n"
        "        for (uint c = 0u; c < 5u; c++) {\n"
        "            U[c] = se[c * NN + x.n];\n"
        "            fs |= abs_flags(U[c], DG_MAX_ABS);\n"
        "        }\n"
        "        for (uint b = 0u; b < 9u; b++) gv[b] = ge[b * NN + x.n];\n"
        "        J = ge[9u * NN + x.n];\n"
        "        ij = 1.0f / J;\n"
        "        if (p.mode != 3u) {\n"
        "            for (uint b = 0u; b < 9u; b++) fs |= abs_flags(gv[b], DG_MAX_GEOM);\n"
        "            fs |= val_flags(J, DG_MIN_JAC, DG_MAX_JAC);\n"
        "        }\n"
        "    }\n"
        "    fs |= x.act ? eu_prim(U[0], U[1], U[2], U[3], U[4], p.gm1, pir, S) : 0u;\n"
        "    if (!x.act) eu_prim(1.0f, 0.0f, 0.0f, 0.0f, 1.0f, p.gm1, pir, S);\n"
        "    const float jw = J * B.w[x.i] * B.w[x.j] * B.w[x.k];\n"
        "    xacc s5[5] = {xa_zero(), xa_zero(), xa_zero(), xa_zero(), xa_zero()};\n"
        "    if (p.mode >= 2u) {\n"
        "        report(acc, A_FIN, fs, sl);\n"
        "        if (p.stats != 0u) {\n"
        "            if (x.act) {\n"
        "                for (uint c = 0u; c < 5u; c++) xa_mul(s5[c], jw, U[c]);\n"
        "            }\n"
        "            amin(acc, A_MIN0, x.act ? S.r : DG_FMAX, sl);\n"
        "            amin(acc, A_MIN1, x.act ? S.p : DG_FMAX, sl);\n"
        "            tg_xaccs<5>(s5, red, sl, sg, nsg, part + 15u * tg);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    threadgroup float *Sr = T, *Sv0 = T + EN, *Sv1 = T + 2u * EN, *Sv2 = T + 3u * EN;\n"
        "    threadgroup float *Sp = T + 4u * EN, *Sx = T + 5u * EN;\n"
        "    threadgroup float *Ja = T + 6u * EN;\n"
        "    threadgroup float *t0 = T + 9u * EN, *t1 = T + 10u * EN, *t2 = T + 11u * EN;\n"
        "    threadgroup float *epsv = T + 12u * EN;\n"
        "    if (x.live) {\n"
        "        Sr[x.lb + x.n] = S.r;\n"
        "        Sv0[x.lb + x.n] = S.v[0];\n"
        "        Sv1[x.lb + x.n] = S.v[1];\n"
        "        Sv2[x.lb + x.n] = S.v[2];\n"
        "        Sp[x.lb + x.n] = S.p;\n"
        "        Sx[x.lb + x.n] = S.x;\n"
        "    }\n"
        "    float L[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
        "    for (uint a = 0u; a < 3u; a++) {\n"
        "        if (x.live) {\n"
        "            for (uint b = 0u; b < 3u; b++) Ja[b * EN + x.lb + x.n] = gv[3u * a + b];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (x.act) {\n"
        "            const uint st = axis_stride(x, a), idx = axis_idx(x, a);\n"
        "            const uint base = x.lb + x.n - idx * st;\n"
        "            const uint me = x.lb + x.n;\n"
        "            for (uint m = 0u; m < NP; m++) {\n"
        "                const uint q = base + m * st;\n"
        "                float N[3];\n"
        "                for (uint b = 0u; b < 3u; b++) N[b] = 0.5f * (Ja[b * EN + me] + Ja[b * EN + q]);\n"
        "                const float rb = 0.5f * (S.r + Sr[q]), pb = 0.5f * (S.p + Sp[q]);\n"
        "                const float vb[3] = {0.5f * (S.v[0] + Sv0[q]), 0.5f * (S.v[1] + Sv1[q]),\n"
        "                                     0.5f * (S.v[2] + Sv2[q])};\n"
        "                const float vN = vb[0] * N[0] + vb[1] * N[1] + vb[2] * N[2];\n"
        "                const float xb = 0.5f * (S.x + Sx[q]);\n"
        "                const float mf = rb * vN;\n"
        "                const float di = 2.0f * B.D[idx * 8u + m];\n"
        "                L[0] -= di * mf;\n"
        "                for (uint b = 0u; b < 3u; b++) L[1u + b] -= di * (mf * vb[b] + pb * N[b]);\n"
        "                L[4] -= di * (pir ? mf * xb : mf * xb + pb * vN);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (x.act) {\n"
        "        const float iw = 1.0f / B.w[0];\n"
        "        for (uint a = 0u; a < 3u; a++) {\n"
        "            const uint idx = axis_idx(x, a);\n"
        "            if (idx != 0u && idx != P) continue;\n"
        "            const uint side = idx == P ? 1u : 0u;\n"
        "            const int nb = neighbor(p, x.e, a, side);\n"
        "            if (nb < 0 && bc_of(p, a) == BC_ABSORBING) continue;\n"
        "            float N[3], fstar[5], fown[5];\n"
        "            if (nb >= 0) {\n"
        "                const uint st = axis_stride(x, a);\n"
        "                const uint nn_ = side != 0u ? x.n - P * st : x.n + P * st;\n"
        "                device const float *gn = g + ulong(nb) * 10ul * NN;\n"
        "                device const float *un = src + ulong(nb) * 5ul * NN;\n"
        "                eu_pt sn;\n"
        "                eu_prim(un[nn_], un[NN + nn_], un[2u * NN + nn_], un[3u * NN + nn_],\n"
        "                        un[4u * NN + nn_], p.gm1, pir, sn);\n"
        "                for (uint b = 0u; b < 3u; b++) {\n"
        "                    N[b] = side != 0u ? 0.5f * (gv[3u * a + b] + gn[(3u * a + b) * NN + nn_])\n"
        "                                      : 0.5f * (gn[(3u * a + b) * NN + nn_] + gv[3u * a + b]);\n"
        "                }\n"
        "                if (side != 0u) {\n"
        "                    eu_riemann(S, sn, N, p.gamma, p.hll != 0u, fstar);\n"
        "                } else {\n"
        "                    eu_riemann(sn, S, N, p.gamma, p.hll != 0u, fstar);\n"
        "                }\n"
        "                eu_flux_n(S, N, fown);\n"
        "                const float sgv = side != 0u ? 1.0f : -1.0f;\n"
        "                for (uint c = 0u; c < 5u; c++) L[c] -= iw * sgv * (fstar[c] - fown[c]);\n"
        "            } else {\n"
        "                const float sgv = side != 0u ? 1.0f : -1.0f;\n"
        "                for (uint b = 0u; b < 3u; b++) N[b] = sgv * gv[3u * a + b];\n"
        "                const float n2 = N[0] * N[0] + N[1] * N[1] + N[2] * N[2];\n"
        "                if (!(n2 > 0.0f)) continue;\n"
        "                eu_pt gh = S;\n"
        "                const float vn = (S.v[0] * N[0] + S.v[1] * N[1] + S.v[2] * N[2]) / n2;\n"
        "                for (uint b = 0u; b < 3u; b++) {\n"
        "                    gh.v[b] = S.v[b] - 2.0f * vn * N[b];\n"
        "                    gh.m[b] = S.r * gh.v[b];\n"
        "                }\n"
        "                eu_riemann(S, gh, N, p.gamma, p.hll != 0u, fstar);\n"
        "                eu_flux_n(S, N, fown);\n"
        "                for (uint c = 0u; c < 5u; c++) L[c] -= iw * (fstar[c] - fown[c]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float eps = 0.0f;\n"
        "    if (p.av_max > 0.0f) {\n"
        "        if (x.live) t0[x.lb + x.n] = S.r;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tensor3(B.Vi, t0, t1, x);\n"
        "        float m, tot;\n"
        "        const float sv = sensor_of(B, t0, t1, t2, Ja, x, m, tot, fo);\n"
        "        if (fin(sv)) eps = eu_eps(sv, p.av_max, p.s0, p.skap);\n"
        "        if (x.live && x.n == 0u) epsv[x.le] = x.act ? eps : 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        bool any = false;\n"
        "        for (uint q = 0u; q < p.E; q++) any = any || epsv[q] > 0.0f;\n"
        "        if (any) {\n"
        "            const float lam3 = float(x.i * (x.i + 1u) + x.j * (x.j + 1u) + x.k * (x.k + 1u));\n"
        "            for (uint c = 0u; c < 5u; c++) {\n"
        "                if (x.live) t0[x.lb + x.n] = J * U[c];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                tensor3(B.Vi, t0, t1, x);\n"
        "                if (x.live) t0[x.lb + x.n] *= -lam3;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                tensor3(B.V, t0, t1, x);\n"
        "                if (x.live) L[c] += eps * t0[x.lb + x.n];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (x.act) {\n"
        "        for (uint c = 0u; c < 5u; c++) L[c] *= ij;\n"
        "        const ulong base = ulong(x.e) * 5ul * NN + x.n;\n"
        "        if (p.mode == 0u) {\n"
        "            for (uint c = 0u; c < 5u; c++) {\n"
        "                dst[base + c * NN] = L[c];\n"
        "                fo |= out_flags(L[c]);\n"
        "                if (p.stats != 0u) xa_mul(s5[c], jw, L[c]);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint c = 0u; c < 5u; c++) {\n"
        "                const float y = U[c] + p.dt * L[c];\n"
        "                const float v = p.ca == 0.0f ? y : p.ca * u0[base + c * NN] + p.cb * y;\n"
        "                dst[base + c * NN] = v;\n"
        "                fo |= out_flags(v);\n"
        "            }\n"
        "        }\n"
        "        if (x.n == 0u && eps > 0.0f) ev = 1u;\n"
        "    }\n"
        "    report(acc, A_FIN, fs, sl);\n"
        "    report(acc, A_FOUT, fo, sl);\n"
        "    if (p.mode == 0u || p.record != 0u) {\n"
        "        count_events(acc, ev, sl);\n"
        "        amax(acc, A_MAX0, x.act ? eps : 0.0f, sl);\n"
        "    }\n"
        "    if (p.mode == 0u && p.stats != 0u) {\n"
        "        amin(acc, A_MIN0, x.act ? S.r : DG_FMAX, sl);\n"
        "        amin(acc, A_MIN1, x.act ? S.p : DG_FMAX, sl);\n"
        "        tg_xaccs<5>(s5, red, sl, sg, nsg, part + 15u * tg);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- 2. SIPG ----\n"
        "\n"
        "// Row of A u at this thread's node; u staged in U, D_a u in G (3 EN).\n"
        "static inline float sipg_row(constant dg_gp &p, constant dg_basis &B, device const float *kap,\n"
        "                             device const float *uv, threadgroup const float *U,\n"
        "                             threadgroup const float *G, uint EN, thread const elem_ix &x)\n"
        "{\n"
        "    const uint NN = x.NN, P = x.P, NP = x.NP;\n"
        "    const float k = kap[x.e];\n"
        "    const float W = B.w[x.i] * B.w[x.j] * B.w[x.k];\n"
        "    const float sa[3] = {p.sx, p.sy, p.sz}, ha[3] = {p.hx, p.hy, p.hz};\n"
        "    const float ar[3] = {p.arx, p.ary, p.arz};\n"
        "    const uint me = x.lb + x.n;\n"
        "    float out = p.lam * p.J * W * U[me];\n"
        "    for (uint a = 0u; a < 3u; a++) {\n"
        "        const uint st = axis_stride(x, a), idx = axis_idx(x, a);\n"
        "        const uint base = me - idx * st;\n"
        "        float t = 0.0f;\n"
        "        for (uint m = 0u; m < NP; m++) {\n"
        "            const uint q = base + m * st;\n"
        "            float wq = B.w[m];\n"
        "            if (a != 0u) wq *= B.w[x.i];\n"
        "            if (a != 1u) wq *= B.w[x.j];\n"
        "            if (a != 2u) wq *= B.w[x.k];\n"
        "            t += B.D[m * 8u + idx] * wq * G[a * EN + q];\n"
        "        }\n"
        "        out += k * p.J * sa[a] * sa[a] * t;\n"
        "    }\n"
        "    for (uint a = 0u; a < 3u; a++) {\n"
        "        const uint st = axis_stride(x, a), idx = axis_idx(x, a);\n"
        "        const uint base = me - idx * st;\n"
        "        const float s = sa[a], ks = k * s;\n"
        "        float Wf = ar[a];\n"
        "        if (a != 0u) Wf *= B.w[x.i];\n"
        "        if (a != 1u) Wf *= B.w[x.j];\n"
        "        if (a != 2u) Wf *= B.w[x.k];\n"
        "        for (uint side = 0u; side < 2u; side++) {\n"
        "            const int nb = neighbor(p, x.e, a, side);\n"
        "            const uint el = side != 0u ? P : 0u, en = side != 0u ? 0u : P;\n"
        "            float dn_o = 0.0f;\n"
        "            for (uint m = 0u; m < NP; m++) dn_o += B.D[el * 8u + m] * U[base + m * st];\n"
        "            const float uo = U[base + el * st];\n"
        "            if (nb >= 0) {\n"
        "                const float kn = kap[nb];\n"
        "                const float sigma = p.pen * max(kn, k) / ha[a];\n"
        "                device const float *un = uv + ulong(nb) * NN;\n"
        "                const uint lbase = x.n - idx * st;\n"
        "                float dn_n = 0.0f;\n"
        "                for (uint m = 0u; m < NP; m++) dn_n += B.D[en * 8u + m] * un[lbase + m * st];\n"
        "                const float unv = un[lbase + en * st];\n"
        "                const float avg = 0.5f * (ks * dn_o + kn * s * dn_n);\n"
        "                const float ju = side != 0u ? uo - unv : unv - uo;\n"
        "                if (idx == el) out += side != 0u ? Wf * (sigma * ju - avg) : Wf * (avg - sigma * ju);\n"
        "                out += -Wf * 0.5f * ks * ju * B.D[el * 8u + idx];\n"
        "            } else {\n"
        "                const float sigma = p.pen * k / ha[a];\n"
        "                if (idx == el) out += side != 0u ? Wf * (sigma * uo - ks * dn_o) : Wf * (sigma * uo + ks * dn_o);\n"
        "                out += (side != 0u ? -Wf * ks * uo : Wf * ks * uo) * B.D[el * 8u + idx];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return out;\n"
        "}\n"
        "\n"
        "static inline float sipg_diag(constant dg_gp &p, constant dg_basis &B, device const float *kap,\n"
        "                              thread const elem_ix &x)\n"
        "{\n"
        "    const uint P = x.P;\n"
        "    const float k = kap[x.e];\n"
        "    const float sa[3] = {p.sx, p.sy, p.sz}, ha[3] = {p.hx, p.hy, p.hz};\n"
        "    const float ar[3] = {p.arx, p.ary, p.arz};\n"
        "    const float kj = k * p.J;\n"
        "    float d = p.lam * p.J * B.w[x.i] * B.w[x.j] * B.w[x.k];\n"
        "    d += kj * sa[0] * sa[0] * B.w[x.j] * B.w[x.k] * B.DD[x.i];\n"
        "    d += kj * sa[1] * sa[1] * B.w[x.i] * B.w[x.k] * B.DD[x.j];\n"
        "    d += kj * sa[2] * sa[2] * B.w[x.i] * B.w[x.j] * B.DD[x.k];\n"
        "    for (uint a = 0u; a < 3u; a++) {\n"
        "        const uint idx = axis_idx(x, a);\n"
        "        float Wf = ar[a];\n"
        "        if (a != 0u) Wf *= B.w[x.i];\n"
        "        if (a != 1u) Wf *= B.w[x.j];\n"
        "        if (a != 2u) Wf *= B.w[x.k];\n"
        "        const float ks = k * sa[a];\n"
        "        for (uint side = 0u; side < 2u; side++) {\n"
        "            const uint el = side != 0u ? P : 0u;\n"
        "            if (idx != el) continue;\n"
        "            const int nb = neighbor(p, x.e, a, side);\n"
        "            const float kn = nb >= 0 ? kap[nb] : k;\n"
        "            const float sigma = p.pen * max(kn, k) / ha[a];\n"
        "            const float dee = side != 0u ? -B.D[P * 8u + P] : B.D[0];\n"
        "            const float mul = nb >= 0 ? 1.0f : 2.0f;\n"
        "            d += Wf * (sigma + mul * ks * dee);\n"
        "        }\n"
        "    }\n"
        "    return d;\n"
        "}\n"
        "\n"
        "// Stage u (in U) and D_a u (in G).\n"
        "static inline void sipg_stage(constant dg_basis &B, device const float *uv, threadgroup float *U,\n"
        "                              threadgroup float *G, uint EN, thread const elem_ix &x)\n"
        "{\n"
        "    if (x.live) U[x.lb + x.n] = x.act ? uv[ulong(x.e) * x.NN + x.n] : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint a = 0u; a < 3u; a++) {\n"
        "        const float gd = x.live ? line_apply(B.D, U, x, a) : 0.0f;\n"
        "        if (x.live) G[a * EN + x.lb + x.n] = gd;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "// Input checks: kappa, f and the initial u.\n"
        "kernel void dg_sipg_check(device const float *kap [[buffer(0)]],\n"
        "                          device const float *f [[buffer(1)]],\n"
        "                          device const float *u [[buffer(2)]],\n"
        "                          device atomic_uint *acc [[buffer(3)]],\n"
        "                          constant dg_gp &p [[buffer(4)]],\n"
        "                          uint gid [[thread_position_in_grid]],\n"
        "                          uint sl [[thread_index_in_simdgroup]])\n"
        "{\n"
        "    uint fi = 0u;\n"
        "    if (gid < p.count) {\n"
        "        fi |= abs_flags(f[gid], DG_MAX_ABS);\n"
        "        fi |= abs_flags(u[gid], DG_MAX_ABS);\n"
        "        if (gid % p.nn == 0u) fi |= val_flags(kap[gid / p.nn], DG_MIN_COEF, DG_MAX_COEF);\n"
        "    }\n"
        "    report(acc, A_FIN, fi, sl);\n"
        "}\n"
        "\n"
        "// mode 0: r = M f - A u, d = diag A, p = r / d, partials (M f)^2, r.r, r.z;\n"
        "// mode 1: q = A p, partial p.q. vec = [r | p | q | d].\n"
        "kernel void dg_sipg_op(device const float *kap [[buffer(0)]],\n"
        "                       device const float *f [[buffer(1)]],\n"
        "                       device const float *u [[buffer(2)]],\n"
        "                       device float *vec [[buffer(3)]],\n"
        "                       device atomic_uint *acc [[buffer(4)]],\n"
        "                       device float *part [[buffer(5)]],\n"
        "                       constant dg_gp &p [[buffer(6)]],\n"
        "                       constant dg_basis &B [[buffer(7)]],\n"
        "                       threadgroup float *T [[threadgroup(0)]],\n"
        "                       threadgroup float *red [[threadgroup(1)]],\n"
        "                       uint tid [[thread_index_in_threadgroup]],\n"
        "                       uint tg [[threadgroup_position_in_grid]],\n"
        "                       uint sl [[thread_index_in_simdgroup]],\n"
        "                       uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                       uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    if (acc_get(acc, A_STOP) != 0u) return;\n"
        "    const elem_ix x = elem_of(p, tid, tg);\n"
        "    const uint EN = p.E * x.NN;\n"
        "    const ulong N = ulong(p.count);\n"
        "    device float *r = vec, *pv = vec + N, *qv = vec + 2ul * N, *dv = vec + 3ul * N;\n"
        "    threadgroup float *U = T, *G = T + EN;\n"
        "    const ulong me = ulong(x.act ? x.e : 0u) * x.NN + x.n;\n"
        "    xacc s3[3] = {xa_zero(), xa_zero(), xa_zero()};\n"
        "    uint fo = 0u;\n"
        "    if (p.mode == 0u) {\n"
        "        sipg_stage(B, u, U, G, EN, x);\n"
        "        if (x.act) {\n"
        "            const float d = sipg_diag(p, B, kap, x);\n"
        "            if (!fin(d)) {\n"
        "                fo |= DG_NF;\n"
        "            } else if (!(d > 0.0f)) {\n"
        "                fo |= DG_RG;\n"
        "            }\n"
        "            const float au = sipg_row(p, B, kap, u, U, G, EN, x);\n"
        "            const float b = p.J * B.w[x.i] * B.w[x.j] * B.w[x.k] * f[me];\n"
        "            const float rv = b - au;\n"
        "            fo |= out_flags(b) | out_flags(rv);\n"
        "            r[me] = rv;\n"
        "            pv[me] = rv / d;\n"
        "            dv[me] = d;\n"
        "            xa_sq(s3[0], b);\n"
        "            xa_sq(s3[1], rv);\n"
        "            xa_mul_ratio(s3[2], rv, rv, 1.0f, d);\n"
        "        }\n"
        "        report(acc, A_FOUT, fo, sl);\n"
        "        tg_xaccs<3>(s3, red, sl, sg, nsg, part + 9u * tg);\n"
        "    } else {\n"
        "        sipg_stage(B, pv, U, G, EN, x);\n"
        "        if (x.act) {\n"
        "            const float aq = sipg_row(p, B, kap, pv, U, G, EN, x);\n"
        "            qv[me] = aq;\n"
        "            xa_mul(s3[0], pv[me], aq);\n"
        "        }\n"
        "        tg_xaccs<1>(s3, red, sl, sg, nsg, part + 3u * tg);\n"
        "    }\n"
        "}\n"
        "\n"
        "// mode 0: u += alpha p, r -= alpha q, partials r.r, r.z; mode 1: p = r / d +\n"
        "// beta p; mode 2: zero u when M f = 0, then partial u . M f.\n"
        "kernel void dg_sipg_vec(device float *u [[buffer(0)]],\n"
        "                        device float *vec [[buffer(1)]],\n"
        "                        device const sipg_state *ss [[buffer(2)]],\n"
        "                        device atomic_uint *acc [[buffer(3)]],\n"
        "                        device float *part [[buffer(4)]],\n"
        "                        device const float *f [[buffer(5)]],\n"
        "                        constant dg_gp &p [[buffer(6)]],\n"
        "                        constant dg_basis &B [[buffer(7)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint tg [[threadgroup_position_in_grid]],\n"
        "                        uint sl [[thread_index_in_simdgroup]],\n"
        "                        uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                        uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float red[32u * 6u];\n"
        "    if (p.mode == 2u ? (acc_get(acc, A_FIN) | acc_get(acc, A_FOUT)) != 0u\n"
        "                     : acc_get(acc, A_STOP) != 0u) {\n"
        "        return;\n"
        "    }\n"
        "    const ulong N = ulong(p.count);\n"
        "    device float *r = vec, *pv = vec + N, *qv = vec + 2ul * N, *dv = vec + 3ul * N;\n"
        "    xacc s2[2] = {xa_zero(), xa_zero()};\n"
        "    const bool on = gid < p.count;\n"
        "    if (p.mode == 0u) {\n"
        "        if (on) {\n"
        "            const float al = ss->alpha;\n"
        "            u[gid] = fma(al, pv[gid], u[gid]);\n"
        "            const float rv = fma(-al, qv[gid], r[gid]);\n"
        "            r[gid] = rv;\n"
        "            xa_sq(s2[0], rv);\n"
        "            xa_mul_ratio(s2[1], rv, rv, 1.0f, dv[gid]);\n"
        "        }\n"
        "        tg_xaccs<2>(s2, red, sl, sg, nsg, part + 6u * tg);\n"
        "    } else if (p.mode == 1u) {\n"
        "        if (on) pv[gid] = fma(ss->beta, pv[gid], r[gid] / dv[gid]);\n"
        "    } else {\n"
        "        uint fo = 0u;\n"
        "        if (on) {\n"
        "            if (ss->zero != 0u) u[gid] = 0.0f;\n"
        "            const float uv = u[gid];\n"
        "            fo |= out_flags(uv);\n"
        "            const uint n = gid % p.nn, NP = p.np;\n"
        "            const float W = B.w[n % NP] * B.w[(n / NP) % NP] * B.w[n / (NP * NP)];\n"
        "            xa_mul(s2[0], uv, p.J * W * f[gid]);\n"
        "        }\n"
        "        report(acc, A_FOUT, fo, sl);\n"
        "        if (p.stats != 0u) tg_xaccs<1>(s2, red, sl, sg, nsg, part + 3u * tg);\n"
        "    }\n"
        "}\n"
        "\n"
        "// One threadgroup reduces the partials of the pass before it. mode 0 starts\n"
        "// the solve, 1 sets alpha, 2 sets beta and tests convergence, 3 exports the\n"
        "// state. args: [0..2] element op, [3..5] vector op, [6..8] this kernel.\n"
        "kernel void dg_sipg_scalar(device float *part [[buffer(0)]],\n"
        "                           device sipg_state *ss [[buffer(1)]],\n"
        "                           device uint *args [[buffer(2)]],\n"
        "                           device atomic_uint *acc [[buffer(3)]],\n"
        "                           constant dg_gp &p [[buffer(4)]],\n"
        "                           device float *xout [[buffer(5)]],\n"
        "                           uint tid [[thread_index_in_threadgroup]],\n"
        "                           uint tpg [[threads_per_threadgroup]],\n"
        "                           uint sl [[thread_index_in_simdgroup]],\n"
        "                           uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                           uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup float red[32u * 9u];\n"
        "    const uint mode = p.mode;\n"
        "    if (mode == 3u) {\n"
        "        if (tid == 0u) {\n"
        "            xout[0] = ss->bb_m;\n"
        "            xout[1] = float(ss->bb_e);\n"
        "            xout[2] = ss->rr_m;\n"
        "            xout[3] = float(ss->rr_e);\n"
        "            xout[4] = float(ss->conv);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    const bool stopped = acc_get(acc, A_STOP) != 0u ||\n"
        "                         (acc_get(acc, A_FIN) | acc_get(acc, A_FOUT)) != 0u;\n"
        "    const uint K = mode == 0u ? 3u : (mode == 1u ? 1u : 2u);\n"
        "    xacc v[3] = {xa_zero(), xa_zero(), xa_zero()};\n"
        "    if (!stopped) {\n"
        "        for (uint t = tid; t < p.ntg; t += tpg) {\n"
        "            for (uint q = 0u; q < K; q++) v[q] = xa_merge(v[q], xa_load(part + 3u * (K * t + q)));\n"
        "        }\n"
        "    }\n"
        "    tg_xaccs<3>(v, red, sl, sg, nsg, part + 3u * K * p.ntg);\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (tid != 0u) return;\n"
        "    if (stopped) {\n"
        "        acc_set(acc, A_STOP, 1u);\n"
        "        for (uint q = 0u; q < 9u; q++) args[q] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    device const float *sums = part + 3u * K * p.ntg;\n"
        "    int e0, e1, e2;\n"
        "    const float m0 = xa_norm(xa_load(sums), e0);\n"
        "    const float m1 = K > 1u ? xa_norm(xa_load(sums + 3u), e1) : 0.0f;\n"
        "    const float m2 = K > 2u ? xa_norm(xa_load(sums + 6u), e2) : 0.0f;\n"
        "    if (K <= 1u) e1 = 0;\n"
        "    if (K <= 2u) e2 = 0;\n"
        "    uint fl = 0u;\n"
        "    bool stop = false;\n"
        "    const float tol2 = p.tol * p.tol;\n"
        "    if (mode == 0u) {\n"
        "        ss->bb_m = m0;\n"
        "        ss->bb_e = e0;\n"
        "        ss->rr_m = m1;\n"
        "        ss->rr_e = e1;\n"
        "        ss->rz_m = m2;\n"
        "        ss->rz_e = e2;\n"
        "        ss->zero = 0u;\n"
        "        ss->conv = 0u;\n"
        "        if (!fin(m0) || !fin(m1) || !fin(m2)) {\n"
        "            fl = DG_NF;\n"
        "        } else if (m0 == 0.0f) {\n"
        "            ss->zero = 1u;\n"
        "            ss->conv = 1u;\n"
        "            ss->rr_m = 0.0f;\n"
        "            ss->rr_e = 0;\n"
        "            stop = true;\n"
        "        } else if (m2 == 0.0f || (p.tol > 0.0f && ldexp(m1 / m0, e1 - e0) <= tol2)) {\n"
        "            ss->conv = 1u;\n"
        "            stop = true;\n"
        "        }\n"
        "    } else if (mode == 1u) {\n"
        "        if (!(m0 > 0.0f)) {\n"
        "            fl = fin(m0) ? DG_RG : DG_NF;\n"
        "        } else {\n"
        "            ss->alpha = ldexp(ss->rz_m / m0, ss->rz_e - e0);\n"
        "        }\n"
        "    } else {\n"
        "        atomic_fetch_add_explicit(&acc[A_ITERS], 1u, memory_order_relaxed);\n"
        "        if (!fin(m0) || !fin(m1) || !fin(ss->alpha)) {\n"
        "            fl = DG_NF;\n"
        "        } else {\n"
        "            ss->rr_m = m0;\n"
        "            ss->rr_e = e0;\n"
        "            if (m1 == 0.0f || (p.tol > 0.0f && ldexp(m0 / ss->bb_m, e0 - ss->bb_e) <= tol2)) {\n"
        "                ss->conv = 1u;\n"
        "                stop = true;\n"
        "            } else {\n"
        "                ss->beta = ldexp(m1 / ss->rz_m, e1 - ss->rz_e);\n"
        "                ss->rz_m = m1;\n"
        "                ss->rz_e = e1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float res = 0.0f;\n"
        "    if (ss->bb_m > 0.0f) {\n"
        "        const int de = ss->rr_e - ss->bb_e;\n"
        "        const int he = de / 2;\n"
        "        res = ldexp(sqrt(ldexp(ss->rr_m / ss->bb_m, de - 2 * he)), he);\n"
        "    }\n"
        "    ss->res = res;\n"
        "    acc_set(acc, A_RES, as_type<uint>(res));\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&acc[A_FOUT], fl, memory_order_relaxed);\n"
        "    if (fl != 0u || stop) {\n"
        "        acc_set(acc, A_STOP, 1u);\n"
        "        for (uint q = 0u; q < 9u; q++) args[q] = 0u;\n"
        "        if (ss->conv != 0u) acc_set(acc, A_EVENTS, 1u);\n"
        "    } else if (mode == 0u) {\n"
        "        args[0] = p.nte;\n"
        "        args[1] = 1u;\n"
        "        args[2] = 1u;\n"
        "        args[3] = p.ntv;\n"
        "        args[4] = 1u;\n"
        "        args[5] = 1u;\n"
        "        args[6] = 1u;\n"
        "        args[7] = 1u;\n"
        "        args[8] = 1u;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-device library and pipelines specialized on the polynomial order
// ---------------------------------------------------------------------------

enum {
    K_ZERO, K_COPY, K_GATE, K_INIT, K_FIN, K_SCALAR, K_SVEC, K_SCHECK,
    K_VOL, K_FILT, K_AC, K_EU, K_SOP,
    K_NUM
};
#define K_FIRST_SPEC K_VOL

static const char *const g_dg_kernel_names[K_NUM] = {
    "dg_zero_u32", "dg_copy_u32", "dg_gate",    "dg_acc_init", "dg_finalize",
    "dg_sipg_scalar", "dg_sipg_vec", "dg_sipg_check", "dg_volume",
    "dg_filter", "dg_acoustic", "dg_euler", "dg_sipg_op"};

typedef struct dg_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_NUM][BM_DG_MAX_P + 1u];
    struct dg_gpu_cache *next;
} dg_gpu_cache;

static pthread_mutex_t g_dg_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static dg_gpu_cache *g_dg_cache_head = NULL;

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            const char *name, uint32_t p,
                                            char *msg, size_t msz)
{
    NSError *err = nil;
    id<MTLFunction> fn = nil;
    if (p > 0u) {
        MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
        const uint32_t np = p + 1u;
        [cv setConstantValue:&np type:MTLDataTypeUInt atIndex:0];
        fn = [lib newFunctionWithName:@(name) constantValues:cv error:&err];
    } else {
        fn = [lib newFunctionWithName:@(name)];
    }
    if (fn == nil) {
        if (msg != NULL && msz > 0u && msg[0] == '\0') {
            snprintf(msg, msz, "missing Metal kernel %s", name);
        }
        return nil;
    }
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msz > 0u && msg[0] == '\0') {
        snprintf(msg, msz, "PSO build failed for %s: %s", name,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static dg_gpu_cache *get_dg_gpu_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_dg_cache_lock);
    for (dg_gpu_cache *c = g_dg_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_dg_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:dg_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_dg_cache_lock);
        return NULL;
    }
    dg_gpu_cache *n = (dg_gpu_cache *)calloc(1u, sizeof(dg_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating the DG GPU cache");
        pthread_mutex_unlock(&g_dg_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_FIRST_SPEC && ok; i++) {
        n->pso[i][0] = make_pso(dev, lib, g_dg_kernel_names[i], 0u, msg, msz);
        ok = n->pso[i][0] != nil;
    }
    if (!ok) {
        for (int i = 0; i < K_NUM; i++) n->pso[i][0] = nil;
        n->lib = nil;
        n->dev = nil;
        free(n);
        pthread_mutex_unlock(&g_dg_cache_lock);
        return NULL;
    }
    n->next = g_dg_cache_head;
    g_dg_cache_head = n;
    pthread_mutex_unlock(&g_dg_cache_lock);
    return n;
}

// The pipeline of kernel k for order p (0 for the unspecialized ones),
// built on first use.
static id<MTLComputePipelineState> dg_pso(dg_gpu_cache *c, int k, uint32_t p)
{
    const uint32_t slot = k >= K_FIRST_SPEC ? p : 0u;
    pthread_mutex_lock(&g_dg_cache_lock);
    id<MTLComputePipelineState> pso = c->pso[k][slot];
    if (pso == nil) {
        pso = make_pso(c->dev, c->lib, g_dg_kernel_names[k], slot, NULL, 0u);
        c->pso[k][slot] = pso;
    }
    pthread_mutex_unlock(&g_dg_cache_lock);
    return pso;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent scratch pool (no completion handlers)
// ---------------------------------------------------------------------------

enum {
    SC_ACC = 0,   // flags, counters, extremes
    SC_A = 1,     // stage states / PCG vectors
    SC_B = 2,     // LSERK residual
    SC_ARGS = 3,  // indirect dispatch arguments
    SC_STATE = 4, // PCG scalars
    SC_PART = 5,  // PCG partial sums
    SC_PRIV_COUNT = 6
};

enum { SH_STAT = 0, SH_PART = 1, SH_AUX = 2, SH_COUNT = 3 };

typedef struct dg_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} dg_need;

@interface BmDgScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmDgScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_buf(id<MTLBuffer> __strong *slot, id<MTLDevice> dev,
                      size_t bytes, MTLResourceOptions opts)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (*slot == nil || (*slot).length < need) {
        *slot = nil;
        *slot = [dev newBufferWithLength:need options:opts];
    }
    return *slot != nil;
}

static int sc_prepare(BmDgScratch *sc, id<MTLDevice> dev, const dg_need *need)
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need->priv[i] > 0u &&
            !ensure_buf(&sc->_priv[i], dev, need->priv[i],
                        MTLResourceStorageModePrivate)) {
            return 0;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        if (need->sh[i] > 0u &&
            !ensure_buf(&sc->_sh[i], dev, need->sh[i],
                        MTLResourceStorageModeShared)) {
            return 0;
        }
    }
    return 1;
}

// Slots stay in the pool while the GPU may still use them, so a command
// buffer that does not retain its references never sees one freed; idle
// slots beyond DG_POOL_KEEP are dropped.
@interface BmDgScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmDgScratch *> *_slots;
}
- (BmDgScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmDgScratch *)sc;
@end

@implementation BmDgScratchPool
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
- (BmDgScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmDgScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmDgScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmDgScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmDgScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    [_slots addObject:sc];
    NSUInteger i = 0u;
    while (_slots.count > DG_POOL_KEEP && i < _slots.count) {
        BmDgScratch *cand = _slots[i];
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

enum { OP_VOL = 0, OP_FILT = 1, OP_AC = 2, OP_EU = 3, OP_COUNT = 4 };
enum { PLAN_SPLIT = 0, PLAN_GPU = 1, PLAN_CPU = 2, PLAN_COUNT = 3 };
enum { SV_SIPG = 0, SV_AC = 1, SV_EU = 2, SV_COUNT = 3 };

typedef struct dg_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double wall[PLAN_COUNT];
    double recent[PLAN_COUNT][DG_HETERO_RECENT];
    uint32_t nrecent[PLAN_COUNT];
    double cpu_alone_ns;
    uint32_t plan;
    uint32_t ph;
} dg_hetero_state;

// Side choice for the calls HETERO runs whole on one side.
typedef struct dg_solo_state {
    uint64_t key;
    uint32_t ph;
    uint32_t plan;  // PLAN_GPU or PLAN_CPU
    uint32_t last;  // side of the previous call; PLAN_SPLIT before the first
    uint32_t probe; // side this window's probe runs on; PLAN_SPLIT for none
    double wall[PLAN_COUNT];
    double recent[PLAN_COUNT][DG_HETERO_RECENT];
    uint32_t nrecent[PLAN_COUNT];
} dg_solo_state;

struct bm_gpu_dg {
    bm_dg_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    dg_gpu_cache *cache;
    BmDgScratch *sync_scratch;
    BmDgScratchPool *encode_pool;
    float user_split_frac;
    dg_hetero_state hetero[OP_COUNT];
    dg_solo_state solo[SV_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_dg_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static dg_gpu_cache *lazy_cache_build(bm_gpu_dg *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    dg_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_dg_build_lock);
    if (c->cache == NULL) {
        dg_gpu_cache *built = get_dg_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    dg_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_dg_build_lock);
    return out;
}

static dg_gpu_cache *lazy_cache_get(const bm_gpu_dg *ctx_in)
{
    return lazy_cache_build((bm_gpu_dg *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_dg *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + DG_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_dg *eng,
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

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * DG_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = DG_HETERO_RATE_WEIGHT * cur +
                (1.0 - DG_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > DG_HETERO_OH_CAP_NS) ns = DG_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

// A plan's call time is the fastest of its last DG_HETERO_RECENT timed
// calls (fresh drops the older ones).
static void plan_sample(dg_hetero_state *tr, uint32_t plan, uint64_t ns,
                        int fresh)
{
    if (fresh) tr->nrecent[plan] = 0u;
    tr->recent[plan][tr->nrecent[plan] % DG_HETERO_RECENT] = (double)ns;
    tr->nrecent[plan]++;
    const uint32_t k = tr->nrecent[plan] < DG_HETERO_RECENT
                           ? tr->nrecent[plan]
                           : DG_HETERO_RECENT;
    double m = tr->recent[plan][0];
    for (uint32_t i = 1u; i < k; i++) {
        if (tr->recent[plan][i] < m) m = tr->recent[plan][i];
    }
    tr->wall[plan] = m;
}

// Every window of DG_HETERO_WINDOW_CALLS calls on one shape: the first 4 run
// the split (the first of them waits for GPU timestamps and refits the
// rates), the next 8 the GPU alone, the next 4 the CPU alone when its last
// time or its rate puts it within reach of the faster of the other two, and
// the rest the plan with the lowest call time.
static int hetero_cpu_worth_probing(const dg_hetero_state *tr, double work)
{
    if (tr->plan == PLAN_CPU) return 1;
    const double a = tr->wall[PLAN_SPLIT], b = tr->wall[PLAN_GPU];
    const double best = (b > 0.0 && (a <= 0.0 || b < a)) ? b : a;
    if (best <= 0.0) return 0;
    if (tr->cpu_alone_ns > 0.0 &&
        tr->cpu_alone_ns <= DG_HETERO_CPU_PROBE * best) {
        return 1;
    }
    if (tr->cpu_rate <= 0.0) return 0;
    const double bound = tr->cpu_alone_ns > 0.0 ? DG_HETERO_CPU_PROBE
                                                : DG_HETERO_CPU_GUESS;
    return work / tr->cpu_rate <= bound * best;
}

static int hetero_plan_for_call(const bm_gpu_dg *eng, int op, uint64_t key,
                                double work)
{
    if (eng->user_split_frac > 0.0f) return PLAN_SPLIT;
    const dg_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return PLAN_SPLIT;
    const uint32_t ph = tr->ph;
    const uint32_t gpu_end = DG_HETERO_SPLIT_CALLS + DG_HETERO_GPU_CALLS;
    if (ph < DG_HETERO_SPLIT_CALLS) return PLAN_SPLIT;
    if (ph < gpu_end) return PLAN_GPU;
    if (ph < gpu_end + DG_HETERO_CPU_CALLS &&
        hetero_cpu_worth_probing(tr, work)) {
        return PLAN_CPU;
    }
    return (int)tr->plan;
}

static void hetero_pick_plan(dg_hetero_state *tr)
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
            tr->wall[k] < DG_HETERO_PLAN_MARGIN * tr->wall[best]) {
            best = k;
        }
    }
    tr->plan = best;
}

static void hetero_next_call(dg_hetero_state *tr)
{
    tr->calls++;
    tr->ph++;
    tr->recal = 0u;
    if (tr->ph < DG_HETERO_WINDOW_CALLS) return;
    tr->ph = 0u;
    tr->recal = 1u;
    if (tr->plan != PLAN_CPU) {
        tr->wall[PLAN_CPU] = 0.0;
        tr->nrecent[PLAN_CPU] = 0u;
        tr->cpu_alone_ns *= DG_HETERO_CPU_AGE;
    }
}

static void hetero_record_plan(bm_gpu_dg *eng, int op, uint64_t key, int plan,
                               uint64_t wall_ns)
{
    dg_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    // A probe's first half also pays for leaving the plan before it, so
    // only its second half is timed, and it starts the plan's record afresh.
    const uint32_t ph = tr->ph;
    const uint32_t start = DG_HETERO_SPLIT_CALLS +
                           (plan == PLAN_CPU ? DG_HETERO_GPU_CALLS : 0u);
    const uint32_t settle = (plan == PLAN_CPU ? DG_HETERO_CPU_CALLS
                                              : DG_HETERO_GPU_CALLS) / 2u;
    if (ph < start || ph >= start + settle) {
        plan_sample(tr, (uint32_t)plan, wall_ns, ph == start + settle);
        if (plan == PLAN_CPU) tr->cpu_alone_ns = tr->wall[PLAN_CPU];
        hetero_pick_plan(tr);
    }
    hetero_next_call(tr);
}

// The solve and the time steps run whole on one side. Each window of
// DG_HETERO_WINDOW_CALLS calls on one shape stays on the current side,
// except that from its call DG_SOLO_PROBE_AT it runs DG_SOLO_PROBE_CALLS
// calls on the other side when that side's last time is unknown or within
// DG_HETERO_CPU_PROBE of the current side's, and switches when the probe
// wins by the plan margin. A call is timed only when the call before it ran
// on the same side, and a side's time is the fastest of its last few timed
// calls: a GPU woken from idle takes two calls to reach its steady time.
// The other side's time ages by DG_HETERO_CPU_AGE a window, so a side that
// lost is tried again later. A fixed split keeps these calls on the GPU.
static void solo_sample(dg_solo_state *tr, uint32_t side, uint64_t ns,
                        int fresh)
{
    if (fresh) tr->nrecent[side] = 0u;
    tr->recent[side][tr->nrecent[side] % DG_HETERO_RECENT] = (double)ns;
    tr->nrecent[side]++;
    const uint32_t k = tr->nrecent[side] < DG_HETERO_RECENT
                           ? tr->nrecent[side]
                           : DG_HETERO_RECENT;
    double m = tr->recent[side][0];
    for (uint32_t i = 1u; i < k; i++) {
        if (tr->recent[side][i] < m) m = tr->recent[side][i];
    }
    tr->wall[side] = m;
}

static uint32_t solo_other(uint32_t side)
{
    return side == PLAN_GPU ? PLAN_CPU : PLAN_GPU;
}

static int solo_plan_for_call(bm_gpu_dg *eng, int sv, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return PLAN_GPU;
    dg_solo_state *tr = &eng->solo[sv];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->plan = PLAN_GPU;
        tr->last = PLAN_SPLIT;
        tr->probe = PLAN_SPLIT;
    }
    const uint32_t ph = tr->ph;
    if (ph == DG_SOLO_PROBE_AT) {
        const uint32_t o = solo_other(tr->plan);
        const double w = tr->wall[tr->plan];
        tr->probe = (w > 0.0 && (tr->wall[o] <= 0.0 ||
                                 tr->wall[o] <= DG_HETERO_CPU_PROBE * w))
                        ? o
                        : PLAN_SPLIT;
    }
    if (tr->probe != PLAN_SPLIT && ph >= DG_SOLO_PROBE_AT &&
        ph < DG_SOLO_PROBE_AT + DG_SOLO_PROBE_CALLS) {
        return (int)tr->probe;
    }
    return (int)tr->plan;
}

static void solo_record(bm_gpu_dg *eng, int sv, uint64_t key, int plan,
                        uint64_t wall_ns, int ok)
{
    if (eng->user_split_frac > 0.0f) return;
    dg_solo_state *tr = &eng->solo[sv];
    if (tr->key != key) return;
    const uint32_t side = (uint32_t)plan;
    if (ok && tr->last == side) {
        const int probing = side != tr->plan;
        solo_sample(tr, side, wall_ns,
                    probing && tr->ph == DG_SOLO_PROBE_AT + 1u);
        if (probing && tr->wall[tr->plan] > 0.0 &&
            tr->wall[side] < DG_HETERO_PLAN_MARGIN * tr->wall[tr->plan]) {
            tr->plan = side;
        }
    }
    tr->last = side;
    if (++tr->ph < DG_HETERO_WINDOW_CALLS) return;
    tr->ph = 0u;
    tr->probe = PLAN_SPLIT;
    tr->wall[solo_other(tr->plan)] *= DG_HETERO_CPU_AGE;
}

static int solo_begin(bm_gpu_dg *eng, bm_dg_mode eff, int sv, uint64_t key)
{
    if (eff != BM_DG_HETERO) return eff == BM_DG_CPU ? PLAN_CPU : PLAN_GPU;
    pthread_mutex_lock(&eng->lock);
    const int plan = solo_plan_for_call(eng, sv, key);
    pthread_mutex_unlock(&eng->lock);
    return plan;
}

static void solo_end(bm_gpu_dg *eng, bm_dg_mode eff, int sv, uint64_t key,
                     int plan, uint64_t t0, bm_status st)
{
    if (eff != BM_DG_HETERO) return;
    const uint64_t wall = bm_cpu_now_ns() - t0;
    pthread_mutex_lock(&eng->lock);
    solo_record(eng, sv, key, plan, wall, st == BM_OK);
    pthread_mutex_unlock(&eng->lock);
}

static int want_hetero_cal_wait(bm_gpu_dg *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    dg_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls == 0u || tr->recal != 0u) ? 1 : 0;
}

static double hetero_choose_frac(bm_gpu_dg *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    dg_hetero_state *tr = &eng->hetero[op];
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
                tr->gpu_frac = DG_HETERO_MIN_FRAC;
                return DG_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < DG_HETERO_MIN_FRAC) f = DG_HETERO_MIN_FRAC;
        if (f > DG_HETERO_MAX_FRAC) f = DG_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= DG_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)DG_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_dg *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts, int record_wall, uint64_t wall_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    dg_hetero_state *tr = &eng->hetero[op];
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

// GPU element count: a multiple of align in [align, total - align], or 0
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

static bm_dg_mode resolve_mode(bm_gpu_dg *eng, int any_priv, uint64_t work)
{
    if (eng->mode == BM_DG_CPU) return BM_DG_CPU;
    if (eng->mode == BM_DG_GPU) return BM_DG_GPU;
    if (eng->mode == BM_DG_HETERO) return BM_DG_HETERO;
    if (any_priv) return BM_DG_GPU;
    if (work < DG_AUTO_GPU_MIN_WORK) return BM_DG_CPU;
    return BM_DG_GPU;
}

bm_status bm_gpu_dg_create(void *device, void *queue, bm_dg_mode mode,
                           bm_gpu_dg **out, char *message, size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_dg_create arguments");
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
        BmDgScratch *sync_sc = [[BmDgScratch alloc] init];
        BmDgScratchPool *pool = [[BmDgScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_dg *eng = (bm_gpu_dg *)calloc(1u, sizeof(bm_gpu_dg));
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
    if (mode != BM_DG_CPU && mode != BM_DG_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_dg_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_dg_free(bm_gpu_dg *ctx)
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

bm_status bm_gpu_dg_set_split(bm_gpu_dg *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) {
        memset(ctx->hetero, 0, sizeof ctx->hetero);
        memset(ctx->solo, 0, sizeof ctx->solo);
    }
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Kernel parameters, basis constants and encoding helpers
// ---------------------------------------------------------------------------

typedef struct dg_gp {
    uint32_t n_elem, e0, e1, E;
    uint32_t nex, ney, nez, nc;
    uint32_t bc0, bc1, bc2, sc;
    uint32_t mode, stats, upwind, pir;
    uint32_t hll, record, has_sensor, ntg;
    uint32_t np, nn, count, nte;
    uint32_t ntv, pad2, pad3, pad4;
    float vx, vy, vz, dt;
    float hx, hy, hz, J;
    float sx, sy, sz, lam;
    float arx, ary, arz, pen;
    float ra, rb, ca, cb;
    float gamma, gm1, av_max, s0;
    float skap, tol, pad0, pad1;
} dg_gp;

typedef struct dg_basis_c {
    float v[224]; // D, V, V^-1 [8][8]; w, DD, Legendre norms, filter sigma [8]
} dg_basis_c;

static void basis_fill(dg_basis_c *b, uint32_t p, const float *sig)
{
    bm_dg_basis_tables(p, b->v);
    for (int i = 0; i < 8; i++) b->v[216 + i] = sig != NULL ? sig[i] : 1.0f;
}

static void gp_mesh(dg_gp *g, const bm_dg_mesh *m, const bm_dg_bc *bc)
{
    g->nex = m->nex;
    g->ney = m->ney;
    g->nez = m->nez;
    g->n_elem = (uint32_t)elems_of(m);
    g->np = m->p + 1u;
    g->nn = (uint32_t)nodes_of(m->p);
    g->bc0 = (uint32_t)bc[0];
    g->bc1 = (uint32_t)bc[1];
    g->bc2 = (uint32_t)bc[2];
}

// An element kernel's launch shape: E elements of (p + 1)^3 node threads per
// threadgroup, its threadgroup memory, and the pipeline limit check.
typedef struct dg_launch {
    __unsafe_unretained id<MTLComputePipelineState> pso;
    uint32_t E, W, tg_bytes, red_bytes;
} dg_launch;

static inline uint32_t round32(uint32_t v) { return (v + 31u) & ~31u; }

static int launch_for(dg_gpu_cache *c, int k, uint32_t p, uint32_t per_node,
                      uint32_t per_elem, uint32_t red_floats, dg_launch *L)
{
    id<MTLComputePipelineState> pso = dg_pso(c, k, p);
    if (pso == nil) return 0;
    const uint32_t nn = (uint32_t)nodes_of(p);
    const uint32_t mx = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    uint32_t E = DG_EW_TG / nn;
    if (E < 1u) E = 1u;
    while (E > 1u && round32(E * nn) > mx) E--;
    const uint32_t W = round32(E * nn);
    if (!check_tg_fit(pso, W)) return 0;
    uint32_t tgf = per_node * E * nn + per_elem * E;
    tgf = (tgf + 3u) & ~3u;
    const uint32_t redf = (red_floats + 3u) & ~3u;
    if ((size_t)(tgf + redf) * 4u > c->dev.maxThreadgroupMemoryLength) {
        return 0;
    }
    L->pso = pso;
    L->E = E;
    L->W = W;
    L->tg_bytes = tgf * 4u;
    L->red_bytes = redf * 4u;
    return 1;
}

static int base_fit(dg_gpu_cache *c)
{
    return check_tg_fit(dg_pso(c, K_INIT, 0u), 1u) &&
           check_tg_fit(dg_pso(c, K_FIN, 0u), 1u) &&
           check_tg_fit(dg_pso(c, K_GATE, 0u), 1u) &&
           check_tg_fit(dg_pso(c, K_ZERO, 0u), 32u) &&
           check_tg_fit(dg_pso(c, K_COPY, 0u), 32u);
}

static void enc_elem(id<MTLComputeCommandEncoder> enc, const dg_launch *L,
                     uint32_t groups)
{
    [enc setComputePipelineState:L->pso];
    [enc setThreadgroupMemoryLength:L->tg_bytes atIndex:0u];
    [enc setThreadgroupMemoryLength:L->red_bytes atIndex:1u];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(L->W, 1u, 1u)];
}

static void enc_one(id<MTLComputeCommandEncoder> enc)
{
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void enc_grid(id<MTLComputeCommandEncoder> enc,
                     id<MTLComputePipelineState> pso, uint64_t count)
{
    uint32_t w = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    if (w > DG_EW_TG) w = DG_EW_TG;
    w &= ~31u;
    if (w < 32u) w = 32u;
    uint64_t t = count < DG_GRID_CAP ? count : DG_GRID_CAP;
    if (t == 0u) t = 1u;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)t, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(w, 1u, 1u)];
}

static void enc_init(id<MTLComputeCommandEncoder> enc, dg_gpu_cache *c,
                     id<MTLBuffer> acc)
{
    [enc setComputePipelineState:dg_pso(c, K_INIT, 0u)];
    [enc setBuffer:acc offset:0u atIndex:0u];
    enc_one(enc);
}

static void enc_zero(id<MTLComputeCommandEncoder> enc, dg_gpu_cache *c,
                     id<MTLBuffer> buf, size_t off, uint32_t words)
{
    if (words == 0u) return;
    id<MTLComputePipelineState> pso = dg_pso(c, K_ZERO, 0u);
    [enc setComputePipelineState:pso];
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBytes:&words length:sizeof words atIndex:1u];
    enc_grid(enc, pso, words);
}

static void enc_copy(id<MTLComputeCommandEncoder> enc, dg_gpu_cache *c,
                     id<MTLBuffer> src, size_t so, id<MTLBuffer> dst,
                     size_t dof, uint32_t words, id<MTLBuffer> acc)
{
    if (words == 0u) return;
    id<MTLComputePipelineState> pso = dg_pso(c, K_COPY, 0u);
    [enc setComputePipelineState:pso];
    [enc setBuffer:src offset:so atIndex:0u];
    [enc setBuffer:dst offset:dof atIndex:1u];
    [enc setBytes:&words length:sizeof words atIndex:2u];
    [enc setBuffer:acc offset:0u atIndex:3u];
    enc_grid(enc, pso, words);
}

static void enc_gate(id<MTLComputeCommandEncoder> enc, dg_gpu_cache *c,
                     id<MTLBuffer> acc, uint32_t count)
{
    [enc setComputePipelineState:dg_pso(c, K_GATE, 0u)];
    [enc setBuffer:acc offset:0u atIndex:0u];
    [enc setBytes:&count length:sizeof count atIndex:1u];
    enc_one(enc);
}

static void enc_fin(id<MTLComputeCommandEncoder> enc, dg_gpu_cache *c,
                    id<MTLBuffer> acc, id<MTLBuffer> sum, size_t so,
                    uint32_t items, int raw)
{
    if (sum == nil) return;
    const uint32_t q[4] = {items, raw ? 1u : 0u, 0u, 0u};
    [enc setComputePipelineState:dg_pso(c, K_FIN, 0u)];
    [enc setBuffer:acc offset:0u atIndex:0u];
    [enc setBuffer:sum offset:so atIndex:1u];
    [enc setBytes:q length:sizeof q atIndex:2u];
    enc_one(enc);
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

static inline const float *fptr_at(mref r)
{
    return r.b != nil ? (const float *)((const uint8_t *)r.b.contents + r.off)
                      : NULL;
}

static inline float *fptr_wat(mref r)
{
    return r.b != nil ? (float *)((uint8_t *)r.b.contents + r.off) : NULL;
}

static inline id<MTLBuffer> bb(void *p) { return (__bridge id<MTLBuffer>)p; }

static void need_base(dg_need *need)
{
    memset(need, 0, sizeof *need);
    need->priv[SC_ACC] = DG_ACC_WORDS * 4u;
    need->sh[SH_STAT] = DG_RAW_WORDS * 4u;
}

// Sum of n (hi, lo, exponent) triples k floats apart, in double.
static double xa_host(const float *p) { return ldexp((double)p[0] + (double)p[1], (int)p[2]); }

static void xa_sum(const float *part, uint32_t groups, uint32_t K, double *out)
{
    for (uint32_t k = 0u; k < K; k++) out[k] = 0.0;
    for (uint32_t t = 0u; t < groups; t++) {
        for (uint32_t k = 0u; k < K; k++) out[k] += xa_host(part + 3u * (K * t + k));
    }
}

static int wants_priv(const mref *refs, int n)
{
    int priv = 0;
    for (int i = 0; i < n; i++) priv |= is_private_buf(refs[i].b);
    return priv;
}

// Mode gate shared by every synchronous call: private data never reaches
// the CPU.
static bm_status pick_mode(bm_gpu_dg *ctx, const mref *refs, int n,
                           uint64_t work, bm_dg_mode *eff)
{
    const int priv = wants_priv(refs, n);
    if ((ctx->mode == BM_DG_CPU || ctx->mode == BM_DG_HETERO) && priv) {
        return BM_ERR_ARG;
    }
    *eff = resolve_mode(ctx, priv, work);
    return BM_OK;
}

static void info_split(bm_dg_info *info, uint32_t gpu, uint32_t cpu,
                       double gpu_ns)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->gpu_elems = gpu;
    info->cpu_elems = cpu;
    info->gpu_ns = gpu_ns;
}

static bm_status info_finite_status(const bm_dg_info *info)
{
    if (!isfinite(info->residual) || !isfinite(info->gpu_ns)) {
        return BM_ERR_NONFINITE;
    }
    for (int i = 0; i < 8; i++) {
        if (!isfinite(info->totals[i])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1. Volume operator
// ---------------------------------------------------------------------------

typedef struct vol_args {
    mref u, g, r;
} vol_args;

static bm_status vol_validate(uint32_t n, const vol_args *a, mref sum)
{
    if (!ref_ok(sum)) return BM_ERR_ARG;
    if (n > 0u && (!ref_req(a->u) || !ref_req(a->g) || !ref_req(a->r))) {
        return BM_ERR_ARG;
    }
    const mref outs[2] = {n > 0u ? a->r : mr(nil, 0u, 0u), sum};
    const mref ins[2] = {n > 0u ? a->u : mr(nil, 0u, 0u),
                         n > 0u ? a->g : mr(nil, 0u, 0u)};
    return check_alias(outs, NULL, 2, ins, 2);
}

static bm_status vol_shape(dg_gpu_cache *c, uint32_t p, dg_launch *L)
{
    if (!base_fit(c) || !launch_for(c, K_VOL, p, 3u, 0u, 96u, L)) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static bm_status vol_core(bm_gpu_dg *ctx, id<MTLCommandBuffer> cb,
                          BmDgScratch *sc, uint32_t split, const vol_args *a,
                          const bm_dg_volume_params *p, int stats,
                          id<MTLBuffer> sum, size_t so, int raw)
{
    dg_gpu_cache *c = lazy_cache_get(ctx);
    dg_launch L;
    bm_status st = vol_shape(c, p->p, &L);
    if (st != BM_OK) return st;
    dg_gp gp;
    memset(&gp, 0, sizeof gp);
    gp.e0 = 0u;
    gp.e1 = split;
    gp.E = L.E;
    gp.nc = p->n_comp;
    gp.vx = p->velocity[0];
    gp.vy = p->velocity[1];
    gp.vz = p->velocity[2];
    gp.stats = stats ? 1u : 0u;
    dg_basis_c B;
    basis_fill(&B, p->p, NULL);
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_init(enc, c, acc);
    if (split > 0u) {
        [enc setBuffer:a->u.b offset:a->u.off atIndex:0u];
        [enc setBuffer:a->g.b offset:a->g.off atIndex:1u];
        [enc setBuffer:a->r.b offset:a->r.off atIndex:2u];
        [enc setBuffer:acc offset:0u atIndex:3u];
        [enc setBuffer:(stats ? sc->_sh[SH_PART] : acc) offset:0u atIndex:4u];
        [enc setBytes:&gp length:sizeof gp atIndex:5u];
        [enc setBytes:&B length:sizeof B atIndex:6u];
        enc_elem(enc, &L, div_up(split, L.E));
    }
    enc_fin(enc, c, acc, sum, so, split, raw);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 5. Modal filter
// ---------------------------------------------------------------------------

typedef struct filt_args {
    mref u, out, sensor;
} filt_args;

static bm_status filt_validate(uint32_t n, const filt_args *a, mref sum)
{
    if (!ref_ok(sum) || !ref_ok(a->sensor)) return BM_ERR_ARG;
    if (n > 0u && (!ref_req(a->u) || !ref_req(a->out))) return BM_ERR_ARG;
    const mref outs[3] = {n > 0u ? a->out : mr(nil, 0u, 0u),
                          n > 0u ? a->sensor : mr(nil, 0u, 0u), sum};
    const int same[3] = {0, -1, -1};
    const mref ins[1] = {n > 0u ? a->u : mr(nil, 0u, 0u)};
    return check_alias(outs, same, 3, ins, 1);
}

static bm_status filt_shape(dg_gpu_cache *c, uint32_t p, dg_launch *L)
{
    if (!base_fit(c) || !launch_for(c, K_FILT, p, 4u, 0u, 288u, L)) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static bm_status filt_core(bm_gpu_dg *ctx, id<MTLCommandBuffer> cb,
                           BmDgScratch *sc, uint32_t split,
                           const filt_args *a, const bm_dg_filter_params *p,
                           int stats, id<MTLBuffer> sum, size_t so, int raw)
{
    dg_gpu_cache *c = lazy_cache_get(ctx);
    dg_launch L;
    bm_status st = filt_shape(c, p->p, &L);
    if (st != BM_OK) return st;
    dg_gp gp;
    memset(&gp, 0, sizeof gp);
    gp.e1 = split;
    gp.E = L.E;
    gp.nc = p->n_comp;
    gp.sc = p->sensor_comp;
    gp.has_sensor = a->sensor.b != nil ? 1u : 0u;
    gp.stats = stats ? 1u : 0u;
    float sig[8];
    bm_dg_filter_sigma(p, sig);
    dg_basis_c B;
    basis_fill(&B, p->p, sig);
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_init(enc, c, acc);
    if (split > 0u) {
        [enc setBuffer:a->u.b offset:a->u.off atIndex:0u];
        [enc setBuffer:a->out.b offset:a->out.off atIndex:1u];
        [enc setBuffer:(a->sensor.b != nil ? a->sensor.b : acc)
                offset:(a->sensor.b != nil ? a->sensor.off : 0u)
               atIndex:2u];
        [enc setBuffer:acc offset:0u atIndex:3u];
        [enc setBuffer:(stats ? sc->_sh[SH_PART] : acc) offset:0u atIndex:4u];
        [enc setBytes:&gp length:sizeof gp atIndex:5u];
        [enc setBytes:&B length:sizeof B atIndex:6u];
        enc_elem(enc, &L, div_up(split, L.E));
    }
    enc_fin(enc, c, acc, sum, so, split, raw);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. Acoustics
// ---------------------------------------------------------------------------

typedef struct ac_args {
    mref q, mat, g, rhs;
} ac_args;

static bm_status ac_validate(const ac_args *a, int rhs_call, mref sum)
{
    if (!ref_ok(sum) || !ref_req(a->q) || !ref_req(a->mat) ||
        !ref_req(a->g)) {
        return BM_ERR_ARG;
    }
    if (rhs_call) {
        if (!ref_req(a->rhs)) return BM_ERR_ARG;
        const mref outs[2] = {a->rhs, sum};
        const mref ins[3] = {a->q, a->mat, a->g};
        return check_alias(outs, NULL, 2, ins, 3);
    }
    const mref outs[2] = {a->q, sum};
    const int same[2] = {0, -1};
    const mref ins[3] = {a->q, a->mat, a->g};
    return check_alias(outs, same, 2, ins, 3);
}

static bm_status ac_shape(dg_gpu_cache *c, uint32_t p, dg_launch *L)
{
    if (!base_fit(c) || !launch_for(c, K_AC, p, 3u, 0u, 192u, L)) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void gp_ac(dg_gp *gp, const bm_dg_acoustic_params *p, uint32_t E)
{
    memset(gp, 0, sizeof *gp);
    gp_mesh(gp, &p->mesh, p->bc);
    gp->E = E;
    gp->upwind = p->flux == BM_DG_FLUX_UPWIND ? 1u : 0u;
    gp->dt = p->dt;
}

static void enc_ac(id<MTLComputeCommandEncoder> enc, const dg_launch *L,
                   const dg_gp *gp, const dg_basis_c *B, mref q, mref mat,
                   mref g, id<MTLBuffer> out, size_t oo, id<MTLBuffer> res,
                   id<MTLBuffer> acc, id<MTLBuffer> part, size_t po,
                   uint32_t groups)
{
    [enc setBuffer:q.b offset:q.off atIndex:0u];
    [enc setBuffer:mat.b offset:mat.off atIndex:1u];
    [enc setBuffer:g.b offset:g.off atIndex:2u];
    [enc setBuffer:out offset:oo atIndex:3u];
    [enc setBuffer:res offset:0u atIndex:4u];
    [enc setBuffer:acc offset:0u atIndex:5u];
    [enc setBuffer:part offset:po atIndex:6u];
    [enc setBytes:gp length:sizeof *gp atIndex:7u];
    [enc setBytes:B length:sizeof *B atIndex:8u];
    enc_elem(enc, L, groups);
}

static bm_status ac_rhs_core(bm_gpu_dg *ctx, id<MTLCommandBuffer> cb,
                             BmDgScratch *sc, uint32_t split,
                             const ac_args *a,
                             const bm_dg_acoustic_params *p, int stats,
                             id<MTLBuffer> sum, size_t so, int raw)
{
    dg_gpu_cache *c = lazy_cache_get(ctx);
    dg_launch L;
    bm_status st = ac_shape(c, p->mesh.p, &L);
    if (st != BM_OK) return st;
    dg_gp gp;
    gp_ac(&gp, p, L.E);
    gp.e1 = split;
    gp.mode = 0u;
    gp.stats = stats ? 1u : 0u;
    dg_basis_c B;
    basis_fill(&B, p->mesh.p, NULL);
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_init(enc, c, acc);
    if (split > 0u) {
        enc_ac(enc, &L, &gp, &B, a->q, a->mat, a->g, a->rhs.b, a->rhs.off,
               acc, acc, stats ? sc->_sh[SH_PART] : acc, 0u,
               div_up(split, L.E));
    }
    enc_fin(enc, c, acc, sum, so, split, raw);
    [enc endEncoding];
    return BM_OK;
}

static const double g_rk4a[5] = {
    0.0, -567301805773.0 / 1357537059087.0,
    -2404267990393.0 / 2016746695238.0, -3550918686646.0 / 2091501179385.0,
    -1275806237668.0 / 842570457699.0};
static const double g_rk4b[5] = {
    1432997174477.0 / 9575080441755.0, 5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0, 3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0};

static void need_ac_steps(dg_gpu_cache *c, dg_need *need,
                          const bm_dg_acoustic_params *p, int stats)
{
    need_base(need);
    const size_t nq = elems_of(&p->mesh) * 4u * nodes_of(p->mesh.p);
    need->priv[SC_A] = nq * 4u;
    need->priv[SC_B] = nq * 4u;
    if (stats) {
        dg_launch L;
        const uint32_t E = ac_shape(c, p->mesh.p, &L) == BM_OK ? L.E : 1u;
        const uint32_t ng = div_up((uint32_t)elems_of(&p->mesh), E);
        need->sh[SH_PART] = (size_t)ng * 6u * 4u;
    }
}

static bm_status ac_step_core(bm_gpu_dg *ctx, id<MTLCommandBuffer> cb,
                              BmDgScratch *sc, const ac_args *a,
                              const bm_dg_acoustic_params *p, int stats,
                              id<MTLBuffer> sum, size_t so, int raw)
{
    dg_gpu_cache *c = lazy_cache_get(ctx);
    dg_launch L;
    bm_status st = ac_shape(c, p->mesh.p, &L);
    if (st != BM_OK) return st;
    const uint32_t ne = (uint32_t)elems_of(&p->mesh);
    const uint32_t ng = div_up(ne, L.E);
    const size_t nq = (size_t)ne * 4u * nodes_of(p->mesh.p);
    dg_gp gp;
    gp_ac(&gp, p, L.E);
    gp.e1 = ne;
    gp.stats = stats ? 1u : 0u;
    dg_basis_c B;
    basis_fill(&B, p->mesh.p, NULL);
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    id<MTLBuffer> alt = sc->_priv[SC_A], res = sc->_priv[SC_B];
    id<MTLBuffer> part = stats ? sc->_sh[SH_PART] : acc;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_init(enc, c, acc);
    enc_zero(enc, c, res, 0u, (uint32_t)nq);
    gp.mode = 2u;
    enc_ac(enc, &L, &gp, &B, a->q, a->mat, a->g, acc, 0u, res, acc, part, 0u,
           ng);
    enc_gate(enc, c, acc, 0u);
    mref cur = a->q;
    mref nxt = mr(alt, 0u, nq * 4u);
    gp.mode = 1u;
    for (uint32_t s = 0u; s < p->n_steps; s++) {
        for (int k = 0; k < 5; k++) {
            gp.ra = (float)g_rk4a[k];
            gp.rb = (float)g_rk4b[k];
            enc_ac(enc, &L, &gp, &B, cur, a->mat, a->g, nxt.b, nxt.off, res,
                   acc, acc, 0u, ng);
            enc_gate(enc, c, acc, k == 4 ? 1u : 0u);
            const mref t = cur;
            cur = nxt;
            nxt = t;
        }
    }
    if (cur.b != a->q.b || cur.off != a->q.off) {
        enc_copy(enc, c, cur.b, cur.off, a->q.b, a->q.off, (uint32_t)nq, acc);
    }
    gp.mode = 3u;
    enc_ac(enc, &L, &gp, &B, a->q, a->mat, a->g, acc, 0u, res, acc, part,
           (size_t)ng * 3u * 4u, ng);
    enc_fin(enc, c, acc, sum, so, ne, raw);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. Euler
// ---------------------------------------------------------------------------

typedef struct eu_args {
    mref u, g, rhs;
} eu_args;

static bm_status eu_validate(const eu_args *a, int rhs_call, mref sum)
{
    if (!ref_ok(sum) || !ref_req(a->u) || !ref_req(a->g)) return BM_ERR_ARG;
    if (rhs_call) {
        if (!ref_req(a->rhs)) return BM_ERR_ARG;
        const mref outs[2] = {a->rhs, sum};
        const mref ins[2] = {a->u, a->g};
        return check_alias(outs, NULL, 2, ins, 2);
    }
    const mref outs[2] = {a->u, sum};
    const int same[2] = {0, -1};
    const mref ins[2] = {a->u, a->g};
    return check_alias(outs, same, 2, ins, 2);
}

static bm_status eu_shape(dg_gpu_cache *c, uint32_t p, dg_launch *L)
{
    if (!base_fit(c) || !launch_for(c, K_EU, p, 12u, 1u, 480u, L)) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void gp_eu(dg_gp *gp, const bm_dg_euler_params *p, uint32_t E)
{
    memset(gp, 0, sizeof *gp);
    gp_mesh(gp, &p->mesh, p->bc);
    gp->E = E;
    gp->pir = p->split == BM_DG_SPLIT_PIROZZOLI ? 1u : 0u;
    gp->hll = p->flux == BM_DG_FLUX_HLL ? 1u : 0u;
    gp->gamma = p->gamma;
    gp->gm1 = p->gamma - 1.0f;
    gp->av_max = p->av_max;
    gp->s0 = p->sensor_s0;
    gp->skap = p->sensor_kappa;
    gp->dt = p->dt;
}

static void enc_eu(id<MTLComputeCommandEncoder> enc, const dg_launch *L,
                   const dg_gp *gp, const dg_basis_c *B, mref src, mref g,
                   id<MTLBuffer> dst, size_t dof, mref u0, id<MTLBuffer> acc,
                   id<MTLBuffer> part, uint32_t groups)
{
    [enc setBuffer:src.b offset:src.off atIndex:0u];
    [enc setBuffer:g.b offset:g.off atIndex:1u];
    [enc setBuffer:dst offset:dof atIndex:2u];
    [enc setBuffer:u0.b offset:u0.off atIndex:3u];
    [enc setBuffer:acc offset:0u atIndex:4u];
    [enc setBuffer:part offset:0u atIndex:5u];
    [enc setBytes:gp length:sizeof *gp atIndex:6u];
    [enc setBytes:B length:sizeof *B atIndex:7u];
    enc_elem(enc, L, groups);
}

static bm_status eu_rhs_core(bm_gpu_dg *ctx, id<MTLCommandBuffer> cb,
                             BmDgScratch *sc, uint32_t split,
                             const eu_args *a, const bm_dg_euler_params *p,
                             int stats, id<MTLBuffer> sum, size_t so, int raw)
{
    dg_gpu_cache *c = lazy_cache_get(ctx);
    dg_launch L;
    bm_status st = eu_shape(c, p->mesh.p, &L);
    if (st != BM_OK) return st;
    dg_gp gp;
    gp_eu(&gp, p, L.E);
    gp.e1 = split;
    gp.mode = 0u;
    gp.stats = stats ? 1u : 0u;
    dg_basis_c B;
    basis_fill(&B, p->mesh.p, NULL);
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_init(enc, c, acc);
    if (split > 0u) {
        enc_eu(enc, &L, &gp, &B, a->u, a->g, a->rhs.b, a->rhs.off, a->u, acc,
               stats ? sc->_sh[SH_PART] : acc, div_up(split, L.E));
    }
    enc_fin(enc, c, acc, sum, so, split, raw);
    [enc endEncoding];
    return BM_OK;
}

static void need_eu_steps(dg_gpu_cache *c, dg_need *need,
                          const bm_dg_euler_params *p, int stats)
{
    need_base(need);
    const size_t nq = elems_of(&p->mesh) * 5u * nodes_of(p->mesh.p);
    need->priv[SC_A] = nq * 4u;
    need->priv[SC_B] = nq * 4u;
    if (stats) {
        dg_launch L;
        const uint32_t E = eu_shape(c, p->mesh.p, &L) == BM_OK ? L.E : 1u;
        const uint32_t ng = div_up((uint32_t)elems_of(&p->mesh), E);
        need->sh[SH_PART] = (size_t)ng * 15u * 4u;
    }
}

static bm_status eu_step_core(bm_gpu_dg *ctx, id<MTLCommandBuffer> cb,
                              BmDgScratch *sc, const eu_args *a,
                              const bm_dg_euler_params *p, int stats,
                              id<MTLBuffer> sum, size_t so, int raw)
{
    dg_gpu_cache *c = lazy_cache_get(ctx);
    dg_launch L;
    bm_status st = eu_shape(c, p->mesh.p, &L);
    if (st != BM_OK) return st;
    const uint32_t ne = (uint32_t)elems_of(&p->mesh);
    const uint32_t ng = div_up(ne, L.E);
    const size_t nq = (size_t)ne * 5u * nodes_of(p->mesh.p);
    dg_gp gp;
    gp_eu(&gp, p, L.E);
    gp.e1 = ne;
    dg_basis_c B;
    basis_fill(&B, p->mesh.p, NULL);
    id<MTLBuffer> acc = sc->_priv[SC_ACC];
    const mref u1 = mr(sc->_priv[SC_A], 0u, nq * 4u);
    const mref u2 = mr(sc->_priv[SC_B], 0u, nq * 4u);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_init(enc, c, acc);
    gp.mode = 2u;
    enc_eu(enc, &L, &gp, &B, a->u, a->g, acc, 0u, a->u, acc, acc, ng);
    enc_gate(enc, c, acc, 0u);
    const float ca[3] = {0.0f, 0.75f, 1.0f / 3.0f};
    const float cbv[3] = {1.0f, 0.25f, 2.0f / 3.0f};
    const mref srcs[3] = {a->u, u1, u2};
    const mref dsts[3] = {u1, u2, a->u};
    gp.mode = 1u;
    for (uint32_t s = 0u; s < p->n_steps; s++) {
        for (int k = 0; k < 3; k++) {
            gp.ca = ca[k];
            gp.cb = cbv[k];
            gp.record = (s + 1u == p->n_steps && k == 2) ? 1u : 0u;
            enc_eu(enc, &L, &gp, &B, srcs[k], a->g, dsts[k].b, dsts[k].off,
                   a->u, acc, acc, ng);
            enc_gate(enc, c, acc, k == 2 ? 1u : 0u);
        }
    }
    gp.mode = 3u;
    gp.record = 0u;
    gp.stats = stats ? 1u : 0u;
    enc_eu(enc, &L, &gp, &B, a->u, a->g, acc, 0u, a->u, acc,
           stats ? sc->_sh[SH_PART] : acc, ng);
    enc_fin(enc, c, acc, sum, so, ne, raw);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. SIPG solve
// ---------------------------------------------------------------------------

typedef struct sipg_args {
    mref kap, f, u;
} sipg_args;

static bm_status sipg_validate(const sipg_args *a, mref sum)
{
    if (!ref_ok(sum) || !ref_req(a->kap) || !ref_req(a->f) ||
        !ref_req(a->u)) {
        return BM_ERR_ARG;
    }
    const mref outs[2] = {a->u, sum};
    const int same[2] = {2, -1};
    const mref ins[3] = {a->kap, a->f, a->u};
    return check_alias(outs, same, 2, ins, 3);
}

static bm_status sipg_shape(dg_gpu_cache *c, uint32_t p, dg_launch *L)
{
    if (!base_fit(c) || !launch_for(c, K_SOP, p, 4u, 0u, 288u, L)) {
        return BM_ERR_METAL;
    }
    if (!check_tg_fit(dg_pso(c, K_SCALAR, 0u), DG_NODE_TG) ||
        !check_tg_fit(dg_pso(c, K_SVEC, 0u), DG_NODE_TG) ||
        !check_tg_fit(dg_pso(c, K_SCHECK, 0u), DG_NODE_TG)) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void need_sipg(dg_gpu_cache *c, dg_need *need,
                      const bm_dg_sipg_params *p, int stats)
{
    need_base(need);
    const uint32_t ne = (uint32_t)elems_of(&p->mesh);
    const size_t nv = (size_t)ne * nodes_of(p->mesh.p);
    dg_launch L;
    const uint32_t E = sipg_shape(c, p->mesh.p, &L) == BM_OK ? L.E : 1u;
    const uint32_t nte = div_up(ne, E), ntv = div_up((uint32_t)nv, DG_NODE_TG);
    const uint32_t ng = nte > ntv ? nte : ntv;
    need->priv[SC_A] = nv * 4u * 4u;
    need->priv[SC_ARGS] = 64u;
    need->priv[SC_STATE] = 64u;
    need->priv[SC_PART] = ((size_t)ng * 9u + 9u) * 4u;
    need->sh[SH_AUX] = 64u;
    if (stats) need->sh[SH_PART] = (size_t)ntv * 3u * 4u;
}

static void gp_sipg(dg_gp *gp, const bm_dg_sipg_params *p, uint32_t E)
{
    memset(gp, 0, sizeof *gp);
    gp_mesh(gp, &p->mesh, p->bc);
    gp->E = E;
    double h[3];
    for (int a = 0; a < 3; a++) {
        const uint32_t ne = a == 0 ? p->mesh.nex : (a == 1 ? p->mesh.ney
                                                           : p->mesh.nez);
        h[a] = (double)p->length[a] / (double)ne;
    }
    const float hf[3] = {(float)h[0], (float)h[1], (float)h[2]};
    gp->hx = hf[0];
    gp->hy = hf[1];
    gp->hz = hf[2];
    gp->sx = (float)(2.0 / h[0]);
    gp->sy = (float)(2.0 / h[1]);
    gp->sz = (float)(2.0 / h[2]);
    gp->arx = (float)(0.25 * (double)hf[1] * hf[2]);
    gp->ary = (float)(0.25 * (double)hf[2] * hf[0]);
    gp->arz = (float)(0.25 * (double)hf[0] * hf[1]);
    gp->J = (float)((double)hf[0] * hf[1] * hf[2] / 8.0);
    gp->lam = p->lambda;
    const double np1 = (double)p->mesh.p + 1.0;
    gp->pen = (float)((double)p->penalty * np1 * np1);
    gp->tol = p->tol;
}

static bm_status sipg_core(bm_gpu_dg *ctx, id<MTLCommandBuffer> cb,
                           BmDgScratch *sc, const sipg_args *a,
                           const bm_dg_sipg_params *p, int stats,
                           id<MTLBuffer> sum, size_t so, int raw)
{
    dg_gpu_cache *c = lazy_cache_get(ctx);
    dg_launch L;
    bm_status st = sipg_shape(c, p->mesh.p, &L);
    if (st != BM_OK) return st;
    const uint32_t ne = (uint32_t)elems_of(&p->mesh);
    const uint32_t nv = ne * (uint32_t)nodes_of(p->mesh.p);
    const uint32_t nte = div_up(ne, L.E), ntv = div_up(nv, DG_NODE_TG);
    dg_gp gp;
    gp_sipg(&gp, p, L.E);
    gp.e1 = ne;
    gp.count = nv;
    gp.nte = nte;
    gp.ntv = ntv;
    dg_basis_c B;
    basis_fill(&B, p->mesh.p, NULL);
    id<MTLBuffer> acc = sc->_priv[SC_ACC], vec = sc->_priv[SC_A];
    id<MTLBuffer> args = sc->_priv[SC_ARGS], ss = sc->_priv[SC_STATE];
    id<MTLBuffer> part = sc->_priv[SC_PART];
    id<MTLComputePipelineState> scal = dg_pso(c, K_SCALAR, 0u);
    id<MTLComputePipelineState> svec = dg_pso(c, K_SVEC, 0u);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_init(enc, c, acc);
    enc_zero(enc, c, args, 0u, 16u);
    enc_zero(enc, c, ss, 0u, 16u);
    [enc setComputePipelineState:dg_pso(c, K_SCHECK, 0u)];
    [enc setBuffer:a->kap.b offset:a->kap.off atIndex:0u];
    [enc setBuffer:a->f.b offset:a->f.off atIndex:1u];
    [enc setBuffer:a->u.b offset:a->u.off atIndex:2u];
    [enc setBuffer:acc offset:0u atIndex:3u];
    [enc setBytes:&gp length:sizeof gp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(ntv, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(DG_NODE_TG, 1u, 1u)];
    enc_gate(enc, c, acc, 0u);
#define SIPG_OP(MODE, INDIRECT)                                                \
    do {                                                                       \
        dg_gp og = gp;                                                         \
        og.mode = (MODE);                                                      \
        [enc setBuffer:a->kap.b offset:a->kap.off atIndex:0u];                 \
        [enc setBuffer:a->f.b offset:a->f.off atIndex:1u];                     \
        [enc setBuffer:a->u.b offset:a->u.off atIndex:2u];                     \
        [enc setBuffer:vec offset:0u atIndex:3u];                              \
        [enc setBuffer:acc offset:0u atIndex:4u];                              \
        [enc setBuffer:part offset:0u atIndex:5u];                             \
        [enc setBytes:&og length:sizeof og atIndex:6u];                        \
        [enc setBytes:&B length:sizeof B atIndex:7u];                          \
        [enc setComputePipelineState:L.pso];                                   \
        [enc setThreadgroupMemoryLength:L.tg_bytes atIndex:0u];                \
        [enc setThreadgroupMemoryLength:L.red_bytes atIndex:1u];               \
        if (INDIRECT) {                                                        \
            [enc dispatchThreadgroupsWithIndirectBuffer:args                   \
                                   indirectBufferOffset:0u                     \
                                  threadsPerThreadgroup:MTLSizeMake(L.W, 1u,   \
                                                                    1u)];      \
        } else {                                                               \
            [enc dispatchThreadgroups:MTLSizeMake(nte, 1u, 1u)                 \
                threadsPerThreadgroup:MTLSizeMake(L.W, 1u, 1u)];               \
        }                                                                      \
    } while (0)
#define SIPG_SCALAR(MODE, NTG, INDIRECT)                                       \
    do {                                                                       \
        dg_gp sg_ = gp;                                                        \
        sg_.mode = (MODE);                                                     \
        sg_.ntg = (NTG);                                                       \
        [enc setComputePipelineState:scal];                                    \
        [enc setBuffer:part offset:0u atIndex:0u];                             \
        [enc setBuffer:ss offset:0u atIndex:1u];                               \
        [enc setBuffer:args offset:0u atIndex:2u];                             \
        [enc setBuffer:acc offset:0u atIndex:3u];                              \
        [enc setBytes:&sg_ length:sizeof sg_ atIndex:4u];                      \
        [enc setBuffer:sc->_sh[SH_AUX] offset:0u atIndex:5u];                  \
        if (INDIRECT) {                                                        \
            [enc dispatchThreadgroupsWithIndirectBuffer:args                   \
                                   indirectBufferOffset:24u                    \
                                  threadsPerThreadgroup:MTLSizeMake(           \
                                                            DG_NODE_TG, 1u,    \
                                                            1u)];              \
        } else {                                                               \
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)                  \
                threadsPerThreadgroup:MTLSizeMake(DG_NODE_TG, 1u, 1u)];        \
        }                                                                      \
    } while (0)
#define SIPG_VEC(MODE, INDIRECT, PART)                                         \
    do {                                                                       \
        dg_gp vg_ = gp;                                                        \
        vg_.mode = (MODE);                                                     \
        vg_.stats = stats ? 1u : 0u;                                           \
        [enc setComputePipelineState:svec];                                    \
        [enc setBuffer:a->u.b offset:a->u.off atIndex:0u];                     \
        [enc setBuffer:vec offset:0u atIndex:1u];                              \
        [enc setBuffer:ss offset:0u atIndex:2u];                               \
        [enc setBuffer:acc offset:0u atIndex:3u];                              \
        [enc setBuffer:(PART) offset:0u atIndex:4u];                           \
        [enc setBuffer:a->f.b offset:a->f.off atIndex:5u];                     \
        [enc setBytes:&vg_ length:sizeof vg_ atIndex:6u];                      \
        [enc setBytes:&B length:sizeof B atIndex:7u];                          \
        if (INDIRECT) {                                                        \
            [enc dispatchThreadgroupsWithIndirectBuffer:args                   \
                                   indirectBufferOffset:12u                    \
                                  threadsPerThreadgroup:MTLSizeMake(           \
                                                            DG_NODE_TG, 1u,    \
                                                            1u)];              \
        } else {                                                               \
            [enc dispatchThreadgroups:MTLSizeMake(ntv, 1u, 1u)                 \
                threadsPerThreadgroup:MTLSizeMake(DG_NODE_TG, 1u, 1u)];        \
        }                                                                      \
    } while (0)
    SIPG_OP(0u, 0);
    SIPG_SCALAR(0u, nte, 0);
    for (uint32_t it = 0u; it < p->max_iters; it++) {
        SIPG_OP(1u, 1);
        SIPG_SCALAR(1u, nte, 1);
        SIPG_VEC(0u, 1, part);
        SIPG_SCALAR(2u, ntv, 1);
        SIPG_VEC(1u, 1, part);
    }
    SIPG_VEC(2u, 0, (stats ? sc->_sh[SH_PART] : acc));
    SIPG_SCALAR(3u, 1u, 0);
#undef SIPG_OP
#undef SIPG_SCALAR
#undef SIPG_VEC
    enc_fin(enc, c, acc, sum, so, ne, raw);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Synchronous drivers
// ---------------------------------------------------------------------------

typedef uint32_t (^dg_split_fn)(double frac);
typedef bm_status (^dg_need_fn)(uint32_t split, dg_need *need);
typedef bm_status (^dg_enc_fn)(id<MTLCommandBuffer> cb, BmDgScratch *sc,
                               uint32_t split);
typedef void (^dg_cpu_fn)(uint32_t split);
typedef bm_status (^dg_post_fn)(uint32_t split, BmDgScratch *sc,
                                const uint32_t *raw);

typedef struct dg_run {
    int op;
    uint64_t key;
    uint32_t total;
    double init_frac;
    bm_dg_mode eff;
    int timing;
} dg_run;

// One command buffer for the GPU share of elements [0, split), the CPU
// share [split, total) on the calling thread meanwhile, then post_fn merges
// both sides' flags into the status (lock held). split_fn returns the GPU
// element count (0: no aligned split, so the GPU runs alone); a chosen
// fraction <= 0 runs the CPU alone.
static bm_status dg_drive(bm_gpu_dg *ctx, const dg_run *r,
                          NS_NOESCAPE dg_split_fn split_fn,
                          NS_NOESCAPE dg_need_fn need_fn,
                          NS_NOESCAPE dg_enc_fn enc_fn,
                          NS_NOESCAPE dg_cpu_fn cpu_fn,
                          NS_NOESCAPE dg_post_fn post_fn, uint32_t *split_out,
                          double *gpu_ns_out)
{
    static const uint32_t zero_raw[DG_RAW_WORDS] = {0};
    *split_out = r->total;
    *gpu_ns_out = 0.0;
    pthread_mutex_lock(&ctx->lock);
    BmDgScratch *sc = ctx->sync_scratch;
    uint32_t split = r->total;
    int cal_wait = 0, gpu_alone = 0, cpu_alone = 0;
    if (r->eff == BM_DG_HETERO) {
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
        cpu_fn(0u);
        const uint64_t wall = bm_cpu_now_ns() - t_c0;
        const bm_status cst = post_fn(0u, nil, zero_raw);
        if (adaptive) {
            pthread_mutex_lock(&ctx->lock);
            if (ctx->user_split_frac == 0.0f) {
                dg_hetero_state *tr = &ctx->hetero[r->op];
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
    dg_need need;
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
    const uint32_t *raw = (const uint32_t *)sc->_sh[SH_STAT].contents;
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
        cpu_fn(split);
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
        const bm_status fst = gst == BM_OK ? post_fn(split, sc, raw) : gst;
        if (fst == BM_OK) {
            const int used_wait_ts = (sig == 0ull);
            const uint64_t lns =
                (used_wait_ts && gpu_ns > 0.0)
                    ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns, cpu_ns)
                    : 0ull;
            if (r->eff == BM_DG_HETERO) {
                hetero_record(ctx, r->op, r->key, (double)split,
                              (double)(r->total - split), (uint64_t)gpu_ns,
                              cpu_ns, lns, used_wait_ts,
                              !cal_wait || r->timing, wall);
            }
        } else if (r->eff == BM_DG_HETERO && ctx->user_split_frac == 0.0f &&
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
    if (st == BM_OK) st = post_fn(split, sc, raw);
    if (r->eff == BM_DG_HETERO && ctx->user_split_frac == 0.0f) {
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
// the scratch after the run.
static bm_status dg_gpu_only(bm_gpu_dg *ctx, const dg_need *need,
                             NS_NOESCAPE dg_enc_fn enc_fn, int timing,
                             NS_NOESCAPE dg_post_fn post_fn,
                             double *gpu_ns_out)
{
    *gpu_ns_out = 0.0;
    pthread_mutex_lock(&ctx->lock);
    BmDgScratch *sc = ctx->sync_scratch;
    bm_status st = sc_prepare(sc, ctx->dev, need) ? BM_OK : BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = nil;
    if (st == BM_OK) {
        cb = [ctx->queue commandBuffer];
        if (cb == nil) st = BM_ERR_METAL;
    }
    if (st == BM_OK) st = enc_fn(cb, sc, 0u);
    double gpu_ns = 0.0;
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, timing ? &gpu_ns : NULL);
    }
    if (st == BM_OK) {
        st = post_fn(0u, sc, (const uint32_t *)sc->_sh[SH_STAT].contents);
    }
    *gpu_ns_out = gpu_ns;
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

// GPU raw flags and the CPU range's flags merged into one status.
static bm_status merged_status(uint32_t split, const uint32_t *raw,
                               const uint32_t *cf)
{
    const uint32_t gi = split > 0u ? raw[6] : 0u;
    const uint32_t go = split > 0u ? raw[7] : 0u;
    return flags_status(gi | cf[0], go | cf[1]);
}

static double max_bits(uint32_t split, const uint32_t *raw, int word)
{
    return split > 0u ? (double)bits_f32(raw[word]) : 0.0;
}

// ---------------------------------------------------------------------------
// Synchronous API
// ---------------------------------------------------------------------------

bm_status bm_gpu_dg_volume_rhs_f32(bm_gpu_dg *ctx, uint32_t n_elem,
                                   void *u_buf, void *geom_buf, void *r_buf,
                                   const bm_dg_volume_params *p,
                                   bm_dg_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_dg_volume_params_check(p);
    if (st != BM_OK) return st;
    if (n_elem > BM_DG_MAX_ELEMS) return BM_ERR_RANGE;
    const size_t nn = nodes_of(p->p);
    if ((uint64_t)n_elem * p->n_comp * nn > BM_DG_MAX_ENTRIES ||
        (uint64_t)n_elem * BM_DG_GEOM_ROWS * nn > BM_DG_MAX_ENTRIES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        const size_t fb = (size_t)n_elem * p->n_comp * nn * 4u;
        const vol_args a = {mr(bb(u_buf), 0u, fb),
                            mr(bb(geom_buf), 0u,
                               (size_t)n_elem * BM_DG_GEOM_ROWS * nn * 4u),
                            mr(bb(r_buf), 0u, fb)};
        st = vol_validate(n_elem, &a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        bm_dg_mode eff;
        const mref refs[3] = {a.u, a.g, a.r};
        st = pick_mode(ctx, refs, 3, (uint64_t)n_elem * nn, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_DG_CPU || n_elem == 0u) {
            if (n_elem == 0u) return BM_OK;
            return bm_cpu_dg_volume_rhs_f32(n_elem, fptr_at(a.u), fptr_at(a.g),
                                            fptr_wat(a.r), p, info);
        }
        dg_gpu_cache *c = lazy_cache_get(ctx);
        dg_launch L;
        st = vol_shape(c, p->p, &L);
        if (st != BM_OK) return st;
        const int stats = info != NULL;
        const dg_run r = {OP_VOL, shape_key(n_elem, p->p, p->n_comp, 0u, 0u, 0u),
                          n_elem, 0.75, eff, info != NULL};
        const uint64_t align = line_step((uint64_t)p->n_comp * nn * 4u);
        uint32_t cf_s[3] = {0u, 0u, 0u};
        uint32_t *const cf = cf_s;
        double ct_s[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double *const ct = ct_s;
        double gt_s[2] = {0.0, 0.0};
        double *const gt = gt_s;
        uint32_t split = n_elem;
        double gpu_ns = 0.0;
        st = dg_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(n_elem, align, fr);
            },
            ^bm_status(uint32_t sp, dg_need *need) {
                need_base(need);
                if (stats) need->sh[SH_PART] = (size_t)div_up(sp, L.E) * 12u + 16u;
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmDgScratch *sc, uint32_t sp) {
                return vol_core(ctx, cb, sc, sp, &a, p, stats,
                                sc->_sh[SH_STAT], 0u, 1);
            },
            ^(uint32_t sp) {
                bm_dg_cpu_range(0, p, fptr_at(a.u), fptr_at(a.g), NULL,
                                fptr_wat(a.r), NULL, sp, n_elem, p->threads,
                                cf, ct);
            },
            ^bm_status(uint32_t sp, BmDgScratch *sc, const uint32_t *raw) {
                if (stats && sp > 0u && sc != nil) {
                    xa_sum((const float *)sc->_sh[SH_PART].contents,
                           div_up(sp, L.E), 1u, gt);
                }
                gt[1] = max_bits(sp, raw, 8);
                return merged_status(sp, raw, cf);
            },
            &split, &gpu_ns);
        if (info != NULL && st != BM_ERR_METAL && st != BM_ERR_GPU &&
            st != BM_ERR_MEMORY) {
            info_split(info, split, n_elem - split, gpu_ns);
            info->totals[0] = gt[0] + ct[0];
            info->totals[1] = gt[1] > ct[1] ? gt[1] : ct[1];
            if (st == BM_OK) st = info_finite_status(info);
        }
        return st;
    }
}

bm_status bm_gpu_dg_modal_filter_f32(bm_gpu_dg *ctx, uint32_t n_elem,
                                     void *u_buf, void *out_buf,
                                     void *sensor_buf,
                                     const bm_dg_filter_params *p,
                                     bm_dg_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_dg_filter_params_check(p);
    if (st != BM_OK) return st;
    if (n_elem > BM_DG_MAX_ELEMS) return BM_ERR_RANGE;
    const size_t nn = nodes_of(p->p);
    if ((uint64_t)n_elem * p->n_comp * nn > BM_DG_MAX_ENTRIES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        const size_t fb = (size_t)n_elem * p->n_comp * nn * 4u;
        const filt_args a = {mr(bb(u_buf), 0u, fb), mr(bb(out_buf), 0u, fb),
                             mr(bb(sensor_buf), 0u, (size_t)n_elem * 4u)};
        st = filt_validate(n_elem, &a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        bm_dg_mode eff;
        const mref refs[3] = {a.u, a.out, a.sensor};
        st = pick_mode(ctx, refs, 3, (uint64_t)n_elem * nn, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_DG_CPU || n_elem == 0u) {
            if (n_elem == 0u) return BM_OK;
            return bm_cpu_dg_modal_filter_f32(n_elem, fptr_at(a.u),
                                              fptr_wat(a.out),
                                              fptr_wat(a.sensor), p, info);
        }
        dg_gpu_cache *c = lazy_cache_get(ctx);
        dg_launch L;
        st = filt_shape(c, p->p, &L);
        if (st != BM_OK) return st;
        const int stats = info != NULL;
        const dg_run r = {OP_FILT,
                          shape_key(n_elem, p->p, p->n_comp,
                                    a.sensor.b != nil ? 1u : 0u, 0u, 0u),
                          n_elem, 0.75, eff, info != NULL};
        uint64_t align = line_step((uint64_t)p->n_comp * nn * 4u);
        if (a.sensor.b != nil) align = lcm64(align, line_step(4u));
        uint32_t cf_s[3] = {0u, 0u, 0u};
        uint32_t *const cf = cf_s;
        double ct_s[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double *const ct = ct_s;
        double gt_s[4] = {0.0, 0.0, 0.0, -INFINITY};
        double *const gt = gt_s;
        __block uint32_t gev = 0u;
        uint32_t split = n_elem;
        double gpu_ns = 0.0;
        ct[3] = -INFINITY;
        st = dg_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(n_elem, align, fr);
            },
            ^bm_status(uint32_t sp, dg_need *need) {
                need_base(need);
                if (stats) need->sh[SH_PART] = (size_t)div_up(sp, L.E) * 36u + 16u;
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmDgScratch *sc, uint32_t sp) {
                return filt_core(ctx, cb, sc, sp, &a, p, stats,
                                 sc->_sh[SH_STAT], 0u, 1);
            },
            ^(uint32_t sp) {
                bm_dg_cpu_range(1, p, fptr_at(a.u), NULL, NULL,
                                fptr_wat(a.out), fptr_wat(a.sensor), sp,
                                n_elem, p->threads, cf, ct);
            },
            ^bm_status(uint32_t sp, BmDgScratch *sc, const uint32_t *raw) {
                if (sp > 0u) {
                    if (stats && sc != nil) {
                        xa_sum((const float *)sc->_sh[SH_PART].contents,
                               div_up(sp, L.E), 3u, gt);
                    }
                    gt[3] = max_bits(sp, raw, 8) + (double)BM_DG_SENSOR_FLOOR;
                    gev = raw[5];
                }
                return merged_status(sp, raw, cf);
            },
            &split, &gpu_ns);
        if (info != NULL && st != BM_ERR_METAL && st != BM_ERR_GPU &&
            st != BM_ERR_MEMORY) {
            info_split(info, split, n_elem - split, gpu_ns);
            info->events = gev + cf[2];
            info->totals[0] = gt[0] + ct[0];
            info->totals[1] = gt[1] + ct[1];
            info->totals[2] = (gt[2] + ct[2]) / (double)n_elem;
            info->totals[3] = gt[3] > ct[3] ? gt[3] : ct[3];
            if (st == BM_OK) st = info_finite_status(info);
        }
        return st;
    }
}

static bm_status ac_sizes(const bm_dg_acoustic_params *p, int rhs_call)
{
    bm_dg_acoustic_params q = *p;
    if (rhs_call) {
        q.dt = 1.0f;
        q.n_steps = 1u;
    }
    bm_status st = bm_dg_acoustic_params_check(&q);
    if (st != BM_OK) return st;
    if ((uint64_t)elems_of(&p->mesh) * BM_DG_GEOM_ROWS * nodes_of(p->mesh.p) >
        BM_DG_MAX_ENTRIES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static ac_args ac_refs(void *q, size_t qo, void *mat, size_t mo, void *g,
                       size_t go, void *rhs, size_t ro,
                       const bm_dg_acoustic_params *p)
{
    const size_t ne = elems_of(&p->mesh), nn = nodes_of(p->mesh.p);
    const size_t qb = ne * 4u * nn * 4u;
    ac_args a = {mr(bb(q), qo, qb), mr(bb(mat), mo, ne * 8u),
                 mr(bb(g), go, ne * BM_DG_GEOM_ROWS * nn * 4u),
                 mr(bb(rhs), ro, qb)};
    return a;
}

bm_status bm_gpu_dg_acoustic_rhs_f32(bm_gpu_dg *ctx, void *q_buf,
                                     void *mat_buf, void *geom_buf,
                                     void *rhs_buf,
                                     const bm_dg_acoustic_params *p,
                                     bm_dg_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = p == NULL ? BM_ERR_ARG : ac_sizes(p, 1);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const ac_args a = ac_refs(q_buf, 0u, mat_buf, 0u, geom_buf, 0u,
                                  rhs_buf, 0u, p);
        st = ac_validate(&a, 1, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        const uint32_t ne = (uint32_t)elems_of(&p->mesh);
        const size_t nn = nodes_of(p->mesh.p);
        bm_dg_mode eff;
        const mref refs[4] = {a.q, a.mat, a.g, a.rhs};
        st = pick_mode(ctx, refs, 4, (uint64_t)ne * nn, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_DG_CPU) {
            return bm_cpu_dg_acoustic_rhs_f32(fptr_at(a.q), fptr_at(a.mat),
                                              fptr_at(a.g), fptr_wat(a.rhs),
                                              p, info);
        }
        dg_gpu_cache *c = lazy_cache_get(ctx);
        dg_launch L;
        st = ac_shape(c, p->mesh.p, &L);
        if (st != BM_OK) return st;
        const int stats = info != NULL;
        const dg_run r = {OP_AC,
                          shape_key(p->mesh.nex, p->mesh.ney, p->mesh.nez,
                                    p->mesh.p, (uint32_t)p->flux,
                                    (uint32_t)p->bc[0] |
                                        ((uint32_t)p->bc[1] << 4) |
                                        ((uint32_t)p->bc[2] << 8)),
                          ne, 0.75, eff, info != NULL};
        const uint64_t align = line_step((uint64_t)4u * nn * 4u);
        uint32_t cf_s[3] = {0u, 0u, 0u};
        uint32_t *const cf = cf_s;
        double ct_s[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double *const ct = ct_s;
        double gt_s[2] = {0.0, 0.0};
        double *const gt = gt_s;
        uint32_t split = ne;
        double gpu_ns = 0.0;
        st = dg_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(ne, align, fr);
            },
            ^bm_status(uint32_t sp, dg_need *need) {
                need_base(need);
                if (stats) need->sh[SH_PART] = (size_t)div_up(sp, L.E) * 24u + 16u;
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmDgScratch *sc, uint32_t sp) {
                return ac_rhs_core(ctx, cb, sc, sp, &a, p, stats,
                                   sc->_sh[SH_STAT], 0u, 1);
            },
            ^(uint32_t sp) {
                bm_dg_cpu_range(2, p, fptr_at(a.q), fptr_at(a.mat),
                                fptr_at(a.g), fptr_wat(a.rhs), NULL, sp, ne,
                                p->threads, cf, ct);
            },
            ^bm_status(uint32_t sp, BmDgScratch *sc, const uint32_t *raw) {
                if (stats && sp > 0u && sc != nil) {
                    xa_sum((const float *)sc->_sh[SH_PART].contents,
                           div_up(sp, L.E), 2u, gt);
                    gt[0] *= 0.5;
                }
                return merged_status(sp, raw, cf);
            },
            &split, &gpu_ns);
        if (info != NULL && st != BM_ERR_METAL && st != BM_ERR_GPU &&
            st != BM_ERR_MEMORY) {
            info_split(info, split, ne - split, gpu_ns);
            info->totals[0] = gt[0] + ct[0];
            info->totals[1] = gt[1] + ct[1];
            if (st == BM_OK) st = info_finite_status(info);
        }
        return st;
    }
}

bm_status bm_gpu_dg_acoustic_step_f32(bm_gpu_dg *ctx, void *q_buf,
                                      void *mat_buf, void *geom_buf,
                                      const bm_dg_acoustic_params *p,
                                      bm_dg_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = p == NULL ? BM_ERR_ARG : ac_sizes(p, 0);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const ac_args a = ac_refs(q_buf, 0u, mat_buf, 0u, geom_buf, 0u, NULL,
                                  0u, p);
        st = ac_validate(&a, 0, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        const uint32_t ne = (uint32_t)elems_of(&p->mesh);
        bm_dg_mode eff;
        const mref refs[3] = {a.q, a.mat, a.g};
        st = pick_mode(ctx, refs, 3, (uint64_t)ne * nodes_of(p->mesh.p), &eff);
        if (st != BM_OK) return st;
        const uint64_t key =
            shape_key(p->mesh.nex, p->mesh.ney, p->mesh.nez, p->mesh.p,
                      (uint32_t)p->flux | (p->n_steps << 4),
                      (uint32_t)p->bc[0] |
                          ((uint32_t)p->bc[1] << 4) |
                          ((uint32_t)p->bc[2] << 8));
        const int plan = solo_begin(ctx, eff, SV_AC, key);
        const uint64_t t0 = bm_cpu_now_ns();
        if (plan == PLAN_CPU) {
            st = bm_cpu_dg_acoustic_step_f32(fptr_wat(a.q), fptr_at(a.mat),
                                             fptr_at(a.g), p, info);
            solo_end(ctx, eff, SV_AC, key, PLAN_CPU, t0, st);
            return st;
        }
        dg_gpu_cache *c = lazy_cache_get(ctx);
        dg_launch L;
        st = ac_shape(c, p->mesh.p, &L);
        if (st != BM_OK) return st;
        const int stats = info != NULL;
        const uint32_t ng = div_up(ne, L.E);
        dg_need need;
        need_ac_steps(c, &need, p, stats);
        double gt_s[2] = {0.0, 0.0};
        double *const gt = gt_s;
        __block uint32_t steps = 0u;
        double gpu_ns = 0.0;
        st = dg_gpu_only(
            ctx, &need,
            ^bm_status(id<MTLCommandBuffer> cb, BmDgScratch *sc, uint32_t sp) {
                (void)sp;
                return ac_step_core(ctx, cb, sc, &a, p, stats,
                                    sc->_sh[SH_STAT], 0u, 1);
            },
            info != NULL,
            ^bm_status(uint32_t sp, BmDgScratch *sc, const uint32_t *raw) {
                (void)sp;
                if (stats) {
                    const float *pp = (const float *)sc->_sh[SH_PART].contents;
                    double e[1];
                    xa_sum(pp, ng, 1u, e);
                    gt[0] = 0.5 * e[0];
                    xa_sum(pp + (size_t)ng * 3u, ng, 1u, e);
                    gt[1] = 0.5 * e[0];
                }
                steps = raw[3];
                return flags_status(raw[6], raw[7]);
            },
            &gpu_ns);
        if (info != NULL && st != BM_ERR_METAL && st != BM_ERR_GPU &&
            st != BM_ERR_MEMORY) {
            info_split(info, ne, 0u, gpu_ns);
            info->iterations = steps;
            info->totals[0] = gt[0];
            info->totals[1] = gt[1];
            if (st == BM_OK) st = info_finite_status(info);
        }
        solo_end(ctx, eff, SV_AC, key, PLAN_GPU, t0, st);
        return st;
    }
}

static bm_status eu_sizes(const bm_dg_euler_params *p, int rhs_call)
{
    bm_dg_euler_params q = *p;
    if (rhs_call) {
        q.dt = 1.0e-30f;
        q.n_steps = 1u;
    }
    bm_status st = bm_dg_euler_params_check(&q);
    if (st != BM_OK) return st;
    if ((uint64_t)elems_of(&p->mesh) * BM_DG_GEOM_ROWS * nodes_of(p->mesh.p) >
        BM_DG_MAX_ENTRIES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static eu_args eu_refs(void *u, size_t uo, void *g, size_t go, void *rhs,
                       size_t ro, const bm_dg_euler_params *p)
{
    const size_t ne = elems_of(&p->mesh), nn = nodes_of(p->mesh.p);
    const size_t ub = ne * 5u * nn * 4u;
    eu_args a = {mr(bb(u), uo, ub),
                 mr(bb(g), go, ne * BM_DG_GEOM_ROWS * nn * 4u),
                 mr(bb(rhs), ro, ub)};
    return a;
}

static void eu_totals_gpu(const float *pp, uint32_t ng, double *t)
{
    xa_sum(pp, ng, 5u, t);
}

bm_status bm_gpu_dg_euler_rhs_f32(bm_gpu_dg *ctx, void *u_buf, void *geom_buf,
                                  void *rhs_buf,
                                  const bm_dg_euler_params *p,
                                  bm_dg_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = p == NULL ? BM_ERR_ARG : eu_sizes(p, 1);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const eu_args a = eu_refs(u_buf, 0u, geom_buf, 0u, rhs_buf, 0u, p);
        st = eu_validate(&a, 1, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        const uint32_t ne = (uint32_t)elems_of(&p->mesh);
        const size_t nn = nodes_of(p->mesh.p);
        bm_dg_mode eff;
        const mref refs[3] = {a.u, a.g, a.rhs};
        st = pick_mode(ctx, refs, 3, (uint64_t)ne * nn, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_DG_CPU) {
            return bm_cpu_dg_euler_rhs_f32(fptr_at(a.u), fptr_at(a.g),
                                           fptr_wat(a.rhs), p, info);
        }
        dg_gpu_cache *c = lazy_cache_get(ctx);
        dg_launch L;
        st = eu_shape(c, p->mesh.p, &L);
        if (st != BM_OK) return st;
        const int stats = info != NULL;
        const dg_run r = {OP_EU,
                          shape_key(p->mesh.nex, p->mesh.ney, p->mesh.nez,
                                    p->mesh.p,
                                    (uint32_t)p->flux | ((uint32_t)p->split << 4) |
                                        (p->av_max > 0.0f ? 256u : 0u),
                                    (uint32_t)p->bc[0] |
                                        ((uint32_t)p->bc[1] << 4) |
                                        ((uint32_t)p->bc[2] << 8)),
                          ne, 0.75, eff, info != NULL};
        const uint64_t align = line_step((uint64_t)5u * nn * 4u);
        uint32_t cf_s[3] = {0u, 0u, 0u};
        uint32_t *const cf = cf_s;
        double ct_s[8] = {0.0, 0.0, 0.0, 0.0, 0.0, INFINITY, INFINITY, 0.0};
        double *const ct = ct_s;
        double gt_s[8] = {0.0, 0.0, 0.0, 0.0, 0.0, INFINITY, INFINITY, 0.0};
        double *const gt = gt_s;
        __block uint32_t gev = 0u;
        uint32_t split = ne;
        double gpu_ns = 0.0;
        st = dg_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(ne, align, fr);
            },
            ^bm_status(uint32_t sp, dg_need *need) {
                need_base(need);
                if (stats) need->sh[SH_PART] = (size_t)div_up(sp, L.E) * 60u + 16u;
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmDgScratch *sc, uint32_t sp) {
                return eu_rhs_core(ctx, cb, sc, sp, &a, p, stats,
                                   sc->_sh[SH_STAT], 0u, 1);
            },
            ^(uint32_t sp) {
                bm_dg_cpu_range(3, p, fptr_at(a.u), fptr_at(a.g), NULL,
                                fptr_wat(a.rhs), NULL, sp, ne, p->threads, cf,
                                ct);
            },
            ^bm_status(uint32_t sp, BmDgScratch *sc, const uint32_t *raw) {
                if (sp > 0u) {
                    if (stats && sc != nil) {
                        eu_totals_gpu((const float *)sc->_sh[SH_PART].contents,
                                      div_up(sp, L.E), gt);
                        gt[5] = (double)bits_f32(raw[10]);
                        gt[6] = (double)bits_f32(raw[11]);
                    }
                    gt[7] = max_bits(sp, raw, 8);
                    gev = raw[5];
                }
                return merged_status(sp, raw, cf);
            },
            &split, &gpu_ns);
        if (info != NULL && st != BM_ERR_METAL && st != BM_ERR_GPU &&
            st != BM_ERR_MEMORY) {
            info_split(info, split, ne - split, gpu_ns);
            info->events = gev + cf[2];
            for (int k = 0; k < 5; k++) info->totals[k] = gt[k] + ct[k];
            info->totals[5] = gt[5] < ct[5] ? gt[5] : ct[5];
            info->totals[6] = gt[6] < ct[6] ? gt[6] : ct[6];
            info->totals[7] = gt[7] > ct[7] ? gt[7] : ct[7];
            if (st == BM_OK) st = info_finite_status(info);
        }
        return st;
    }
}

bm_status bm_gpu_dg_euler_step_f32(bm_gpu_dg *ctx, void *u_buf, void *geom_buf,
                                   const bm_dg_euler_params *p,
                                   bm_dg_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = p == NULL ? BM_ERR_ARG : eu_sizes(p, 0);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const eu_args a = eu_refs(u_buf, 0u, geom_buf, 0u, NULL, 0u, p);
        st = eu_validate(&a, 0, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        const uint32_t ne = (uint32_t)elems_of(&p->mesh);
        bm_dg_mode eff;
        const mref refs[2] = {a.u, a.g};
        st = pick_mode(ctx, refs, 2, (uint64_t)ne * nodes_of(p->mesh.p), &eff);
        if (st != BM_OK) return st;
        const uint64_t key =
            shape_key(p->mesh.nex, p->mesh.ney, p->mesh.nez, p->mesh.p,
                      (uint32_t)p->flux | ((uint32_t)p->split << 4) |
                          (p->av_max > 0.0f ? 256u : 0u) | (p->n_steps << 12),
                      (uint32_t)p->bc[0] |
                          ((uint32_t)p->bc[1] << 4) |
                          ((uint32_t)p->bc[2] << 8));
        const int plan = solo_begin(ctx, eff, SV_EU, key);
        const uint64_t t0 = bm_cpu_now_ns();
        if (plan == PLAN_CPU) {
            st = bm_cpu_dg_euler_step_f32(fptr_wat(a.u), fptr_at(a.g), p,
                                          info);
            solo_end(ctx, eff, SV_EU, key, PLAN_CPU, t0, st);
            return st;
        }
        dg_gpu_cache *c = lazy_cache_get(ctx);
        dg_launch L;
        st = eu_shape(c, p->mesh.p, &L);
        if (st != BM_OK) return st;
        const int stats = info != NULL;
        const uint32_t ng = div_up(ne, L.E);
        dg_need need;
        need_eu_steps(c, &need, p, stats);
        double gt_s[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double *const gt = gt_s;
        __block uint32_t steps = 0u, gev = 0u;
        double gpu_ns = 0.0;
        st = dg_gpu_only(
            ctx, &need,
            ^bm_status(id<MTLCommandBuffer> cb, BmDgScratch *sc, uint32_t sp) {
                (void)sp;
                return eu_step_core(ctx, cb, sc, &a, p, stats,
                                    sc->_sh[SH_STAT], 0u, 1);
            },
            info != NULL,
            ^bm_status(uint32_t sp, BmDgScratch *sc, const uint32_t *raw) {
                (void)sp;
                if (stats) {
                    eu_totals_gpu((const float *)sc->_sh[SH_PART].contents, ng,
                                  gt);
                    gt[5] = (double)bits_f32(raw[10]);
                    gt[6] = (double)bits_f32(raw[11]);
                }
                gt[7] = (double)bits_f32(raw[8]);
                steps = raw[3];
                gev = raw[5];
                return flags_status(raw[6], raw[7]);
            },
            &gpu_ns);
        if (info != NULL && st != BM_ERR_METAL && st != BM_ERR_GPU &&
            st != BM_ERR_MEMORY) {
            info_split(info, ne, 0u, gpu_ns);
            info->iterations = steps;
            info->events = gev;
            for (int k = 0; k < 8; k++) info->totals[k] = gt[k];
            if (st == BM_OK) st = info_finite_status(info);
        }
        solo_end(ctx, eff, SV_EU, key, PLAN_GPU, t0, st);
        return st;
    }
}

static sipg_args sipg_refs(void *kap, size_t ko, void *f, size_t fo, void *u,
                           size_t uo, const bm_dg_sipg_params *p)
{
    const size_t ne = elems_of(&p->mesh), nv = ne * nodes_of(p->mesh.p);
    sipg_args a = {mr(bb(kap), ko, ne * 4u), mr(bb(f), fo, nv * 4u),
                   mr(bb(u), uo, nv * 4u)};
    return a;
}

bm_status bm_gpu_dg_sipg_solve_f32(bm_gpu_dg *ctx, void *kappa_buf,
                                   void *f_buf, void *u_buf,
                                   const bm_dg_sipg_params *p,
                                   bm_dg_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_dg_sipg_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const sipg_args a = sipg_refs(kappa_buf, 0u, f_buf, 0u, u_buf, 0u, p);
        st = sipg_validate(&a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        const uint32_t ne = (uint32_t)elems_of(&p->mesh);
        const uint32_t nv = ne * (uint32_t)nodes_of(p->mesh.p);
        bm_dg_mode eff;
        const mref refs[3] = {a.kap, a.f, a.u};
        st = pick_mode(ctx, refs, 3, nv, &eff);
        if (st != BM_OK) return st;
        const uint64_t key =
            shape_key(p->mesh.nex, p->mesh.ney, p->mesh.nez, p->mesh.p,
                      p->max_iters,
                      (uint32_t)p->bc[0] |
                          ((uint32_t)p->bc[1] << 4) |
                          ((uint32_t)p->bc[2] << 8) |
                          ((p->tol == 0.0f ? 0u : 1u) << 12));
        const int plan = solo_begin(ctx, eff, SV_SIPG, key);
        const uint64_t t0 = bm_cpu_now_ns();
        if (plan == PLAN_CPU) {
            st = bm_cpu_dg_sipg_solve_f32(fptr_at(a.kap), fptr_at(a.f),
                                          fptr_wat(a.u), p, info);
            solo_end(ctx, eff, SV_SIPG, key, PLAN_CPU, t0, st);
            return st;
        }
        dg_gpu_cache *c = lazy_cache_get(ctx);
        dg_launch L;
        st = sipg_shape(c, p->mesh.p, &L);
        if (st != BM_OK) return st;
        const int stats = info != NULL;
        dg_need need;
        need_sipg(c, &need, p, stats);
        const uint32_t ntv = div_up(nv, DG_NODE_TG);
        double gt_s[3] = {0.0, 0.0, 0.0};
        double *const gt = gt_s;
        uint32_t sw_s[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        uint32_t *const sw = sw_s;
        double gpu_ns = 0.0;
        st = dg_gpu_only(
            ctx, &need,
            ^bm_status(id<MTLCommandBuffer> cb, BmDgScratch *sc, uint32_t sp) {
                (void)sp;
                return sipg_core(ctx, cb, sc, &a, p, stats, sc->_sh[SH_STAT],
                                 0u, 1);
            },
            info != NULL,
            ^bm_status(uint32_t sp, BmDgScratch *sc, const uint32_t *raw) {
                (void)sp;
                const float *x = (const float *)sc->_sh[SH_AUX].contents;
                gt[0] = ldexp((double)x[0], (int)x[1]);
                gt[1] = ldexp((double)x[2], (int)x[3]);
                if (stats) {
                    double e[1];
                    xa_sum((const float *)sc->_sh[SH_PART].contents, ntv, 1u, e);
                    gt[2] = e[0];
                }
                memcpy(sw, raw, 6u * sizeof(uint32_t));
                return flags_status(raw[6], raw[7]);
            },
            &gpu_ns);
        if (info != NULL && st != BM_ERR_METAL && st != BM_ERR_GPU &&
            st != BM_ERR_MEMORY) {
            info_split(info, ne, 0u, gpu_ns);
            info->iterations = sw[3];
            info->events = sw[5];
            info->residual = bits_f32(sw[4]);
            for (int k = 0; k < 3; k++) info->totals[k] = gt[k];
            if (st == BM_OK) st = info_finite_status(info);
        }
        solo_end(ctx, eff, SV_SIPG, key, PLAN_GPU, t0, st);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Encode API: validate, take a pool slot, size its scratch, encode, then
// signal the slot's event so the pool reuses it only after the GPU is done.
// ---------------------------------------------------------------------------

typedef bm_status (^dg_slot_enc_fn)(BmDgScratch *sc);

static bm_status encode_with_slot(bm_gpu_dg *ctx, id<MTLCommandBuffer> cb,
                                  const dg_need *need,
                                  NS_NOESCAPE dg_slot_enc_fn fn)
{
    BmDgScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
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

bm_status bm_gpu_dg_volume_rhs_f32_encode(
    bm_gpu_dg *ctx, void *cb_ptr, uint32_t n_elem, void *u_buf, size_t u_off,
    void *geom_buf, size_t geom_off, void *r_buf, size_t r_off,
    void *summary_buf, size_t summary_off, const bm_dg_volume_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_dg_volume_params_check(p);
    if (st != BM_OK) return st;
    if (n_elem > BM_DG_MAX_ELEMS) return BM_ERR_RANGE;
    const size_t nn = nodes_of(p->p);
    if ((uint64_t)n_elem * p->n_comp * nn > BM_DG_MAX_ENTRIES ||
        (uint64_t)n_elem * BM_DG_GEOM_ROWS * nn > BM_DG_MAX_ENTRIES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t fb = (size_t)n_elem * p->n_comp * nn * 4u;
        const vol_args a = {mr(bb(u_buf), u_off, fb),
                            mr(bb(geom_buf), geom_off,
                               (size_t)n_elem * BM_DG_GEOM_ROWS * nn * 4u),
                            mr(bb(r_buf), r_off, fb)};
        const mref sum = mr(bb(summary_buf), summary_off, DG_SUM_BYTES);
        st = vol_validate(n_elem, &a, sum);
        if (st != BM_OK) return st;
        dg_launch L;
        st = vol_shape(lazy_cache_get(ctx), p->p, &L);
        if (st != BM_OK) return st;
        dg_need need;
        need_base(&need);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmDgScratch *sc) {
            return vol_core(ctx, cb, sc, n_elem, &a, p, 0, sum.b, sum.off, 0);
        });
    }
}

bm_status bm_gpu_dg_modal_filter_f32_encode(
    bm_gpu_dg *ctx, void *cb_ptr, uint32_t n_elem, void *u_buf, size_t u_off,
    void *out_buf, size_t out_off, void *sensor_buf, size_t sensor_off,
    void *summary_buf, size_t summary_off, const bm_dg_filter_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_dg_filter_params_check(p);
    if (st != BM_OK) return st;
    if (n_elem > BM_DG_MAX_ELEMS) return BM_ERR_RANGE;
    const size_t nn = nodes_of(p->p);
    if ((uint64_t)n_elem * p->n_comp * nn > BM_DG_MAX_ENTRIES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t fb = (size_t)n_elem * p->n_comp * nn * 4u;
        const filt_args a = {mr(bb(u_buf), u_off, fb),
                             mr(bb(out_buf), out_off, fb),
                             mr(bb(sensor_buf), sensor_off,
                                (size_t)n_elem * 4u)};
        const mref sum = mr(bb(summary_buf), summary_off, DG_SUM_BYTES);
        st = filt_validate(n_elem, &a, sum);
        if (st != BM_OK) return st;
        dg_launch L;
        st = filt_shape(lazy_cache_get(ctx), p->p, &L);
        if (st != BM_OK) return st;
        dg_need need;
        need_base(&need);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmDgScratch *sc) {
            return filt_core(ctx, cb, sc, n_elem, &a, p, 0, sum.b, sum.off, 0);
        });
    }
}

bm_status bm_gpu_dg_acoustic_rhs_f32_encode(
    bm_gpu_dg *ctx, void *cb_ptr, void *q_buf, size_t q_off, void *mat_buf,
    size_t mat_off, void *geom_buf, size_t geom_off, void *rhs_buf,
    size_t rhs_off, void *summary_buf, size_t summary_off,
    const bm_dg_acoustic_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = p == NULL ? BM_ERR_ARG : ac_sizes(p, 1);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const ac_args a = ac_refs(q_buf, q_off, mat_buf, mat_off, geom_buf,
                                  geom_off, rhs_buf, rhs_off, p);
        const mref sum = mr(bb(summary_buf), summary_off, DG_SUM_BYTES);
        st = ac_validate(&a, 1, sum);
        if (st != BM_OK) return st;
        dg_launch L;
        st = ac_shape(lazy_cache_get(ctx), p->mesh.p, &L);
        if (st != BM_OK) return st;
        const uint32_t ne = (uint32_t)elems_of(&p->mesh);
        dg_need need;
        need_base(&need);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmDgScratch *sc) {
            return ac_rhs_core(ctx, cb, sc, ne, &a, p, 0, sum.b, sum.off, 0);
        });
    }
}

bm_status bm_gpu_dg_acoustic_step_f32_encode(
    bm_gpu_dg *ctx, void *cb_ptr, void *q_buf, size_t q_off, void *mat_buf,
    size_t mat_off, void *geom_buf, size_t geom_off, void *summary_buf,
    size_t summary_off, const bm_dg_acoustic_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = p == NULL ? BM_ERR_ARG : ac_sizes(p, 0);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const ac_args a = ac_refs(q_buf, q_off, mat_buf, mat_off, geom_buf,
                                  geom_off, NULL, 0u, p);
        const mref sum = mr(bb(summary_buf), summary_off, DG_SUM_BYTES);
        st = ac_validate(&a, 0, sum);
        if (st != BM_OK) return st;
        dg_launch L;
        st = ac_shape(lazy_cache_get(ctx), p->mesh.p, &L);
        if (st != BM_OK) return st;
        dg_need need;
        need_ac_steps(lazy_cache_get(ctx), &need, p, 0);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmDgScratch *sc) {
            return ac_step_core(ctx, cb, sc, &a, p, 0, sum.b, sum.off, 0);
        });
    }
}

bm_status bm_gpu_dg_euler_rhs_f32_encode(
    bm_gpu_dg *ctx, void *cb_ptr, void *u_buf, size_t u_off, void *geom_buf,
    size_t geom_off, void *rhs_buf, size_t rhs_off, void *summary_buf,
    size_t summary_off, const bm_dg_euler_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = p == NULL ? BM_ERR_ARG : eu_sizes(p, 1);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const eu_args a = eu_refs(u_buf, u_off, geom_buf, geom_off, rhs_buf,
                                  rhs_off, p);
        const mref sum = mr(bb(summary_buf), summary_off, DG_SUM_BYTES);
        st = eu_validate(&a, 1, sum);
        if (st != BM_OK) return st;
        dg_launch L;
        st = eu_shape(lazy_cache_get(ctx), p->mesh.p, &L);
        if (st != BM_OK) return st;
        const uint32_t ne = (uint32_t)elems_of(&p->mesh);
        dg_need need;
        need_base(&need);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmDgScratch *sc) {
            return eu_rhs_core(ctx, cb, sc, ne, &a, p, 0, sum.b, sum.off, 0);
        });
    }
}

bm_status bm_gpu_dg_euler_step_f32_encode(
    bm_gpu_dg *ctx, void *cb_ptr, void *u_buf, size_t u_off, void *geom_buf,
    size_t geom_off, void *summary_buf, size_t summary_off,
    const bm_dg_euler_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = p == NULL ? BM_ERR_ARG : eu_sizes(p, 0);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const eu_args a = eu_refs(u_buf, u_off, geom_buf, geom_off, NULL, 0u,
                                  p);
        const mref sum = mr(bb(summary_buf), summary_off, DG_SUM_BYTES);
        st = eu_validate(&a, 0, sum);
        if (st != BM_OK) return st;
        dg_launch L;
        st = eu_shape(lazy_cache_get(ctx), p->mesh.p, &L);
        if (st != BM_OK) return st;
        dg_need need;
        need_eu_steps(lazy_cache_get(ctx), &need, p, 0);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmDgScratch *sc) {
            return eu_step_core(ctx, cb, sc, &a, p, 0, sum.b, sum.off, 0);
        });
    }
}

bm_status bm_gpu_dg_sipg_solve_f32_encode(
    bm_gpu_dg *ctx, void *cb_ptr, void *kappa_buf, size_t kappa_off,
    void *f_buf, size_t f_off, void *u_buf, size_t u_off, void *summary_buf,
    size_t summary_off, const bm_dg_sipg_params *p)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_dg_sipg_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const sipg_args a = sipg_refs(kappa_buf, kappa_off, f_buf, f_off,
                                      u_buf, u_off, p);
        const mref sum = mr(bb(summary_buf), summary_off, DG_SUM_BYTES);
        st = sipg_validate(&a, sum);
        if (st != BM_OK) return st;
        dg_launch L;
        st = sipg_shape(lazy_cache_get(ctx), p->mesh.p, &L);
        if (st != BM_OK) return st;
        dg_need need;
        need_sipg(lazy_cache_get(ctx), &need, p, 0);
        return encode_with_slot(ctx, cb, &need, ^bm_status(BmDgScratch *sc) {
            return sipg_core(ctx, cb, sc, &a, p, 0, sum.b, sum.off, 0);
        });
    }
}
