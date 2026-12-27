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

#include <baremetal/chem.h>
#include <baremetal/timing.h>

// Hidden helpers & CPU range-slice workers from src/cpu_chem.c.
__attribute__((visibility("hidden"))) const float *bm_chem_boys_table_ptr(void);

__attribute__((visibility("hidden"))) bm_status bm_cpu_chem_validate_inputs(
    const bm_chem_basis_desc *b, const float *atom_xyzq, int check_atom_pairs,
    const float *shell_geom, const uint32_t *shell_meta, const float *prim_data,
    const float *density);

__attribute__((visibility("hidden"))) bm_status bm_cpu_chem_one_electron_range(
    const float *atom_xyzq, const float *shell_geom, const uint32_t *shell_meta,
    const float *prim_data, float *s_out, float *t_out, float *v_out,
    const bm_chem_one_electron_params *params, uint32_t row_start,
    uint32_t row_end, int mirror_lower);

__attribute__((visibility("hidden"))) bm_status bm_cpu_chem_eri_range(
    const float *shell_geom, const uint32_t *shell_meta, const float *prim_data,
    const uint32_t *quartets, float *eri_out, const bm_chem_eri_params *params,
    uint32_t q_start, uint32_t q_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_chem_fock_build_range(
    const float *shell_geom, const uint32_t *shell_meta, const float *prim_data,
    const float *density, float *j_out, float *k_out,
    const bm_chem_fock_params *params, uint32_t row_start, uint32_t row_end,
    int mirror_lower);

__attribute__((visibility("hidden"))) bm_status bm_cpu_chem_dft_xc_range(
    const float *shell_geom, const uint32_t *shell_meta, const float *prim_data,
    const float *grid_xyzw, const float *density, float *vxc_out,
    double *exc_out, double *ne_out, const bm_chem_dft_xc_params *params,
    uint32_t g_start, uint32_t g_end);

#define CHEM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define CHEM_HETERO_CAL_CALLS 4u
#define CHEM_HETERO_RATE_WEIGHT 0.5
#define CHEM_HETERO_SNAP_RATIO 1.15
#define CHEM_HETERO_OH_CAP_NS 80000ull
#define CHEM_HETERO_HYSTERESIS 0.02
#define CHEM_HETERO_MIN_FRAC 0.08
#define CHEM_HETERO_MAX_FRAC 0.96
#define CHEM_AUTO_GPU_MIN_WORK 4096ull
#define CHEM_BOYS_TABLE_FLOATS (145u * 14u)
#define CHEM_DEFAULT_E_TOL 1.0e-6f
#define CHEM_DEFAULT_COMM_TOL 1.0e-5f
#define CHEM_DEFAULT_SCHWARZ_TOL 1.0e-10f
#define CHEM_DEFAULT_DIIS_MAX 8u
#define CHEM_DEFAULT_RHO_TOL 1.0e-12f

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_chem_mode m)
{
    return m >= BM_CHEM_AUTO && m <= BM_CHEM_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static bm_status check_m_x_n_overlaps(id<MTLBuffer> __strong *outs,
                                      const size_t *o_offs,
                                      const size_t *o_lens, int n_outs,
                                      id<MTLBuffer> __strong *ins,
                                      const size_t *i_offs,
                                      const size_t *i_lens, int n_ins)
{
    for (int i = 0; i < n_outs; i++) {
        if (outs[i] == nil || o_lens[i] == 0u) continue;
        for (int j = i + 1; j < n_outs; j++) {
            if (outs[j] == nil || o_lens[j] == 0u) continue;
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], outs[j], o_offs[j],
                             o_lens[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < n_ins; k++) {
            if (ins[k] == nil || i_lens[k] == 0u) continue;
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], ins[k], i_offs[k],
                             i_lens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

static inline int check_tg_fit(id<MTLComputePipelineState> pso, uint32_t tg)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= tg;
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

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t g = gcd_u64(stride_bytes & 127ull, 128ull);
    return g > 0ull ? (128ull / g) : 128ull;
}

static inline uint64_t mix64(uint64_t h, uint64_t v)
{
    h ^= v * 0x9E3779B97F4A7C15ull;
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}

static inline uint64_t shape_key_chem(const uint64_t *vals, int count)
{
    uint64_t h = 0xD6E8FEB86659FD93ull;
    for (int i = 0; i < count; i++) h = mix64(h, vals[i]);
    return h == 0ull ? 1ull : h;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline uint64_t f64_to_u64_nearest(double v)
{
    if (!isfinite(v) || v <= 0.0) return 0ull;
    return (uint64_t)(v + 0.5);
}

static inline uint32_t mul_overflow_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1u;
    *out = a * b;
    return 0u;
}

// ---------------------------------------------------------------------------
// Host / MSL Layout-Matched Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_chem_val_p {
    uint32_t n_atoms;
    uint32_t n_shells;
    uint32_t n_bf;
    uint32_t n_prims;
    uint32_t check_atoms;
    uint32_t check_atom_pairs;
    uint32_t pad0;
    uint32_t pad1;
} gpu_chem_val_p;

typedef struct gpu_chem_chk_f32_p {
    uint32_t n_items;
    uint32_t stride;
    uint32_t check_nonneg_w;
    uint32_t pad0;
} gpu_chem_chk_f32_p;

typedef struct gpu_chem_1e_p {
    uint32_t n_atoms;
    uint32_t n_shells;
    uint32_t n_bf;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t mirror_lower;
    uint32_t pad0;
    uint32_t pad1;
} gpu_chem_1e_p;

typedef struct gpu_chem_eri_p {
    uint32_t n_bf;
    uint32_t q_start;
    uint32_t q_count;
    uint32_t use_schwarz;
    float schwarz_tol;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_chem_eri_p;

typedef struct gpu_chem_fock_p {
    uint32_t n_bf;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t mirror_lower;
    uint32_t do_j;
    uint32_t do_k;
    float schwarz_tol;
    uint32_t pad0;
} gpu_chem_fock_p;

typedef struct gpu_chem_gemm_p {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t trans_a;
    uint32_t accum;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_chem_gemm_p;

typedef struct gpu_chem_scf_p {
    uint32_t n_bf;
    uint32_t n_occ;
    uint32_t max_iter;
    uint32_t diis_cap;
    uint32_t fixed_iters;
    uint32_t iter_idx;
    uint32_t write_fock;
    uint32_t write_coeff;
    uint32_t write_energies;
    uint32_t n_up_pairs;
    uint32_t mat_tgs;
    uint32_t gemm_gx;
    uint32_t gemm_gy;
    float energy_tol;
    float comm_tol;
    float schwarz_tol;
} gpu_chem_scf_p;

typedef struct gpu_chem_dft_p {
    uint32_t n_shells;
    uint32_t n_bf;
    uint32_t g_base;
    uint32_t b_cnt;
    uint32_t is_pbe;
    uint32_t write_exc;
    float rho_tol;
    uint32_t pad0;
} gpu_chem_dft_p;

typedef struct gpu_chem_sum_p {
    uint32_t count;
    uint32_t mode; // 0: generic, 1: scf, 2: dft
    uint32_t pad0;
    uint32_t pad1;
} gpu_chem_sum_p;

// ---------------------------------------------------------------------------
// Metal Shading Language Source (Part 1: Common, Boys, 1e, ERI, Schwarz)
// ---------------------------------------------------------------------------

static NSString *chem_metal_source_part1(void)
{
    return @
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant float CHEM_PI_F = 3.14159265358979323846f;\n"
        "constant float CHEM_TWO_PI_5_2_F = 34.98683665524972569331f;\n"
        "constant float CHEM_INV_SQRT3_F = 0.57735026918962576451f;\n"
        "constant float CHEM_BOYS_T_ASYM_F = 36.0f;\n"
        "constant uint CHEM_BOYS_GRID_N = 145u;\n"
        "constant uint CHEM_BOYS_COLS = 14u;\n"
        "constant float CHEM_OV_MIN_EIG_F = 1.0e-7f;\n"
        "\n"
        "constant uchar k_clx[3][6] = {\n"
        "    {0, 0, 0, 0, 0, 0},\n"
        "    {1, 0, 0, 0, 0, 0},\n"
        "    {2, 1, 1, 0, 0, 0},\n"
        "};\n"
        "constant uchar k_cly[3][6] = {\n"
        "    {0, 0, 0, 0, 0, 0},\n"
        "    {0, 1, 0, 0, 0, 0},\n"
        "    {0, 1, 0, 2, 1, 0},\n"
        "};\n"
        "constant uchar k_clz[3][6] = {\n"
        "    {0, 0, 0, 0, 0, 0},\n"
        "    {0, 0, 1, 0, 0, 0},\n"
        "    {0, 0, 1, 0, 1, 2},\n"
        "};\n"
        "constant float k_cnorm[3][6] = {\n"
        "    {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},\n"
        "    {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},\n"
        "    {0.57735026918962576451f, 1.0f, 1.0f, 0.57735026918962576451f, 1.0f, 0.57735026918962576451f},\n"
        "};\n"
        "constant float k_asym_hi[9] = {\n"
        "    0.886226952f, 0.443113476f, 0.664670169f, 1.66167545f,\n"
        "    5.81586409f, 26.1713886f, 143.942642f, 935.627136f, 7017.20361f\n"
        "};\n"
        "constant float k_asym_lo[9] = {\n"
        "    -2.6626323e-8f, -1.3313161e-8f, 3.0052329e-8f, -2.5172295e-8f,\n"
        "    -8.8103032e-8f, -3.9646364e-7f, -4.0885721e-6f, 3.7495735e-5f, -5.0604681e-5f\n"
        "};\n"
        "\n"
        "static inline uint chem_ncart(uint L) {\n"
        "    return (L == 0u) ? 1u : ((L == 1u) ? 3u : ((L == 2u) ? 6u : 0u));\n"
        "}\n"
        "\n"
        "// 48-bit Knuth TwoSum double-float helpers\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float bb = s - a;\n"
        "    float e = (a - (s - bb)) + (b - bb);\n"
        "    return float2(s, e);\n"
        "}\n"
        "\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    float2 t = df_two_sum(a.y, b.y);\n"
        "    s.y += t.x;\n"
        "    s = df_two_sum(s.x, s.y);\n"
        "    s.y += t.y;\n"
        "    return df_two_sum(s.x, s.y);\n"
        "}\n"
        "\n"
        "static inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 s = df_two_sum(a.x, b);\n"
        "    s.y += a.y;\n"
        "    return df_two_sum(s.x, s.y);\n"
        "}\n"
        "\n"
        "static inline float2 df_mul(float2 a, float2 b) {\n"
        "    float p = a.x * b.x;\n"
        "    float e = fma(a.x, b.x, -p) + (a.x * b.y + a.y * b.x);\n"
        "    return df_two_sum(p, e);\n"
        "}\n"
        "\n"
        "static inline float2 df_two_prod(float a, float b) {\n"
        "    float p = a * b;\n"
        "    return float2(p, fma(a, b, -p));\n"
        "}\n"
        "\n"
        "static inline float2 df_mul_f(float2 a, float b) {\n"
        "    float p = a.x * b;\n"
        "    float e = fma(a.x, b, -p) + a.y * b;\n"
        "    return df_two_sum(p, e);\n"
        "}\n"
        "\n"
        "static inline float2 df_sub(float2 a, float2 b) {\n"
        "    return df_add(a, float2(-b.x, -b.y));\n"
        "}\n"
        "\n"
        "static inline float2 df_div(float2 a, float2 b) {\n"
        "    float q1 = a.x / b.x;\n"
        "    float2 r = df_sub(a, df_mul_f(b, q1));\n"
        "    float q2 = r.x / b.x;\n"
        "    r = df_sub(r, df_mul_f(b, q2));\n"
        "    float q3 = r.x / b.x;\n"
        "    return df_add_f(df_two_sum(q1, q2), q3);\n"
        "}\n"
        "\n"
        "static inline float2 df_sqrt(float2 a) {\n"
        "    if (a.x <= 0.0f) return float2(0.0f, 0.0f);\n"
        "    float s0 = sqrt(a.x);\n"
        "    float2 diff = df_sub(a, df_two_prod(s0, s0));\n"
        "    return df_two_sum(s0, (diff.x + diff.y) / (2.0f * s0));\n"
        "}\n"
        "\n"
        "static inline float2 df_hypot(float2 a, float2 b) {\n"
        "    float aa = fabs(a.x), bb = fabs(b.x);\n"
        "    if (aa == 0.0f && bb == 0.0f) return float2(0.0f, 0.0f);\n"
        "    float2 hi = (aa >= bb) ? a : b;\n"
        "    float2 lo = (aa >= bb) ? b : a;\n"
        "    if (hi.x < 0.0f) hi = float2(-hi.x, -hi.y);\n"
        "    if (lo.x < 0.0f) lo = float2(-lo.x, -lo.y);\n"
        "    float2 r = df_div(lo, hi);\n"
        "    return df_mul(hi, df_sqrt(df_add_f(df_mul(r, r), 1.0f)));\n"
        "}\n"
        "\n"
        "static inline float2 df_from_u32(uint v) {\n"
        "    return df_two_sum(float(v & 0xffff0000u), float(v & 0x0000ffffu));\n"
        "}\n"
        "\n"
        "static inline float2 simd_df_sum(float2 v) {\n"
        "    for (ushort off = 16; off > 0; off >>= 1) {\n"
        "        float2 o = float2(simd_shuffle_down(v.x, off),\n"
        "                          simd_shuffle_down(v.y, off));\n"
        "        v = df_add(v, o);\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "\n"
        "static inline void chem_boys_eval(uint m_max, float T,\n"
        "                                  constant float *btab, thread float *out) {\n"
        "    if (T < CHEM_BOYS_T_ASYM_F) {\n"
        "        uint k = uint(4.0f * T + 0.5f);\n"
        "        if (k >= CHEM_BOYS_GRID_N) k = CHEM_BOYS_GRID_N - 1u;\n"
        "        constant float *row = btab + k * CHEM_BOYS_COLS;\n"
        "        float nd = 0.25f * float(k) - T;\n"
        "        float nd2 = nd * 0.5f;\n"
        "        float nd3 = nd * (1.0f / 3.0f);\n"
        "        float nd4 = nd * 0.25f;\n"
        "        float nd5 = nd * 0.2f;\n"
        "        for (uint m = 0u; m <= m_max; m++) {\n"
        "            float s = fma(nd5, row[m + 5u], row[m + 4u]);\n"
        "            s = fma(nd4, s, row[m + 3u]);\n"
        "            s = fma(nd3, s, row[m + 2u]);\n"
        "            s = fma(nd2, s, row[m + 1u]);\n"
        "            out[m] = fma(nd, s, row[m]);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (T > 1.0e30f) {\n"
        "        out[0] = k_asym_hi[0] / sqrt(T);\n"
        "        for (uint m = 1u; m <= m_max; m++) out[m] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    float isq_hi = 1.0f / sqrt(T);\n"
        "    float isq_lo = 0.5f * isq_hi * fma(-(T * isq_hi), isq_hi, 1.0f);\n"
        "    float2 cur = df_two_sum(isq_hi * 1099511627776.0f, isq_lo * 1099511627776.0f);\n"
        "\n"
        "    float it_hi = 1.0f / T;\n"
        "    float it_lo = fma(-T, it_hi, 1.0f) * it_hi;\n"
        "    float2 inv_t = df_two_sum(it_hi, it_lo);\n"
        "\n"
        "    for (uint m = 0u; m <= m_max; m++) {\n"
        "        float2 cm = float2(k_asym_hi[m], k_asym_lo[m]);\n"
        "        float2 v = df_mul(cm, cur);\n"
        "        out[m] = (v.x + v.y) * 9.09494701772928237915e-13f;\n"
        "        if (m < m_max) cur = df_mul(cur, inv_t);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Zero-array register-only Boys F_0..F_2 (m_max <= 2) for s/p 1e kernel.\n"
        "static inline void chem_boys_eval_le2(uint m_max, float T,\n"
        "                                      constant float *btab,\n"
        "                                      thread float &f0, thread float &f1,\n"
        "                                      thread float &f2) {\n"
        "    f0 = 0.0f; f1 = 0.0f; f2 = 0.0f;\n"
        "    if (T < CHEM_BOYS_T_ASYM_F) {\n"
        "        float x = T * 4.0f;\n"
        "        uint row = uint(x + 0.5f);\n"
        "        if (row >= CHEM_BOYS_GRID_N) row = CHEM_BOYS_GRID_N - 1u;\n"
        "        float h = T - 0.25f * float(row);\n"
        "        constant float *r = btab + row * CHEM_BOYS_COLS;\n"
        "        float t0 = r[m_max], t1 = r[m_max + 1u], t2 = r[m_max + 2u];\n"
        "        float t3 = r[m_max + 3u], t4 = r[m_max + 4u], t5 = r[m_max + 5u];\n"
        "        float fm = t5 * (1.0f / 120.0f);\n"
        "        fm = fma(-h, fm, t4 * (1.0f / 24.0f));\n"
        "        fm = fma(-h, fm, t3 * (1.0f / 6.0f));\n"
        "        fm = fma(-h, fm, t2 * 0.5f);\n"
        "        fm = fma(-h, fm, t1);\n"
        "        fm = fma(-h, fm, t0);\n"
        "        if (m_max == 0u) { f0 = fm; return; }\n"
        "        float emt = exp(-T);\n"
        "        float two_t = 2.0f * T;\n"
        "        if (m_max == 1u) {\n"
        "            f1 = fm;\n"
        "            f0 = fma(two_t, f1, emt);\n"
        "            return;\n"
        "        }\n"
        "        f2 = fm;\n"
        "        f1 = fma(two_t, f2, emt) * (1.0f / 3.0f);\n"
        "        f0 = fma(two_t, f1, emt);\n"
        "        return;\n"
        "    }\n"
        "    if (T > 1.0e30f) {\n"
        "        f0 = k_asym_hi[0] / sqrt(T);\n"
        "        return;\n"
        "    }\n"
        "    float isq_hi = rsqrt(T);\n"
        "    float isq_lo = 0.5f * isq_hi * fma(-(T * isq_hi), isq_hi, 1.0f);\n"
        "    float2 cur = df_two_sum(isq_hi * 1099511627776.0f, isq_lo * 1099511627776.0f);\n"
        "    float it_hi = 1.0f / T;\n"
        "    float it_lo = fma(-T, it_hi, 1.0f) * it_hi;\n"
        "    float2 inv_t = df_two_sum(it_hi, it_lo);\n"
        "    const float usc = 9.09494701772928237915e-13f;\n"
        "    float2 v0 = df_mul(float2(k_asym_hi[0], k_asym_lo[0]), cur);\n"
        "    f0 = (v0.x + v0.y) * usc;\n"
        "    if (m_max >= 1u) {\n"
        "        cur = df_mul(cur, inv_t);\n"
        "        float2 v1 = df_mul(float2(k_asym_hi[1], k_asym_lo[1]), cur);\n"
        "        f1 = (v1.x + v1.y) * usc;\n"
        "    }\n"
        "    if (m_max >= 2u) {\n"
        "        cur = df_mul(cur, inv_t);\n"
        "        float2 v2 = df_mul(float2(k_asym_hi[2], k_asym_lo[2]), cur);\n"
        "        f2 = (v2.x + v2.y) * usc;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Zero-array register-only Boys F_0..F_4 (m_max <= 4) for s/p ERI & Fock.\n"
        "static inline void chem_boys_eval_le4(uint m_max, float T,\n"
        "                                      constant float *btab,\n"
        "                                      thread float &f0, thread float &f1,\n"
        "                                      thread float &f2, thread float &f3,\n"
        "                                      thread float &f4) {\n"
        "    f0 = 0.0f; f1 = 0.0f; f2 = 0.0f; f3 = 0.0f; f4 = 0.0f;\n"
        "    if (T < CHEM_BOYS_T_ASYM_F) {\n"
        "        float x = T * 4.0f;\n"
        "        uint row = uint(x + 0.5f);\n"
        "        if (row >= CHEM_BOYS_GRID_N) row = CHEM_BOYS_GRID_N - 1u;\n"
        "        float h = T - 0.25f * float(row);\n"
        "        constant float *r = btab + row * CHEM_BOYS_COLS;\n"
        "        float t0 = r[m_max], t1 = r[m_max + 1u], t2 = r[m_max + 2u];\n"
        "        float t3 = r[m_max + 3u], t4 = r[m_max + 4u], t5 = r[m_max + 5u];\n"
        "        float fm = t5 * (1.0f / 120.0f);\n"
        "        fm = fma(-h, fm, t4 * (1.0f / 24.0f));\n"
        "        fm = fma(-h, fm, t3 * (1.0f / 6.0f));\n"
        "        fm = fma(-h, fm, t2 * 0.5f);\n"
        "        fm = fma(-h, fm, t1);\n"
        "        fm = fma(-h, fm, t0);\n"
        "        if (m_max == 0u) { f0 = fm; return; }\n"
        "        float emt = exp(-T);\n"
        "        float two_t = 2.0f * T;\n"
        "        if (m_max == 4u) {\n"
        "            f4 = fm;\n"
        "            f3 = fma(two_t, f4, emt) * (1.0f / 7.0f);\n"
        "            f2 = fma(two_t, f3, emt) * (1.0f / 5.0f);\n"
        "            f1 = fma(two_t, f2, emt) * (1.0f / 3.0f);\n"
        "            f0 = fma(two_t, f1, emt);\n"
        "        } else if (m_max == 3u) {\n"
        "            f3 = fm;\n"
        "            f2 = fma(two_t, f3, emt) * (1.0f / 5.0f);\n"
        "            f1 = fma(two_t, f2, emt) * (1.0f / 3.0f);\n"
        "            f0 = fma(two_t, f1, emt);\n"
        "        } else if (m_max == 2u) {\n"
        "            f2 = fm;\n"
        "            f1 = fma(two_t, f2, emt) * (1.0f / 3.0f);\n"
        "            f0 = fma(two_t, f1, emt);\n"
        "        } else {\n"
        "            f1 = fm;\n"
        "            f0 = fma(two_t, f1, emt);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (T > 1.0e30f) {\n"
        "        f0 = k_asym_hi[0] / sqrt(T);\n"
        "        return;\n"
        "    }\n"
        "    float isq_hi = rsqrt(T);\n"
        "    float isq_lo = 0.5f * isq_hi * fma(-(T * isq_hi), isq_hi, 1.0f);\n"
        "    float2 cur = df_two_sum(isq_hi * 1099511627776.0f, isq_lo * 1099511627776.0f);\n"
        "    float it_hi = 1.0f / T;\n"
        "    float it_lo = fma(-T, it_hi, 1.0f) * it_hi;\n"
        "    float2 inv_t = df_two_sum(it_hi, it_lo);\n"
        "    const float usc = 9.09494701772928237915e-13f;\n"
        "    float2 v = df_mul(float2(k_asym_hi[0], k_asym_lo[0]), cur);\n"
        "    f0 = (v.x + v.y) * usc;\n"
        "    if (m_max >= 1u) { cur = df_mul(cur, inv_t); v = df_mul(float2(k_asym_hi[1], k_asym_lo[1]), cur); f1 = (v.x + v.y) * usc; }\n"
        "    if (m_max >= 2u) { cur = df_mul(cur, inv_t); v = df_mul(float2(k_asym_hi[2], k_asym_lo[2]), cur); f2 = (v.x + v.y) * usc; }\n"
        "    if (m_max >= 3u) { cur = df_mul(cur, inv_t); v = df_mul(float2(k_asym_hi[3], k_asym_lo[3]), cur); f3 = (v.x + v.y) * usc; }\n"
        "    if (m_max >= 4u) { cur = df_mul(cur, inv_t); v = df_mul(float2(k_asym_hi[4], k_asym_lo[4]), cur); f4 = (v.x + v.y) * usc; }\n"
        "}\n"
        "\n"
        "// Closed-form zero-array scalar Hermite contraction for l_tot <= 4.\n"
        "static inline float eval_eri_le4_gpu(\n"
        "    float r0, float r1, float r2, float r3, float r4, float pqx, float pqy,\n"
        "    float pqz, float wx0, float wx1, float wx2, float wx3, float wx4,\n"
        "    float wy0, float wy1, float wy2, float wy3, float wy4, float wz0,\n"
        "    float wz1, float wz2, float wz3, float wz4) {\n"
        "    float x2 = pqx * pqx;\n"
        "    float ax0 = wx0;\n"
        "    float ax1 = fma(pqx, wx1, wx2);\n"
        "    float ax2 = fma(x2, wx2, fma(3.0f * pqx, wx3, 3.0f * wx4));\n"
        "    float ax3 = fma(x2 * pqx, wx3, 6.0f * x2 * wx4);\n"
        "    float ax4 = (x2 * x2) * wx4;\n"
        "    float b0 = fma(ax0, r0, fma(ax1, r1, fma(ax2, r2, fma(ax3, r3, ax4 * r4))));\n"
        "    float b1 = fma(ax0, r1, fma(ax1, r2, fma(ax2, r3, ax3 * r4)));\n"
        "    float b2 = fma(ax0, r2, fma(ax1, r3, ax2 * r4));\n"
        "    float b3 = fma(ax0, r3, ax1 * r4);\n"
        "    float b4 = ax0 * r4;\n"
        "\n"
        "    float y2 = pqy * pqy;\n"
        "    float ay0 = wy0;\n"
        "    float ay1 = fma(pqy, wy1, wy2);\n"
        "    float ay2 = fma(y2, wy2, fma(3.0f * pqy, wy3, 3.0f * wy4));\n"
        "    float ay3 = fma(y2 * pqy, wy3, 6.0f * y2 * wy4);\n"
        "    float ay4 = (y2 * y2) * wy4;\n"
        "    float c0 = fma(ay0, b0, fma(ay1, b1, fma(ay2, b2, fma(ay3, b3, ay4 * b4))));\n"
        "    float c1 = fma(ay0, b1, fma(ay1, b2, fma(ay2, b3, ay3 * b4)));\n"
        "    float c2 = fma(ay0, b2, fma(ay1, b3, ay2 * b4));\n"
        "    float c3 = fma(ay0, b3, ay1 * b4);\n"
        "    float c4 = ay0 * b4;\n"
        "\n"
        "    float z2 = pqz * pqz;\n"
        "    float az0 = wz0;\n"
        "    float az1 = fma(pqz, wz1, wz2);\n"
        "    float az2 = fma(z2, wz2, fma(3.0f * pqz, wz3, 3.0f * wz4));\n"
        "    float az3 = fma(z2 * pqz, wz3, 6.0f * z2 * wz4);\n"
        "    float az4 = (z2 * z2) * wz4;\n"
        "    return fma(az0, c0, fma(az1, c1, fma(az2, c2, fma(az3, c3, az4 * c4))));\n"
        "}\n"
        "\n"
        "static inline void build_e1d_gpu(uint la, uint lb, float pa, float pb,\n"
        "                                 float p_inv, thread float E[3][3][5]) {\n"
        "    for (uint i = 0u; i <= la; i++) {\n"
        "        for (uint j = 0u; j <= lb; j++) {\n"
        "            for (uint t = 0u; t <= i + j; t++) E[i][j][t] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    E[0][0][0] = 1.0f;\n"
        "    for (uint i = 0u; i < la; i++) {\n"
        "        for (uint t = 0u; t <= i + 1u; t++) {\n"
        "            float v = 0.0f;\n"
        "            if (t > 0u) v += p_inv * E[i][0][t - 1u];\n"
        "            if (t <= i) v += pa * E[i][0][t];\n"
        "            if (t + 1u <= i) v += float(t + 1u) * E[i][0][t + 1u];\n"
        "            E[i + 1u][0][t] = v;\n"
        "        }\n"
        "    }\n"
        "    for (uint j = 0u; j < lb; j++) {\n"
        "        for (uint i = 0u; i <= la; i++) {\n"
        "            for (uint t = 0u; t <= i + j + 1u; t++) {\n"
        "                float v = 0.0f;\n"
        "                if (t > 0u) v += p_inv * E[i][j][t - 1u];\n"
        "                if (t <= i + j) v += pb * E[i][j][t];\n"
        "                if (t + 1u <= i + j) v += float(t + 1u) * E[i][j][t + 1u];\n"
        "                E[i][j + 1u][t] = v;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void build_ov1d_gpu(uint la, uint lb, float pa, float pb,\n"
        "                                  float p_inv, thread float ov[3][5]) {\n"
        "    ov[0][0] = 1.0f;\n"
        "    for (uint i = 0u; i < la; i++) {\n"
        "        float v = pa * ov[i][0];\n"
        "        if (i > 0u) v += float(i) * p_inv * ov[i - 1u][0];\n"
        "        ov[i + 1u][0] = v;\n"
        "    }\n"
        "    uint jmax = lb + 2u;\n"
        "    for (uint j = 0u; j < jmax; j++) {\n"
        "        for (uint i = 0u; i <= la; i++) {\n"
        "            float v = pb * ov[i][j];\n"
        "            if (i > 0u) v += float(i) * p_inv * ov[i - 1u][j];\n"
        "            if (j > 0u) v += float(j) * p_inv * ov[i][j - 1u];\n"
        "            ov[i][j + 1u] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float kinetic_1d_gpu(thread const float ov[3][5], uint i, uint j,\n"
        "                                   float beta) {\n"
        "    float v = beta * float(2u * j + 1u) * ov[i][j] -\n"
        "              2.0f * beta * beta * ov[i][j + 2u];\n"
        "    if (j >= 2u) v -= 0.5f * float(j * (j - 1u)) * ov[i][j - 2u];\n"
        "    return v;\n"
        "}\n"
        "\n"
        "static inline void hermite_axis_contract_gpu(uint t_max, uint m_out, float d,\n"
        "                                             thread const float *W,\n"
        "                                             thread const float *in,\n"
        "                                             thread float *out) {\n"
        "    uint m_tot = m_out + t_max;\n"
        "    float prev[9], cur[9], nxt[9];\n"
        "    for (uint m = 0u; m <= m_tot; m++) cur[m] = in[m];\n"
        "    float w0 = W[0];\n"
        "    for (uint m = 0u; m <= m_out; m++) out[m] = w0 * cur[m];\n"
        "    if (t_max == 0u) return;\n"
        "\n"
        "    float w1 = W[1];\n"
        "    for (uint m = 0u; m <= m_tot - 1u; m++) {\n"
        "        prev[m] = cur[m];\n"
        "        nxt[m] = d * cur[m + 1u];\n"
        "    }\n"
        "    for (uint m = 0u; m <= m_out; m++) out[m] += w1 * nxt[m];\n"
        "    for (uint m = 0u; m <= m_tot - 1u; m++) cur[m] = nxt[m];\n"
        "\n"
        "    for (uint t = 2u; t <= t_max; t++) {\n"
        "        uint m_lim = m_tot - t;\n"
        "        float tm1 = float(t - 1u);\n"
        "        for (uint m = 0u; m <= m_lim; m++) {\n"
        "            nxt[m] = tm1 * prev[m + 1u] + d * cur[m + 1u];\n"
        "        }\n"
        "        float wt = W[t];\n"
        "        for (uint m = 0u; m <= m_out; m++) out[m] += wt * nxt[m];\n"
        "        for (uint m = 0u; m <= m_lim + 1u; m++) prev[m] = cur[m];\n"
        "        for (uint m = 0u; m <= m_lim; m++) cur[m] = nxt[m];\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline uint h3_idx_gpu(uint t, uint u, uint v) {\n"
        "    return (t * 5u + u) * 5u + v;\n"
        "}\n"
        "\n"
        "static inline void accum_hermite_r_nuc_gpu(uint lmax, float gamma, float pcx,\n"
        "                                           float pcy, float pcz, float scale,\n"
        "                                           constant float *btab,\n"
        "                                           thread float2 *R_tot) {\n"
        "    float T = gamma * (pcx * pcx + pcy * pcy + pcz * pcz);\n"
        "    float F[5];\n"
        "    chem_boys_eval(lmax, T, btab, F);\n"
        "    if (lmax == 0u) {\n"
        "        R_tot[0] = df_add_f(R_tot[0], scale * F[0]);\n"
        "        return;\n"
        "    }\n"
        "    float lay_hi[125], lay_lo[125];\n"
        "    float m2g = -2.0f * gamma;\n"
        "    float pw = 1.0f;\n"
        "    float r0[5];\n"
        "    for (uint m = 0u; m <= lmax; m++) {\n"
        "        r0[m] = pw * F[m];\n"
        "        pw *= m2g;\n"
        "    }\n"
        "    lay_hi[0] = r0[lmax];\n"
        "    for (int m = int(lmax) - 1; m >= 0; m--) {\n"
        "        uint lim = lmax - uint(m);\n"
        "        lay_lo[0] = r0[m];\n"
        "        for (uint deg = 1u; deg <= lim; deg++) {\n"
        "            for (uint t = 0u; t <= deg; t++) {\n"
        "                for (uint u = 0u; u <= deg - t; u++) {\n"
        "                    uint v = deg - t - u;\n"
        "                    float val;\n"
        "                    if (t > 0u) {\n"
        "                        val = pcx * lay_hi[h3_idx_gpu(t - 1u, u, v)];\n"
        "                        if (t > 1u) {\n"
        "                            val += float(t - 1u) *\n"
        "                                   lay_hi[h3_idx_gpu(t - 2u, u, v)];\n"
        "                        }\n"
        "                    } else if (u > 0u) {\n"
        "                        val = pcy * lay_hi[h3_idx_gpu(0u, u - 1u, v)];\n"
        "                        if (u > 1u) {\n"
        "                            val += float(u - 1u) *\n"
        "                                   lay_hi[h3_idx_gpu(0u, u - 2u, v)];\n"
        "                        }\n"
        "                    } else {\n"
        "                        val = pcz * lay_hi[h3_idx_gpu(0u, 0u, v - 1u)];\n"
        "                        if (v > 1u) {\n"
        "                            val += float(v - 1u) *\n"
        "                                   lay_hi[h3_idx_gpu(0u, 0u, v - 2u)];\n"
        "                        }\n"
        "                    }\n"
        "                    lay_lo[h3_idx_gpu(t, u, v)] = val;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (m == 0) {\n"
        "            for (uint t = 0u; t <= lmax; t++) {\n"
        "                for (uint u = 0u; u <= lmax - t; u++) {\n"
        "                    for (uint v = 0u; v <= lmax - t - u; v++) {\n"
        "                        uint idx = h3_idx_gpu(t, u, v);\n"
        "                        R_tot[idx] = df_add_f(R_tot[idx], scale * lay_lo[idx]);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint t = 0u; t <= lim; t++) {\n"
        "                for (uint u = 0u; u <= lim - t; u++) {\n"
        "                    for (uint v = 0u; v <= lim - t - u; v++) {\n"
        "                        uint idx = h3_idx_gpu(t, u, v);\n"
        "                        lay_hi[idx] = lay_lo[idx];\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "struct GpuValP {\n"
        "    uint n_atoms, n_shells, n_bf, n_prims;\n"
        "    uint check_atoms, check_atom_pairs, pad0, pad1;\n"
        "};\n"
        "\n"
        "struct GpuChkF32P {\n"
        "    uint n_items, stride, check_nonneg_w, pad0;\n"
        "};\n"
        "\n"
        "struct Gpu1eP {\n"
        "    uint n_atoms, n_shells, n_bf, row_start;\n"
        "    uint row_end, mirror_lower, pad0, pad1;\n"
        "};\n"
        "\n"
        "struct GpuEriP {\n"
        "    uint n_bf, q_start, q_count, use_schwarz;\n"
        "    float schwarz_tol;\n"
        "    uint pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct GpuFockP {\n"
        "    uint n_bf, row_start, row_end, mirror_lower;\n"
        "    uint do_j, do_k;\n"
        "    float schwarz_tol;\n"
        "    uint pad0;\n"
        "};\n"
        "\n"
        "struct GpuGemmP {\n"
        "    uint M, N, K, trans_a;\n"
        "    uint accum, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct GpuScfP {\n"
        "    uint n_bf, n_occ, max_iter, diis_cap;\n"
        "    uint fixed_iters, iter_idx, write_fock, write_coeff;\n"
        "    uint write_energies, n_up_pairs, mat_tgs, gemm_gx;\n"
        "    uint gemm_gy;\n"
        "    float energy_tol, comm_tol, schwarz_tol;\n"
        "};\n"
        "\n"
        "struct GpuDftP {\n"
        "    uint n_shells, n_bf, g_base, b_cnt;\n"
        "    uint is_pbe, write_exc;\n"
        "    float rho_tol;\n"
        "    uint pad0;\n"
        "};\n"
        "\n"
        "struct GpuSumP {\n"
        "    uint count, mode, pad0, pad1;\n"
        "};\n"
        "\n"
        "struct GpuScfState {\n"
        "    float e_nuc_hi;\n"
        "    float e_nuc_lo;\n"
        "    float e_elec_hi;\n"
        "    float e_elec_lo;\n"
        "    float e_prev_hi;\n"
        "    float e_prev_lo;\n"
        "    float comm_norm;\n"
        "    float comm_gmx;\n"
        "    uint iters_done;\n"
        "    uint converged;\n"
        "    uint diis_cnt;\n"
        "    uint diis_head;\n"
        "    uint diis_ok;\n"
        "    uint pad0;\n"
        "    uint pad1;\n"
        "    uint pad2;\n"
        "    float diis_c[16];\n"
        "};\n"
        "\n"
        "struct GpuBfPair {\n"
        "    ushort a;\n"
        "    ushort b;\n"
        "    uchar lx;\n"
        "    uchar ly;\n"
        "    uchar lz;\n"
        "    uchar pad0;\n"
        "    ushort n_prim;\n"
        "    ushort pad1;\n"
        "    uint prim_off;\n"
        "    float q_bound;\n"
        "    float ncart_ab;\n"
        "};\n"
        "\n"
        "struct GpuPairPrim {\n"
        "    float gamma;\n"
        "    float px, py, pz;\n"
        "    float cc_k;\n"
        "    float Ex[5];\n"
        "    float Ey[5];\n"
        "    float Ez[5];\n"
        "};\n"
        "\n"
        "kernel void chem_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                          constant uint &count [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void chem_zero_f32(device float *buf [[buffer(0)]],\n"
        "                          constant uint &count [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = 0.0f;\n"
        "}\n"
        "\n"
        "// Single-TG validation of basis + atoms + bf_shell/bf_comp + e_nuc.\n"
        "kernel void chem_validate_basis(\n"
        "    device const float *atom_xyzq [[buffer(0)]],\n"
        "    device const float *shell_geom [[buffer(1)]],\n"
        "    device const uint *shell_meta [[buffer(2)]],\n"
        "    device const float *prim_data [[buffer(3)]],\n"
        "    device uint *bf_shell [[buffer(4)]],\n"
        "    device uint *bf_comp [[buffer(5)]],\n"
        "    device GpuScfState *scf_st [[buffer(6)]],\n"
        "    device atomic_uint *err_buf [[buffer(7)]],\n"
        "    constant GpuValP &P [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_err;\n"
        "    if (tid == 0u) tg_err = 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint le = 0u;\n"
        "    if (P.check_atoms != 0u) {\n"
        "        for (uint a = tid; a < P.n_atoms; a += 256u) {\n"
        "            float x = atom_xyzq[4u * a + 0u];\n"
        "            float y = atom_xyzq[4u * a + 1u];\n"
        "            float z = atom_xyzq[4u * a + 2u];\n"
        "            float q = atom_xyzq[4u * a + 3u];\n"
        "            if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(q)) {\n"
        "                le |= 1u;\n"
        "            } else if (q < 0.0f) {\n"
        "                le |= 2u;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint s = tid; s < P.n_shells; s += 256u) {\n"
        "        for (uint k = 0u; k < 4u; k++) {\n"
        "            if (!isfinite(shell_geom[4u * s + k])) le |= 1u;\n"
        "        }\n"
        "    }\n"
        "    for (uint p = tid; p < P.n_prims; p += 256u) {\n"
        "        float al = prim_data[2u * p + 0u];\n"
        "        float co = prim_data[2u * p + 1u];\n"
        "        if (!isfinite(al) || !isfinite(co)) le |= 1u;\n"
        "        else if (al <= 0.0f) le |= 2u;\n"
        "    }\n"
        "\n"
        "    if (tid == 0u) {\n"
        "        uint run_bf = 0u;\n"
        "        uint max_l = 0u;\n"
        "        for (uint s = 0u; s < P.n_shells; s++) {\n"
        "            uint L = shell_meta[4u * s + 0u];\n"
        "            uint poff = shell_meta[4u * s + 1u];\n"
        "            uint nprim = shell_meta[4u * s + 2u];\n"
        "            uint bfoff = shell_meta[4u * s + 3u];\n"
        "            uint nc = chem_ncart(L);\n"
        "            if (nc == 0u || nprim == 0u || nprim > 16u ||\n"
        "                poff > P.n_prims || nprim > P.n_prims - poff ||\n"
        "                bfoff != run_bf || nc > P.n_bf - run_bf) {\n"
        "                le |= 2u;\n"
        "            } else {\n"
        "                if (L > max_l) max_l = L;\n"
        "                for (uint c = 0u; c < nc; c++) {\n"
        "                    bf_shell[run_bf + c] = s;\n"
        "                    bf_comp[run_bf + c] = c;\n"
        "                }\n"
        "                run_bf += nc;\n"
        "            }\n"
        "        }\n"
        "        if (run_bf != P.n_bf) le |= 2u;\n"
        "        atomic_store_explicit(err_buf + 1u, max_l, memory_order_relaxed);\n"
        "\n"
        "        if (P.check_atom_pairs != 0u) {\n"
        "            float2 en = float2(0.0f, 0.0f);\n"
        "            for (uint a = 0u; a < P.n_atoms; a++) {\n"
        "                float qa = atom_xyzq[4u * a + 3u];\n"
        "                if (!isfinite(qa) || qa <= 0.0f) continue;\n"
        "                for (uint c = a + 1u; c < P.n_atoms; c++) {\n"
        "                    float qc = atom_xyzq[4u * c + 3u];\n"
        "                    if (!isfinite(qc) || qc <= 0.0f) continue;\n"
        "                    float dx = atom_xyzq[4u * a + 0u] - atom_xyzq[4u * c + 0u];\n"
        "                    float dy = atom_xyzq[4u * a + 1u] - atom_xyzq[4u * c + 1u];\n"
        "                    float dz = atom_xyzq[4u * a + 2u] - atom_xyzq[4u * c + 2u];\n"
        "                    float r2 = dx * dx + dy * dy + dz * dz;\n"
        "                    if (!isfinite(r2)) le |= 1u;\n"
        "                    else if (r2 <= 0.0f) le |= 2u;\n"
        "                    else {\n"
        "                        float term = (qa * qc) / sqrt(r2);\n"
        "                        if (!isfinite(term)) le |= 1u;\n"
        "                        else en = df_add_f(en, term);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (!isfinite(en.x) || !isfinite(en.y)) le |= 1u;\n"
        "            scf_st->e_nuc_hi = en.x;\n"
        "            scf_st->e_nuc_lo = en.y;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    if (le != 0u) atomic_fetch_or_explicit(err_buf, le, memory_order_relaxed);\n"
        "    (void)tg_err;\n"
        "}\n"
        "\n"
        "kernel void chem_prep_sp_ind(device const uint *err_buf [[buffer(0)]],\n"
        "                             device uint *ind_buf [[buffer(1)]],\n"
        "                             constant uint4 &grid_sz [[buffer(2)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid > 0u) return;\n"
        "    uint ok = (err_buf[0] == 0u) ? 1u : 0u;\n"
        "    uint is_sp = (ok != 0u && err_buf[1] <= 1u) ? 1u : 0u;\n"
        "    uint is_gen = (ok != 0u && err_buf[1] > 1u) ? 1u : 0u;\n"
        "    ind_buf[0] = is_sp ? grid_sz.x : 0u;\n"
        "    ind_buf[1] = is_sp ? grid_sz.y : 0u;\n"
        "    ind_buf[2] = is_sp ? grid_sz.z : 0u;\n"
        "    ind_buf[3] = is_gen ? grid_sz.x : 0u;\n"
        "    ind_buf[4] = is_gen ? grid_sz.y : 0u;\n"
        "    ind_buf[5] = is_gen ? grid_sz.z : 0u;\n"
        "}\n"
        "\n"
        "kernel void chem_check_f32_buf(device const float *buf [[buffer(0)]],\n"
        "                               device atomic_uint *err_buf [[buffer(1)]],\n"
        "                               constant GpuChkF32P &P [[buffer(2)]],\n"
        "                               uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_items) return;\n"
        "    uint le = 0u;\n"
        "    if (P.stride == 1u) {\n"
        "        if (!isfinite(buf[gid])) le |= 1u;\n"
        "    } else {\n"
        "        uint base = gid * P.stride;\n"
        "        for (uint k = 0u; k < P.stride; k++) {\n"
        "            float v = buf[base + k];\n"
        "            if (!isfinite(v)) le |= 1u;\n"
        "            else if (P.check_nonneg_w != 0u && k == 3u && v < 0.0f) le |= 2u;\n"
        "        }\n"
        "    }\n"
        "    if (le != 0u) atomic_fetch_or_explicit(err_buf, le, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void chem_finalize_summary(device const uint *err_buf [[buffer(0)]],\n"
        "                                  device const GpuScfState *scf_st [[buffer(1)]],\n"
        "                                  device const float *dft_acc [[buffer(2)]],\n"
        "                                  device float *sum_out [[buffer(3)]],\n"
        "                                  device uint *cnt_out [[buffer(4)]],\n"
        "                                  constant GpuSumP &P [[buffer(5)]],\n"
        "                                  uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid > 0u) return;\n"
        "    uint e = err_buf[0];\n"
        "    float code = (e & 1u) ? 1.0f : ((e & 2u) ? 2.0f : 0.0f);\n"
        "    float2 c_df = df_from_u32(P.count);\n"
        "    sum_out[0] = c_df.x + c_df.y;\n"
        "    sum_out[1] = 0.0f;\n"
        "    sum_out[2] = 0.0f;\n"
        "    sum_out[3] = code;\n"
        "    cnt_out[0] = P.count;\n"
        "    cnt_out[1] = 0u;\n"
        "    cnt_out[2] = 0u;\n"
        "    cnt_out[3] = e;\n"
        "    if (P.mode == 1u) {\n"
        "        float2 etot = df_add(float2(scf_st->e_elec_hi, scf_st->e_elec_lo),\n"
        "                             float2(scf_st->e_nuc_hi, scf_st->e_nuc_lo));\n"
        "        float et = etot.x + etot.y;\n"
        "        float cn = scf_st->comm_norm;\n"
        "        if (code == 0.0f && (!isfinite(et) || !isfinite(cn))) {\n"
        "            code = 1.0f;\n"
        "            e |= 1u;\n"
        "        }\n"
        "        sum_out[0] = et;\n"
        "        sum_out[1] = scf_st->e_elec_hi + scf_st->e_elec_lo;\n"
        "        sum_out[2] = cn;\n"
        "        sum_out[3] = code;\n"
        "        cnt_out[0] = scf_st->iters_done;\n"
        "        cnt_out[1] = scf_st->converged;\n"
        "        cnt_out[2] = P.count;\n"
        "        cnt_out[3] = e;\n"
        "    } else if (P.mode == 2u) {\n"
        "        float exc = dft_acc[0] + dft_acc[1];\n"
        "        float ne = dft_acc[2] + dft_acc[3];\n"
        "        if (code == 0.0f && (!isfinite(exc) || !isfinite(ne))) {\n"
        "            code = 1.0f;\n"
        "            e |= 1u;\n"
        "            cnt_out[3] = e;\n"
        "        }\n"
        "        sum_out[0] = exc;\n"
        "        sum_out[1] = ne;\n"
        "        sum_out[2] = 0.0f;\n"
        "        sum_out[3] = code;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Pillar 1: 1-Electron Molecular Integrals (S, T, V)\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "kernel void chem_one_electron_f32(\n"
        "    device const float *atom_xyzq [[buffer(0)]],\n"
        "    device const float *shell_geom [[buffer(1)]],\n"
        "    device const uint *shell_meta [[buffer(2)]],\n"
        "    device const float *prim_data [[buffer(3)]],\n"
        "    constant float *btab [[buffer(4)]],\n"
        "    device float *s_out [[buffer(5)]],\n"
        "    device float *t_out [[buffer(6)]],\n"
        "    device float *v_out [[buffer(7)]],\n"
        "    device atomic_uint *err_buf [[buffer(8)]],\n"
        "    constant Gpu1eP &P [[buffer(9)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint sa = gid.y;\n"
        "    uint sb = gid.x;\n"
        "    if (sa >= P.n_shells || sb >= P.n_shells || sb < sa) return;\n"
        "    if (atomic_load_explicit(err_buf, memory_order_relaxed) != 0u) return;\n"
        "\n"
        "    uint la = shell_meta[4u * sa + 0u];\n"
        "    uint pa_off = shell_meta[4u * sa + 1u];\n"
        "    uint na_p = shell_meta[4u * sa + 2u];\n"
        "    uint bfa = shell_meta[4u * sa + 3u];\n"
        "    uint nca = chem_ncart(la);\n"
        "    if (bfa + nca <= P.row_start || bfa >= P.row_end) return;\n"
        "\n"
        "    uint lb = shell_meta[4u * sb + 0u];\n"
        "    uint pb_off = shell_meta[4u * sb + 1u];\n"
        "    uint nb_p = shell_meta[4u * sb + 2u];\n"
        "    uint bfb = shell_meta[4u * sb + 3u];\n"
        "    uint ncb = chem_ncart(lb);\n"
        "\n"
        "    float ax = shell_geom[4u * sa + 0u];\n"
        "    float ay = shell_geom[4u * sa + 1u];\n"
        "    float az = shell_geom[4u * sa + 2u];\n"
        "    float bx = shell_geom[4u * sb + 0u];\n"
        "    float by = shell_geom[4u * sb + 1u];\n"
        "    float bz = shell_geom[4u * sb + 2u];\n"
        "    float dx_ab = ax - bx, dy_ab = ay - by, dz_ab = az - bz;\n"
        "    float r2_ab = dx_ab * dx_ab + dy_ab * dy_ab + dz_ab * dz_ab;\n"
        "\n"
        "    float2 s_blk[36], t_blk[36], v_blk[36];\n"
        "    uint nelem = nca * ncb;\n"
        "    for (uint k = 0u; k < nelem; k++) {\n"
        "        s_blk[k] = float2(0.0f, 0.0f);\n"
        "        t_blk[k] = float2(0.0f, 0.0f);\n"
        "        v_blk[k] = float2(0.0f, 0.0f);\n"
        "    }\n"
        "\n"
        "    uint lsum = la + lb;\n"
        "    for (uint ip = 0u; ip < na_p; ip++) {\n"
        "        float alpha = prim_data[2u * (pa_off + ip) + 0u];\n"
        "        float ca = prim_data[2u * (pa_off + ip) + 1u];\n"
        "        for (uint jp = 0u; jp < nb_p; jp++) {\n"
        "            float beta = prim_data[2u * (pb_off + jp) + 0u];\n"
        "            float cb = prim_data[2u * (pb_off + jp) + 1u];\n"
        "            float gamma = alpha + beta;\n"
        "            float inv_g = 1.0f / gamma;\n"
        "            float mu = alpha * beta * inv_g;\n"
        "            float kab = exp(-mu * r2_ab);\n"
        "            float cc_k = ca * cb * kab;\n"
        "            if (cc_k == 0.0f) continue;\n"
        "\n"
        "            float px = (ax == bx) ? ax : ((alpha * ax + beta * bx) * inv_g);\n"
        "            float py = (ay == by) ? ay : ((alpha * ay + beta * by) * inv_g);\n"
        "            float pz = (az == bz) ? az : ((alpha * az + beta * bz) * inv_g);\n"
        "            float fb = beta * inv_g, fa = alpha * inv_g;\n"
        "            float pax = fb * (bx - ax), pay = fb * (by - ay), paz = fb * (bz - az);\n"
        "            float pbx = -fa * (bx - ax), pby = -fa * (by - ay), pbz = -fa * (bz - az);\n"
        "            float p_inv = 0.5f * inv_g;\n"
        "\n"
        "            float pi_g = CHEM_PI_F * inv_g;\n"
        "            float pref_st = cc_k * pi_g * sqrt(pi_g);\n"
        "            float pref_v = cc_k * (2.0f * CHEM_PI_F * inv_g);\n"
        "\n"
        "            float ovx[3][5], ovy[3][5], ovz[3][5];\n"
        "            build_ov1d_gpu(la, lb, pax, pbx, p_inv, ovx);\n"
        "            build_ov1d_gpu(la, lb, pay, pby, p_inv, ovy);\n"
        "            build_ov1d_gpu(la, lb, paz, pbz, p_inv, ovz);\n"
        "\n"
        "            float Ex[3][3][5], Ey[3][3][5], Ez[3][3][5];\n"
        "            build_e1d_gpu(la, lb, pax, pbx, p_inv, Ex);\n"
        "            build_e1d_gpu(la, lb, pay, pby, p_inv, Ey);\n"
        "            build_e1d_gpu(la, lb, paz, pbz, p_inv, Ez);\n"
        "\n"
        "            float2 R_tot[125];\n"
        "            if (lsum == 0u) {\n"
        "                R_tot[0] = float2(0.0f, 0.0f);\n"
        "                for (uint at = 0u; at < P.n_atoms; at++) {\n"
        "                    float zc = atom_xyzq[4u * at + 3u];\n"
        "                    if (zc == 0.0f) continue;\n"
        "                    float pcx = px - atom_xyzq[4u * at + 0u];\n"
        "                    float pcy = py - atom_xyzq[4u * at + 1u];\n"
        "                    float pcz = pz - atom_xyzq[4u * at + 2u];\n"
        "                    float T = gamma * (pcx * pcx + pcy * pcy + pcz * pcz);\n"
        "                    float f0;\n"
        "                    chem_boys_eval(0u, T, btab, &f0);\n"
        "                    R_tot[0] = df_add_f(R_tot[0], -zc * f0);\n"
        "                }\n"
        "            } else {\n"
        "                for (uint t = 0u; t <= lsum; t++) {\n"
        "                    for (uint u = 0u; u <= lsum - t; u++) {\n"
        "                        for (uint v = 0u; v <= lsum - t - u; v++) {\n"
        "                            R_tot[h3_idx_gpu(t, u, v)] = float2(0.0f, 0.0f);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                for (uint at = 0u; at < P.n_atoms; at++) {\n"
        "                    float zc = atom_xyzq[4u * at + 3u];\n"
        "                    if (zc == 0.0f) continue;\n"
        "                    float pcx = px - atom_xyzq[4u * at + 0u];\n"
        "                    float pcy = py - atom_xyzq[4u * at + 1u];\n"
        "                    float pcz = pz - atom_xyzq[4u * at + 2u];\n"
        "                    accum_hermite_r_nuc_gpu(lsum, gamma, pcx, pcy, pcz, -zc,\n"
        "                                            btab, R_tot);\n"
        "                }\n"
        "            }\n"
        "\n"
        "            for (uint ia = 0u; ia < nca; ia++) {\n"
        "                uint lxa = k_clx[la][ia], lya = k_cly[la][ia], lza = k_clz[la][ia];\n"
        "                float nc_a = k_cnorm[la][ia];\n"
        "                for (uint ib = 0u; ib < ncb; ib++) {\n"
        "                    uint lxb = k_clx[lb][ib], lyb = k_cly[lb][ib], lzb = k_clz[lb][ib];\n"
        "                    float nab = nc_a * k_cnorm[lb][ib];\n"
        "                    float sx = ovx[lxa][lxb], sy = ovy[lya][lyb], sz = ovz[lza][lzb];\n"
        "                    float tx = kinetic_1d_gpu(ovx, lxa, lxb, beta);\n"
        "                    float ty = kinetic_1d_gpu(ovy, lya, lyb, beta);\n"
        "                    float tz = kinetic_1d_gpu(ovz, lza, lzb, beta);\n"
        "                    uint k = ia * ncb + ib;\n"
        "                    s_blk[k] = df_add_f(s_blk[k], nab * pref_st * (sx * sy * sz));\n"
        "                    t_blk[k] = df_add_f(t_blk[k], nab * pref_st *\n"
        "                                        (tx * sy * sz + sx * ty * sz + sx * sy * tz));\n"
        "\n"
        "                    float2 vs = float2(0.0f, 0.0f);\n"
        "                    for (uint t = 0u; t <= lxa + lxb; t++) {\n"
        "                        float ex = Ex[lxa][lxb][t];\n"
        "                        if (ex == 0.0f) continue;\n"
        "                        for (uint u = 0u; u <= lya + lyb; u++) {\n"
        "                            float exy = ex * Ey[lya][lyb][u];\n"
        "                            if (exy == 0.0f) continue;\n"
        "                            for (uint v = 0u; v <= lza + lzb; v++) {\n"
        "                                float exyz = exy * Ez[lza][lzb][v];\n"
        "                                float2 rv = R_tot[h3_idx_gpu(t, u, v)];\n"
        "                                vs = df_add(vs, float2(exyz * rv.x, exyz * rv.y));\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    float vf = nab * pref_v;\n"
        "                    v_blk[k] = df_add(v_blk[k], float2(vf * vs.x, vf * vs.y));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    uint le = 0u;\n"
        "    for (uint ia = 0u; ia < nca; ia++) {\n"
        "        uint mu = bfa + ia;\n"
        "        if (mu < P.row_start || mu >= P.row_end) continue;\n"
        "        for (uint ib = 0u; ib < ncb; ib++) {\n"
        "            uint nu = bfb + ib;\n"
        "            if (nu < mu) continue;\n"
        "            uint k = ia * ncb + ib;\n"
        "            float sv = s_blk[k].x + s_blk[k].y;\n"
        "            float tv = t_blk[k].x + t_blk[k].y;\n"
        "            float vv = v_blk[k].x + v_blk[k].y;\n"
        "            if (!isfinite(sv) || !isfinite(tv) || !isfinite(vv)) le |= 1u;\n"
        "            uint up = mu * P.n_bf + nu;\n"
        "            s_out[up] = sv;\n"
        "            t_out[up] = tv;\n"
        "            v_out[up] = vv;\n"
        "            if (P.mirror_lower != 0u && nu > mu) {\n"
        "                uint lo = nu * P.n_bf + mu;\n"
        "                s_out[lo] = sv;\n"
        "                t_out[lo] = tv;\n"
        "                v_out[lo] = vv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (le != 0u) atomic_fetch_or_explicit(err_buf, le, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Zero-stack-spill register-only 1-electron S/T/V kernel for s/p shells (L <= 1).\n"
        "kernel void chem_one_electron_sp_f32(\n"
        "    device const float *atom_xyzq [[buffer(0)]],\n"
        "    device const float *shell_geom [[buffer(1)]],\n"
        "    device const uint *shell_meta [[buffer(2)]],\n"
        "    device const float *prim_data [[buffer(3)]],\n"
        "    constant float *btab [[buffer(4)]],\n"
        "    device float *s_out [[buffer(5)]],\n"
        "    device float *t_out [[buffer(6)]],\n"
        "    device float *v_out [[buffer(7)]],\n"
        "    device atomic_uint *err_buf [[buffer(8)]],\n"
        "    constant Gpu1eP &P [[buffer(9)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint sa = gid.y;\n"
        "    uint sb = gid.x;\n"
        "    if (sa >= P.n_shells || sb >= P.n_shells || sb < sa) return;\n"
        "\n"
        "    uint la = shell_meta[4u * sa + 0u];\n"
        "    uint pa_off = shell_meta[4u * sa + 1u];\n"
        "    uint na_p = shell_meta[4u * sa + 2u];\n"
        "    uint bfa = shell_meta[4u * sa + 3u];\n"
        "    uint nca = (la == 0u) ? 1u : 3u;\n"
        "    if (bfa + nca <= P.row_start || bfa >= P.row_end) return;\n"
        "\n"
        "    uint lb = shell_meta[4u * sb + 0u];\n"
        "    uint pb_off = shell_meta[4u * sb + 1u];\n"
        "    uint nb_p = shell_meta[4u * sb + 2u];\n"
        "    uint bfb = shell_meta[4u * sb + 3u];\n"
        "    uint ncb = (lb == 0u) ? 1u : 3u;\n"
        "\n"
        "    float ax = shell_geom[4u * sa + 0u], ay = shell_geom[4u * sa + 1u], az = shell_geom[4u * sa + 2u];\n"
        "    float bx = shell_geom[4u * sb + 0u], by = shell_geom[4u * sb + 1u], bz = shell_geom[4u * sb + 2u];\n"
        "    float dx_ab = ax - bx, dy_ab = ay - by, dz_ab = az - bz;\n"
        "    float r2_ab = dx_ab * dx_ab + dy_ab * dy_ab + dz_ab * dz_ab;\n"
        "\n"
        "    if (la == 0u && lb == 0u) {\n"
        "        float2 s0 = float2(0.0f, 0.0f), t0 = float2(0.0f, 0.0f), v0 = float2(0.0f, 0.0f);\n"
        "        for (uint ip = 0u; ip < na_p; ip++) {\n"
        "            float al = prim_data[2u * (pa_off + ip) + 0u];\n"
        "            float ca = prim_data[2u * (pa_off + ip) + 1u];\n"
        "            for (uint jp = 0u; jp < nb_p; jp++) {\n"
        "                float be = prim_data[2u * (pb_off + jp) + 0u];\n"
        "                float cb = prim_data[2u * (pb_off + jp) + 1u];\n"
        "                float g = al + be;\n"
        "                float inv_g = 1.0f / g;\n"
        "                float mu = al * be * inv_g;\n"
        "                float cck = ca * cb * exp(-mu * r2_ab);\n"
        "                if (cck == 0.0f) continue;\n"
        "                float px = (ax == bx) ? ax : ((al * ax + be * bx) * inv_g);\n"
        "                float py = (ay == by) ? ay : ((al * ay + be * by) * inv_g);\n"
        "                float pz = (az == bz) ? az : ((al * az + be * bz) * inv_g);\n"
        "                float pi_g = CHEM_PI_F * inv_g;\n"
        "                float pref_st = cck * pi_g * sqrt(pi_g);\n"
        "                float pref_v = cck * (2.0f * CHEM_PI_F * inv_g);\n"
        "                s0 = df_add_f(s0, pref_st);\n"
        "                t0 = df_add_f(t0, pref_st * mu * (3.0f - 2.0f * mu * r2_ab));\n"
        "                float2 rv = float2(0.0f, 0.0f);\n"
        "                for (uint at = 0u; at < P.n_atoms; at++) {\n"
        "                    float zc = atom_xyzq[4u * at + 3u];\n"
        "                    if (zc == 0.0f) continue;\n"
        "                    float pcx = px - atom_xyzq[4u * at + 0u];\n"
        "                    float pcy = py - atom_xyzq[4u * at + 1u];\n"
        "                    float pcz = pz - atom_xyzq[4u * at + 2u];\n"
        "                    float T = g * (pcx * pcx + pcy * pcy + pcz * pcz);\n"
        "                    float f0, f1, f2;\n"
        "                    chem_boys_eval_le2(0u, T, btab, f0, f1, f2);\n"
        "                    rv = df_add_f(rv, -zc * f0);\n"
        "                }\n"
        "                v0 = df_add(v0, float2(pref_v * rv.x, pref_v * rv.y));\n"
        "            }\n"
        "        }\n"
        "        float sv = s0.x + s0.y, tv = t0.x + t0.y, vv = v0.x + v0.y;\n"
        "        if (!isfinite(sv) || !isfinite(tv) || !isfinite(vv)) {\n"
        "            atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "        }\n"
        "        uint up = bfa * P.n_bf + bfb;\n"
        "        s_out[up] = sv; t_out[up] = tv; v_out[up] = vv;\n"
        "        if (P.mirror_lower != 0u && bfb > bfa) {\n"
        "            uint lo = bfb * P.n_bf + bfa;\n"
        "            s_out[lo] = sv; t_out[lo] = tv; v_out[lo] = vv;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float2 s_blk[9], t_blk[9], v_blk[9];\n"
        "    for (uint k = 0u; k < 9u; k++) {\n"
        "        s_blk[k] = float2(0.0f, 0.0f);\n"
        "        t_blk[k] = float2(0.0f, 0.0f);\n"
        "        v_blk[k] = float2(0.0f, 0.0f);\n"
        "    }\n"
        "    uint lsum = la + lb;\n"
        "    for (uint ip = 0u; ip < na_p; ip++) {\n"
        "        float al = prim_data[2u * (pa_off + ip) + 0u];\n"
        "        float ca = prim_data[2u * (pa_off + ip) + 1u];\n"
        "        for (uint jp = 0u; jp < nb_p; jp++) {\n"
        "            float be = prim_data[2u * (pb_off + jp) + 0u];\n"
        "            float cb = prim_data[2u * (pb_off + jp) + 1u];\n"
        "            float g = al + be;\n"
        "            float inv_g = 1.0f / g;\n"
        "            float p_inv = 0.5f * inv_g;\n"
        "            float cck = ca * cb * exp(-(al * be * inv_g) * r2_ab);\n"
        "            if (cck == 0.0f) continue;\n"
        "            float px = (ax == bx) ? ax : ((al * ax + be * bx) * inv_g);\n"
        "            float py = (ay == by) ? ay : ((al * ay + be * by) * inv_g);\n"
        "            float pz = (az == bz) ? az : ((al * az + be * bz) * inv_g);\n"
        "            float fb = be * inv_g, fa = al * inv_g;\n"
        "            float pax = fb * (bx - ax), pay = fb * (by - ay), paz = fb * (bz - az);\n"
        "            float pbx = -fa * (bx - ax), pby = -fa * (by - ay), pbz = -fa * (bz - az);\n"
        "            float pi_g = CHEM_PI_F * inv_g;\n"
        "            float pref_st = cck * pi_g * sqrt(pi_g);\n"
        "            float pref_v = cck * (2.0f * CHEM_PI_F * inv_g);\n"
        "            float m2g = -2.0f * g;\n"
        "            float g2_4 = 4.0f * g * g;\n"
        "            float m2b2 = -2.0f * be * be;\n"
        "\n"
        "            // 1D overlap & kinetic terms for i, j in {0, 1}\n"
        "            float tx00 = fma(m2b2, fma(pbx, pbx, p_inv), be);\n"
        "            float ty00 = fma(m2b2, fma(pby, pby, p_inv), be);\n"
        "            float tz00 = fma(m2b2, fma(pbz, pbz, p_inv), be);\n"
        "\n"
        "            if (lsum == 1u) {\n"
        "                float2 r000 = float2(0.0f, 0.0f), r100 = float2(0.0f, 0.0f);\n"
        "                float2 r010 = float2(0.0f, 0.0f), r001 = float2(0.0f, 0.0f);\n"
        "                for (uint at = 0u; at < P.n_atoms; at++) {\n"
        "                    float zc = atom_xyzq[4u * at + 3u];\n"
        "                    if (zc == 0.0f) continue;\n"
        "                    float pcx = px - atom_xyzq[4u * at + 0u];\n"
        "                    float pcy = py - atom_xyzq[4u * at + 1u];\n"
        "                    float pcz = pz - atom_xyzq[4u * at + 2u];\n"
        "                    float T = g * (pcx * pcx + pcy * pcy + pcz * pcz);\n"
        "                    float f0, f1, f2;\n"
        "                    chem_boys_eval_le2(1u, T, btab, f0, f1, f2);\n"
        "                    float sc = -zc;\n"
        "                    float w1 = sc * (m2g * f1);\n"
        "                    r000 = df_add_f(r000, sc * f0);\n"
        "                    r100 = df_add_f(r100, w1 * pcx);\n"
        "                    r010 = df_add_f(r010, w1 * pcy);\n"
        "                    r001 = df_add_f(r001, w1 * pcz);\n"
        "                }\n"
        "                float R0 = r000.x + r000.y, Rx = r100.x + r100.y;\n"
        "                float Ry = r010.x + r010.y, Rz = r001.x + r001.y;\n"
        "                if (la == 1u) {\n"
        "                    float tx10 = fma(m2b2, fma(pax, fma(pbx, pbx, p_inv), 2.0f * p_inv * pbx), be * pax);\n"
        "                    float ty10 = fma(m2b2, fma(pay, fma(pby, pby, p_inv), 2.0f * p_inv * pby), be * pay);\n"
        "                    float tz10 = fma(m2b2, fma(paz, fma(pbz, pbz, p_inv), 2.0f * p_inv * pbz), be * paz);\n"
        "                    s_blk[0] = df_add_f(s_blk[0], pref_st * pax);\n"
        "                    s_blk[1] = df_add_f(s_blk[1], pref_st * pay);\n"
        "                    s_blk[2] = df_add_f(s_blk[2], pref_st * paz);\n"
        "                    t_blk[0] = df_add_f(t_blk[0], pref_st * (tx10 + pax * (ty00 + tz00)));\n"
        "                    t_blk[1] = df_add_f(t_blk[1], pref_st * (ty10 + pay * (tx00 + tz00)));\n"
        "                    t_blk[2] = df_add_f(t_blk[2], pref_st * (tz10 + paz * (tx00 + ty00)));\n"
        "                    v_blk[0] = df_add_f(v_blk[0], pref_v * fma(pax, R0, p_inv * Rx));\n"
        "                    v_blk[1] = df_add_f(v_blk[1], pref_v * fma(pay, R0, p_inv * Ry));\n"
        "                    v_blk[2] = df_add_f(v_blk[2], pref_v * fma(paz, R0, p_inv * Rz));\n"
        "                } else {\n"
        "                    float tx01 = fma(m2b2, pbx * fma(pbx, pbx, 3.0f * p_inv), 3.0f * be * pbx);\n"
        "                    float ty01 = fma(m2b2, pby * fma(pby, pby, 3.0f * p_inv), 3.0f * be * pby);\n"
        "                    float tz01 = fma(m2b2, pbz * fma(pbz, pbz, 3.0f * p_inv), 3.0f * be * pbz);\n"
        "                    s_blk[0] = df_add_f(s_blk[0], pref_st * pbx);\n"
        "                    s_blk[1] = df_add_f(s_blk[1], pref_st * pby);\n"
        "                    s_blk[2] = df_add_f(s_blk[2], pref_st * pbz);\n"
        "                    t_blk[0] = df_add_f(t_blk[0], pref_st * (tx01 + pbx * (ty00 + tz00)));\n"
        "                    t_blk[1] = df_add_f(t_blk[1], pref_st * (ty01 + pby * (tx00 + tz00)));\n"
        "                    t_blk[2] = df_add_f(t_blk[2], pref_st * (tz01 + pbz * (tx00 + ty00)));\n"
        "                    v_blk[0] = df_add_f(v_blk[0], pref_v * fma(pbx, R0, p_inv * Rx));\n"
        "                    v_blk[1] = df_add_f(v_blk[1], pref_v * fma(pby, R0, p_inv * Ry));\n"
        "                    v_blk[2] = df_add_f(v_blk[2], pref_v * fma(pbz, R0, p_inv * Rz));\n"
        "                }\n"
        "            } else {\n"
        "                // la == 1 && lb == 1 (p-p shell pair, 10 scalar Hermite R registers)\n"
        "                float2 r000 = float2(0.0f, 0.0f), r100 = float2(0.0f, 0.0f);\n"
        "                float2 r010 = float2(0.0f, 0.0f), r001 = float2(0.0f, 0.0f);\n"
        "                float2 r200 = float2(0.0f, 0.0f), r020 = float2(0.0f, 0.0f);\n"
        "                float2 r002 = float2(0.0f, 0.0f), r110 = float2(0.0f, 0.0f);\n"
        "                float2 r101 = float2(0.0f, 0.0f), r011 = float2(0.0f, 0.0f);\n"
        "                for (uint at = 0u; at < P.n_atoms; at++) {\n"
        "                    float zc = atom_xyzq[4u * at + 3u];\n"
        "                    if (zc == 0.0f) continue;\n"
        "                    float pcx = px - atom_xyzq[4u * at + 0u];\n"
        "                    float pcy = py - atom_xyzq[4u * at + 1u];\n"
        "                    float pcz = pz - atom_xyzq[4u * at + 2u];\n"
        "                    float T = g * (pcx * pcx + pcy * pcy + pcz * pcz);\n"
        "                    float f0, f1, f2;\n"
        "                    chem_boys_eval_le2(2u, T, btab, f0, f1, f2);\n"
        "                    float sc = -zc;\n"
        "                    float w1 = sc * (m2g * f1);\n"
        "                    float w2 = sc * (g2_4 * f2);\n"
        "                    r000 = df_add_f(r000, sc * f0);\n"
        "                    r100 = df_add_f(r100, w1 * pcx);\n"
        "                    r010 = df_add_f(r010, w1 * pcy);\n"
        "                    r001 = df_add_f(r001, w1 * pcz);\n"
        "                    r200 = df_add_f(r200, fma(w2, pcx * pcx, w1));\n"
        "                    r020 = df_add_f(r020, fma(w2, pcy * pcy, w1));\n"
        "                    r002 = df_add_f(r002, fma(w2, pcz * pcz, w1));\n"
        "                    r110 = df_add_f(r110, w2 * pcx * pcy);\n"
        "                    r101 = df_add_f(r101, w2 * pcx * pcz);\n"
        "                    r011 = df_add_f(r011, w2 * pcy * pcz);\n"
        "                }\n"
        "                float R0 = r000.x + r000.y, Rx = r100.x + r100.y;\n"
        "                float Ry = r010.x + r010.y, Rz = r001.x + r001.y;\n"
        "                float Rxx = r200.x + r200.y, Ryy = r020.x + r020.y, Rzz = r002.x + r002.y;\n"
        "                float Rxy = r110.x + r110.y, Rxz = r101.x + r101.y, Ryz = r011.x + r011.y;\n"
        "                float sx11 = fma(pax, pbx, p_inv), sy11 = fma(pay, pby, p_inv), sz11 = fma(paz, pbz, p_inv);\n"
        "                float tx10 = fma(m2b2, fma(pax, fma(pbx, pbx, p_inv), 2.0f * p_inv * pbx), be * pax);\n"
        "                float ty10 = fma(m2b2, fma(pay, fma(pby, pby, p_inv), 2.0f * p_inv * pby), be * pay);\n"
        "                float tz10 = fma(m2b2, fma(paz, fma(pbz, pbz, p_inv), 2.0f * p_inv * pbz), be * paz);\n"
        "                float tx01 = fma(m2b2, pbx * fma(pbx, pbx, 3.0f * p_inv), 3.0f * be * pbx);\n"
        "                float ty01 = fma(m2b2, pby * fma(pby, pby, 3.0f * p_inv), 3.0f * be * pby);\n"
        "                float tz01 = fma(m2b2, pbz * fma(pbz, pbz, 3.0f * p_inv), 3.0f * be * pbz);\n"
        "                float tx11 = fma(m2b2, fma(pax * pbx, fma(pbx, pbx, 3.0f * p_inv), 3.0f * p_inv * fma(pbx, pbx, p_inv)), 3.0f * be * sx11);\n"
        "                float ty11 = fma(m2b2, fma(pay * pby, fma(pby, pby, 3.0f * p_inv), 3.0f * p_inv * fma(pby, pby, p_inv)), 3.0f * be * sy11);\n"
        "                float tz11 = fma(m2b2, fma(paz * pbz, fma(pbz, pbz, 3.0f * p_inv), 3.0f * p_inv * fma(pbz, pbz, p_inv)), 3.0f * be * sz11);\n"
        "                float pi2 = p_inv * p_inv;\n"
        "                // 9 components (xx, xy, xz, yx, yy, yz, zx, zy, zz)\n"
        "                s_blk[0] = df_add_f(s_blk[0], pref_st * sx11);\n"
        "                s_blk[1] = df_add_f(s_blk[1], pref_st * (pax * pby));\n"
        "                s_blk[2] = df_add_f(s_blk[2], pref_st * (pax * pbz));\n"
        "                s_blk[3] = df_add_f(s_blk[3], pref_st * (pay * pbx));\n"
        "                s_blk[4] = df_add_f(s_blk[4], pref_st * sy11);\n"
        "                s_blk[5] = df_add_f(s_blk[5], pref_st * (pay * pbz));\n"
        "                s_blk[6] = df_add_f(s_blk[6], pref_st * (paz * pbx));\n"
        "                s_blk[7] = df_add_f(s_blk[7], pref_st * (paz * pby));\n"
        "                s_blk[8] = df_add_f(s_blk[8], pref_st * sz11);\n"
        "                t_blk[0] = df_add_f(t_blk[0], pref_st * (tx11 + sx11 * (ty00 + tz00)));\n"
        "                t_blk[1] = df_add_f(t_blk[1], pref_st * (tx10 * pby + pax * ty01 + pax * pby * tz00));\n"
        "                t_blk[2] = df_add_f(t_blk[2], pref_st * (tx10 * pbz + pax * pbz * ty00 + pax * tz01));\n"
        "                t_blk[3] = df_add_f(t_blk[3], pref_st * (tx01 * pay + pbx * ty10 + pbx * pay * tz00));\n"
        "                t_blk[4] = df_add_f(t_blk[4], pref_st * (ty11 + sy11 * (tx00 + tz00)));\n"
        "                t_blk[5] = df_add_f(t_blk[5], pref_st * (tx00 * pay * pbz + ty10 * pbz + pay * tz01));\n"
        "                t_blk[6] = df_add_f(t_blk[6], pref_st * (tx01 * paz + pbx * paz * ty00 + pbx * tz10));\n"
        "                t_blk[7] = df_add_f(t_blk[7], pref_st * (tx00 * pby * paz + ty01 * paz + pby * tz10));\n"
        "                t_blk[8] = df_add_f(t_blk[8], pref_st * (tz11 + sz11 * (tx00 + ty00)));\n"
        "                v_blk[0] = df_add_f(v_blk[0], pref_v * fma(sx11, R0, fma((pax + pbx) * p_inv, Rx, pi2 * Rxx)));\n"
        "                v_blk[1] = df_add_f(v_blk[1], pref_v * fma(pax * pby, R0, fma(p_inv * pby, Rx, fma(pax * p_inv, Ry, pi2 * Rxy))));\n"
        "                v_blk[2] = df_add_f(v_blk[2], pref_v * fma(pax * pbz, R0, fma(p_inv * pbz, Rx, fma(pax * p_inv, Rz, pi2 * Rxz))));\n"
        "                v_blk[3] = df_add_f(v_blk[3], pref_v * fma(pay * pbx, R0, fma(p_inv * pbx, Ry, fma(pay * p_inv, Rx, pi2 * Rxy))));\n"
        "                v_blk[4] = df_add_f(v_blk[4], pref_v * fma(sy11, R0, fma((pay + pby) * p_inv, Ry, pi2 * Ryy)));\n"
        "                v_blk[5] = df_add_f(v_blk[5], pref_v * fma(pay * pbz, R0, fma(p_inv * pbz, Ry, fma(pay * p_inv, Rz, pi2 * Ryz))));\n"
        "                v_blk[6] = df_add_f(v_blk[6], pref_v * fma(paz * pbx, R0, fma(p_inv * pbx, Rz, fma(paz * p_inv, Rx, pi2 * Rxz))));\n"
        "                v_blk[7] = df_add_f(v_blk[7], pref_v * fma(paz * pby, R0, fma(p_inv * pby, Rz, fma(paz * p_inv, Ry, pi2 * Ryz))));\n"
        "                v_blk[8] = df_add_f(v_blk[8], pref_v * fma(sz11, R0, fma((paz + pbz) * p_inv, Rz, pi2 * Rzz)));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint le = 0u;\n"
        "    for (uint ia = 0u; ia < nca; ia++) {\n"
        "        uint mu = bfa + ia;\n"
        "        if (mu < P.row_start || mu >= P.row_end) continue;\n"
        "        for (uint ib = 0u; ib < ncb; ib++) {\n"
        "            uint nu = bfb + ib;\n"
        "            if (nu < mu) continue;\n"
        "            uint k = ia * ncb + ib;\n"
        "            float sv = s_blk[k].x + s_blk[k].y;\n"
        "            float tv = t_blk[k].x + t_blk[k].y;\n"
        "            float vv = v_blk[k].x + v_blk[k].y;\n"
        "            if (!isfinite(sv) || !isfinite(tv) || !isfinite(vv)) le |= 1u;\n"
        "            uint up = mu * P.n_bf + nu;\n"
        "            s_out[up] = sv; t_out[up] = tv; v_out[up] = vv;\n"
        "            if (P.mirror_lower != 0u && nu > mu) {\n"
        "                uint lo = nu * P.n_bf + mu;\n"
        "                s_out[lo] = sv; t_out[lo] = tv; v_out[lo] = vv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (le != 0u) atomic_fetch_or_explicit(err_buf, le, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Core 4-Center ERI & Pillar 2 Batched ERI / Schwarz Screening\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "static inline float eval_eri_bf_gpu(\n"
        "    uint sa, uint ca, uint sb, uint cb, uint sc, uint cc, uint sd, uint cd,\n"
        "    device const float *sgeom, device const uint *smeta,\n"
        "    device const float *prims, constant float *btab) {\n"
        "    uint la = smeta[4u * sa + 0u], pa_off = smeta[4u * sa + 1u], na_p = smeta[4u * sa + 2u];\n"
        "    uint lb = smeta[4u * sb + 0u], pb_off = smeta[4u * sb + 1u], nb_p = smeta[4u * sb + 2u];\n"
        "    uint lc = smeta[4u * sc + 0u], pc_off = smeta[4u * sc + 1u], nc_p = smeta[4u * sc + 2u];\n"
        "    uint ld = smeta[4u * sd + 0u], pd_off = smeta[4u * sd + 1u], nd_p = smeta[4u * sd + 2u];\n"
        "\n"
        "    uint lxa = k_clx[la][ca], lya = k_cly[la][ca], lza = k_clz[la][ca];\n"
        "    uint lxb = k_clx[lb][cb], lyb = k_cly[lb][cb], lzb = k_clz[lb][cb];\n"
        "    uint lxc = k_clx[lc][cc], lyc = k_cly[lc][cc], lzc = k_clz[lc][cc];\n"
        "    uint lxd = k_clx[ld][cd], lyd = k_cly[ld][cd], lzd = k_clz[ld][cd];\n"
        "\n"
        "    uint lx_ab = lxa + lxb, ly_ab = lya + lyb, lz_ab = lza + lzb;\n"
        "    uint lx_cd = lxc + lxd, ly_cd = lyc + lyd, lz_cd = lzc + lzd;\n"
        "    uint tx_max = lx_ab + lx_cd, ty_max = ly_ab + ly_cd, tz_max = lz_ab + lz_cd;\n"
        "    uint l_tot = tx_max + ty_max + tz_max;\n"
        "\n"
        "    float nc_all = k_cnorm[la][ca] * k_cnorm[lb][cb] *\n"
        "                   k_cnorm[lc][cc] * k_cnorm[ld][cd];\n"
        "\n"
        "    float ax = sgeom[4u * sa + 0u], ay = sgeom[4u * sa + 1u], az = sgeom[4u * sa + 2u];\n"
        "    float bx = sgeom[4u * sb + 0u], by = sgeom[4u * sb + 1u], bz = sgeom[4u * sb + 2u];\n"
        "    float cx = sgeom[4u * sc + 0u], cy = sgeom[4u * sc + 1u], cz = sgeom[4u * sc + 2u];\n"
        "    float dx = sgeom[4u * sd + 0u], dy = sgeom[4u * sd + 1u], dz = sgeom[4u * sd + 2u];\n"
        "    float r2_ab = (ax - bx) * (ax - bx) + (ay - by) * (ay - by) + (az - bz) * (az - bz);\n"
        "    float r2_cd = (cx - dx) * (cx - dx) + (cy - dy) * (cy - dy) + (cz - dz) * (cz - dz);\n"
        "\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint ip = 0u; ip < na_p; ip++) {\n"
        "        float al = prims[2u * (pa_off + ip) + 0u];\n"
        "        float c_a = prims[2u * (pa_off + ip) + 1u];\n"
        "        for (uint jp = 0u; jp < nb_p; jp++) {\n"
        "            float be = prims[2u * (pb_off + jp) + 0u];\n"
        "            float c_b = prims[2u * (pb_off + jp) + 1u];\n"
        "            float gp = al + be;\n"
        "            float inv_gp = 1.0f / gp;\n"
        "            float mr2_ab = (al * be * inv_gp) * r2_ab;\n"
        "            if (mr2_ab > 28.0f) continue;\n"
        "            float cc_ab = c_a * c_b * exp(-mr2_ab);\n"
        "            if (cc_ab == 0.0f) continue;\n"
        "\n"
        "            float px = (ax == bx) ? ax : ((al * ax + be * bx) * inv_gp);\n"
        "            float py = (ay == by) ? ay : ((al * ay + be * by) * inv_gp);\n"
        "            float pz = (az == bz) ? az : ((al * az + be * bz) * inv_gp);\n"
        "            float fb_p = be * inv_gp, fa_p = al * inv_gp;\n"
        "            float Ex_ab[5], Ey_ab[5], Ez_ab[5];\n"
        "            if (lx_ab == 0u) Ex_ab[0] = 1.0f;\n"
        "            else {\n"
        "                float E[3][3][5];\n"
        "                build_e1d_gpu(lxa, lxb, fb_p * (bx - ax), -fa_p * (bx - ax), 0.5f * inv_gp, E);\n"
        "                for (uint t = 0u; t <= lx_ab; t++) Ex_ab[t] = E[lxa][lxb][t];\n"
        "            }\n"
        "            if (ly_ab == 0u) Ey_ab[0] = 1.0f;\n"
        "            else {\n"
        "                float E[3][3][5];\n"
        "                build_e1d_gpu(lya, lyb, fb_p * (by - ay), -fa_p * (by - ay), 0.5f * inv_gp, E);\n"
        "                for (uint u = 0u; u <= ly_ab; u++) Ey_ab[u] = E[lya][lyb][u];\n"
        "            }\n"
        "            if (lz_ab == 0u) Ez_ab[0] = 1.0f;\n"
        "            else {\n"
        "                float E[3][3][5];\n"
        "                build_e1d_gpu(lza, lzb, fb_p * (bz - az), -fa_p * (bz - az), 0.5f * inv_gp, E);\n"
        "                for (uint v = 0u; v <= lz_ab; v++) Ez_ab[v] = E[lza][lzb][v];\n"
        "            }\n"
        "\n"
        "            for (uint kp = 0u; kp < nc_p; kp++) {\n"
        "                float ga = prims[2u * (pc_off + kp) + 0u];\n"
        "                float c_c = prims[2u * (pc_off + kp) + 1u];\n"
        "                for (uint lp = 0u; lp < nd_p; lp++) {\n"
        "                    float de = prims[2u * (pd_off + lp) + 0u];\n"
        "                    float c_d = prims[2u * (pd_off + lp) + 1u];\n"
        "                    float gq = ga + de;\n"
        "                    float inv_gq = 1.0f / gq;\n"
        "                    float mr2_cd = (ga * de * inv_gq) * r2_cd;\n"
        "                    if (mr2_cd > 28.0f) continue;\n"
        "                    float cc_cd = c_c * c_d * exp(-mr2_cd);\n"
        "                    if (cc_cd == 0.0f) continue;\n"
        "\n"
        "                    float qx = (cx == dx) ? cx : ((ga * cx + de * dx) * inv_gq);\n"
        "                    float qy = (cy == dy) ? cy : ((ga * cy + de * dy) * inv_gq);\n"
        "                    float qz = (cz == dz) ? cz : ((ga * cz + de * dz) * inv_gq);\n"
        "                    float fd_q = de * inv_gq, fc_q = ga * inv_gq;\n"
        "                    float gsum = gp + gq;\n"
        "                    float rho = (gp * gq) / gsum;\n"
        "                    float pqx = px - qx, pqy = py - qy, pqz = pz - qz;\n"
        "                    float T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);\n"
        "                    float pref = (CHEM_TWO_PI_5_2_F / (gp * gq * sqrt(gsum))) *\n"
        "                                 (cc_ab * cc_cd);\n"
        "\n"
        "                    if (l_tot == 0u) {\n"
        "                        float f0;\n"
        "                        chem_boys_eval(0u, T, btab, &f0);\n"
        "                        acc = df_add_f(acc, pref * f0);\n"
        "                        continue;\n"
        "                    }\n"
        "\n"
        "                    float Ex_cd[5], Ey_cd[5], Ez_cd[5];\n"
        "                    if (lx_cd == 0u) Ex_cd[0] = 1.0f;\n"
        "                    else {\n"
        "                        float E[3][3][5];\n"
        "                        build_e1d_gpu(lxc, lxd, fd_q * (dx - cx), -fc_q * (dx - cx), 0.5f * inv_gq, E);\n"
        "                        for (uint t = 0u; t <= lx_cd; t++) Ex_cd[t] = E[lxc][lxd][t];\n"
        "                    }\n"
        "                    if (ly_cd == 0u) Ey_cd[0] = 1.0f;\n"
        "                    else {\n"
        "                        float E[3][3][5];\n"
        "                        build_e1d_gpu(lyc, lyd, fd_q * (dy - cy), -fc_q * (dy - cy), 0.5f * inv_gq, E);\n"
        "                        for (uint u = 0u; u <= ly_cd; u++) Ey_cd[u] = E[lyc][lyd][u];\n"
        "                    }\n"
        "                    if (lz_cd == 0u) Ez_cd[0] = 1.0f;\n"
        "                    else {\n"
        "                        float E[3][3][5];\n"
        "                        build_e1d_gpu(lzc, lzd, fd_q * (dz - cz), -fc_q * (dz - cz), 0.5f * inv_gq, E);\n"
        "                        for (uint v = 0u; v <= lz_cd; v++) Ez_cd[v] = E[lzc][lzd][v];\n"
        "                    }\n"
        "\n"
        "                    float F[9], r0[9];\n"
        "                    chem_boys_eval(l_tot, T, btab, F);\n"
        "                    float m2r = -2.0f * rho;\n"
        "                    float pw = 1.0f;\n"
        "                    for (uint m = 0u; m <= l_tot; m++) {\n"
        "                        r0[m] = pw * F[m];\n"
        "                        pw *= m2r;\n"
        "                    }\n"
        "                    float Wx[9], Wy[9], Wz[9];\n"
        "                    for (uint t = 0u; t <= tx_max; t++) Wx[t] = 0.0f;\n"
        "                    for (uint t = 0u; t <= lx_ab; t++) {\n"
        "                        for (uint tau = 0u; tau <= lx_cd; tau++) {\n"
        "                            float sgn = (tau & 1u) ? -1.0f : 1.0f;\n"
        "                            Wx[t + tau] += Ex_ab[t] * sgn * Ex_cd[tau];\n"
        "                        }\n"
        "                    }\n"
        "                    for (uint u = 0u; u <= ty_max; u++) Wy[u] = 0.0f;\n"
        "                    for (uint u = 0u; u <= ly_ab; u++) {\n"
        "                        for (uint nu = 0u; nu <= ly_cd; nu++) {\n"
        "                            float sgn = (nu & 1u) ? -1.0f : 1.0f;\n"
        "                            Wy[u + nu] += Ey_ab[u] * sgn * Ey_cd[nu];\n"
        "                        }\n"
        "                    }\n"
        "                    for (uint v = 0u; v <= tz_max; v++) Wz[v] = 0.0f;\n"
        "                    for (uint v = 0u; v <= lz_ab; v++) {\n"
        "                        for (uint phi = 0u; phi <= lz_cd; phi++) {\n"
        "                            float sgn = (phi & 1u) ? -1.0f : 1.0f;\n"
        "                            Wz[v + phi] += Ez_ab[v] * sgn * Ez_cd[phi];\n"
        "                        }\n"
        "                    }\n"
        "                    float b_buf[9], c_buf[9], val_z[1];\n"
        "                    hermite_axis_contract_gpu(tx_max, ty_max + tz_max, pqx, Wx, r0, b_buf);\n"
        "                    hermite_axis_contract_gpu(ty_max, tz_max, pqy, Wy, b_buf, c_buf);\n"
        "                    hermite_axis_contract_gpu(tz_max, 0u, pqz, Wz, c_buf, val_z);\n"
        "                    acc = df_add_f(acc, pref * val_z[0]);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return (acc.x + acc.y) * nc_all;\n"
        "}\n"
        "\n"
        "kernel void chem_schwarz_bf_f32(\n"
        "    device const float *sgeom [[buffer(0)]],\n"
        "    device const uint *smeta [[buffer(1)]],\n"
        "    device const float *prims [[buffer(2)]],\n"
        "    device const uint *bf_shell [[buffer(3)]],\n"
        "    device const uint *bf_comp [[buffer(4)]],\n"
        "    constant float *btab [[buffer(5)]],\n"
        "    device float *q_out [[buffer(6)]],\n"
        "    device atomic_uint *err_buf [[buffer(7)]],\n"
        "    constant uint &n_bf [[buffer(8)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint mu = gid.y;\n"
        "    uint nu = gid.x;\n"
        "    if (mu >= n_bf || nu >= n_bf || nu < mu) return;\n"
        "    if (atomic_load_explicit(err_buf, memory_order_relaxed) != 0u) return;\n"
        "    uint sa = bf_shell[mu], ca = bf_comp[mu];\n"
        "    uint sb = bf_shell[nu], cb = bf_comp[nu];\n"
        "    float v = eval_eri_bf_gpu(sa, ca, sb, cb, sa, ca, sb, cb,\n"
        "                              sgeom, smeta, prims, btab);\n"
        "    if (!isfinite(v)) {\n"
        "        atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "        v = 0.0f;\n"
        "    }\n"
        "    float qv = v > 0.0f ? sqrt(v) : 0.0f;\n"
        "    q_out[mu * n_bf + nu] = qv;\n"
        "    q_out[nu * n_bf + mu] = qv;\n"
        "}\n"
        "\n"
        "kernel void chem_eri_batch_f32(\n"
        "    device const float *sgeom [[buffer(0)]],\n"
        "    device const uint *smeta [[buffer(1)]],\n"
        "    device const float *prims [[buffer(2)]],\n"
        "    device const uint *bf_shell [[buffer(3)]],\n"
        "    device const uint *bf_comp [[buffer(4)]],\n"
        "    device const float *q_mat [[buffer(5)]],\n"
        "    device const uint *quartets [[buffer(6)]],\n"
        "    constant float *btab [[buffer(7)]],\n"
        "    device float *eri_out [[buffer(8)]],\n"
        "    device atomic_uint *err_buf [[buffer(9)]],\n"
        "    constant GpuEriP &P [[buffer(10)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.q_count) return;\n"
        "    uint q = P.q_start + gid;\n"
        "    uint mu = quartets[4u * q + 0u];\n"
        "    uint nu = quartets[4u * q + 1u];\n"
        "    uint lam = quartets[4u * q + 2u];\n"
        "    uint sig = quartets[4u * q + 3u];\n"
        "    if (mu >= P.n_bf || nu >= P.n_bf || lam >= P.n_bf || sig >= P.n_bf) {\n"
        "        atomic_fetch_or_explicit(err_buf, 2u, memory_order_relaxed);\n"
        "        eri_out[q] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    if (atomic_load_explicit(err_buf, memory_order_relaxed) != 0u) return;\n"
        "    if (P.use_schwarz != 0u &&\n"
        "        q_mat[mu * P.n_bf + nu] * q_mat[lam * P.n_bf + sig] < P.schwarz_tol) {\n"
        "        eri_out[q] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    float val = eval_eri_bf_gpu(bf_shell[mu], bf_comp[mu],\n"
        "                                bf_shell[nu], bf_comp[nu],\n"
        "                                bf_shell[lam], bf_comp[lam],\n"
        "                                bf_shell[sig], bf_comp[sig],\n"
        "                                sgeom, smeta, prims, btab);\n"
        "    if (!isfinite(val)) {\n"
        "        atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    eri_out[q] = val;\n"
        "}\n"
        "\n"
    ;
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source (Part 2: Fock, GEMM, SYEV, RHF-SCF, DFT XC)
// ---------------------------------------------------------------------------

static NSString *chem_metal_source_part2(void)
{
    return @
        "// ---------------------------------------------------------------------------\n"
        "// Pillar 3: GPU-Side Pair Compaction & Simdgroup Direct J/K Fock Build\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "// Single-TG compaction of Schwarz Q[n_bf, n_bf] into sym_pairs, sym_map,\n"
        "// row_off, row_nbr, row_pidx, row_q, and counts_out[0]=n_sym, [1]=total_pp.\n"
        "kernel void chem_fock_compact_pairs(\n"
        "    device const float *q_mat [[buffer(0)]],\n"
        "    device const uint *bf_shell [[buffer(1)]],\n"
        "    device const uint *bf_comp [[buffer(2)]],\n"
        "    device const uint *shell_meta [[buffer(3)]],\n"
        "    device GpuBfPair *sym_pairs [[buffer(4)]],\n"
        "    device uint *sym_map [[buffer(5)]],\n"
        "    device uint *row_off [[buffer(6)]],\n"
        "    device ushort *row_nbr [[buffer(7)]],\n"
        "    device uint *row_pidx [[buffer(8)]],\n"
        "    device float *row_q [[buffer(9)]],\n"
        "    device uint *row_cur [[buffer(10)]],\n"
        "    device uint *counts_out [[buffer(11)]],\n"
        "    device atomic_uint *err_buf [[buffer(12)]],\n"
        "    constant GpuFockP &P [[buffer(13)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float tg_qmax[256];\n"
        "    uint n = P.n_bf;\n"
        "    if (atomic_load_explicit(err_buf, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) {\n"
        "            counts_out[0] = 0u;\n"
        "            counts_out[1] = 0u;\n"
        "            counts_out[2] = 0u;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float lmax = 0.0f;\n"
        "    uint nn = n * n;\n"
        "    for (uint i = tid; i < nn; i += 256u) {\n"
        "        float q = q_mat[i];\n"
        "        if (q > lmax) lmax = q;\n"
        "        sym_map[i] = 0xFFFFFFFFu;\n"
        "    }\n"
        "    tg_qmax[tid] = lmax;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) tg_qmax[tid] = max(tg_qmax[tid], tg_qmax[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float qmax = tg_qmax[0];\n"
        "\n"
        "    if (tid == 0u) {\n"
        "        for (uint mu = 0u; mu <= n; mu++) row_off[mu] = 0u;\n"
        "        uint n_sym = 0u;\n"
        "        uint p_off = 0u;\n"
        "        for (uint mu = 0u; mu < n; mu++) {\n"
        "            uint sa = bf_shell[mu];\n"
        "            uint ca = bf_comp[mu];\n"
        "            uint la = shell_meta[4u * sa + 0u];\n"
        "            uint nap = shell_meta[4u * sa + 2u];\n"
        "            for (uint nu = mu; nu < n; nu++) {\n"
        "                float qv = q_mat[mu * n + nu];\n"
        "                if (P.schwarz_tol > 0.0f && qv * qmax < P.schwarz_tol) continue;\n"
        "                uint sb = bf_shell[nu];\n"
        "                uint cb = bf_comp[nu];\n"
        "                uint lb = shell_meta[4u * sb + 0u];\n"
        "                uint nbp = shell_meta[4u * sb + 2u];\n"
        "                uint pp_cnt = nap * nbp;\n"
        "                GpuBfPair bp;\n"
        "                bp.a = ushort(mu);\n"
        "                bp.b = ushort(nu);\n"
        "                bp.lx = uchar(k_clx[la][ca] + k_clx[lb][cb]);\n"
        "                bp.ly = uchar(k_cly[la][ca] + k_cly[lb][cb]);\n"
        "                bp.lz = uchar(k_clz[la][ca] + k_clz[lb][cb]);\n"
        "                bp.pad0 = 0u;\n"
        "                bp.n_prim = ushort(pp_cnt);\n"
        "                bp.pad1 = 0u;\n"
        "                bp.prim_off = p_off;\n"
        "                bp.q_bound = qv;\n"
        "                bp.ncart_ab = k_cnorm[la][ca] * k_cnorm[lb][cb];\n"
        "                sym_pairs[n_sym] = bp;\n"
        "                sym_map[mu * n + nu] = n_sym;\n"
        "                sym_map[nu * n + mu] = n_sym;\n"
        "                row_off[mu + 1u]++;\n"
        "                if (nu != mu) row_off[nu + 1u]++;\n"
        "                p_off += pp_cnt;\n"
        "                n_sym++;\n"
        "            }\n"
        "        }\n"
        "        for (uint mu = 0u; mu < n; mu++) row_off[mu + 1u] += row_off[mu];\n"
        "        // Second pass fills row_nbr, row_pidx, row_q using row_off as cursor\n"
        "        // then restores row_off.\n"
        "        for (uint mu = 0u; mu < n; mu++) row_cur[mu] = row_off[mu];\n"
        "        for (uint i = 0u; i < n_sym; i++) {\n"
        "            uint mu = uint(sym_pairs[i].a);\n"
        "            uint nu = uint(sym_pairs[i].b);\n"
        "            float qv = sym_pairs[i].q_bound;\n"
        "            uint dm = row_cur[mu]++;\n"
        "            row_nbr[dm] = ushort(nu);\n"
        "            row_pidx[dm] = i;\n"
        "            row_q[dm] = qv;\n"
        "            if (nu != mu) {\n"
        "                uint dn = row_cur[nu]++;\n"
        "                row_nbr[dn] = ushort(mu);\n"
        "                row_pidx[dn] = i;\n"
        "                row_q[dn] = qv;\n"
        "            }\n"
        "        }\n"
        "        counts_out[0] = n_sym;\n"
        "        counts_out[1] = p_off;\n"
        "        counts_out[2] = row_off[n];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Parallel primitive-pair precomputation across all significant sym_pairs.\n"
        "kernel void chem_fock_fill_prims(\n"
        "    device const float *sgeom [[buffer(0)]],\n"
        "    device const uint *smeta [[buffer(1)]],\n"
        "    device const float *prims [[buffer(2)]],\n"
        "    device const uint *bf_shell [[buffer(3)]],\n"
        "    device const uint *bf_comp [[buffer(4)]],\n"
        "    device GpuBfPair *sym_pairs [[buffer(5)]],\n"
        "    device const uint *counts_in [[buffer(6)]],\n"
        "    device GpuPairPrim *pp_out [[buffer(7)]],\n"
        "    device atomic_uint *err_buf [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(err_buf, memory_order_relaxed) != 0u) return;\n"
        "    uint n_sym = counts_in[0];\n"
        "    if (gid >= n_sym) return;\n"
        "    GpuBfPair bp = sym_pairs[gid];\n"
        "    uint mu = uint(bp.a), nu = uint(bp.b);\n"
        "    uint sa = bf_shell[mu], ca = bf_comp[mu];\n"
        "    uint sb = bf_shell[nu], cb = bf_comp[nu];\n"
        "    uint la = smeta[4u * sa + 0u], pa_off = smeta[4u * sa + 1u], na_p = smeta[4u * sa + 2u];\n"
        "    uint lb = smeta[4u * sb + 0u], pb_off = smeta[4u * sb + 1u], nb_p = smeta[4u * sb + 2u];\n"
        "\n"
        "    uint lxa = k_clx[la][ca], lya = k_cly[la][ca], lza = k_clz[la][ca];\n"
        "    uint lxb = k_clx[lb][cb], lyb = k_cly[lb][cb], lzb = k_clz[lb][cb];\n"
        "    uint lx = uint(bp.lx), ly = uint(bp.ly), lz = uint(bp.lz);\n"
        "\n"
        "    float ax = sgeom[4u * sa + 0u], ay = sgeom[4u * sa + 1u], az = sgeom[4u * sa + 2u];\n"
        "    float bx = sgeom[4u * sb + 0u], by = sgeom[4u * sb + 1u], bz = sgeom[4u * sb + 2u];\n"
        "    float r2 = (ax - bx) * (ax - bx) + (ay - by) * (ay - by) + (az - bz) * (az - bz);\n"
        "\n"
        "    uint dst = bp.prim_off;\n"
        "    for (uint ip = 0u; ip < na_p; ip++) {\n"
        "        float al = prims[2u * (pa_off + ip) + 0u];\n"
        "        float c_a = prims[2u * (pa_off + ip) + 1u];\n"
        "        for (uint jp = 0u; jp < nb_p; jp++) {\n"
        "            float be = prims[2u * (pb_off + jp) + 0u];\n"
        "            float c_b = prims[2u * (pb_off + jp) + 1u];\n"
        "            float g = al + be;\n"
        "            float inv_g = 1.0f / g;\n"
        "            float mr2 = (al * be * inv_g) * r2;\n"
        "            if (mr2 > 28.0f) continue;\n"
        "            float cck = c_a * c_b * exp(-mr2);\n"
        "            if (cck == 0.0f) continue;\n"
        "            float px = (ax == bx) ? ax : ((al * ax + be * bx) * inv_g);\n"
        "            float py = (ay == by) ? ay : ((al * ay + be * by) * inv_g);\n"
        "            float pz = (az == bz) ? az : ((al * az + be * bz) * inv_g);\n"
        "            float fb = be * inv_g, fa = al * inv_g;\n"
        "            GpuPairPrim pp;\n"
        "            pp.gamma = g;\n"
        "            pp.px = px;\n"
        "            pp.py = py;\n"
        "            pp.pz = pz;\n"
        "            pp.cc_k = cck;\n"
        "            for (uint t = 0u; t < 5u; t++) {\n"
        "                pp.Ex[t] = 0.0f;\n"
        "                pp.Ey[t] = 0.0f;\n"
        "                pp.Ez[t] = 0.0f;\n"
        "            }\n"
        "            if (lx == 0u) pp.Ex[0] = 1.0f;\n"
        "            else {\n"
        "                float E[3][3][5];\n"
        "                build_e1d_gpu(lxa, lxb, fb * (bx - ax), -fa * (bx - ax), 0.5f * inv_g, E);\n"
        "                for (uint t = 0u; t <= lx; t++) pp.Ex[t] = E[lxa][lxb][t];\n"
        "            }\n"
        "            if (ly == 0u) pp.Ey[0] = 1.0f;\n"
        "            else {\n"
        "                float E[3][3][5];\n"
        "                build_e1d_gpu(lya, lyb, fb * (by - ay), -fa * (by - ay), 0.5f * inv_g, E);\n"
        "                for (uint u = 0u; u <= ly; u++) pp.Ey[u] = E[lya][lyb][u];\n"
        "            }\n"
        "            if (lz == 0u) pp.Ez[0] = 1.0f;\n"
        "            else {\n"
        "                float E[3][3][5];\n"
        "                build_e1d_gpu(lza, lzb, fb * (bz - az), -fa * (bz - az), 0.5f * inv_g, E);\n"
        "                for (uint v = 0u; v <= lz; v++) pp.Ez[v] = E[lza][lzb][v];\n"
        "            }\n"
        "            pp_out[dst++] = pp;\n"
        "        }\n"
        "    }\n"
        "    sym_pairs[gid].n_prim = ushort(dst - bp.prim_off);\n"
        "}\n"
        "\n"
        "kernel void chem_fock_update_psym(\n"
        "    device const float *density [[buffer(0)]],\n"
        "    device const GpuBfPair *sym_pairs [[buffer(1)]],\n"
        "    device const uint *counts_in [[buffer(2)]],\n"
        "    device float *p_sym [[buffer(3)]],\n"
        "    constant uint &n_bf [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint n_sym = counts_in[0];\n"
        "    if (gid >= n_sym) return;\n"
        "    GpuBfPair bp = sym_pairs[gid];\n"
        "    uint a = uint(bp.a), b = uint(bp.b);\n"
        "    p_sym[gid] = (a == b) ? density[a * n_bf + b]\n"
        "                          : (density[a * n_bf + b] + density[b * n_bf + a]);\n"
        "}\n"
        "\n"
        "static inline float eval_precomp_pair_gpu(\n"
        "    GpuBfPair pa, GpuBfPair pb, device const GpuPairPrim *pp_buf,\n"
        "    constant float *btab) {\n"
        "    uint na = uint(pa.n_prim), nb = uint(pb.n_prim);\n"
        "    uint tx_max = uint(pa.lx) + uint(pb.lx);\n"
        "    uint ty_max = uint(pa.ly) + uint(pb.ly);\n"
        "    uint tz_max = uint(pa.lz) + uint(pb.lz);\n"
        "    uint l_tot = tx_max + ty_max + tz_max;\n"
        "\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    if (l_tot == 0u) {\n"
        "        for (uint i = 0u; i < na; i++) {\n"
        "            GpuPairPrim bi = pp_buf[pa.prim_off + i];\n"
        "            if (bi.cc_k == 0.0f) continue;\n"
        "            for (uint j = 0u; j < nb; j++) {\n"
        "                GpuPairPrim kj = pp_buf[pb.prim_off + j];\n"
        "                if (kj.cc_k == 0.0f) continue;\n"
        "                float gsum = bi.gamma + kj.gamma;\n"
        "                float rho = (bi.gamma * kj.gamma) / gsum;\n"
        "                float pqx = bi.px - kj.px;\n"
        "                float pqy = bi.py - kj.py;\n"
        "                float pqz = bi.pz - kj.pz;\n"
        "                float T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);\n"
        "                float f0;\n"
        "                chem_boys_eval(0u, T, btab, &f0);\n"
        "                float pref = (CHEM_TWO_PI_5_2_F /\n"
        "                              (bi.gamma * kj.gamma * sqrt(gsum))) *\n"
        "                             (bi.cc_k * kj.cc_k);\n"
        "                acc = df_add_f(acc, pref * f0);\n"
        "            }\n"
        "        }\n"
        "        return (acc.x + acc.y) * (pa.ncart_ab * pb.ncart_ab);\n"
        "    }\n"
        "\n"
        "    for (uint i = 0u; i < na; i++) {\n"
        "        GpuPairPrim bi = pp_buf[pa.prim_off + i];\n"
        "        if (bi.cc_k == 0.0f) continue;\n"
        "        for (uint j = 0u; j < nb; j++) {\n"
        "            GpuPairPrim kj = pp_buf[pb.prim_off + j];\n"
        "            if (kj.cc_k == 0.0f) continue;\n"
        "            float gsum = bi.gamma + kj.gamma;\n"
        "            float rho = (bi.gamma * kj.gamma) / gsum;\n"
        "            float pqx = bi.px - kj.px;\n"
        "            float pqy = bi.py - kj.py;\n"
        "            float pqz = bi.pz - kj.pz;\n"
        "            float T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);\n"
        "            float F[9], r0[9];\n"
        "            chem_boys_eval(l_tot, T, btab, F);\n"
        "            float m2r = -2.0f * rho;\n"
        "            float pw = 1.0f;\n"
        "            for (uint m = 0u; m <= l_tot; m++) {\n"
        "                r0[m] = pw * F[m];\n"
        "                pw *= m2r;\n"
        "            }\n"
        "            float Wx[9], Wy[9], Wz[9];\n"
        "            for (uint t = 0u; t <= tx_max; t++) Wx[t] = 0.0f;\n"
        "            for (uint t = 0u; t <= uint(pa.lx); t++) {\n"
        "                for (uint tau = 0u; tau <= uint(pb.lx); tau++) {\n"
        "                    float sgn = (tau & 1u) ? -1.0f : 1.0f;\n"
        "                    Wx[t + tau] += bi.Ex[t] * sgn * kj.Ex[tau];\n"
        "                }\n"
        "            }\n"
        "            for (uint u = 0u; u <= ty_max; u++) Wy[u] = 0.0f;\n"
        "            for (uint u = 0u; u <= uint(pa.ly); u++) {\n"
        "                for (uint nu = 0u; nu <= uint(pb.ly); nu++) {\n"
        "                    float sgn = (nu & 1u) ? -1.0f : 1.0f;\n"
        "                    Wy[u + nu] += bi.Ey[u] * sgn * kj.Ey[nu];\n"
        "                }\n"
        "            }\n"
        "            for (uint v = 0u; v <= tz_max; v++) Wz[v] = 0.0f;\n"
        "            for (uint v = 0u; v <= uint(pa.lz); v++) {\n"
        "                for (uint phi = 0u; phi <= uint(pb.lz); phi++) {\n"
        "                    float sgn = (phi & 1u) ? -1.0f : 1.0f;\n"
        "                    Wz[v + phi] += bi.Ez[v] * sgn * kj.Ez[phi];\n"
        "                }\n"
        "            }\n"
        "            float b_buf[9], c_buf[9], val_z[1];\n"
        "            hermite_axis_contract_gpu(tx_max, ty_max + tz_max, pqx, Wx, r0, b_buf);\n"
        "            hermite_axis_contract_gpu(ty_max, tz_max, pqy, Wy, b_buf, c_buf);\n"
        "            hermite_axis_contract_gpu(tz_max, 0u, pqz, Wz, c_buf, val_z);\n"
        "            float pref = (CHEM_TWO_PI_5_2_F /\n"
        "                          (bi.gamma * kj.gamma * sqrt(gsum))) *\n"
        "                         (bi.cc_k * kj.cc_k);\n"
        "            acc = df_add_f(acc, pref * val_z[0]);\n"
        "        }\n"
        "    }\n"
        "    return (acc.x + acc.y) * (pa.ncart_ab * pb.ncart_ab);\n"
        "}\n"
        "\n"
        "static inline float eval_precomp_pair_sp_gpu(\n"
        "    GpuBfPair pa, GpuBfPair pb, device const GpuPairPrim *pp_buf,\n"
        "    constant float *btab) {\n"
        "    uint na = uint(pa.n_prim), nb = uint(pb.n_prim);\n"
        "    uint lx_a = uint(pa.lx), ly_a = uint(pa.ly), lz_a = uint(pa.lz);\n"
        "    uint lx_b = uint(pb.lx), ly_b = uint(pb.ly), lz_b = uint(pb.lz);\n"
        "    uint l_tot = lx_a + lx_b + ly_a + ly_b + lz_a + lz_b;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    if (l_tot == 0u) {\n"
        "        for (uint i = 0u; i < na; i++) {\n"
        "            GpuPairPrim bi = pp_buf[pa.prim_off + i];\n"
        "            if (bi.cc_k == 0.0f) continue;\n"
        "            for (uint j = 0u; j < nb; j++) {\n"
        "                GpuPairPrim kj = pp_buf[pb.prim_off + j];\n"
        "                if (kj.cc_k == 0.0f) continue;\n"
        "                float gsum = bi.gamma + kj.gamma;\n"
        "                float rho = (bi.gamma * kj.gamma) / gsum;\n"
        "                float pqx = bi.px - kj.px, pqy = bi.py - kj.py, pqz = bi.pz - kj.pz;\n"
        "                float T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);\n"
        "                float f0, f1, f2, f3, f4;\n"
        "                chem_boys_eval_le4(0u, T, btab, f0, f1, f2, f3, f4);\n"
        "                float pref = (CHEM_TWO_PI_5_2_F / (bi.gamma * kj.gamma * sqrt(gsum))) *\n"
        "                             (bi.cc_k * kj.cc_k);\n"
        "                acc = df_add_f(acc, pref * f0);\n"
        "            }\n"
        "        }\n"
        "        return (acc.x + acc.y) * (pa.ncart_ab * pb.ncart_ab);\n"
        "    }\n"
        "    for (uint i = 0u; i < na; i++) {\n"
        "        GpuPairPrim bi = pp_buf[pa.prim_off + i];\n"
        "        if (bi.cc_k == 0.0f) continue;\n"
        "        float ex0 = bi.Ex[0], ex1 = (lx_a >= 1u) ? bi.Ex[1] : 0.0f, ex2 = (lx_a >= 2u) ? bi.Ex[2] : 0.0f;\n"
        "        float ey0 = bi.Ey[0], ey1 = (ly_a >= 1u) ? bi.Ey[1] : 0.0f, ey2 = (ly_a >= 2u) ? bi.Ey[2] : 0.0f;\n"
        "        float ez0 = bi.Ez[0], ez1 = (lz_a >= 1u) ? bi.Ez[1] : 0.0f, ez2 = (lz_a >= 2u) ? bi.Ez[2] : 0.0f;\n"
        "        for (uint j = 0u; j < nb; j++) {\n"
        "            GpuPairPrim kj = pp_buf[pb.prim_off + j];\n"
        "            if (kj.cc_k == 0.0f) continue;\n"
        "            float gsum = bi.gamma + kj.gamma;\n"
        "            float rho = (bi.gamma * kj.gamma) / gsum;\n"
        "            float pqx = bi.px - kj.px, pqy = bi.py - kj.py, pqz = bi.pz - kj.pz;\n"
        "            float T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);\n"
        "            float f0, f1, f2, f3, f4;\n"
        "            chem_boys_eval_le4(l_tot, T, btab, f0, f1, f2, f3, f4);\n"
        "            float m2r = -2.0f * rho;\n"
        "            float p2 = m2r * m2r;\n"
        "            float r0 = f0, r1 = m2r * f1, r2 = p2 * f2, r3 = (p2 * m2r) * f3, r4 = (p2 * p2) * f4;\n"
        "            float fx0 = kj.Ex[0], fx1 = (lx_b >= 1u) ? -kj.Ex[1] : 0.0f, fx2 = (lx_b >= 2u) ? kj.Ex[2] : 0.0f;\n"
        "            float fy0 = kj.Ey[0], fy1 = (ly_b >= 1u) ? -kj.Ey[1] : 0.0f, fy2 = (ly_b >= 2u) ? kj.Ey[2] : 0.0f;\n"
        "            float fz0 = kj.Ez[0], fz1 = (lz_b >= 1u) ? -kj.Ez[1] : 0.0f, fz2 = (lz_b >= 2u) ? kj.Ez[2] : 0.0f;\n"
        "            float val = eval_eri_le4_gpu(\n"
        "                r0, r1, r2, r3, r4, pqx, pqy, pqz,\n"
        "                ex0 * fx0, fma(ex1, fx0, ex0 * fx1), fma(ex2, fx0, fma(ex1, fx1, ex0 * fx2)), fma(ex2, fx1, ex1 * fx2), ex2 * fx2,\n"
        "                ey0 * fy0, fma(ey1, fy0, ey0 * fy1), fma(ey2, fy0, fma(ey1, fy1, ey0 * fy2)), fma(ey2, fy1, ey1 * fy2), ey2 * fy2,\n"
        "                ez0 * fz0, fma(ez1, fz0, ez0 * fz1), fma(ez2, fz0, fma(ez1, fz1, ez0 * fz2)), fma(ez2, fz1, ez1 * fz2), ez2 * fz2);\n"
        "            float pref = (CHEM_TWO_PI_5_2_F / (bi.gamma * kj.gamma * sqrt(gsum))) *\n"
        "                         (bi.cc_k * kj.cc_k);\n"
        "            acc = df_add_f(acc, pref * val);\n"
        "        }\n"
        "    }\n"
        "    return (acc.x + acc.y) * (pa.ncart_ab * pb.ncart_ab);\n"
        "}\n"
        "\n"
        "kernel void chem_eri_precomp_sp_f32(\n"
        "    device const GpuBfPair *sym_pairs [[buffer(0)]],\n"
        "    device const GpuPairPrim *pp_buf [[buffer(1)]],\n"
        "    device const uint *sym_map [[buffer(2)]],\n"
        "    device const uint *quartets [[buffer(3)]],\n"
        "    constant float *btab [[buffer(4)]],\n"
        "    device float *eri_out [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]],\n"
        "    constant GpuEriP &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.q_count) return;\n"
        "    uint q = P.q_start + gid;\n"
        "    uint a = quartets[4u * q + 0u], b = quartets[4u * q + 1u];\n"
        "    uint c = quartets[4u * q + 2u], d = quartets[4u * q + 3u];\n"
        "    if (a >= P.n_bf || b >= P.n_bf || c >= P.n_bf || d >= P.n_bf) {\n"
        "        atomic_fetch_or_explicit(err_buf, 2u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    uint ia = sym_map[a * P.n_bf + b];\n"
        "    uint ib = sym_map[c * P.n_bf + d];\n"
        "    if (ia == 0xFFFFFFFFu || ib == 0xFFFFFFFFu) {\n"
        "        eri_out[q] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    GpuBfPair pab = sym_pairs[ia];\n"
        "    GpuBfPair pcd = sym_pairs[ib];\n"
        "    if (P.use_schwarz != 0u && pab.q_bound * pcd.q_bound < P.schwarz_tol) {\n"
        "        eri_out[q] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    float v = eval_precomp_pair_sp_gpu(pab, pcd, pp_buf, btab);\n"
        "    if (!isfinite(v)) atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "    eri_out[q] = v;\n"
        "}\n"
        "\n"
        "kernel void chem_eri_precomp_gen_f32(\n"
        "    device const GpuBfPair *sym_pairs [[buffer(0)]],\n"
        "    device const GpuPairPrim *pp_buf [[buffer(1)]],\n"
        "    device const uint *sym_map [[buffer(2)]],\n"
        "    device const uint *quartets [[buffer(3)]],\n"
        "    constant float *btab [[buffer(4)]],\n"
        "    device float *eri_out [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]],\n"
        "    constant GpuEriP &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.q_count) return;\n"
        "    uint q = P.q_start + gid;\n"
        "    uint a = quartets[4u * q + 0u], b = quartets[4u * q + 1u];\n"
        "    uint c = quartets[4u * q + 2u], d = quartets[4u * q + 3u];\n"
        "    if (a >= P.n_bf || b >= P.n_bf || c >= P.n_bf || d >= P.n_bf) {\n"
        "        atomic_fetch_or_explicit(err_buf, 2u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    uint ia = sym_map[a * P.n_bf + b];\n"
        "    uint ib = sym_map[c * P.n_bf + d];\n"
        "    if (ia == 0xFFFFFFFFu || ib == 0xFFFFFFFFu) {\n"
        "        eri_out[q] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    GpuBfPair pab = sym_pairs[ia];\n"
        "    GpuBfPair pcd = sym_pairs[ib];\n"
        "    if (P.use_schwarz != 0u && pab.q_bound * pcd.q_bound < P.schwarz_tol) {\n"
        "        eri_out[q] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    float v = eval_precomp_pair_gpu(pab, pcd, pp_buf, btab);\n"
        "    if (!isfinite(v)) atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "    eri_out[q] = v;\n"
        "}\n"
        "\n"
        "// Zero-stack-spill 1-simdgroup-per-pair direct J/K Fock kernel for s/p shells.\n"
        "kernel void chem_fock_jk_sg_sp_f32(\n"
        "    device const float *density [[buffer(0)]],\n"
        "    device const float *p_sym [[buffer(1)]],\n"
        "    device const GpuBfPair *sym_pairs [[buffer(2)]],\n"
        "    device const GpuPairPrim *pp_buf [[buffer(3)]],\n"
        "    device const uint *sym_map [[buffer(4)]],\n"
        "    device const uint *row_off [[buffer(5)]],\n"
        "    device const ushort *row_nbr [[buffer(6)]],\n"
        "    device const uint *row_pidx [[buffer(7)]],\n"
        "    device const float *row_q [[buffer(8)]],\n"
        "    device const uint *counts_in [[buffer(9)]],\n"
        "    constant float *btab [[buffer(10)]],\n"
        "    device float *j_out [[buffer(11)]],\n"
        "    device float *k_out [[buffer(12)]],\n"
        "    device atomic_uint *err_buf [[buffer(13)]],\n"
        "    constant GpuFockP &P [[buffer(14)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_lid [[thread_index_in_simdgroup]]) {\n"
        "    uint err_v = 0u;\n"
        "    if (sg_lid == 0u) err_v = atomic_load_explicit(err_buf, memory_order_relaxed);\n"
        "    if (simd_broadcast(err_v, 0u) != 0u) return;\n"
        "    uint n = P.n_bf;\n"
        "    uint rows = P.row_end - P.row_start;\n"
        "    uint total_pairs = rows * n - (rows * (2u * P.row_start + rows - 1u)) / 2u;\n"
        "    uint pair_idx = tg_id * 8u + sg_id;\n"
        "    if (pair_idx >= total_pairs) return;\n"
        "    uint off0 = (P.row_start > 0u)\n"
        "                    ? (P.row_start * n - (P.row_start * (P.row_start - 1u)) / 2u)\n"
        "                    : 0u;\n"
        "    uint gidx = off0 + pair_idx;\n"
        "    float b_lin = float(2u * n + 1u);\n"
        "    float disc = max(0.0f, b_lin * b_lin - 8.0f * float(gidx));\n"
        "    uint mu = uint(0.5f * (b_lin - sqrt(disc)));\n"
        "    if (mu >= n) mu = n - 1u;\n"
        "    while (mu > 0u && mu * n - (mu * (mu - 1u)) / 2u > gidx) mu--;\n"
        "    while (mu + 1u < n && (mu + 1u) * n - ((mu + 1u) * mu) / 2u <= gidx) mu++;\n"
        "    uint row_base = mu * n - (mu * (mu - 1u)) / 2u;\n"
        "    uint nu = mu + (gidx - row_base);\n"
        "    uint n_sym = counts_in[0];\n"
        "    float tol = P.schwarz_tol;\n"
        "\n"
        "    float2 j_acc = float2(0.0f, 0.0f);\n"
        "    if (P.do_j != 0u) {\n"
        "        uint bra_idx = sym_map[mu * n + nu];\n"
        "        if (bra_idx != 0xFFFFFFFFu) {\n"
        "            GpuBfPair pab = sym_pairs[bra_idx];\n"
        "            float q_ab = pab.q_bound;\n"
        "            for (uint ki = sg_lid; ki < n_sym; ki += 32u) {\n"
        "                float pv = p_sym[ki];\n"
        "                if (pv == 0.0f) continue;\n"
        "                GpuBfPair pcd = sym_pairs[ki];\n"
        "                float qp = q_ab * pcd.q_bound;\n"
        "                if (tol > 0.0f && (qp < tol || qp * fabs(pv) < tol)) continue;\n"
        "                float eri = eval_precomp_pair_sp_gpu(pab, pcd, pp_buf, btab);\n"
        "                j_acc = df_add_f(j_acc, eri * pv);\n"
        "            }\n"
        "        }\n"
        "        j_acc = simd_df_sum(j_acc);\n"
        "    }\n"
        "    float2 k_acc = float2(0.0f, 0.0f);\n"
        "    if (P.do_k != 0u) {\n"
        "        uint rb_mu = row_off[mu], re_mu = row_off[mu + 1u];\n"
        "        uint rb_nu = row_off[nu], re_nu = row_off[nu + 1u];\n"
        "        uint cnt_mu = re_mu - rb_mu;\n"
        "        uint cnt_nu = re_nu - rb_nu;\n"
        "        uint prod = cnt_mu * cnt_nu;\n"
        "        for (uint idx = sg_lid; idx < prod; idx += 32u) {\n"
        "            uint ia = rb_mu + (idx / cnt_nu);\n"
        "            uint ib = rb_nu + (idx % cnt_nu);\n"
        "            uint lam = uint(row_nbr[ia]);\n"
        "            uint sig = uint(row_nbr[ib]);\n"
        "            float pv = density[lam * n + sig];\n"
        "            if (pv == 0.0f) continue;\n"
        "            float qp = row_q[ia] * row_q[ib];\n"
        "            if (tol > 0.0f && (qp < tol || qp * fabs(pv) < tol)) continue;\n"
        "            GpuBfPair pml = sym_pairs[row_pidx[ia]];\n"
        "            GpuBfPair pns = sym_pairs[row_pidx[ib]];\n"
        "            float eri = eval_precomp_pair_sp_gpu(pml, pns, pp_buf, btab);\n"
        "            k_acc = df_add_f(k_acc, eri * pv);\n"
        "        }\n"
        "        k_acc = simd_df_sum(k_acc);\n"
        "    }\n"
        "    if (sg_lid == 0u) {\n"
        "        uint le = 0u;\n"
        "        uint up = mu * n + nu;\n"
        "        uint lo = nu * n + mu;\n"
        "        if (P.do_j != 0u) {\n"
        "            float jv = j_acc.x + j_acc.y;\n"
        "            if (!isfinite(jv)) le |= 1u;\n"
        "            j_out[up] = jv;\n"
        "            if (P.mirror_lower != 0u && nu > mu) j_out[lo] = jv;\n"
        "        }\n"
        "        if (P.do_k != 0u) {\n"
        "            float kv = k_acc.x + k_acc.y;\n"
        "            if (!isfinite(kv)) le |= 1u;\n"
        "            k_out[up] = kv;\n"
        "            if (P.mirror_lower != 0u && nu > mu) k_out[lo] = kv;\n"
        "        }\n"
        "        if (le != 0u) atomic_fetch_or_explicit(err_buf, le, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 simdgroup (32 threads) per upper-triangle output pair (mu, nu) with\n"
        "// mu in [row_start, row_end) and nu >= mu. TG size = 256 (8 simdgroups/TG).\n"
        "kernel void chem_fock_jk_sg_f32(\n"
        "    device const float *density [[buffer(0)]],\n"
        "    device const float *p_sym [[buffer(1)]],\n"
        "    device const GpuBfPair *sym_pairs [[buffer(2)]],\n"
        "    device const GpuPairPrim *pp_buf [[buffer(3)]],\n"
        "    device const uint *sym_map [[buffer(4)]],\n"
        "    device const uint *row_off [[buffer(5)]],\n"
        "    device const ushort *row_nbr [[buffer(6)]],\n"
        "    device const uint *row_pidx [[buffer(7)]],\n"
        "    device const float *row_q [[buffer(8)]],\n"
        "    device const uint *counts_in [[buffer(9)]],\n"
        "    constant float *btab [[buffer(10)]],\n"
        "    device float *j_out [[buffer(11)]],\n"
        "    device float *k_out [[buffer(12)]],\n"
        "    device atomic_uint *err_buf [[buffer(13)]],\n"
        "    constant GpuFockP &P [[buffer(14)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_lid [[thread_index_in_simdgroup]]) {\n"
        "    uint err_v = 0u;\n"
        "    if (sg_lid == 0u) err_v = atomic_load_explicit(err_buf, memory_order_relaxed);\n"
        "    if (simd_broadcast(err_v, 0u) != 0u) return;\n"
        "    uint n = P.n_bf;\n"
        "    // Map linear upper-triangle pair index inside rows [row_start, row_end).\n"
        "    uint rows = P.row_end - P.row_start;\n"
        "    // Total pairs in rows [row_start, row_end): sum_{r=row_start}^{row_end-1} (n - r)\n"
        "    uint total_pairs = rows * n - (rows * (2u * P.row_start + rows - 1u)) / 2u;\n"
        "    uint pair_idx = tg_id * 8u + sg_id;\n"
        "    if (pair_idx >= total_pairs) return;\n"
        "\n"
        "    // Decode (mu, nu) from pair_idx via exact integer arithmetic (n <= 4096).\n"
        "    uint off0 = (P.row_start > 0u)\n"
        "                    ? (P.row_start * n - (P.row_start * (P.row_start - 1u)) / 2u)\n"
        "                    : 0u;\n"
        "    uint gidx = off0 + pair_idx;\n"
        "    // Row mu satisfies mu*n - mu*(mu-1)/2 <= gidx < (mu+1)*n - mu*(mu+1)/2.\n"
        "    float b_lin = float(2u * n + 1u);\n"
        "    float disc = max(0.0f, b_lin * b_lin - 8.0f * float(gidx));\n"
        "    uint mu = uint(0.5f * (b_lin - sqrt(disc)));\n"
        "    if (mu >= n) mu = n - 1u;\n"
        "    while (mu > 0u && mu * n - (mu * (mu - 1u)) / 2u > gidx) mu--;\n"
        "    while (mu + 1u < n && (mu + 1u) * n - ((mu + 1u) * mu) / 2u <= gidx) mu++;\n"
        "    uint row_base = mu * n - (mu * (mu - 1u)) / 2u;\n"
        "    uint nu = mu + (gidx - row_base);\n"
        "\n"
        "    uint n_sym = counts_in[0];\n"
        "    float tol = P.schwarz_tol;\n"
        "\n"
        "    float2 j_acc = float2(0.0f, 0.0f);\n"
        "    if (P.do_j != 0u) {\n"
        "        uint bra_idx = sym_map[mu * n + nu];\n"
        "        if (bra_idx != 0xFFFFFFFFu) {\n"
        "            GpuBfPair pab = sym_pairs[bra_idx];\n"
        "            float q_ab = pab.q_bound;\n"
        "            for (uint ki = sg_lid; ki < n_sym; ki += 32u) {\n"
        "                float pv = p_sym[ki];\n"
        "                if (pv == 0.0f) continue;\n"
        "                GpuBfPair pcd = sym_pairs[ki];\n"
        "                float qp = q_ab * pcd.q_bound;\n"
        "                if (tol > 0.0f && (qp < tol || qp * fabs(pv) < tol)) continue;\n"
        "                float eri = eval_precomp_pair_gpu(pab, pcd, pp_buf, btab);\n"
        "                j_acc = df_add_f(j_acc, eri * pv);\n"
        "            }\n"
        "        }\n"
        "        j_acc = simd_df_sum(j_acc);\n"
        "    }\n"
        "\n"
        "    float2 k_acc = float2(0.0f, 0.0f);\n"
        "    if (P.do_k != 0u) {\n"
        "        uint rb_mu = row_off[mu], re_mu = row_off[mu + 1u];\n"
        "        uint rb_nu = row_off[nu], re_nu = row_off[nu + 1u];\n"
        "        uint cnt_mu = re_mu - rb_mu;\n"
        "        uint cnt_nu = re_nu - rb_nu;\n"
        "        uint prod = cnt_mu * cnt_nu;\n"
        "        for (uint idx = sg_lid; idx < prod; idx += 32u) {\n"
        "            uint ia = rb_mu + (idx / cnt_nu);\n"
        "            uint ib = rb_nu + (idx % cnt_nu);\n"
        "            uint lam = uint(row_nbr[ia]);\n"
        "            uint sig = uint(row_nbr[ib]);\n"
        "            float pv = density[lam * n + sig];\n"
        "            if (pv == 0.0f) continue;\n"
        "            float qp = row_q[ia] * row_q[ib];\n"
        "            if (tol > 0.0f && (qp < tol || qp * fabs(pv) < tol)) continue;\n"
        "            GpuBfPair pml = sym_pairs[row_pidx[ia]];\n"
        "            GpuBfPair pns = sym_pairs[row_pidx[ib]];\n"
        "            float eri = eval_precomp_pair_gpu(pml, pns, pp_buf, btab);\n"
        "            k_acc = df_add_f(k_acc, eri * pv);\n"
        "        }\n"
        "        k_acc = simd_df_sum(k_acc);\n"
        "    }\n"
        "\n"
        "    if (sg_lid == 0u) {\n"
        "        uint le = 0u;\n"
        "        uint up = mu * n + nu;\n"
        "        uint lo = nu * n + mu;\n"
        "        if (P.do_j != 0u) {\n"
        "            float jv = j_acc.x + j_acc.y;\n"
        "            if (!isfinite(jv)) le |= 1u;\n"
        "            j_out[up] = jv;\n"
        "            if (P.mirror_lower != 0u && nu > mu) j_out[lo] = jv;\n"
        "        }\n"
        "        if (P.do_k != 0u) {\n"
        "            float kv = k_acc.x + k_acc.y;\n"
        "            if (!isfinite(kv)) le |= 1u;\n"
        "            k_out[up] = kv;\n"
        "            if (P.mirror_lower != 0u && nu > mu) k_out[lo] = kv;\n"
        "        }\n"
        "        if (le != 0u) atomic_fetch_or_explicit(err_buf, le, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// High-Speed 32x32 simdgroup_float8x8 MMA GEMM (4-Byte Offset Safe)\n"
        "// ---------------------------------------------------------------------------\n"
        "// Supports C = op(A) * B (trans_a=0: A[M,K], trans_a=1: A[K,M]), optional\n"
        "// C += ... when accum != 0. TG = 128 threads (4 simdgroups, 2x2 of 16x16).\n"
        "kernel void chem_sgemm_f32(\n"
        "    device const float *A [[buffer(0)]],\n"
        "    device const float *B [[buffer(1)]],\n"
        "    device float *C [[buffer(2)]],\n"
        "    constant GpuGemmP &P [[buffer(3)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float As[32][20];\n"
        "    threadgroup float Bs[16][36];\n"
        "    threadgroup float Cs[32][36];\n"
        "\n"
        "    uint m0 = tgid.y * 32u;\n"
        "    uint n0 = tgid.x * 32u;\n"
        "    uint sg_m = (sg_id >> 1u) * 16u;\n"
        "    uint sg_n = (sg_id & 1u) * 16u;\n"
        "\n"
        "    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "\n"
        "    for (uint k0 = 0u; k0 < P.K; k0 += 16u) {\n"
        "        // Load A tile [32, 16] cooperatively (512 floats / 128 threads = 4/th).\n"
        "        for (uint idx = tid; idx < 512u; idx += 128u) {\n"
        "            uint r = idx >> 4u;\n"
        "            uint c = idx & 15u;\n"
        "            uint gm = m0 + r;\n"
        "            uint gk = k0 + c;\n"
        "            float v = 0.0f;\n"
        "            if (gm < P.M && gk < P.K) {\n"
        "                v = (P.trans_a != 0u) ? A[gk * P.M + gm] : A[gm * P.K + gk];\n"
        "            }\n"
        "            As[r][c] = v;\n"
        "        }\n"
        "        // Load B tile [16, 32] cooperatively (512 floats / 128 threads = 4/th).\n"
        "        for (uint idx = tid; idx < 512u; idx += 128u) {\n"
        "            uint r = idx >> 5u;\n"
        "            uint c = idx & 31u;\n"
        "            uint gk = k0 + r;\n"
        "            uint gn = n0 + c;\n"
        "            Bs[r][c] = (gk < P.K && gn < P.N) ? B[gk * P.N + gn] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, b0, b1;\n"
        "            simdgroup_load(a0, &As[sg_m][kk], 20u);\n"
        "            simdgroup_load(a1, &As[sg_m + 8u][kk], 20u);\n"
        "            simdgroup_load(b0, &Bs[kk][sg_n], 36u);\n"
        "            simdgroup_load(b1, &Bs[kk][sg_n + 8u], 36u);\n"
        "            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
        "            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
        "            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
        "            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    simdgroup_store(acc00, &Cs[sg_m][sg_n], 36u);\n"
        "    simdgroup_store(acc01, &Cs[sg_m][sg_n + 8u], 36u);\n"
        "    simdgroup_store(acc10, &Cs[sg_m + 8u][sg_n], 36u);\n"
        "    simdgroup_store(acc11, &Cs[sg_m + 8u][sg_n + 8u], 36u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "        uint r = idx >> 5u;\n"
        "        uint c = idx & 31u;\n"
        "        uint gm = m0 + r;\n"
        "        uint gn = n0 + c;\n"
        "        if (gm < P.M && gn < P.N) {\n"
        "            uint pos = gm * P.N + gn;\n"
        "            if (P.accum != 0u) C[pos] += Cs[r][c];\n"
        "            else C[pos] = Cs[r][c];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Pillar 4: Single-CB Symmetric Eigensolver (Householder + Implicit QL)\n"
        "// & RHF-SCF + Pulay DIIS Kernels\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "// 1-TG (256 threads) 48-bit Householder + implicit QL symmetric eigensolver (N <= 512).\n"
        "// Input: symmetric A[N, N] in device memory (overwritten with orthonormal\n"
        "// eigenvectors in columns). Output: ascending eigenvalues w[N].\n"
        "// Scratch: QT[N, N] device buffer storing transposed Q during QL rotations.\n"
        "kernel void chem_syev_ql_f32(\n"
        "    device float *A [[buffer(0)]],\n"
        "    device float *QT [[buffer(1)]],\n"
        "    device float *w_out [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant uint &n_bf [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 tg_d[512];\n"
        "    threadgroup float2 tg_e[512];\n"
        "    threadgroup float tg_v[512];\n"
        "    threadgroup float tg_p[512];\n"
        "    threadgroup float tg_red[256];\n"
        "    threadgroup float2 tg_red2[256];\n"
        "    threadgroup float2 tg_sc2[6]; // 0:g/tau, 1:s, 2:c, 3:p\n"
        "    threadgroup uint tg_scu[4];   // 0:m, 1:early_break\n"
        "    threadgroup uint tg_perm[512];\n"
        "\n"
        "    if (atomic_load_explicit(err_buf, memory_order_relaxed) != 0u) return;\n"
        "    uint n = n_bf;\n"
        "    if (n == 1u) {\n"
        "        if (tid == 0u) {\n"
        "            float v = A[0];\n"
        "            if (!isfinite(v)) atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "            w_out[0] = v;\n"
        "            A[0] = 1.0f;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 1. Householder tridiagonalization of symmetric A[0..n-1, 0..n-1]:\n"
        "    for (uint k = 0u; k + 2u < n; k++) {\n"
        "        uint len = n - k - 1u;\n"
        "        float lmax = 0.0f;\n"
        "        for (uint i = tid; i < len; i += 256u) {\n"
        "            float av = fabs(A[(k + 1u + i) * n + k]);\n"
        "            if (av > lmax) lmax = av;\n"
        "        }\n"
        "        tg_red[tid] = lmax;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "            if (tid < s) tg_red[tid] = max(tg_red[tid], tg_red[tid + s]);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float scale = tg_red[0];\n"
        "        if (!isfinite(scale)) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (scale == 0.0f) {\n"
        "            if (tid == 0u) {\n"
        "                tg_e[k] = float2(0.0f, 0.0f);\n"
        "                tg_d[k] = float2(0.0f, 0.0f); // stash tau[k] temporarily\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            continue;\n"
        "        }\n"
        "        float inv_sc = 1.0f / scale;\n"
        "        float2 lsum = float2(0.0f, 0.0f);\n"
        "        for (uint i = tid; i < len; i += 256u) {\n"
        "            float x = A[(k + 1u + i) * n + k] * inv_sc;\n"
        "            tg_v[i] = x;\n"
        "            lsum = df_add(lsum, df_two_prod(x, x));\n"
        "        }\n"
        "        tg_red2[tid] = lsum;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "            if (tid < s) tg_red2[tid] = df_add(tg_red2[tid], tg_red2[tid + s]);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            float2 h = tg_red2[0];\n"
        "            float f = tg_v[0];\n"
        "            float2 sq = df_sqrt(h);\n"
        "            float2 g = (f >= 0.0f) ? float2(-sq.x, -sq.y) : sq;\n"
        "            tg_e[k] = df_mul_f(g, scale);\n"
        "            float2 v0 = df_sub(float2(f, 0.0f), g);\n"
        "            tg_v[0] = v0.x + v0.y;\n"
        "            float2 hh = df_sub(h, df_mul_f(g, f));\n"
        "            float2 tau2 = (hh.x > 0.0f) ? df_div(float2(1.0f, 0.0f), hh)\n"
        "                                        : float2(0.0f, 0.0f);\n"
        "            tg_sc2[0] = tau2;\n"
        "            tg_d[k] = tau2; // stash tau[k]\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tau2 = tg_sc2[0];\n"
        "\n"
        "        // Store Householder vector v back into A[k+1..n-1, k].\n"
        "        for (uint i = tid; i < len; i += 256u) {\n"
        "            A[(k + 1u + i) * n + k] = tg_v[i];\n"
        "        }\n"
        "\n"
        "        // Compute p = tau * A_{k+1:, k+1:} * v.\n"
        "        for (uint i = tid; i < len; i += 256u) {\n"
        "            uint row = k + 1u + i;\n"
        "            float2 acc = float2(0.0f, 0.0f);\n"
        "            for (uint j = 0u; j < len; j++) {\n"
        "                uint col = k + 1u + j;\n"
        "                float aij = (row >= col) ? A[row * n + col] : A[col * n + row];\n"
        "                acc = df_add(acc, df_two_prod(aij, tg_v[j]));\n"
        "            }\n"
        "            float2 pv = df_mul(tau2, acc);\n"
        "            tg_p[i] = pv.x + pv.y;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // alpha = 0.5 * tau * (v^T * p)\n"
        "        float2 ldot = float2(0.0f, 0.0f);\n"
        "        for (uint i = tid; i < len; i += 256u) ldot = df_add(ldot, df_two_prod(tg_v[i], tg_p[i]));\n"
        "        tg_red2[tid] = ldot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "            if (tid < s) tg_red2[tid] = df_add(tg_red2[tid], tg_red2[tid + s]);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float2 al2 = df_mul_f(df_mul(tau2, tg_red2[0]), 0.5f);\n"
        "        float alpha = al2.x + al2.y;\n"
        "        for (uint i = tid; i < len; i += 256u) tg_p[i] = fma(-alpha, tg_v[i], tg_p[i]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Symmetric rank-2 update of lower triangle of A_{k+1:, k+1:}.\n"
        "        uint total_el = len * len;\n"
        "        for (uint idx = tid; idx < total_el; idx += 256u) {\n"
        "            uint i = idx / len;\n"
        "            uint j = idx % len;\n"
        "            if (j <= i) {\n"
        "                uint row = k + 1u + i;\n"
        "                uint col = k + 1u + j;\n"
        "                float2 cur = float2(A[row * n + col], 0.0f);\n"
        "                cur = df_sub(cur, df_two_prod(tg_v[i], tg_p[j]));\n"
        "                cur = df_sub(cur, df_two_prod(tg_p[i], tg_v[j]));\n"
        "                A[row * n + col] = cur.x + cur.y;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "\n"
        "    // Save diagonal & last subdiagonal, and save tau[0..n-3] into tg_p[0..n-3].\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        if (i + 2u < n) tg_p[i] = tg_d[i].x + tg_d[i].y;\n"
        "        else tg_p[i] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        tg_d[i] = float2(A[i * n + i], 0.0f);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        tg_e[n - 2u] = float2(A[(n - 1u) * n + (n - 2u)], 0.0f);\n"
        "        tg_e[n - 1u] = float2(0.0f, 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // 2. Form Q^T in QT (rows of QT are columns of Q). Start with QT = I.\n"
        "    uint nn = n * n;\n"
        "    for (uint idx = tid; idx < nn; idx += 256u) {\n"
        "        uint r = idx / n;\n"
        "        uint c = idx % n;\n"
        "        QT[idx] = (r == c) ? 1.0f : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    // Backward Householder accumulation: Q = H_0 * H_1 * ... * H_{n-3}.\n"
        "    for (int ki = int(n) - 3; ki >= 0; ki--) {\n"
        "        uint k = uint(ki);\n"
        "        float tau = tg_p[k];\n"
        "        if (tau == 0.0f) continue;\n"
        "        uint len = n - k - 1u;\n"
        "        for (uint i = tid; i < len; i += 256u) tg_v[i] = A[(k + 1u + i) * n + k];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint r = k + 1u + tid; r < n; r += 256u) {\n"
        "            float2 dot = float2(0.0f, 0.0f);\n"
        "            uint base = r * n + (k + 1u);\n"
        "            for (uint i = 0u; i < len; i++) dot = df_add(dot, df_two_prod(QT[base + i], tg_v[i]));\n"
        "            float2 f2 = df_mul_f(dot, tau);\n"
        "            for (uint i = 0u; i < len; i++) {\n"
        "                float2 qn = df_sub(float2(QT[base + i], 0.0f), df_mul_f(f2, tg_v[i]));\n"
        "                QT[base + i] = qn.x + qn.y;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "\n"
        "    // 3. 48-bit Implicit Wilkinson-shifted QL (tql2) updating rows of QT.\n"
        "    for (uint l = 0u; l < n; l++) {\n"
        "        uint iter = 0u;\n"
        "        for (;;) {\n"
        "            if (tid == 0u) {\n"
        "                uint m = l;\n"
        "                float eps_def = (iter < 30u) ? 1.0e-11f : 1.0e-8f;\n"
        "                while (m + 1u < n) {\n"
        "                    float dd = fabs(tg_d[m].x) + fabs(tg_d[m + 1u].x);\n"
        "                    if (fabs(tg_e[m].x) <= eps_def * dd) break;\n"
        "                    m++;\n"
        "                }\n"
        "                tg_scu[0] = m;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint m = tg_scu[0];\n"
        "            if (m == l) break;\n"
        "            if (iter++ >= 60u) break;\n"
        "\n"
        "            if (tid == 0u) {\n"
        "                float2 g = df_div(df_sub(tg_d[l + 1u], tg_d[l]), df_mul_f(tg_e[l], 2.0f));\n"
        "                float2 r = df_hypot(g, float2(1.0f, 0.0f));\n"
        "                float2 sr = (g.x >= 0.0f) ? r : float2(-r.x, -r.y);\n"
        "                g = df_add(df_sub(tg_d[m], tg_d[l]), df_div(tg_e[l], df_add(g, sr)));\n"
        "                tg_sc2[0] = g;\n"
        "                tg_sc2[1] = float2(1.0f, 0.0f); // s\n"
        "                tg_sc2[2] = float2(1.0f, 0.0f); // c\n"
        "                tg_sc2[3] = float2(0.0f, 0.0f); // p\n"
        "                tg_scu[1] = 0u;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            for (int ii = int(m) - 1; ii >= int(l); ii--) {\n"
        "                uint i = uint(ii);\n"
        "                if (tid == 0u) {\n"
        "                    float2 s = tg_sc2[1], c = tg_sc2[2], p = tg_sc2[3], g = tg_sc2[0];\n"
        "                    float2 f = df_mul(s, tg_e[i]);\n"
        "                    float2 b = df_mul(c, tg_e[i]);\n"
        "                    float2 r = df_hypot(f, g);\n"
        "                    tg_e[i + 1u] = r;\n"
        "                    if (r.x == 0.0f && r.y == 0.0f) {\n"
        "                        tg_d[i + 1u] = df_sub(tg_d[i + 1u], p);\n"
        "                        tg_e[m] = float2(0.0f, 0.0f);\n"
        "                        tg_scu[1] = 1u;\n"
        "                    } else {\n"
        "                        tg_scu[1] = 0u;\n"
        "                        s = df_div(f, r);\n"
        "                        c = df_div(g, r);\n"
        "                        g = df_sub(tg_d[i + 1u], p);\n"
        "                        float2 r2 = df_add(df_mul(df_sub(tg_d[i], g), s),\n"
        "                                           df_mul_f(df_mul(c, b), 2.0f));\n"
        "                        p = df_mul(s, r2);\n"
        "                        tg_d[i + 1u] = df_add(g, p);\n"
        "                        g = df_sub(df_mul(c, r2), b);\n"
        "                        tg_sc2[0] = g;\n"
        "                        tg_sc2[1] = s;\n"
        "                        tg_sc2[2] = c;\n"
        "                        tg_sc2[3] = p;\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tg_scu[1] != 0u) break;\n"
        "                float2 s2 = tg_sc2[1];\n"
        "                float2 c2 = tg_sc2[2];\n"
        "                uint base0 = i * n;\n"
        "                uint base1 = (i + 1u) * n;\n"
        "                for (uint r = tid; r < n; r += 256u) {\n"
        "                    float q0 = QT[base0 + r];\n"
        "                    float q1 = QT[base1 + r];\n"
        "                    float2 n1 = df_add(df_mul_f(s2, q0), df_mul_f(c2, q1));\n"
        "                    float2 n0 = df_sub(df_mul_f(c2, q0), df_mul_f(s2, q1));\n"
        "                    QT[base1 + r] = n1.x + n1.y;\n"
        "                    QT[base0 + r] = n0.x + n0.y;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device);\n"
        "            }\n"
        "            if (tid == 0u && tg_scu[1] == 0u) {\n"
        "                tg_d[l] = df_sub(tg_d[l], tg_sc2[3]);\n"
        "                tg_e[l] = tg_sc2[0];\n"
        "                tg_e[m] = float2(0.0f, 0.0f);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // 4. Sort eigenvalues ascending & record permutation in tg_perm[0..n-1].\n"
        "    if (tid == 0u) {\n"
        "        for (uint i = 0u; i < n; i++) tg_perm[i] = i;\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            uint best = i;\n"
        "            float2 bv = tg_d[i];\n"
        "            for (uint j = i + 1u; j < n; j++) {\n"
        "                if (tg_d[j].x < bv.x || (tg_d[j].x == bv.x && tg_d[j].y < bv.y)) {\n"
        "                    bv = tg_d[j];\n"
        "                    best = j;\n"
        "                }\n"
        "            }\n"
        "            if (best != i) {\n"
        "                float2 td = tg_d[i]; tg_d[i] = tg_d[best]; tg_d[best] = td;\n"
        "                uint tp = tg_perm[i]; tg_perm[i] = tg_perm[best]; tg_perm[best] = tp;\n"
        "            }\n"
        "        }\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            float wi = tg_d[i].x + tg_d[i].y;\n"
        "            w_out[i] = wi;\n"
        "            if (!isfinite(wi)) {\n"
        "                atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Write sorted eigenvectors into columns of A (A[row, col] = QT[perm[col], row]).\n"
        "    for (uint idx = tid; idx < nn; idx += 256u) {\n"
        "        uint row = idx / n;\n"
        "        uint col = idx % n;\n"
        "        uint src_col = tg_perm[col];\n"
        "        A[idx] = QT[src_col * n + row];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void chem_add_hcore_f32(device const float *T [[buffer(0)]],\n"
        "                               device const float *V [[buffer(1)]],\n"
        "                               device float *H [[buffer(2)]],\n"
        "                               device atomic_uint *err_buf [[buffer(3)]],\n"
        "                               constant uint &nn [[buffer(4)]],\n"
        "                               uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= nn) return;\n"
        "    float h = T[gid] + V[gid];\n"
        "    if (!isfinite(h)) atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "    H[gid] = h;\n"
        "}\n"
        "\n"
        "kernel void chem_symmetrize_f32(device float *M [[buffer(0)]],\n"
        "                                constant uint &n [[buffer(1)]],\n"
        "                                uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.y >= n || gid.x >= n || gid.x <= gid.y) return;\n"
        "    uint i = gid.y * n + gid.x;\n"
        "    uint j = gid.x * n + gid.y;\n"
        "    float avg = 0.5f * (M[i] + M[j]);\n"
        "    M[i] = avg;\n"
        "    M[j] = avg;\n"
        "}\n"
        "\n"
        "kernel void chem_lowdin_x_f32(device const float *U [[buffer(0)]],\n"
        "                              device const float *s_eig [[buffer(1)]],\n"
        "                              device float *X [[buffer(2)]],\n"
        "                              device atomic_uint *err_buf [[buffer(3)]],\n"
        "                              constant uint &n [[buffer(4)]],\n"
        "                              uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.y >= n || gid.x >= n || gid.x < gid.y) return;\n"
        "    if (gid.y == 0u && gid.x == 0u) {\n"
        "        uint le = 0u;\n"
        "        for (uint k = 0u; k < n; k++) {\n"
        "            float ev = s_eig[k];\n"
        "            if (!isfinite(ev)) le |= 1u;\n"
        "            else if (ev <= CHEM_OV_MIN_EIG_F) le |= 2u;\n"
        "        }\n"
        "        if (le != 0u) atomic_fetch_or_explicit(err_buf, le, memory_order_relaxed);\n"
        "    }\n"
        "    if (atomic_load_explicit(err_buf, memory_order_relaxed) != 0u) return;\n"
        "    uint i = gid.y, j = gid.x;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint k = 0u; k < n; k++) {\n"
        "        float ev = s_eig[k];\n"
        "        if (ev > CHEM_OV_MIN_EIG_F) {\n"
        "            float2 inv_sq = df_div(float2(1.0f, 0.0f), df_sqrt(float2(ev, 0.0f)));\n"
        "            acc = df_add(acc, df_mul(df_two_prod(U[i * n + k], U[j * n + k]), inv_sq));\n"
        "        }\n"
        "    }\n"
        "    float xv = acc.x + acc.y;\n"
        "    if (!isfinite(xv)) atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "    X[i * n + j] = xv;\n"
        "    X[j * n + i] = xv;\n"
        "}\n"
        "\n"
        "kernel void chem_form_density_f32(device const float *C [[buffer(0)]],\n"
        "                                  device float *P [[buffer(1)]],\n"
        "                                  constant uint &n [[buffer(2)]],\n"
        "                                  constant uint &n_occ [[buffer(3)]],\n"
        "                                  uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.y >= n || gid.x >= n || gid.x < gid.y) return;\n"
        "    uint mu = gid.y, nu = gid.x;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint i = 0u; i < n_occ; i++) {\n"
        "        acc = df_add_f(acc, C[mu * n + i] * C[nu * n + i]);\n"
        "    }\n"
        "    float pv = 2.0f * (acc.x + acc.y);\n"
        "    P[mu * n + nu] = pv;\n"
        "    P[nu * n + mu] = pv;\n"
        "}\n"
        "\n"
        "kernel void chem_scf_init_state(device GpuScfState *st [[buffer(0)]],\n"
        "                                device uint *ind [[buffer(1)]],\n"
        "                                device const uint *err_buf [[buffer(2)]],\n"
        "                                constant GpuScfP &P [[buffer(3)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid > 0u) return;\n"
        "    st->e_elec_hi = 0.0f;\n"
        "    st->e_elec_lo = 0.0f;\n"
        "    st->e_prev_hi = 0.0f;\n"
        "    st->e_prev_lo = 0.0f;\n"
        "    st->comm_norm = 0.0f;\n"
        "    st->comm_gmx = 0.0f;\n"
        "    st->iters_done = 0u;\n"
        "    st->converged = 0u;\n"
        "    st->diis_cnt = 0u;\n"
        "    st->diis_head = 0u;\n"
        "    st->diis_ok = 0u;\n"
        "    uint ok = (err_buf[0] == 0u) ? 1u : 0u;\n"
        "    uint is_sp = (ok != 0u && err_buf[1] <= 1u) ? 1u : 0u;\n"
        "    uint is_gen = (ok != 0u && err_buf[1] > 1u) ? 1u : 0u;\n"
        "    uint fock_tgs = (P.n_up_pairs + 7u) / 8u;\n"
        "    uint sym_g = (P.n_bf + 15u) / 16u;\n"
        "    // ind slots (12 B each):\n"
        "    //   0 (0):  fock_jk_sg_sp  (fock_tgs if max_L <= 1 else 0)\n"
        "    //   1 (12): update_psym    (mat_tgs, 1, 1)\n"
        "    //   2 (24): sgemm          (gemm_gx, gemm_gy, 1)\n"
        "    //   3 (36): 1-TG step      (1, 1, 1)\n"
        "    //   4 (48): 2D sym/dens    (sym_g, sym_g, 1)\n"
        "    //   5 (60): final 1-TG     (0 -> 1 on conv)\n"
        "    //   6 (72): final sgemm    (0 -> gemm on conv)\n"
        "    //   7 (84): final sym      (0 -> sym_g on conv)\n"
        "    //   8 (96): fock_jk_sg_gen (fock_tgs if max_L >= 2 else 0)\n"
        "    ind[0] = is_sp ? fock_tgs : 0u; ind[1] = is_sp; ind[2] = is_sp;\n"
        "    ind[3] = ok ? P.mat_tgs : 0u; ind[4] = ok; ind[5] = ok;\n"
        "    ind[6] = ok ? P.gemm_gx : 0u; ind[7] = ok ? P.gemm_gy : 0u; ind[8] = ok;\n"
        "    ind[9] = ok; ind[10] = ok; ind[11] = ok;\n"
        "    ind[12] = ok ? sym_g : 0u; ind[13] = ok ? sym_g : 0u; ind[14] = ok;\n"
        "    for (uint k = 15u; k < 24u; k++) ind[k] = 0u;\n"
        "    ind[24] = is_gen ? fock_tgs : 0u; ind[25] = is_gen; ind[26] = is_gen;\n"
        "}\n"
        "\n"
        "// Single-TG F = Hcore + J - 0.5*K + 48-bit TwoSum E_elec reduction.\n"
        "kernel void chem_scf_fock_energy_f32(\n"
        "    device const float *H [[buffer(0)]],\n"
        "    device const float *J [[buffer(1)]],\n"
        "    device const float *K [[buffer(2)]],\n"
        "    device const float *P_mat [[buffer(3)]],\n"
        "    device float *F [[buffer(4)]],\n"
        "    device GpuScfState *st [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]],\n"
        "    constant uint &nn [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 tg_ee[256];\n"
        "    if (atomic_load_explicit(err_buf, memory_order_relaxed) != 0u) return;\n"
        "    float2 loc = float2(0.0f, 0.0f);\n"
        "    uint le = 0u;\n"
        "    for (uint i = tid; i < nn; i += 256u) {\n"
        "        float fv = H[i] + J[i] - 0.5f * K[i];\n"
        "        if (!isfinite(fv)) le |= 1u;\n"
        "        F[i] = fv;\n"
        "        loc = df_add_f(loc, P_mat[i] * (H[i] + fv));\n"
        "    }\n"
        "    if (le != 0u) atomic_fetch_or_explicit(err_buf, le, memory_order_relaxed);\n"
        "    tg_ee[tid] = loc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) tg_ee[tid] = df_add(tg_ee[tid], tg_ee[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float2 ee = float2(0.5f * tg_ee[0].x, 0.5f * tg_ee[0].y);\n"
        "        if (!isfinite(ee.x) || !isfinite(ee.y)) {\n"
        "            atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "        }\n"
        "        st->e_elec_hi = ee.x;\n"
        "        st->e_elec_lo = ee.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Single-TG Rao = W2 - W2^T + overflow-proof max-scaled Frobenius norm.\n"
        "kernel void chem_scf_comm_norm_f32(\n"
        "    device const float *W2 [[buffer(0)]],\n"
        "    device float *Rao [[buffer(1)]],\n"
        "    device GpuScfState *st [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant uint &n [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float tg_mx[256];\n"
        "    threadgroup float2 tg_s2[256];\n"
        "    if (atomic_load_explicit(err_buf, memory_order_relaxed) != 0u) return;\n"
        "    uint nn = n * n;\n"
        "    float lmx = 0.0f;\n"
        "    uint le = 0u;\n"
        "    for (uint idx = tid; idx < nn; idx += 256u) {\n"
        "        uint r = idx / n;\n"
        "        uint c = idx % n;\n"
        "        float rv = W2[r * n + c] - W2[c * n + r];\n"
        "        if (!isfinite(rv)) le |= 1u;\n"
        "        Rao[idx] = rv;\n"
        "        float av = fabs(rv);\n"
        "        if (av > lmx) lmx = av;\n"
        "    }\n"
        "    if (le != 0u) atomic_fetch_or_explicit(err_buf, le, memory_order_relaxed);\n"
        "    tg_mx[tid] = lmx;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) tg_mx[tid] = max(tg_mx[tid], tg_mx[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float gmx = tg_mx[0];\n"
        "    float inv_mx = (gmx > 1.0e15f) ? (1.0f / gmx) : 1.0f;\n"
        "    float2 ls2 = float2(0.0f, 0.0f);\n"
        "    for (uint idx = tid; idx < nn; idx += 256u) {\n"
        "        float x = Rao[idx] * inv_mx;\n"
        "        ls2 = df_add_f(ls2, x * x);\n"
        "    }\n"
        "    tg_s2[tid] = ls2;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) tg_s2[tid] = df_add(tg_s2[tid], tg_s2[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float s2 = max(0.0f, tg_s2[0].x + tg_s2[0].y);\n"
        "        float cn = sqrt(s2) * ((gmx > 1.0e15f) ? gmx : 1.0f);\n"
        "        if (!isfinite(cn)) {\n"
        "            atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "        }\n"
        "        st->comm_gmx = gmx;\n"
        "        st->comm_norm = cn;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void chem_scf_check_conv(device GpuScfState *st [[buffer(0)]],\n"
        "                                device uint *ind [[buffer(1)]],\n"
        "                                device const uint *err_buf [[buffer(2)]],\n"
        "                                constant GpuScfP &P [[buffer(3)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid > 0u) return;\n"
        "    if (st->converged != 0u || err_buf[0] != 0u) {\n"
        "        for (uint k = 0u; k < 15u; k++) ind[k] = 0u;\n"
        "        ind[24] = 0u; ind[25] = 0u; ind[26] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    st->iters_done = P.iter_idx + 1u;\n"
        "    float2 de = df_add(float2(st->e_elec_hi, st->e_elec_lo),\n"
        "                       float2(-st->e_prev_hi, -st->e_prev_lo));\n"
        "    float dE = fabs(de.x + de.y);\n"
        "    bool conv = (P.fixed_iters == 0u && P.iter_idx > 0u &&\n"
        "                 st->comm_norm <= P.comm_tol && dE <= P.energy_tol);\n"
        "    if (conv) {\n"
        "        uint sym_g = (P.n_bf + 15u) / 16u;\n"
        "        st->converged = 1u;\n"
        "        for (uint k = 0u; k < 15u; k++) ind[k] = 0u;\n"
        "        ind[24] = 0u; ind[25] = 0u; ind[26] = 0u;\n"
        "        // Arm isolated final-eigensolve slots ONLY once on convergence.\n"
        "        ind[15] = 1u; ind[16] = 1u; ind[17] = 1u;\n"
        "        ind[18] = P.gemm_gx; ind[19] = P.gemm_gy; ind[20] = 1u;\n"
        "        ind[21] = sym_g; ind[22] = sym_g; ind[23] = 1u;\n"
        "    } else {\n"
        "        st->e_prev_hi = st->e_elec_hi;\n"
        "        st->e_prev_lo = st->e_elec_lo;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Single-TG 48-bit Pulay DIIS push + B-matrix + solve + combine into F_use.\n"
        "kernel void chem_scf_diis_step_f32(\n"
        "    device const float *F [[buffer(0)]],\n"
        "    device const float *E_orth [[buffer(1)]],\n"
        "    device float *diis_F [[buffer(2)]],\n"
        "    device float *diis_E [[buffer(3)]],\n"
        "    device float *F_use [[buffer(4)]],\n"
        "    device GpuScfState *st [[buffer(5)]],\n"
        "    device const uint *err_buf [[buffer(6)]],\n"
        "    constant GpuScfP &P [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 tg_dot[256];\n"
        "    threadgroup float2 tg_B_raw[144]; // max 12^2 = 144\n"
        "    threadgroup float2 tg_B[169];     // max (12+1)^2 = 169\n"
        "    threadgroup float2 tg_c[16];\n"
        "    threadgroup uint tg_ok;\n"
        "\n"
        "    if (err_buf[0] != 0u || st->converged != 0u) return;\n"
        "    uint nn = P.n_bf * P.n_bf;\n"
        "    if (P.diis_cap == 0u) {\n"
        "        for (uint i = tid; i < nn; i += 256u) F_use[i] = F[i];\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    uint slot = st->diis_head;\n"
        "    for (uint i = tid; i < nn; i += 256u) {\n"
        "        diis_F[slot * nn + i] = F[i];\n"
        "        diis_E[slot * nn + i] = E_orth[i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    uint m = (st->diis_cnt < P.diis_cap) ? (st->diis_cnt + 1u) : P.diis_cap;\n"
        "    if (tid == 0u) {\n"
        "        st->diis_head = (slot + 1u) % P.diis_cap;\n"
        "        st->diis_cnt = m;\n"
        "        tg_ok = 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (m >= 2u) {\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            for (uint j = i; j < m; j++) {\n"
        "                float2 ld = float2(0.0f, 0.0f);\n"
        "                for (uint q = tid; q < nn; q += 256u) {\n"
        "                    ld = df_add(ld, df_two_prod(diis_E[i * nn + q], diis_E[j * nn + q]));\n"
        "                }\n"
        "                tg_dot[tid] = ld;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "                    if (tid < s) tg_dot[tid] = df_add(tg_dot[tid], tg_dot[tid + s]);\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                if (tid == 0u) {\n"
        "                    tg_B_raw[i * 12u + j] = tg_dot[0];\n"
        "                    tg_B_raw[j * 12u + i] = tg_dot[0];\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            // Try full m-vector subspace; if nearly singular, prune oldest vectors.\n"
        "            bool solved = false;\n"
        "            for (uint i = 0u; i < m; i++) tg_c[i] = float2(0.0f, 0.0f);\n"
        "            for (uint msub = m; msub >= 2u && !solved; msub--) {\n"
        "                uint dim = msub + 1u;\n"
        "                uint idx[12];\n"
        "                for (uint k = 0u; k < msub; k++) {\n"
        "                    idx[k] = (slot + P.diis_cap - k) % P.diis_cap;\n"
        "                }\n"
        "                float2 s_vec[12];\n"
        "                float2 u_vec[12];\n"
        "                float2 s_min = float2(3.4e38f, 0.0f);\n"
        "                bool ok = true;\n"
        "                for (uint i = 0u; i < msub; i++) {\n"
        "                    float2 d = tg_B_raw[idx[i] * 12u + idx[i]];\n"
        "                    if (!(d.x > 0.0f) || !isfinite(d.x)) { ok = false; break; }\n"
        "                    float2 si = df_sqrt(d);\n"
        "                    s_vec[i] = si;\n"
        "                    if (si.x < s_min.x) s_min = si;\n"
        "                }\n"
        "                if (ok && !(s_min.x > 0.0f && isfinite(s_min.x))) ok = false;\n"
        "                if (!ok) continue;\n"
        "                for (uint i = 0u; i < msub; i++) {\n"
        "                    u_vec[i] = df_div(s_min, s_vec[i]);\n"
        "                    for (uint j = 0u; j < msub; j++) {\n"
        "                        if (i == j) {\n"
        "                            tg_B[i * dim + j] = float2(1.0f, 0.0f);\n"
        "                        } else {\n"
        "                            tg_B[i * dim + j] = df_div(\n"
        "                                tg_B_raw[idx[i] * 12u + idx[j]],\n"
        "                                df_mul(s_vec[i], s_vec[j]));\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                float2 rhs[13];\n"
        "                for (uint i = 0u; i < msub; i++) {\n"
        "                    float2 nu = float2(-u_vec[i].x, -u_vec[i].y);\n"
        "                    tg_B[i * dim + msub] = nu;\n"
        "                    tg_B[msub * dim + i] = nu;\n"
        "                    rhs[i] = float2(0.0f, 0.0f);\n"
        "                }\n"
        "                tg_B[msub * dim + msub] = float2(0.0f, 0.0f);\n"
        "                rhs[msub] = float2(-1.0f, 0.0f);\n"
        "                for (uint k = 0u; ok && k < dim; k++) {\n"
        "                    uint piv = k;\n"
        "                    float mx = fabs(tg_B[k * dim + k].x);\n"
        "                    for (uint r = k + 1u; r < dim; r++) {\n"
        "                        float av = fabs(tg_B[r * dim + k].x);\n"
        "                        if (av > mx) { mx = av; piv = r; }\n"
        "                    }\n"
        "                    if (!isfinite(mx) || mx < 1.0e-12f) { ok = false; break; }\n"
        "                    if (piv != k) {\n"
        "                        for (uint j = k; j < dim; j++) {\n"
        "                            float2 t = tg_B[k * dim + j];\n"
        "                            tg_B[k * dim + j] = tg_B[piv * dim + j];\n"
        "                            tg_B[piv * dim + j] = t;\n"
        "                        }\n"
        "                        float2 tr = rhs[k]; rhs[k] = rhs[piv]; rhs[piv] = tr;\n"
        "                    }\n"
        "                    float2 piv_v = tg_B[k * dim + k];\n"
        "                    for (uint r = k + 1u; r < dim; r++) {\n"
        "                        float2 fac = df_div(tg_B[r * dim + k], piv_v);\n"
        "                        for (uint j = k + 1u; j < dim; j++) {\n"
        "                            tg_B[r * dim + j] = df_sub(tg_B[r * dim + j],\n"
        "                                                       df_mul(fac, tg_B[k * dim + j]));\n"
        "                        }\n"
        "                        rhs[r] = df_sub(rhs[r], df_mul(fac, rhs[k]));\n"
        "                    }\n"
        "                }\n"
        "                float2 sol[13];\n"
        "                if (ok) {\n"
        "                    for (int i = int(dim) - 1; i >= 0; i--) {\n"
        "                        float2 s = rhs[i];\n"
        "                        for (uint j = uint(i) + 1u; j < dim; j++) {\n"
        "                            s = df_sub(s, df_mul(tg_B[uint(i) * dim + j], sol[j]));\n"
        "                        }\n"
        "                        float2 d = tg_B[uint(i) * dim + uint(i)];\n"
        "                        if (fabs(d.x) < 1.0e-12f) { ok = false; break; }\n"
        "                        sol[i] = df_div(s, d);\n"
        "                        if (!isfinite(sol[i].x)) { ok = false; break; }\n"
        "                    }\n"
        "                }\n"
        "                if (ok) {\n"
        "                    float2 csum = float2(0.0f, 0.0f);\n"
        "                    float2 ctmp[12];\n"
        "                    for (uint i = 0u; i < msub; i++) {\n"
        "                        float2 ci = df_mul(sol[i], u_vec[i]);\n"
        "                        if (!isfinite(ci.x) || fabs(ci.x) > 1.0e3f) ok = false;\n"
        "                        ctmp[i] = ci;\n"
        "                        csum = df_add(csum, ci);\n"
        "                    }\n"
        "                    if (ok && isfinite(csum.x) && fabs((csum.x + csum.y) - 1.0f) <= 1.0e-3f) {\n"
        "                        for (uint i = 0u; i < m; i++) tg_c[i] = float2(0.0f, 0.0f);\n"
        "                        for (uint i = 0u; i < msub; i++) tg_c[idx[i]] = ctmp[i];\n"
        "                        solved = true;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            tg_ok = solved ? 1u : 0u;\n"
        "            st->diis_ok = tg_ok;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    if (tg_ok != 0u) {\n"
        "        for (uint q = tid; q < nn; q += 256u) {\n"
        "            float2 acc = float2(0.0f, 0.0f);\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                acc = df_add(acc, df_mul_f(tg_c[i], diis_F[i * nn + q]));\n"
        "            }\n"
        "            F_use[q] = acc.x + acc.y;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint q = tid; q < nn; q += 256u) F_use[q] = F[q];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void chem_scf_copy_outputs(\n"
        "    device const float *P_src [[buffer(0)]],\n"
        "    device const float *F_src [[buffer(1)]],\n"
        "    device const float *C_src [[buffer(2)]],\n"
        "    device const GpuScfState *st [[buffer(3)]],\n"
        "    device float *P_out [[buffer(4)]],\n"
        "    device float *F_out [[buffer(5)]],\n"
        "    device float *C_out [[buffer(6)]],\n"
        "    device float *en_out [[buffer(7)]],\n"
        "    device const uint *err_buf [[buffer(8)]],\n"
        "    constant GpuScfP &P [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (err_buf[0] != 0u) return;\n"
        "    uint nn = P.n_bf * P.n_bf;\n"
        "    if (gid < nn) {\n"
        "        P_out[gid] = P_src[gid];\n"
        "        if (P.write_fock != 0u) F_out[gid] = F_src[gid];\n"
        "        if (P.write_coeff != 0u) C_out[gid] = C_src[gid];\n"
        "    }\n"
        "    if (gid == 0u && P.write_energies != 0u) {\n"
        "        float2 en = float2(st->e_nuc_hi, st->e_nuc_lo);\n"
        "        float2 ee = float2(st->e_elec_hi, st->e_elec_lo);\n"
        "        float2 et = df_add(ee, en);\n"
        "        en_out[0] = et.x + et.y;\n"
        "        en_out[1] = ee.x + ee.y;\n"
        "        en_out[2] = en.x + en.y;\n"
        "        en_out[3] = st->comm_norm;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Pillar 5: Molecular DFT Becke-Grid XC (Slater+VWN5 LDA & PBE GGA)\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "static inline void xc_lda_vwn5_gpu(float rho, thread float &f_xc,\n"
        "                                   thread float &v_rho) {\n"
        "    const float cx = 0.7385587663820224f; // 0.75 * (3/pi)^(1/3)\n"
        "    float rho13 = pow(rho, 1.0f / 3.0f);\n"
        "    float ex = -cx * rho13;\n"
        "    float vx = (4.0f / 3.0f) * ex;\n"
        "\n"
        "    const float A = 0.0310907f;\n"
        "    const float x0 = -0.10498f;\n"
        "    const float b = 3.72744f;\n"
        "    const float c = 12.9352f;\n"
        "    const float Q = 6.15199081975908f; // sqrt(4c - b^2)\n"
        "    const float X0 = 12.5549141492f;   // x0^2 + b*x0 + c\n"
        "    const float c_rs = 0.6203504908994f; // (3 / (4*pi))^(1/3)\n"
        "\n"
        "    float rs = c_rs / rho13;\n"
        "    float x = sqrt(rs);\n"
        "    float X = fma(x, x + b, c);\n"
        "    float at = atan(Q / (2.0f * x + b));\n"
        "    float term1 = log((x * x) / X) + (2.0f * b / Q) * at;\n"
        "    float dx0 = x - x0;\n"
        "    float term2 = log((dx0 * dx0) / X) + (2.0f * (b + 2.0f * x0) / Q) * at;\n"
        "    float bx0_X0 = (b * x0) / X0;\n"
        "    float ec = A * (term1 - bx0_X0 * term2);\n"
        "    float dec_dx = A * (2.0f / x - 2.0f * (x + b) / X -\n"
        "                        bx0_X0 * (2.0f / dx0 - 2.0f * (x + b + x0) / X));\n"
        "    float vc = ec - (x / 6.0f) * dec_dx;\n"
        "\n"
        "    f_xc = rho * (ex + ec);\n"
        "    v_rho = vx + vc;\n"
        "}\n"
        "\n"
        "static inline void xc_pbe_gga_gpu(float rho, float gamma, thread float &f_xc,\n"
        "                                  thread float &v_rho, thread float &v_gamma) {\n"
        "    // 1. PBE Exchange\n"
        "    const float cx = 0.7385587663820224f;\n"
        "    const float kappa = 0.804f;\n"
        "    const float mu_x = 0.2195149727645171f;\n"
        "    const float c3pi2_13 = 3.0936677262801355f; // (3*pi^2)^(1/3)\n"
        "    const float c_rs = 0.6203504908994f;\n"
        "\n"
        "    float rho13 = pow(rho, 1.0f / 3.0f);\n"
        "    float ex_lda = -cx * rho13;\n"
        "    float kf = c3pi2_13 * rho13;\n"
        "    float inv_4kf2r2 = 1.0f / (4.0f * kf * kf * rho * rho);\n"
        "    float s2 = gamma * inv_4kf2r2;\n"
        "    float denom_x = 1.0f + (mu_x / kappa) * s2;\n"
        "    float Fx = 1.0f + (mu_x * s2) / denom_x;\n"
        "    float dFx_ds2 = mu_x / (denom_x * denom_x);\n"
        "\n"
        "    float fx = rho * ex_lda * Fx;\n"
        "    float vx_rho = (4.0f / 3.0f) * ex_lda * (Fx - 2.0f * s2 * dFx_ds2);\n"
        "    float vx_gamma = rho * ex_lda * dFx_ds2 * inv_4kf2r2;\n"
        "\n"
        "    // 2. PW92 Correlation\n"
        "    const float Ac = 0.0310907f;\n"
        "    const float a1 = 0.21370f;\n"
        "    const float b1 = 7.5957f;\n"
        "    const float b2 = 3.5876f;\n"
        "    const float b3 = 1.6382f;\n"
        "    const float b4 = 0.49294f;\n"
        "\n"
        "    float rs = c_rs / rho13;\n"
        "    float sqrs = sqrt(rs);\n"
        "    float Q0 = -2.0f * Ac * (1.0f + a1 * rs);\n"
        "    float Q1 = 2.0f * Ac * (b1 * sqrs + b2 * rs + b3 * rs * sqrs + b4 * rs * rs);\n"
        "    float dQ1 = Ac * (b1 / sqrs + 2.0f * b2 + 3.0f * b3 * sqrs + 4.0f * b4 * rs);\n"
        "    float lp = log(1.0f + 1.0f / Q1);\n"
        "    float ec_lda = Q0 * lp;\n"
        "    float dec_drs = -2.0f * Ac * a1 * lp - (Q0 * dQ1) / (Q1 * (Q1 + 1.0f));\n"
        "    float vc_lda = ec_lda - (rs / 3.0f) * dec_drs;\n"
        "\n"
        "    // 3. PBE Correlation gradient correction\n"
        "    const float gamma_c = 0.0310906908696549f;\n"
        "    const float beta_c = 0.06672455060314922f;\n"
        "    const float bg = beta_c / gamma_c;\n"
        "    float ks2 = (4.0f * kf) / CHEM_PI_F;\n"
        "    float inv_4ks2r2 = 1.0f / (4.0f * ks2 * rho * rho);\n"
        "    float t2 = gamma * inv_4ks2r2;\n"
        "\n"
        "    float arg = -ec_lda / gamma_c;\n"
        "    float H = 0.0f, dH_dt2 = 0.0f, dH_dec = 0.0f;\n"
        "    if (arg > 50.0f) {\n"
        "        float QH = 1.0f + bg * t2;\n"
        "        H = gamma_c * log(QH);\n"
        "        dH_dt2 = beta_c / QH;\n"
        "        dH_dec = 0.0f;\n"
        "    } else {\n"
        "        float exp_a = exp(arg);\n"
        "        float Ea = (arg < 1.0e-3f) ? (arg * (1.0f + 0.5f * arg)) : (exp_a - 1.0f);\n"
        "        float A_pbe = bg / Ea;\n"
        "        float y = A_pbe * t2;\n"
        "        if (y > 1.0e6f) {\n"
        "            float inv_y = 1.0f / y;\n"
        "            float QH = 1.0f + (bg / A_pbe) * (1.0f + inv_y) / (1.0f + inv_y + inv_y * inv_y);\n"
        "            H = gamma_c * log(QH);\n"
        "            float dH_dA = (beta_c / QH) * (-t2 * inv_y * inv_y / A_pbe);\n"
        "            float dA_dec = A_pbe * exp_a / (gamma_c * Ea);\n"
        "            dH_dt2 = (beta_c / QH) * (2.0f * inv_y * inv_y * inv_y);\n"
        "            dH_dec = dH_dA * dA_dec;\n"
        "        } else {\n"
        "            float D = 1.0f + y + y * y;\n"
        "            float g = (1.0f + y) / D;\n"
        "            float QH = 1.0f + bg * t2 * g;\n"
        "            H = gamma_c * log(QH);\n"
        "            float inv_D2 = 1.0f / (D * D);\n"
        "            dH_dt2 = (beta_c / QH) * ((1.0f + 2.0f * y) * inv_D2);\n"
        "            float dH_dA = (beta_c / QH) * (-t2 * t2 * y * (2.0f + y) * inv_D2);\n"
        "            float dA_dec = A_pbe * exp_a / (gamma_c * Ea);\n"
        "            dH_dec = dH_dA * dA_dec;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    float fc = rho * (ec_lda + H);\n"
        "    float rho_dH_drho = -(7.0f / 3.0f) * t2 * dH_dt2 + dH_dec * (-(rs / 3.0f) * dec_drs);\n"
        "    float vc_rho = vc_lda + H + rho_dH_drho;\n"
        "    float vc_gamma = rho * dH_dt2 * inv_4ks2r2;\n"
        "\n"
        "    f_xc = fx + fc;\n"
        "    v_rho = vx_rho + vc_rho;\n"
        "    v_gamma = vx_gamma + vc_gamma;\n"
        "}\n"
        "\n"
        "kernel void chem_dft_basis_f32(\n"
        "    device const float *sgeom [[buffer(0)]],\n"
        "    device const uint *smeta [[buffer(1)]],\n"
        "    device const float *prims [[buffer(2)]],\n"
        "    device const float *grid_xyzw [[buffer(3)]],\n"
        "    device float *phi [[buffer(4)]],\n"
        "    device float *gx [[buffer(5)]],\n"
        "    device float *gy [[buffer(6)]],\n"
        "    device float *gz [[buffer(7)]],\n"
        "    device const uint *err_buf [[buffer(8)]],\n"
        "    constant GpuDftP &P [[buffer(9)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint s = gid.x;\n"
        "    uint g = gid.y;\n"
        "    if (g >= P.b_cnt || s >= P.n_shells) return;\n"
        "    if (err_buf[0] != 0u) return;\n"
        "\n"
        "    uint gg = P.g_base + g;\n"
        "    float rx = grid_xyzw[4u * gg + 0u];\n"
        "    float ry = grid_xyzw[4u * gg + 1u];\n"
        "    float rz = grid_xyzw[4u * gg + 2u];\n"
        "\n"
        "    uint L = smeta[4u * s + 0u];\n"
        "    uint poff = smeta[4u * s + 1u];\n"
        "    uint nprim = smeta[4u * s + 2u];\n"
        "    uint bfoff = smeta[4u * s + 3u];\n"
        "    float dx = rx - sgeom[4u * s + 0u];\n"
        "    float dy = ry - sgeom[4u * s + 1u];\n"
        "    float dz = rz - sgeom[4u * s + 2u];\n"
        "    float r2 = dx * dx + dy * dy + dz * dz;\n"
        "\n"
        "    float rv = 0.0f, rpv = 0.0f;\n"
        "    for (uint p = 0u; p < nprim; p++) {\n"
        "        float al = prims[2u * (poff + p) + 0u];\n"
        "        float arg = -al * r2;\n"
        "        if (arg < -30.0f) continue;\n"
        "        float co = prims[2u * (poff + p) + 1u];\n"
        "        float ce = co * exp(arg);\n"
        "        rv += ce;\n"
        "        if (P.is_pbe != 0u) rpv = fma(-2.0f * al, ce, rpv);\n"
        "    }\n"
        "\n"
        "    uint base = g * P.n_bf + bfoff;\n"
        "    uint nc = chem_ncart(L);\n"
        "    if (rv == 0.0f && rpv == 0.0f) {\n"
        "        for (uint c = 0u; c < nc; c++) {\n"
        "            phi[base + c] = 0.0f;\n"
        "            if (P.is_pbe != 0u) {\n"
        "                gx[base + c] = 0.0f;\n"
        "                gy[base + c] = 0.0f;\n"
        "                gz[base + c] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    if (L == 0u) {\n"
        "        phi[base] = rv;\n"
        "        if (P.is_pbe != 0u) {\n"
        "            gx[base] = dx * rpv;\n"
        "            gy[base] = dy * rpv;\n"
        "            gz[base] = dz * rpv;\n"
        "        }\n"
        "    } else if (L == 1u) {\n"
        "        phi[base + 0u] = dx * rv;\n"
        "        phi[base + 1u] = dy * rv;\n"
        "        phi[base + 2u] = dz * rv;\n"
        "        if (P.is_pbe != 0u) {\n"
        "            gx[base + 0u] = rv + dx * dx * rpv;\n"
        "            gy[base + 0u] = dx * dy * rpv;\n"
        "            gz[base + 0u] = dx * dz * rpv;\n"
        "            gx[base + 1u] = dy * dx * rpv;\n"
        "            gy[base + 1u] = rv + dy * dy * rpv;\n"
        "            gz[base + 1u] = dy * dz * rpv;\n"
        "            gx[base + 2u] = dz * dx * rpv;\n"
        "            gy[base + 2u] = dz * dy * rpv;\n"
        "            gz[base + 2u] = rv + dz * dz * rpv;\n"
        "        }\n"
        "    } else {\n"
        "        float n0 = CHEM_INV_SQRT3_F;\n"
        "        phi[base + 0u] = n0 * dx * dx * rv;\n"
        "        phi[base + 1u] = dx * dy * rv;\n"
        "        phi[base + 2u] = dx * dz * rv;\n"
        "        phi[base + 3u] = n0 * dy * dy * rv;\n"
        "        phi[base + 4u] = dy * dz * rv;\n"
        "        phi[base + 5u] = n0 * dz * dz * rv;\n"
        "        if (P.is_pbe != 0u) {\n"
        "            gx[base + 0u] = n0 * (2.0f * dx * rv + dx * dx * dx * rpv);\n"
        "            gy[base + 0u] = n0 * (dx * dx * dy * rpv);\n"
        "            gz[base + 0u] = n0 * (dx * dx * dz * rpv);\n"
        "            gx[base + 1u] = dy * (rv + dx * dx * rpv);\n"
        "            gy[base + 1u] = dx * (rv + dy * dy * rpv);\n"
        "            gz[base + 1u] = dx * dy * dz * rpv;\n"
        "            gx[base + 2u] = dz * (rv + dx * dx * rpv);\n"
        "            gy[base + 2u] = dx * dy * dz * rpv;\n"
        "            gz[base + 2u] = dx * (rv + dz * dz * rpv);\n"
        "            gx[base + 3u] = n0 * (dy * dy * dx * rpv);\n"
        "            gy[base + 3u] = n0 * (2.0f * dy * rv + dy * dy * dy * rpv);\n"
        "            gz[base + 3u] = n0 * (dy * dy * dz * rpv);\n"
        "            gx[base + 4u] = dx * dy * dz * rpv;\n"
        "            gy[base + 4u] = dz * (rv + dy * dy * rpv);\n"
        "            gz[base + 4u] = dy * (rv + dz * dz * rpv);\n"
        "            gx[base + 5u] = n0 * (dz * dz * dx * rpv);\n"
        "            gy[base + 5u] = n0 * (dz * dz * dy * rpv);\n"
        "            gz[base + 5u] = n0 * (2.0f * dz * rv + dz * dz * dz * rpv);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 simdgroup (32 threads) per grid point g in [0, b_cnt). TG = 256 (8 SGs).\n"
        "kernel void chem_dft_xc_weight_f32(\n"
        "    device const float *phi [[buffer(0)]],\n"
        "    device const float *gx [[buffer(1)]],\n"
        "    device const float *gy [[buffer(2)]],\n"
        "    device const float *gz [[buffer(3)]],\n"
        "    device const float *U [[buffer(4)]],\n"
        "    device const float *grid_xyzw [[buffer(5)]],\n"
        "    device float *W [[buffer(6)]],\n"
        "    device float *part_exc [[buffer(7)]],\n"
        "    device float *part_ne [[buffer(8)]],\n"
        "    device atomic_uint *err_buf [[buffer(9)]],\n"
        "    constant GpuDftP &P [[buffer(10)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_lid [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg_exc[8];\n"
        "    threadgroup float2 tg_ne[8];\n"
        "    if (sg_lid == 0u) {\n"
        "        tg_exc[sg_id] = float2(0.0f, 0.0f);\n"
        "        tg_ne[sg_id] = float2(0.0f, 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint err_v = 0u;\n"
        "    if (sg_lid == 0u) err_v = atomic_load_explicit(err_buf, memory_order_relaxed);\n"
        "    if (simd_broadcast(err_v, 0u) == 0u) {\n"
        "        uint g = tg_id * 8u + sg_id;\n"
        "        if (g < P.b_cnt) {\n"
        "            uint base = g * P.n_bf;\n"
        "            float wg = grid_xyzw[4u * (P.g_base + g) + 3u];\n"
        "            float2 rho_df = float2(0.0f, 0.0f);\n"
        "            float2 drx_df = float2(0.0f, 0.0f);\n"
        "            float2 dry_df = float2(0.0f, 0.0f);\n"
        "            float2 drz_df = float2(0.0f, 0.0f);\n"
        "            for (uint mu = sg_lid; mu < P.n_bf; mu += 32u) {\n"
        "                float ph = phi[base + mu];\n"
        "                float u = U[base + mu];\n"
        "                rho_df = df_add_f(rho_df, ph * u);\n"
        "                if (P.is_pbe != 0u) {\n"
        "                    drx_df = df_add_f(drx_df, gx[base + mu] * u);\n"
        "                    dry_df = df_add_f(dry_df, gy[base + mu] * u);\n"
        "                    drz_df = df_add_f(drz_df, gz[base + mu] * u);\n"
        "                }\n"
        "            }\n"
        "            rho_df = simd_df_sum(rho_df);\n"
        "            float rho = simd_broadcast(rho_df.x + rho_df.y, 0u);\n"
        "            float drx = 0.0f, dry = 0.0f, drz = 0.0f;\n"
        "            if (P.is_pbe != 0u) {\n"
        "                drx_df = simd_df_sum(drx_df);\n"
        "                dry_df = simd_df_sum(dry_df);\n"
        "                drz_df = simd_df_sum(drz_df);\n"
        "                drx = 2.0f * simd_broadcast(drx_df.x + drx_df.y, 0u);\n"
        "                dry = 2.0f * simd_broadcast(dry_df.x + dry_df.y, 0u);\n"
        "                drz = 2.0f * simd_broadcast(drz_df.x + drz_df.y, 0u);\n"
        "            }\n"
        "\n"
        "            float fr = 0.0f, fgx = 0.0f, fgy = 0.0f, fgz = 0.0f;\n"
        "            if (sg_lid == 0u) {\n"
        "                if (!isfinite(rho)) {\n"
        "                    atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "                } else {\n"
        "                    if (rho > 0.0f) tg_ne[sg_id] = df_two_sum(wg * rho, 0.0f);\n"
        "                    if (rho > P.rho_tol) {\n"
        "                        if (P.is_pbe == 0u) {\n"
        "                            float fxc = 0.0f, vr = 0.0f;\n"
        "                            xc_lda_vwn5_gpu(rho, fxc, vr);\n"
        "                            if (!isfinite(fxc) || !isfinite(vr)) {\n"
        "                                atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "                            }\n"
        "                            tg_exc[sg_id] = df_two_sum(wg * fxc, 0.0f);\n"
        "                            fr = 0.5f * wg * vr;\n"
        "                        } else {\n"
        "                            float gamma = drx * drx + dry * dry + drz * drz;\n"
        "                            if (!isfinite(gamma)) {\n"
        "                                atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "                            } else {\n"
        "                                float fxc = 0.0f, vr = 0.0f, vg = 0.0f;\n"
        "                                xc_pbe_gga_gpu(rho, gamma, fxc, vr, vg);\n"
        "                                if (!isfinite(fxc) || !isfinite(vr) || !isfinite(vg)) {\n"
        "                                    atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "                                }\n"
        "                                tg_exc[sg_id] = df_two_sum(wg * fxc, 0.0f);\n"
        "                                fr = 0.5f * wg * vr;\n"
        "                                fgx = 2.0f * wg * vg * drx;\n"
        "                                fgy = 2.0f * wg * vg * dry;\n"
        "                                fgz = 2.0f * wg * vg * drz;\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            fr = simd_broadcast(fr, 0u);\n"
        "            fgx = simd_broadcast(fgx, 0u);\n"
        "            fgy = simd_broadcast(fgy, 0u);\n"
        "            fgz = simd_broadcast(fgz, 0u);\n"
        "\n"
        "            for (uint mu = sg_lid; mu < P.n_bf; mu += 32u) {\n"
        "                float wv = fr * phi[base + mu];\n"
        "                if (P.is_pbe != 0u) {\n"
        "                    wv = fma(fgz, gz[base + mu],\n"
        "                             fma(fgy, gy[base + mu],\n"
        "                                 fma(fgx, gx[base + mu], wv)));\n"
        "                }\n"
        "                W[base + mu] = wv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg_id == 0u && sg_lid == 0u) {\n"
        "        float2 ex = float2(0.0f, 0.0f);\n"
        "        float2 ne = float2(0.0f, 0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            ex = df_add(ex, tg_exc[s]);\n"
        "            ne = df_add(ne, tg_ne[s]);\n"
        "        }\n"
        "        part_exc[2u * tg_id + 0u] = ex.x;\n"
        "        part_exc[2u * tg_id + 1u] = ex.y;\n"
        "        part_ne[2u * tg_id + 0u] = ne.x;\n"
        "        part_ne[2u * tg_id + 1u] = ne.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void chem_dft_reduce_chunk(device const float *part_exc [[buffer(0)]],\n"
        "                                  device const float *part_ne [[buffer(1)]],\n"
        "                                  device float *dft_acc [[buffer(2)]],\n"
        "                                  constant uint &n_tgs [[buffer(3)]],\n"
        "                                  uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 tg_ex[256];\n"
        "    threadgroup float2 tg_ne[256];\n"
        "    float2 lex = float2(0.0f, 0.0f);\n"
        "    float2 lne = float2(0.0f, 0.0f);\n"
        "    for (uint i = tid; i < n_tgs; i += 256u) {\n"
        "        lex = df_add(lex, float2(part_exc[2u * i + 0u], part_exc[2u * i + 1u]));\n"
        "        lne = df_add(lne, float2(part_ne[2u * i + 0u], part_ne[2u * i + 1u]));\n"
        "    }\n"
        "    tg_ex[tid] = lex;\n"
        "    tg_ne[tid] = lne;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            tg_ex[tid] = df_add(tg_ex[tid], tg_ex[tid + s]);\n"
        "            tg_ne[tid] = df_add(tg_ne[tid], tg_ne[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float2 cur_ex = df_add(float2(dft_acc[0], dft_acc[1]), tg_ex[0]);\n"
        "        float2 cur_ne = df_add(float2(dft_acc[2], dft_acc[3]), tg_ne[0]);\n"
        "        dft_acc[0] = cur_ex.x;\n"
        "        dft_acc[1] = cur_ex.y;\n"
        "        dft_acc[2] = cur_ne.x;\n"
        "        dft_acc[3] = cur_ne.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void chem_dft_symmetrize_f32(device const float *M_tot [[buffer(0)]],\n"
        "                                    device const float *dft_acc [[buffer(1)]],\n"
        "                                    device float *vxc_out [[buffer(2)]],\n"
        "                                    device float *exc_ne_out [[buffer(3)]],\n"
        "                                    device atomic_uint *err_buf [[buffer(4)]],\n"
        "                                    constant GpuDftP &P [[buffer(5)]],\n"
        "                                    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.y >= P.n_bf || gid.x >= P.n_bf || gid.x < gid.y) return;\n"
        "    if (atomic_load_explicit(err_buf, memory_order_relaxed) != 0u) return;\n"
        "    uint mu = gid.y, nu = gid.x;\n"
        "    float vv = M_tot[mu * P.n_bf + nu] + M_tot[nu * P.n_bf + mu];\n"
        "    if (!isfinite(vv)) {\n"
        "        atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    vxc_out[mu * P.n_bf + nu] = vv;\n"
        "    vxc_out[nu * P.n_bf + mu] = vv;\n"
        "    if (mu == 0u && nu == 0u) {\n"
        "        float exc = dft_acc[0] + dft_acc[1];\n"
        "        float ne = dft_acc[2] + dft_acc[3];\n"
        "        if (!isfinite(exc) || !isfinite(ne)) {\n"
        "            atomic_fetch_or_explicit(err_buf, 1u, memory_order_relaxed);\n"
        "        }\n"
        "        if (P.write_exc != 0u) {\n"
        "            exc_ne_out[0] = exc;\n"
        "            exc_ne_out[1] = ne;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
    ;
}

// ---------------------------------------------------------------------------
// Pipeline Cache (MTLMathModeSafe + ARC-Safe Cleanup) & Boys Table Buffer
// ---------------------------------------------------------------------------

typedef struct chem_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLBuffer> boys_tab;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> zero_f32;
    id<MTLComputePipelineState> validate_basis;
    id<MTLComputePipelineState> prep_sp_ind;
    id<MTLComputePipelineState> check_f32_buf;
    id<MTLComputePipelineState> finalize_summary;
    id<MTLComputePipelineState> one_electron;
    id<MTLComputePipelineState> one_electron_sp;
    id<MTLComputePipelineState> schwarz_bf;
    id<MTLComputePipelineState> eri_batch;
    id<MTLComputePipelineState> eri_precomp_sp;
    id<MTLComputePipelineState> eri_precomp_gen;
    id<MTLComputePipelineState> fock_compact_pairs;
    id<MTLComputePipelineState> fock_fill_prims;
    id<MTLComputePipelineState> fock_update_psym;
    id<MTLComputePipelineState> fock_jk_sg;
    id<MTLComputePipelineState> fock_jk_sg_sp;
    id<MTLComputePipelineState> sgemm;
    id<MTLComputePipelineState> syev_ql;
    id<MTLComputePipelineState> add_hcore;
    id<MTLComputePipelineState> symmetrize;
    id<MTLComputePipelineState> lowdin_x;
    id<MTLComputePipelineState> form_density;
    id<MTLComputePipelineState> scf_init_state;
    id<MTLComputePipelineState> scf_fock_energy;
    id<MTLComputePipelineState> scf_comm_norm;
    id<MTLComputePipelineState> scf_check_conv;
    id<MTLComputePipelineState> scf_diis_step;
    id<MTLComputePipelineState> scf_copy_outputs;
    id<MTLComputePipelineState> dft_basis;
    id<MTLComputePipelineState> dft_xc_weight;
    id<MTLComputePipelineState> dft_reduce_chunk;
    id<MTLComputePipelineState> dft_symmetrize;
} chem_gpu_cache;

static pthread_mutex_t g_chem_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static chem_gpu_cache *g_chem_caches[8];
static int g_chem_cache_count = 0;

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "missing Metal chem function '%s'",
                     name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msz > 0u) {
        snprintf(msg, msz, "Metal chem PSO '%s' failed: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "?");
    }
    return pso;
}

static void free_chem_cache(chem_gpu_cache *c)
{
    if (c == NULL) return;
    c->dev = nil;
    c->lib = nil;
    c->ro_dummy = nil;
    c->boys_tab = nil;
    c->zero_u32 = nil;
    c->zero_f32 = nil;
    c->validate_basis = nil;
    c->prep_sp_ind = nil;
    c->check_f32_buf = nil;
    c->finalize_summary = nil;
    c->one_electron = nil;
    c->one_electron_sp = nil;
    c->schwarz_bf = nil;
    c->eri_batch = nil;
    c->eri_precomp_sp = nil;
    c->eri_precomp_gen = nil;
    c->fock_compact_pairs = nil;
    c->fock_fill_prims = nil;
    c->fock_update_psym = nil;
    c->fock_jk_sg = nil;
    c->fock_jk_sg_sp = nil;
    c->sgemm = nil;
    c->syev_ql = nil;
    c->add_hcore = nil;
    c->symmetrize = nil;
    c->lowdin_x = nil;
    c->form_density = nil;
    c->scf_init_state = nil;
    c->scf_fock_energy = nil;
    c->scf_comm_norm = nil;
    c->scf_check_conv = nil;
    c->scf_diis_step = nil;
    c->scf_copy_outputs = nil;
    c->dft_basis = nil;
    c->dft_xc_weight = nil;
    c->dft_reduce_chunk = nil;
    c->dft_symmetrize = nil;
    free(c);
}

static chem_gpu_cache *get_chem_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msz)
{
    pthread_mutex_lock(&g_chem_cache_lock);
    for (int i = 0; i < g_chem_cache_count; i++) {
        if (g_chem_caches[i]->dev == dev) {
            chem_gpu_cache *res = g_chem_caches[i];
            pthread_mutex_unlock(&g_chem_cache_lock);
            return res;
        }
    }
    pthread_mutex_unlock(&g_chem_cache_lock);

    @autoreleasepool {
        NSString *src = [chem_metal_source_part1()
            stringByAppendingString:chem_metal_source_part2()];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && \
    __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if ([opts respondsToSelector:@selector(setMathMode:)]) {
            opts.mathMode = MTLMathModeSafe;
        }
#else
        opts.fastMathEnabled = NO;
#endif
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                               options:opts
                                                 error:&err];
        if (lib == nil) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "Metal chem compile failed: %s",
                         err != nil ? err.localizedDescription.UTF8String : "?");
            }
            return NULL;
        }
        chem_gpu_cache *c =
            (chem_gpu_cache *)calloc(1u, sizeof(chem_gpu_cache));
        if (c == NULL) return NULL;
        c->dev = dev;
        c->lib = lib;
        c->ro_dummy = [dev newBufferWithLength:256u
                                       options:MTLResourceStorageModePrivate];
        const float *btab = bm_chem_boys_table_ptr();
        c->boys_tab = [dev newBufferWithBytes:btab
                                       length:CHEM_BOYS_TABLE_FLOATS *
                                              sizeof(float)
                                      options:MTLResourceStorageModeShared];
        c->zero_u32 = make_pso(dev, lib, @"chem_zero_u32", msg, msz);
        c->zero_f32 = make_pso(dev, lib, @"chem_zero_f32", msg, msz);
        c->validate_basis =
            make_pso(dev, lib, @"chem_validate_basis", msg, msz);
        c->prep_sp_ind = make_pso(dev, lib, @"chem_prep_sp_ind", msg, msz);
        c->check_f32_buf = make_pso(dev, lib, @"chem_check_f32_buf", msg, msz);
        c->finalize_summary =
            make_pso(dev, lib, @"chem_finalize_summary", msg, msz);
        c->one_electron =
            make_pso(dev, lib, @"chem_one_electron_f32", msg, msz);
        c->one_electron_sp =
            make_pso(dev, lib, @"chem_one_electron_sp_f32", msg, msz);
        c->schwarz_bf = make_pso(dev, lib, @"chem_schwarz_bf_f32", msg, msz);
        c->eri_batch = make_pso(dev, lib, @"chem_eri_batch_f32", msg, msz);
        c->eri_precomp_sp =
            make_pso(dev, lib, @"chem_eri_precomp_sp_f32", msg, msz);
        c->eri_precomp_gen =
            make_pso(dev, lib, @"chem_eri_precomp_gen_f32", msg, msz);
        c->fock_compact_pairs =
            make_pso(dev, lib, @"chem_fock_compact_pairs", msg, msz);
        c->fock_fill_prims =
            make_pso(dev, lib, @"chem_fock_fill_prims", msg, msz);
        c->fock_update_psym =
            make_pso(dev, lib, @"chem_fock_update_psym", msg, msz);
        c->fock_jk_sg = make_pso(dev, lib, @"chem_fock_jk_sg_f32", msg, msz);
        c->fock_jk_sg_sp =
            make_pso(dev, lib, @"chem_fock_jk_sg_sp_f32", msg, msz);
        c->sgemm = make_pso(dev, lib, @"chem_sgemm_f32", msg, msz);
        c->syev_ql = make_pso(dev, lib, @"chem_syev_ql_f32", msg, msz);
        c->add_hcore = make_pso(dev, lib, @"chem_add_hcore_f32", msg, msz);
        c->symmetrize = make_pso(dev, lib, @"chem_symmetrize_f32", msg, msz);
        c->lowdin_x = make_pso(dev, lib, @"chem_lowdin_x_f32", msg, msz);
        c->form_density =
            make_pso(dev, lib, @"chem_form_density_f32", msg, msz);
        c->scf_init_state =
            make_pso(dev, lib, @"chem_scf_init_state", msg, msz);
        c->scf_fock_energy =
            make_pso(dev, lib, @"chem_scf_fock_energy_f32", msg, msz);
        c->scf_comm_norm =
            make_pso(dev, lib, @"chem_scf_comm_norm_f32", msg, msz);
        c->scf_check_conv =
            make_pso(dev, lib, @"chem_scf_check_conv", msg, msz);
        c->scf_diis_step =
            make_pso(dev, lib, @"chem_scf_diis_step_f32", msg, msz);
        c->scf_copy_outputs =
            make_pso(dev, lib, @"chem_scf_copy_outputs", msg, msz);
        c->dft_basis = make_pso(dev, lib, @"chem_dft_basis_f32", msg, msz);
        c->dft_xc_weight =
            make_pso(dev, lib, @"chem_dft_xc_weight_f32", msg, msz);
        c->dft_reduce_chunk =
            make_pso(dev, lib, @"chem_dft_reduce_chunk", msg, msz);
        c->dft_symmetrize =
            make_pso(dev, lib, @"chem_dft_symmetrize_f32", msg, msz);

        if (c->ro_dummy == nil || c->boys_tab == nil || c->zero_u32 == nil ||
            c->zero_f32 == nil || c->validate_basis == nil ||
            c->prep_sp_ind == nil || c->check_f32_buf == nil ||
            c->finalize_summary == nil || c->one_electron == nil ||
            c->one_electron_sp == nil || c->schwarz_bf == nil ||
            c->eri_batch == nil || c->eri_precomp_sp == nil ||
            c->eri_precomp_gen == nil || c->fock_compact_pairs == nil ||
            c->fock_fill_prims == nil || c->fock_update_psym == nil ||
            c->fock_jk_sg == nil || c->fock_jk_sg_sp == nil ||
            c->sgemm == nil || c->syev_ql == nil ||
            c->add_hcore == nil || c->symmetrize == nil ||
            c->lowdin_x == nil || c->form_density == nil ||
            c->scf_init_state == nil || c->scf_fock_energy == nil ||
            c->scf_comm_norm == nil || c->scf_check_conv == nil ||
            c->scf_diis_step == nil || c->scf_copy_outputs == nil ||
            c->dft_basis == nil || c->dft_xc_weight == nil ||
            c->dft_reduce_chunk == nil || c->dft_symmetrize == nil) {
            free_chem_cache(c);
            return NULL;
        }

        pthread_mutex_lock(&g_chem_cache_lock);
        for (int i = 0; i < g_chem_cache_count; i++) {
            if (g_chem_caches[i]->dev == dev) {
                chem_gpu_cache *ex = g_chem_caches[i];
                pthread_mutex_unlock(&g_chem_cache_lock);
                free_chem_cache(c);
                return ex;
            }
        }
        if (g_chem_cache_count < 8) {
            g_chem_caches[g_chem_cache_count++] = c;
        }
        pthread_mutex_unlock(&g_chem_cache_lock);
        return c;
    }
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

enum {
    CHEM_SC_PRIV_ERR = 0,
    CHEM_SC_PRIV_SINK = 1,
    CHEM_SC_PRIV_BF_SH = 2,
    CHEM_SC_PRIV_BF_CP = 3,
    CHEM_SC_PRIV_QMAT = 4,
    CHEM_SC_PRIV_SYMP = 5,
    CHEM_SC_PRIV_SYMM = 6,
    CHEM_SC_PRIV_PPRIM = 7,
    CHEM_SC_PRIV_PSYM = 8,
    CHEM_SC_PRIV_ROFF = 9,
    CHEM_SC_PRIV_RNBR = 10,
    CHEM_SC_PRIV_RPIDX = 11,
    CHEM_SC_PRIV_RQ = 12,
    CHEM_SC_PRIV_RCUR = 13,
    CHEM_SC_PRIV_CNTS = 14,
    // SCF scratch slots
    CHEM_SC_PRIV_S = 15,
    CHEM_SC_PRIV_T = 16,
    CHEM_SC_PRIV_V = 17,
    CHEM_SC_PRIV_H = 18,
    CHEM_SC_PRIV_X = 19,
    CHEM_SC_PRIV_F = 20,
    CHEM_SC_PRIV_FUSE = 21,
    CHEM_SC_PRIV_J = 22,
    CHEM_SC_PRIV_K = 23,
    CHEM_SC_PRIV_P = 24,
    CHEM_SC_PRIV_C = 25,
    CHEM_SC_PRIV_W1 = 26,
    CHEM_SC_PRIV_W2 = 27,
    CHEM_SC_PRIV_QT = 28,
    CHEM_SC_PRIV_RAO = 29,
    CHEM_SC_PRIV_DIIS_F = 30,
    CHEM_SC_PRIV_DIIS_E = 31,
    CHEM_SC_PRIV_SEIG = 32,
    CHEM_SC_PRIV_SCF_ST = 33,
    CHEM_SC_PRIV_IND = 34,
    // DFT scratch slots
    CHEM_SC_PRIV_PHI = 35,
    CHEM_SC_PRIV_GX = 36,
    CHEM_SC_PRIV_GY = 37,
    CHEM_SC_PRIV_GZ = 38,
    CHEM_SC_PRIV_U = 39,
    CHEM_SC_PRIV_W = 40,
    CHEM_SC_PRIV_MTOT = 41,
    CHEM_SC_PRIV_PEXC = 42,
    CHEM_SC_PRIV_PNE = 43,
    CHEM_SC_PRIV_DACC = 44,
    CHEM_SC_PRIV_COUNT = 45
};

enum {
    CHEM_SC_SH_STAT = 0, // [0..15]: float4 summary, [16..31]: uint4 counts
    CHEM_SC_SH_VXC_G = 1, // HETERO GPU partial Vxc
    CHEM_SC_SH_COUNT = 2
};

@interface BmChemScratch : NSObject {
  @public
    id<MTLBuffer> _priv[CHEM_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[CHEM_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmChemScratch
- (void)dealloc
{
    for (int i = 0; i < CHEM_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < CHEM_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmChemScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

static int ensure_sh(BmChemScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmChemScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmChemScratch *> *_slots;
}
- (BmChemScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmChemScratch *)sc;
@end

@implementation BmChemScratchPool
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
- (BmChemScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmChemScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmChemScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmChemScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmChemScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle & Adaptive BM_CHEM_HETERO Calibration
// ---------------------------------------------------------------------------

enum {
    CHEM_OP_1E = 0,
    CHEM_OP_ERI = 1,
    CHEM_OP_FOCK = 2,
    CHEM_OP_DFT = 3,
    CHEM_OP_COUNT = 4
};

typedef struct chem_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    uint32_t wake_cnt;
    uint32_t imbal_cnt;
    uint64_t last_end_ns;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} chem_hetero_state;

struct bm_gpu_chem {
    bm_chem_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    chem_gpu_cache *cache;
    BmChemScratch *sync_scratch;
    BmChemScratchPool *encode_pool;
    float user_split_frac;
    float *host_vxc_cpu; // cached host scratch for DFT HETERO merge
    size_t host_vxc_cap;
    chem_hetero_state hetero[CHEM_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_chem_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static chem_gpu_cache *lazy_cache_build(bm_gpu_chem *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    chem_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_chem_build_lock);
    if (c->cache == NULL) {
        chem_gpu_cache *built = get_chem_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    chem_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_chem_build_lock);
    return out;
}

static chem_gpu_cache *lazy_cache_get(const bm_gpu_chem *ctx_in)
{
    return lazy_cache_build((bm_gpu_chem *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_chem *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + CHEM_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_chem *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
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

static bm_status summary_err_to_status(float err_code)
{
    if (err_code == 1.0f) return BM_ERR_NONFINITE;
    if (err_code == 2.0f) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * CHEM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else if (cur >= *slot) {
        *slot = CHEM_HETERO_RATE_WEIGHT * cur +
                (1.0 - CHEM_HETERO_RATE_WEIGHT) * (*slot);
    } else {
        *slot = 0.20 * cur + 0.80 * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > CHEM_HETERO_OH_CAP_NS) ns = CHEM_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_chem *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    chem_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return 0;
    if (tr->calls < 2u) return 0;
    if (tr->calls < 2u + CHEM_HETERO_CAL_CALLS) return 1;
    const uint64_t now = bm_cpu_now_ns();
    if (tr->last_end_ns > 0ull && now > tr->last_end_ns + 20000000ull) {
        tr->wake_cnt = 4u;
        tr->recal = 0u;
        return 0;
    }
    return tr->recal != 0u ? 1 : 0;
}

static void hetero_record_cpu_fallback(bm_gpu_chem *eng, int op, uint64_t key,
                                       double init_frac)
{
    if (eng->user_split_frac > 0.0f) return;
    chem_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->last_end_ns = bm_cpu_now_ns();
    if ((tr->calls & 63u) == 0u) {
        tr->gpu_rate = 0.0;
        tr->gpu_frac = init_frac;
        tr->recal = 1u;
    } else {
        tr->gpu_frac = 0.0;
        tr->recal = 0u;
    }
}

static double hetero_choose_frac(bm_gpu_chem *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    chem_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->recal != 0u && tr->gpu_frac <= 0.0) {
        tr->gpu_frac = CHEM_HETERO_MIN_FRAC;
        return CHEM_HETERO_MIN_FRAC;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        if (tr->recal != 0u && tr->gpu_frac < init_frac * 0.65 &&
            total_work / tr->cpu_rate > tr->gpu_launch_ns * 1.5) {
            return init_frac;
        }
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) return CHEM_HETERO_MIN_FRAC;
            return 0.0;
        }
        if (f < CHEM_HETERO_MIN_FRAC) f = CHEM_HETERO_MIN_FRAC;
        if (f > CHEM_HETERO_MAX_FRAC) f = CHEM_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= CHEM_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)CHEM_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_chem *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, uint64_t wall_ns,
                          uint64_t end_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    chem_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    int need_recal = 0;
    if (used_wait_ts && gpu_ns > 0ull) {
        const double prev_gr = tr->gpu_rate;
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
        if (prev_gr > 0.0 && tr->gpu_rate > prev_gr * CHEM_HETERO_SNAP_RATIO) {
            need_recal = 1;
        }
        tr->imbal_cnt = 0u;
    } else if (wall_ns > 0ull && cpu_ns > 0ull) {
        const uint64_t wait_ns = (wall_ns > cpu_ns) ? (wall_ns - cpu_ns) : 0ull;
        if (wait_ns * 3ull > cpu_ns && wall_ns > 150000ull &&
            tr->gpu_frac > CHEM_HETERO_MIN_FRAC + 0.03) {
            tr->imbal_cnt++;
            if (tr->imbal_cnt >= 3u) {
                need_recal = 1;
                tr->imbal_cnt = 0u;
            }
        } else {
            tr->imbal_cnt = 0u;
        }
    }
    if (tr->wake_cnt > 0u) {
        tr->wake_cnt--;
        if (tr->wake_cnt == 0u) need_recal = 1;
    }
    tr->last_end_ns = end_ns;
    tr->calls++;
    tr->recal = (need_recal || tr->calls == 8u || tr->calls == 16u ||
                 (tr->calls > 0u && (tr->calls & 63u) == 0u))
                    ? 1u
                    : 0u;
}

static uint32_t compute_aligned_gpu_count(uint32_t total, uint64_t align,
                                          double frac)
{
    if (align == 0ull) align = 1ull;
    if ((uint64_t)total < 2ull * align) return total;
    const uint64_t max_gpu = (((uint64_t)total - align) / align) * align;
    if (max_gpu < align) return total;
    uint64_t g = f64_to_u64_nearest((double)total * frac);
    g = ((g + align / 2ull) / align) * align;
    if (g < align) g = align;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

// Upper-triangle row split balanced by cumulative upper-triangle pairs
// W(r) = r*N - r*(r-1)/2 ~ frac * N*(N+1)/2, aligned to cacheline row step.
static uint32_t compute_aligned_tri_split(uint32_t n, uint64_t align,
                                          double frac)
{
    if (align == 0ull) align = 1ull;
    if ((uint64_t)n < 2ull * align) return n;
    const uint64_t max_gpu = (((uint64_t)n - align) / align) * align;
    if (max_gpu < align) return n;
    const double rf = (double)n * (1.0 - sqrt(fmax(0.0, 1.0 - frac)));
    uint64_t g = f64_to_u64_nearest(rf);
    g = ((g + align / 2ull) / align) * align;
    if (g < align) g = align;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static inline uint64_t tri_pair_count(uint32_t n, uint32_t rows)
{
    return (uint64_t)rows * (uint64_t)n -
           ((uint64_t)rows * (uint64_t)(rows > 0u ? rows - 1u : 0u)) / 2ull;
}

static void mirror_lower_tri_f32(float *m, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i + 1u; j < n; j++) {
            m[(size_t)j * n + i] = m[(size_t)i * n + j];
        }
    }
}

static bm_chem_mode resolve_mode(bm_gpu_chem *eng, int any_priv, uint64_t work)
{
    if (eng->mode == BM_CHEM_CPU) return BM_CHEM_CPU;
    if (eng->mode == BM_CHEM_GPU) return BM_CHEM_GPU;
    if (eng->mode == BM_CHEM_HETERO) return BM_CHEM_HETERO;
    if (any_priv) return BM_CHEM_GPU;
    if (work < CHEM_AUTO_GPU_MIN_WORK) return BM_CHEM_CPU;
    return BM_CHEM_GPU;
}

bm_status bm_gpu_chem_create(void *device, void *queue, bm_chem_mode mode,
                             bm_gpu_chem **out, char *message,
                             size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_chem_create arguments");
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
        BmChemScratch *sync_sc = [[BmChemScratch alloc] init];
        BmChemScratchPool *pool = [[BmChemScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_chem *eng = (bm_gpu_chem *)calloc(1u, sizeof(bm_gpu_chem));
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
    if (mode != BM_CHEM_CPU && mode != BM_CHEM_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_chem_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_chem_free(bm_gpu_chem *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        free(ctx->host_vxc_cpu);
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_chem_set_split(bm_gpu_chem *ctx, float gpu_frac)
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
// Internal Single-CB Core Encoders (Pre-Allocate ALL Scratch First!)
// ---------------------------------------------------------------------------

typedef struct gpu_bf_pair_sz_check {
    uint16_t a, b;
    uint8_t lx, ly, lz, pad0;
    uint16_t n_prim, pad1;
    uint32_t prim_off;
    float q_bound, ncart_ab;
} gpu_bf_pair_sz_check;
_Static_assert(sizeof(gpu_bf_pair_sz_check) == 24u,
               "GpuBfPair host/device layout mismatch");

typedef struct gpu_pair_prim_sz_check {
    float gamma, px, py, pz, cc_k;
    float Ex[5], Ey[5], Ez[5];
} gpu_pair_prim_sz_check;

static uint64_t estimate_max_pp_count(const bm_chem_basis_desc *b,
                                      id<MTLBuffer> shell_meta_buf,
                                      size_t shell_meta_off)
{
    if (!is_private_buf(shell_meta_buf) && shell_meta_buf != nil) {
        const uint32_t *sm =
            (const uint32_t *)((const uint8_t *)shell_meta_buf.contents +
                               shell_meta_off);
        uint64_t sum_np = 0ull;
        uint64_t sum_np2 = 0ull;
        for (uint32_t s = 0u; s < b->n_shells; s++) {
            uint32_t L = sm[4u * s + 0u];
            uint32_t nprim = sm[4u * s + 2u];
            uint32_t nc = L <= 2u ? bm_chem_shell_ncart(L) : 6u;
            if (nprim == 0u || nprim > BM_CHEM_MAX_PRIM) {
                nprim = BM_CHEM_MAX_PRIM;
            }
            sum_np += (uint64_t)nc * (uint64_t)nprim;
            sum_np2 += (uint64_t)nc * (uint64_t)nprim * (uint64_t)nprim;
        }
        return (sum_np * sum_np + sum_np2) / 2ull + 16ull;
    }
    uint64_t s1 = 6ull * (uint64_t)b->n_prims;
    uint64_t s2 = 16ull * (uint64_t)b->n_bf;
    uint64_t smax = s1 < s2 ? s1 : s2;
    uint64_t b1 = (smax * (smax + 16ull)) / 2ull + 16ull;
    uint64_t b2 = (((uint64_t)b->n_bf * ((uint64_t)b->n_bf + 1ull)) / 2ull) *
                  256ull +
                  16ull;
    return b1 < b2 ? b1 : b2;
}

static bm_status encode_zero_and_validate(
    chem_gpu_cache *c, id<MTLCommandBuffer> cb, BmChemScratch *sc,
    const bm_chem_basis_desc *b, id<MTLBuffer> atoms, size_t atoms_off,
    int check_atoms, int check_atom_pairs, id<MTLBuffer> sgeom,
    size_t sgeom_off, id<MTLBuffer> smeta, size_t smeta_off,
    id<MTLBuffer> prims, size_t prims_off)
{
    if (!check_tg_fit(c->zero_u32, 32u) ||
        !check_tg_fit(c->validate_basis, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    uint32_t four = 4u;
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:0u];
    [enc setBytes:&four length:sizeof four atIndex:1u];
    [enc dispatchThreads:MTLSizeMake(4u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(4u, 1u, 1u)];

    gpu_chem_val_p vp = {b->n_atoms,
                         b->n_shells,
                         b->n_bf,
                         b->n_prims,
                         check_atoms ? 1u : 0u,
                         check_atom_pairs ? 1u : 0u,
                         0u,
                         0u};
    [enc setComputePipelineState:c->validate_basis];
    [enc setBuffer:(atoms != nil ? atoms : c->ro_dummy)
            offset:(atoms != nil ? atoms_off : 0u)
           atIndex:0u];
    [enc setBuffer:sgeom offset:sgeom_off atIndex:1u];
    [enc setBuffer:smeta offset:smeta_off atIndex:2u];
    [enc setBuffer:prims offset:prims_off atIndex:3u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_SH] offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_CP] offset:0u atIndex:5u];
    [enc setBuffer:(check_atom_pairs ? sc->_priv[CHEM_SC_PRIV_SCF_ST]
                                     : sc->_priv[CHEM_SC_PRIV_SINK])
            offset:0u
           atIndex:6u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:7u];
    [enc setBytes:&vp length:sizeof vp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_finalize_summary(chem_gpu_cache *c,
                                         id<MTLCommandBuffer> cb,
                                         BmChemScratch *sc,
                                         id<MTLBuffer> sum_buf, size_t sum_off,
                                         id<MTLBuffer> cnt_buf, size_t cnt_off,
                                         uint32_t count, uint32_t mode)
{
    if (!check_tg_fit(c->finalize_summary, 1u)) return BM_ERR_UNSUPPORTED;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    gpu_chem_sum_p sp = {count, mode, 0u, 0u};
    [enc setComputePipelineState:c->finalize_summary];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:0u];
    [enc setBuffer:(mode == 1u ? sc->_priv[CHEM_SC_PRIV_SCF_ST] : c->ro_dummy)
            offset:0u
           atIndex:1u];
    [enc setBuffer:(mode == 2u ? sc->_priv[CHEM_SC_PRIV_DACC] : c->ro_dummy)
            offset:0u
           atIndex:2u];
    [enc setBuffer:(sum_buf != nil ? sum_buf : sc->_priv[CHEM_SC_PRIV_SINK])
            offset:(sum_buf != nil ? sum_off : 0u)
           atIndex:3u];
    [enc setBuffer:(cnt_buf != nil ? cnt_buf : sc->_priv[CHEM_SC_PRIV_SINK])
            offset:(cnt_buf != nil ? cnt_off : 0u)
           atIndex:4u];
    [enc setBytes:&sp length:sizeof sp atIndex:5u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static void encode_sgemm_into(chem_gpu_cache *c,
                              id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> A, size_t A_off, id<MTLBuffer> B,
                              size_t B_off, id<MTLBuffer> C, size_t C_off,
                              uint32_t M, uint32_t N, uint32_t K,
                              uint32_t trans_a, uint32_t accum,
                              id<MTLBuffer> ind_buf, size_t ind_off)
{
    gpu_chem_gemm_p gp = {M, N, K, trans_a, accum, 0u, 0u, 0u};
    [enc setComputePipelineState:c->sgemm];
    [enc setBuffer:A offset:A_off atIndex:0u];
    [enc setBuffer:B offset:B_off atIndex:1u];
    [enc setBuffer:C offset:C_off atIndex:2u];
    [enc setBytes:&gp length:sizeof gp atIndex:3u];
    if (ind_buf != nil) {
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf
                               indirectBufferOffset:ind_off
                              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        uint32_t gx = (N + 31u) / 32u;
        uint32_t gy = (M + 31u) / 32u;
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
}

// 1. One-electron core encoder
static bm_status encode_one_electron_core(
    bm_gpu_chem *eng, id<MTLCommandBuffer> cb, BmChemScratch *sc,
    id<MTLBuffer> atoms, size_t atoms_off, id<MTLBuffer> sgeom,
    size_t sgeom_off, id<MTLBuffer> smeta, size_t smeta_off,
    id<MTLBuffer> prims, size_t prims_off, id<MTLBuffer> s_out,
    size_t s_out_off, id<MTLBuffer> t_out, size_t t_out_off,
    id<MTLBuffer> v_out, size_t v_out_off, id<MTLBuffer> sum_buf,
    size_t sum_off, id<MTLBuffer> cnt_buf, size_t cnt_off,
    const bm_chem_one_electron_params *params, uint32_t row_start,
    uint32_t row_end, uint32_t mirror_lower)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    chem_gpu_cache *c = lazy_cache_get(eng);
    const bm_chem_basis_desc *b = &params->basis;
    if (!check_tg_fit(c->zero_u32, 32u) ||
        !check_tg_fit(c->validate_basis, 256u) ||
        !check_tg_fit(c->prep_sp_ind, 1u) ||
        !check_tg_fit(c->one_electron, 256u) ||
        !check_tg_fit(c->one_electron_sp, 256u) ||
        !check_tg_fit(c->finalize_summary, 1u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, CHEM_SC_PRIV_ERR, 64u) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_SINK, 256u) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_IND, 128u) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_BF_SH, (size_t)b->n_bf * 4u) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_BF_CP, (size_t)b->n_bf * 4u)) {
        return BM_ERR_METAL;
    }

    bm_status vst = encode_zero_and_validate(
        c, cb, sc, b, atoms, atoms_off, 1, 0, sgeom, sgeom_off, smeta,
        smeta_off, prims, prims_off);
    if (vst != BM_OK) return vst;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    const uint32_t sh_g = (b->n_shells + 15u) / 16u;
    const uint32_t gsz[4] = {sh_g, sh_g, 1u, 0u};
    [enc setComputePipelineState:c->prep_sp_ind];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_IND] offset:0u atIndex:1u];
    [enc setBytes:gsz length:sizeof gsz atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    gpu_chem_1e_p op = {b->n_atoms, b->n_shells, b->n_bf, row_start,
                        row_end,    mirror_lower, 0u,      0u};
    [enc setComputePipelineState:c->one_electron_sp];
    [enc setBuffer:atoms offset:atoms_off atIndex:0u];
    [enc setBuffer:sgeom offset:sgeom_off atIndex:1u];
    [enc setBuffer:smeta offset:smeta_off atIndex:2u];
    [enc setBuffer:prims offset:prims_off atIndex:3u];
    [enc setBuffer:c->boys_tab offset:0u atIndex:4u];
    [enc setBuffer:s_out offset:s_out_off atIndex:5u];
    [enc setBuffer:t_out offset:t_out_off atIndex:6u];
    [enc setBuffer:v_out offset:v_out_off atIndex:7u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:8u];
    [enc setBytes:&op length:sizeof op atIndex:9u];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[CHEM_SC_PRIV_IND]
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    [enc setComputePipelineState:c->one_electron];
    [enc setBuffer:atoms offset:atoms_off atIndex:0u];
    [enc setBuffer:sgeom offset:sgeom_off atIndex:1u];
    [enc setBuffer:smeta offset:smeta_off atIndex:2u];
    [enc setBuffer:prims offset:prims_off atIndex:3u];
    [enc setBuffer:c->boys_tab offset:0u atIndex:4u];
    [enc setBuffer:s_out offset:s_out_off atIndex:5u];
    [enc setBuffer:t_out offset:t_out_off atIndex:6u];
    [enc setBuffer:v_out offset:v_out_off atIndex:7u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:8u];
    [enc setBytes:&op length:sizeof op atIndex:9u];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[CHEM_SC_PRIV_IND]
                           indirectBufferOffset:12u
                          threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, row_end - row_start, 0u);
    }
    return BM_OK;
}

static int prealloc_fock_scratch(BmChemScratch *sc, id<MTLDevice> dev,
                                 const bm_chem_basis_desc *b,
                                 id<MTLBuffer> smeta, size_t smeta_off);
static void encode_fock_precomp_into(chem_gpu_cache *c,
                                     id<MTLComputeCommandEncoder> enc,
                                     BmChemScratch *sc,
                                     const bm_chem_basis_desc *b,
                                     id<MTLBuffer> sgeom, size_t sgeom_off,
                                     id<MTLBuffer> smeta, size_t smeta_off,
                                     id<MTLBuffer> prims, size_t prims_off,
                                     float schwarz_tol);

// 2. Batched 4-center ERI core encoder
static bm_status encode_eri_core(
    bm_gpu_chem *eng, id<MTLCommandBuffer> cb, BmChemScratch *sc,
    id<MTLBuffer> sgeom, size_t sgeom_off, id<MTLBuffer> smeta,
    size_t smeta_off, id<MTLBuffer> prims, size_t prims_off,
    id<MTLBuffer> quartets, size_t quartets_off, id<MTLBuffer> eri_out,
    size_t eri_out_off, id<MTLBuffer> sum_buf, size_t sum_off,
    id<MTLBuffer> cnt_buf, size_t cnt_off, const bm_chem_eri_params *params,
    uint32_t q_start, uint32_t q_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    chem_gpu_cache *c = lazy_cache_get(eng);
    const bm_chem_basis_desc *b = &params->basis;
    const int use_sw = params->schwarz_tol > 0.0f;
    const int use_precomp = (b->n_bf <= 128u && q_count >= 512u);
    if (!check_tg_fit(c->zero_u32, 32u) ||
        !check_tg_fit(c->validate_basis, 256u) ||
        !check_tg_fit(c->prep_sp_ind, 1u) ||
        !check_tg_fit(c->eri_batch, 256u) ||
        !check_tg_fit(c->eri_precomp_sp, 256u) ||
        !check_tg_fit(c->eri_precomp_gen, 256u) ||
        ((use_sw || use_precomp) && !check_tg_fit(c->schwarz_bf, 256u)) ||
        (use_precomp && (!check_tg_fit(c->fock_compact_pairs, 256u) ||
                         !check_tg_fit(c->fock_fill_prims, 256u))) ||
        !check_tg_fit(c->finalize_summary, 1u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (use_precomp) {
        if (!prealloc_fock_scratch(sc, eng->dev, b, smeta, smeta_off) ||
            !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_IND, 128u)) {
            return BM_ERR_METAL;
        }
    } else {
        const size_t q_bytes =
            use_sw ? ((size_t)b->n_bf * (size_t)b->n_bf * sizeof(float)) : 64u;
        if (!ensure_priv(sc, eng->dev, CHEM_SC_PRIV_ERR, 64u) ||
            !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_SINK, 256u) ||
            !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_BF_SH,
                         (size_t)b->n_bf * 4u) ||
            !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_BF_CP,
                         (size_t)b->n_bf * 4u) ||
            !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_QMAT, q_bytes)) {
            return BM_ERR_METAL;
        }
    }

    bm_status vst = encode_zero_and_validate(
        c, cb, sc, b, nil, 0u, 0, 0, sgeom, sgeom_off, smeta, smeta_off, prims,
        prims_off);
    if (vst != BM_OK) return vst;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    gpu_chem_eri_p ep = {b->n_bf, q_start, q_count, use_sw ? 1u : 0u,
                         params->schwarz_tol, 0u, 0u, 0u};
    if (use_precomp) {
        encode_fock_precomp_into(c, enc, sc, b, sgeom, sgeom_off, smeta,
                                 smeta_off, prims, prims_off,
                                 params->schwarz_tol);
        const uint32_t q_tgs = (q_count + 255u) / 256u;
        const uint32_t gsz[4] = {q_tgs, 1u, 1u, 0u};
        [enc setComputePipelineState:c->prep_sp_ind];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_IND] offset:0u atIndex:1u];
        [enc setBytes:gsz length:sizeof gsz atIndex:2u];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        [enc setComputePipelineState:c->eri_precomp_sp];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMP] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PPRIM] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMM] offset:0u atIndex:2u];
        [enc setBuffer:quartets offset:quartets_off atIndex:3u];
        [enc setBuffer:c->boys_tab offset:0u atIndex:4u];
        [enc setBuffer:eri_out offset:eri_out_off atIndex:5u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:6u];
        [enc setBytes:&ep length:sizeof ep atIndex:7u];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[CHEM_SC_PRIV_IND]
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->eri_precomp_gen];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMP] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PPRIM] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMM] offset:0u atIndex:2u];
        [enc setBuffer:quartets offset:quartets_off atIndex:3u];
        [enc setBuffer:c->boys_tab offset:0u atIndex:4u];
        [enc setBuffer:eri_out offset:eri_out_off atIndex:5u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:6u];
        [enc setBytes:&ep length:sizeof ep atIndex:7u];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[CHEM_SC_PRIV_IND]
                               indirectBufferOffset:12u
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        if (use_sw) {
            uint32_t nbf = b->n_bf;
            [enc setComputePipelineState:c->schwarz_bf];
            [enc setBuffer:sgeom offset:sgeom_off atIndex:0u];
            [enc setBuffer:smeta offset:smeta_off atIndex:1u];
            [enc setBuffer:prims offset:prims_off atIndex:2u];
            [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_SH] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_CP] offset:0u atIndex:4u];
            [enc setBuffer:c->boys_tab offset:0u atIndex:5u];
            [enc setBuffer:sc->_priv[CHEM_SC_PRIV_QMAT] offset:0u atIndex:6u];
            [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:7u];
            [enc setBytes:&nbf length:sizeof nbf atIndex:8u];
            [enc dispatchThreads:MTLSizeMake(nbf, nbf, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        }
        [enc setComputePipelineState:c->eri_batch];
        [enc setBuffer:sgeom offset:sgeom_off atIndex:0u];
        [enc setBuffer:smeta offset:smeta_off atIndex:1u];
        [enc setBuffer:prims offset:prims_off atIndex:2u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_SH] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_CP] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_QMAT] offset:0u atIndex:5u];
        [enc setBuffer:quartets offset:quartets_off atIndex:6u];
        [enc setBuffer:c->boys_tab offset:0u atIndex:7u];
        [enc setBuffer:eri_out offset:eri_out_off atIndex:8u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:9u];
        [enc setBytes:&ep length:sizeof ep atIndex:10u];
        [enc dispatchThreads:MTLSizeMake(q_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, q_count, 0u);
    }
    return BM_OK;
}

static int prealloc_fock_scratch(BmChemScratch *sc, id<MTLDevice> dev,
                                 const bm_chem_basis_desc *b,
                                 id<MTLBuffer> smeta, size_t smeta_off)
{
    const size_t n = b->n_bf;
    const size_t nn = n * n;
    const size_t max_sym = (n * (n + 1u)) / 2u;
    const uint64_t max_pp = estimate_max_pp_count(b, smeta, smeta_off);
    size_t pp_bytes = 0u;
    if (max_pp > (uint64_t)(SIZE_MAX / sizeof(gpu_pair_prim_sz_check)) ||
        mul_overflow_sz((size_t)max_pp, sizeof(gpu_pair_prim_sz_check),
                        &pp_bytes)) {
        return 0;
    }
    // Cap private pair-prim scratch at 1 GiB to guard pathological hostile sizes.
    if (pp_bytes > (1ull << 30)) return 0;

    return ensure_priv(sc, dev, CHEM_SC_PRIV_ERR, 64u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_SINK, 256u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_BF_SH, n * 4u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_BF_CP, n * 4u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_QMAT, nn * 4u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_SYMP,
                       max_sym * sizeof(gpu_bf_pair_sz_check)) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_SYMM, nn * 4u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_PPRIM, pp_bytes) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_PSYM, max_sym * 4u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_ROFF, (n + 1u) * 4u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_RNBR, nn * 2u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_RPIDX, nn * 4u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_RQ, nn * 4u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_RCUR, n * 4u) &&
           ensure_priv(sc, dev, CHEM_SC_PRIV_CNTS, 64u);
}

static void encode_fock_precomp_into(chem_gpu_cache *c,
                                     id<MTLComputeCommandEncoder> enc,
                                     BmChemScratch *sc,
                                     const bm_chem_basis_desc *b,
                                     id<MTLBuffer> sgeom, size_t sgeom_off,
                                     id<MTLBuffer> smeta, size_t smeta_off,
                                     id<MTLBuffer> prims, size_t prims_off,
                                     float schwarz_tol)
{
    uint32_t nbf = b->n_bf;
    [enc setComputePipelineState:c->schwarz_bf];
    [enc setBuffer:sgeom offset:sgeom_off atIndex:0u];
    [enc setBuffer:smeta offset:smeta_off atIndex:1u];
    [enc setBuffer:prims offset:prims_off atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_SH] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_CP] offset:0u atIndex:4u];
    [enc setBuffer:c->boys_tab offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_QMAT] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:7u];
    [enc setBytes:&nbf length:sizeof nbf atIndex:8u];
    [enc dispatchThreads:MTLSizeMake(nbf, nbf, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    gpu_chem_fock_p fp = {nbf, 0u, nbf, 1u, 1u, 1u, schwarz_tol, 0u};
    [enc setComputePipelineState:c->fock_compact_pairs];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_QMAT] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_SH] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_CP] offset:0u atIndex:2u];
    [enc setBuffer:smeta offset:smeta_off atIndex:3u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMP] offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMM] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ROFF] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RNBR] offset:0u atIndex:7u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RPIDX] offset:0u atIndex:8u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RQ] offset:0u atIndex:9u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RCUR] offset:0u atIndex:10u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_CNTS] offset:0u atIndex:11u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:12u];
    [enc setBytes:&fp length:sizeof fp atIndex:13u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    const uint32_t max_sym = (nbf * (nbf + 1u)) / 2u;
    [enc setComputePipelineState:c->fock_fill_prims];
    [enc setBuffer:sgeom offset:sgeom_off atIndex:0u];
    [enc setBuffer:smeta offset:smeta_off atIndex:1u];
    [enc setBuffer:prims offset:prims_off atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_SH] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_BF_CP] offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMP] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_CNTS] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PPRIM] offset:0u atIndex:7u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:8u];
    [enc dispatchThreads:MTLSizeMake(max_sym, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

// 3. Direct Schwarz-screened J/K Fock build core encoder
static bm_status encode_fock_core(
    bm_gpu_chem *eng, id<MTLCommandBuffer> cb, BmChemScratch *sc,
    id<MTLBuffer> sgeom, size_t sgeom_off, id<MTLBuffer> smeta,
    size_t smeta_off, id<MTLBuffer> prims, size_t prims_off,
    id<MTLBuffer> density, size_t density_off, id<MTLBuffer> j_out,
    size_t j_out_off, id<MTLBuffer> k_out, size_t k_out_off,
    id<MTLBuffer> sum_buf, size_t sum_off, id<MTLBuffer> cnt_buf,
    size_t cnt_off, const bm_chem_fock_params *params, uint32_t row_start,
    uint32_t row_end, uint32_t mirror_lower)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    chem_gpu_cache *c = lazy_cache_get(eng);
    const bm_chem_basis_desc *b = &params->basis;
    if (!check_tg_fit(c->zero_u32, 32u) ||
        !check_tg_fit(c->validate_basis, 256u) ||
        !check_tg_fit(c->prep_sp_ind, 1u) ||
        !check_tg_fit(c->check_f32_buf, 256u) ||
        !check_tg_fit(c->schwarz_bf, 256u) ||
        !check_tg_fit(c->fock_compact_pairs, 256u) ||
        !check_tg_fit(c->fock_fill_prims, 256u) ||
        !check_tg_fit(c->fock_update_psym, 256u) ||
        !check_tg_fit(c->fock_jk_sg, 256u) ||
        !check_tg_fit(c->fock_jk_sg_sp, 256u) ||
        !check_tg_fit(c->finalize_summary, 1u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!prealloc_fock_scratch(sc, eng->dev, b, smeta, smeta_off) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_IND, 128u)) {
        return BM_ERR_METAL;
    }

    bm_status vst = encode_zero_and_validate(
        c, cb, sc, b, nil, 0u, 0, 0, sgeom, sgeom_off, smeta, smeta_off, prims,
        prims_off);
    if (vst != BM_OK) return vst;

    const uint32_t nbf = b->n_bf;
    const uint32_t nn = nbf * nbf;
    const uint32_t max_sym = (nbf * (nbf + 1u)) / 2u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    gpu_chem_chk_f32_p cp = {nn, 1u, 0u, 0u};
    [enc setComputePipelineState:c->check_f32_buf];
    [enc setBuffer:density offset:density_off atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:1u];
    [enc setBytes:&cp length:sizeof cp atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(nn, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    encode_fock_precomp_into(c, enc, sc, b, sgeom, sgeom_off, smeta, smeta_off,
                             prims, prims_off, params->schwarz_tol);

    [enc setComputePipelineState:c->fock_update_psym];
    [enc setBuffer:density offset:density_off atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMP] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_CNTS] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PSYM] offset:0u atIndex:3u];
    [enc setBytes:&nbf length:sizeof nbf atIndex:4u];
    [enc dispatchThreads:MTLSizeMake(max_sym, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    const uint32_t rows = row_end - row_start;
    const uint32_t range_pairs =
        rows * nbf - (rows * (2u * row_start + rows - 1u)) / 2u;
    const uint32_t fock_tgs = (range_pairs + 7u) / 8u;
    const uint32_t fgsz[4] = {fock_tgs, 1u, 1u, 0u};
    [enc setComputePipelineState:c->prep_sp_ind];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_IND] offset:0u atIndex:1u];
    [enc setBytes:fgsz length:sizeof fgsz atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    gpu_chem_fock_p fp = {nbf,
                          row_start,
                          row_end,
                          mirror_lower,
                          j_out != nil ? 1u : 0u,
                          k_out != nil ? 1u : 0u,
                          params->schwarz_tol,
                          0u};
    [enc setComputePipelineState:c->fock_jk_sg_sp];
    [enc setBuffer:density offset:density_off atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PSYM] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMP] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PPRIM] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMM] offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ROFF] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RNBR] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RPIDX] offset:0u atIndex:7u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RQ] offset:0u atIndex:8u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_CNTS] offset:0u atIndex:9u];
    [enc setBuffer:c->boys_tab offset:0u atIndex:10u];
    [enc setBuffer:(j_out != nil ? j_out : sc->_priv[CHEM_SC_PRIV_SINK])
            offset:(j_out != nil ? j_out_off : 0u)
           atIndex:11u];
    [enc setBuffer:(k_out != nil ? k_out : sc->_priv[CHEM_SC_PRIV_SINK])
            offset:(k_out != nil ? k_out_off : 0u)
           atIndex:12u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:13u];
    [enc setBytes:&fp length:sizeof fp atIndex:14u];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[CHEM_SC_PRIV_IND]
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->fock_jk_sg];
    [enc setBuffer:density offset:density_off atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PSYM] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMP] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PPRIM] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMM] offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ROFF] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RNBR] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RPIDX] offset:0u atIndex:7u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RQ] offset:0u atIndex:8u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_CNTS] offset:0u atIndex:9u];
    [enc setBuffer:c->boys_tab offset:0u atIndex:10u];
    [enc setBuffer:(j_out != nil ? j_out : sc->_priv[CHEM_SC_PRIV_SINK])
            offset:(j_out != nil ? j_out_off : 0u)
           atIndex:11u];
    [enc setBuffer:(k_out != nil ? k_out : sc->_priv[CHEM_SC_PRIV_SINK])
            offset:(k_out != nil ? k_out_off : 0u)
           atIndex:12u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:13u];
    [enc setBytes:&fp length:sizeof fp atIndex:14u];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[CHEM_SC_PRIV_IND]
                           indirectBufferOffset:12u
                          threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, rows, 0u);
    }
    return BM_OK;
}

// 4. Single-CB Direct RHF-SCF + Pulay DIIS core encoder
static bm_status encode_rhf_scf_core(
    bm_gpu_chem *eng, id<MTLCommandBuffer> cb, BmChemScratch *sc,
    id<MTLBuffer> atoms, size_t atoms_off, id<MTLBuffer> sgeom,
    size_t sgeom_off, id<MTLBuffer> smeta, size_t smeta_off,
    id<MTLBuffer> prims, size_t prims_off, id<MTLBuffer> dens_out,
    size_t dens_out_off, id<MTLBuffer> fock_out, size_t fock_out_off,
    id<MTLBuffer> eps_out, size_t eps_out_off, id<MTLBuffer> coeff_out,
    size_t coeff_out_off, id<MTLBuffer> en_out, size_t en_out_off,
    id<MTLBuffer> sum_buf, size_t sum_off, id<MTLBuffer> cnt_buf,
    size_t cnt_off, const bm_chem_rhf_scf_params *params)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    chem_gpu_cache *c = lazy_cache_get(eng);
    const bm_chem_basis_desc *b = &params->basis;
    if (!check_tg_fit(c->zero_u32, 32u) ||
        !check_tg_fit(c->validate_basis, 256u) ||
        !check_tg_fit(c->prep_sp_ind, 1u) ||
        !check_tg_fit(c->one_electron, 256u) ||
        !check_tg_fit(c->one_electron_sp, 256u) ||
        !check_tg_fit(c->schwarz_bf, 256u) ||
        !check_tg_fit(c->fock_compact_pairs, 256u) ||
        !check_tg_fit(c->fock_fill_prims, 256u) ||
        !check_tg_fit(c->fock_update_psym, 256u) ||
        !check_tg_fit(c->fock_jk_sg, 256u) ||
        !check_tg_fit(c->fock_jk_sg_sp, 256u) || !check_tg_fit(c->sgemm, 128u) ||
        !check_tg_fit(c->syev_ql, 256u) || !check_tg_fit(c->add_hcore, 256u) ||
        !check_tg_fit(c->symmetrize, 256u) ||
        !check_tg_fit(c->lowdin_x, 256u) ||
        !check_tg_fit(c->form_density, 256u) ||
        !check_tg_fit(c->scf_init_state, 1u) ||
        !check_tg_fit(c->scf_fock_energy, 256u) ||
        !check_tg_fit(c->scf_comm_norm, 256u) ||
        !check_tg_fit(c->scf_check_conv, 1u) ||
        !check_tg_fit(c->scf_diis_step, 256u) ||
        !check_tg_fit(c->scf_copy_outputs, 256u) ||
        !check_tg_fit(c->finalize_summary, 1u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const uint32_t n = b->n_bf;
    const uint32_t nn = n * n;
    const size_t mat_b = (size_t)nn * sizeof(float);
    const uint32_t diis_cap =
        (params->flags & BM_CHEM_FLAG_SCF_NO_DIIS) != 0u
            ? 0u
            : (params->diis_max == 0u ? CHEM_DEFAULT_DIIS_MAX
                                      : params->diis_max);
    const size_t diis_b = diis_cap > 0u ? (size_t)diis_cap * mat_b : 64u;

    if (!prealloc_fock_scratch(sc, eng->dev, b, smeta, smeta_off) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_S, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_T, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_V, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_H, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_X, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_F, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_FUSE, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_J, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_K, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_P, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_C, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_W1, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_W2, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_QT, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_RAO, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_DIIS_F, diis_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_DIIS_E, diis_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_SEIG, (size_t)n * 4u) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_SCF_ST, 256u) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_IND, 128u)) {
        return BM_ERR_METAL;
    }

    bm_status vst = encode_zero_and_validate(
        c, cb, sc, b, atoms, atoms_off, 1, 1, sgeom, sgeom_off, smeta,
        smeta_off, prims, prims_off);
    if (vst != BM_OK) return vst;

    const uint32_t n_occ = params->n_electrons / 2u;
    const float e_tol =
        params->energy_tol == 0.0f ? CHEM_DEFAULT_E_TOL : params->energy_tol;
    const float c_tol =
        params->comm_tol == 0.0f ? CHEM_DEFAULT_COMM_TOL : params->comm_tol;
    const float s_tol = params->schwarz_tol == 0.0f ? CHEM_DEFAULT_SCHWARZ_TOL
                                                    : params->schwarz_tol;
    const uint32_t n_up = (n * (n + 1u)) / 2u;
    const uint32_t mat_tgs = (n_up + 255u) / 256u;
    const uint32_t gemm_g = (n + 31u) / 32u;
    const uint32_t sym_g = (n + 15u) / 16u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    // 1. 1-electron S, T, V (zero-spill _sp when max_L <= 1, else _gen) + Hcore.
    const uint32_t sh_g1 = (b->n_shells + 15u) / 16u;
    const uint32_t sh_gsz[4] = {sh_g1, sh_g1, 1u, 0u};
    [enc setComputePipelineState:c->prep_sp_ind];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_IND] offset:0u atIndex:1u];
    [enc setBytes:sh_gsz length:sizeof sh_gsz atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    gpu_chem_1e_p op1 = {b->n_atoms, b->n_shells, n, 0u, n, 1u, 0u, 0u};
    [enc setComputePipelineState:c->one_electron_sp];
    [enc setBuffer:atoms offset:atoms_off atIndex:0u];
    [enc setBuffer:sgeom offset:sgeom_off atIndex:1u];
    [enc setBuffer:smeta offset:smeta_off atIndex:2u];
    [enc setBuffer:prims offset:prims_off atIndex:3u];
    [enc setBuffer:c->boys_tab offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_S] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_T] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_V] offset:0u atIndex:7u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:8u];
    [enc setBytes:&op1 length:sizeof op1 atIndex:9u];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[CHEM_SC_PRIV_IND]
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    [enc setComputePipelineState:c->one_electron];
    [enc setBuffer:atoms offset:atoms_off atIndex:0u];
    [enc setBuffer:sgeom offset:sgeom_off atIndex:1u];
    [enc setBuffer:smeta offset:smeta_off atIndex:2u];
    [enc setBuffer:prims offset:prims_off atIndex:3u];
    [enc setBuffer:c->boys_tab offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_S] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_T] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_V] offset:0u atIndex:7u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:8u];
    [enc setBytes:&op1 length:sizeof op1 atIndex:9u];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[CHEM_SC_PRIV_IND]
                           indirectBufferOffset:12u
                          threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    [enc setComputePipelineState:c->add_hcore];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_T] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_V] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_H] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:3u];
    [enc setBytes:&nn length:sizeof nn atIndex:4u];
    [enc dispatchThreads:MTLSizeMake(nn, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 2. Copy S -> W1 and eigendecompose S = U * diag(s_eig) * U^T, then Lowdin X.
    // Reuse add_hcore with V=0? No, just copy S via scf_copy? Better: run
    // one_electron wrote S; use a tiny 1-line copy via zero + add? Even simpler:
    // add_hcore(S, zero_T? No, T is non-zero). Let's zero W2 then add_hcore(S, W2, W1).
    [enc setComputePipelineState:c->zero_f32];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W2] offset:0u atIndex:0u];
    [enc setBytes:&nn length:sizeof nn atIndex:1u];
    [enc dispatchThreads:MTLSizeMake(nn, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->add_hcore];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_S] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W2] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W1] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:3u];
    [enc setBytes:&nn length:sizeof nn atIndex:4u];
    [enc dispatchThreads:MTLSizeMake(nn, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->syev_ql];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W1] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_QT] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SEIG] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:3u];
    [enc setBytes:&n length:sizeof n atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->lowdin_x];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W1] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SEIG] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_X] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:3u];
    [enc setBytes:&n length:sizeof n atIndex:4u];
    [enc dispatchThreads:MTLSizeMake(n, n, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    // 3. Precompute Schwarz pair table once for all SCF iterations.
    encode_fock_precomp_into(c, enc, sc, b, sgeom, sgeom_off, smeta, smeta_off,
                             prims, prims_off, s_tol);

    // 4. Core Hamiltonian guess: W1 = H * X, W2 = X * W1, sym(W2), syev(W2),
    //    C = X * W2, P = 2 * C_occ * C_occ^T.
    encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_H], 0u,
                      sc->_priv[CHEM_SC_PRIV_X], 0u, sc->_priv[CHEM_SC_PRIV_W1],
                      0u, n, n, n, 0u, 0u, nil, 0u);
    encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_X], 0u,
                      sc->_priv[CHEM_SC_PRIV_W1], 0u,
                      sc->_priv[CHEM_SC_PRIV_W2], 0u, n, n, n, 0u, 0u, nil, 0u);
    [enc setComputePipelineState:c->symmetrize];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W2] offset:0u atIndex:0u];
    [enc setBytes:&n length:sizeof n atIndex:1u];
    [enc dispatchThreadgroups:MTLSizeMake(sym_g, sym_g, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    [enc setComputePipelineState:c->syev_ql];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W2] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_QT] offset:0u atIndex:1u];
    [enc setBuffer:eps_out offset:eps_out_off atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:3u];
    [enc setBytes:&n length:sizeof n atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_X], 0u,
                      sc->_priv[CHEM_SC_PRIV_W2], 0u, sc->_priv[CHEM_SC_PRIV_C],
                      0u, n, n, n, 0u, 0u, nil, 0u);

    [enc setComputePipelineState:c->form_density];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_C] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_P] offset:0u atIndex:1u];
    [enc setBytes:&n length:sizeof n atIndex:2u];
    [enc setBytes:&n_occ length:sizeof n_occ atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(sym_g, sym_g, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    // 5. Initialize SCF state & indirect dispatch grid buffers.
    gpu_chem_scf_p sp;
    memset(&sp, 0, sizeof sp);
    sp.n_bf = n;
    sp.n_occ = n_occ;
    sp.max_iter = params->max_iter;
    sp.diis_cap = diis_cap;
    sp.fixed_iters =
        (params->flags & BM_CHEM_FLAG_SCF_FIXED_ITERS) != 0u ? 1u : 0u;
    sp.write_fock = fock_out != nil ? 1u : 0u;
    sp.write_coeff = coeff_out != nil ? 1u : 0u;
    sp.write_energies = en_out != nil ? 1u : 0u;
    sp.n_up_pairs = n_up;
    sp.mat_tgs = mat_tgs;
    sp.gemm_gx = gemm_g;
    sp.gemm_gy = gemm_g;
    sp.energy_tol = e_tol;
    sp.comm_tol = c_tol;
    sp.schwarz_tol = s_tol;

    id<MTLBuffer> ind = sc->_priv[CHEM_SC_PRIV_IND];
    [enc setComputePipelineState:c->scf_init_state];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SCF_ST] offset:0u atIndex:0u];
    [enc setBuffer:ind offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:2u];
    [enc setBytes:&sp length:sizeof sp atIndex:3u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    // 6. Unrolled indirect-dispatch SCF + Pulay DIIS loop (single CB!).
    gpu_chem_fock_p fp = {n, 0u, n, 1u, 1u, 1u, s_tol, 0u};
    for (uint32_t iter = 0u; iter < params->max_iter; iter++) {
        sp.iter_idx = iter;

        [enc setComputePipelineState:c->fock_update_psym];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_P] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMP] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_CNTS] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PSYM] offset:0u atIndex:3u];
        [enc setBytes:&n length:sizeof n atIndex:4u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind
                               indirectBufferOffset:12u
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->fock_jk_sg_sp];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_P] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PSYM] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMP] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PPRIM] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMM] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ROFF] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RNBR] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RPIDX] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RQ] offset:0u atIndex:8u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_CNTS] offset:0u atIndex:9u];
        [enc setBuffer:c->boys_tab offset:0u atIndex:10u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_J] offset:0u atIndex:11u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_K] offset:0u atIndex:12u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:13u];
        [enc setBytes:&fp length:sizeof fp atIndex:14u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->fock_jk_sg];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_P] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PSYM] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMP] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PPRIM] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SYMM] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ROFF] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RNBR] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RPIDX] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RQ] offset:0u atIndex:8u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_CNTS] offset:0u atIndex:9u];
        [enc setBuffer:c->boys_tab offset:0u atIndex:10u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_J] offset:0u atIndex:11u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_K] offset:0u atIndex:12u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:13u];
        [enc setBytes:&fp length:sizeof fp atIndex:14u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind
                               indirectBufferOffset:96u
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->scf_fock_energy];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_H] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_J] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_K] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_P] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_F] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SCF_ST] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:6u];
        [enc setBytes:&nn length:sizeof nn atIndex:7u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind
                               indirectBufferOffset:36u
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Commutator W1 = F * P, W2 = W1 * S, Rao = W2 - W2^T + norm.
        encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_F], 0u,
                          sc->_priv[CHEM_SC_PRIV_P], 0u,
                          sc->_priv[CHEM_SC_PRIV_W1], 0u, n, n, n, 0u, 0u, ind,
                          24u);
        encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_W1], 0u,
                          sc->_priv[CHEM_SC_PRIV_S], 0u,
                          sc->_priv[CHEM_SC_PRIV_W2], 0u, n, n, n, 0u, 0u, ind,
                          24u);

        [enc setComputePipelineState:c->scf_comm_norm];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W2] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_RAO] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SCF_ST] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:3u];
        [enc setBytes:&n length:sizeof n atIndex:4u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind
                               indirectBufferOffset:36u
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Check convergence & zero ind[0..14] / arm isolated final slots on conv.
        [enc setComputePipelineState:c->scf_check_conv];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SCF_ST] offset:0u atIndex:0u];
        [enc setBuffer:ind offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:2u];
        [enc setBytes:&sp length:sizeof sp atIndex:3u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind
                               indirectBufferOffset:36u
                              threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        // DIIS (or copy F -> F_use)
        id<MTLBuffer> f_src = sc->_priv[CHEM_SC_PRIV_F];
        if (diis_cap > 0u) {
            encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_RAO], 0u,
                              sc->_priv[CHEM_SC_PRIV_X], 0u,
                              sc->_priv[CHEM_SC_PRIV_W1], 0u, n, n, n, 0u, 0u,
                              ind, 24u);
            encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_X], 0u,
                              sc->_priv[CHEM_SC_PRIV_W1], 0u,
                              sc->_priv[CHEM_SC_PRIV_W2], 0u, n, n, n, 0u, 0u,
                              ind, 24u);

            [enc setComputePipelineState:c->scf_diis_step];
            [enc setBuffer:sc->_priv[CHEM_SC_PRIV_F] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W2] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[CHEM_SC_PRIV_DIIS_F] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[CHEM_SC_PRIV_DIIS_E] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[CHEM_SC_PRIV_FUSE] offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SCF_ST] offset:0u atIndex:5u];
            [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:6u];
            [enc setBytes:&sp length:sizeof sp atIndex:7u];
            [enc dispatchThreadgroupsWithIndirectBuffer:ind
                                   indirectBufferOffset:36u
                                  threadsPerThreadgroup:MTLSizeMake(256u, 1u,
                                                                    1u)];
            f_src = sc->_priv[CHEM_SC_PRIV_FUSE];
        }

        // Transform F' = X * F_use * X, symmetrize, diagonalize, update C & P.
        encode_sgemm_into(c, enc, f_src, 0u, sc->_priv[CHEM_SC_PRIV_X], 0u,
                          sc->_priv[CHEM_SC_PRIV_W1], 0u, n, n, n, 0u, 0u, ind,
                          24u);
        encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_X], 0u,
                          sc->_priv[CHEM_SC_PRIV_W1], 0u,
                          sc->_priv[CHEM_SC_PRIV_W2], 0u, n, n, n, 0u, 0u, ind,
                          24u);

        [enc setComputePipelineState:c->symmetrize];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W2] offset:0u atIndex:0u];
        [enc setBytes:&n length:sizeof n atIndex:1u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind
                               indirectBufferOffset:48u
                              threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        [enc setComputePipelineState:c->syev_ql];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W2] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_QT] offset:0u atIndex:1u];
        [enc setBuffer:eps_out offset:eps_out_off atIndex:2u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:3u];
        [enc setBytes:&n length:sizeof n atIndex:4u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind
                               indirectBufferOffset:36u
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_X], 0u,
                          sc->_priv[CHEM_SC_PRIV_W2], 0u,
                          sc->_priv[CHEM_SC_PRIV_C], 0u, n, n, n, 0u, 0u, ind,
                          24u);

        [enc setComputePipelineState:c->form_density];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_C] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_P] offset:0u atIndex:1u];
        [enc setBytes:&n length:sizeof n atIndex:2u];
        [enc setBytes:&n_occ length:sizeof n_occ atIndex:3u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind
                               indirectBufferOffset:48u
                              threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }

    // 7. Isolated final diagonalization of converged F (executes ONLY if
    //    converged == 1, using dedicated ind slots 5/6/7 at offsets 60/72/84).
    encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_F], 0u,
                      sc->_priv[CHEM_SC_PRIV_X], 0u, sc->_priv[CHEM_SC_PRIV_W1],
                      0u, n, n, n, 0u, 0u, ind, 72u);
    encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_X], 0u,
                      sc->_priv[CHEM_SC_PRIV_W1], 0u,
                      sc->_priv[CHEM_SC_PRIV_W2], 0u, n, n, n, 0u, 0u, ind,
                      72u);
    [enc setComputePipelineState:c->symmetrize];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W2] offset:0u atIndex:0u];
    [enc setBytes:&n length:sizeof n atIndex:1u];
    [enc dispatchThreadgroupsWithIndirectBuffer:ind
                           indirectBufferOffset:84u
                          threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    [enc setComputePipelineState:c->syev_ql];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W2] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_QT] offset:0u atIndex:1u];
    [enc setBuffer:eps_out offset:eps_out_off atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:3u];
    [enc setBytes:&n length:sizeof n atIndex:4u];
    [enc dispatchThreadgroupsWithIndirectBuffer:ind
                           indirectBufferOffset:60u
                          threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_X], 0u,
                      sc->_priv[CHEM_SC_PRIV_W2], 0u, sc->_priv[CHEM_SC_PRIV_C],
                      0u, n, n, n, 0u, 0u, ind, 72u);

    // 8. Copy converged outputs cleanly to caller buffers.
    [enc setComputePipelineState:c->scf_copy_outputs];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_P] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_F] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_C] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_SCF_ST] offset:0u atIndex:3u];
    [enc setBuffer:dens_out offset:dens_out_off atIndex:4u];
    [enc setBuffer:(fock_out != nil ? fock_out : sc->_priv[CHEM_SC_PRIV_SINK])
            offset:(fock_out != nil ? fock_out_off : 0u)
           atIndex:5u];
    [enc setBuffer:(coeff_out != nil ? coeff_out : sc->_priv[CHEM_SC_PRIV_SINK])
            offset:(coeff_out != nil ? coeff_out_off : 0u)
           atIndex:6u];
    [enc setBuffer:(en_out != nil ? en_out : sc->_priv[CHEM_SC_PRIV_SINK])
            offset:(en_out != nil ? en_out_off : 0u)
           atIndex:7u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:8u];
    [enc setBytes:&sp length:sizeof sp atIndex:9u];
    [enc dispatchThreads:MTLSizeMake(nn, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, n, 1u);
    }
    return BM_OK;
}

// 5. Molecular DFT Becke-grid XC core encoder (chunked inside 1 CB)
static bm_status encode_dft_xc_core(
    bm_gpu_chem *eng, id<MTLCommandBuffer> cb, BmChemScratch *sc,
    id<MTLBuffer> sgeom, size_t sgeom_off, id<MTLBuffer> smeta,
    size_t smeta_off, id<MTLBuffer> prims, size_t prims_off,
    id<MTLBuffer> grid_buf, size_t grid_off, id<MTLBuffer> dens_buf,
    size_t dens_off, id<MTLBuffer> vxc_out, size_t vxc_out_off,
    id<MTLBuffer> exc_ne_out, size_t exc_ne_off, id<MTLBuffer> sum_buf,
    size_t sum_off, id<MTLBuffer> cnt_buf, size_t cnt_off,
    const bm_chem_dft_xc_params *params, uint32_t g_start, uint32_t g_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    chem_gpu_cache *c = lazy_cache_get(eng);
    const bm_chem_basis_desc *b = &params->basis;
    const uint32_t is_pbe = (params->functional == BM_CHEM_XC_PBE) ? 1u : 0u;
    if (!check_tg_fit(c->zero_u32, 32u) || !check_tg_fit(c->zero_f32, 256u) ||
        !check_tg_fit(c->validate_basis, 256u) ||
        !check_tg_fit(c->check_f32_buf, 256u) ||
        !check_tg_fit(c->dft_basis, 256u) || !check_tg_fit(c->sgemm, 128u) ||
        !check_tg_fit(c->dft_xc_weight, 256u) ||
        !check_tg_fit(c->dft_reduce_chunk, 256u) ||
        !check_tg_fit(c->dft_symmetrize, 256u) ||
        !check_tg_fit(c->finalize_summary, 1u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const uint32_t n = b->n_bf;
    const uint32_t nn = n * n;
    uint32_t chunk_g = 4096u;
    if (n > 256u) chunk_g = 2048u;
    if (n > 512u) chunk_g = 1024u;
    if (n > 1024u) chunk_g = 256u;
    if (chunk_g > g_count) chunk_g = g_count;

    const size_t bn_b = (size_t)chunk_g * (size_t)n * sizeof(float);
    const size_t mat_b = (size_t)nn * sizeof(float);
    const uint32_t max_wtgs = (chunk_g + 7u) / 8u;
    const size_t pt_b = (size_t)max_wtgs * 8u;

    if (!ensure_priv(sc, eng->dev, CHEM_SC_PRIV_ERR, 64u) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_SINK, 256u) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_BF_SH, (size_t)n * 4u) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_BF_CP, (size_t)n * 4u) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_PHI, bn_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_U, bn_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_W, bn_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_MTOT, mat_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_PEXC, pt_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_PNE, pt_b) ||
        !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_DACC, 64u) ||
        (is_pbe != 0u &&
         (!ensure_priv(sc, eng->dev, CHEM_SC_PRIV_GX, bn_b) ||
          !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_GY, bn_b) ||
          !ensure_priv(sc, eng->dev, CHEM_SC_PRIV_GZ, bn_b)))) {
        return BM_ERR_METAL;
    }

    bm_status vst = encode_zero_and_validate(
        c, cb, sc, b, nil, 0u, 0, 0, sgeom, sgeom_off, smeta, smeta_off, prims,
        prims_off);
    if (vst != BM_OK) return vst;

    const float rtol =
        params->rho_tol == 0.0f ? CHEM_DEFAULT_RHO_TOL : params->rho_tol;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    // Validate density & grid_xyzw slice.
    gpu_chem_chk_f32_p cp_d = {nn, 1u, 0u, 0u};
    [enc setComputePipelineState:c->check_f32_buf];
    [enc setBuffer:dens_buf offset:dens_off atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:1u];
    [enc setBytes:&cp_d length:sizeof cp_d atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(nn, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    gpu_chem_chk_f32_p cp_g = {g_count, 4u, 1u, 0u};
    [enc setComputePipelineState:c->check_f32_buf];
    [enc setBuffer:grid_buf
            offset:grid_off + (size_t)g_start * 16u
           atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:1u];
    [enc setBytes:&cp_g length:sizeof cp_g atIndex:2u];
    [enc dispatchThreads:MTLSizeMake(g_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // Zero M_tot and dft_acc[0..3].
    [enc setComputePipelineState:c->zero_f32];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_MTOT] offset:0u atIndex:0u];
    [enc setBytes:&nn length:sizeof nn atIndex:1u];
    [enc dispatchThreads:MTLSizeMake(nn, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t four = 4u;
    [enc setComputePipelineState:c->zero_f32];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_DACC] offset:0u atIndex:0u];
    [enc setBytes:&four length:sizeof four atIndex:1u];
    [enc dispatchThreads:MTLSizeMake(4u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(4u, 1u, 1u)];

    id<MTLBuffer> gx_b =
        is_pbe ? sc->_priv[CHEM_SC_PRIV_GX] : sc->_priv[CHEM_SC_PRIV_SINK];
    id<MTLBuffer> gy_b =
        is_pbe ? sc->_priv[CHEM_SC_PRIV_GY] : sc->_priv[CHEM_SC_PRIV_SINK];
    id<MTLBuffer> gz_b =
        is_pbe ? sc->_priv[CHEM_SC_PRIV_GZ] : sc->_priv[CHEM_SC_PRIV_SINK];

    for (uint32_t off = 0u; off < g_count; off += chunk_g) {
        const uint32_t bc =
            (g_count - off < chunk_g) ? (g_count - off) : chunk_g;
        gpu_chem_dft_p dp = {b->n_shells, n, g_start + off, bc, is_pbe,
                             exc_ne_out != nil ? 1u : 0u, rtol, 0u};

        [enc setComputePipelineState:c->dft_basis];
        [enc setBuffer:sgeom offset:sgeom_off atIndex:0u];
        [enc setBuffer:smeta offset:smeta_off atIndex:1u];
        [enc setBuffer:prims offset:prims_off atIndex:2u];
        [enc setBuffer:grid_buf offset:grid_off atIndex:3u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PHI] offset:0u atIndex:4u];
        [enc setBuffer:gx_b offset:0u atIndex:5u];
        [enc setBuffer:gy_b offset:0u atIndex:6u];
        [enc setBuffer:gz_b offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:8u];
        [enc setBytes:&dp length:sizeof dp atIndex:9u];
        [enc dispatchThreads:MTLSizeMake(b->n_shells, bc, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];

        // U = Phi * P  ([bc, n] * [n, n])
        encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_PHI], 0u, dens_buf,
                          dens_off, sc->_priv[CHEM_SC_PRIV_U], 0u, bc, n, n, 0u,
                          0u, nil, 0u);

        // XC weights + partial Exc, Ne
        const uint32_t wtgs = (bc + 7u) / 8u;
        [enc setComputePipelineState:c->dft_xc_weight];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PHI] offset:0u atIndex:0u];
        [enc setBuffer:gx_b offset:0u atIndex:1u];
        [enc setBuffer:gy_b offset:0u atIndex:2u];
        [enc setBuffer:gz_b offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_U] offset:0u atIndex:4u];
        [enc setBuffer:grid_buf offset:grid_off atIndex:5u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_W] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PEXC] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PNE] offset:0u atIndex:8u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:9u];
        [enc setBytes:&dp length:sizeof dp atIndex:10u];
        [enc dispatchThreadgroups:MTLSizeMake(wtgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->dft_reduce_chunk];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PEXC] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_PNE] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[CHEM_SC_PRIV_DACC] offset:0u atIndex:2u];
        [enc setBytes:&wtgs length:sizeof wtgs atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // M_tot += Phi^T * W  ([n, bc] * [bc, n])
        encode_sgemm_into(c, enc, sc->_priv[CHEM_SC_PRIV_PHI], 0u,
                          sc->_priv[CHEM_SC_PRIV_W], 0u,
                          sc->_priv[CHEM_SC_PRIV_MTOT], 0u, n, n, bc, 1u, 1u,
                          nil, 0u);
    }

    gpu_chem_dft_p dp_fin = {b->n_shells, n, g_start, g_count, is_pbe,
                             exc_ne_out != nil ? 1u : 0u, rtol, 0u};
    [enc setComputePipelineState:c->dft_symmetrize];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_MTOT] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_DACC] offset:0u atIndex:1u];
    [enc setBuffer:vxc_out offset:vxc_out_off atIndex:2u];
    [enc setBuffer:(exc_ne_out != nil ? exc_ne_out
                                      : sc->_priv[CHEM_SC_PRIV_SINK])
            offset:(exc_ne_out != nil ? exc_ne_off : 0u)
           atIndex:3u];
    [enc setBuffer:sc->_priv[CHEM_SC_PRIV_ERR] offset:0u atIndex:4u];
    [enc setBytes:&dp_fin length:sizeof dp_fin atIndex:5u];
    [enc dispatchThreads:MTLSizeMake(n, n, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, g_count, 2u);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_chem_one_electron_f32_encode(
    bm_gpu_chem *ctx, void *cb_ptr, void *atom_xyzq_buf, size_t atom_xyzq_off,
    void *shell_geom_buf, size_t shell_geom_off, void *shell_meta_buf,
    size_t shell_meta_off, void *prim_data_buf, size_t prim_data_off,
    void *s_out_buf, size_t s_out_off, void *t_out_buf, size_t t_out_off,
    void *v_out_buf, size_t v_out_off, void *summary_buf, size_t summary_off,
    const bm_chem_one_electron_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status pst = bm_chem_one_electron_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)atom_xyzq_buf;
        id<MTLBuffer> sg = (__bridge id<MTLBuffer>)shell_geom_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)shell_meta_buf;
        id<MTLBuffer> pd = (__bridge id<MTLBuffer>)prim_data_buf;
        id<MTLBuffer> so = (__bridge id<MTLBuffer>)s_out_buf;
        id<MTLBuffer> to = (__bridge id<MTLBuffer>)t_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)v_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const bm_chem_basis_desc *b = &params->basis;
        const size_t a_b = (size_t)b->n_atoms * 16u;
        const size_t s_b = (size_t)b->n_shells * 16u;
        const size_t p_b = (size_t)b->n_prims * 8u;
        const size_t m_b = (size_t)b->n_bf * (size_t)b->n_bf * 4u;
        if (!check_range(ab, atom_xyzq_off, a_b, 4u) ||
            !check_range(sg, shell_geom_off, s_b, 4u) ||
            !check_range(sm, shell_meta_off, s_b, 4u) ||
            !check_range(pd, prim_data_off, p_b, 4u) ||
            !check_range(so, s_out_off, m_b, 4u) ||
            !check_range(to, t_out_off, m_b, 4u) ||
            !check_range(vo, v_out_off, m_b, 4u) ||
            (sb != nil && !check_range(sb, summary_off, 16u, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {so, to, vo, sb};
        size_t o_off[4] = {s_out_off, t_out_off, v_out_off, summary_off};
        size_t o_len[4] = {m_b, m_b, m_b, sb != nil ? 16u : 0u};
        id<MTLBuffer> ins[4] = {ab, sg, sm, pd};
        size_t i_off[4] = {atom_xyzq_off, shell_geom_off, shell_meta_off,
                           prim_data_off};
        size_t i_len[4] = {a_b, s_b, s_b, p_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 4, ins, i_off, i_len, 4) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        BmChemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_one_electron_core(
            ctx, cb, sc, ab, atom_xyzq_off, sg, shell_geom_off, sm,
            shell_meta_off, pd, prim_data_off, so, s_out_off, to, t_out_off, vo,
            v_out_off, sb, summary_off, nil, 0u, params, 0u, b->n_bf, 1u);
        if (st == BM_OK) {
            sc.doneSig++;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_chem_eri_f32_encode(
    bm_gpu_chem *ctx, void *cb_ptr, void *shell_geom_buf, size_t shell_geom_off,
    void *shell_meta_buf, size_t shell_meta_off, void *prim_data_buf,
    size_t prim_data_off, void *quartets_buf, size_t quartets_off,
    void *eri_out_buf, size_t eri_out_off, void *summary_buf,
    size_t summary_off, const bm_chem_eri_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status pst = bm_chem_eri_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> sg = (__bridge id<MTLBuffer>)shell_geom_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)shell_meta_buf;
        id<MTLBuffer> pd = (__bridge id<MTLBuffer>)prim_data_buf;
        id<MTLBuffer> qb = (__bridge id<MTLBuffer>)quartets_buf;
        id<MTLBuffer> eo = (__bridge id<MTLBuffer>)eri_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const bm_chem_basis_desc *b = &params->basis;
        const size_t s_b = (size_t)b->n_shells * 16u;
        const size_t p_b = (size_t)b->n_prims * 8u;
        const size_t q_b = (size_t)params->n_quartets * 16u;
        const size_t e_b = (size_t)params->n_quartets * 4u;
        if (!check_range(sg, shell_geom_off, s_b, 4u) ||
            !check_range(sm, shell_meta_off, s_b, 4u) ||
            !check_range(pd, prim_data_off, p_b, 4u) ||
            !check_range(qb, quartets_off, q_b, 4u) ||
            !check_range(eo, eri_out_off, e_b, 4u) ||
            (sb != nil && !check_range(sb, summary_off, 16u, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {eo, sb};
        size_t o_off[2] = {eri_out_off, summary_off};
        size_t o_len[2] = {e_b, sb != nil ? 16u : 0u};
        id<MTLBuffer> ins[4] = {sg, sm, pd, qb};
        size_t i_off[4] = {shell_geom_off, shell_meta_off, prim_data_off,
                           quartets_off};
        size_t i_len[4] = {s_b, s_b, p_b, q_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 2, ins, i_off, i_len, 4) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        BmChemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_eri_core(
            ctx, cb, sc, sg, shell_geom_off, sm, shell_meta_off, pd,
            prim_data_off, qb, quartets_off, eo, eri_out_off, sb, summary_off,
            nil, 0u, params, 0u, params->n_quartets);
        if (st == BM_OK) {
            sc.doneSig++;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_chem_fock_build_f32_encode(
    bm_gpu_chem *ctx, void *cb_ptr, void *shell_geom_buf, size_t shell_geom_off,
    void *shell_meta_buf, size_t shell_meta_off, void *prim_data_buf,
    size_t prim_data_off, void *density_buf, size_t density_off,
    void *j_out_buf, size_t j_out_off, void *k_out_buf, size_t k_out_off,
    void *summary_buf, size_t summary_off, const bm_chem_fock_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status pst = bm_chem_fock_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> sg = (__bridge id<MTLBuffer>)shell_geom_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)shell_meta_buf;
        id<MTLBuffer> pd = (__bridge id<MTLBuffer>)prim_data_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)density_buf;
        id<MTLBuffer> jo = (__bridge id<MTLBuffer>)j_out_buf;
        id<MTLBuffer> ko = (__bridge id<MTLBuffer>)k_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        if (jo == nil && ko == nil) return BM_ERR_ARG;
        const bm_chem_basis_desc *b = &params->basis;
        const size_t s_b = (size_t)b->n_shells * 16u;
        const size_t p_b = (size_t)b->n_prims * 8u;
        const size_t m_b = (size_t)b->n_bf * (size_t)b->n_bf * 4u;
        if (!check_range(sg, shell_geom_off, s_b, 4u) ||
            !check_range(sm, shell_meta_off, s_b, 4u) ||
            !check_range(pd, prim_data_off, p_b, 4u) ||
            !check_range(db, density_off, m_b, 4u) ||
            (jo != nil && !check_range(jo, j_out_off, m_b, 4u)) ||
            (ko != nil && !check_range(ko, k_out_off, m_b, 4u)) ||
            (sb != nil && !check_range(sb, summary_off, 16u, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {jo, ko, sb};
        size_t o_off[3] = {j_out_off, k_out_off, summary_off};
        size_t o_len[3] = {jo != nil ? m_b : 0u, ko != nil ? m_b : 0u,
                           sb != nil ? 16u : 0u};
        id<MTLBuffer> ins[4] = {sg, sm, pd, db};
        size_t i_off[4] = {shell_geom_off, shell_meta_off, prim_data_off,
                           density_off};
        size_t i_len[4] = {s_b, s_b, p_b, m_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 3, ins, i_off, i_len, 4) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        BmChemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_fock_core(
            ctx, cb, sc, sg, shell_geom_off, sm, shell_meta_off, pd,
            prim_data_off, db, density_off, jo, j_out_off, ko, k_out_off, sb,
            summary_off, nil, 0u, params, 0u, b->n_bf, 1u);
        if (st == BM_OK) {
            sc.doneSig++;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_chem_rhf_scf_f32_encode(
    bm_gpu_chem *ctx, void *cb_ptr, void *atom_xyzq_buf, size_t atom_xyzq_off,
    void *shell_geom_buf, size_t shell_geom_off, void *shell_meta_buf,
    size_t shell_meta_off, void *prim_data_buf, size_t prim_data_off,
    void *density_out_buf, size_t density_out_off, void *fock_out_buf,
    size_t fock_out_off, void *eps_out_buf, size_t eps_out_off,
    void *coeff_out_buf, size_t coeff_out_off, void *energies_out_buf,
    size_t energies_out_off, void *summary_buf, size_t summary_off,
    const bm_chem_rhf_scf_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status pst = bm_chem_rhf_scf_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)atom_xyzq_buf;
        id<MTLBuffer> sg = (__bridge id<MTLBuffer>)shell_geom_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)shell_meta_buf;
        id<MTLBuffer> pd = (__bridge id<MTLBuffer>)prim_data_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)density_out_buf;
        id<MTLBuffer> fo = (__bridge id<MTLBuffer>)fock_out_buf;
        id<MTLBuffer> eo = (__bridge id<MTLBuffer>)eps_out_buf;
        id<MTLBuffer> co = (__bridge id<MTLBuffer>)coeff_out_buf;
        id<MTLBuffer> eno = (__bridge id<MTLBuffer>)energies_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const bm_chem_basis_desc *b = &params->basis;
        const size_t a_b = (size_t)b->n_atoms * 16u;
        const size_t s_b = (size_t)b->n_shells * 16u;
        const size_t p_b = (size_t)b->n_prims * 8u;
        const size_t m_b = (size_t)b->n_bf * (size_t)b->n_bf * 4u;
        const size_t e_b = (size_t)b->n_bf * 4u;
        if (!check_range(ab, atom_xyzq_off, a_b, 4u) ||
            !check_range(sg, shell_geom_off, s_b, 4u) ||
            !check_range(sm, shell_meta_off, s_b, 4u) ||
            !check_range(pd, prim_data_off, p_b, 4u) ||
            !check_range(po, density_out_off, m_b, 4u) ||
            (fo != nil && !check_range(fo, fock_out_off, m_b, 4u)) ||
            !check_range(eo, eps_out_off, e_b, 4u) ||
            (co != nil && !check_range(co, coeff_out_off, m_b, 4u)) ||
            (eno != nil && !check_range(eno, energies_out_off, 16u, 4u)) ||
            (sb != nil && !check_range(sb, summary_off, 16u, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[6] = {po, fo, eo, co, eno, sb};
        size_t o_off[6] = {density_out_off, fock_out_off,     eps_out_off,
                           coeff_out_off,   energies_out_off, summary_off};
        size_t o_len[6] = {m_b,
                           fo != nil ? m_b : 0u,
                           e_b,
                           co != nil ? m_b : 0u,
                           eno != nil ? 16u : 0u,
                           sb != nil ? 16u : 0u};
        id<MTLBuffer> ins[4] = {ab, sg, sm, pd};
        size_t i_off[4] = {atom_xyzq_off, shell_geom_off, shell_meta_off,
                           prim_data_off};
        size_t i_len[4] = {a_b, s_b, s_b, p_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 6, ins, i_off, i_len, 4) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        BmChemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_rhf_scf_core(
            ctx, cb, sc, ab, atom_xyzq_off, sg, shell_geom_off, sm,
            shell_meta_off, pd, prim_data_off, po, density_out_off, fo,
            fock_out_off, eo, eps_out_off, co, coeff_out_off, eno,
            energies_out_off, sb, summary_off, nil, 0u, params);
        if (st == BM_OK) {
            sc.doneSig++;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_chem_dft_xc_f32_encode(
    bm_gpu_chem *ctx, void *cb_ptr, void *shell_geom_buf, size_t shell_geom_off,
    void *shell_meta_buf, size_t shell_meta_off, void *prim_data_buf,
    size_t prim_data_off, void *grid_xyzw_buf, size_t grid_xyzw_off,
    void *density_buf, size_t density_off, void *vxc_out_buf,
    size_t vxc_out_off, void *exc_ne_out_buf, size_t exc_ne_out_off,
    void *summary_buf, size_t summary_off, const bm_chem_dft_xc_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status pst = bm_chem_dft_xc_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> sg = (__bridge id<MTLBuffer>)shell_geom_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)shell_meta_buf;
        id<MTLBuffer> pd = (__bridge id<MTLBuffer>)prim_data_buf;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)grid_xyzw_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)density_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vxc_out_buf;
        id<MTLBuffer> eno = (__bridge id<MTLBuffer>)exc_ne_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const bm_chem_basis_desc *b = &params->basis;
        const size_t s_b = (size_t)b->n_shells * 16u;
        const size_t p_b = (size_t)b->n_prims * 8u;
        const size_t g_b = (size_t)params->n_grid * 16u;
        const size_t m_b = (size_t)b->n_bf * (size_t)b->n_bf * 4u;
        if (!check_range(sg, shell_geom_off, s_b, 4u) ||
            !check_range(sm, shell_meta_off, s_b, 4u) ||
            !check_range(pd, prim_data_off, p_b, 4u) ||
            !check_range(gb, grid_xyzw_off, g_b, 4u) ||
            !check_range(db, density_off, m_b, 4u) ||
            !check_range(vo, vxc_out_off, m_b, 4u) ||
            (eno != nil && !check_range(eno, exc_ne_out_off, 8u, 4u)) ||
            (sb != nil && !check_range(sb, summary_off, 16u, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {vo, eno, sb};
        size_t o_off[3] = {vxc_out_off, exc_ne_out_off, summary_off};
        size_t o_len[3] = {m_b, eno != nil ? 8u : 0u, sb != nil ? 16u : 0u};
        id<MTLBuffer> ins[5] = {sg, sm, pd, gb, db};
        size_t i_off[5] = {shell_geom_off, shell_meta_off, prim_data_off,
                           grid_xyzw_off, density_off};
        size_t i_len[5] = {s_b, s_b, p_b, g_b, m_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 3, ins, i_off, i_len, 5) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        BmChemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_dft_xc_core(
            ctx, cb, sc, sg, shell_geom_off, sm, shell_meta_off, pd,
            prim_data_off, gb, grid_xyzw_off, db, density_off, vo, vxc_out_off,
            eno, exc_ne_out_off, sb, summary_off, nil, 0u, params, 0u,
            params->n_grid);
        if (st == BM_OK) {
            sc.doneSig++;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Synchronous Public GPU / CPU / AUTO / Whole-Machine HETERO APIs
// ---------------------------------------------------------------------------

// 1. Synchronous One-Electron Molecular Integrals (S, T, V)
bm_status bm_gpu_chem_one_electron_f32(
    bm_gpu_chem *ctx, void *atom_xyzq_buf, void *shell_geom_buf,
    void *shell_meta_buf, void *prim_data_buf, void *s_out_buf, void *t_out_buf,
    void *v_out_buf, const bm_chem_one_electron_params *params,
    bm_chem_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_chem_one_electron_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)atom_xyzq_buf;
        id<MTLBuffer> sg = (__bridge id<MTLBuffer>)shell_geom_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)shell_meta_buf;
        id<MTLBuffer> pd = (__bridge id<MTLBuffer>)prim_data_buf;
        id<MTLBuffer> so = (__bridge id<MTLBuffer>)s_out_buf;
        id<MTLBuffer> to = (__bridge id<MTLBuffer>)t_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)v_out_buf;

        const bm_chem_basis_desc *b = &params->basis;
        const size_t a_b = (size_t)b->n_atoms * 16u;
        const size_t s_b = (size_t)b->n_shells * 16u;
        const size_t p_b = (size_t)b->n_prims * 8u;
        const size_t m_b = (size_t)b->n_bf * (size_t)b->n_bf * 4u;
        if (!check_range(ab, 0u, a_b, 4u) || !check_range(sg, 0u, s_b, 4u) ||
            !check_range(sm, 0u, s_b, 4u) || !check_range(pd, 0u, p_b, 4u) ||
            !check_range(so, 0u, m_b, 4u) || !check_range(to, 0u, m_b, 4u) ||
            !check_range(vo, 0u, m_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {so, to, vo};
        size_t o_off[3] = {0u, 0u, 0u};
        size_t o_len[3] = {m_b, m_b, m_b};
        id<MTLBuffer> ins[4] = {ab, sg, sm, pd};
        size_t i_off[4] = {0u, 0u, 0u, 0u};
        size_t i_len[4] = {a_b, s_b, s_b, p_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 3, ins, i_off, i_len, 4) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(ab) || is_private_buf(sg) ||
                             is_private_buf(sm) || is_private_buf(pd) ||
                             is_private_buf(so) || is_private_buf(to) ||
                             is_private_buf(vo);
        if ((ctx->mode == BM_CHEM_CPU || ctx->mode == BM_CHEM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work =
            (uint64_t)b->n_bf * (uint64_t)b->n_bf * (uint64_t)b->n_atoms;
        const bm_chem_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_CHEM_CPU) {
            return bm_cpu_chem_one_electron_f32(
                (const float *)ab.contents, (const float *)sg.contents,
                (const uint32_t *)sm.contents, (const float *)pd.contents,
                (float *)so.contents, (float *)to.contents,
                (float *)vo.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmChemScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, CHEM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[CHEM_SC_SH_STAT];
        const uint32_t total = b->n_bf;

        if (eff == BM_CHEM_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_one_electron_core(
                ctx, cb, sc, ab, 0u, sg, 0u, sm, 0u, pd, 0u, so, 0u, to, 0u, vo,
                0u, st_buf, 0u, st_buf, 16u, params, 0u, total, 1u);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        // BM_CHEM_HETERO: validate shared basis, then 128B cache-line-disjoint
        // upper-triangle row split [0, gpu_r) GPU + [gpu_r, n_bf) CPU.
        bm_status vst = bm_cpu_chem_validate_inputs(
            b, (const float *)ab.contents, 0, (const float *)sg.contents,
            (const uint32_t *)sm.contents, (const float *)pd.contents, NULL);
        if (vst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return vst;
        }
        const uint64_t kv[4] = {b->n_atoms, b->n_shells, b->n_bf, b->n_prims};
        const uint64_t key = shape_key_chem(kv, 4);
        const uint64_t total_pairs = tri_pair_count(total, total);
        const double init_frac = 0.72;
        const double frac = hetero_choose_frac(ctx, CHEM_OP_1E, key,
                                               (double)total_pairs, init_frac);
        if (frac <= 0.0) {
            hetero_record_cpu_fallback(ctx, CHEM_OP_1E, key, init_frac);
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_chem_one_electron_f32(
                (const float *)ab.contents, (const float *)sg.contents,
                (const uint32_t *)sm.contents, (const float *)pd.contents,
                (float *)so.contents, (float *)to.contents,
                (float *)vo.contents, params, info);
        }
        const uint64_t align = cacheline_step_u64((uint64_t)total * 4ull);
        const uint32_t gpu_r = compute_aligned_tri_split(total, align, frac);
        if (gpu_r >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_one_electron_core(
                ctx, cb, sc, ab, 0u, sg, 0u, sm, 0u, pd, 0u, so, 0u, to, 0u, vo,
                0u, st_buf, 0u, st_buf, 16u, params, 0u, total, 1u);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const int cal_wait = want_hetero_cal_wait(ctx, CHEM_OP_1E, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_one_electron_core(
            ctx, cb, sc, ab, 0u, sg, 0u, sm, 0u, pd, 0u, so, 0u, to, 0u, vo, 0u,
            st_buf, 0u, st_buf, 16u, params, 0u, gpu_r, 0u);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = bm_cpu_chem_one_electron_range(
            (const float *)ab.contents, (const float *)sg.contents,
            (const uint32_t *)sm.contents, (const float *)pd.contents,
            (float *)so.contents, (float *)to.contents, (float *)vo.contents,
            params, gpu_r, total, 0);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        bm_status gst =
            wst == BM_OK
                ? summary_err_to_status(((const float *)st_buf.contents)[3])
                : wst;
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            mirror_lower_tri_f32((float *)so.contents, total);
            mirror_lower_tri_f32((float *)to.contents, total);
            mirror_lower_tri_f32((float *)vo.contents, total);
            const uint64_t g_work = tri_pair_count(total, gpu_r);
            const uint64_t c_work = total_pairs - g_work;
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, CHEM_OP_1E, key, (double)g_work, (double)c_work,
                          gns_u, t_c1 - t_c0, lns, t_end - t_c0, t_end,
                          sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_r;
            info->cpu_items = total - gpu_r;
            info->gpu_ns = (double)gns_u;
        }
        return fst;
    }
}

// 2. Synchronous Batched 4-Center ERI
bm_status bm_gpu_chem_eri_f32(bm_gpu_chem *ctx, void *shell_geom_buf,
                              void *shell_meta_buf, void *prim_data_buf,
                              void *quartets_buf, void *eri_out_buf,
                              const bm_chem_eri_params *params,
                              bm_chem_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_chem_eri_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> sg = (__bridge id<MTLBuffer>)shell_geom_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)shell_meta_buf;
        id<MTLBuffer> pd = (__bridge id<MTLBuffer>)prim_data_buf;
        id<MTLBuffer> qb = (__bridge id<MTLBuffer>)quartets_buf;
        id<MTLBuffer> eo = (__bridge id<MTLBuffer>)eri_out_buf;

        const bm_chem_basis_desc *b = &params->basis;
        const size_t s_b = (size_t)b->n_shells * 16u;
        const size_t p_b = (size_t)b->n_prims * 8u;
        const size_t q_b = (size_t)params->n_quartets * 16u;
        const size_t e_b = (size_t)params->n_quartets * 4u;
        if (!check_range(sg, 0u, s_b, 4u) || !check_range(sm, 0u, s_b, 4u) ||
            !check_range(pd, 0u, p_b, 4u) || !check_range(qb, 0u, q_b, 4u) ||
            !check_range(eo, 0u, e_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {eo};
        size_t o_off[1] = {0u};
        size_t o_len[1] = {e_b};
        id<MTLBuffer> ins[4] = {sg, sm, pd, qb};
        size_t i_off[4] = {0u, 0u, 0u, 0u};
        size_t i_len[4] = {s_b, s_b, p_b, q_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 1, ins, i_off, i_len, 4) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(sg) || is_private_buf(sm) ||
                             is_private_buf(pd) || is_private_buf(qb) ||
                             is_private_buf(eo);
        if ((ctx->mode == BM_CHEM_CPU || ctx->mode == BM_CHEM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const bm_chem_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)params->n_quartets);
        if (eff == BM_CHEM_CPU) {
            return bm_cpu_chem_eri_f32(
                (const float *)sg.contents, (const uint32_t *)sm.contents,
                (const float *)pd.contents, (const uint32_t *)qb.contents,
                (float *)eo.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmChemScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, CHEM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[CHEM_SC_SH_STAT];
        const uint32_t total = params->n_quartets;

        if (eff == BM_CHEM_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_eri_core(ctx, cb, sc, sg, 0u, sm, 0u, pd, 0u,
                                            qb, 0u, eo, 0u, st_buf, 0u, st_buf,
                                            16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        // BM_CHEM_HETERO: 128B cache-line-disjoint quartet split (32 floats).
        bm_status vst = bm_cpu_chem_validate_inputs(
            b, NULL, 0, (const float *)sg.contents,
            (const uint32_t *)sm.contents, (const float *)pd.contents, NULL);
        if (vst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return vst;
        }
        const uint64_t kv[5] = {total, b->n_shells, b->n_bf, b->n_prims,
                                params->schwarz_tol > 0.0f ? 1ull : 0ull};
        const uint64_t key = shape_key_chem(kv, 5);
        const double init_frac = 0.78;
        const double frac = hetero_choose_frac(ctx, CHEM_OP_ERI, key,
                                               (double)total, init_frac);
        if (frac <= 0.0) {
            hetero_record_cpu_fallback(ctx, CHEM_OP_ERI, key, init_frac);
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_chem_eri_f32(
                (const float *)sg.contents, (const uint32_t *)sm.contents,
                (const float *)pd.contents, (const uint32_t *)qb.contents,
                (float *)eo.contents, params, info);
        }
        const uint32_t gpu_q = compute_aligned_gpu_count(total, 32ull, frac);
        if (gpu_q >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_eri_core(ctx, cb, sc, sg, 0u, sm, 0u, pd, 0u,
                                            qb, 0u, eo, 0u, st_buf, 0u, st_buf,
                                            16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const int cal_wait = want_hetero_cal_wait(ctx, CHEM_OP_ERI, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_eri_core(ctx, cb, sc, sg, 0u, sm, 0u, pd, 0u, qb,
                                        0u, eo, 0u, st_buf, 0u, st_buf, 16u,
                                        params, 0u, gpu_q);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = bm_cpu_chem_eri_range(
            (const float *)sg.contents, (const uint32_t *)sm.contents,
            (const float *)pd.contents, (const uint32_t *)qb.contents,
            (float *)eo.contents, params, gpu_q, total);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        bm_status gst =
            wst == BM_OK
                ? summary_err_to_status(((const float *)st_buf.contents)[3])
                : wst;
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, CHEM_OP_ERI, key, (double)gpu_q,
                          (double)(total - gpu_q), gns_u, t_c1 - t_c0, lns,
                          t_end - t_c0, t_end, sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_q;
            info->cpu_items = total - gpu_q;
            info->gpu_ns = (double)gns_u;
        }
        return fst;
    }
}

// 3. Synchronous Direct Schwarz-Screened J/K Fock Build
bm_status bm_gpu_chem_fock_build_f32(bm_gpu_chem *ctx, void *shell_geom_buf,
                                     void *shell_meta_buf, void *prim_data_buf,
                                     void *density_buf, void *j_out_buf,
                                     void *k_out_buf,
                                     const bm_chem_fock_params *params,
                                     bm_chem_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_chem_fock_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> sg = (__bridge id<MTLBuffer>)shell_geom_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)shell_meta_buf;
        id<MTLBuffer> pd = (__bridge id<MTLBuffer>)prim_data_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)density_buf;
        id<MTLBuffer> jo = (__bridge id<MTLBuffer>)j_out_buf;
        id<MTLBuffer> ko = (__bridge id<MTLBuffer>)k_out_buf;

        if (jo == nil && ko == nil) return BM_ERR_ARG;
        const bm_chem_basis_desc *b = &params->basis;
        const size_t s_b = (size_t)b->n_shells * 16u;
        const size_t p_b = (size_t)b->n_prims * 8u;
        const size_t m_b = (size_t)b->n_bf * (size_t)b->n_bf * 4u;
        if (!check_range(sg, 0u, s_b, 4u) || !check_range(sm, 0u, s_b, 4u) ||
            !check_range(pd, 0u, p_b, 4u) || !check_range(db, 0u, m_b, 4u) ||
            (jo != nil && !check_range(jo, 0u, m_b, 4u)) ||
            (ko != nil && !check_range(ko, 0u, m_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {jo, ko};
        size_t o_off[2] = {0u, 0u};
        size_t o_len[2] = {jo != nil ? m_b : 0u, ko != nil ? m_b : 0u};
        id<MTLBuffer> ins[4] = {sg, sm, pd, db};
        size_t i_off[4] = {0u, 0u, 0u, 0u};
        size_t i_len[4] = {s_b, s_b, p_b, m_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 2, ins, i_off, i_len, 4) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(sg) || is_private_buf(sm) ||
                             is_private_buf(pd) || is_private_buf(db) ||
                             is_private_buf(jo) || is_private_buf(ko);
        if ((ctx->mode == BM_CHEM_CPU || ctx->mode == BM_CHEM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work =
            (uint64_t)b->n_bf * (uint64_t)b->n_bf * (uint64_t)b->n_bf;
        const bm_chem_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_CHEM_CPU) {
            return bm_cpu_chem_fock_build_f32(
                (const float *)sg.contents, (const uint32_t *)sm.contents,
                (const float *)pd.contents, (const float *)db.contents,
                jo != nil ? (float *)jo.contents : NULL,
                ko != nil ? (float *)ko.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmChemScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, CHEM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[CHEM_SC_SH_STAT];
        const uint32_t total = b->n_bf;

        if (eff == BM_CHEM_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_fock_core(
                ctx, cb, sc, sg, 0u, sm, 0u, pd, 0u, db, 0u, jo, 0u, ko, 0u,
                st_buf, 0u, st_buf, 16u, params, 0u, total, 1u);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        // BM_CHEM_HETERO: 128B cache-line-disjoint upper-triangle row split.
        bm_status vst = bm_cpu_chem_validate_inputs(
            b, NULL, 0, (const float *)sg.contents,
            (const uint32_t *)sm.contents, (const float *)pd.contents,
            (const float *)db.contents);
        if (vst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return vst;
        }
        const uint64_t kv[6] = {
            b->n_shells, b->n_bf, b->n_prims,
            params->schwarz_tol > 0.0f ? 1ull : 0ull, jo != nil ? 1ull : 0ull,
            ko != nil ? 1ull : 0ull};
        const uint64_t key = shape_key_chem(kv, 6);
        const uint64_t total_pairs = tri_pair_count(total, total);
        const double init_frac = 0.78;
        const double frac = hetero_choose_frac(ctx, CHEM_OP_FOCK, key,
                                               (double)total_pairs, init_frac);
        if (frac <= 0.0) {
            hetero_record_cpu_fallback(ctx, CHEM_OP_FOCK, key, init_frac);
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_chem_fock_build_f32(
                (const float *)sg.contents, (const uint32_t *)sm.contents,
                (const float *)pd.contents, (const float *)db.contents,
                jo != nil ? (float *)jo.contents : NULL,
                ko != nil ? (float *)ko.contents : NULL, params, info);
        }
        const uint64_t align = cacheline_step_u64((uint64_t)total * 4ull);
        const uint32_t gpu_r = compute_aligned_tri_split(total, align, frac);
        if (gpu_r >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_fock_core(
                ctx, cb, sc, sg, 0u, sm, 0u, pd, 0u, db, 0u, jo, 0u, ko, 0u,
                st_buf, 0u, st_buf, 16u, params, 0u, total, 1u);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const int cal_wait = want_hetero_cal_wait(ctx, CHEM_OP_FOCK, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est =
            encode_fock_core(ctx, cb, sc, sg, 0u, sm, 0u, pd, 0u, db, 0u, jo,
                             0u, ko, 0u, st_buf, 0u, st_buf, 16u, params, 0u,
                             gpu_r, 0u);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = bm_cpu_chem_fock_build_range(
            (const float *)sg.contents, (const uint32_t *)sm.contents,
            (const float *)pd.contents, (const float *)db.contents,
            jo != nil ? (float *)jo.contents : NULL,
            ko != nil ? (float *)ko.contents : NULL, params, gpu_r, total, 0);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        bm_status gst =
            wst == BM_OK
                ? summary_err_to_status(((const float *)st_buf.contents)[3])
                : wst;
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            if (jo != nil) mirror_lower_tri_f32((float *)jo.contents, total);
            if (ko != nil) mirror_lower_tri_f32((float *)ko.contents, total);
            const uint64_t g_work = tri_pair_count(total, gpu_r);
            const uint64_t c_work = total_pairs - g_work;
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, CHEM_OP_FOCK, key, (double)g_work,
                          (double)c_work, gns_u, t_c1 - t_c0, lns, t_end - t_c0,
                          t_end, sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_r;
            info->cpu_items = total - gpu_r;
            info->gpu_ns = (double)gns_u;
        }
        return fst;
    }
}

// 4. Synchronous Direct RHF-SCF + Pulay DIIS Solver
bm_status bm_gpu_chem_rhf_scf_f32(bm_gpu_chem *ctx, void *atom_xyzq_buf,
                                  void *shell_geom_buf, void *shell_meta_buf,
                                  void *prim_data_buf, void *density_out_buf,
                                  void *fock_out_buf, void *eps_out_buf,
                                  void *coeff_out_buf, void *energies_out_buf,
                                  const bm_chem_rhf_scf_params *params,
                                  bm_chem_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_chem_rhf_scf_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)atom_xyzq_buf;
        id<MTLBuffer> sg = (__bridge id<MTLBuffer>)shell_geom_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)shell_meta_buf;
        id<MTLBuffer> pd = (__bridge id<MTLBuffer>)prim_data_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)density_out_buf;
        id<MTLBuffer> fo = (__bridge id<MTLBuffer>)fock_out_buf;
        id<MTLBuffer> eo = (__bridge id<MTLBuffer>)eps_out_buf;
        id<MTLBuffer> co = (__bridge id<MTLBuffer>)coeff_out_buf;
        id<MTLBuffer> eno = (__bridge id<MTLBuffer>)energies_out_buf;

        const bm_chem_basis_desc *b = &params->basis;
        const size_t a_b = (size_t)b->n_atoms * 16u;
        const size_t s_b = (size_t)b->n_shells * 16u;
        const size_t p_b = (size_t)b->n_prims * 8u;
        const size_t m_b = (size_t)b->n_bf * (size_t)b->n_bf * 4u;
        const size_t e_b = (size_t)b->n_bf * 4u;
        if (!check_range(ab, 0u, a_b, 4u) || !check_range(sg, 0u, s_b, 4u) ||
            !check_range(sm, 0u, s_b, 4u) || !check_range(pd, 0u, p_b, 4u) ||
            !check_range(po, 0u, m_b, 4u) ||
            (fo != nil && !check_range(fo, 0u, m_b, 4u)) ||
            !check_range(eo, 0u, e_b, 4u) ||
            (co != nil && !check_range(co, 0u, m_b, 4u)) ||
            (eno != nil && !check_range(eno, 0u, 16u, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[5] = {po, fo, eo, co, eno};
        size_t o_off[5] = {0u, 0u, 0u, 0u, 0u};
        size_t o_len[5] = {m_b, fo != nil ? m_b : 0u, e_b, co != nil ? m_b : 0u,
                           eno != nil ? 16u : 0u};
        id<MTLBuffer> ins[4] = {ab, sg, sm, pd};
        size_t i_off[4] = {0u, 0u, 0u, 0u};
        size_t i_len[4] = {a_b, s_b, s_b, p_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 5, ins, i_off, i_len, 4) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(ab) || is_private_buf(sg) ||
                             is_private_buf(sm) || is_private_buf(pd) ||
                             is_private_buf(po) || is_private_buf(fo) ||
                             is_private_buf(eo) || is_private_buf(co) ||
                             is_private_buf(eno);
        if ((ctx->mode == BM_CHEM_CPU || ctx->mode == BM_CHEM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work =
            (uint64_t)b->n_bf * (uint64_t)b->n_bf * (uint64_t)params->max_iter;
        const bm_chem_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_CHEM_CPU) {
            return bm_cpu_chem_rhf_scf_f32(
                (const float *)ab.contents, (const float *)sg.contents,
                (const uint32_t *)sm.contents, (const float *)pd.contents,
                (float *)po.contents, fo != nil ? (float *)fo.contents : NULL,
                (float *)eo.contents, co != nil ? (float *)co.contents : NULL,
                eno != nil ? (float *)eno.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmChemScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, CHEM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[CHEM_SC_SH_STAT];
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_rhf_scf_core(
            ctx, cb, sc, ab, 0u, sg, 0u, sm, 0u, pd, 0u, po, 0u, fo, 0u, eo, 0u,
            co, 0u, eno, 0u, st_buf, 0u, st_buf, 16u, params);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        double gns = 0.0;
        bm_status wst =
            commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        if (wst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return wst;
        }
        const float *sf = (const float *)st_buf.contents;
        const uint32_t *su =
            (const uint32_t *)((const uint8_t *)st_buf.contents + 16u);
        bm_status fst = summary_err_to_status(sf[3]);
        const double et = (double)sf[0];
        const double ee = (double)sf[1];
        const double cn = (double)sf[2];
        const double en = et - ee;
        const uint32_t iters = su[0], conv = su[1];
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK &&
            (!isfinite(et) || !isfinite(ee) || !isfinite(en) || !isfinite(cn))) {
            fst = BM_ERR_NONFINITE;
        }
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = b->n_bf;
            info->scf_iters = iters;
            info->scf_converged = conv != 0u ? 1 : 0;
            info->e_tot = et;
            info->e_elec = ee;
            info->e_nuc = en;
            info->comm_norm = cn;
            info->gpu_ns = gns;
        }
        return fst;
    }
}

// 5. Synchronous Molecular DFT Becke-Grid XC Assembly (GPU / CPU / HETERO)
bm_status bm_gpu_chem_dft_xc_f32(bm_gpu_chem *ctx, void *shell_geom_buf,
                                 void *shell_meta_buf, void *prim_data_buf,
                                 void *grid_xyzw_buf, void *density_buf,
                                 void *vxc_out_buf, void *exc_ne_out_buf,
                                 const bm_chem_dft_xc_params *params,
                                 bm_chem_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_chem_dft_xc_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> sg = (__bridge id<MTLBuffer>)shell_geom_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)shell_meta_buf;
        id<MTLBuffer> pd = (__bridge id<MTLBuffer>)prim_data_buf;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)grid_xyzw_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)density_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vxc_out_buf;
        id<MTLBuffer> eno = (__bridge id<MTLBuffer>)exc_ne_out_buf;

        const bm_chem_basis_desc *b = &params->basis;
        const size_t s_b = (size_t)b->n_shells * 16u;
        const size_t p_b = (size_t)b->n_prims * 8u;
        const size_t g_b = (size_t)params->n_grid * 16u;
        const size_t m_b = (size_t)b->n_bf * (size_t)b->n_bf * 4u;
        if (!check_range(sg, 0u, s_b, 4u) || !check_range(sm, 0u, s_b, 4u) ||
            !check_range(pd, 0u, p_b, 4u) || !check_range(gb, 0u, g_b, 4u) ||
            !check_range(db, 0u, m_b, 4u) || !check_range(vo, 0u, m_b, 4u) ||
            (eno != nil && !check_range(eno, 0u, 8u, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {vo, eno};
        size_t o_off[2] = {0u, 0u};
        size_t o_len[2] = {m_b, eno != nil ? 8u : 0u};
        id<MTLBuffer> ins[5] = {sg, sm, pd, gb, db};
        size_t i_off[5] = {0u, 0u, 0u, 0u, 0u};
        size_t i_len[5] = {s_b, s_b, p_b, g_b, m_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 2, ins, i_off, i_len, 5) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(sg) || is_private_buf(sm) ||
                             is_private_buf(pd) || is_private_buf(gb) ||
                             is_private_buf(db) || is_private_buf(vo) ||
                             is_private_buf(eno);
        if ((ctx->mode == BM_CHEM_CPU || ctx->mode == BM_CHEM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)params->n_grid * (uint64_t)b->n_bf;
        const bm_chem_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_CHEM_CPU) {
            return bm_cpu_chem_dft_xc_f32(
                (const float *)sg.contents, (const uint32_t *)sm.contents,
                (const float *)pd.contents, (const float *)gb.contents,
                (const float *)db.contents, (float *)vo.contents,
                eno != nil ? (float *)eno.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmChemScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, CHEM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[CHEM_SC_SH_STAT];
        const uint32_t total = params->n_grid;

        if (eff == BM_CHEM_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_dft_xc_core(
                ctx, cb, sc, sg, 0u, sm, 0u, pd, 0u, gb, 0u, db, 0u, vo, 0u,
                eno, 0u, st_buf, 0u, st_buf, 16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const float *sf = (const float *)st_buf.contents;
            bm_status fst = summary_err_to_status(sf[3]);
            const double exc = (double)sf[0];
            const double ne = (double)sf[1];
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && (!isfinite(exc) || !isfinite(ne))) {
                fst = BM_ERR_NONFINITE;
            }
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->e_xc = exc;
                info->n_elec_grid = ne;
                info->gpu_ns = gns;
            }
            return fst;
        }

        // BM_CHEM_HETERO: split quadrature grid [0, gpu_g) GPU + [gpu_g, n_grid) CPU.
        bm_status vst = bm_cpu_chem_validate_inputs(
            b, NULL, 0, (const float *)sg.contents,
            (const uint32_t *)sm.contents, (const float *)pd.contents,
            (const float *)db.contents);
        if (vst == BM_ERR_RANGE) {
            const float *gp = (const float *)gb.contents;
            for (uint32_t g = 0u; g < total; g++) {
                if (!isfinite(gp[4u * g + 0u]) || !isfinite(gp[4u * g + 1u]) ||
                    !isfinite(gp[4u * g + 2u]) || !isfinite(gp[4u * g + 3u])) {
                    vst = BM_ERR_NONFINITE;
                    break;
                }
            }
        }
        if (vst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return vst;
        }
        const uint64_t kv[5] = {total, b->n_shells, b->n_bf, b->n_prims,
                                (uint64_t)params->functional};
        const uint64_t key = shape_key_chem(kv, 5);
        const double init_frac = 0.65;
        const double frac = hetero_choose_frac(ctx, CHEM_OP_DFT, key,
                                               (double)total, init_frac);
        if (frac <= 0.0) {
            hetero_record_cpu_fallback(ctx, CHEM_OP_DFT, key, init_frac);
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_chem_dft_xc_f32(
                (const float *)sg.contents, (const uint32_t *)sm.contents,
                (const float *)pd.contents, (const float *)gb.contents,
                (const float *)db.contents, (float *)vo.contents,
                eno != nil ? (float *)eno.contents : NULL, params, info);
        }
        const uint32_t gpu_g = compute_aligned_gpu_count(total, 64ull, frac);
        if (gpu_g >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_dft_xc_core(
                ctx, cb, sc, sg, 0u, sm, 0u, pd, 0u, gb, 0u, db, 0u, vo, 0u,
                eno, 0u, st_buf, 0u, st_buf, 16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const float *sf = (const float *)st_buf.contents;
            bm_status fst = summary_err_to_status(sf[3]);
            const double exc = (double)sf[0];
            const double ne = (double)sf[1];
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && (!isfinite(exc) || !isfinite(ne))) {
                fst = BM_ERR_NONFINITE;
            }
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->e_xc = exc;
                info->n_elec_grid = ne;
                info->gpu_ns = gns;
            }
            return fst;
        }

        // Pre-allocate cached host CPU partial Vxc and shared GPU partial Vxc
        // BEFORE creating/encoding cb.
        const size_t nn = (size_t)b->n_bf * (size_t)b->n_bf;
        if (ctx->host_vxc_cap < nn) {
            float *nv = (float *)malloc(m_b);
            if (nv == NULL) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            free(ctx->host_vxc_cpu);
            ctx->host_vxc_cpu = nv;
            ctx->host_vxc_cap = nn;
        }
        if (!ensure_sh(sc, ctx->dev, CHEM_SC_SH_VXC_G, m_b)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> vxc_g_buf = sc->_sh[CHEM_SC_SH_VXC_G];

        const int cal_wait = want_hetero_cal_wait(ctx, CHEM_OP_DFT, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_dft_xc_core(
            ctx, cb, sc, sg, 0u, sm, 0u, pd, 0u, gb, 0u, db, 0u, vxc_g_buf, 0u,
            nil, 0u, st_buf, 0u, st_buf, 16u, params, 0u, gpu_g);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        double c_exc = 0.0, c_ne = 0.0;
        bm_status cst = bm_cpu_chem_dft_xc_range(
            (const float *)sg.contents, (const uint32_t *)sm.contents,
            (const float *)pd.contents, (const float *)gb.contents,
            (const float *)db.contents, ctx->host_vxc_cpu, &c_exc, &c_ne,
            params, gpu_g, total);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        const float *sf = (const float *)st_buf.contents;
        bm_status gst =
            wst == BM_OK ? summary_err_to_status(sf[3]) : wst;
        bm_status fst = merge_err(gst, cst);
        double tot_exc = 0.0, tot_ne = 0.0;
        if (fst == BM_OK) {
            tot_exc = (double)sf[0] + c_exc;
            tot_ne = (double)sf[1] + c_ne;
            if (!isfinite(tot_exc) || !isfinite(tot_ne)) {
                fst = BM_ERR_NONFINITE;
            } else {
                const float *vg = (const float *)vxc_g_buf.contents;
                const float *vc = ctx->host_vxc_cpu;
                float *dst = (float *)vo.contents;
                for (size_t i = 0u; i < nn; i++) {
                    const float mv = vg[i] + vc[i];
                    if (!isfinite(mv)) {
                        fst = BM_ERR_NONFINITE;
                        break;
                    }
                    dst[i] = mv;
                }
            }
        }
        if (fst == BM_OK) {
            if (eno != nil) {
                float *eo_f = (float *)eno.contents;
                eo_f[0] = (float)tot_exc;
                eo_f[1] = (float)tot_ne;
            }
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, CHEM_OP_DFT, key, (double)gpu_g,
                          (double)(total - gpu_g), gns_u, t_c1 - t_c0, lns,
                          t_end - t_c0, t_end, sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_g;
            info->cpu_items = total - gpu_g;
            info->e_xc = tot_exc;
            info->n_elec_grid = tot_ne;
            info->gpu_ns = (double)gns_u;
        }
        return fst;
    }
}
