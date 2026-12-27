// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/mesh.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice workers from src/cpu_mesh.c for BM_MESH_HETERO.
__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_cotan_range(
    const bm_mesh_topo *topo, const float *verts, float *edge_w_out,
    float *diag_out, float *area_out, float cot_clamp, uint32_t v_start,
    uint32_t v_end, uint32_t threads, double *total_area_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_curvature_range(
    const bm_mesh_topo *topo, const float *verts, float *area_out,
    float *normals_out, float *mean_curv_out, float *gauss_curv_out,
    float *laplacian_out, float cot_clamp, int bnd_pi, uint32_t v_start,
    uint32_t v_end, uint32_t threads, double *total_area_out,
    double *euler_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_spmv_range(
    const bm_mesh_topo *topo, const float *edge_w, const float *diag,
    const float *area, const float *x, float *y_out, uint32_t channels,
    float alpha, float beta, uint32_t v_start, uint32_t v_end,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_taubin_step_range(
    const bm_mesh_topo *topo, const float *edge_w, const float *diag,
    const uint8_t *fixed, const float *x_in, float *x_out, float step,
    uint32_t v_start, uint32_t v_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_implicit_rhs_range(
    const bm_mesh_topo *topo, const float *verts_in, const float *edge_w,
    const float *area, const uint8_t *fixed, const float *x_pin, float *rhs_out,
    float *x_out, float dt, uint32_t v_start, uint32_t v_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_geodesic_div_range(
    const bm_mesh_topo *topo, const float *verts, const float *face_grad,
    float *rhs_out, float cot_clamp, uint32_t pin_vertex, uint32_t v_start,
    uint32_t v_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_arap_local_range(
    const bm_mesh_topo *topo, const float *verts_rest, const float *verts_cur,
    const float *edge_w, float *rotations_out, uint32_t v_start, uint32_t v_end,
    uint32_t threads, int want_energy, double *energy_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_arap_rhs_range(
    const bm_mesh_topo *topo, const float *verts_rest, const float *edge_w,
    const float *rotations, const uint8_t *fixed, const float *handle_pos,
    float *rhs_out, uint32_t v_start, uint32_t v_end, uint32_t threads);

#define MESH_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define MESH_HETERO_CAL_CALLS 4u
#define MESH_HETERO_RATE_WEIGHT 0.5
#define MESH_HETERO_SNAP_RATIO 1.15
#define MESH_HETERO_OH_CAP_NS 80000ull
#define MESH_HETERO_HYSTERESIS 0.02
#define MESH_HETERO_MIN_FRAC 0.08
#define MESH_HETERO_MAX_FRAC 0.96
#define MESH_AUTO_GPU_MIN_VERTS 4096u
#define MESH_TG 256u
#define MESH_MAX_RED_GROUPS 1024u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_mesh_mode m)
{
    return m >= BM_MESH_AUTO && m <= BM_MESH_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) {
        return 0;
    }
    if (off > buf.length || need > buf.length - off) {
        return 0;
    }
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) {
        return 0;
    }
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
        if (outs[i] == nil || o_lens[i] == 0u) {
            continue;
        }
        for (int j = i + 1; j < n_outs; j++) {
            if (outs[j] == nil || o_lens[j] == 0u) {
                continue;
            }
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], outs[j], o_offs[j],
                             o_lens[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < n_ins; k++) {
            if (ins[k] == nil || i_lens[k] == 0u) {
                continue;
            }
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

static inline uint64_t shape_key_mesh(uint32_t op, uint32_t nv, uint32_t nf,
                                      uint32_t nnz, uint32_t extra1,
                                      uint32_t extra2)
{
    uint64_t h = (uint64_t)op * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)nv * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)nf * 0x94D049BB133111EBull;
    h ^= (uint64_t)nnz * 0xD6E8FEB86659FD93ull;
    h ^= (uint64_t)extra1 * 0xA0761D6478BD642Full;
    h ^= (uint64_t)extra2 * 0xE7037ED1A0B428DBull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline uint32_t red_groups_for(uint32_t n)
{
    uint32_t g = (n + MESH_TG * 4u - 1u) / (MESH_TG * 4u);
    if (g < 1u) g = 1u;
    if (g > MESH_MAX_RED_GROUPS) g = MESH_MAX_RED_GROUPS;
    return g;
}

static inline uint64_t f64_to_u64_nearest(double v)
{
    if (!isfinite(v) || v <= 0.0) return 0ull;
    return (uint64_t)(v + 0.5);
}

// ---------------------------------------------------------------------------
// Host / MSL Layout-Matched Parameter & State Structs
// ---------------------------------------------------------------------------

typedef struct gpu_mesh_ddg_p {
    uint32_t v_start;
    uint32_t v_count;
    uint32_t n_verts;
    uint32_t n_faces;
    uint32_t flags; // bit0=wr_ew, bit1=wr_diag, bit2=wr_area, bit3=wr_norm,
                    // bit4=wr_h, bit5=wr_k, bit6=wr_lap, bit7=bnd_pi
    float cot_clamp;
    uint32_t pad0;
    uint32_t pad1;
} gpu_mesh_ddg_p;

typedef struct gpu_mesh_spmv_p {
    uint32_t v_start;
    uint32_t v_count;
    uint32_t n_verts;
    uint32_t channels;
    float alpha;
    float beta;
    uint32_t has_area;
    uint32_t pad0;
} gpu_mesh_spmv_p;

typedef struct gpu_mesh_taubin_p {
    uint32_t v_start;
    uint32_t v_count;
    uint32_t n_verts;
    uint32_t has_fixed;
    float step;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_mesh_taubin_p;

typedef struct gpu_mesh_imp_rhs_p {
    uint32_t v_start;
    uint32_t v_count;
    uint32_t n_verts;
    uint32_t has_fixed;
    uint32_t has_xpin;
    float dt;
    uint32_t pad0;
    uint32_t pad1;
} gpu_mesh_imp_rhs_p;

typedef struct gpu_mesh_pcg_p {
    uint32_t n_verts;
    uint32_t channels;
    uint32_t n_groups;
    uint32_t n_tg_v;
    uint32_t has_fixed;
    uint32_t has_area;
    uint32_t pin_vertex; // UINT32_MAX if none
    uint32_t fixed_iters;
    float alpha_m;
    float beta_l;
    float rtol2;
    uint32_t use_dt_from_geo; // 1 = read beta_l from geo_dt_buf[0]
} gpu_mesh_pcg_p;

typedef struct gpu_mesh_geo_p {
    uint32_t n_verts;
    uint32_t n_faces;
    uint32_t nnz_off;
    uint32_t n_sources;
    uint32_t v_start;
    uint32_t v_count;
    uint32_t pin_mode; // 1 = pin sources[0], 0 = no pin (poisson_reg > 0)
    uint32_t n_groups;
    float time_scale;
    float explicit_dt;
    float cot_clamp;
    uint32_t pad0;
} gpu_mesh_geo_p;

typedef struct gpu_mesh_arap_p {
    uint32_t v_start;
    uint32_t v_count;
    uint32_t n_verts;
    uint32_t n_groups;
    uint32_t n_tg_v;
    uint32_t has_init;
    float energy_rtol;
    uint32_t iter_idx;
} gpu_mesh_arap_p;

typedef struct gpu_mesh_fin_p {
    uint32_t mode; // 0=ddg, 1=spmv, 2=taubin, 3=pcg, 4=geo, 5=arap
    uint32_t write_summary;
    uint32_t write_sync;
    uint32_t n_groups;
    uint32_t extra0;
    uint32_t extra1;
    uint32_t pad0;
    uint32_t pad1;
} gpu_mesh_fin_p;

// Shared readback struct in sc->_sh[MESH_SC_SH_STAT] at byte offset 16 (disjoint
// from the 16-byte caller summary_out[0..3]). Holds exact uint32_t counters.
typedef struct mesh_sync_stat {
    uint32_t iters;
    uint32_t aux_iters;
    uint32_t converged;
    uint32_t err_code;
    float metric0; // energy / area
    float metric1; // rel_residual / euler_integral
    float metric2; // heat_dt
    float metric3;
} mesh_sync_stat;

// ---------------------------------------------------------------------------
// Metal Shading Language Kernels (MTLMathModeSafe, Zero Stack Spills)
// ---------------------------------------------------------------------------

static NSString *mesh_metal_source_part1(void)
{
    return @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define MESH_PI 3.14159265358979323846f\n"
        "#define MESH_TWO_PI 6.28318530717958647692f\n"
        "#define MESH_AREA_EPS 1.0e-30f\n"
        "#define MESH_TG 256u\n"
        "#define MESH_SG_COUNT 8u\n"
        "\n"
        "struct DdgP {\n"
        "    uint v_start;\n"
        "    uint v_count;\n"
        "    uint n_verts;\n"
        "    uint n_faces;\n"
        "    uint flags;\n"
        "    float cot_clamp;\n"
        "    uint pad0;\n"
        "    uint pad1;\n"
        "};\n"
        "\n"
        "struct SpmvP {\n"
        "    uint v_start;\n"
        "    uint v_count;\n"
        "    uint n_verts;\n"
        "    uint channels;\n"
        "    float alpha;\n"
        "    float beta;\n"
        "    uint has_area;\n"
        "    uint pad0;\n"
        "};\n"
        "\n"
        "struct TaubinP {\n"
        "    uint v_start;\n"
        "    uint v_count;\n"
        "    uint n_verts;\n"
        "    uint has_fixed;\n"
        "    float step;\n"
        "    uint pad0;\n"
        "    uint pad1;\n"
        "    uint pad2;\n"
        "};\n"
        "\n"
        "struct ImpRhsP {\n"
        "    uint v_start;\n"
        "    uint v_count;\n"
        "    uint n_verts;\n"
        "    uint has_fixed;\n"
        "    uint has_xpin;\n"
        "    float dt;\n"
        "    uint pad0;\n"
        "    uint pad1;\n"
        "};\n"
        "\n"
        "struct PcgP {\n"
        "    uint n_verts;\n"
        "    uint channels;\n"
        "    uint n_groups;\n"
        "    uint n_tg_v;\n"
        "    uint has_fixed;\n"
        "    uint has_area;\n"
        "    uint pin_vertex;\n"
        "    uint fixed_iters;\n"
        "    float alpha_m;\n"
        "    float beta_l;\n"
        "    float rtol2;\n"
        "    uint use_dt_from_geo;\n"
        "};\n"
        "\n"
        "struct GeoP {\n"
        "    uint n_verts;\n"
        "    uint n_faces;\n"
        "    uint nnz_off;\n"
        "    uint n_sources;\n"
        "    uint v_start;\n"
        "    uint v_count;\n"
        "    uint pin_mode;\n"
        "    uint n_groups;\n"
        "    float time_scale;\n"
        "    float explicit_dt;\n"
        "    float cot_clamp;\n"
        "    uint pad0;\n"
        "};\n"
        "\n"
        "struct ArapP {\n"
        "    uint v_start;\n"
        "    uint v_count;\n"
        "    uint n_verts;\n"
        "    uint n_groups;\n"
        "    uint n_tg_v;\n"
        "    uint has_init;\n"
        "    float energy_rtol;\n"
        "    uint iter_idx;\n"
        "};\n"
        "\n"
        "struct FinP {\n"
        "    uint mode;\n"
        "    uint write_summary;\n"
        "    uint write_sync;\n"
        "    uint n_groups;\n"
        "    uint extra0;\n"
        "    uint extra1;\n"
        "    uint pad0;\n"
        "    uint pad1;\n"
        "};\n"
        "\n"
        "struct SyncStat {\n"
        "    uint iters;\n"
        "    uint aux_iters;\n"
        "    uint converged;\n"
        "    uint err_code;\n"
        "    float metric0;\n"
        "    float metric1;\n"
        "    float metric2;\n"
        "    float metric3;\n"
        "};\n"
        "\n"
        "struct PcgState {\n"
        "    uint ind_step[3];\n"
        "    uint ind_red[3];\n"
        "    uint iters;\n"
        "    uint converged; // 0 = running, 1 = converged, 2 = breakdown/error\n"
        "    uint done_mask;\n"
        "    uint err_code;\n"
        "    float alpha[3];\n"
        "    float beta[3];\n"
        "    float2 rz[3];\n"
        "    float2 tol2[3];\n"
        "    float2 b2[3];\n"
        "    float2 r2[3];\n"
        "    float resolved_beta_l;\n"
        "    uint resolved_pin;\n"
        "};\n"
        "\n"
        "struct ArapState {\n"
        "    uint ind_arap[3];\n"
        "    uint ind_arap_red[3];\n"
        "    uint ind_arap_ng[3];\n"
        "    uint outer_iters;\n"
        "    uint total_pcg_iters;\n"
        "    uint arap_converged; // 0 = running, 1 = converged, 2 = breakdown/error\n"
        "    uint all_pcg_conv;\n"
        "    uint err_code;\n"
        "    uint pad0;\n"
        "    float2 prev_energy;\n"
        "    float2 curr_energy;\n"
        "    float last_rel_res;\n"
        "    uint pad1;\n"
        "};\n"
        "\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "\n"
        "static inline float2 df_two_prod(float a, float b) {\n"
        "    float p = a * b;\n"
        "    float e = fma(a, b, -p);\n"
        "    return float2(p, e);\n"
        "}\n"
        "\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    float lo = s.y + a.y + b.y;\n"
        "    return df_two_sum(s.x, lo);\n"
        "}\n"
        "\n"
        "static inline float2 df_sub(float2 a, float2 b) {\n"
        "    return df_add(a, float2(-b.x, -b.y));\n"
        "}\n"
        "\n"
        "static inline float2 df_mul(float2 a, float2 b) {\n"
        "    float2 p = df_two_prod(a.x, b.x);\n"
        "    return df_two_sum(p.x, p.y + a.x * b.y + a.y * b.x);\n"
        "}\n"
        "\n"
        "static inline float2 df_div(float2 a, float2 b) {\n"
        "    float q1 = a.x / b.x;\n"
        "    float2 r = df_sub(a, df_mul(float2(q1, 0.0f), b));\n"
        "    float q2 = r.x / b.x;\n"
        "    return df_two_sum(q1, q2);\n"
        "}\n"
        "\n"
        "static inline float2 df_sqrt(float2 a) {\n"
        "    if (a.x <= 0.0f) return float2(0.0f);\n"
        "    float x = sqrt(a.x);\n"
        "    float2 d = df_sub(a, df_two_prod(x, x));\n"
        "    float c = d.x / (2.0f * x);\n"
        "    return df_two_sum(x, c);\n"
        "}\n"
        "\n"
        "static inline float2 df_atan2_pos(float2 y, float2 x) {\n"
        "    const float2 PI_DF   = float2(3.1415927410125732f, -8.742277657347699e-8f);\n"
        "    const float2 HPI_DF  = float2(1.5707963705062866f, -4.371138828673849e-8f);\n"
        "    const float2 QPI_DF  = float2(0.7853981852531433f, -2.1855694143369247e-8f);\n"
        "    const float2 PI6_DF  = float2(0.5235987901687622f, -1.4570462762246165e-8f);\n"
        "    const float2 PI12_DF = float2(0.2617993950843811f, -7.285231381123082e-9f);\n"
        "    const float2 T12_DF  = float2(0.2679491937160492f, -1.2816748604308335e-9f);\n"
        "    const float2 T6_DF   = float2(0.5773502588272095f,  1.0362447206045864e-8f);\n"
        "    bool neg_x = (x.x < 0.0f);\n"
        "    float2 ax = neg_x ? float2(-x.x, -x.y) : x;\n"
        "    if (y.x <= 0.0f && ax.x <= 0.0f) return float2(0.0f);\n"
        "    bool swap = (y.x > ax.x);\n"
        "    float2 yn = swap ? ax : y;\n"
        "    float2 xn = swap ? y : ax;\n"
        "    float2 num, den, off;\n"
        "    if (yn.x <= 0.1316525f * xn.x) {\n"
        "        num = yn; den = xn; off = float2(0.0f);\n"
        "    } else if (yn.x <= 0.4142136f * xn.x) {\n"
        "        num = df_sub(yn, df_mul(T12_DF, xn));\n"
        "        den = df_add(xn, df_mul(T12_DF, yn));\n"
        "        off = PI12_DF;\n"
        "    } else if (yn.x <= 0.7673270f * xn.x) {\n"
        "        num = df_sub(yn, df_mul(T6_DF, xn));\n"
        "        den = df_add(xn, df_mul(T6_DF, yn));\n"
        "        off = PI6_DF;\n"
        "    } else {\n"
        "        num = df_sub(yn, xn);\n"
        "        den = df_add(xn, yn);\n"
        "        off = QPI_DF;\n"
        "    }\n"
        "    float2 v = df_div(num, den);\n"
        "    float2 v2 = df_mul(v, v);\n"
        "    float hi_p = fma(v2.x, fma(v2.x, -1.0f / 11.0f, 1.0f / 9.0f), -1.0f / 7.0f);\n"
        "    float2 p = df_add(float2(0.2f, -2.9802322e-09f), df_mul(v2, float2(hi_p, 0.0f)));\n"
        "    p = df_add(float2(-0.333333343f, 9.9341075e-09f), df_mul(v2, p));\n"
        "    p = df_add(float2(1.0f, 0.0f), df_mul(v2, p));\n"
        "    float2 a = df_add(off, df_mul(v, p));\n"
        "    if (swap) a = df_sub(HPI_DF, a);\n"
        "    if (neg_x) a = df_sub(PI_DF, a);\n"
        "    return a;\n"
        "}\n"
        "\n"
        "static inline float2 tri_angle_df(float3 pi, float3 pj, float3 pk) {\n"
        "    float2 e1x = df_two_sum(pj.x, -pi.x);\n"
        "    float2 e1y = df_two_sum(pj.y, -pi.y);\n"
        "    float2 e1z = df_two_sum(pj.z, -pi.z);\n"
        "    float2 e2x = df_two_sum(pk.x, -pi.x);\n"
        "    float2 e2y = df_two_sum(pk.y, -pi.y);\n"
        "    float2 e2z = df_two_sum(pk.z, -pi.z);\n"
        "    float2 nx = df_sub(df_mul(e1y, e2z), df_mul(e1z, e2y));\n"
        "    float2 ny = df_sub(df_mul(e1z, e2x), df_mul(e1x, e2z));\n"
        "    float2 nz = df_sub(df_mul(e1x, e2y), df_mul(e1y, e2x));\n"
        "    float2 da = df_sqrt(df_add(df_add(df_mul(nx, nx), df_mul(ny, ny)),\n"
        "                               df_mul(nz, nz)));\n"
        "    float2 di = df_add(df_add(df_mul(e1x, e2x), df_mul(e1y, e2y)),\n"
        "                       df_mul(e1z, e2z));\n"
        "    return df_atan2_pos(da, di);\n"
        "}\n"
        "\n"
        "static inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 s = df_two_sum(a.x, b);\n"
        "    return df_two_sum(s.x, s.y + a.y);\n"
        "}\n"
        "\n"
        "static inline float2 df_from_u32(uint v) {\n"
        "    return df_two_sum(float(v & 0xffff0000u), float(v & 0x0000ffffu));\n"
        "}\n"
        "\n"
        "static inline float2 df_tg_sum(float2 val, uint lid, uint sgl, uint sgid,\n"
        "                               threadgroup float2 *sg_buf) {\n"
        "    float2 v = val;\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float2 o = float2(simd_shuffle_down(v.x, off),\n"
        "                          simd_shuffle_down(v.y, off));\n"
        "        v = df_add(v, o);\n"
        "    }\n"
        "    if (sgl == 0u) sg_buf[sgid] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 out = float2(0.0f);\n"
        "    if (sgid == 0u) {\n"
        "        float2 lv = (sgl < MESH_SG_COUNT) ? sg_buf[sgl] : float2(0.0f);\n"
        "        for (uint off = 4u; off > 0u; off >>= 1u) {\n"
        "            float2 o = float2(simd_shuffle_down(lv.x, off),\n"
        "                              simd_shuffle_down(lv.y, off));\n"
        "            lv = df_add(lv, o);\n"
        "        }\n"
        "        out = lv;\n"
        "    }\n"
        "    return out;\n"
        "}\n"
        "\n"
        "static inline void record_err(device atomic_uint *err_flag, uint code) {\n"
        "    // 1 = NONFINITE (highest priority), 2 = RANGE\n"
        "    if (code == 0u) return;\n"
        "    uint cur = atomic_load_explicit(err_flag, memory_order_relaxed);\n"
        "    while (true) {\n"
        "        if (cur == 1u || (cur == 2u && code == 2u)) return;\n"
        "        if (atomic_compare_exchange_weak_explicit(\n"
        "                err_flag, &cur, code, memory_order_relaxed,\n"
        "                memory_order_relaxed)) {\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float3 load_v3(const device float *p, uint i) {\n"
        "    ulong o = ulong(i) * 3ul;\n"
        "    return float3(p[o], p[o + 1ul], p[o + 2ul]);\n"
        "}\n"
        "\n"
        "static inline void store_v3(device float *p, uint i, float3 v) {\n"
        "    ulong o = ulong(i) * 3ul;\n"
        "    p[o] = v.x;\n"
        "    p[o + 1ul] = v.y;\n"
        "    p[o + 2ul] = v.z;\n"
        "}\n"
        "\n"
        "static inline bool finite3(float3 v) {\n"
        "    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);\n"
        "}\n"
        "\n"
        "static inline uint tri_contrib(float3 pi, float3 pj, float3 pk,\n"
        "                               thread float &af, thread float3 &nf,\n"
        "                               thread float &hc_j, thread float &hc_k) {\n"
        "    if (!finite3(pj) || !finite3(pk)) return 1u;\n"
        "    float3 e1 = pj - pi;\n"
        "    float3 e2 = pk - pi;\n"
        "    float3 e3 = pk - pj;\n"
        "    nf = cross(e1, e2);\n"
        "    float da2 = dot(nf, nf);\n"
        "    if (!isfinite(da2)) return 1u;\n"
        "    float da = sqrt(da2);\n"
        "    if (da <= MESH_AREA_EPS) return 2u;\n"
        "    float dot_i = dot(e1, e2);\n"
        "    float dot_j = -dot(e1, e3);\n"
        "    float dot_k = dot(e2, e3);\n"
        "    float inv_da = 1.0f / da;\n"
        "    float cot_j = dot_j * inv_da;\n"
        "    float cot_k = dot_k * inv_da;\n"
        "    if (!isfinite(cot_j) || !isfinite(cot_k)) return 1u;\n"
        "    if (dot_i >= 0.0f && dot_j >= 0.0f && dot_k >= 0.0f) {\n"
        "        af = 0.125f * (dot(e1, e1) * cot_k + dot(e2, e2) * cot_j);\n"
        "    } else if (dot_i < 0.0f) {\n"
        "        af = 0.25f * da;\n"
        "    } else {\n"
        "        af = 0.125f * da;\n"
        "    }\n"
        "    hc_j = 0.5f * cot_j;\n"
        "    hc_k = 0.5f * cot_k;\n"
        "    return 0u;\n"
        "}\n"
        "\n"
        "kernel void mesh_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                          constant uint &count [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void mesh_zero_f32(device float *buf [[buffer(0)]],\n"
        "                          constant uint &count [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = 0.0f;\n"
        "}\n"
        "\n"
        "// Unified Pillar 1 Cotangent Laplacian & Curvature kernel (ring fast-path +\n"
        "// exact non-manifold fallback).\n"
        "kernel void mesh_ddg_eval_f32(\n"
        "    const device float *verts [[buffer(0)]],\n"
        "    const device uint *adj_ptr [[buffer(1)]],\n"
        "    const device uint *adj_col [[buffer(2)]],\n"
        "    const device uchar *ring_kind [[buffer(3)]],\n"
        "    const device uchar *is_boundary [[buffer(4)]],\n"
        "    const device uint *vf_ptr [[buffer(5)]],\n"
        "    const device uint *vf_fc [[buffer(6)]],\n"
        "    const device uint *faces [[buffer(7)]],\n"
        "    device float *edge_w_out [[buffer(8)]],\n"
        "    device float *diag_out [[buffer(9)]],\n"
        "    device float *area_out [[buffer(10)]],\n"
        "    device float *normals_out [[buffer(11)]],\n"
        "    device float *mean_h_out [[buffer(12)]],\n"
        "    device float *gauss_k_out [[buffer(13)]],\n"
        "    device float *lap_out [[buffer(14)]],\n"
        "    device atomic_uint *err_flag [[buffer(15)]],\n"
        "    device float2 *part_area [[buffer(16)]],\n"
        "    device float2 *part_euler [[buffer(17)]],\n"
        "    constant DdgP &P [[buffer(18)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint ntg [[threadgroups_per_grid]]) {\n"
        "    float2 loc_a = float2(0.0f);\n"
        "    float2 loc_e = float2(0.0f);\n"
        "    const uint wr_ew = (P.flags & 1u);\n"
        "    const uint wr_diag = (P.flags & 2u);\n"
        "    const uint wr_area = (P.flags & 4u);\n"
        "    const uint wr_norm = (P.flags & 8u);\n"
        "    const uint wr_h = (P.flags & 16u);\n"
        "    const uint wr_k = (P.flags & 32u);\n"
        "    const uint wr_lap = (P.flags & 64u);\n"
        "    const uint bnd_pi = (P.flags & 128u);\n"
        "    const uint want_red = (P.flags & 256u);\n"
        "    const bool want_theta = (wr_k != 0u) || (want_red != 0u && wr_ew == 0u);\n"
        "\n"
        "    const uint total_threads = ntg * MESH_TG;\n"
        "    for (uint off = gid; off < P.v_count; off += total_threads) {\n"
        "        const uint i = P.v_start + off;\n"
        "        const float3 pi = load_v3(verts, i);\n"
        "        if (!finite3(pi)) {\n"
        "            record_err(err_flag, 1u);\n"
        "            continue;\n"
        "        }\n"
        "        const uint e0 = adj_ptr[i];\n"
        "        const uint e1 = adj_ptr[i + 1u];\n"
        "        const uint deg = e1 - e0;\n"
        "        const uchar kind = ring_kind[i];\n"
        "\n"
        "        float area_acc = 0.0f;\n"
        "        float3 norm_acc = float3(0.0f);\n"
        "        float2 theta_df = float2(0.0f);\n"
        "        float diag_acc = 0.0f;\n"
        "        float3 lx_acc = float3(0.0f);\n"
        "        uint err = 0u;\n"
        "\n"
        "        if (kind == 0u || kind == 1u) {\n"
        "            const uint n_tri = (kind == 0u) ? deg : (deg - 1u);\n"
        "            const uint v0 = adj_col[e0];\n"
        "            const float3 pv0 = load_v3(verts, v0);\n"
        "            if (!finite3(pv0)) {\n"
        "                record_err(err_flag, 1u);\n"
        "                continue;\n"
        "            }\n"
        "            float3 p_prev = pv0;\n"
        "            float prev_right = 0.0f;\n"
        "            float first_left = 0.0f;\n"
        "            for (uint k = 0u; k < n_tri; k++) {\n"
        "                bool closing = (kind == 0u && k + 1u == n_tri);\n"
        "                float3 p_next = closing ? pv0 : load_v3(verts, adj_col[e0 + k + 1u]);\n"
        "                float af = 0.0f, hc_j = 0.0f, hc_k = 0.0f;\n"
        "                float3 nf = float3(0.0f);\n"
        "                err = tri_contrib(pi, p_prev, p_next, af, nf, hc_j, hc_k);\n"
        "                if (err != 0u) break;\n"
        "                area_acc += af;\n"
        "                norm_acc += nf;\n"
        "                if (want_theta) {\n"
        "                    theta_df = df_add(theta_df, tri_angle_df(pi, p_prev, p_next));\n"
        "                }\n"
        "                if (k == 0u) {\n"
        "                    if (kind == 1u) {\n"
        "                        float w0 = clamp(hc_k, 0.0f, P.cot_clamp);\n"
        "                        if (wr_ew != 0u) edge_w_out[e0] = w0;\n"
        "                        diag_acc += w0;\n"
        "                        lx_acc = fma(float3(w0), pi - pv0, lx_acc);\n"
        "                    } else {\n"
        "                        first_left = hc_k;\n"
        "                    }\n"
        "                } else {\n"
        "                    float wt = clamp(prev_right + hc_k, 0.0f, P.cot_clamp);\n"
        "                    if (wr_ew != 0u) edge_w_out[e0 + k] = wt;\n"
        "                    diag_acc += wt;\n"
        "                    lx_acc = fma(float3(wt), pi - p_prev, lx_acc);\n"
        "                }\n"
        "                prev_right = hc_j;\n"
        "                p_prev = p_next;\n"
        "            }\n"
        "            if (err != 0u) {\n"
        "                record_err(err_flag, err);\n"
        "                continue;\n"
        "            }\n"
        "            if (kind == 0u) {\n"
        "                float w0 = clamp(prev_right + first_left, 0.0f, P.cot_clamp);\n"
        "                if (wr_ew != 0u) edge_w_out[e0] = w0;\n"
        "                diag_acc += w0;\n"
        "                lx_acc = fma(float3(w0), pi - pv0, lx_acc);\n"
        "            } else {\n"
        "                float wl = clamp(prev_right, 0.0f, P.cot_clamp);\n"
        "                if (wr_ew != 0u) edge_w_out[e0 + deg - 1u] = wl;\n"
        "                diag_acc += wl;\n"
        "                lx_acc = fma(float3(wl), pi - p_prev, lx_acc);\n"
        "            }\n"
        "        } else {\n"
        "            const uint f0 = vf_ptr[i];\n"
        "            const uint f1 = vf_ptr[i + 1u];\n"
        "            if (f0 == f1) {\n"
        "                record_err(err_flag, 2u);\n"
        "                continue;\n"
        "            }\n"
        "            for (uint idx = f0; idx < f1; idx++) {\n"
        "                const uint fc = vf_fc[idx];\n"
        "                const uint f = fc >> 2;\n"
        "                const uint c = fc & 3u;\n"
        "                const ulong fo = ulong(f) * 3ul;\n"
        "                const uint jv = faces[fo + ((c + 1u) % 3u)];\n"
        "                const uint kv = faces[fo + ((c + 2u) % 3u)];\n"
        "                float3 pj = load_v3(verts, jv);\n"
        "                float3 pk = load_v3(verts, kv);\n"
        "                float af = 0.0f, hc_j = 0.0f, hc_k = 0.0f;\n"
        "                float3 nf = float3(0.0f);\n"
        "                err = tri_contrib(pi, pj, pk, af, nf, hc_j, hc_k);\n"
        "                if (err != 0u) break;\n"
        "                area_acc += af;\n"
        "                norm_acc += nf;\n"
        "                if (want_theta) {\n"
        "                    theta_df = df_add(theta_df, tri_angle_df(pi, pj, pk));\n"
        "                }\n"
        "            }\n"
        "            if (err != 0u) {\n"
        "                record_err(err_flag, err);\n"
        "                continue;\n"
        "            }\n"
        "            for (uint r = 0u; r < deg; r++) {\n"
        "                const uint nb = adj_col[e0 + r];\n"
        "                float wsum = 0.0f;\n"
        "                for (uint idx = f0; idx < f1; idx++) {\n"
        "                    const uint fc = vf_fc[idx];\n"
        "                    const uint f = fc >> 2;\n"
        "                    const uint c = fc & 3u;\n"
        "                    const ulong fo = ulong(f) * 3ul;\n"
        "                    const uint jv = faces[fo + ((c + 1u) % 3u)];\n"
        "                    const uint kv = faces[fo + ((c + 2u) % 3u)];\n"
        "                    if (jv != nb && kv != nb) continue;\n"
        "                    float af = 0.0f, hc_j = 0.0f, hc_k = 0.0f;\n"
        "                    float3 nf = float3(0.0f);\n"
        "                    tri_contrib(pi, load_v3(verts, jv), load_v3(verts, kv),\n"
        "                                af, nf, hc_j, hc_k);\n"
        "                    if (jv == nb) wsum += hc_k;\n"
        "                    if (kv == nb) wsum += hc_j;\n"
        "                }\n"
        "                float wr = clamp(wsum, 0.0f, P.cot_clamp);\n"
        "                if (wr_ew != 0u) edge_w_out[e0 + r] = wr;\n"
        "                diag_acc += wr;\n"
        "                lx_acc = fma(float3(wr), pi - load_v3(verts, nb), lx_acc);\n"
        "            }\n"
        "        }\n"
        "\n"
        "        if (!isfinite(area_acc) || !isfinite(diag_acc) ||\n"
        "            !isfinite(theta_df.x) || !isfinite(theta_df.y) ||\n"
        "            !finite3(norm_acc) || !finite3(lx_acc)) {\n"
        "            record_err(err_flag, 1u);\n"
        "            continue;\n"
        "        }\n"
        "        if (area_acc <= MESH_AREA_EPS) {\n"
        "            record_err(err_flag, 2u);\n"
        "            continue;\n"
        "        }\n"
        "        if (wr_diag != 0u) diag_out[i] = diag_acc;\n"
        "        if (wr_area != 0u) area_out[i] = area_acc;\n"
        "        if (wr_norm != 0u) {\n"
        "            float nlen = length(norm_acc);\n"
        "            float3 nh = (nlen > MESH_AREA_EPS) ? (norm_acc / nlen) : float3(0.0f);\n"
        "            store_v3(normals_out, i, nh);\n"
        "        }\n"
        "        if (wr_h != 0u) {\n"
        "            float hi = length(lx_acc) / (2.0f * area_acc);\n"
        "            if (!isfinite(hi)) record_err(err_flag, 1u);\n"
        "            mean_h_out[i] = hi;\n"
        "        }\n"
        "        float2 defect_df = float2(0.0f);\n"
        "        if (want_theta) {\n"
        "            const float2 PI_DF = float2(3.1415927410125732f, -8.742277657347699e-8f);\n"
        "            const float2 TWO_PI_DF = float2(6.2831854820251465f, -1.7484555314695398e-7f);\n"
        "            const float2 target_ang =\n"
        "                (bnd_pi != 0u && is_boundary[i] != 0u) ? PI_DF : TWO_PI_DF;\n"
        "            defect_df = df_sub(target_ang, theta_df);\n"
        "        }\n"
        "        if (wr_k != 0u) {\n"
        "            float ki = (defect_df.x + defect_df.y) / area_acc;\n"
        "            if (!isfinite(ki)) record_err(err_flag, 1u);\n"
        "            gauss_k_out[i] = ki;\n"
        "        }\n"
        "        if (wr_lap != 0u) {\n"
        "            store_v3(lap_out, i, lx_acc);\n"
        "        }\n"
        "        if (want_red != 0u) {\n"
        "            loc_a = df_add_f(loc_a, area_acc);\n"
        "            loc_e = df_add(loc_e, defect_df);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    if (want_red != 0u) {\n"
        "        threadgroup float2 sg_a[MESH_SG_COUNT];\n"
        "        threadgroup float2 sg_e[MESH_SG_COUNT];\n"
        "        float2 ta = df_tg_sum(loc_a, lid, sgl, sgid, sg_a);\n"
        "        float2 te = df_tg_sum(loc_e, lid, sgl, sgid, sg_e);\n"
        "        if (lid == 0u) {\n"
        "            part_area[tgid] = ta;\n"
        "            part_euler[tgid] = te;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_spmv_f32(\n"
        "    const device uint *adj_ptr [[buffer(0)]],\n"
        "    const device uint *adj_col [[buffer(1)]],\n"
        "    const device float *edge_w [[buffer(2)]],\n"
        "    const device float *diag [[buffer(3)]],\n"
        "    const device float *area [[buffer(4)]],\n"
        "    const device float *x [[buffer(5)]],\n"
        "    device float *y_out [[buffer(6)]],\n"
        "    device atomic_uint *err_flag [[buffer(7)]],\n"
        "    constant SpmvP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.v_count) return;\n"
        "    const uint i = P.v_start + gid;\n"
        "    const uint e0 = adj_ptr[i];\n"
        "    const uint e1 = adj_ptr[i + 1u];\n"
        "    const float di = diag[i];\n"
        "    const float ma = (P.has_area != 0u && P.alpha != 0.0f) ? (P.alpha * area[i]) : 0.0f;\n"
        "    if (P.channels == 1u) {\n"
        "        const float xi = x[i];\n"
        "        float s = 0.0f;\n"
        "        for (uint e = e0; e < e1; e++) {\n"
        "            s = fma(edge_w[e], x[adj_col[e]], s);\n"
        "        }\n"
        "        float lx = fma(di, xi, -s);\n"
        "        float yi = (P.has_area != 0u && P.alpha != 0.0f) ? fma(ma, xi, P.beta * lx)\n"
        "                                                         : (P.beta * lx);\n"
        "        if (!isfinite(yi)) record_err(err_flag, 1u);\n"
        "        y_out[i] = yi;\n"
        "    } else {\n"
        "        const float3 xi = load_v3(x, i);\n"
        "        float3 s = float3(0.0f);\n"
        "        for (uint e = e0; e < e1; e++) {\n"
        "            s = fma(float3(edge_w[e]), load_v3(x, adj_col[e]), s);\n"
        "        }\n"
        "        float3 lx = fma(float3(di), xi, -s);\n"
        "        float3 yi = (P.has_area != 0u && P.alpha != 0.0f)\n"
        "                        ? fma(float3(ma), xi, P.beta * lx)\n"
        "                        : (P.beta * lx);\n"
        "        if (!finite3(yi)) record_err(err_flag, 1u);\n"
        "        store_v3(y_out, i, yi);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_taubin_init_pin_f32(\n"
        "    const device float *verts_in [[buffer(0)]],\n"
        "    const device uchar *fixed [[buffer(1)]],\n"
        "    const device float *x_pin [[buffer(2)]],\n"
        "    device float *dst [[buffer(3)]],\n"
        "    device atomic_uint *err_flag [[buffer(4)]],\n"
        "    constant ImpRhsP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_verts) return;\n"
        "    float3 v = (P.has_fixed != 0u && P.has_xpin != 0u && fixed[gid] != 0u)\n"
        "                   ? load_v3(x_pin, gid)\n"
        "                   : load_v3(verts_in, gid);\n"
        "    if (!finite3(v)) record_err(err_flag, 1u);\n"
        "    store_v3(dst, gid, v);\n"
        "}\n"
        "\n"
        "kernel void mesh_taubin_step_f32(\n"
        "    const device uint *adj_ptr [[buffer(0)]],\n"
        "    const device uint *adj_col [[buffer(1)]],\n"
        "    const device float *edge_w [[buffer(2)]],\n"
        "    const device float *diag [[buffer(3)]],\n"
        "    const device uchar *fixed [[buffer(4)]],\n"
        "    const device float *x_in [[buffer(5)]],\n"
        "    device float *x_out [[buffer(6)]],\n"
        "    device atomic_uint *err_flag [[buffer(7)]],\n"
        "    constant TaubinP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.v_count) return;\n"
        "    const uint i = P.v_start + gid;\n"
        "    const float3 xi = load_v3(x_in, i);\n"
        "    if (!finite3(xi)) {\n"
        "        record_err(err_flag, 1u);\n"
        "        store_v3(x_out, i, xi);\n"
        "        return;\n"
        "    }\n"
        "    const float di = diag[i];\n"
        "    if ((P.has_fixed != 0u && fixed[i] != 0u) || di <= MESH_AREA_EPS) {\n"
        "        store_v3(x_out, i, xi);\n"
        "        return;\n"
        "    }\n"
        "    const uint e0 = adj_ptr[i];\n"
        "    const uint e1 = adj_ptr[i + 1u];\n"
        "    float3 s = float3(0.0f);\n"
        "    for (uint e = e0; e < e1; e++) {\n"
        "        s = fma(float3(edge_w[e]), load_v3(x_in, adj_col[e]), s);\n"
        "    }\n"
        "    float3 d = s * (1.0f / di) - xi;\n"
        "    float3 xo = fma(float3(P.step), d, xi);\n"
        "    if (!finite3(xo)) record_err(err_flag, 1u);\n"
        "    store_v3(x_out, i, xo);\n"
        "}\n"
        "\n"
        "kernel void mesh_imp_build_rhs_f32(\n"
        "    const device uint *adj_ptr [[buffer(0)]],\n"
        "    const device uint *adj_col [[buffer(1)]],\n"
        "    const device float *verts_in [[buffer(2)]],\n"
        "    const device float *edge_w [[buffer(3)]],\n"
        "    const device float *area [[buffer(4)]],\n"
        "    const device uchar *fixed [[buffer(5)]],\n"
        "    const device float *x_pin [[buffer(6)]],\n"
        "    device float *rhs_out [[buffer(7)]],\n"
        "    device float *x_out [[buffer(8)]],\n"
        "    device atomic_uint *err_flag [[buffer(9)]],\n"
        "    constant ImpRhsP &P [[buffer(10)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.v_count) return;\n"
        "    const uint i = P.v_start + gid;\n"
        "    const float3 vi = load_v3(verts_in, i);\n"
        "    const float ai = area[i];\n"
        "    if (!finite3(vi) || !isfinite(ai)) {\n"
        "        record_err(err_flag, 1u);\n"
        "        return;\n"
        "    }\n"
        "    if (ai <= MESH_AREA_EPS) {\n"
        "        record_err(err_flag, 2u);\n"
        "        return;\n"
        "    }\n"
        "    if (P.has_fixed != 0u && fixed[i] != 0u) {\n"
        "        float3 xp = (P.has_xpin != 0u) ? load_v3(x_pin, i) : vi;\n"
        "        if (!finite3(xp)) record_err(err_flag, 1u);\n"
        "        store_v3(x_out, i, xp);\n"
        "        store_v3(rhs_out, i, float3(0.0f));\n"
        "        return;\n"
        "    }\n"
        "    store_v3(x_out, i, vi);\n"
        "    float3 b = ai * vi;\n"
        "    if (P.has_fixed != 0u) {\n"
        "        const uint e0 = adj_ptr[i];\n"
        "        const uint e1 = adj_ptr[i + 1u];\n"
        "        for (uint e = e0; e < e1; e++) {\n"
        "            uint nb = adj_col[e];\n"
        "            if (fixed[nb] != 0u) {\n"
        "                float3 pn = (P.has_xpin != 0u) ? load_v3(x_pin, nb)\n"
        "                                               : load_v3(verts_in, nb);\n"
        "                b = fma(float3(P.dt * edge_w[e]), pn, b);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (!finite3(b)) record_err(err_flag, 1u);\n"
        "    store_v3(rhs_out, i, b);\n"
        "}\n"
        "\n"
        "// Geodesic helper kernels: mean edge length, heat RHS, face grad, vert div, shift.\n"
        "kernel void mesh_geo_hmean_part_f32(\n"
        "    const device uint *adj_ptr [[buffer(0)]],\n"
        "    const device uint *adj_col [[buffer(1)]],\n"
        "    const device float *verts [[buffer(2)]],\n"
        "    device float2 *part_sum [[buffer(3)]],\n"
        "    device atomic_uint *err_flag [[buffer(4)]],\n"
        "    constant GeoP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint ntg [[threadgroups_per_grid]]) {\n"
        "    float2 loc = float2(0.0f);\n"
        "    const uint stride = ntg * MESH_TG;\n"
        "    for (uint i = gid; i < P.n_verts; i += stride) {\n"
        "        float3 pi = load_v3(verts, i);\n"
        "        if (!finite3(pi)) {\n"
        "            record_err(err_flag, 1u);\n"
        "            continue;\n"
        "        }\n"
        "        uint e0 = adj_ptr[i];\n"
        "        uint e1 = adj_ptr[i + 1u];\n"
        "        for (uint e = e0; e < e1; e++) {\n"
        "            float3 pj = load_v3(verts, adj_col[e]);\n"
        "            loc = df_add_f(loc, length(pj - pi));\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg_buf[MESH_SG_COUNT];\n"
        "    float2 tot = df_tg_sum(loc, lid, sgl, sgid, sg_buf);\n"
        "    if (lid == 0u) part_sum[tgid] = tot;\n"
        "}\n"
        "\n"
        "kernel void mesh_geo_prep_heat_f32(\n"
        "    const device float2 *part_sum [[buffer(0)]],\n"
        "    const device uint *sources [[buffer(1)]],\n"
        "    const device float *area [[buffer(2)]],\n"
        "    const device float *diag [[buffer(3)]],\n"
        "    device float *rhs_heat [[buffer(4)]],\n"
        "    device float *geo_meta [[buffer(5)]], // [0]=dt, [1]=as_type<float>(pin_v)\n"
        "    device atomic_uint *err_flag [[buffer(6)]],\n"
        "    constant GeoP &P [[buffer(7)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 loc = float2(0.0f);\n"
        "    if (P.explicit_dt <= 0.0f) {\n"
        "        for (uint i = lid; i < P.n_groups; i += MESH_TG) {\n"
        "            loc = df_add(loc, part_sum[i]);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg_buf[MESH_SG_COUNT];\n"
        "    float2 tot = df_tg_sum(loc, lid, sgl, sgid, sg_buf);\n"
        "\n"
        "    for (uint k = lid; k < P.n_sources; k += MESH_TG) {\n"
        "        uint s = sources[k];\n"
        "        if (s >= P.n_verts) {\n"
        "            record_err(err_flag, 2u);\n"
        "        } else {\n"
        "            rhs_heat[s] = 1.0f;\n"
        "        }\n"
        "    }\n"
        "    for (uint i = lid; i < P.n_verts; i += MESH_TG) {\n"
        "        float ai = area[i];\n"
        "        float di = diag[i];\n"
        "        if (!isfinite(ai) || !isfinite(di)) {\n"
        "            record_err(err_flag, 1u);\n"
        "        } else if (ai <= MESH_AREA_EPS) {\n"
        "            record_err(err_flag, 2u);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        float dt = P.explicit_dt;\n"
        "        if (dt <= 0.0f) {\n"
        "            if (P.nnz_off == 0u) {\n"
        "                record_err(err_flag, 2u);\n"
        "                dt = 1.0f;\n"
        "            } else {\n"
        "                float2 nnz_df = df_from_u32(P.nnz_off);\n"
        "                float hm = (tot.x + tot.y) / (nnz_df.x + nnz_df.y);\n"
        "                dt = P.time_scale * hm * hm;\n"
        "                if (!isfinite(dt)) {\n"
        "                    record_err(err_flag, 1u);\n"
        "                    dt = 1.0f;\n"
        "                } else if (dt <= MESH_AREA_EPS) {\n"
        "                    record_err(err_flag, 2u);\n"
        "                    dt = 1.0f;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        geo_meta[0] = dt;\n"
        "        uint pin_v = 0xffffffffu;\n"
        "        if (P.pin_mode != 0u && P.n_sources > 0u) {\n"
        "            uint s0 = sources[0];\n"
        "            pin_v = (s0 < P.n_verts) ? s0 : 0xffffffffu;\n"
        "        }\n"
        "        geo_meta[1] = as_type<float>(pin_v);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_geo_face_grad_f32(\n"
        "    const device uint *faces [[buffer(0)]],\n"
        "    const device float *verts [[buffer(1)]],\n"
        "    const device float *u [[buffer(2)]],\n"
        "    device float *face_grad [[buffer(3)]],\n"
        "    device atomic_uint *err_flag [[buffer(4)]],\n"
        "    constant GeoP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_faces) return;\n"
        "    ulong fo = ulong(gid) * 3ul;\n"
        "    uint i0 = faces[fo + 0ul];\n"
        "    uint i1 = faces[fo + 1ul];\n"
        "    uint i2 = faces[fo + 2ul];\n"
        "    float3 p0 = load_v3(verts, i0);\n"
        "    float3 p1 = load_v3(verts, i1);\n"
        "    float3 p2 = load_v3(verts, i2);\n"
        "    float3 e01 = p1 - p0;\n"
        "    float3 e02 = p2 - p0;\n"
        "    float3 nf = cross(e01, e02);\n"
        "    float da = length(nf);\n"
        "    if (!isfinite(da)) {\n"
        "        record_err(err_flag, 1u);\n"
        "        store_v3(face_grad, gid, float3(0.0f));\n"
        "        return;\n"
        "    }\n"
        "    if (da <= MESH_AREA_EPS) {\n"
        "        store_v3(face_grad, gid, float3(0.0f));\n"
        "        return;\n"
        "    }\n"
        "    float inv_da = 1.0f / da;\n"
        "    float3 n = nf * inv_da;\n"
        "    float du1 = u[i1] - u[i0];\n"
        "    float du2 = u[i2] - u[i0];\n"
        "    float3 r1 = cross(n, p0 - p2);\n"
        "    float3 r2 = cross(n, e01);\n"
        "    float3 g = fma(float3(du1), r1, du2 * r2) * inv_da;\n"
        "    float gn = length(g);\n"
        "    if (!isfinite(gn)) {\n"
        "        record_err(err_flag, 1u);\n"
        "        store_v3(face_grad, gid, float3(0.0f));\n"
        "        return;\n"
        "    }\n"
        "    float3 xf = (gn > MESH_AREA_EPS) ? (-g / gn) : float3(0.0f);\n"
        "    store_v3(face_grad, gid, xf);\n"
        "}\n"
        "\n"
        "kernel void mesh_geo_vert_div_f32(\n"
        "    const device uint *vf_ptr [[buffer(0)]],\n"
        "    const device uint *vf_fc [[buffer(1)]],\n"
        "    const device uint *faces [[buffer(2)]],\n"
        "    const device float *verts [[buffer(3)]],\n"
        "    const device float *face_grad [[buffer(4)]],\n"
        "    const device float *geo_meta [[buffer(5)]],\n"
        "    device float *rhs_out [[buffer(6)]],\n"
        "    device atomic_uint *err_flag [[buffer(7)]],\n"
        "    constant GeoP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.v_count) return;\n"
        "    const uint i = P.v_start + gid;\n"
        "    const uint pin_v = as_type<uint>(geo_meta[1]);\n"
        "    if (i == pin_v) {\n"
        "        rhs_out[i] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    const float3 pi = load_v3(verts, i);\n"
        "    const uint f0 = vf_ptr[i];\n"
        "    const uint f1 = vf_ptr[i + 1u];\n"
        "    float div_i = 0.0f;\n"
        "    for (uint idx = f0; idx < f1; idx++) {\n"
        "        uint fc = vf_fc[idx];\n"
        "        uint f = fc >> 2;\n"
        "        uint c = fc & 3u;\n"
        "        ulong fo = ulong(f) * 3ul;\n"
        "        float3 pj = load_v3(verts, faces[fo + ((c + 1u) % 3u)]);\n"
        "        float3 pk = load_v3(verts, faces[fo + ((c + 2u) % 3u)]);\n"
        "        float3 e1 = pj - pi;\n"
        "        float3 e2 = pk - pi;\n"
        "        float3 e3 = pk - pj;\n"
        "        float da = length(cross(e1, e2));\n"
        "        if (da <= MESH_AREA_EPS) continue;\n"
        "        float inv_da = 1.0f / da;\n"
        "        float cot_j = clamp(-dot(e1, e3) * inv_da, -P.cot_clamp, P.cot_clamp);\n"
        "        float cot_k = clamp(dot(e2, e3) * inv_da, -P.cot_clamp, P.cot_clamp);\n"
        "        float3 xf = load_v3(face_grad, f);\n"
        "        div_i = fma(0.5f, fma(cot_k, dot(e1, xf), cot_j * dot(e2, xf)), div_i);\n"
        "    }\n"
        "    if (!isfinite(div_i)) record_err(err_flag, 1u);\n"
        "    rhs_out[i] = -div_i;\n"
        "}\n"
        "\n"
        "kernel void mesh_geo_min_src_f32(\n"
        "    const device uint *sources [[buffer(0)]],\n"
        "    const device float *phi [[buffer(1)]],\n"
        "    device float *geo_meta [[buffer(2)]], // writes [2] = min_s\n"
        "    device atomic_uint *err_flag [[buffer(3)]],\n"
        "    constant GeoP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float mn = INFINITY;\n"
        "    uint loc_valid = 0u;\n"
        "    for (uint k = lid; k < P.n_sources; k += MESH_TG) {\n"
        "        uint s = sources[k];\n"
        "        if (s < P.n_verts) {\n"
        "            loc_valid = 1u;\n"
        "            float v = phi[s];\n"
        "            if (!isfinite(v)) {\n"
        "                record_err(err_flag, 1u);\n"
        "            } else if (v < mn) {\n"
        "                mn = v;\n"
        "            }\n"
        "        } else {\n"
        "            record_err(err_flag, 2u);\n"
        "        }\n"
        "    }\n"
        "    mn = simd_min(mn);\n"
        "    loc_valid = simd_max(loc_valid);\n"
        "    threadgroup float sg_mn[MESH_SG_COUNT];\n"
        "    threadgroup uint sg_ok[MESH_SG_COUNT];\n"
        "    if (sgl == 0u) {\n"
        "        sg_mn[sgid] = mn;\n"
        "        sg_ok[sgid] = loc_valid;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float gmn = INFINITY;\n"
        "        uint any_ok = 0u;\n"
        "        for (uint j = 0u; j < MESH_SG_COUNT; j++) {\n"
        "            if (sg_mn[j] < gmn) gmn = sg_mn[j];\n"
        "            if (sg_ok[j] != 0u) any_ok = 1u;\n"
        "        }\n"
        "        if (any_ok == 0u) {\n"
        "            record_err(err_flag, 2u);\n"
        "            gmn = 0.0f;\n"
        "        } else if (!isfinite(gmn)) {\n"
        "            record_err(err_flag, 1u);\n"
        "            gmn = 0.0f;\n"
        "        }\n"
        "        geo_meta[2] = gmn;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_geo_shift_f32(\n"
        "    device float *phi [[buffer(0)]],\n"
        "    const device float *geo_meta [[buffer(1)]],\n"
        "    device atomic_uint *err_flag [[buffer(2)]],\n"
        "    constant GeoP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_verts) return;\n"
        "    float v = phi[gid] - geo_meta[2];\n"
        "    if (!isfinite(v)) record_err(err_flag, 1u);\n"
        "    phi[gid] = v;\n"
        "}\n";
}

static NSString *mesh_metal_source_part2(void)
{
    return @"static inline void set_pcg_ind(device PcgState *st, uint n_tg_v, bool active) {\n"
        "    if (active) {\n"
        "        st->ind_step[0] = n_tg_v; st->ind_step[1] = 1u; st->ind_step[2] = 1u;\n"
        "        st->ind_red[0] = 1u;      st->ind_red[1] = 1u;  st->ind_red[2] = 1u;\n"
        "    } else {\n"
        "        st->ind_step[0] = 0u; st->ind_step[1] = 0u; st->ind_step[2] = 0u;\n"
        "        st->ind_red[0] = 0u;  st->ind_red[1] = 0u;  st->ind_red[2] = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void set_arap_ind(device ArapState *ast, uint n_tg_v,\n"
        "                                uint n_groups, bool active) {\n"
        "    if (active) {\n"
        "        ast->ind_arap[0] = n_tg_v; ast->ind_arap[1] = 1u; ast->ind_arap[2] = 1u;\n"
        "        ast->ind_arap_red[0] = 1u; ast->ind_arap_red[1] = 1u;\n"
        "        ast->ind_arap_red[2] = 1u;\n"
        "        ast->ind_arap_ng[0] = n_groups; ast->ind_arap_ng[1] = 1u;\n"
        "        ast->ind_arap_ng[2] = 1u;\n"
        "    } else {\n"
        "        ast->ind_arap[0] = 0u; ast->ind_arap[1] = 0u; ast->ind_arap[2] = 0u;\n"
        "        ast->ind_arap_red[0] = 0u; ast->ind_arap_red[1] = 0u;\n"
        "        ast->ind_arap_red[2] = 0u;\n"
        "        ast->ind_arap_ng[0] = 0u; ast->ind_arap_ng[1] = 0u;\n"
        "        ast->ind_arap_ng[2] = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline bool pcg_is_converged(const device PcgState *pst) {\n"
        "    return pst->converged == 1u ||\n"
        "           (pst->converged == 0u && pst->done_mask == 7u);\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Single-CB Indirect-Dispatch 1-Channel & 3-Channel Jacobi PCG\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "kernel void mesh_pcg_setup_invd_f32(\n"
        "    const device float *diag [[buffer(0)]],\n"
        "    const device float *area [[buffer(1)]],\n"
        "    const device uchar *fixed [[buffer(2)]],\n"
        "    const device float *x_io [[buffer(3)]],\n"
        "    const device float *geo_meta [[buffer(4)]],\n"
        "    device float *inv_d [[buffer(5)]],\n"
        "    device float *p_tmp [[buffer(6)]],\n"
        "    device PcgState *st [[buffer(7)]],\n"
        "    constant PcgP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    const float bl = (P.use_dt_from_geo == 1u) ? geo_meta[0] : P.beta_l;\n"
        "    const uint pin =\n"
        "        (P.use_dt_from_geo == 2u) ? as_type<uint>(geo_meta[1]) : P.pin_vertex;\n"
        "    if (gid == 0u) {\n"
        "        st->iters = 0u;\n"
        "        st->converged = 0u;\n"
        "        st->done_mask = 0u;\n"
        "        st->err_code = 0u;\n"
        "        st->resolved_beta_l = bl;\n"
        "        st->resolved_pin = pin;\n"
        "        for (uint c = 0u; c < 3u; c++) {\n"
        "            st->alpha[c] = 0.0f;\n"
        "            st->beta[c] = 0.0f;\n"
        "            st->rz[c] = float2(0.0f);\n"
        "            st->tol2[c] = float2(0.0f);\n"
        "            st->b2[c] = float2(0.0f);\n"
        "            st->r2[c] = float2(0.0f);\n"
        "        }\n"
        "    }\n"
        "    if (gid >= P.n_verts) return;\n"
        "    bool is_fx = (gid == pin) || (P.has_fixed != 0u && fixed[gid] != 0u);\n"
        "    if (is_fx) {\n"
        "        inv_d[gid] = 0.0f;\n"
        "        if (P.channels == 1u) {\n"
        "            p_tmp[gid] = 0.0f;\n"
        "        } else {\n"
        "            store_v3(p_tmp, gid, float3(0.0f));\n"
        "        }\n"
        "    } else {\n"
        "        float d = (P.has_area != 0u && P.alpha_m != 0.0f)\n"
        "                      ? fma(P.alpha_m, area[gid], bl * diag[gid])\n"
        "                      : (bl * diag[gid]);\n"
        "        inv_d[gid] = (d > MESH_AREA_EPS) ? (1.0f / d) : 0.0f;\n"
        "        if (P.channels == 1u) {\n"
        "            p_tmp[gid] = x_io[gid];\n"
        "        } else {\n"
        "            store_v3(p_tmp, gid, load_v3(x_io, gid));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_pcg_init_res_f32(\n"
        "    const device uint *adj_ptr [[buffer(0)]],\n"
        "    const device uint *adj_col [[buffer(1)]],\n"
        "    const device float *edge_w [[buffer(2)]],\n"
        "    const device float *diag [[buffer(3)]],\n"
        "    const device float *area [[buffer(4)]],\n"
        "    const device uchar *fixed [[buffer(5)]],\n"
        "    const device float *rhs [[buffer(6)]],\n"
        "    const device float *inv_d [[buffer(7)]],\n"
        "    const device float *x0_masked [[buffer(8)]],\n"
        "    device float *r_buf [[buffer(9)]],\n"
        "    device float *p_buf [[buffer(10)]],\n"
        "    device float2 *part_b2 [[buffer(11)]],\n"
        "    device float2 *part_r2 [[buffer(12)]],\n"
        "    device float2 *part_rz [[buffer(13)]],\n"
        "    const device PcgState *st [[buffer(14)]],\n"
        "    device atomic_uint *err_flag [[buffer(15)]],\n"
        "    constant PcgP &P [[buffer(16)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint ntg [[threadgroups_per_grid]]) {\n"
        "    const float bl = st->resolved_beta_l;\n"
        "    const uint pin = st->resolved_pin;\n"
        "    const bool use_m = (P.has_area != 0u && P.alpha_m != 0.0f);\n"
        "    float2 lb2_0 = float2(0.0f), lb2_1 = float2(0.0f), lb2_2 = float2(0.0f);\n"
        "    float2 lr2_0 = float2(0.0f), lr2_1 = float2(0.0f), lr2_2 = float2(0.0f);\n"
        "    float2 lrz_0 = float2(0.0f), lrz_1 = float2(0.0f), lrz_2 = float2(0.0f);\n"
        "    const uint stride = ntg * MESH_TG;\n"
        "\n"
        "    for (uint i = gid; i < P.n_verts; i += stride) {\n"
        "        bool is_fx = (i == pin) || (P.has_fixed != 0u && fixed[i] != 0u);\n"
        "        if (is_fx) {\n"
        "            if (P.channels == 1u) {\n"
        "                r_buf[i] = 0.0f; p_buf[i] = 0.0f;\n"
        "            } else {\n"
        "                store_v3(r_buf, i, float3(0.0f));\n"
        "                store_v3(p_buf, i, float3(0.0f));\n"
        "            }\n"
        "            continue;\n"
        "        }\n"
        "        const uint e0 = adj_ptr[i];\n"
        "        const uint e1 = adj_ptr[i + 1u];\n"
        "        const float di = diag[i];\n"
        "        const float ma = use_m ? (P.alpha_m * area[i]) : 0.0f;\n"
        "        const float idi = inv_d[i];\n"
        "\n"
        "        if (P.channels == 1u) {\n"
        "            float xi = x0_masked[i];\n"
        "            float s = 0.0f;\n"
        "            for (uint e = e0; e < e1; e++) {\n"
        "                s = fma(edge_w[e], x0_masked[adj_col[e]], s);\n"
        "            }\n"
        "            float lx = fma(di, xi, -s);\n"
        "            float qi = use_m ? fma(ma, xi, bl * lx) : (bl * lx);\n"
        "            float bi = rhs[i];\n"
        "            float ri = bi - qi;\n"
        "            if (!isfinite(bi) || !isfinite(ri)) record_err(err_flag, 1u);\n"
        "            float zi = idi * ri;\n"
        "            r_buf[i] = ri;\n"
        "            p_buf[i] = zi;\n"
        "            lb2_0 = df_add_f(lb2_0, bi * bi);\n"
        "            lr2_0 = df_add_f(lr2_0, ri * ri);\n"
        "            lrz_0 = df_add_f(lrz_0, ri * zi);\n"
        "        } else {\n"
        "            float3 xi = load_v3(x0_masked, i);\n"
        "            float3 s = float3(0.0f);\n"
        "            for (uint e = e0; e < e1; e++) {\n"
        "                s = fma(float3(edge_w[e]), load_v3(x0_masked, adj_col[e]), s);\n"
        "            }\n"
        "            float3 lx = fma(float3(di), xi, -s);\n"
        "            float3 qi = use_m ? fma(float3(ma), xi, bl * lx) : (bl * lx);\n"
        "            float3 bi = load_v3(rhs, i);\n"
        "            float3 ri = bi - qi;\n"
        "            if (!finite3(bi) || !finite3(ri)) record_err(err_flag, 1u);\n"
        "            float3 zi = idi * ri;\n"
        "            store_v3(r_buf, i, ri);\n"
        "            store_v3(p_buf, i, zi);\n"
        "            lb2_0 = df_add_f(lb2_0, bi.x * bi.x);\n"
        "            lb2_1 = df_add_f(lb2_1, bi.y * bi.y);\n"
        "            lb2_2 = df_add_f(lb2_2, bi.z * bi.z);\n"
        "            lr2_0 = df_add_f(lr2_0, ri.x * ri.x);\n"
        "            lr2_1 = df_add_f(lr2_1, ri.y * ri.y);\n"
        "            lr2_2 = df_add_f(lr2_2, ri.z * ri.z);\n"
        "            lrz_0 = df_add_f(lrz_0, ri.x * zi.x);\n"
        "            lrz_1 = df_add_f(lrz_1, ri.y * zi.y);\n"
        "            lrz_2 = df_add_f(lrz_2, ri.z * zi.z);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    threadgroup float2 sg_buf[MESH_SG_COUNT];\n"
        "    float2 tb0 = df_tg_sum(lb2_0, lid, sgl, sgid, sg_buf);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 tr0 = df_tg_sum(lr2_0, lid, sgl, sgid, sg_buf);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 tz0 = df_tg_sum(lrz_0, lid, sgl, sgid, sg_buf);\n"
        "    if (lid == 0u) {\n"
        "        part_b2[tgid * 3u + 0u] = tb0;\n"
        "        part_r2[tgid * 3u + 0u] = tr0;\n"
        "        part_rz[tgid * 3u + 0u] = tz0;\n"
        "    }\n"
        "    if (P.channels == 3u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tb1 = df_tg_sum(lb2_1, lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tb2 = df_tg_sum(lb2_2, lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tr1 = df_tg_sum(lr2_1, lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tr2 = df_tg_sum(lr2_2, lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tz1 = df_tg_sum(lrz_1, lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tz2 = df_tg_sum(lrz_2, lid, sgl, sgid, sg_buf);\n"
        "        if (lid == 0u) {\n"
        "            part_b2[tgid * 3u + 1u] = tb1; part_b2[tgid * 3u + 2u] = tb2;\n"
        "            part_r2[tgid * 3u + 1u] = tr1; part_r2[tgid * 3u + 2u] = tr2;\n"
        "            part_rz[tgid * 3u + 1u] = tz1; part_rz[tgid * 3u + 2u] = tz2;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_pcg_init_finish_f32(\n"
        "    const device float2 *part_b2 [[buffer(0)]],\n"
        "    const device float2 *part_r2 [[buffer(1)]],\n"
        "    const device float2 *part_rz [[buffer(2)]],\n"
        "    device PcgState *st [[buffer(3)]],\n"
        "    device atomic_uint *err_flag [[buffer(4)]],\n"
        "    constant PcgP &P [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 lb[3] = {float2(0.0f), float2(0.0f), float2(0.0f)};\n"
        "    float2 lr[3] = {float2(0.0f), float2(0.0f), float2(0.0f)};\n"
        "    float2 lz[3] = {float2(0.0f), float2(0.0f), float2(0.0f)};\n"
        "    for (uint i = lid; i < P.n_groups; i += MESH_TG) {\n"
        "        lb[0] = df_add(lb[0], part_b2[i * 3u + 0u]);\n"
        "        lr[0] = df_add(lr[0], part_r2[i * 3u + 0u]);\n"
        "        lz[0] = df_add(lz[0], part_rz[i * 3u + 0u]);\n"
        "        if (P.channels == 3u) {\n"
        "            lb[1] = df_add(lb[1], part_b2[i * 3u + 1u]);\n"
        "            lb[2] = df_add(lb[2], part_b2[i * 3u + 2u]);\n"
        "            lr[1] = df_add(lr[1], part_r2[i * 3u + 1u]);\n"
        "            lr[2] = df_add(lr[2], part_r2[i * 3u + 2u]);\n"
        "            lz[1] = df_add(lz[1], part_rz[i * 3u + 1u]);\n"
        "            lz[2] = df_add(lz[2], part_rz[i * 3u + 2u]);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg_buf[MESH_SG_COUNT];\n"
        "    float2 tb[3], tr[3], tz[3];\n"
        "    for (uint c = 0u; c < P.channels; c++) {\n"
        "        tb[c] = df_tg_sum(lb[c], lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tr[c] = df_tg_sum(lr[c], lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tz[c] = df_tg_sum(lz[c], lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        uint gerr = atomic_load_explicit(err_flag, memory_order_relaxed);\n"
        "        if (gerr != 0u) {\n"
        "            st->err_code = gerr;\n"
        "            st->converged = 2u;\n"
        "            set_pcg_ind(st, P.n_tg_v, false);\n"
        "            return;\n"
        "        }\n"
        "        uint dmask = 0u;\n"
        "        bool bad = false;\n"
        "        for (uint c = 0u; c < P.channels; c++) {\n"
        "            float bv = tb[c].x + tb[c].y;\n"
        "            float rv = tr[c].x + tr[c].y;\n"
        "            float zv = tz[c].x + tz[c].y;\n"
        "            if (!isfinite(bv) || !isfinite(rv) || !isfinite(zv)) {\n"
        "                bad = true;\n"
        "            }\n"
        "            float t2 = P.rtol2 * ((bv > 0.0f) ? bv : 1.0f);\n"
        "            st->b2[c] = tb[c];\n"
        "            st->r2[c] = tr[c];\n"
        "            st->rz[c] = tz[c];\n"
        "            st->tol2[c] = float2(t2, 0.0f);\n"
        "            if (rv <= t2) dmask |= (1u << c);\n"
        "        }\n"
        "        if (P.channels == 1u) dmask |= 6u;\n"
        "        st->done_mask = dmask;\n"
        "        if (bad) {\n"
        "            record_err(err_flag, 1u);\n"
        "            st->err_code = 1u;\n"
        "            st->converged = 2u;\n"
        "            set_pcg_ind(st, P.n_tg_v, false);\n"
        "        } else if (P.fixed_iters == 0u && dmask == 7u) {\n"
        "            st->converged = 1u;\n"
        "            set_pcg_ind(st, P.n_tg_v, false);\n"
        "        } else {\n"
        "            st->converged = 0u;\n"
        "            set_pcg_ind(st, P.n_tg_v, true);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_pcg_spmv_pq_f32(\n"
        "    const device uint *adj_ptr [[buffer(0)]],\n"
        "    const device uint *adj_col [[buffer(1)]],\n"
        "    const device float *edge_w [[buffer(2)]],\n"
        "    const device float *diag [[buffer(3)]],\n"
        "    const device float *area [[buffer(4)]],\n"
        "    const device uchar *fixed [[buffer(5)]],\n"
        "    const device float *p_buf [[buffer(6)]],\n"
        "    device float *q_buf [[buffer(7)]],\n"
        "    device float2 *part_pq [[buffer(8)]],\n"
        "    const device PcgState *st [[buffer(9)]],\n"
        "    constant PcgP &P [[buffer(10)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint ntg [[threadgroups_per_grid]]) {\n"
        "    if (st->converged != 0u) return;\n"
        "    const float bl = st->resolved_beta_l;\n"
        "    const uint pin = st->resolved_pin;\n"
        "    const bool use_m = (P.has_area != 0u && P.alpha_m != 0.0f);\n"
        "    float2 pq0 = float2(0.0f), pq1 = float2(0.0f), pq2 = float2(0.0f);\n"
        "    const uint stride = ntg * MESH_TG;\n"
        "\n"
        "    for (uint i = gid; i < P.n_verts; i += stride) {\n"
        "        bool is_fx = (i == pin) || (P.has_fixed != 0u && fixed[i] != 0u);\n"
        "        if (is_fx) {\n"
        "            if (P.channels == 1u) {\n"
        "                q_buf[i] = 0.0f;\n"
        "            } else {\n"
        "                store_v3(q_buf, i, float3(0.0f));\n"
        "            }\n"
        "            continue;\n"
        "        }\n"
        "        const uint e0 = adj_ptr[i];\n"
        "        const uint e1 = adj_ptr[i + 1u];\n"
        "        const float di = diag[i];\n"
        "        const float ma = use_m ? (P.alpha_m * area[i]) : 0.0f;\n"
        "        if (P.channels == 1u) {\n"
        "            float pi = p_buf[i];\n"
        "            float s = 0.0f;\n"
        "            for (uint e = e0; e < e1; e++) {\n"
        "                s = fma(edge_w[e], p_buf[adj_col[e]], s);\n"
        "            }\n"
        "            float lx = fma(di, pi, -s);\n"
        "            float qi = use_m ? fma(ma, pi, bl * lx) : (bl * lx);\n"
        "            q_buf[i] = qi;\n"
        "            pq0 = df_add_f(pq0, pi * qi);\n"
        "        } else {\n"
        "            float3 pi = load_v3(p_buf, i);\n"
        "            float3 s = float3(0.0f);\n"
        "            for (uint e = e0; e < e1; e++) {\n"
        "                s = fma(float3(edge_w[e]), load_v3(p_buf, adj_col[e]), s);\n"
        "            }\n"
        "            float3 lx = fma(float3(di), pi, -s);\n"
        "            float3 qi = use_m ? fma(float3(ma), pi, bl * lx) : (bl * lx);\n"
        "            store_v3(q_buf, i, qi);\n"
        "            pq0 = df_add_f(pq0, pi.x * qi.x);\n"
        "            pq1 = df_add_f(pq1, pi.y * qi.y);\n"
        "            pq2 = df_add_f(pq2, pi.z * qi.z);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    threadgroup float2 sg_buf[MESH_SG_COUNT];\n"
        "    float2 tp0 = df_tg_sum(pq0, lid, sgl, sgid, sg_buf);\n"
        "    if (lid == 0u) part_pq[tgid * 3u + 0u] = tp0;\n"
        "    if (P.channels == 3u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tp1 = df_tg_sum(pq1, lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tp2 = df_tg_sum(pq2, lid, sgl, sgid, sg_buf);\n"
        "        if (lid == 0u) {\n"
        "            part_pq[tgid * 3u + 1u] = tp1;\n"
        "            part_pq[tgid * 3u + 2u] = tp2;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_pcg_alpha_f32(\n"
        "    const device float2 *part_pq [[buffer(0)]],\n"
        "    device PcgState *st [[buffer(1)]],\n"
        "    constant PcgP &P [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->converged != 0u) return;\n"
        "    float2 lp[3] = {float2(0.0f), float2(0.0f), float2(0.0f)};\n"
        "    for (uint i = lid; i < P.n_groups; i += MESH_TG) {\n"
        "        lp[0] = df_add(lp[0], part_pq[i * 3u + 0u]);\n"
        "        if (P.channels == 3u) {\n"
        "            lp[1] = df_add(lp[1], part_pq[i * 3u + 1u]);\n"
        "            lp[2] = df_add(lp[2], part_pq[i * 3u + 2u]);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg_buf[MESH_SG_COUNT];\n"
        "    float2 tp[3];\n"
        "    for (uint c = 0u; c < P.channels; c++) {\n"
        "        tp[c] = df_tg_sum(lp[c], lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        st->iters++;\n"
        "        bool breakdown = false;\n"
        "        uint dmask = st->done_mask;\n"
        "        for (uint c = 0u; c < P.channels; c++) {\n"
        "            if (((dmask >> c) & 1u) != 0u) {\n"
        "                st->alpha[c] = 0.0f;\n"
        "            } else {\n"
        "                float pq = tp[c].x + tp[c].y;\n"
        "                float rz = st->rz[c].x + st->rz[c].y;\n"
        "                float r2 = st->r2[c].x + st->r2[c].y;\n"
        "                float t2 = st->tol2[c].x;\n"
        "                if (!isfinite(pq) || pq <= 0.0f) {\n"
        "                    if (r2 <= t2) {\n"
        "                        dmask |= (1u << c);\n"
        "                        st->alpha[c] = 0.0f;\n"
        "                    } else {\n"
        "                        breakdown = true;\n"
        "                    }\n"
        "                } else {\n"
        "                    float a = rz / pq;\n"
        "                    if (!isfinite(a)) {\n"
        "                        breakdown = true;\n"
        "                    } else {\n"
        "                        st->alpha[c] = a;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        st->done_mask = dmask;\n"
        "        if (breakdown) {\n"
        "            st->converged = 2u;\n"
        "            set_pcg_ind(st, P.n_tg_v, false);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_pcg_upd_xr_f32(\n"
        "    const device float *inv_d [[buffer(0)]],\n"
        "    const device float *p_buf [[buffer(1)]],\n"
        "    const device float *q_buf [[buffer(2)]],\n"
        "    device float *x_buf [[buffer(3)]],\n"
        "    device float *r_buf [[buffer(4)]],\n"
        "    device float2 *part_r2 [[buffer(5)]],\n"
        "    device float2 *part_rz [[buffer(6)]],\n"
        "    const device PcgState *st [[buffer(7)]],\n"
        "    constant PcgP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint ntg [[threadgroups_per_grid]]) {\n"
        "    if (st->converged != 0u) return;\n"
        "    const float a0 = st->alpha[0], a1 = st->alpha[1], a2 = st->alpha[2];\n"
        "    float2 r2_0 = float2(0.0f), r2_1 = float2(0.0f), r2_2 = float2(0.0f);\n"
        "    float2 rz_0 = float2(0.0f), rz_1 = float2(0.0f), rz_2 = float2(0.0f);\n"
        "    const uint stride = ntg * MESH_TG;\n"
        "\n"
        "    for (uint i = gid; i < P.n_verts; i += stride) {\n"
        "        const float idi = inv_d[i];\n"
        "        if (P.channels == 1u) {\n"
        "            x_buf[i] = fma(a0, p_buf[i], x_buf[i]);\n"
        "            float ri = fma(-a0, q_buf[i], r_buf[i]);\n"
        "            r_buf[i] = ri;\n"
        "            float r2 = ri * ri;\n"
        "            r2_0 = df_add_f(r2_0, r2);\n"
        "            rz_0 = df_add_f(rz_0, r2 * idi);\n"
        "        } else {\n"
        "            float3 xi = load_v3(x_buf, i);\n"
        "            float3 pi = load_v3(p_buf, i);\n"
        "            float3 qi = load_v3(q_buf, i);\n"
        "            float3 ri = load_v3(r_buf, i);\n"
        "            float3 av = float3(a0, a1, a2);\n"
        "            xi = fma(av, pi, xi);\n"
        "            ri = fma(-av, qi, ri);\n"
        "            store_v3(x_buf, i, xi);\n"
        "            store_v3(r_buf, i, ri);\n"
        "            float3 r2 = ri * ri;\n"
        "            r2_0 = df_add_f(r2_0, r2.x);\n"
        "            r2_1 = df_add_f(r2_1, r2.y);\n"
        "            r2_2 = df_add_f(r2_2, r2.z);\n"
        "            rz_0 = df_add_f(rz_0, r2.x * idi);\n"
        "            rz_1 = df_add_f(rz_1, r2.y * idi);\n"
        "            rz_2 = df_add_f(rz_2, r2.z * idi);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    threadgroup float2 sg_buf[MESH_SG_COUNT];\n"
        "    float2 tr0 = df_tg_sum(r2_0, lid, sgl, sgid, sg_buf);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 tz0 = df_tg_sum(rz_0, lid, sgl, sgid, sg_buf);\n"
        "    if (lid == 0u) {\n"
        "        part_r2[tgid * 3u + 0u] = tr0;\n"
        "        part_rz[tgid * 3u + 0u] = tz0;\n"
        "    }\n"
        "    if (P.channels == 3u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tr1 = df_tg_sum(r2_1, lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tr2 = df_tg_sum(r2_2, lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tz1 = df_tg_sum(rz_1, lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 tz2 = df_tg_sum(rz_2, lid, sgl, sgid, sg_buf);\n"
        "        if (lid == 0u) {\n"
        "            part_r2[tgid * 3u + 1u] = tr1; part_r2[tgid * 3u + 2u] = tr2;\n"
        "            part_rz[tgid * 3u + 1u] = tz1; part_rz[tgid * 3u + 2u] = tz2;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_pcg_beta_f32(\n"
        "    const device float2 *part_r2 [[buffer(0)]],\n"
        "    const device float2 *part_rz [[buffer(1)]],\n"
        "    device PcgState *st [[buffer(2)]],\n"
        "    constant PcgP &P [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (st->converged != 0u) return;\n"
        "    float2 lr[3] = {float2(0.0f), float2(0.0f), float2(0.0f)};\n"
        "    float2 lz[3] = {float2(0.0f), float2(0.0f), float2(0.0f)};\n"
        "    for (uint i = lid; i < P.n_groups; i += MESH_TG) {\n"
        "        lr[0] = df_add(lr[0], part_r2[i * 3u + 0u]);\n"
        "        lz[0] = df_add(lz[0], part_rz[i * 3u + 0u]);\n"
        "        if (P.channels == 3u) {\n"
        "            lr[1] = df_add(lr[1], part_r2[i * 3u + 1u]);\n"
        "            lr[2] = df_add(lr[2], part_r2[i * 3u + 2u]);\n"
        "            lz[1] = df_add(lz[1], part_rz[i * 3u + 1u]);\n"
        "            lz[2] = df_add(lz[2], part_rz[i * 3u + 2u]);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg_buf[MESH_SG_COUNT];\n"
        "    float2 tr[3], tz[3];\n"
        "    for (uint c = 0u; c < P.channels; c++) {\n"
        "        tr[c] = df_tg_sum(lr[c], lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tz[c] = df_tg_sum(lz[c], lid, sgl, sgid, sg_buf);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        bool breakdown = false;\n"
        "        uint dmask = (P.channels == 1u) ? 6u : 0u;\n"
        "        for (uint c = 0u; c < P.channels; c++) {\n"
        "            float r2 = tr[c].x + tr[c].y;\n"
        "            float rz_new = tz[c].x + tz[c].y;\n"
        "            float rz_old = st->rz[c].x + st->rz[c].y;\n"
        "            float t2 = st->tol2[c].x;\n"
        "            st->r2[c] = tr[c];\n"
        "            if (!isfinite(r2) || !isfinite(rz_new)) {\n"
        "                breakdown = true;\n"
        "            } else if (r2 <= t2) {\n"
        "                dmask |= (1u << c);\n"
        "                st->beta[c] = 0.0f;\n"
        "            } else if (rz_new <= 0.0f || rz_old <= 0.0f) {\n"
        "                breakdown = true;\n"
        "            } else {\n"
        "                float b = rz_new / rz_old;\n"
        "                if (!isfinite(b)) {\n"
        "                    breakdown = true;\n"
        "                } else {\n"
        "                    st->beta[c] = b;\n"
        "                    st->rz[c] = tz[c];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        st->done_mask = dmask;\n"
        "        if (breakdown) {\n"
        "            st->converged = 2u;\n"
        "            set_pcg_ind(st, P.n_tg_v, false);\n"
        "        } else if (P.fixed_iters == 0u && dmask == 7u) {\n"
        "            st->converged = 1u;\n"
        "            set_pcg_ind(st, P.n_tg_v, false);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_pcg_upd_p_f32(\n"
        "    const device float *inv_d [[buffer(0)]],\n"
        "    const device float *r_buf [[buffer(1)]],\n"
        "    device float *p_buf [[buffer(2)]],\n"
        "    const device PcgState *st [[buffer(3)]],\n"
        "    constant PcgP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint ntg [[threadgroups_per_grid]]) {\n"
        "    if (st->converged != 0u) return;\n"
        "    const float b0 = st->beta[0], b1 = st->beta[1], b2 = st->beta[2];\n"
        "    const uint stride = ntg * MESH_TG;\n"
        "    for (uint i = gid; i < P.n_verts; i += stride) {\n"
        "        const float idi = inv_d[i];\n"
        "        if (P.channels == 1u) {\n"
        "            p_buf[i] = fma(b0, p_buf[i], idi * r_buf[i]);\n"
        "        } else {\n"
        "            float3 ri = load_v3(r_buf, i);\n"
        "            float3 pi = load_v3(p_buf, i);\n"
        "            pi = fma(float3(b0, b1, b2), pi, idi * ri);\n"
        "            store_v3(p_buf, i, pi);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Pillar 4: Sorkine-Alexa Local-Global ARAP (Exact 3x3 Polar SVD + RHS + E)\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "static inline void polar_svd_3x3_msl(const thread float S_in[9],\n"
        "                                     thread float R_out[9]) {\n"
        "    float sc = 0.0f;\n"
        "    for (int i = 0; i < 9; i++) sc = max(sc, fabs(S_in[i]));\n"
        "    if (!(sc > 1.0e-30f)) {\n"
        "        R_out[0] = 1.0f; R_out[1] = 0.0f; R_out[2] = 0.0f;\n"
        "        R_out[3] = 0.0f; R_out[4] = 1.0f; R_out[5] = 0.0f;\n"
        "        R_out[6] = 0.0f; R_out[7] = 0.0f; R_out[8] = 1.0f;\n"
        "        return;\n"
        "    }\n"
        "    float inv_s = 1.0f / sc;\n"
        "    float s0 = S_in[0] * inv_s, s1 = S_in[1] * inv_s, s2 = S_in[2] * inv_s;\n"
        "    float s3 = S_in[3] * inv_s, s4 = S_in[4] * inv_s, s5 = S_in[5] * inv_s;\n"
        "    float s6 = S_in[6] * inv_s, s7 = S_in[7] * inv_s, s8 = S_in[8] * inv_s;\n"
        "\n"
        "    float a00 = s0 * s0 + s3 * s3 + s6 * s6;\n"
        "    float a01 = s0 * s1 + s3 * s4 + s6 * s7;\n"
        "    float a02 = s0 * s2 + s3 * s5 + s6 * s8;\n"
        "    float a11 = s1 * s1 + s4 * s4 + s7 * s7;\n"
        "    float a12 = s1 * s2 + s4 * s5 + s7 * s8;\n"
        "    float a22 = s2 * s2 + s5 * s5 + s8 * s8;\n"
        "\n"
        "    float3 v0 = float3(1.0f, 0.0f, 0.0f);\n"
        "    float3 v1 = float3(0.0f, 1.0f, 0.0f);\n"
        "    float3 v2 = float3(0.0f, 0.0f, 1.0f);\n"
        "\n"
        "    for (int sw = 0; sw < 8; sw++) {\n"
        "        if (fabs(a01) > 1.0e-12f) {\n"
        "            float tau = (a11 - a00) / (2.0f * a01);\n"
        "            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))\n"
        "                                    : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "            float c = rsqrt(1.0f + t * t);\n"
        "            float s = t * c;\n"
        "            float na00 = c * c * a00 - 2.0f * s * c * a01 + s * s * a11;\n"
        "            float na11 = s * s * a00 + 2.0f * s * c * a01 + c * c * a11;\n"
        "            float na02 = c * a02 - s * a12;\n"
        "            float na12 = s * a02 + c * a12;\n"
        "            a00 = na00; a11 = na11; a01 = 0.0f; a02 = na02; a12 = na12;\n"
        "            float3 nv0 = c * v0 - s * v1;\n"
        "            float3 nv1 = s * v0 + c * v1;\n"
        "            v0 = nv0; v1 = nv1;\n"
        "        }\n"
        "        if (fabs(a02) > 1.0e-12f) {\n"
        "            float tau = (a22 - a00) / (2.0f * a02);\n"
        "            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))\n"
        "                                    : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "            float c = rsqrt(1.0f + t * t);\n"
        "            float s = t * c;\n"
        "            float na00 = c * c * a00 - 2.0f * s * c * a02 + s * s * a22;\n"
        "            float na22 = s * s * a00 + 2.0f * s * c * a02 + c * c * a22;\n"
        "            float na01 = c * a01 - s * a12;\n"
        "            float na12 = s * a01 + c * a12;\n"
        "            a00 = na00; a22 = na22; a02 = 0.0f; a01 = na01; a12 = na12;\n"
        "            float3 nv0 = c * v0 - s * v2;\n"
        "            float3 nv2 = s * v0 + c * v2;\n"
        "            v0 = nv0; v2 = nv2;\n"
        "        }\n"
        "        if (fabs(a12) > 1.0e-12f) {\n"
        "            float tau = (a22 - a11) / (2.0f * a12);\n"
        "            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))\n"
        "                                    : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "            float c = rsqrt(1.0f + t * t);\n"
        "            float s = t * c;\n"
        "            float na11 = c * c * a11 - 2.0f * s * c * a12 + s * s * a22;\n"
        "            float na22 = s * s * a11 + 2.0f * s * c * a12 + c * c * a22;\n"
        "            float na01 = c * a01 - s * a02;\n"
        "            float na02 = s * a01 + c * a02;\n"
        "            a11 = na11; a22 = na22; a12 = 0.0f; a01 = na01; a02 = na02;\n"
        "            float3 nv1 = c * v1 - s * v2;\n"
        "            float3 nv2 = s * v1 + c * v2;\n"
        "            v1 = nv1; v2 = nv2;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    int swaps = 0;\n"
        "    if (a00 < a11) {\n"
        "        float te = a00; a00 = a11; a11 = te;\n"
        "        float3 tv = v0; v0 = v1; v1 = tv;\n"
        "        swaps++;\n"
        "    }\n"
        "    if (a00 < a22) {\n"
        "        float te = a00; a00 = a22; a22 = te;\n"
        "        float3 tv = v0; v0 = v2; v2 = tv;\n"
        "        swaps++;\n"
        "    }\n"
        "    if (a11 < a22) {\n"
        "        float te = a11; a11 = a22; a22 = te;\n"
        "        float3 tv = v1; v1 = v2; v2 = tv;\n"
        "        swaps++;\n"
        "    }\n"
        "    if ((swaps & 1) != 0) v2 = -v2;\n"
        "    v0 = normalize(v0);\n"
        "    v1 = normalize(v1 - dot(v1, v0) * v0);\n"
        "    v2 = cross(v0, v1);\n"
        "\n"
        "    float3 b0 = float3(s0 * v0.x + s1 * v0.y + s2 * v0.z,\n"
        "                       s3 * v0.x + s4 * v0.y + s5 * v0.z,\n"
        "                       s6 * v0.x + s7 * v0.y + s8 * v0.z);\n"
        "    float3 b1 = float3(s0 * v1.x + s1 * v1.y + s2 * v1.z,\n"
        "                       s3 * v1.x + s4 * v1.y + s5 * v1.z,\n"
        "                       s6 * v1.x + s7 * v1.y + s8 * v1.z);\n"
        "\n"
        "    float n0 = length(b0);\n"
        "    if (!(n0 > 1.0e-12f)) {\n"
        "        R_out[0] = 1.0f; R_out[1] = 0.0f; R_out[2] = 0.0f;\n"
        "        R_out[3] = 0.0f; R_out[4] = 1.0f; R_out[5] = 0.0f;\n"
        "        R_out[6] = 0.0f; R_out[7] = 0.0f; R_out[8] = 1.0f;\n"
        "        return;\n"
        "    }\n"
        "    float3 u0 = b0 / n0;\n"
        "    b1 -= dot(b1, u0) * u0;\n"
        "    float n1 = length(b1);\n"
        "    float3 u1;\n"
        "    if (n1 > 1.0e-12f) {\n"
        "        u1 = b1 / n1;\n"
        "    } else {\n"
        "        float3 ax = fabs(u0);\n"
        "        float3 e = (ax.x <= ax.y && ax.x <= ax.z) ? float3(1.0f, 0.0f, 0.0f)\n"
        "                   : (ax.y <= ax.z ? float3(0.0f, 1.0f, 0.0f)\n"
        "                                   : float3(0.0f, 0.0f, 1.0f));\n"
        "        u1 = normalize(cross(u0, e));\n"
        "    }\n"
        "    float3 u2 = cross(u0, u1);\n"
        "\n"
        "    // R = V * U^T\n"
        "    R_out[0] = v0.x * u0.x + v1.x * u1.x + v2.x * u2.x;\n"
        "    R_out[1] = v0.x * u0.y + v1.x * u1.y + v2.x * u2.y;\n"
        "    R_out[2] = v0.x * u0.z + v1.x * u1.z + v2.x * u2.z;\n"
        "    R_out[3] = v0.y * u0.x + v1.y * u1.x + v2.y * u2.x;\n"
        "    R_out[4] = v0.y * u0.y + v1.y * u1.y + v2.y * u2.y;\n"
        "    R_out[5] = v0.y * u0.z + v1.y * u1.z + v2.y * u2.z;\n"
        "    R_out[6] = v0.z * u0.x + v1.z * u1.x + v2.z * u2.x;\n"
        "    R_out[7] = v0.z * u0.y + v1.z * u1.y + v2.z * u2.y;\n"
        "    R_out[8] = v0.z * u0.z + v1.z * u1.z + v2.z * u2.z;\n"
        "}\n"
        "\n"
        "kernel void mesh_arap_init_f32(\n"
        "    const device float *verts_rest [[buffer(0)]],\n"
        "    const device float *verts_init [[buffer(1)]],\n"
        "    const device uchar *fixed [[buffer(2)]],\n"
        "    const device float *handle_pos [[buffer(3)]],\n"
        "    device float *verts_out [[buffer(4)]],\n"
        "    device atomic_uint *pin_cnt [[buffer(5)]],\n"
        "    device atomic_uint *err_flag [[buffer(6)]],\n"
        "    constant ArapP &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_verts) return;\n"
        "    float3 pr = load_v3(verts_rest, gid);\n"
        "    if (!finite3(pr)) record_err(err_flag, 1u);\n"
        "    if (fixed[gid] != 0u) {\n"
        "        atomic_fetch_add_explicit(pin_cnt, 1u, memory_order_relaxed);\n"
        "        float3 hp = load_v3(handle_pos, gid);\n"
        "        if (!finite3(hp)) record_err(err_flag, 1u);\n"
        "        store_v3(verts_out, gid, hp);\n"
        "    } else {\n"
        "        float3 pi = (P.has_init != 0u) ? load_v3(verts_init, gid) : pr;\n"
        "        if (!finite3(pi)) record_err(err_flag, 1u);\n"
        "        store_v3(verts_out, gid, pi);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_arap_init_state_f32(\n"
        "    const device atomic_uint *pin_cnt [[buffer(0)]],\n"
        "    device atomic_uint *err_flag [[buffer(1)]],\n"
        "    device ArapState *ast [[buffer(2)]],\n"
        "    constant ArapP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    uint pc = atomic_load_explicit(pin_cnt, memory_order_relaxed);\n"
        "    if (pc == 0u) record_err(err_flag, 2u);\n"
        "    uint e = atomic_load_explicit(err_flag, memory_order_relaxed);\n"
        "    ast->outer_iters = 0u;\n"
        "    ast->total_pcg_iters = 0u;\n"
        "    ast->all_pcg_conv = 1u;\n"
        "    ast->err_code = e;\n"
        "    ast->prev_energy = float2(3.4e38f, 0.0f);\n"
        "    ast->curr_energy = float2(0.0f);\n"
        "    ast->last_rel_res = 0.0f;\n"
        "    if (e != 0u) {\n"
        "        ast->arap_converged = 2u;\n"
        "        set_arap_ind(ast, P.n_tg_v, P.n_groups, false);\n"
        "    } else {\n"
        "        ast->arap_converged = 0u;\n"
        "        set_arap_ind(ast, P.n_tg_v, P.n_groups, true);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mesh_arap_local_svd_f32(\n"
        "    const device uint *adj_ptr [[buffer(0)]],\n"
        "    const device uint *adj_col [[buffer(1)]],\n"
        "    const device float *verts_rest [[buffer(2)]],\n"
        "    const device float *verts_cur [[buffer(3)]],\n"
        "    const device float *edge_w [[buffer(4)]],\n"
        "    device float *rot_out [[buffer(5)]],\n"
        "    const device ArapState *ast [[buffer(6)]],\n"
        "    device atomic_uint *err_flag [[buffer(7)]],\n"
        "    constant ArapP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (P.iter_idx == 0xfffffffeu) {\n"
        "        if (ast->arap_converged == 2u) return;\n"
        "    } else if (P.iter_idx != 0xffffffffu && ast->arap_converged != 0u) {\n"
        "        return;\n"
        "    }\n"
        "    if (gid >= P.v_count) return;\n"
        "    const uint i = P.v_start + gid;\n"
        "    const float3 pi = load_v3(verts_rest, i);\n"
        "    const float3 qi = load_v3(verts_cur, i);\n"
        "    if (!finite3(pi) || !finite3(qi)) {\n"
        "        record_err(err_flag, 1u);\n"
        "        return;\n"
        "    }\n"
        "    float S[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
        "    const uint e0 = adj_ptr[i];\n"
        "    const uint e1 = adj_ptr[i + 1u];\n"
        "    for (uint e = e0; e < e1; e++) {\n"
        "        uint nb = adj_col[e];\n"
        "        float w = edge_w[e];\n"
        "        if (!isfinite(w)) {\n"
        "            record_err(err_flag, 1u);\n"
        "            return;\n"
        "        }\n"
        "        float3 d = pi - load_v3(verts_rest, nb);\n"
        "        float3 q = qi - load_v3(verts_cur, nb);\n"
        "        float3 wd = w * d;\n"
        "        S[0] = fma(wd.x, q.x, S[0]); S[1] = fma(wd.x, q.y, S[1]);\n"
        "        S[2] = fma(wd.x, q.z, S[2]);\n"
        "        S[3] = fma(wd.y, q.x, S[3]); S[4] = fma(wd.y, q.y, S[4]);\n"
        "        S[5] = fma(wd.y, q.z, S[5]);\n"
        "        S[6] = fma(wd.z, q.x, S[6]); S[7] = fma(wd.z, q.y, S[7]);\n"
        "        S[8] = fma(wd.z, q.z, S[8]);\n"
        "    }\n"
        "    float R[9];\n"
        "    polar_svd_3x3_msl(S, R);\n"
        "    ulong ro = ulong(i) * 9ul;\n"
        "    for (int k = 0; k < 9; k++) rot_out[ro + ulong(k)] = R[k];\n"
        "}\n"
        "\n"
        "kernel void mesh_arap_build_rhs_f32(\n"
        "    const device uint *adj_ptr [[buffer(0)]],\n"
        "    const device uint *adj_col [[buffer(1)]],\n"
        "    const device float *verts_rest [[buffer(2)]],\n"
        "    const device float *edge_w [[buffer(3)]],\n"
        "    const device float *rot [[buffer(4)]],\n"
        "    const device uchar *fixed [[buffer(5)]],\n"
        "    const device float *handle_pos [[buffer(6)]],\n"
        "    device float *rhs_out [[buffer(7)]],\n"
        "    const device ArapState *ast [[buffer(8)]],\n"
        "    constant ArapP &P [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (P.iter_idx != 0xffffffffu && ast->arap_converged != 0u) return;\n"
        "    if (gid >= P.v_count) return;\n"
        "    const uint i = P.v_start + gid;\n"
        "    if (fixed[i] != 0u) {\n"
        "        store_v3(rhs_out, i, float3(0.0f));\n"
        "        return;\n"
        "    }\n"
        "    const float3 pi = load_v3(verts_rest, i);\n"
        "    const ulong ri_off = ulong(i) * 9ul;\n"
        "    float Ri[9];\n"
        "    for (int k = 0; k < 9; k++) Ri[k] = rot[ri_off + ulong(k)];\n"
        "    float3 b = float3(0.0f);\n"
        "    const uint e0 = adj_ptr[i];\n"
        "    const uint e1 = adj_ptr[i + 1u];\n"
        "    for (uint e = e0; e < e1; e++) {\n"
        "        uint nb = adj_col[e];\n"
        "        float w = edge_w[e];\n"
        "        float hw = 0.5f * w;\n"
        "        float3 d = pi - load_v3(verts_rest, nb);\n"
        "        ulong rj_off = ulong(nb) * 9ul;\n"
        "        float3 r = float3(\n"
        "            (Ri[0] + rot[rj_off + 0ul]) * d.x + (Ri[1] + rot[rj_off + 1ul]) * d.y +\n"
        "                (Ri[2] + rot[rj_off + 2ul]) * d.z,\n"
        "            (Ri[3] + rot[rj_off + 3ul]) * d.x + (Ri[4] + rot[rj_off + 4ul]) * d.y +\n"
        "                (Ri[5] + rot[rj_off + 5ul]) * d.z,\n"
        "            (Ri[6] + rot[rj_off + 6ul]) * d.x + (Ri[7] + rot[rj_off + 7ul]) * d.y +\n"
        "                (Ri[8] + rot[rj_off + 8ul]) * d.z);\n"
        "        b = fma(float3(hw), r, b);\n"
        "        if (fixed[nb] != 0u) {\n"
        "            b = fma(float3(w), load_v3(handle_pos, nb), b);\n"
        "        }\n"
        "    }\n"
        "    store_v3(rhs_out, i, b);\n"
        "}\n"
        "\n"
        "kernel void mesh_arap_energy_part_f32(\n"
        "    const device uint *adj_ptr [[buffer(0)]],\n"
        "    const device uint *adj_col [[buffer(1)]],\n"
        "    const device float *verts_rest [[buffer(2)]],\n"
        "    const device float *verts_cur [[buffer(3)]],\n"
        "    const device float *edge_w [[buffer(4)]],\n"
        "    const device float *rot [[buffer(5)]],\n"
        "    device float2 *part_en [[buffer(6)]],\n"
        "    const device ArapState *ast [[buffer(7)]],\n"
        "    constant ArapP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint ntg [[threadgroups_per_grid]]) {\n"
        "    if (P.iter_idx == 0xfffffffeu) {\n"
        "        if (ast->arap_converged == 2u) return;\n"
        "    } else if (P.iter_idx != 0xffffffffu && ast->arap_converged != 0u) {\n"
        "        return;\n"
        "    }\n"
        "    float2 loc = float2(0.0f);\n"
        "    const uint stride = ntg * MESH_TG;\n"
        "    for (uint i = gid; i < P.n_verts; i += stride) {\n"
        "        float3 pi = load_v3(verts_rest, i);\n"
        "        float3 qi = load_v3(verts_cur, i);\n"
        "        ulong ro = ulong(i) * 9ul;\n"
        "        float r0 = rot[ro+0ul], r1 = rot[ro+1ul], r2 = rot[ro+2ul];\n"
        "        float r3 = rot[ro+3ul], r4 = rot[ro+4ul], r5 = rot[ro+5ul];\n"
        "        float r6 = rot[ro+6ul], r7 = rot[ro+7ul], r8 = rot[ro+8ul];\n"
        "        uint e0 = adj_ptr[i];\n"
        "        uint e1 = adj_ptr[i + 1u];\n"
        "        for (uint e = e0; e < e1; e++) {\n"
        "            uint nb = adj_col[e];\n"
        "            float w = edge_w[e];\n"
        "            float3 d = pi - load_v3(verts_rest, nb);\n"
        "            float3 q = qi - load_v3(verts_cur, nb);\n"
        "            float3 rd = float3(r0 * d.x + r1 * d.y + r2 * d.z,\n"
        "                               r3 * d.x + r4 * d.y + r5 * d.z,\n"
        "                               r6 * d.x + r7 * d.y + r8 * d.z);\n"
        "            float3 diff = q - rd;\n"
        "            loc = df_add_f(loc, 0.5f * w * dot(diff, diff));\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg_buf[MESH_SG_COUNT];\n"
        "    float2 tot = df_tg_sum(loc, lid, sgl, sgid, sg_buf);\n"
        "    if (lid == 0u) part_en[tgid] = tot;\n"
        "}\n"
        "\n"
        "kernel void mesh_arap_outer_check_f32(\n"
        "    const device float2 *part_en [[buffer(0)]],\n"
        "    const device PcgState *pst [[buffer(1)]],\n"
        "    device ArapState *ast [[buffer(2)]],\n"
        "    const device atomic_uint *err_flag [[buffer(3)]],\n"
        "    constant ArapP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (ast->arap_converged != 0u) return;\n"
        "    float2 loc = float2(0.0f);\n"
        "    if (P.energy_rtol > 0.0f || P.has_init != 0u) {\n"
        "        for (uint i = lid; i < P.n_groups; i += MESH_TG) {\n"
        "            loc = df_add(loc, part_en[i]);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg_buf[MESH_SG_COUNT];\n"
        "    float2 tot = df_tg_sum(loc, lid, sgl, sgid, sg_buf);\n"
        "    if (lid == 0u) {\n"
        "        ast->outer_iters++;\n"
        "        ast->total_pcg_iters += pst->iters;\n"
        "        if (!pcg_is_converged(pst)) ast->all_pcg_conv = 0u;\n"
        "        float b2 = (pst->b2[0].x + pst->b2[0].y) +\n"
        "                   (pst->b2[1].x + pst->b2[1].y) +\n"
        "                   (pst->b2[2].x + pst->b2[2].y);\n"
        "        float r2 = (pst->r2[0].x + pst->r2[0].y) +\n"
        "                   (pst->r2[1].x + pst->r2[1].y) +\n"
        "                   (pst->r2[2].x + pst->r2[2].y);\n"
        "        ast->last_rel_res = (b2 > 0.0f) ? sqrt(max(r2 / b2, 0.0f))\n"
        "                                        : sqrt(max(r2, 0.0f));\n"
        "        uint gerr = atomic_load_explicit(err_flag, memory_order_relaxed);\n"
        "        if (gerr != 0u || pst->err_code != 0u) {\n"
        "            ast->err_code = (gerr != 0u) ? gerr : pst->err_code;\n"
        "            ast->arap_converged = 2u;\n"
        "            set_arap_ind(ast, P.n_tg_v, P.n_groups, false);\n"
        "            return;\n"
        "        }\n"
        "        ast->curr_energy = tot;\n"
        "        if (P.energy_rtol > 0.0f) {\n"
        "            float ce = tot.x + tot.y;\n"
        "            float pe = ast->prev_energy.x + ast->prev_energy.y;\n"
        "            if (!isfinite(ce)) {\n"
        "                ast->err_code = 1u;\n"
        "                ast->arap_converged = 2u;\n"
        "                set_arap_ind(ast, P.n_tg_v, P.n_groups, false);\n"
        "            } else if (ce <= 1.0e-30f ||\n"
        "                       (P.iter_idx > 0u &&\n"
        "                        (pe - ce) <= P.energy_rtol * max(pe, 1.0e-30f))) {\n"
        "                ast->arap_converged = 1u;\n"
        "                ast->all_pcg_conv = 1u;\n"
        "                set_arap_ind(ast, P.n_tg_v, P.n_groups, false);\n"
        "            } else {\n"
        "                ast->prev_energy = tot;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Guards PCG setup when ARAP outer loop has already exited early.\n"
        "kernel void mesh_arap_guard_pcg_f32(\n"
        "    const device ArapState *ast [[buffer(0)]],\n"
        "    device PcgState *pst [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid == 0u && ast->arap_converged != 0u) {\n"
        "        pst->converged = 1u;\n"
        "        pst->ind_step[0] = 0u; pst->ind_step[1] = 0u; pst->ind_step[2] = 0u;\n"
        "        pst->ind_red[0] = 0u;  pst->ind_red[1] = 0u;  pst->ind_red[2] = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Accumulates multi-step implicit PCG stats into geo_meta[4..6].\n"
        "kernel void mesh_smooth_accum_stat_f32(\n"
        "    const device PcgState *pst [[buffer(0)]],\n"
        "    device float *geo_meta [[buffer(1)]],\n"
        "    constant uint &step_idx [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    uint cv = pcg_is_converged(pst) ? 1u : 0u;\n"
        "    if (step_idx == 0u) {\n"
        "        geo_meta[4] = as_type<float>(pst->iters);\n"
        "        geo_meta[5] = as_type<float>(cv);\n"
        "        geo_meta[6] = as_type<float>(pst->err_code);\n"
        "    } else {\n"
        "        uint prev_it = as_type<uint>(geo_meta[4]);\n"
        "        uint prev_cv = as_type<uint>(geo_meta[5]);\n"
        "        uint prev_er = as_type<uint>(geo_meta[6]);\n"
        "        geo_meta[4] = as_type<float>(prev_it + pst->iters);\n"
        "        geo_meta[5] = as_type<float>((prev_cv != 0u && cv != 0u) ? 1u : 0u);\n"
        "        uint ne = (prev_er == 1u || pst->err_code == 1u)\n"
        "                      ? 1u\n"
        "                      : (prev_er != 0u ? prev_er : pst->err_code);\n"
        "        geo_meta[6] = as_type<float>(ne);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Records heat PCG iters/converged into geo_meta[4..5] before Poisson PCG reuses PcgState.\n"
        "kernel void mesh_geo_save_heat_stat_f32(\n"
        "    const device PcgState *pst [[buffer(0)]],\n"
        "    device float *geo_meta [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid == 0u) {\n"
        "        geo_meta[4] = as_type<float>(pst->iters);\n"
        "        geo_meta[5] = as_type<float>(pcg_is_converged(pst) ? 1u : 0u);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Unified unconditional finalize kernel: writes exact 16-byte summary_out[0..3]\n"
        "// (when write_summary != 0) AND exact uint32 SyncStat (when write_sync != 0).\n"
        "kernel void mesh_finalize_f32(\n"
        "    const device atomic_uint *err_flag [[buffer(0)]],\n"
        "    const device float2 *part_a [[buffer(1)]],\n"
        "    const device float2 *part_b [[buffer(2)]],\n"
        "    const device PcgState *pst [[buffer(3)]],\n"
        "    const device ArapState *ast [[buffer(4)]],\n"
        "    const device float *geo_meta [[buffer(5)]],\n"
        "    device float *summary_out [[buffer(6)]],\n"
        "    device SyncStat *sync_out [[buffer(7)]],\n"
        "    constant FinP &P [[buffer(8)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    float2 la = float2(0.0f), lb = float2(0.0f);\n"
        "    if (P.mode == 0u || P.mode == 5u || P.mode == 6u) {\n"
        "        for (uint i = lid; i < P.n_groups; i += MESH_TG) {\n"
        "            la = df_add(la, part_a[i]);\n"
        "            if (P.mode == 0u) lb = df_add(lb, part_b[i]);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 sg_buf[MESH_SG_COUNT];\n"
        "    float2 ta = df_tg_sum(la, lid, sgl, sgid, sg_buf);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 tb = df_tg_sum(lb, lid, sgl, sgid, sg_buf);\n"
        "    if (lid != 0u) return;\n"
        "\n"
        "    uint gerr = atomic_load_explicit(err_flag, memory_order_relaxed);\n"
        "    uint iters = 0u;\n"
        "    uint aux_iters = 0u;\n"
        "    uint conv = 1u;\n"
        "    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;\n"
        "\n"
        "    if (P.mode == 0u) { // DDG (cotan / curvature)\n"
        "        m0 = ta.x + ta.y; // total area\n"
        "        m1 = tb.x + tb.y; // euler integral\n"
        "        conv = (gerr == 0u) ? 1u : 0u;\n"
        "    } else if (P.mode == 1u) { // SpMV\n"
        "        conv = (gerr == 0u) ? 1u : 0u;\n"
        "    } else if (P.mode == 2u) { // Taubin\n"
        "        iters = P.extra0;\n"
        "        conv = (gerr == 0u) ? 1u : 0u;\n"
        "        m0 = float(iters);\n"
        "    } else if (P.mode == 3u) { // Implicit PCG\n"
        "        if (P.extra0 != 0u) {\n"
        "            uint acc_er = as_type<uint>(geo_meta[6]);\n"
        "            if (gerr == 0u && acc_er != 0u) gerr = acc_er;\n"
        "            iters = as_type<uint>(geo_meta[4]);\n"
        "            conv = (as_type<uint>(geo_meta[5]) != 0u && gerr == 0u) ? 1u : 0u;\n"
        "        } else {\n"
        "            iters = pst->iters;\n"
        "            if (gerr == 0u && pst->err_code != 0u) gerr = pst->err_code;\n"
        "            conv = (pcg_is_converged(pst) && gerr == 0u) ? 1u : 0u;\n"
        "        }\n"
        "        float b2 = (pst->b2[0].x + pst->b2[0].y) +\n"
        "                   (pst->b2[1].x + pst->b2[1].y) +\n"
        "                   (pst->b2[2].x + pst->b2[2].y);\n"
        "        float r2 = (pst->r2[0].x + pst->r2[0].y) +\n"
        "                   (pst->r2[1].x + pst->r2[1].y) +\n"
        "                   (pst->r2[2].x + pst->r2[2].y);\n"
        "        m0 = float(iters);\n"
        "        m1 = (b2 > 0.0f) ? sqrt(max(r2 / b2, 0.0f)) : sqrt(max(r2, 0.0f));\n"
        "    } else if (P.mode == 4u) { // Geodesics-in-Heat\n"
        "        uint h_it = as_type<uint>(geo_meta[4]);\n"
        "        uint h_cv = as_type<uint>(geo_meta[5]);\n"
        "        iters = pst->iters;\n"
        "        aux_iters = h_it;\n"
        "        if (gerr == 0u && pst->err_code != 0u) gerr = pst->err_code;\n"
        "        conv = (h_cv == 1u && pcg_is_converged(pst) && gerr == 0u) ? 1u : 0u;\n"
        "        float b2 = pst->b2[0].x + pst->b2[0].y;\n"
        "        float r2 = pst->r2[0].x + pst->r2[0].y;\n"
        "        m0 = float(iters);\n"
        "        m1 = (b2 > 0.0f) ? sqrt(max(r2 / b2, 0.0f)) : sqrt(max(r2, 0.0f));\n"
        "        m2 = geo_meta[0]; // heat_dt\n"
        "    } else if (P.mode == 5u) { // ARAP\n"
        "        iters = ast->outer_iters;\n"
        "        aux_iters = ast->total_pcg_iters;\n"
        "        if (gerr == 0u && ast->err_code != 0u) gerr = ast->err_code;\n"
        "        conv = (gerr == 0u && ast->arap_converged != 2u &&\n"
        "                (ast->arap_converged == 1u || ast->all_pcg_conv != 0u))\n"
        "                   ? 1u\n"
        "                   : 0u;\n"
        "        m0 = (P.extra0 != 0u) ? (ta.x + ta.y)\n"
        "                              : (ast->curr_energy.x + ast->curr_energy.y);\n"
        "        m1 = ast->last_rel_res;\n"
        "    } else if (P.mode == 6u) { // ARAP hetero step: PCG stats + energy from part_a\n"
        "        iters = pst->iters;\n"
        "        if (gerr == 0u && pst->err_code != 0u) gerr = pst->err_code;\n"
        "        conv = (pcg_is_converged(pst) && gerr == 0u) ? 1u : 0u;\n"
        "        float b2 = (pst->b2[0].x + pst->b2[0].y) +\n"
        "                   (pst->b2[1].x + pst->b2[1].y) +\n"
        "                   (pst->b2[2].x + pst->b2[2].y);\n"
        "        float r2 = (pst->r2[0].x + pst->r2[0].y) +\n"
        "                   (pst->r2[1].x + pst->r2[1].y) +\n"
        "                   (pst->r2[2].x + pst->r2[2].y);\n"
        "        m0 = ta.x + ta.y;\n"
        "        m1 = (b2 > 0.0f) ? sqrt(max(r2 / b2, 0.0f)) : sqrt(max(r2, 0.0f));\n"
        "    }\n"
        "\n"
        "    if (P.write_summary != 0u) {\n"
        "        summary_out[0] = m0;\n"
        "        summary_out[1] = m1;\n"
        "        summary_out[2] = float(conv);\n"
        "        summary_out[3] = float(gerr);\n"
        "    }\n"
        "    if (P.write_sync != 0u) {\n"
        "        sync_out->iters = iters;\n"
        "        sync_out->aux_iters = aux_iters;\n"
        "        sync_out->converged = conv;\n"
        "        sync_out->err_code = gerr;\n"
        "        sync_out->metric0 = m0;\n"
        "        sync_out->metric1 = m1;\n"
        "        sync_out->metric2 = m2;\n"
        "        sync_out->metric3 = m3;\n"
        "    }\n"
        "}\n";
}

static NSString *mesh_metal_source(void)
{
    return [NSString stringWithFormat:@"%@%@", mesh_metal_source_part1(),
                                      mesh_metal_source_part2()];
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & ARC Cache Cleanup
// ---------------------------------------------------------------------------

typedef struct mesh_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> zero_f32;
    id<MTLComputePipelineState> ddg_eval;
    id<MTLComputePipelineState> spmv;
    id<MTLComputePipelineState> taubin_init_pin;
    id<MTLComputePipelineState> taubin_step;
    id<MTLComputePipelineState> imp_build_rhs;
    id<MTLComputePipelineState> geo_hmean_part;
    id<MTLComputePipelineState> geo_prep_heat;
    id<MTLComputePipelineState> geo_face_grad;
    id<MTLComputePipelineState> geo_vert_div;
    id<MTLComputePipelineState> geo_min_src;
    id<MTLComputePipelineState> geo_shift;
    id<MTLComputePipelineState> geo_save_heat;
    id<MTLComputePipelineState> pcg_setup_invd;
    id<MTLComputePipelineState> pcg_init_res;
    id<MTLComputePipelineState> pcg_init_finish;
    id<MTLComputePipelineState> pcg_spmv_pq;
    id<MTLComputePipelineState> pcg_alpha;
    id<MTLComputePipelineState> pcg_upd_xr;
    id<MTLComputePipelineState> pcg_beta;
    id<MTLComputePipelineState> pcg_upd_p;
    id<MTLComputePipelineState> arap_init;
    id<MTLComputePipelineState> arap_init_state;
    id<MTLComputePipelineState> arap_local_svd;
    id<MTLComputePipelineState> arap_build_rhs;
    id<MTLComputePipelineState> arap_energy_part;
    id<MTLComputePipelineState> arap_outer_check;
    id<MTLComputePipelineState> arap_guard_pcg;
    id<MTLComputePipelineState> smooth_accum;
    id<MTLComputePipelineState> finalize;
    struct mesh_gpu_cache *next;
} mesh_gpu_cache;

static pthread_mutex_t g_mesh_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static mesh_gpu_cache *g_mesh_cache_head = NULL;

static void clear_mesh_cache(mesh_gpu_cache *c)
{
    if (c == NULL) return;
    c->dev = nil;
    c->lib = nil;
    c->ro_dummy = nil;
    c->zero_u32 = nil;
    c->zero_f32 = nil;
    c->ddg_eval = nil;
    c->spmv = nil;
    c->taubin_init_pin = nil;
    c->taubin_step = nil;
    c->imp_build_rhs = nil;
    c->geo_hmean_part = nil;
    c->geo_prep_heat = nil;
    c->geo_face_grad = nil;
    c->geo_vert_div = nil;
    c->geo_min_src = nil;
    c->geo_shift = nil;
    c->geo_save_heat = nil;
    c->pcg_setup_invd = nil;
    c->pcg_init_res = nil;
    c->pcg_init_finish = nil;
    c->pcg_spmv_pq = nil;
    c->pcg_alpha = nil;
    c->pcg_upd_xr = nil;
    c->pcg_beta = nil;
    c->pcg_upd_p = nil;
    c->arap_init = nil;
    c->arap_init_state = nil;
    c->arap_local_svd = nil;
    c->arap_build_rhs = nil;
    c->arap_energy_part = nil;
    c->arap_outer_check = nil;
    c->arap_guard_pcg = nil;
    c->smooth_accum = nil;
    c->finalize = nil;
}

static __attribute__((destructor)) void mesh_gpu_cache_teardown(void)
{
    @autoreleasepool {
        pthread_mutex_lock(&g_mesh_cache_lock);
        mesh_gpu_cache *cur = g_mesh_cache_head;
        g_mesh_cache_head = NULL;
        while (cur != NULL) {
            mesh_gpu_cache *nxt = cur->next;
            clear_mesh_cache(cur);
            free(cur);
            cur = nxt;
        }
        pthread_mutex_unlock(&g_mesh_cache_lock);
    }
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msz > 0u && msg[0] == '\0') {
            snprintf(msg, msz, "missing Metal kernel %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msz > 0u && msg[0] == '\0') {
        snprintf(msg, msz, "PSO build failed for %s: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static mesh_gpu_cache *get_mesh_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msz)
{
    pthread_mutex_lock(&g_mesh_cache_lock);
    for (mesh_gpu_cache *c = g_mesh_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_mesh_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:mesh_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_mesh_cache_lock);
        return NULL;
    }
    mesh_gpu_cache *n = (mesh_gpu_cache *)calloc(1u, sizeof(mesh_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating mesh GPU cache");
        pthread_mutex_unlock(&g_mesh_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) memset(n->ro_dummy.contents, 0, 256u);

    n->zero_u32 = make_pso(dev, lib, @"mesh_zero_u32", msg, msz);
    n->zero_f32 = make_pso(dev, lib, @"mesh_zero_f32", msg, msz);
    n->ddg_eval = make_pso(dev, lib, @"mesh_ddg_eval_f32", msg, msz);
    n->spmv = make_pso(dev, lib, @"mesh_spmv_f32", msg, msz);
    n->taubin_init_pin =
        make_pso(dev, lib, @"mesh_taubin_init_pin_f32", msg, msz);
    n->taubin_step = make_pso(dev, lib, @"mesh_taubin_step_f32", msg, msz);
    n->imp_build_rhs = make_pso(dev, lib, @"mesh_imp_build_rhs_f32", msg, msz);
    n->geo_hmean_part =
        make_pso(dev, lib, @"mesh_geo_hmean_part_f32", msg, msz);
    n->geo_prep_heat = make_pso(dev, lib, @"mesh_geo_prep_heat_f32", msg, msz);
    n->geo_face_grad = make_pso(dev, lib, @"mesh_geo_face_grad_f32", msg, msz);
    n->geo_vert_div = make_pso(dev, lib, @"mesh_geo_vert_div_f32", msg, msz);
    n->geo_min_src = make_pso(dev, lib, @"mesh_geo_min_src_f32", msg, msz);
    n->geo_shift = make_pso(dev, lib, @"mesh_geo_shift_f32", msg, msz);
    n->geo_save_heat =
        make_pso(dev, lib, @"mesh_geo_save_heat_stat_f32", msg, msz);
    n->pcg_setup_invd =
        make_pso(dev, lib, @"mesh_pcg_setup_invd_f32", msg, msz);
    n->pcg_init_res = make_pso(dev, lib, @"mesh_pcg_init_res_f32", msg, msz);
    n->pcg_init_finish =
        make_pso(dev, lib, @"mesh_pcg_init_finish_f32", msg, msz);
    n->pcg_spmv_pq = make_pso(dev, lib, @"mesh_pcg_spmv_pq_f32", msg, msz);
    n->pcg_alpha = make_pso(dev, lib, @"mesh_pcg_alpha_f32", msg, msz);
    n->pcg_upd_xr = make_pso(dev, lib, @"mesh_pcg_upd_xr_f32", msg, msz);
    n->pcg_beta = make_pso(dev, lib, @"mesh_pcg_beta_f32", msg, msz);
    n->pcg_upd_p = make_pso(dev, lib, @"mesh_pcg_upd_p_f32", msg, msz);
    n->arap_init = make_pso(dev, lib, @"mesh_arap_init_f32", msg, msz);
    n->arap_init_state =
        make_pso(dev, lib, @"mesh_arap_init_state_f32", msg, msz);
    n->arap_local_svd =
        make_pso(dev, lib, @"mesh_arap_local_svd_f32", msg, msz);
    n->arap_build_rhs =
        make_pso(dev, lib, @"mesh_arap_build_rhs_f32", msg, msz);
    n->arap_energy_part =
        make_pso(dev, lib, @"mesh_arap_energy_part_f32", msg, msz);
    n->arap_outer_check =
        make_pso(dev, lib, @"mesh_arap_outer_check_f32", msg, msz);
    n->arap_guard_pcg =
        make_pso(dev, lib, @"mesh_arap_guard_pcg_f32", msg, msz);
    n->smooth_accum =
        make_pso(dev, lib, @"mesh_smooth_accum_stat_f32", msg, msz);
    n->finalize = make_pso(dev, lib, @"mesh_finalize_f32", msg, msz);

    const int ok =
        (n->ro_dummy != nil && n->zero_u32 != nil && n->zero_f32 != nil &&
         n->ddg_eval != nil && n->spmv != nil && n->taubin_init_pin != nil &&
         n->taubin_step != nil && n->imp_build_rhs != nil &&
         n->geo_hmean_part != nil && n->geo_prep_heat != nil &&
         n->geo_face_grad != nil && n->geo_vert_div != nil &&
         n->geo_min_src != nil && n->geo_shift != nil &&
         n->geo_save_heat != nil && n->pcg_setup_invd != nil &&
         n->pcg_init_res != nil && n->pcg_init_finish != nil &&
         n->pcg_spmv_pq != nil && n->pcg_alpha != nil &&
         n->pcg_upd_xr != nil && n->pcg_beta != nil && n->pcg_upd_p != nil &&
         n->arap_init != nil && n->arap_init_state != nil &&
         n->arap_local_svd != nil && n->arap_build_rhs != nil &&
         n->arap_energy_part != nil && n->arap_outer_check != nil &&
         n->arap_guard_pcg != nil && n->smooth_accum != nil &&
         n->finalize != nil);
    if (!ok) {
        clear_mesh_cache(n);
        free(n);
        pthread_mutex_unlock(&g_mesh_cache_lock);
        return NULL;
    }
    n->next = g_mesh_cache_head;
    g_mesh_cache_head = n;
    pthread_mutex_unlock(&g_mesh_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    MESH_SC_PRIV_ERR = 0,     // uint32 err_flag[4] (err_flag + pin_cnt)
    MESH_SC_PRIV_SINK = 1,    // writable private sink for nil optional outputs
    MESH_SC_PRIV_PCG_ST = 2,  // PcgState (256 B)
    MESH_SC_PRIV_ARAP_ST = 3, // ArapState (256 B)
    MESH_SC_PRIV_META = 4,    // geo_meta[8] floats (64 B)
    MESH_SC_PRIV_PARTA = 5,   // float2[MAX_RED_GROUPS * 3]
    MESH_SC_PRIV_PARTB = 6,   // float2[MAX_RED_GROUPS * 3]
    MESH_SC_PRIV_PARTC = 7,   // float2[MAX_RED_GROUPS * 3]
    MESH_SC_PRIV_EW = 8,      // auto-computed edge_w[nnz_off]
    MESH_SC_PRIV_DG = 9,      // auto-computed diag[nv]
    MESH_SC_PRIV_AR = 10,     // auto-computed area[nv]
    MESH_SC_PRIV_W1 = 11,     // rhs / ping-pong / u
    MESH_SC_PRIV_W2 = 12,     // r / face_grad
    MESH_SC_PRIV_W3 = 13,     // p
    MESH_SC_PRIV_W4 = 14,     // q
    MESH_SC_PRIV_W5 = 15,     // inv_d
    MESH_SC_PRIV_W6 = 16,     // rotations[nv * 9] / multi-step copy
    MESH_SC_PRIV_COUNT = 17
};

enum {
    MESH_SC_SH_STAT = 0,  // [0..15]=summary[4], [16..63]=SyncStat (disjoint!)
    MESH_SC_SH_HET1 = 1,  // hetero shared work1 (e.g. ping-pong / rhs / fg)
    MESH_SC_SH_HET2 = 2,  // hetero shared work2 (e.g. rot / auto weights)
    MESH_SC_SH_HET3 = 3,  // hetero shared work3 (e.g. auto diag)
    MESH_SC_SH_HET4 = 4,  // hetero shared work4 (e.g. auto area)
    MESH_SC_SH_HET5 = 5,  // hetero shared work5 (multi-step implicit copy)
    MESH_SC_SH_COUNT = 6
};

@interface BmMeshScratch : NSObject {
  @public
    id<MTLBuffer> _priv[MESH_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[MESH_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmMeshScratch
- (void)dealloc
{
    for (int i = 0; i < MESH_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < MESH_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmMeshScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmMeshScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmMeshScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmMeshScratch *> *_slots;
}
- (BmMeshScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmMeshScratch *)sc;
@end

@implementation BmMeshScratchPool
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
- (BmMeshScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmMeshScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmMeshScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmMeshScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmMeshScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle, Topology Upload, & Adaptive Hetero Engine
// ---------------------------------------------------------------------------

enum {
    MESH_OP_COTAN = 0,
    MESH_OP_CURV = 1,
    MESH_OP_SPMV = 2,
    MESH_OP_SMOOTH = 3,
    MESH_OP_GEO = 4,
    MESH_OP_ARAP = 5,
    MESH_OP_COUNT = 6
};

typedef struct mesh_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} mesh_hetero_state;

struct bm_gpu_mesh {
    bm_mesh_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    mesh_gpu_cache *cache;
    BmMeshScratch *sync_scratch;
    BmMeshScratchPool *encode_pool;
    float user_split_frac;
    mesh_hetero_state hetero[MESH_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_mesh_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static mesh_gpu_cache *lazy_cache_build(bm_gpu_mesh *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    mesh_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_mesh_build_lock);
    if (c->cache == NULL) {
        mesh_gpu_cache *built = get_mesh_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    mesh_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_mesh_build_lock);
    return out;
}

static mesh_gpu_cache *lazy_cache_get(const bm_gpu_mesh *ctx_in)
{
    return lazy_cache_build((bm_gpu_mesh *)ctx_in, NULL, 0u);
}

struct bm_gpu_mesh_topo {
    id<MTLDevice> dev;
    bm_mesh_topo host;
    id<MTLBuffer> faces_b;
    id<MTLBuffer> adj_ptr_b;
    id<MTLBuffer> adj_col_b;
    id<MTLBuffer> ring_kind_b;
    id<MTLBuffer> is_bnd_b;
    id<MTLBuffer> vf_ptr_b;
    id<MTLBuffer> vf_fc_b;
};

static bm_status wait_event_spin(bm_gpu_mesh *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + MESH_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_mesh *eng,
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

static inline bm_status err_code_to_status(uint32_t code)
{
    if (code == 1u) return BM_ERR_NONFINITE;
    if (code == 2u) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * MESH_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = MESH_HETERO_RATE_WEIGHT * cur +
                (1.0 - MESH_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > MESH_HETERO_OH_CAP_NS) ns = MESH_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_mesh *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    mesh_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < MESH_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_mesh *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    mesh_hetero_state *tr = &eng->hetero[op];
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
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < MESH_HETERO_MIN_FRAC) f = MESH_HETERO_MIN_FRAC;
        if (f > MESH_HETERO_MAX_FRAC) f = MESH_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= MESH_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb, uint64_t wall,
                                      uint64_t gns, uint64_t cpu_ns)
{
    if (cb.GPUStartTime > cb.kernelStartTime && cb.kernelStartTime > 0.0) {
        const double d = (cb.GPUStartTime - cb.kernelStartTime) * 1e9;
        if (d > 0.0 && d < (double)MESH_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    if (wall > cpu_ns + 5000ull && wall > gns) return wall - gns;
    return 20000ull;
}

static void hetero_record(bm_gpu_mesh *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    mesh_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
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

static bm_mesh_mode resolve_mode(bm_gpu_mesh *eng, int any_priv,
                                 uint32_t n_verts)
{
    if (eng->mode == BM_MESH_CPU) return BM_MESH_CPU;
    if (eng->mode == BM_MESH_GPU) return BM_MESH_GPU;
    if (eng->mode == BM_MESH_HETERO) return BM_MESH_HETERO;
    // BM_MESH_AUTO: private buffers ALWAYS run on GPU (including V=3, F=1!).
    if (any_priv) return BM_MESH_GPU;
    if (n_verts < MESH_AUTO_GPU_MIN_VERTS) return BM_MESH_CPU;
    return BM_MESH_GPU;
}

static bm_status check_sync_buffers_priv(bm_mesh_mode mode,
                                         id<MTLBuffer> const *bufs, int count,
                                         int *any_priv_out)
{
    int any_priv = 0;
    for (int i = 0; i < count; i++) {
        if (is_private_buf(bufs[i])) {
            any_priv = 1;
            break;
        }
    }
    if (any_priv_out != NULL) *any_priv_out = any_priv;
    if (any_priv && (mode == BM_MESH_CPU || mode == BM_MESH_HETERO)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static id<MTLBuffer> upload_priv_bytes(id<MTLDevice> dev,
                                       id<MTLCommandQueue> queue,
                                       const void *src, size_t bytes)
{
    const size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> stg = [dev newBufferWithLength:sz
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> dst = [dev newBufferWithLength:sz
                                         options:MTLResourceStorageModePrivate];
    if (stg == nil || dst == nil) return nil;
    memset(stg.contents, 0, sz);
    if (bytes > 0u && src != NULL) memcpy(stg.contents, src, bytes);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (cb == nil) return nil;
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (blit == nil) return nil;
    [blit copyFromBuffer:stg
            sourceOffset:0u
                toBuffer:dst
       destinationOffset:0u
                    size:sz];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return nil;
    return dst;
}

bm_status bm_gpu_mesh_create(void *device, void *queue, bm_mesh_mode mode,
                             bm_gpu_mesh **out, char *message,
                             size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_mesh_create arguments");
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
            set_msg(message, message_size, "failed to create command queue");
            return BM_ERR_METAL;
        }

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmMeshScratch *sc = [[BmMeshScratch alloc] init];
        BmMeshScratchPool *pool = [[BmMeshScratchPool alloc] init];
        if (ev == nil || sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal scratch");
            return BM_ERR_MEMORY;
        }
        bm_gpu_mesh *eng = (bm_gpu_mesh *)calloc(1u, sizeof(bm_gpu_mesh));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory allocating context");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->sync_scratch = sc;
        eng->encode_pool = pool;
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_MESH_CPU && mode != BM_MESH_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_mesh_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_mesh_free(bm_gpu_mesh *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->dev = nil;
        ctx->queue = nil;
        ctx->event = nil;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        free(ctx);
    }
}

bm_status bm_gpu_mesh_set_split(bm_gpu_mesh *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) {
        memset(ctx->hetero, 0, sizeof ctx->hetero);
    }
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

bm_status bm_gpu_mesh_topo_create(bm_gpu_mesh *ctx,
                                  const bm_mesh_topo *host_topo,
                                  bm_gpu_mesh_topo **out)
{
    if (out != NULL) *out = NULL;
    if (ctx == NULL || host_topo == NULL || out == NULL) return BM_ERR_ARG;
    bm_status st = bm_mesh_topo_check(host_topo);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_gpu_mesh_topo *gt =
            (bm_gpu_mesh_topo *)calloc(1u, sizeof(bm_gpu_mesh_topo));
        if (gt == NULL) return BM_ERR_MEMORY;
        gt->dev = ctx->dev;

        // Deep-copy host topology arrays so caller may free host_topo safely.
        const uint32_t nv = host_topo->n_verts;
        const uint32_t nf = host_topo->n_faces;
        const uint32_t nnz = host_topo->nnz_off;
        const size_t annz = nnz > 0u ? (size_t)nnz : 1u;
        gt->host.n_verts = nv;
        gt->host.n_faces = nf;
        gt->host.n_edges = host_topo->n_edges;
        gt->host.nnz_off = nnz;
        gt->host.has_non_manifold = host_topo->has_non_manifold;
        gt->host.faces = (uint32_t *)malloc(3u * (size_t)nf * sizeof(uint32_t));
        gt->host.adj_ptr =
            (uint32_t *)malloc(((size_t)nv + 1u) * sizeof(uint32_t));
        gt->host.adj_col = (uint32_t *)malloc(annz * sizeof(uint32_t));
        gt->host.adj_opp0 = (uint32_t *)malloc(annz * sizeof(uint32_t));
        gt->host.adj_opp1 = (uint32_t *)malloc(annz * sizeof(uint32_t));
        gt->host.vf_ptr =
            (uint32_t *)malloc(((size_t)nv + 1u) * sizeof(uint32_t));
        gt->host.vf_fc = (uint32_t *)malloc(3u * (size_t)nf * sizeof(uint32_t));
        gt->host.ring_kind = (uint8_t *)malloc((size_t)nv);
        gt->host.is_boundary = (uint8_t *)malloc((size_t)nv);
        if (gt->host.faces == NULL || gt->host.adj_ptr == NULL ||
            gt->host.adj_col == NULL || gt->host.adj_opp0 == NULL ||
            gt->host.adj_opp1 == NULL || gt->host.vf_ptr == NULL ||
            gt->host.vf_fc == NULL || gt->host.ring_kind == NULL ||
            gt->host.is_boundary == NULL) {
            bm_gpu_mesh_topo_free(gt);
            return BM_ERR_MEMORY;
        }
        memcpy(gt->host.faces, host_topo->faces,
               3u * (size_t)nf * sizeof(uint32_t));
        memcpy(gt->host.adj_ptr, host_topo->adj_ptr,
               ((size_t)nv + 1u) * sizeof(uint32_t));
        if (nnz > 0u) {
            memcpy(gt->host.adj_col, host_topo->adj_col,
                   (size_t)nnz * sizeof(uint32_t));
            memcpy(gt->host.adj_opp0, host_topo->adj_opp0,
                   (size_t)nnz * sizeof(uint32_t));
            memcpy(gt->host.adj_opp1, host_topo->adj_opp1,
                   (size_t)nnz * sizeof(uint32_t));
        }
        memcpy(gt->host.vf_ptr, host_topo->vf_ptr,
               ((size_t)nv + 1u) * sizeof(uint32_t));
        memcpy(gt->host.vf_fc, host_topo->vf_fc,
               3u * (size_t)nf * sizeof(uint32_t));
        memcpy(gt->host.ring_kind, host_topo->ring_kind, (size_t)nv);
        memcpy(gt->host.is_boundary, host_topo->is_boundary, (size_t)nv);

        // Upload immutable CSR arrays once into private GPU VRAM.
        gt->faces_b = upload_priv_bytes(ctx->dev, ctx->queue, host_topo->faces,
                                        3u * (size_t)nf * sizeof(uint32_t));
        gt->adj_ptr_b =
            upload_priv_bytes(ctx->dev, ctx->queue, host_topo->adj_ptr,
                              ((size_t)nv + 1u) * sizeof(uint32_t));
        gt->adj_col_b =
            upload_priv_bytes(ctx->dev, ctx->queue, host_topo->adj_col,
                              (size_t)nnz * sizeof(uint32_t));
        gt->ring_kind_b = upload_priv_bytes(ctx->dev, ctx->queue,
                                            host_topo->ring_kind, (size_t)nv);
        gt->is_bnd_b = upload_priv_bytes(ctx->dev, ctx->queue,
                                         host_topo->is_boundary, (size_t)nv);
        gt->vf_ptr_b =
            upload_priv_bytes(ctx->dev, ctx->queue, host_topo->vf_ptr,
                              ((size_t)nv + 1u) * sizeof(uint32_t));
        gt->vf_fc_b = upload_priv_bytes(ctx->dev, ctx->queue, host_topo->vf_fc,
                                        3u * (size_t)nf * sizeof(uint32_t));
        if (gt->faces_b == nil || gt->adj_ptr_b == nil ||
            gt->adj_col_b == nil || gt->ring_kind_b == nil ||
            gt->is_bnd_b == nil || gt->vf_ptr_b == nil || gt->vf_fc_b == nil) {
            bm_gpu_mesh_topo_free(gt);
            return BM_ERR_METAL;
        }
        *out = gt;
        return BM_OK;
    }
}

void bm_gpu_mesh_topo_free(bm_gpu_mesh_topo *topo)
{
    if (topo == NULL) return;
    @autoreleasepool {
        bm_mesh_topo_free(&topo->host);
        topo->dev = nil;
        topo->faces_b = nil;
        topo->adj_ptr_b = nil;
        topo->adj_col_b = nil;
        topo->ring_kind_b = nil;
        topo->is_bnd_b = nil;
        topo->vf_ptr_b = nil;
        topo->vf_fc_b = nil;
        free(topo);
    }
}

// ---------------------------------------------------------------------------
// Pipeline Width Checks & Single-CB Compute Encoders
// ---------------------------------------------------------------------------

static bm_status check_ddg_psos(const mesh_gpu_cache *c)
{
    if (!check_tg_fit(c->zero_u32, MESH_TG) ||
        !check_tg_fit(c->ddg_eval, MESH_TG) ||
        !check_tg_fit(c->finalize, MESH_TG)) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static bm_status check_spmv_psos(const mesh_gpu_cache *c)
{
    if (!check_tg_fit(c->zero_u32, MESH_TG) ||
        !check_tg_fit(c->spmv, MESH_TG) ||
        !check_tg_fit(c->finalize, MESH_TG)) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static bm_status check_pcg_psos(const mesh_gpu_cache *c)
{
    if (!check_tg_fit(c->pcg_setup_invd, MESH_TG) ||
        !check_tg_fit(c->pcg_init_res, MESH_TG) ||
        !check_tg_fit(c->pcg_init_finish, MESH_TG) ||
        !check_tg_fit(c->pcg_spmv_pq, MESH_TG) ||
        !check_tg_fit(c->pcg_alpha, MESH_TG) ||
        !check_tg_fit(c->pcg_upd_xr, MESH_TG) ||
        !check_tg_fit(c->pcg_beta, MESH_TG) ||
        !check_tg_fit(c->pcg_upd_p, MESH_TG)) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static bm_status check_smooth_psos(const mesh_gpu_cache *c,
                                   bm_mesh_smooth_method method)
{
    bm_status st = check_ddg_psos(c);
    if (st != BM_OK) return st;
    if (method == BM_MESH_SMOOTH_TAUBIN) {
        if (!check_tg_fit(c->taubin_init_pin, MESH_TG) ||
            !check_tg_fit(c->taubin_step, MESH_TG)) {
            return BM_ERR_UNSUPPORTED;
        }
        return BM_OK;
    }
    if (!check_tg_fit(c->imp_build_rhs, MESH_TG) ||
        !check_tg_fit(c->smooth_accum, 1u)) {
        return BM_ERR_UNSUPPORTED;
    }
    return check_pcg_psos(c);
}

static bm_status check_geo_psos(const mesh_gpu_cache *c)
{
    bm_status st = check_ddg_psos(c);
    if (st != BM_OK) return st;
    st = check_pcg_psos(c);
    if (st != BM_OK) return st;
    if (!check_tg_fit(c->zero_f32, MESH_TG) ||
        !check_tg_fit(c->geo_hmean_part, MESH_TG) ||
        !check_tg_fit(c->geo_prep_heat, MESH_TG) ||
        !check_tg_fit(c->geo_face_grad, MESH_TG) ||
        !check_tg_fit(c->geo_vert_div, MESH_TG) ||
        !check_tg_fit(c->geo_min_src, MESH_TG) ||
        !check_tg_fit(c->geo_shift, MESH_TG) ||
        !check_tg_fit(c->geo_save_heat, MESH_TG)) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static bm_status check_arap_psos(const mesh_gpu_cache *c)
{
    bm_status st = check_ddg_psos(c);
    if (st != BM_OK) return st;
    st = check_pcg_psos(c);
    if (st != BM_OK) return st;
    if (!check_tg_fit(c->arap_init, MESH_TG) ||
        !check_tg_fit(c->arap_init_state, MESH_TG) ||
        !check_tg_fit(c->arap_local_svd, MESH_TG) ||
        !check_tg_fit(c->arap_build_rhs, MESH_TG) ||
        !check_tg_fit(c->arap_energy_part, MESH_TG) ||
        !check_tg_fit(c->arap_outer_check, MESH_TG) ||
        !check_tg_fit(c->arap_guard_pcg, MESH_TG)) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc,
                         const mesh_gpu_cache *c, id<MTLBuffer> buf,
                         uint32_t count)
{
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:buf offset:0u atIndex:0u];
    [enc setBytes:&count length:sizeof count atIndex:1u];
    const uint32_t tg = (count + MESH_TG - 1u) / MESH_TG;
    [enc dispatchThreadgroups:MTLSizeMake(tg > 0u ? tg : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
}

static void enc_zero_f32(id<MTLComputeCommandEncoder> enc,
                         const mesh_gpu_cache *c, id<MTLBuffer> buf,
                         size_t off, uint32_t count)
{
    [enc setComputePipelineState:c->zero_f32];
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBytes:&count length:sizeof count atIndex:1u];
    const uint32_t tg = (count + MESH_TG - 1u) / MESH_TG;
    [enc dispatchThreadgroups:MTLSizeMake(tg > 0u ? tg : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
}

static void enc_ddg_core(
    id<MTLComputeCommandEncoder> enc, const mesh_gpu_cache *c,
    const bm_gpu_mesh_topo *gt, id<MTLBuffer> verts_b, size_t verts_off,
    id<MTLBuffer> ew_b, size_t ew_off, id<MTLBuffer> dg_b, size_t dg_off,
    id<MTLBuffer> ar_b, size_t ar_off, id<MTLBuffer> nm_b, size_t nm_off,
    id<MTLBuffer> mh_b, size_t mh_off, id<MTLBuffer> gk_b, size_t gk_off,
    id<MTLBuffer> lp_b, size_t lp_off, BmMeshScratch *sc, uint32_t v_start,
    uint32_t v_count, float cot_clamp, int bnd_pi, int want_red,
    uint32_t *n_groups_out)
{
    id<MTLBuffer> sink = sc->_priv[MESH_SC_PRIV_SINK];
    uint32_t flags = 0u;
    if (ew_b != nil) flags |= 1u;
    if (dg_b != nil) flags |= 2u;
    if (ar_b != nil) flags |= 4u;
    if (nm_b != nil) flags |= 8u;
    if (mh_b != nil) flags |= 16u;
    if (gk_b != nil) flags |= 32u;
    if (lp_b != nil) flags |= 64u;
    if (bnd_pi) flags |= 128u;
    if (want_red) flags |= 256u;

    gpu_mesh_ddg_p p;
    memset(&p, 0, sizeof p);
    p.v_start = v_start;
    p.v_count = v_count;
    p.n_verts = gt->host.n_verts;
    p.n_faces = gt->host.n_faces;
    p.flags = flags;
    p.cot_clamp = cot_clamp;

    const uint32_t ntg = want_red ? red_groups_for(v_count)
                                  : ((v_count + MESH_TG - 1u) / MESH_TG);
    if (n_groups_out != NULL) *n_groups_out = ntg > 0u ? ntg : 1u;

    [enc setComputePipelineState:c->ddg_eval];
    [enc setBuffer:verts_b offset:verts_off atIndex:0u];
    [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:1u];
    [enc setBuffer:gt->adj_col_b offset:0u atIndex:2u];
    [enc setBuffer:gt->ring_kind_b offset:0u atIndex:3u];
    [enc setBuffer:gt->is_bnd_b offset:0u atIndex:4u];
    [enc setBuffer:gt->vf_ptr_b offset:0u atIndex:5u];
    [enc setBuffer:gt->vf_fc_b offset:0u atIndex:6u];
    [enc setBuffer:gt->faces_b offset:0u atIndex:7u];
    [enc setBuffer:(ew_b != nil ? ew_b : sink) offset:(ew_b != nil ? ew_off : 0u) atIndex:8u];
    [enc setBuffer:(dg_b != nil ? dg_b : sink) offset:(dg_b != nil ? dg_off : 0u) atIndex:9u];
    [enc setBuffer:(ar_b != nil ? ar_b : sink) offset:(ar_b != nil ? ar_off : 0u) atIndex:10u];
    [enc setBuffer:(nm_b != nil ? nm_b : sink) offset:(nm_b != nil ? nm_off : 0u) atIndex:11u];
    [enc setBuffer:(mh_b != nil ? mh_b : sink) offset:(mh_b != nil ? mh_off : 0u) atIndex:12u];
    [enc setBuffer:(gk_b != nil ? gk_b : sink) offset:(gk_b != nil ? gk_off : 0u) atIndex:13u];
    [enc setBuffer:(lp_b != nil ? lp_b : sink) offset:(lp_b != nil ? lp_off : 0u) atIndex:14u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:15u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_PARTA] offset:0u atIndex:16u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_PARTB] offset:0u atIndex:17u];
    [enc setBytes:&p length:sizeof p atIndex:18u];
    [enc dispatchThreadgroups:MTLSizeMake(ntg > 0u ? ntg : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
}

static void enc_ddg_core_sherr(
    id<MTLComputeCommandEncoder> enc, const mesh_gpu_cache *c,
    const bm_gpu_mesh_topo *gt, id<MTLBuffer> verts_b, size_t verts_off,
    id<MTLBuffer> ew_b, size_t ew_off, id<MTLBuffer> dg_b, size_t dg_off,
    id<MTLBuffer> ar_b, size_t ar_off, id<MTLBuffer> nm_b, size_t nm_off,
    id<MTLBuffer> mh_b, size_t mh_off, id<MTLBuffer> gk_b, size_t gk_off,
    id<MTLBuffer> lp_b, size_t lp_off, BmMeshScratch *sc, uint32_t v_start,
    uint32_t v_count, float cot_clamp, int bnd_pi, id<MTLBuffer> err_b,
    size_t err_off)
{
    id<MTLBuffer> sink = sc->_priv[MESH_SC_PRIV_SINK];
    gpu_mesh_ddg_p p;
    memset(&p, 0, sizeof p);
    p.v_start = v_start;
    p.v_count = v_count;
    p.n_verts = gt->host.n_verts;
    p.n_faces = gt->host.n_faces;
    p.flags = (ew_b != nil ? 1u : 0u) | (dg_b != nil ? 2u : 0u) |
              (ar_b != nil ? 4u : 0u) | (nm_b != nil ? 8u : 0u) |
              (mh_b != nil ? 16u : 0u) | (gk_b != nil ? 32u : 0u) |
              (lp_b != nil ? 64u : 0u) | (bnd_pi ? 128u : 0u);
    p.cot_clamp = cot_clamp;
    const uint32_t ntg = (v_count + MESH_TG - 1u) / MESH_TG;

    [enc setComputePipelineState:c->ddg_eval];
    [enc setBuffer:verts_b offset:verts_off atIndex:0u];
    [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:1u];
    [enc setBuffer:gt->adj_col_b offset:0u atIndex:2u];
    [enc setBuffer:gt->ring_kind_b offset:0u atIndex:3u];
    [enc setBuffer:gt->is_bnd_b offset:0u atIndex:4u];
    [enc setBuffer:gt->vf_ptr_b offset:0u atIndex:5u];
    [enc setBuffer:gt->vf_fc_b offset:0u atIndex:6u];
    [enc setBuffer:gt->faces_b offset:0u atIndex:7u];
    [enc setBuffer:(ew_b != nil ? ew_b : sink) offset:(ew_b != nil ? ew_off : 0u) atIndex:8u];
    [enc setBuffer:(dg_b != nil ? dg_b : sink) offset:(dg_b != nil ? dg_off : 0u) atIndex:9u];
    [enc setBuffer:(ar_b != nil ? ar_b : sink) offset:(ar_b != nil ? ar_off : 0u) atIndex:10u];
    [enc setBuffer:(nm_b != nil ? nm_b : sink) offset:(nm_b != nil ? nm_off : 0u) atIndex:11u];
    [enc setBuffer:(mh_b != nil ? mh_b : sink) offset:(mh_b != nil ? mh_off : 0u) atIndex:12u];
    [enc setBuffer:(gk_b != nil ? gk_b : sink) offset:(gk_b != nil ? gk_off : 0u) atIndex:13u];
    [enc setBuffer:(lp_b != nil ? lp_b : sink) offset:(lp_b != nil ? lp_off : 0u) atIndex:14u];
    [enc setBuffer:err_b offset:err_off atIndex:15u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_PARTA] offset:0u atIndex:16u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_PARTB] offset:0u atIndex:17u];
    [enc setBytes:&p length:sizeof p atIndex:18u];
    [enc dispatchThreadgroups:MTLSizeMake(ntg > 0u ? ntg : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
}

static void enc_spmv_core_ex(id<MTLComputeCommandEncoder> enc,
                             const mesh_gpu_cache *c,
                             const bm_gpu_mesh_topo *gt, id<MTLBuffer> ew_b,
                             size_t ew_off, id<MTLBuffer> dg_b, size_t dg_off,
                             id<MTLBuffer> ar_b, size_t ar_off,
                             id<MTLBuffer> x_b, size_t x_off, id<MTLBuffer> y_b,
                             size_t y_off, id<MTLBuffer> err_b, size_t err_off,
                             uint32_t v_start, uint32_t v_count,
                             uint32_t channels, float alpha, float beta)
{
    gpu_mesh_spmv_p p;
    memset(&p, 0, sizeof p);
    p.v_start = v_start;
    p.v_count = v_count;
    p.n_verts = gt->host.n_verts;
    p.channels = channels;
    p.alpha = alpha;
    p.beta = beta;
    p.has_area = (ar_b != nil && alpha != 0.0f) ? 1u : 0u;

    [enc setComputePipelineState:c->spmv];
    [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:0u];
    [enc setBuffer:gt->adj_col_b offset:0u atIndex:1u];
    [enc setBuffer:ew_b offset:ew_off atIndex:2u];
    [enc setBuffer:dg_b offset:dg_off atIndex:3u];
    [enc setBuffer:(ar_b != nil ? ar_b : c->ro_dummy)
            offset:(ar_b != nil ? ar_off : 0u)
           atIndex:4u];
    [enc setBuffer:x_b offset:x_off atIndex:5u];
    [enc setBuffer:y_b offset:y_off atIndex:6u];
    [enc setBuffer:err_b offset:err_off atIndex:7u];
    [enc setBytes:&p length:sizeof p atIndex:8u];
    const uint32_t ntg = (v_count + MESH_TG - 1u) / MESH_TG;
    [enc dispatchThreadgroups:MTLSizeMake(ntg > 0u ? ntg : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
}

static void enc_spmv_core(id<MTLComputeCommandEncoder> enc,
                          const mesh_gpu_cache *c, const bm_gpu_mesh_topo *gt,
                          id<MTLBuffer> ew_b, size_t ew_off, id<MTLBuffer> dg_b,
                          size_t dg_off, id<MTLBuffer> ar_b, size_t ar_off,
                          id<MTLBuffer> x_b, size_t x_off, id<MTLBuffer> y_b,
                          size_t y_off, BmMeshScratch *sc, uint32_t v_start,
                          uint32_t v_count, uint32_t channels, float alpha,
                          float beta)
{
    enc_spmv_core_ex(enc, c, gt, ew_b, ew_off, dg_b, dg_off, ar_b, ar_off, x_b,
                     x_off, y_b, y_off, sc->_priv[MESH_SC_PRIV_ERR], 0u,
                     v_start, v_count, channels, alpha, beta);
}

static void enc_taubin_step(id<MTLComputeCommandEncoder> enc,
                            const mesh_gpu_cache *c, const bm_gpu_mesh_topo *gt,
                            id<MTLBuffer> ew_b, size_t ew_off,
                            id<MTLBuffer> dg_b, size_t dg_off,
                            id<MTLBuffer> fx_b, size_t fx_off,
                            id<MTLBuffer> xin_b, size_t xin_off,
                            id<MTLBuffer> xout_b, size_t xout_off,
                            BmMeshScratch *sc, uint32_t v_start,
                            uint32_t v_count, float step)
{
    gpu_mesh_taubin_p p;
    memset(&p, 0, sizeof p);
    p.v_start = v_start;
    p.v_count = v_count;
    p.n_verts = gt->host.n_verts;
    p.has_fixed = fx_b != nil ? 1u : 0u;
    p.step = step;

    [enc setComputePipelineState:c->taubin_step];
    [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:0u];
    [enc setBuffer:gt->adj_col_b offset:0u atIndex:1u];
    [enc setBuffer:ew_b offset:ew_off atIndex:2u];
    [enc setBuffer:dg_b offset:dg_off atIndex:3u];
    [enc setBuffer:(fx_b != nil ? fx_b : c->ro_dummy)
            offset:(fx_b != nil ? fx_off : 0u)
           atIndex:4u];
    [enc setBuffer:xin_b offset:xin_off atIndex:5u];
    [enc setBuffer:xout_b offset:xout_off atIndex:6u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:7u];
    [enc setBytes:&p length:sizeof p atIndex:8u];
    const uint32_t ntg = (v_count + MESH_TG - 1u) / MESH_TG;
    [enc dispatchThreadgroups:MTLSizeMake(ntg > 0u ? ntg : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
}

static void enc_pcg_core(
    id<MTLComputeCommandEncoder> enc, const mesh_gpu_cache *c,
    const bm_gpu_mesh_topo *gt, id<MTLBuffer> ew_b, size_t ew_off,
    id<MTLBuffer> dg_b, size_t dg_off, id<MTLBuffer> ar_b, size_t ar_off,
    id<MTLBuffer> fx_b, size_t fx_off, id<MTLBuffer> rhs_b, size_t rhs_off,
    id<MTLBuffer> x_b, size_t x_off, BmMeshScratch *sc, uint32_t channels,
    float alpha_m, float beta_l, uint32_t pin_vertex, uint32_t use_dt_from_geo,
    uint32_t max_iters, double rtol, int fixed_iters, int guard_by_arap)
{
    const uint32_t nv = gt->host.n_verts;
    const uint32_t ng = red_groups_for(nv);
    const uint32_t ntg_all = (nv + MESH_TG - 1u) / MESH_TG;

    gpu_mesh_pcg_p p;
    memset(&p, 0, sizeof p);
    p.n_verts = nv;
    p.channels = channels;
    p.n_groups = ng;
    p.n_tg_v = ng;
    p.has_fixed = fx_b != nil ? 1u : 0u;
    p.has_area = (ar_b != nil && alpha_m != 0.0f) ? 1u : 0u;
    p.pin_vertex = pin_vertex;
    p.fixed_iters = fixed_iters ? 1u : 0u;
    p.alpha_m = alpha_m;
    p.beta_l = beta_l;
    p.rtol2 = (float)(rtol * rtol);
    p.use_dt_from_geo = use_dt_from_geo;

    id<MTLBuffer> pst = sc->_priv[MESH_SC_PRIV_PCG_ST];
    id<MTLBuffer> r_b = sc->_priv[MESH_SC_PRIV_W2];
    id<MTLBuffer> p_b = sc->_priv[MESH_SC_PRIV_W3];
    id<MTLBuffer> q_b = sc->_priv[MESH_SC_PRIV_W4];
    id<MTLBuffer> id_b = sc->_priv[MESH_SC_PRIV_W5];
    id<MTLBuffer> pa = sc->_priv[MESH_SC_PRIV_PARTA];
    id<MTLBuffer> pb = sc->_priv[MESH_SC_PRIV_PARTB];
    id<MTLBuffer> pc = sc->_priv[MESH_SC_PRIV_PARTC];
    id<MTLBuffer> ro = c->ro_dummy;

    // 1. Build inv_d and masked x0 into q_b (temporary input for init_res).
    id<MTLBuffer> ast_b = sc->_priv[MESH_SC_PRIV_ARAP_ST];
    const size_t ind_arap_v_off = 0u;
    const size_t ind_arap_red_off = 3u * sizeof(uint32_t);
    const size_t ind_arap_ng_off = 6u * sizeof(uint32_t);

    [enc setComputePipelineState:c->pcg_setup_invd];
    [enc setBuffer:dg_b offset:dg_off atIndex:0u];
    [enc setBuffer:(ar_b != nil ? ar_b : ro) offset:(ar_b != nil ? ar_off : 0u) atIndex:1u];
    [enc setBuffer:(fx_b != nil ? fx_b : ro) offset:(fx_b != nil ? fx_off : 0u) atIndex:2u];
    [enc setBuffer:x_b offset:x_off atIndex:3u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:4u];
    [enc setBuffer:id_b offset:0u atIndex:5u];
    [enc setBuffer:q_b offset:0u atIndex:6u];
    [enc setBuffer:pst offset:0u atIndex:7u];
    [enc setBytes:&p length:sizeof p atIndex:8u];
    if (guard_by_arap) {
        [enc dispatchThreadgroupsWithIndirectBuffer:ast_b
                               indirectBufferOffset:ind_arap_v_off
                              threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(ntg_all > 0u ? ntg_all : 1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
    }

    // 2. Initial residual r0 = rhs - A * x0, p0 = inv_d * r0, b2/r2/rz.
    [enc setComputePipelineState:c->pcg_init_res];
    [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:0u];
    [enc setBuffer:gt->adj_col_b offset:0u atIndex:1u];
    [enc setBuffer:ew_b offset:ew_off atIndex:2u];
    [enc setBuffer:dg_b offset:dg_off atIndex:3u];
    [enc setBuffer:(ar_b != nil ? ar_b : ro) offset:(ar_b != nil ? ar_off : 0u) atIndex:4u];
    [enc setBuffer:(fx_b != nil ? fx_b : ro) offset:(fx_b != nil ? fx_off : 0u) atIndex:5u];
    [enc setBuffer:rhs_b offset:rhs_off atIndex:6u];
    [enc setBuffer:id_b offset:0u atIndex:7u];
    [enc setBuffer:q_b offset:0u atIndex:8u];
    [enc setBuffer:r_b offset:0u atIndex:9u];
    [enc setBuffer:p_b offset:0u atIndex:10u];
    [enc setBuffer:pa offset:0u atIndex:11u];
    [enc setBuffer:pb offset:0u atIndex:12u];
    [enc setBuffer:pc offset:0u atIndex:13u];
    [enc setBuffer:pst offset:0u atIndex:14u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:15u];
    [enc setBytes:&p length:sizeof p atIndex:16u];
    if (guard_by_arap) {
        [enc dispatchThreadgroupsWithIndirectBuffer:ast_b
                               indirectBufferOffset:ind_arap_ng_off
                              threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
    }

    // 3. Finalize init state & arm/disarm indirect slots.
    [enc setComputePipelineState:c->pcg_init_finish];
    [enc setBuffer:pa offset:0u atIndex:0u];
    [enc setBuffer:pb offset:0u atIndex:1u];
    [enc setBuffer:pc offset:0u atIndex:2u];
    [enc setBuffer:pst offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:4u];
    [enc setBytes:&p length:sizeof p atIndex:5u];
    if (guard_by_arap) {
        [enc dispatchThreadgroupsWithIndirectBuffer:ast_b
                               indirectBufferOffset:ind_arap_red_off
                              threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
    }

    if (guard_by_arap) {
        [enc setComputePipelineState:c->arap_guard_pcg];
        [enc setBuffer:sc->_priv[MESH_SC_PRIV_ARAP_ST] offset:0u atIndex:0u];
        [enc setBuffer:pst offset:0u atIndex:1u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }

    // 4. Unrolled zero-host-sync indirect-dispatch PCG loop.
    // ind_step is at offset 0 of pst; ind_red is at offset 12 of pst.
    const size_t ind_step_off = 0u;
    const size_t ind_red_off = 3u * sizeof(uint32_t);
    for (uint32_t it = 0u; it < max_iters; it++) {
        // q = A * p, part_pq = dot(p, q)
        [enc setComputePipelineState:c->pcg_spmv_pq];
        [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:0u];
        [enc setBuffer:gt->adj_col_b offset:0u atIndex:1u];
        [enc setBuffer:ew_b offset:ew_off atIndex:2u];
        [enc setBuffer:dg_b offset:dg_off atIndex:3u];
        [enc setBuffer:(ar_b != nil ? ar_b : ro) offset:(ar_b != nil ? ar_off : 0u) atIndex:4u];
        [enc setBuffer:(fx_b != nil ? fx_b : ro) offset:(fx_b != nil ? fx_off : 0u) atIndex:5u];
        [enc setBuffer:p_b offset:0u atIndex:6u];
        [enc setBuffer:q_b offset:0u atIndex:7u];
        [enc setBuffer:pa offset:0u atIndex:8u];
        [enc setBuffer:pst offset:0u atIndex:9u];
        [enc setBytes:&p length:sizeof p atIndex:10u];
        [enc dispatchThreadgroupsWithIndirectBuffer:pst
                               indirectBufferOffset:ind_step_off
                              threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

        // alpha = rz / pq
        [enc setComputePipelineState:c->pcg_alpha];
        [enc setBuffer:pa offset:0u atIndex:0u];
        [enc setBuffer:pst offset:0u atIndex:1u];
        [enc setBytes:&p length:sizeof p atIndex:2u];
        [enc dispatchThreadgroupsWithIndirectBuffer:pst
                               indirectBufferOffset:ind_red_off
                              threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

        // x += alpha*p, r -= alpha*q, part_r2, part_rz
        [enc setComputePipelineState:c->pcg_upd_xr];
        [enc setBuffer:id_b offset:0u atIndex:0u];
        [enc setBuffer:p_b offset:0u atIndex:1u];
        [enc setBuffer:q_b offset:0u atIndex:2u];
        [enc setBuffer:x_b offset:x_off atIndex:3u];
        [enc setBuffer:r_b offset:0u atIndex:4u];
        [enc setBuffer:pb offset:0u atIndex:5u];
        [enc setBuffer:pc offset:0u atIndex:6u];
        [enc setBuffer:pst offset:0u atIndex:7u];
        [enc setBytes:&p length:sizeof p atIndex:8u];
        [enc dispatchThreadgroupsWithIndirectBuffer:pst
                               indirectBufferOffset:ind_step_off
                              threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

        // beta = rz_new / rz_old, check convergence
        [enc setComputePipelineState:c->pcg_beta];
        [enc setBuffer:pb offset:0u atIndex:0u];
        [enc setBuffer:pc offset:0u atIndex:1u];
        [enc setBuffer:pst offset:0u atIndex:2u];
        [enc setBytes:&p length:sizeof p atIndex:3u];
        [enc dispatchThreadgroupsWithIndirectBuffer:pst
                               indirectBufferOffset:ind_red_off
                              threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

        if (it + 1u < max_iters) {
            [enc setComputePipelineState:c->pcg_upd_p];
            [enc setBuffer:id_b offset:0u atIndex:0u];
            [enc setBuffer:r_b offset:0u atIndex:1u];
            [enc setBuffer:p_b offset:0u atIndex:2u];
            [enc setBuffer:pst offset:0u atIndex:3u];
            [enc setBytes:&p length:sizeof p atIndex:4u];
            [enc dispatchThreadgroupsWithIndirectBuffer:pst
                                   indirectBufferOffset:ind_step_off
                                  threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
        }
    }
}

static void enc_finalize(id<MTLComputeCommandEncoder> enc,
                         const mesh_gpu_cache *c, BmMeshScratch *sc,
                         uint32_t mode, uint32_t n_groups, uint32_t extra0,
                         id<MTLBuffer> sum_b, size_t sum_off, int write_sync)
{
    if (sum_b == nil && !write_sync) return;
    id<MTLBuffer> sink = sc->_priv[MESH_SC_PRIV_SINK];
    id<MTLBuffer> sh_stat = sc->_sh[MESH_SC_SH_STAT];
    gpu_mesh_fin_p fp;
    memset(&fp, 0, sizeof fp);
    fp.mode = mode;
    fp.write_summary = (sum_b != nil) ? 1u : 0u;
    fp.write_sync = write_sync ? 1u : 0u;
    fp.n_groups = n_groups;
    fp.extra0 = extra0;

    [enc setComputePipelineState:c->finalize];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_PARTA] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_PARTB] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_PCG_ST] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_ARAP_ST] offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:5u];
    [enc setBuffer:(sum_b != nil ? sum_b : sink)
            offset:(sum_b != nil ? sum_off : 0u)
           atIndex:6u];
    // Disjoint byte offset 16 inside SH_STAT for exact uint32 SyncStat!
    [enc setBuffer:(write_sync ? sh_stat : sink)
            offset:(write_sync ? 16u : 0u)
           atIndex:7u];
    [enc setBytes:&fp length:sizeof fp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
}

static int ensure_common_priv(BmMeshScratch *sc, id<MTLDevice> dev)
{
    const size_t pb = (size_t)MESH_MAX_RED_GROUPS * 3u * 2u * sizeof(float);
    return ensure_priv(sc, dev, MESH_SC_PRIV_ERR, 64u) &&
           ensure_priv(sc, dev, MESH_SC_PRIV_SINK, 256u) &&
           ensure_priv(sc, dev, MESH_SC_PRIV_PCG_ST, 256u) &&
           ensure_priv(sc, dev, MESH_SC_PRIV_ARAP_ST, 256u) &&
           ensure_priv(sc, dev, MESH_SC_PRIV_META, 64u) &&
           ensure_priv(sc, dev, MESH_SC_PRIV_PARTA, pb) &&
           ensure_priv(sc, dev, MESH_SC_PRIV_PARTB, pb) &&
           ensure_priv(sc, dev, MESH_SC_PRIV_PARTC, pb);
}

static void enc_smooth_core(
    id<MTLComputeCommandEncoder> enc, const mesh_gpu_cache *c,
    const bm_gpu_mesh_topo *gt, id<MTLBuffer> vin_b, size_t vin_off,
    id<MTLBuffer> ew_b, size_t ew_off, id<MTLBuffer> dg_b, size_t dg_off,
    id<MTLBuffer> ar_b, size_t ar_off, id<MTLBuffer> fx_b, size_t fx_off,
    id<MTLBuffer> xp_b, size_t xp_off, id<MTLBuffer> vout_b, size_t vout_off,
    id<MTLBuffer> sum_b, size_t sum_off, int write_sync, BmMeshScratch *sc,
    const bm_mesh_smooth_params *params)
{
    const uint32_t nv = gt->host.n_verts;
    const bm_mesh_smooth_method method =
        params != NULL ? params->method : BM_MESH_SMOOTH_TAUBIN;
    const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                ? params->cot_clamp
                                : BM_MESH_DEFAULT_COT_CLAMP;

    enc_zero_u32(enc, c, sc->_priv[MESH_SC_PRIV_ERR], 4u);

    id<MTLBuffer> use_ew = ew_b;
    size_t use_ew_off = ew_off;
    id<MTLBuffer> use_dg = dg_b;
    size_t use_dg_off = dg_off;
    id<MTLBuffer> use_ar = ar_b;
    size_t use_ar_off = ar_off;
    if (ew_b == nil) {
        use_ew = sc->_priv[MESH_SC_PRIV_EW];
        use_ew_off = 0u;
        use_dg = sc->_priv[MESH_SC_PRIV_DG];
        use_dg_off = 0u;
        use_ar = (method == BM_MESH_SMOOTH_IMPLICIT)
                     ? sc->_priv[MESH_SC_PRIV_AR]
                     : nil;
        use_ar_off = 0u;
        enc_ddg_core(enc, c, gt, vin_b, vin_off, use_ew, 0u, use_dg, 0u, use_ar,
                     0u, nil, 0u, nil, 0u, nil, 0u, nil, 0u, sc, 0u, nv,
                     cot_clamp, 0, 0, NULL);
    }

    if (method == BM_MESH_SMOOTH_TAUBIN) {
        const uint32_t n_iters =
            (params != NULL && params->n_iters > 0u) ? params->n_iters : 10u;
        const float lam =
            (params != NULL && params->lambda != 0.0f) ? params->lambda : 0.5f;
        const float mu =
            (params != NULL && params->mu != 0.0f) ? params->mu : -0.53f;
        id<MTLBuffer> tmp_b = sc->_priv[MESH_SC_PRIV_W1];
        id<MTLBuffer> ro = c->ro_dummy;

        // Copy verts_in -> vout_b with optional x_pin applied on fixed vertices.
        gpu_mesh_imp_rhs_p ip;
        memset(&ip, 0, sizeof ip);
        ip.n_verts = nv;
        ip.has_fixed = fx_b != nil ? 1u : 0u;
        ip.has_xpin = xp_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->taubin_init_pin];
        [enc setBuffer:vin_b offset:vin_off atIndex:0u];
        [enc setBuffer:(fx_b != nil ? fx_b : ro) offset:(fx_b != nil ? fx_off : 0u) atIndex:1u];
        [enc setBuffer:(xp_b != nil ? xp_b : ro) offset:(xp_b != nil ? xp_off : 0u) atIndex:2u];
        [enc setBuffer:vout_b offset:vout_off atIndex:3u];
        [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:4u];
        [enc setBytes:&ip length:sizeof ip atIndex:5u];
        const uint32_t ntg = (nv + MESH_TG - 1u) / MESH_TG;
        [enc dispatchThreadgroups:MTLSizeMake(ntg > 0u ? ntg : 1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

        for (uint32_t k = 0u; k < n_iters; k++) {
            enc_taubin_step(enc, c, gt, use_ew, use_ew_off, use_dg, use_dg_off,
                            fx_b, fx_off, vout_b, vout_off, tmp_b, 0u, sc, 0u,
                            nv, lam);
            enc_taubin_step(enc, c, gt, use_ew, use_ew_off, use_dg, use_dg_off,
                            fx_b, fx_off, tmp_b, 0u, vout_b, vout_off, sc, 0u,
                            nv, mu);
        }
        enc_finalize(enc, c, sc, 2u, 1u, n_iters, sum_b, sum_off, write_sync);
    } else {
        const uint32_t n_steps =
            (params != NULL && params->n_iters > 0u) ? params->n_iters : 1u;
        const float dt =
            (params != NULL && params->dt > 0.0f) ? params->dt : 1.0e-3f;
        const uint32_t max_pcg = (params != NULL && params->max_pcg_iters > 0u)
                                     ? params->max_pcg_iters
                                     : 100u;
        const double rtol = (params != NULL && params->pcg_rtol > 0.0)
                                ? params->pcg_rtol
                                : 1.0e-5;
        const int fixed_it =
            (params != NULL &&
             (params->flags & BM_MESH_FLAG_PCG_FIXED_ITERS) != 0u);
        id<MTLBuffer> rhs_b = sc->_priv[MESH_SC_PRIV_W1];
        id<MTLBuffer> cur_b = sc->_priv[MESH_SC_PRIV_W6];
        id<MTLBuffer> ro = c->ro_dummy;
        const uint32_t ntg = (nv + MESH_TG - 1u) / MESH_TG;

        for (uint32_t s = 0u; s < n_steps; s++) {
            id<MTLBuffer> src_b = (s == 0u) ? vin_b : cur_b;
            size_t src_off = (s == 0u) ? vin_off : 0u;
            if (s > 0u) {
                // Copy previous vout_b -> cur_b via taubin_init_pin (no fixed).
                gpu_mesh_imp_rhs_p cp;
                memset(&cp, 0, sizeof cp);
                cp.n_verts = nv;
                [enc setComputePipelineState:c->taubin_init_pin];
                [enc setBuffer:vout_b offset:vout_off atIndex:0u];
                [enc setBuffer:ro offset:0u atIndex:1u];
                [enc setBuffer:ro offset:0u atIndex:2u];
                [enc setBuffer:cur_b offset:0u atIndex:3u];
                [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:4u];
                [enc setBytes:&cp length:sizeof cp atIndex:5u];
                [enc dispatchThreadgroups:MTLSizeMake(ntg > 0u ? ntg : 1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
            }
            gpu_mesh_imp_rhs_p rp;
            memset(&rp, 0, sizeof rp);
            rp.v_start = 0u;
            rp.v_count = nv;
            rp.n_verts = nv;
            rp.has_fixed = fx_b != nil ? 1u : 0u;
            rp.has_xpin = xp_b != nil ? 1u : 0u;
            rp.dt = dt;
            [enc setComputePipelineState:c->imp_build_rhs];
            [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:0u];
            [enc setBuffer:gt->adj_col_b offset:0u atIndex:1u];
            [enc setBuffer:src_b offset:src_off atIndex:2u];
            [enc setBuffer:use_ew offset:use_ew_off atIndex:3u];
            [enc setBuffer:use_ar offset:use_ar_off atIndex:4u];
            [enc setBuffer:(fx_b != nil ? fx_b : ro) offset:(fx_b != nil ? fx_off : 0u) atIndex:5u];
            [enc setBuffer:(xp_b != nil ? xp_b : ro) offset:(xp_b != nil ? xp_off : 0u) atIndex:6u];
            [enc setBuffer:rhs_b offset:0u atIndex:7u];
            [enc setBuffer:vout_b offset:vout_off atIndex:8u];
            [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:9u];
            [enc setBytes:&rp length:sizeof rp atIndex:10u];
            [enc dispatchThreadgroups:MTLSizeMake(ntg > 0u ? ntg : 1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

            enc_pcg_core(enc, c, gt, use_ew, use_ew_off, use_dg, use_dg_off,
                         use_ar, use_ar_off, fx_b, fx_off, rhs_b, 0u, vout_b,
                         vout_off, sc, 3u, 1.0f, dt, UINT32_MAX, 0u, max_pcg,
                         rtol, fixed_it, 0);
            if (n_steps > 1u) {
                [enc setComputePipelineState:c->smooth_accum];
                [enc setBuffer:sc->_priv[MESH_SC_PRIV_PCG_ST]
                        offset:0u
                       atIndex:0u];
                [enc setBuffer:sc->_priv[MESH_SC_PRIV_META]
                        offset:0u
                       atIndex:1u];
                [enc setBytes:&s length:sizeof s atIndex:2u];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
            }
        }
        enc_finalize(enc, c, sc, 3u, 1u, n_steps > 1u ? 1u : 0u, sum_b, sum_off,
                     write_sync);
    }
}

static void enc_geodesic_core(
    id<MTLComputeCommandEncoder> enc, const mesh_gpu_cache *c,
    const bm_gpu_mesh_topo *gt, id<MTLBuffer> verts_b, size_t verts_off,
    id<MTLBuffer> ew_b, size_t ew_off, id<MTLBuffer> dg_b, size_t dg_off,
    id<MTLBuffer> ar_b, size_t ar_off, uint32_t n_sources, id<MTLBuffer> src_b,
    size_t src_off, id<MTLBuffer> dist_b, size_t dist_off, id<MTLBuffer> sum_b,
    size_t sum_off, int write_sync, BmMeshScratch *sc,
    const bm_mesh_geodesic_params *params)
{
    const uint32_t nv = gt->host.n_verts;
    const uint32_t nf = gt->host.n_faces;
    const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                ? params->cot_clamp
                                : BM_MESH_DEFAULT_COT_CLAMP;
    const float t_scale = (params != NULL && params->time_scale > 0.0f)
                              ? params->time_scale
                              : 1.0f;
    const float explicit_dt = (params != NULL && params->dt > 0.0f)
                                  ? params->dt
                                  : 0.0f;
    const float p_reg = params != NULL ? params->poisson_reg : 0.0f;
    const uint32_t max_heat =
        (params != NULL && params->max_heat_iters > 0u)
            ? params->max_heat_iters
            : 100u;
    const uint32_t max_pois =
        (params != NULL && params->max_poisson_iters > 0u)
            ? params->max_poisson_iters
            : 500u;
    const double rtol =
        (params != NULL && params->rtol > 0.0) ? params->rtol : 1.0e-5;
    const int fixed_it =
        (params != NULL && (params->flags & BM_MESH_FLAG_PCG_FIXED_ITERS) != 0u);

    enc_zero_u32(enc, c, sc->_priv[MESH_SC_PRIV_ERR], 4u);

    id<MTLBuffer> use_ew = ew_b;
    size_t use_ew_off = ew_off;
    id<MTLBuffer> use_dg = dg_b;
    size_t use_dg_off = dg_off;
    id<MTLBuffer> use_ar = ar_b;
    size_t use_ar_off = ar_off;
    if (ew_b == nil) {
        use_ew = sc->_priv[MESH_SC_PRIV_EW];
        use_ew_off = 0u;
        use_dg = sc->_priv[MESH_SC_PRIV_DG];
        use_dg_off = 0u;
        use_ar = sc->_priv[MESH_SC_PRIV_AR];
        use_ar_off = 0u;
        enc_ddg_core(enc, c, gt, verts_b, verts_off, use_ew, 0u, use_dg, 0u,
                     use_ar, 0u, nil, 0u, nil, 0u, nil, 0u, nil, 0u, sc, 0u, nv,
                     cot_clamp, 0, 0, NULL);
    }

    const uint32_t ng_v = red_groups_for(nv);
    const uint32_t ntg_v = (nv + MESH_TG - 1u) / MESH_TG;
    const uint32_t ntg_f = (nf + MESH_TG - 1u) / MESH_TG;

    gpu_mesh_geo_p gp;
    memset(&gp, 0, sizeof gp);
    gp.n_verts = nv;
    gp.n_faces = nf;
    gp.nnz_off = gt->host.nnz_off;
    gp.n_sources = n_sources;
    gp.v_start = 0u;
    gp.v_count = nv;
    gp.pin_mode = (p_reg == 0.0f) ? 1u : 0u;
    gp.n_groups = ng_v;
    gp.time_scale = t_scale;
    gp.explicit_dt = explicit_dt;
    gp.cot_clamp = cot_clamp;

    id<MTLBuffer> u_b = sc->_priv[MESH_SC_PRIV_W6];
    id<MTLBuffer> rhs_b = sc->_priv[MESH_SC_PRIV_W1];
    id<MTLBuffer> fg_b = sc->_priv[MESH_SC_PRIV_W2]; // reused before Stage 3 PCG

    // Zero u and rhs_heat.
    enc_zero_f32(enc, c, u_b, 0u, nv);
    enc_zero_f32(enc, c, rhs_b, 0u, nv);

    // Compute mean edge length when explicit_dt == 0.
    if (explicit_dt <= 0.0f) {
        [enc setComputePipelineState:c->geo_hmean_part];
        [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:0u];
        [enc setBuffer:gt->adj_col_b offset:0u atIndex:1u];
        [enc setBuffer:verts_b offset:verts_off atIndex:2u];
        [enc setBuffer:sc->_priv[MESH_SC_PRIV_PARTA] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:4u];
        [enc setBytes:&gp length:sizeof gp atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(ng_v, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
    }

    // Prepare delta_S, validate sources/areas, resolve heat dt and pin_vertex.
    [enc setComputePipelineState:c->geo_prep_heat];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_PARTA] offset:0u atIndex:0u];
    [enc setBuffer:src_b offset:src_off atIndex:1u];
    [enc setBuffer:use_ar offset:use_ar_off atIndex:2u];
    [enc setBuffer:use_dg offset:use_dg_off atIndex:3u];
    [enc setBuffer:rhs_b offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:6u];
    [enc setBytes:&gp length:sizeof gp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

    // Stage 1: Backward-Euler heat diffusion (M + t * L) u = delta_S.
    enc_pcg_core(enc, c, gt, use_ew, use_ew_off, use_dg, use_dg_off, use_ar,
                 use_ar_off, nil, 0u, rhs_b, 0u, u_b, 0u, sc, 1u, 1.0f, 1.0f,
                 UINT32_MAX, 1u, max_heat, rtol, fixed_it, 0);

    // Save heat PCG stats before Stage 3 reuses PcgState.
    [enc setComputePipelineState:c->geo_save_heat];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_PCG_ST] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:1u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    // Stage 2a: Per-triangle normalized negative gradient X_f -> fg_b.
    [enc setComputePipelineState:c->geo_face_grad];
    [enc setBuffer:gt->faces_b offset:0u atIndex:0u];
    [enc setBuffer:verts_b offset:verts_off atIndex:1u];
    [enc setBuffer:u_b offset:0u atIndex:2u];
    [enc setBuffer:fg_b offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:4u];
    [enc setBytes:&gp length:sizeof gp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(ntg_f > 0u ? ntg_f : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

    // Stage 2b: Vertex divergence -div_i(X) -> rhs_b.
    [enc setComputePipelineState:c->geo_vert_div];
    [enc setBuffer:gt->vf_ptr_b offset:0u atIndex:0u];
    [enc setBuffer:gt->vf_fc_b offset:0u atIndex:1u];
    [enc setBuffer:gt->faces_b offset:0u atIndex:2u];
    [enc setBuffer:verts_b offset:verts_off atIndex:3u];
    [enc setBuffer:fg_b offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:5u];
    [enc setBuffer:rhs_b offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:7u];
    [enc setBytes:&gp length:sizeof gp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(ntg_v > 0u ? ntg_v : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

    // Stage 3: Poisson solve L * phi = -div(X) (or (L + reg * M) * phi = -div).
    enc_zero_f32(enc, c, dist_b, dist_off, nv);
    enc_pcg_core(enc, c, gt, use_ew, use_ew_off, use_dg, use_dg_off, use_ar,
                 use_ar_off, nil, 0u, rhs_b, 0u, dist_b, dist_off, sc, 1u,
                 p_reg, 1.0f, UINT32_MAX, (p_reg == 0.0f) ? 2u : 0u, max_pois,
                 rtol, fixed_it, 0);

    // Shift so min_{i in sources} phi_i == 0.
    [enc setComputePipelineState:c->geo_min_src];
    [enc setBuffer:src_b offset:src_off atIndex:0u];
    [enc setBuffer:dist_b offset:dist_off atIndex:1u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:3u];
    [enc setBytes:&gp length:sizeof gp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

    [enc setComputePipelineState:c->geo_shift];
    [enc setBuffer:dist_b offset:dist_off atIndex:0u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:2u];
    [enc setBytes:&gp length:sizeof gp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(ntg_v > 0u ? ntg_v : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

    enc_finalize(enc, c, sc, 4u, 1u, 0u, sum_b, sum_off, write_sync);
}

static void enc_arap_core(
    id<MTLComputeCommandEncoder> enc, const mesh_gpu_cache *c,
    const bm_gpu_mesh_topo *gt, id<MTLBuffer> vrest_b, size_t vrest_off,
    id<MTLBuffer> vinit_b, size_t vinit_off, id<MTLBuffer> ew_b, size_t ew_off,
    id<MTLBuffer> dg_b, size_t dg_off, id<MTLBuffer> fx_b, size_t fx_off,
    id<MTLBuffer> hp_b, size_t hp_off, id<MTLBuffer> vout_b, size_t vout_off,
    id<MTLBuffer> rot_b, size_t rot_off, id<MTLBuffer> sum_b, size_t sum_off,
    int write_sync, BmMeshScratch *sc, const bm_mesh_arap_params *params)
{
    const uint32_t nv = gt->host.n_verts;
    const uint32_t n_iters =
        (params != NULL && params->n_iters > 0u) ? params->n_iters : 10u;
    const uint32_t max_pcg = (params != NULL && params->max_pcg_iters > 0u)
                                 ? params->max_pcg_iters
                                 : 100u;
    const double pcg_rtol =
        (params != NULL && params->pcg_rtol > 0.0) ? params->pcg_rtol : 1.0e-5;
    const float en_rtol = params != NULL ? (float)params->energy_rtol : 0.0f;
    const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                ? params->cot_clamp
                                : BM_MESH_DEFAULT_COT_CLAMP;
    const int fixed_it =
        (params != NULL && (params->flags & BM_MESH_FLAG_PCG_FIXED_ITERS) != 0u);

    const uint32_t ntg_v = (nv + MESH_TG - 1u) / MESH_TG;
    const uint32_t ng_v = red_groups_for(nv);
    id<MTLBuffer> err_b = sc->_priv[MESH_SC_PRIV_ERR];
    id<MTLBuffer> ast = sc->_priv[MESH_SC_PRIV_ARAP_ST];
    id<MTLBuffer> rhs_b = sc->_priv[MESH_SC_PRIV_W1];
    id<MTLBuffer> use_rot = (rot_b != nil) ? rot_b : sc->_priv[MESH_SC_PRIV_W6];
    size_t use_rot_off = (rot_b != nil) ? rot_off : 0u;
    id<MTLBuffer> ro = c->ro_dummy;

    enc_zero_u32(enc, c, err_b, 4u);

    id<MTLBuffer> use_ew = ew_b;
    size_t use_ew_off = ew_off;
    id<MTLBuffer> use_dg = dg_b;
    size_t use_dg_off = dg_off;
    if (ew_b == nil) {
        use_ew = sc->_priv[MESH_SC_PRIV_EW];
        use_ew_off = 0u;
        use_dg = sc->_priv[MESH_SC_PRIV_DG];
        use_dg_off = 0u;
        enc_ddg_core(enc, c, gt, vrest_b, vrest_off, use_ew, 0u, use_dg, 0u,
                     nil, 0u, nil, 0u, nil, 0u, nil, 0u, nil, 0u, sc, 0u, nv,
                     cot_clamp, 0, 0, NULL);
    }

    gpu_mesh_arap_p ap;
    memset(&ap, 0, sizeof ap);
    ap.v_start = 0u;
    ap.v_count = nv;
    ap.n_verts = nv;
    ap.n_groups = ng_v;
    ap.n_tg_v = ntg_v > 0u ? ntg_v : 1u;
    ap.has_init = vinit_b != nil ? 1u : 0u;
    ap.energy_rtol = en_rtol;

    // Initialize verts_out (handles pinned, free initialized) & count pinned.
    [enc setComputePipelineState:c->arap_init];
    [enc setBuffer:vrest_b offset:vrest_off atIndex:0u];
    [enc setBuffer:(vinit_b != nil ? vinit_b : ro)
            offset:(vinit_b != nil ? vinit_off : 0u)
           atIndex:1u];
    [enc setBuffer:fx_b offset:fx_off atIndex:2u];
    [enc setBuffer:hp_b offset:hp_off atIndex:3u];
    [enc setBuffer:vout_b offset:vout_off atIndex:4u];
    [enc setBuffer:err_b offset:4u atIndex:5u]; // pin_cnt at uint[1]
    [enc setBuffer:err_b offset:0u atIndex:6u]; // err_flag at uint[0]
    [enc setBytes:&ap length:sizeof ap atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(ap.n_tg_v, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

    [enc setComputePipelineState:c->arap_init_state];
    [enc setBuffer:err_b offset:4u atIndex:0u];
    [enc setBuffer:err_b offset:0u atIndex:1u];
    [enc setBuffer:ast offset:0u atIndex:2u];
    [enc setBytes:&ap length:sizeof ap atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    const size_t ind_arap_off = 0u;
    const size_t ind_arap_red_off = 3u * sizeof(uint32_t);
    const size_t ind_arap_ng_off = 6u * sizeof(uint32_t);

    for (uint32_t iter = 0u; iter < n_iters; iter++) {
        ap.iter_idx = iter;
        const int want_en =
            (en_rtol > 0.0f ||
             (iter + 1u == n_iters && (sum_b != nil || write_sync)));
        ap.has_init = want_en ? 1u : 0u;

        // Local step: 3x3 polar SVD per vertex (indirect via ast->ind_arap).
        [enc setComputePipelineState:c->arap_local_svd];
        [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:0u];
        [enc setBuffer:gt->adj_col_b offset:0u atIndex:1u];
        [enc setBuffer:vrest_b offset:vrest_off atIndex:2u];
        [enc setBuffer:vout_b offset:vout_off atIndex:3u];
        [enc setBuffer:use_ew offset:use_ew_off atIndex:4u];
        [enc setBuffer:use_rot offset:use_rot_off atIndex:5u];
        [enc setBuffer:ast offset:0u atIndex:6u];
        [enc setBuffer:err_b offset:0u atIndex:7u];
        [enc setBytes:&ap length:sizeof ap atIndex:8u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ast
                               indirectBufferOffset:ind_arap_off
                              threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

        // Global RHS build (indirect via ast->ind_arap).
        [enc setComputePipelineState:c->arap_build_rhs];
        [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:0u];
        [enc setBuffer:gt->adj_col_b offset:0u atIndex:1u];
        [enc setBuffer:vrest_b offset:vrest_off atIndex:2u];
        [enc setBuffer:use_ew offset:use_ew_off atIndex:3u];
        [enc setBuffer:use_rot offset:use_rot_off atIndex:4u];
        [enc setBuffer:fx_b offset:fx_off atIndex:5u];
        [enc setBuffer:hp_b offset:hp_off atIndex:6u];
        [enc setBuffer:rhs_b offset:0u atIndex:7u];
        [enc setBuffer:ast offset:0u atIndex:8u];
        [enc setBytes:&ap length:sizeof ap atIndex:9u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ast
                               indirectBufferOffset:ind_arap_off
                              threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];

        // Global step: 3-channel PCG solve (guarded if ast->arap_converged).
        enc_pcg_core(enc, c, gt, use_ew, use_ew_off, use_dg, use_dg_off, nil,
                     0u, fx_b, fx_off, rhs_b, 0u, vout_b, vout_off, sc, 3u,
                     0.0f, 1.0f, UINT32_MAX, 0u, max_pcg, pcg_rtol, fixed_it,
                     1);

        // Energy reduction & outer early-convergence check.
        if (want_en) {
            [enc setComputePipelineState:c->arap_energy_part];
            [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:0u];
            [enc setBuffer:gt->adj_col_b offset:0u atIndex:1u];
            [enc setBuffer:vrest_b offset:vrest_off atIndex:2u];
            [enc setBuffer:vout_b offset:vout_off atIndex:3u];
            [enc setBuffer:use_ew offset:use_ew_off atIndex:4u];
            [enc setBuffer:use_rot offset:use_rot_off atIndex:5u];
            [enc setBuffer:sc->_priv[MESH_SC_PRIV_PARTA] offset:0u atIndex:6u];
            [enc setBuffer:ast offset:0u atIndex:7u];
            [enc setBytes:&ap length:sizeof ap atIndex:8u];
            [enc dispatchThreadgroupsWithIndirectBuffer:ast
                                   indirectBufferOffset:ind_arap_ng_off
                                  threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
        }

        [enc setComputePipelineState:c->arap_outer_check];
        [enc setBuffer:sc->_priv[MESH_SC_PRIV_PARTA] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[MESH_SC_PRIV_PCG_ST] offset:0u atIndex:1u];
        [enc setBuffer:ast offset:0u atIndex:2u];
        [enc setBuffer:err_b offset:0u atIndex:3u];
        [enc setBytes:&ap length:sizeof ap atIndex:4u];
        [enc dispatchThreadgroupsWithIndirectBuffer:ast
                               indirectBufferOffset:ind_arap_red_off
                              threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
    }

    uint32_t recomputed_en = 0u;
    if (rot_b != nil) {
        // Refresh rotations_out to match final verts_out unless init/run errored.
        ap.iter_idx = 0xfffffffeu;
        [enc setComputePipelineState:c->arap_local_svd];
        [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:0u];
        [enc setBuffer:gt->adj_col_b offset:0u atIndex:1u];
        [enc setBuffer:vrest_b offset:vrest_off atIndex:2u];
        [enc setBuffer:vout_b offset:vout_off atIndex:3u];
        [enc setBuffer:use_ew offset:use_ew_off atIndex:4u];
        [enc setBuffer:use_rot offset:use_rot_off atIndex:5u];
        [enc setBuffer:ast offset:0u atIndex:6u];
        [enc setBuffer:err_b offset:0u atIndex:7u];
        [enc setBytes:&ap length:sizeof ap atIndex:8u];
        [enc dispatchThreadgroups:MTLSizeMake(ap.n_tg_v, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
        if (sum_b != nil || write_sync) {
            [enc setComputePipelineState:c->arap_energy_part];
            [enc setBuffer:gt->adj_ptr_b offset:0u atIndex:0u];
            [enc setBuffer:gt->adj_col_b offset:0u atIndex:1u];
            [enc setBuffer:vrest_b offset:vrest_off atIndex:2u];
            [enc setBuffer:vout_b offset:vout_off atIndex:3u];
            [enc setBuffer:use_ew offset:use_ew_off atIndex:4u];
            [enc setBuffer:use_rot offset:use_rot_off atIndex:5u];
            [enc setBuffer:sc->_priv[MESH_SC_PRIV_PARTA] offset:0u atIndex:6u];
            [enc setBuffer:ast offset:0u atIndex:7u];
            [enc setBytes:&ap length:sizeof ap atIndex:8u];
            [enc dispatchThreadgroups:MTLSizeMake(ng_v, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
            recomputed_en = 1u;
        }
    }

    enc_finalize(enc, c, sc, 5u, ng_v, recomputed_en, sum_b, sum_off,
                 write_sync);
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB Metal _encode APIs (All 6 Operations)
// ---------------------------------------------------------------------------

bm_status bm_gpu_mesh_cotan_laplacian_f32_encode(
    bm_gpu_mesh *ctx, void *cb_ptr, const bm_gpu_mesh_topo *topo,
    void *verts_buf, size_t verts_off, void *edge_w_buf, size_t edge_w_off,
    void *diag_buf, size_t diag_off, void *area_buf, size_t area_off,
    void *summary_buf, size_t summary_off, const bm_mesh_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_mesh_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || topo == NULL ||
        topo->dev != ctx->dev) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)verts_buf;
        id<MTLBuffer> ewb = (__bridge id<MTLBuffer>)edge_w_buf;
        id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)diag_buf;
        id<MTLBuffer> arb = (__bridge id<MTLBuffer>)area_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const uint32_t nv = topo->host.n_verts;
        const size_t v_b = (size_t)nv * 3u * sizeof(float);
        const size_t w_b = (size_t)topo->host.nnz_off * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        const size_t sum_b = BM_MESH_SUMMARY_FLOATS * sizeof(float);

        if (!check_range(vb, verts_off, v_b, 4u) ||
            !check_range(ewb, edge_w_off, w_b, 4u) ||
            !check_range(dgb, diag_off, s_b, 4u) ||
            (arb != nil && !check_range(arb, area_off, s_b, 4u)) ||
            (sb != nil && !check_range(sb, summary_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {ewb, dgb, arb, sb};
        size_t ooffs[4] = {edge_w_off, diag_off, area_off, summary_off};
        size_t olens[4] = {w_b, s_b, arb != nil ? s_b : 0u,
                           sb != nil ? sum_b : 0u};
        id<MTLBuffer> ins[1] = {vb};
        size_t ioffs[1] = {verts_off};
        size_t ilens[1] = {v_b};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 4, ins, ioffs, ilens, 1);
        if (st != BM_OK) return st;

        st = check_ddg_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmMeshScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        if (!ensure_common_priv(sc, ctx->dev)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                    ? params->cot_clamp
                                    : BM_MESH_DEFAULT_COT_CLAMP;
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_priv[MESH_SC_PRIV_ERR], 4u);
        uint32_t ng = 1u;
        enc_ddg_core(enc, lazy_cache_get(ctx), topo, vb, verts_off, ewb, edge_w_off, dgb,
                     diag_off, arb, area_off, nil, 0u, nil, 0u, nil, 0u, nil,
                     0u, sc, 0u, nv, cot_clamp, 0, sb != nil, &ng);
        enc_finalize(enc, lazy_cache_get(ctx), sc, 0u, ng, 0u, sb, summary_off, 0);
        [enc endEncoding];

        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_mesh_curvature_f32_encode(
    bm_gpu_mesh *ctx, void *cb_ptr, const bm_gpu_mesh_topo *topo,
    void *verts_buf, size_t verts_off, void *area_buf, size_t area_off,
    void *normals_buf, size_t normals_off, void *mean_curv_buf,
    size_t mean_curv_off, void *gauss_curv_buf, size_t gauss_curv_off,
    void *laplacian_buf, size_t laplacian_off, void *summary_buf,
    size_t summary_off, const bm_mesh_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_mesh_params_check(params, BM_MESH_FLAG_BOUNDARY_GAUSS_PI);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || topo == NULL ||
        topo->dev != ctx->dev) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)verts_buf;
        id<MTLBuffer> arb = (__bridge id<MTLBuffer>)area_buf;
        id<MTLBuffer> nmb = (__bridge id<MTLBuffer>)normals_buf;
        id<MTLBuffer> mhb = (__bridge id<MTLBuffer>)mean_curv_buf;
        id<MTLBuffer> gkb = (__bridge id<MTLBuffer>)gauss_curv_buf;
        id<MTLBuffer> lpb = (__bridge id<MTLBuffer>)laplacian_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        if (arb == nil && nmb == nil && mhb == nil && gkb == nil &&
            lpb == nil) {
            return BM_ERR_ARG;
        }
        const uint32_t nv = topo->host.n_verts;
        const size_t v_b = (size_t)nv * 3u * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        const size_t sum_b = BM_MESH_SUMMARY_FLOATS * sizeof(float);

        if (!check_range(vb, verts_off, v_b, 4u) ||
            (arb != nil && !check_range(arb, area_off, s_b, 4u)) ||
            (nmb != nil && !check_range(nmb, normals_off, v_b, 4u)) ||
            (mhb != nil && !check_range(mhb, mean_curv_off, s_b, 4u)) ||
            (gkb != nil && !check_range(gkb, gauss_curv_off, s_b, 4u)) ||
            (lpb != nil && !check_range(lpb, laplacian_off, v_b, 4u)) ||
            (sb != nil && !check_range(sb, summary_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[6] = {arb, nmb, mhb, gkb, lpb, sb};
        size_t ooffs[6] = {area_off,      normals_off,   mean_curv_off,
                           gauss_curv_off, laplacian_off, summary_off};
        size_t olens[6] = {arb != nil ? s_b : 0u, nmb != nil ? v_b : 0u,
                           mhb != nil ? s_b : 0u, gkb != nil ? s_b : 0u,
                           lpb != nil ? v_b : 0u, sb != nil ? sum_b : 0u};
        id<MTLBuffer> ins[1] = {vb};
        size_t ioffs[1] = {verts_off};
        size_t ilens[1] = {v_b};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 6, ins, ioffs, ilens, 1);
        if (st != BM_OK) return st;

        st = check_ddg_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmMeshScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        if (!ensure_common_priv(sc, ctx->dev)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                    ? params->cot_clamp
                                    : BM_MESH_DEFAULT_COT_CLAMP;
        const int bnd_pi =
            (params != NULL &&
             (params->flags & BM_MESH_FLAG_BOUNDARY_GAUSS_PI) != 0u);
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_priv[MESH_SC_PRIV_ERR], 4u);
        uint32_t ng = 1u;
        enc_ddg_core(enc, lazy_cache_get(ctx), topo, vb, verts_off, nil, 0u, nil, 0u,
                     arb, area_off, nmb, normals_off, mhb, mean_curv_off, gkb,
                     gauss_curv_off, lpb, laplacian_off, sc, 0u, nv, cot_clamp,
                     bnd_pi, sb != nil, &ng);
        enc_finalize(enc, lazy_cache_get(ctx), sc, 0u, ng, 0u, sb, summary_off, 0);
        [enc endEncoding];

        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_mesh_laplacian_spmv_f32_encode(
    bm_gpu_mesh *ctx, void *cb_ptr, const bm_gpu_mesh_topo *topo,
    void *edge_w_buf, size_t edge_w_off, void *diag_buf, size_t diag_off,
    void *area_buf, size_t area_off, void *x_buf, size_t x_off, void *y_out_buf,
    size_t y_out_off, void *summary_buf, size_t summary_off,
    const bm_mesh_spmv_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_mesh_spmv_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || topo == NULL ||
        topo->dev != ctx->dev) {
        return BM_ERR_ARG;
    }
    const uint32_t ch =
        (params != NULL && params->channels != 0u) ? params->channels : 3u;
    const float alpha = params != NULL ? params->alpha : 0.0f;
    const float beta = params != NULL ? params->beta : 1.0f;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ewb = (__bridge id<MTLBuffer>)edge_w_buf;
        id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)diag_buf;
        id<MTLBuffer> arb = (__bridge id<MTLBuffer>)area_buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        if (alpha != 0.0f && arb == nil) return BM_ERR_ARG;
        const uint32_t nv = topo->host.n_verts;
        const size_t x_b = (size_t)nv * ch * sizeof(float);
        const size_t w_b = (size_t)topo->host.nnz_off * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        const size_t sum_b = BM_MESH_SUMMARY_FLOATS * sizeof(float);

        if (!check_range(ewb, edge_w_off, w_b, 4u) ||
            !check_range(dgb, diag_off, s_b, 4u) ||
            (arb != nil && !check_range(arb, area_off, s_b, 4u)) ||
            !check_range(xb, x_off, x_b, 4u) ||
            !check_range(yb, y_out_off, x_b, 4u) ||
            (sb != nil && !check_range(sb, summary_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {yb, sb};
        size_t ooffs[2] = {y_out_off, summary_off};
        size_t olens[2] = {x_b, sb != nil ? sum_b : 0u};
        id<MTLBuffer> ins[4] = {ewb, dgb, arb, xb};
        size_t ioffs[4] = {edge_w_off, diag_off, area_off, x_off};
        size_t ilens[4] = {w_b, s_b, arb != nil ? s_b : 0u, x_b};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 2, ins, ioffs, ilens, 4);
        if (st != BM_OK) return st;

        st = check_spmv_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmMeshScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        if (!ensure_common_priv(sc, ctx->dev)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_priv[MESH_SC_PRIV_ERR], 4u);
        enc_spmv_core(enc, lazy_cache_get(ctx), topo, ewb, edge_w_off, dgb, diag_off,
                      arb, area_off, xb, x_off, yb, y_out_off, sc, 0u, nv, ch,
                      alpha, beta);
        enc_finalize(enc, lazy_cache_get(ctx), sc, 1u, 1u, 0u, sb, summary_off, 0);
        [enc endEncoding];

        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_mesh_smooth_f32_encode(
    bm_gpu_mesh *ctx, void *cb_ptr, const bm_gpu_mesh_topo *topo,
    void *verts_in_buf, size_t verts_in_off, void *edge_w_buf,
    size_t edge_w_off, void *diag_buf, size_t diag_off, void *area_buf,
    size_t area_off, void *fixed_buf, size_t fixed_off, void *x_pin_buf,
    size_t x_pin_off, void *verts_out_buf, size_t verts_out_off,
    void *summary_buf, size_t summary_off, const bm_mesh_smooth_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_mesh_smooth_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || topo == NULL ||
        topo->dev != ctx->dev) {
        return BM_ERR_ARG;
    }
    const bm_mesh_smooth_method method =
        params != NULL ? params->method : BM_MESH_SMOOTH_TAUBIN;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> vinb = (__bridge id<MTLBuffer>)verts_in_buf;
        id<MTLBuffer> ewb = (__bridge id<MTLBuffer>)edge_w_buf;
        id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)diag_buf;
        id<MTLBuffer> arb = (__bridge id<MTLBuffer>)area_buf;
        id<MTLBuffer> fxb = (__bridge id<MTLBuffer>)fixed_buf;
        id<MTLBuffer> xpb = (__bridge id<MTLBuffer>)x_pin_buf;
        id<MTLBuffer> voutb = (__bridge id<MTLBuffer>)verts_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        if (xpb != nil && fxb == nil) return BM_ERR_ARG;
        const int have_w = (ewb != nil || dgb != nil ||
                            (method == BM_MESH_SMOOTH_IMPLICIT && arb != nil));
        if (have_w &&
            (ewb == nil || dgb == nil ||
             (method == BM_MESH_SMOOTH_IMPLICIT && arb == nil))) {
            return BM_ERR_ARG;
        }
        const uint32_t nv = topo->host.n_verts;
        const size_t v_b = (size_t)nv * 3u * sizeof(float);
        const size_t w_b = (size_t)topo->host.nnz_off * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        const size_t sum_b = BM_MESH_SUMMARY_FLOATS * sizeof(float);

        if (!check_range(vinb, verts_in_off, v_b, 4u) ||
            (ewb != nil && !check_range(ewb, edge_w_off, w_b, 4u)) ||
            (dgb != nil && !check_range(dgb, diag_off, s_b, 4u)) ||
            (arb != nil && !check_range(arb, area_off, s_b, 4u)) ||
            (fxb != nil && !check_range(fxb, fixed_off, (size_t)nv, 1u)) ||
            (xpb != nil && !check_range(xpb, x_pin_off, v_b, 4u)) ||
            !check_range(voutb, verts_out_off, v_b, 4u) ||
            (sb != nil && !check_range(sb, summary_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {voutb, sb};
        size_t ooffs[2] = {verts_out_off, summary_off};
        size_t olens[2] = {v_b, sb != nil ? sum_b : 0u};
        id<MTLBuffer> ins[6] = {vinb, ewb, dgb, arb, fxb, xpb};
        size_t ioffs[6] = {verts_in_off, edge_w_off, diag_off,
                           area_off,     fixed_off,  x_pin_off};
        size_t ilens[6] = {v_b,
                           ewb != nil ? w_b : 0u,
                           dgb != nil ? s_b : 0u,
                           arb != nil ? s_b : 0u,
                           fxb != nil ? (size_t)nv : 0u,
                           xpb != nil ? v_b : 0u};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 2, ins, ioffs, ilens, 6);
        if (st != BM_OK) return st;

        st = check_smooth_psos(lazy_cache_get(ctx), method);
        if (st != BM_OK) return st;

        BmMeshScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        int ok = ensure_common_priv(sc, ctx->dev) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W1, v_b);
        if (!have_w) {
            ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_EW, w_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_DG, s_b);
            if (method == BM_MESH_SMOOTH_IMPLICIT) {
                ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_AR, s_b);
            }
        }
        if (method == BM_MESH_SMOOTH_IMPLICIT) {
            ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W2, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W3, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W4, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W5, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W6, v_b);
        }
        if (!ok) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_smooth_core(enc, lazy_cache_get(ctx), topo, vinb, verts_in_off, ewb,
                        edge_w_off, dgb, diag_off, arb, area_off, fxb,
                        fixed_off, xpb, x_pin_off, voutb, verts_out_off, sb,
                        summary_off, 0, sc, params);
        [enc endEncoding];

        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_mesh_geodesic_heat_f32_encode(
    bm_gpu_mesh *ctx, void *cb_ptr, const bm_gpu_mesh_topo *topo,
    void *verts_buf, size_t verts_off, void *edge_w_buf, size_t edge_w_off,
    void *diag_buf, size_t diag_off, void *area_buf, size_t area_off,
    uint32_t n_sources, void *sources_buf, size_t sources_off,
    void *dist_out_buf, size_t dist_out_off, void *summary_buf,
    size_t summary_off, const bm_mesh_geodesic_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_mesh_geodesic_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || topo == NULL ||
        topo->dev != ctx->dev) {
        return BM_ERR_ARG;
    }
    const uint32_t nv = topo->host.n_verts;
    if (n_sources < 1u || n_sources > nv) return BM_ERR_RANGE;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)verts_buf;
        id<MTLBuffer> ewb = (__bridge id<MTLBuffer>)edge_w_buf;
        id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)diag_buf;
        id<MTLBuffer> arb = (__bridge id<MTLBuffer>)area_buf;
        id<MTLBuffer> srcb = (__bridge id<MTLBuffer>)sources_buf;
        id<MTLBuffer> distb = (__bridge id<MTLBuffer>)dist_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const int have_w = (ewb != nil || dgb != nil || arb != nil);
        if (have_w && (ewb == nil || dgb == nil || arb == nil)) {
            return BM_ERR_ARG;
        }
        const uint32_t nf = topo->host.n_faces;
        const size_t v_b = (size_t)nv * 3u * sizeof(float);
        const size_t w_b = (size_t)topo->host.nnz_off * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        const size_t src_b = (size_t)n_sources * sizeof(uint32_t);
        const size_t fg_b = (size_t)nf * 3u * sizeof(float);
        const size_t sum_b = BM_MESH_SUMMARY_FLOATS * sizeof(float);

        if (!check_range(vb, verts_off, v_b, 4u) ||
            (ewb != nil && !check_range(ewb, edge_w_off, w_b, 4u)) ||
            (dgb != nil && !check_range(dgb, diag_off, s_b, 4u)) ||
            (arb != nil && !check_range(arb, area_off, s_b, 4u)) ||
            !check_range(srcb, sources_off, src_b, 4u) ||
            !check_range(distb, dist_out_off, s_b, 4u) ||
            (sb != nil && !check_range(sb, summary_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {distb, sb};
        size_t ooffs[2] = {dist_out_off, summary_off};
        size_t olens[2] = {s_b, sb != nil ? sum_b : 0u};
        id<MTLBuffer> ins[5] = {vb, ewb, dgb, arb, srcb};
        size_t ioffs[5] = {verts_off, edge_w_off, diag_off, area_off,
                           sources_off};
        size_t ilens[5] = {v_b, ewb != nil ? w_b : 0u, dgb != nil ? s_b : 0u,
                           arb != nil ? s_b : 0u, src_b};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 2, ins, ioffs, ilens, 5);
        if (st != BM_OK) return st;

        st = check_geo_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmMeshScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        const size_t w2_b = fg_b > s_b ? fg_b : s_b;
        int ok = ensure_common_priv(sc, ctx->dev) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W1, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W2, w2_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W3, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W4, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W5, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W6, s_b);
        if (!have_w) {
            ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_EW, w_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_DG, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_AR, s_b);
        }
        if (!ok) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_geodesic_core(enc, lazy_cache_get(ctx), topo, vb, verts_off, ewb, edge_w_off,
                          dgb, diag_off, arb, area_off, n_sources, srcb,
                          sources_off, distb, dist_out_off, sb, summary_off, 0,
                          sc, params);
        [enc endEncoding];

        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_mesh_arap_f32_encode(
    bm_gpu_mesh *ctx, void *cb_ptr, const bm_gpu_mesh_topo *topo,
    void *verts_rest_buf, size_t verts_rest_off, void *verts_init_buf,
    size_t verts_init_off, void *edge_w_buf, size_t edge_w_off, void *diag_buf,
    size_t diag_off, void *fixed_buf, size_t fixed_off, void *handle_pos_buf,
    size_t handle_pos_off, void *verts_out_buf, size_t verts_out_off,
    void *rotations_out_buf, size_t rotations_out_off, void *summary_buf,
    size_t summary_off, const bm_mesh_arap_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_mesh_arap_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || topo == NULL ||
        topo->dev != ctx->dev) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> vrb = (__bridge id<MTLBuffer>)verts_rest_buf;
        id<MTLBuffer> vib = (__bridge id<MTLBuffer>)verts_init_buf;
        id<MTLBuffer> ewb = (__bridge id<MTLBuffer>)edge_w_buf;
        id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)diag_buf;
        id<MTLBuffer> fxb = (__bridge id<MTLBuffer>)fixed_buf;
        id<MTLBuffer> hpb = (__bridge id<MTLBuffer>)handle_pos_buf;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)verts_out_buf;
        id<MTLBuffer> rotb = (__bridge id<MTLBuffer>)rotations_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const int have_w = (ewb != nil || dgb != nil);
        if (have_w && (ewb == nil || dgb == nil)) return BM_ERR_ARG;

        const uint32_t nv = topo->host.n_verts;
        const size_t v_b = (size_t)nv * 3u * sizeof(float);
        const size_t w_b = (size_t)topo->host.nnz_off * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        const size_t r_b = (size_t)nv * 9u * sizeof(float);
        const size_t sum_b = BM_MESH_SUMMARY_FLOATS * sizeof(float);

        if (!check_range(vrb, verts_rest_off, v_b, 4u) ||
            (vib != nil && !check_range(vib, verts_init_off, v_b, 4u)) ||
            (ewb != nil && !check_range(ewb, edge_w_off, w_b, 4u)) ||
            (dgb != nil && !check_range(dgb, diag_off, s_b, 4u)) ||
            !check_range(fxb, fixed_off, (size_t)nv, 1u) ||
            !check_range(hpb, handle_pos_off, v_b, 4u) ||
            !check_range(vob, verts_out_off, v_b, 4u) ||
            (rotb != nil && !check_range(rotb, rotations_out_off, r_b, 4u)) ||
            (sb != nil && !check_range(sb, summary_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {vob, rotb, sb};
        size_t ooffs[3] = {verts_out_off, rotations_out_off, summary_off};
        size_t olens[3] = {v_b, rotb != nil ? r_b : 0u,
                           sb != nil ? sum_b : 0u};
        id<MTLBuffer> ins[6] = {vrb, vib, ewb, dgb, fxb, hpb};
        size_t ioffs[6] = {verts_rest_off, verts_init_off, edge_w_off,
                           diag_off,       fixed_off,      handle_pos_off};
        size_t ilens[6] = {v_b,
                           vib != nil ? v_b : 0u,
                           ewb != nil ? w_b : 0u,
                           dgb != nil ? s_b : 0u,
                           (size_t)nv,
                           v_b};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 3, ins, ioffs, ilens, 6);
        if (st != BM_OK) return st;

        st = check_arap_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmMeshScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        int ok = ensure_common_priv(sc, ctx->dev) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W1, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W2, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W3, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W4, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W5, s_b);
        if (rotb == nil) {
            ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W6, r_b);
        }
        if (!have_w) {
            ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_EW, w_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_DG, s_b);
        }
        if (!ok) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_arap_core(enc, lazy_cache_get(ctx), topo, vrb, verts_rest_off, vib,
                      verts_init_off, ewb, edge_w_off, dgb, diag_off, fxb,
                      fixed_off, hpb, handle_pos_off, vob, verts_out_off, rotb,
                      rotations_out_off, sb, summary_off, 0, sc, params);
        [enc endEncoding];

        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous GPU / CPU / Whole-Machine Unified-Memory Mesh APIs
// ---------------------------------------------------------------------------

static bm_status wait_hetero_cb(bm_gpu_mesh *ctx, id<MTLCommandBuffer> cb,
                                uint64_t sig, uint64_t t_submit,
                                uint64_t cpu_ns, uint64_t *gpu_ns_out,
                                uint64_t *launch_ns_out)
{
    uint64_t gns = 0ull;
    uint64_t lns = 0ull;
    if (sig == 0ull) {
        [cb waitUntilCompleted];
        const uint64_t wall = bm_cpu_now_ns() - t_submit;
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        const CFTimeInterval gs = cb.GPUStartTime;
        const CFTimeInterval ge = cb.GPUEndTime;
        gns = (ge > gs && gs > 0.0) ? (uint64_t)llround((ge - gs) * 1e9) : 0ull;
        lns = measure_gpu_launch_ns(cb, wall, gns, cpu_ns);
    } else {
        bm_status wst = wait_event_spin(ctx, sig);
        if (wst != BM_OK) return wst;
        if (cb.status == MTLCommandBufferStatusError) return BM_ERR_GPU;
    }
    if (gpu_ns_out != NULL) *gpu_ns_out = gns;
    if (launch_ns_out != NULL) *launch_ns_out = lns;
    return BM_OK;
}

bm_status bm_gpu_mesh_cotan_laplacian_f32(bm_gpu_mesh *ctx,
                                          const bm_gpu_mesh_topo *topo,
                                          void *verts_buf, void *edge_w_buf,
                                          void *diag_buf, void *area_buf,
                                          const bm_mesh_params *params,
                                          bm_mesh_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_mesh_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (ctx == NULL || topo == NULL || topo->dev != ctx->dev) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)verts_buf;
        id<MTLBuffer> ewb = (__bridge id<MTLBuffer>)edge_w_buf;
        id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)diag_buf;
        id<MTLBuffer> arb = (__bridge id<MTLBuffer>)area_buf;

        const uint32_t nv = topo->host.n_verts;
        const size_t v_b = (size_t)nv * 3u * sizeof(float);
        const size_t w_b = (size_t)topo->host.nnz_off * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        if (!check_range(vb, 0u, v_b, 4u) || !check_range(ewb, 0u, w_b, 4u) ||
            !check_range(dgb, 0u, s_b, 4u) ||
            (arb != nil && !check_range(arb, 0u, s_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {ewb, dgb, arb};
        size_t ooffs[3] = {0u, 0u, 0u};
        size_t olens[3] = {w_b, s_b, arb != nil ? s_b : 0u};
        id<MTLBuffer> ins[1] = {vb};
        size_t ioffs[1] = {0u};
        size_t ilens[1] = {v_b};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 3, ins, ioffs, ilens, 1);
        if (st != BM_OK) return st;

        id<MTLBuffer> active[4] = {vb, ewb, dgb, arb};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 4, &any_priv);
        if (st != BM_OK) return st;

        const bm_mesh_mode eff = resolve_mode(ctx, any_priv, nv);
        if (eff == BM_MESH_CPU) {
            return bm_cpu_mesh_cotan_laplacian_f32(
                &topo->host, (const float *)vb.contents, (float *)ewb.contents,
                (float *)dgb.contents,
                arb != nil ? (float *)arb.contents : NULL, params, info);
        }

        st = check_ddg_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;
        const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                    ? params->cot_clamp
                                    : BM_MESH_DEFAULT_COT_CLAMP;
        const uint32_t req_t = params != NULL ? params->threads : 0u;

        pthread_mutex_lock(&ctx->lock);
        BmMeshScratch *sc = ctx->sync_scratch;
        if (!ensure_common_priv(sc, ctx->dev) ||
            !ensure_sh(sc, ctx->dev, MESH_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_MESH_HETERO) {
            const uint64_t key =
                shape_key_mesh(MESH_OP_COTAN, nv, topo->host.n_faces,
                               topo->host.nnz_off, arb != nil ? 1u : 0u, 0u);
            const double frac = hetero_choose_frac(ctx, MESH_OP_COTAN, key,
                                                   (double)nv, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_mesh_cotan_laplacian_f32(
                    &topo->host, (const float *)vb.contents,
                    (float *)ewb.contents, (float *)dgb.contents,
                    arb != nil ? (float *)arb.contents : NULL, params, info);
            }
            const uint64_t align = cacheline_step_u64(4u); // 32 verts = 128 B
            const uint32_t g_v = compute_aligned_gpu_count(nv, align, frac);
            if (g_v < nv) {
                uint32_t c_start = g_v;
                if ((topo->host.adj_ptr[g_v] & 31u) != 0u) {
                    const uint32_t base_e = topo->host.adj_ptr[g_v];
                    while (c_start < nv &&
                           (topo->host.adj_ptr[c_start] - base_e) < 32u) {
                        c_start++;
                    }
                }
                const int cal_wait =
                    want_hetero_cal_wait(ctx, MESH_OP_COTAN, key);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                enc_zero_u32(enc, lazy_cache_get(ctx), sc->_priv[MESH_SC_PRIV_ERR], 4u);
                uint32_t ng = 1u;
                enc_ddg_core(enc, lazy_cache_get(ctx), topo, vb, 0u, ewb, 0u, dgb, 0u,
                             arb, 0u, nil, 0u, nil, 0u, nil, 0u, nil, 0u, sc,
                             0u, g_v, cot_clamp, 0, info != NULL, &ng);
                enc_finalize(enc, lazy_cache_get(ctx), sc, 0u, ng, 0u, nil, 0u, 1);
                [enc endEncoding];

                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_sub = bm_cpu_now_ns();
                [cb commit];

                double cpu_a = 0.0, seam_a = 0.0;
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_mesh_cotan_range(
                    &topo->host, (const float *)vb.contents,
                    (float *)ewb.contents, (float *)dgb.contents,
                    arb != nil ? (float *)arb.contents : NULL, cot_clamp,
                    c_start, nv, req_t, info != NULL ? &cpu_a : NULL);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;

                uint64_t gns = 0ull, lns = 0ull;
                bm_status gst = wait_hetero_cb(ctx, cb, sig, t_sub, cpu_ns,
                                               &gns, &lns);
                mesh_sync_stat ss;
                memset(&ss, 0, sizeof ss);
                if (gst == BM_OK) {
                    memcpy(&ss,
                           (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents +
                               16u,
                           sizeof ss);
                    gst = err_code_to_status(ss.err_code);
                }
                bm_status sst = BM_OK;
                if (gst == BM_OK && cst == BM_OK && c_start > g_v) {
                    sst = bm_cpu_mesh_cotan_range(
                        &topo->host, (const float *)vb.contents,
                        (float *)ewb.contents, (float *)dgb.contents,
                        arb != nil ? (float *)arb.contents : NULL, cot_clamp,
                        g_v, c_start, req_t, info != NULL ? &seam_a : NULL);
                }
                bm_status fst = merge_err(merge_err(gst, cst), sst);
                const double tot_a = (double)ss.metric0 + cpu_a + seam_a;
                if (fst == BM_OK && info != NULL && !isfinite(tot_a)) {
                    fst = BM_ERR_NONFINITE;
                }
                if (fst == BM_OK) {
                    hetero_record(ctx, MESH_OP_COTAN, key, (double)g_v,
                                  (double)(nv - c_start), gns, cpu_ns, lns,
                                  sig == 0ull);
                    if (info != NULL) {
                        info->gpu_verts = g_v;
                        info->cpu_verts = nv - g_v;
                        info->energy = tot_a;
                        info->converged = 1;
                        info->gpu_ns = (double)gns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        // Pure GPU path.
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_priv[MESH_SC_PRIV_ERR], 4u);
        uint32_t ng = 1u;
        enc_ddg_core(enc, lazy_cache_get(ctx), topo, vb, 0u, ewb, 0u, dgb, 0u, arb, 0u,
                     nil, 0u, nil, 0u, nil, 0u, nil, 0u, sc, 0u, nv, cot_clamp,
                     0, info != NULL, &ng);
        enc_finalize(enc, lazy_cache_get(ctx), sc, 0u, ng, 0u, nil, 0u, 1);
        [enc endEncoding];

        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            mesh_sync_stat ss;
            memcpy(&ss,
                   (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents + 16u,
                   sizeof ss);
            st = err_code_to_status(ss.err_code);
            if (st == BM_OK && info != NULL) {
                info->gpu_verts = nv;
                info->energy = (double)ss.metric0;
                info->converged = 1;
                info->gpu_ns = gns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_mesh_curvature_f32(bm_gpu_mesh *ctx,
                                    const bm_gpu_mesh_topo *topo,
                                    void *verts_buf, void *area_buf,
                                    void *normals_buf, void *mean_curv_buf,
                                    void *gauss_curv_buf, void *laplacian_buf,
                                    const bm_mesh_params *params,
                                    bm_mesh_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_mesh_params_check(params, BM_MESH_FLAG_BOUNDARY_GAUSS_PI);
    if (st != BM_OK) return st;
    if (ctx == NULL || topo == NULL || topo->dev != ctx->dev) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)verts_buf;
        id<MTLBuffer> arb = (__bridge id<MTLBuffer>)area_buf;
        id<MTLBuffer> nmb = (__bridge id<MTLBuffer>)normals_buf;
        id<MTLBuffer> mhb = (__bridge id<MTLBuffer>)mean_curv_buf;
        id<MTLBuffer> gkb = (__bridge id<MTLBuffer>)gauss_curv_buf;
        id<MTLBuffer> lpb = (__bridge id<MTLBuffer>)laplacian_buf;

        if (arb == nil && nmb == nil && mhb == nil && gkb == nil &&
            lpb == nil) {
            return BM_ERR_ARG;
        }
        const uint32_t nv = topo->host.n_verts;
        const size_t v_b = (size_t)nv * 3u * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        if (!check_range(vb, 0u, v_b, 4u) ||
            (arb != nil && !check_range(arb, 0u, s_b, 4u)) ||
            (nmb != nil && !check_range(nmb, 0u, v_b, 4u)) ||
            (mhb != nil && !check_range(mhb, 0u, s_b, 4u)) ||
            (gkb != nil && !check_range(gkb, 0u, s_b, 4u)) ||
            (lpb != nil && !check_range(lpb, 0u, v_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[5] = {arb, nmb, mhb, gkb, lpb};
        size_t ooffs[5] = {0u, 0u, 0u, 0u, 0u};
        size_t olens[5] = {arb != nil ? s_b : 0u, nmb != nil ? v_b : 0u,
                           mhb != nil ? s_b : 0u, gkb != nil ? s_b : 0u,
                           lpb != nil ? v_b : 0u};
        id<MTLBuffer> ins[1] = {vb};
        size_t ioffs[1] = {0u};
        size_t ilens[1] = {v_b};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 5, ins, ioffs, ilens, 1);
        if (st != BM_OK) return st;

        id<MTLBuffer> active[6] = {vb, arb, nmb, mhb, gkb, lpb};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 6, &any_priv);
        if (st != BM_OK) return st;

        const bm_mesh_mode eff = resolve_mode(ctx, any_priv, nv);
        if (eff == BM_MESH_CPU) {
            return bm_cpu_mesh_curvature_f32(
                &topo->host, (const float *)vb.contents,
                arb != nil ? (float *)arb.contents : NULL,
                nmb != nil ? (float *)nmb.contents : NULL,
                mhb != nil ? (float *)mhb.contents : NULL,
                gkb != nil ? (float *)gkb.contents : NULL,
                lpb != nil ? (float *)lpb.contents : NULL, params, info);
        }

        st = check_ddg_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;
        const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                    ? params->cot_clamp
                                    : BM_MESH_DEFAULT_COT_CLAMP;
        const int bnd_pi =
            (params != NULL &&
             (params->flags & BM_MESH_FLAG_BOUNDARY_GAUSS_PI) != 0u);
        const uint32_t req_t = params != NULL ? params->threads : 0u;
        const uint32_t out_mask =
            (arb != nil ? 1u : 0u) | (nmb != nil ? 2u : 0u) |
            (mhb != nil ? 4u : 0u) | (gkb != nil ? 8u : 0u) |
            (lpb != nil ? 16u : 0u) | (bnd_pi ? 32u : 0u);

        pthread_mutex_lock(&ctx->lock);
        BmMeshScratch *sc = ctx->sync_scratch;
        if (!ensure_common_priv(sc, ctx->dev) ||
            !ensure_sh(sc, ctx->dev, MESH_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_MESH_HETERO) {
            const uint64_t key =
                shape_key_mesh(MESH_OP_CURV, nv, topo->host.n_faces,
                               topo->host.nnz_off, out_mask, 0u);
            const double frac = hetero_choose_frac(ctx, MESH_OP_CURV, key,
                                                   (double)nv, 0.62);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_mesh_curvature_f32(
                    &topo->host, (const float *)vb.contents,
                    arb != nil ? (float *)arb.contents : NULL,
                    nmb != nil ? (float *)nmb.contents : NULL,
                    mhb != nil ? (float *)mhb.contents : NULL,
                    gkb != nil ? (float *)gkb.contents : NULL,
                    lpb != nil ? (float *)lpb.contents : NULL, params, info);
            }
            // LCM of 4 B and 12 B strides = 32 vertices (128 B & 384 B).
            const uint64_t align = cacheline_step_u64(12u);
            const uint32_t g_v = compute_aligned_gpu_count(nv, align, frac);
            if (g_v < nv) {
                const int cal_wait =
                    want_hetero_cal_wait(ctx, MESH_OP_CURV, key);
                const int fast_noinfo = (info == NULL);
                if (fast_noinfo) {
                    uint32_t z = 0u;
                    memcpy((uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents + 48u,
                           &z, sizeof z);
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                if (fast_noinfo) {
                    enc_ddg_core_sherr(enc, lazy_cache_get(ctx), topo, vb, 0u, nil, 0u,
                                       nil, 0u, arb, 0u, nmb, 0u, mhb, 0u, gkb,
                                       0u, lpb, 0u, sc, 0u, g_v, cot_clamp,
                                       bnd_pi, sc->_sh[MESH_SC_SH_STAT], 48u);
                } else {
                    enc_zero_u32(enc, lazy_cache_get(ctx), sc->_priv[MESH_SC_PRIV_ERR],
                                 4u);
                    uint32_t ng = 1u;
                    enc_ddg_core(enc, lazy_cache_get(ctx), topo, vb, 0u, nil, 0u, nil,
                                 0u, arb, 0u, nmb, 0u, mhb, 0u, gkb, 0u, lpb,
                                 0u, sc, 0u, g_v, cot_clamp, bnd_pi, 1, &ng);
                    enc_finalize(enc, lazy_cache_get(ctx), sc, 0u, ng, 0u, nil, 0u, 1);
                }
                [enc endEncoding];

                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_sub = bm_cpu_now_ns();
                [cb commit];

                double cpu_a = 0.0, cpu_e = 0.0;
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_mesh_curvature_range(
                    &topo->host, (const float *)vb.contents,
                    arb != nil ? (float *)arb.contents : NULL,
                    nmb != nil ? (float *)nmb.contents : NULL,
                    mhb != nil ? (float *)mhb.contents : NULL,
                    gkb != nil ? (float *)gkb.contents : NULL,
                    lpb != nil ? (float *)lpb.contents : NULL, cot_clamp,
                    bnd_pi, g_v, nv, req_t, info != NULL ? &cpu_a : NULL,
                    info != NULL ? &cpu_e : NULL);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;

                uint64_t gns = 0ull, lns = 0ull;
                bm_status gst = wait_hetero_cb(ctx, cb, sig, t_sub, cpu_ns,
                                               &gns, &lns);
                mesh_sync_stat ss;
                memset(&ss, 0, sizeof ss);
                if (gst == BM_OK) {
                    if (fast_noinfo) {
                        uint32_t ec = 0u;
                        memcpy(&ec,
                               (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents +
                                   48u,
                               sizeof ec);
                        gst = err_code_to_status(ec);
                    } else {
                        memcpy(&ss,
                               (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents +
                                   16u,
                               sizeof ss);
                        gst = err_code_to_status(ss.err_code);
                    }
                }
                bm_status fst = merge_err(gst, cst);
                const double tot_a = (double)ss.metric0 + cpu_a;
                const double tot_e = (double)ss.metric1 + cpu_e;
                if (fst == BM_OK && info != NULL &&
                    (!isfinite(tot_a) || !isfinite(tot_e))) {
                    fst = BM_ERR_NONFINITE;
                }
                if (fst == BM_OK) {
                    hetero_record(ctx, MESH_OP_CURV, key, (double)g_v,
                                  (double)(nv - g_v), gns, cpu_ns, lns,
                                  sig == 0ull);
                    if (info != NULL) {
                        info->gpu_verts = g_v;
                        info->cpu_verts = nv - g_v;
                        info->energy = tot_a;
                        info->euler_integral = tot_e;
                        info->converged = 1;
                        info->gpu_ns = (double)gns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        // Pure GPU path.
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_priv[MESH_SC_PRIV_ERR], 4u);
        uint32_t ng = 1u;
        enc_ddg_core(enc, lazy_cache_get(ctx), topo, vb, 0u, nil, 0u, nil, 0u, arb, 0u,
                     nmb, 0u, mhb, 0u, gkb, 0u, lpb, 0u, sc, 0u, nv, cot_clamp,
                     bnd_pi, info != NULL, &ng);
        enc_finalize(enc, lazy_cache_get(ctx), sc, 0u, ng, 0u, nil, 0u, 1);
        [enc endEncoding];

        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            mesh_sync_stat ss;
            memcpy(&ss,
                   (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents + 16u,
                   sizeof ss);
            st = err_code_to_status(ss.err_code);
            if (st == BM_OK && info != NULL) {
                info->gpu_verts = nv;
                info->energy = (double)ss.metric0;
                info->euler_integral = (double)ss.metric1;
                info->converged = 1;
                info->gpu_ns = gns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_mesh_laplacian_spmv_f32(bm_gpu_mesh *ctx,
                                         const bm_gpu_mesh_topo *topo,
                                         void *edge_w_buf, void *diag_buf,
                                         void *area_buf, void *x_buf,
                                         void *y_out_buf,
                                         const bm_mesh_spmv_params *params,
                                         bm_mesh_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_mesh_spmv_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || topo == NULL || topo->dev != ctx->dev) return BM_ERR_ARG;

    const uint32_t ch =
        (params != NULL && params->channels != 0u) ? params->channels : 3u;
    const float alpha = params != NULL ? params->alpha : 0.0f;
    const float beta = params != NULL ? params->beta : 1.0f;
    const uint32_t req_t = params != NULL ? params->threads : 0u;

    @autoreleasepool {
        id<MTLBuffer> ewb = (__bridge id<MTLBuffer>)edge_w_buf;
        id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)diag_buf;
        id<MTLBuffer> arb = (__bridge id<MTLBuffer>)area_buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_out_buf;

        if (alpha != 0.0f && arb == nil) return BM_ERR_ARG;
        const uint32_t nv = topo->host.n_verts;
        const size_t x_b = (size_t)nv * ch * sizeof(float);
        const size_t w_b = (size_t)topo->host.nnz_off * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        if (!check_range(ewb, 0u, w_b, 4u) || !check_range(dgb, 0u, s_b, 4u) ||
            (arb != nil && !check_range(arb, 0u, s_b, 4u)) ||
            !check_range(xb, 0u, x_b, 4u) || !check_range(yb, 0u, x_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {yb};
        size_t ooffs[1] = {0u};
        size_t olens[1] = {x_b};
        id<MTLBuffer> ins[4] = {ewb, dgb, arb, xb};
        size_t ioffs[4] = {0u, 0u, 0u, 0u};
        size_t ilens[4] = {w_b, s_b, arb != nil ? s_b : 0u, x_b};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 1, ins, ioffs, ilens, 4);
        if (st != BM_OK) return st;

        id<MTLBuffer> active[5] = {ewb, dgb, arb, xb, yb};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 5, &any_priv);
        if (st != BM_OK) return st;

        const bm_mesh_mode eff = resolve_mode(ctx, any_priv, nv);
        if (eff == BM_MESH_CPU) {
            return bm_cpu_mesh_laplacian_spmv_f32(
                &topo->host, (const float *)ewb.contents,
                (const float *)dgb.contents,
                arb != nil ? (const float *)arb.contents : NULL,
                (const float *)xb.contents, (float *)yb.contents, params, info);
        }

        st = check_spmv_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        BmMeshScratch *sc = ctx->sync_scratch;
        if (!ensure_common_priv(sc, ctx->dev) ||
            !ensure_sh(sc, ctx->dev, MESH_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_MESH_HETERO) {
            const uint32_t ex = (ch << 1) | (alpha != 0.0f ? 1u : 0u);
            const uint64_t key =
                shape_key_mesh(MESH_OP_SPMV, nv, topo->host.n_faces,
                               topo->host.nnz_off, ex, 0u);
            const double frac = hetero_choose_frac(ctx, MESH_OP_SPMV, key,
                                                   (double)nv, 0.50);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_mesh_laplacian_spmv_f32(
                    &topo->host, (const float *)ewb.contents,
                    (const float *)dgb.contents,
                    arb != nil ? (const float *)arb.contents : NULL,
                    (const float *)xb.contents, (float *)yb.contents, params,
                    info);
            }
            const uint64_t align = cacheline_step_u64((uint64_t)ch * 4ull);
            const uint32_t g_v = compute_aligned_gpu_count(nv, align, frac);
            if (g_v < nv) {
                const int cal_wait =
                    want_hetero_cal_wait(ctx, MESH_OP_SPMV, key);
                uint32_t z = 0u;
                memcpy((uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents + 48u, &z,
                       sizeof z);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                enc_spmv_core_ex(enc, lazy_cache_get(ctx), topo, ewb, 0u, dgb, 0u, arb,
                                 0u, xb, 0u, yb, 0u, sc->_sh[MESH_SC_SH_STAT],
                                 48u, 0u, g_v, ch, alpha, beta);
                [enc endEncoding];

                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_sub = bm_cpu_now_ns();
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_mesh_spmv_range(
                    &topo->host, (const float *)ewb.contents,
                    (const float *)dgb.contents,
                    arb != nil ? (const float *)arb.contents : NULL,
                    (const float *)xb.contents, (float *)yb.contents, ch, alpha,
                    beta, g_v, nv, req_t);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;

                uint64_t gns = 0ull, lns = 0ull;
                bm_status gst = wait_hetero_cb(ctx, cb, sig, t_sub, cpu_ns,
                                               &gns, &lns);
                if (gst == BM_OK) {
                    uint32_t ec = 0u;
                    memcpy(&ec,
                           (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents +
                               48u,
                           sizeof ec);
                    gst = err_code_to_status(ec);
                }
                bm_status fst = merge_err(gst, cst);
                if (fst == BM_OK) {
                    hetero_record(ctx, MESH_OP_SPMV, key, (double)g_v,
                                  (double)(nv - g_v), gns, cpu_ns, lns,
                                  sig == 0ull);
                    if (info != NULL) {
                        info->gpu_verts = g_v;
                        info->cpu_verts = nv - g_v;
                        info->converged = 1;
                        info->gpu_ns = (double)gns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        // Pure GPU path (single-dispatch direct shared err_flag).
        uint32_t z_gpu = 0u;
        memcpy((uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents + 48u, &z_gpu,
               sizeof z_gpu);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_spmv_core_ex(enc, lazy_cache_get(ctx), topo, ewb, 0u, dgb, 0u, arb, 0u, xb,
                         0u, yb, 0u, sc->_sh[MESH_SC_SH_STAT], 48u, 0u, nv, ch,
                         alpha, beta);
        [enc endEncoding];

        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            uint32_t ec = 0u;
            memcpy(&ec,
                   (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents + 48u,
                   sizeof ec);
            st = err_code_to_status(ec);
            if (st == BM_OK && info != NULL) {
                info->gpu_verts = nv;
                info->converged = 1;
                info->gpu_ns = gns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_mesh_smooth_f32(bm_gpu_mesh *ctx, const bm_gpu_mesh_topo *topo,
                                 void *verts_in_buf, void *edge_w_buf,
                                 void *diag_buf, void *area_buf,
                                 void *fixed_buf, void *x_pin_buf,
                                 void *verts_out_buf,
                                 const bm_mesh_smooth_params *params,
                                 bm_mesh_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_mesh_smooth_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || topo == NULL || topo->dev != ctx->dev) return BM_ERR_ARG;

    const bm_mesh_smooth_method method =
        params != NULL ? params->method : BM_MESH_SMOOTH_TAUBIN;

    @autoreleasepool {
        id<MTLBuffer> vinb = (__bridge id<MTLBuffer>)verts_in_buf;
        id<MTLBuffer> ewb = (__bridge id<MTLBuffer>)edge_w_buf;
        id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)diag_buf;
        id<MTLBuffer> arb = (__bridge id<MTLBuffer>)area_buf;
        id<MTLBuffer> fxb = (__bridge id<MTLBuffer>)fixed_buf;
        id<MTLBuffer> xpb = (__bridge id<MTLBuffer>)x_pin_buf;
        id<MTLBuffer> voutb = (__bridge id<MTLBuffer>)verts_out_buf;

        if (xpb != nil && fxb == nil) return BM_ERR_ARG;
        const int have_w = (ewb != nil || dgb != nil ||
                            (method == BM_MESH_SMOOTH_IMPLICIT && arb != nil));
        if (have_w &&
            (ewb == nil || dgb == nil ||
             (method == BM_MESH_SMOOTH_IMPLICIT && arb == nil))) {
            return BM_ERR_ARG;
        }
        const uint32_t nv = topo->host.n_verts;
        const size_t v_b = (size_t)nv * 3u * sizeof(float);
        const size_t w_b = (size_t)topo->host.nnz_off * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        if (!check_range(vinb, 0u, v_b, 4u) ||
            (ewb != nil && !check_range(ewb, 0u, w_b, 4u)) ||
            (dgb != nil && !check_range(dgb, 0u, s_b, 4u)) ||
            (arb != nil && !check_range(arb, 0u, s_b, 4u)) ||
            (fxb != nil && !check_range(fxb, 0u, (size_t)nv, 1u)) ||
            (xpb != nil && !check_range(xpb, 0u, v_b, 4u)) ||
            !check_range(voutb, 0u, v_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {voutb};
        size_t ooffs[1] = {0u};
        size_t olens[1] = {v_b};
        id<MTLBuffer> ins[6] = {vinb, ewb, dgb, arb, fxb, xpb};
        size_t ioffs[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        size_t ilens[6] = {v_b,
                           ewb != nil ? w_b : 0u,
                           dgb != nil ? s_b : 0u,
                           arb != nil ? s_b : 0u,
                           fxb != nil ? (size_t)nv : 0u,
                           xpb != nil ? v_b : 0u};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 1, ins, ioffs, ilens, 6);
        if (st != BM_OK) return st;

        id<MTLBuffer> active[7] = {vinb, ewb, dgb, arb, fxb, xpb, voutb};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 7, &any_priv);
        if (st != BM_OK) return st;

        const bm_mesh_mode eff = resolve_mode(ctx, any_priv, nv);
        if (eff == BM_MESH_CPU) {
            return bm_cpu_mesh_smooth_f32(
                &topo->host, (const float *)vinb.contents,
                ewb != nil ? (const float *)ewb.contents : NULL,
                dgb != nil ? (const float *)dgb.contents : NULL,
                arb != nil ? (const float *)arb.contents : NULL,
                fxb != nil ? (const uint8_t *)fxb.contents : NULL,
                xpb != nil ? (const float *)xpb.contents : NULL,
                (float *)voutb.contents, params, info);
        }

        st = check_smooth_psos(lazy_cache_get(ctx), method);
        if (st != BM_OK) return st;

        const uint32_t req_t = params != NULL ? params->threads : 0u;
        const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                    ? params->cot_clamp
                                    : BM_MESH_DEFAULT_COT_CLAMP;

        pthread_mutex_lock(&ctx->lock);
        BmMeshScratch *sc = ctx->sync_scratch;
        int ok = ensure_common_priv(sc, ctx->dev) &&
                 ensure_sh(sc, ctx->dev, MESH_SC_SH_STAT, 64u) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W1, v_b);
        if (!have_w) {
            ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_EW, w_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_DG, s_b);
            if (method == BM_MESH_SMOOTH_IMPLICIT) {
                ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_AR, s_b);
            }
        }
        if (method == BM_MESH_SMOOTH_IMPLICIT) {
            ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W2, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W3, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W4, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W5, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W6, v_b);
        }
        if (!ok) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_MESH_HETERO) {
            const uint32_t n_iters =
                (params != NULL && params->n_iters > 0u)
                    ? params->n_iters
                    : (method == BM_MESH_SMOOTH_TAUBIN ? 10u : 1u);
            const uint32_t max_pcg =
                (params != NULL && params->max_pcg_iters > 0u)
                    ? params->max_pcg_iters
                    : 100u;
            const uint32_t ex1 =
                ((uint32_t)method << 24) | (have_w ? 1u << 23 : 0u) |
                (fxb != nil ? 1u << 22 : 0u) | (n_iters & 0xffffu);
            const uint32_t ex2 =
                (method == BM_MESH_SMOOTH_IMPLICIT ? max_pcg : 0u) ^
                (params != NULL ? params->flags << 16 : 0u);
            const uint64_t key =
                shape_key_mesh(MESH_OP_SMOOTH, nv, topo->host.n_faces,
                               topo->host.nnz_off, ex1, ex2);
            const double frac = hetero_choose_frac(ctx, MESH_OP_SMOOTH, key,
                                                   (double)nv, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_mesh_smooth_f32(
                    &topo->host, (const float *)vinb.contents,
                    ewb != nil ? (const float *)ewb.contents : NULL,
                    dgb != nil ? (const float *)dgb.contents : NULL,
                    arb != nil ? (const float *)arb.contents : NULL,
                    fxb != nil ? (const uint8_t *)fxb.contents : NULL,
                    xpb != nil ? (const float *)xpb.contents : NULL,
                    (float *)voutb.contents, params, info);
            }
            const uint64_t align = cacheline_step_u64(12u); // 32 verts
            const uint32_t g_v = compute_aligned_gpu_count(nv, align, frac);
            if (g_v < nv) {
                // Pre-allocate shared buffers needed by hetero split BEFORE any CB.
                int sh_ok = ensure_sh(sc, ctx->dev, MESH_SC_SH_HET1, v_b);
                if (method == BM_MESH_SMOOTH_IMPLICIT && n_iters > 1u) {
                    sh_ok = sh_ok &&
                            ensure_sh(sc, ctx->dev, MESH_SC_SH_HET5, v_b);
                }
                if (!have_w) {
                    sh_ok = sh_ok &&
                            ensure_sh(sc, ctx->dev, MESH_SC_SH_HET2, w_b) &&
                            ensure_sh(sc, ctx->dev, MESH_SC_SH_HET3, s_b);
                    if (method == BM_MESH_SMOOTH_IMPLICIT) {
                        sh_ok =
                            sh_ok &&
                            ensure_sh(sc, ctx->dev, MESH_SC_SH_HET4, s_b);
                    }
                }
                if (!sh_ok) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLBuffer> use_ew =
                    have_w ? ewb : sc->_sh[MESH_SC_SH_HET2];
                id<MTLBuffer> use_dg =
                    have_w ? dgb : sc->_sh[MESH_SC_SH_HET3];
                id<MTLBuffer> use_ar =
                    have_w ? arb
                           : (method == BM_MESH_SMOOTH_IMPLICIT
                                  ? sc->_sh[MESH_SC_SH_HET4]
                                  : nil);
                if (!have_w) {
                    st = bm_cpu_mesh_cotan_range(
                        &topo->host, (const float *)vinb.contents,
                        (float *)use_ew.contents, (float *)use_dg.contents,
                        use_ar != nil ? (float *)use_ar.contents : NULL,
                        cot_clamp, 0u, nv, req_t, NULL);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                }

                const int cal_wait =
                    want_hetero_cal_wait(ctx, MESH_OP_SMOOTH, key);
                if (method == BM_MESH_SMOOTH_TAUBIN) {
                    const float lam =
                        (params != NULL && params->lambda != 0.0f)
                            ? params->lambda
                            : 0.5f;
                    const float mu =
                        (params != NULL && params->mu != 0.0f) ? params->mu
                                                               : -0.53f;
                    id<MTLBuffer> tmpb = sc->_sh[MESH_SC_SH_HET1];
                    memcpy(voutb.contents, vinb.contents, v_b);
                    if (fxb != nil && xpb != nil) {
                        const uint8_t *fxp = (const uint8_t *)fxb.contents;
                        const float *xpp = (const float *)xpb.contents;
                        float *vop = (float *)voutb.contents;
                        for (uint32_t i = 0u; i < nv; i++) {
                            if (fxp[i] != 0u) {
                                const size_t o = 3u * (size_t)i;
                                if (!isfinite(xpp[o]) ||
                                    !isfinite(xpp[o + 1u]) ||
                                    !isfinite(xpp[o + 2u])) {
                                    pthread_mutex_unlock(&ctx->lock);
                                    return BM_ERR_NONFINITE;
                                }
                                vop[o] = xpp[o];
                                vop[o + 1u] = xpp[o + 1u];
                                vop[o + 2u] = xpp[o + 2u];
                            }
                        }
                    }
                    uint64_t gns_tot = 0ull, cpu_tot = 0ull, lns_last = 0ull;
                    int any_wait_ts = 0;
                    bm_status fst = BM_OK;
                    for (uint32_t k = 0u; k < n_iters && fst == BM_OK; k++) {
                        for (int sub = 0; sub < 2 && fst == BM_OK; sub++) {
                            id<MTLBuffer> srcb = (sub == 0) ? voutb : tmpb;
                            id<MTLBuffer> dstb = (sub == 0) ? tmpb : voutb;
                            const float step = (sub == 0) ? lam : mu;
                            id<MTLCommandBuffer> cb =
                                [ctx->queue commandBuffer];
                            if (cb == nil) {
                                fst = BM_ERR_METAL;
                                break;
                            }
                            id<MTLComputeCommandEncoder> enc =
                                [cb computeCommandEncoder];
                            if (enc == nil) {
                                fst = BM_ERR_METAL;
                                break;
                            }
                            enc_zero_u32(enc, lazy_cache_get(ctx),
                                         sc->_priv[MESH_SC_PRIV_ERR], 4u);
                            enc_taubin_step(enc, lazy_cache_get(ctx), topo, use_ew, 0u,
                                            use_dg, 0u, fxb, 0u, srcb, 0u, dstb,
                                            0u, sc, 0u, g_v, step);
                            enc_finalize(enc, lazy_cache_get(ctx), sc, 2u, 1u, n_iters,
                                         nil, 0u, 1);
                            [enc endEncoding];

                            const uint64_t sig =
                                (cal_wait || info != NULL) ? 0ull
                                                           : ++ctx->signal;
                            if (sig == 0ull) any_wait_ts = 1;
                            if (sig != 0ull) {
                                [cb encodeSignalEvent:ctx->event value:sig];
                            }
                            const uint64_t t_sub = bm_cpu_now_ns();
                            [cb commit];

                            const uint64_t t_c0 = bm_cpu_now_ns();
                            bm_status cst = bm_cpu_mesh_taubin_step_range(
                                &topo->host, (const float *)use_ew.contents,
                                (const float *)use_dg.contents,
                                fxb != nil ? (const uint8_t *)fxb.contents
                                           : NULL,
                                (const float *)srcb.contents,
                                (float *)dstb.contents, step, g_v, nv, req_t);
                            const uint64_t cns = bm_cpu_now_ns() - t_c0;
                            cpu_tot += cns;

                            uint64_t gns = 0ull, lns = 0ull;
                            bm_status gst = wait_hetero_cb(ctx, cb, sig, t_sub,
                                                           cns, &gns, &lns);
                            gns_tot += gns;
                            lns_last = lns;
                            if (gst == BM_OK) {
                                mesh_sync_stat ss;
                                memcpy(&ss,
                                       (const uint8_t *)sc->_sh[MESH_SC_SH_STAT]
                                               .contents +
                                           16u,
                                       sizeof ss);
                                gst = err_code_to_status(ss.err_code);
                            }
                            fst = merge_err(gst, cst);
                        }
                    }
                    if (fst == BM_OK) {
                        hetero_record(ctx, MESH_OP_SMOOTH, key,
                                      (double)g_v * (double)(2u * n_iters),
                                      (double)(nv - g_v) *
                                          (double)(2u * n_iters),
                                      gns_tot, cpu_tot, lns_last, any_wait_ts);
                        if (info != NULL) {
                            info->iters = n_iters;
                            info->converged = 1;
                            info->gpu_verts = g_v;
                            info->cpu_verts = nv - g_v;
                            info->gpu_ns = (double)gns_tot;
                        }
                    }
                    pthread_mutex_unlock(&ctx->lock);
                    return fst;
                } else {
                    // IMPLICIT HETERO: concurrent GPU+CPU RHS assembly into
                    // shared SH_HET1 followed by single-CB GPU PCG per step.
                    const float dt =
                        (params != NULL && params->dt > 0.0f) ? params->dt
                                                              : 1.0e-3f;
                    const double rtol = (params != NULL && params->pcg_rtol > 0.0)
                                            ? params->pcg_rtol
                                            : 1.0e-5;
                    const int fixed_it =
                        (params != NULL &&
                         (params->flags & BM_MESH_FLAG_PCG_FIXED_ITERS) != 0u);
                    id<MTLBuffer> rhsb = sc->_sh[MESH_SC_SH_HET1];
                    id<MTLBuffer> ro = lazy_cache_get(ctx)->ro_dummy;
                    uint64_t gns_rhs_tot = 0ull, gns_pcg_tot = 0ull;
                    uint64_t cpu_tot = 0ull, lns_last = 0ull;
                    int any_wait_ts = 0;
                    uint32_t tot_pcg = 0u;
                    int all_conv = 1;
                    double last_res = 0.0;
                    bm_status fst = BM_OK;

                    for (uint32_t s = 0u; s < n_iters && fst == BM_OK; s++) {
                        id<MTLBuffer> srcb =
                            (s == 0u) ? vinb : sc->_sh[MESH_SC_SH_HET5];
                        if (s > 0u) {
                            memcpy(sc->_sh[MESH_SC_SH_HET5].contents,
                                   voutb.contents, v_b);
                        }
                        // CB1: GPU RHS [0, g_v) concurrent with CPU RHS [g_v, nv)
                        id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                        if (cb1 == nil) {
                            fst = BM_ERR_METAL;
                            break;
                        }
                        id<MTLComputeCommandEncoder> enc1 =
                            [cb1 computeCommandEncoder];
                        if (enc1 == nil) {
                            fst = BM_ERR_METAL;
                            break;
                        }
                        enc_zero_u32(enc1, lazy_cache_get(ctx),
                                     sc->_priv[MESH_SC_PRIV_ERR], 4u);
                        gpu_mesh_imp_rhs_p rp;
                        memset(&rp, 0, sizeof rp);
                        rp.v_start = 0u;
                        rp.v_count = g_v;
                        rp.n_verts = nv;
                        rp.has_fixed = fxb != nil ? 1u : 0u;
                        rp.has_xpin = xpb != nil ? 1u : 0u;
                        rp.dt = dt;
                        [enc1 setComputePipelineState:lazy_cache_get(ctx)->imp_build_rhs];
                        [enc1 setBuffer:topo->adj_ptr_b offset:0u atIndex:0u];
                        [enc1 setBuffer:topo->adj_col_b offset:0u atIndex:1u];
                        [enc1 setBuffer:srcb offset:0u atIndex:2u];
                        [enc1 setBuffer:use_ew offset:0u atIndex:3u];
                        [enc1 setBuffer:use_ar offset:0u atIndex:4u];
                        [enc1 setBuffer:(fxb != nil ? fxb : ro) offset:0u atIndex:5u];
                        [enc1 setBuffer:(xpb != nil ? xpb : ro) offset:0u atIndex:6u];
                        [enc1 setBuffer:rhsb offset:0u atIndex:7u];
                        [enc1 setBuffer:voutb offset:0u atIndex:8u];
                        [enc1 setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:9u];
                        [enc1 setBytes:&rp length:sizeof rp atIndex:10u];
                        const uint32_t ntg_g = (g_v + MESH_TG - 1u) / MESH_TG;
                        [enc1 dispatchThreadgroups:MTLSizeMake(ntg_g > 0u ? ntg_g : 1u, 1u, 1u)
                             threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
                        enc_finalize(enc1, lazy_cache_get(ctx), sc, 1u, 1u, 0u, nil, 0u,
                                     1);
                        [enc1 endEncoding];

                        const uint64_t sig =
                            (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                        if (sig == 0ull) any_wait_ts = 1;
                        if (sig != 0ull) {
                            [cb1 encodeSignalEvent:ctx->event value:sig];
                        }
                        const uint64_t t_sub = bm_cpu_now_ns();
                        [cb1 commit];

                        const uint64_t t_c0 = bm_cpu_now_ns();
                        bm_status cst = bm_cpu_mesh_implicit_rhs_range(
                            &topo->host, (const float *)srcb.contents,
                            (const float *)use_ew.contents,
                            (const float *)use_ar.contents,
                            fxb != nil ? (const uint8_t *)fxb.contents : NULL,
                            xpb != nil ? (const float *)xpb.contents : NULL,
                            (float *)rhsb.contents, (float *)voutb.contents, dt,
                            g_v, nv, req_t);
                        const uint64_t cns = bm_cpu_now_ns() - t_c0;
                        cpu_tot += cns;

                        uint64_t gns1 = 0ull, lns1 = 0ull;
                        bm_status gst1 = wait_hetero_cb(ctx, cb1, sig, t_sub,
                                                        cns, &gns1, &lns1);
                        gns_rhs_tot += gns1;
                        lns_last = lns1;
                        if (gst1 == BM_OK) {
                            mesh_sync_stat ss1;
                            memcpy(&ss1,
                                   (const uint8_t *)sc->_sh[MESH_SC_SH_STAT]
                                           .contents +
                                       16u,
                                   sizeof ss1);
                            gst1 = err_code_to_status(ss1.err_code);
                        }
                        fst = merge_err(gst1, cst);
                        if (fst != BM_OK) break;

                        // CB2: Single-CB GPU 3-channel PCG solve.
                        id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                        if (cb2 == nil) {
                            fst = BM_ERR_METAL;
                            break;
                        }
                        id<MTLComputeCommandEncoder> enc2 =
                            [cb2 computeCommandEncoder];
                        if (enc2 == nil) {
                            fst = BM_ERR_METAL;
                            break;
                        }
                        enc_zero_u32(enc2, lazy_cache_get(ctx),
                                     sc->_priv[MESH_SC_PRIV_ERR], 4u);
                        enc_pcg_core(enc2, lazy_cache_get(ctx), topo, use_ew, 0u, use_dg,
                                     0u, use_ar, 0u, fxb, 0u, rhsb, 0u, voutb,
                                     0u, sc, 3u, 1.0f, dt, UINT32_MAX, 0u,
                                     max_pcg, rtol, fixed_it, 0);
                        enc_finalize(enc2, lazy_cache_get(ctx), sc, 3u, 1u, 0u, nil, 0u,
                                     1);
                        [enc2 endEncoding];
                        double gns2 = 0.0;
                        fst = commit_and_wait_locked(
                            ctx, cb2, 0, info != NULL ? &gns2 : NULL);
                        gns_pcg_tot += (uint64_t)llround(gns2);
                        if (fst == BM_OK) {
                            mesh_sync_stat ss2;
                            memcpy(&ss2,
                                   (const uint8_t *)sc->_sh[MESH_SC_SH_STAT]
                                           .contents +
                                       16u,
                                   sizeof ss2);
                            fst = err_code_to_status(ss2.err_code);
                            tot_pcg += ss2.iters;
                            all_conv = all_conv && (ss2.converged != 0u);
                            last_res = (double)ss2.metric1;
                            if (fst == BM_OK && !isfinite(last_res)) {
                                fst = BM_ERR_NONFINITE;
                            }
                        }
                    }
                    if (fst == BM_OK) {
                        hetero_record(ctx, MESH_OP_SMOOTH, key,
                                      (double)g_v * (double)n_iters,
                                      (double)(nv - g_v) * (double)n_iters,
                                      gns_rhs_tot, cpu_tot, lns_last,
                                      any_wait_ts);
                        if (info != NULL) {
                            info->iters = tot_pcg;
                            info->converged = all_conv;
                            info->rel_residual = last_res;
                            info->gpu_verts = g_v;
                            info->cpu_verts = nv - g_v;
                            info->gpu_ns = (double)(gns_rhs_tot + gns_pcg_tot);
                        }
                    }
                    pthread_mutex_unlock(&ctx->lock);
                    return fst;
                }
            }
        }

        // Pure GPU single-CB path.
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_smooth_core(enc, lazy_cache_get(ctx), topo, vinb, 0u, ewb, 0u, dgb, 0u, arb,
                        0u, fxb, 0u, xpb, 0u, voutb, 0u, nil, 0u, 1, sc,
                        params);
        [enc endEncoding];

        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            mesh_sync_stat ss;
            memcpy(&ss,
                   (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents + 16u,
                   sizeof ss);
            st = err_code_to_status(ss.err_code);
            if (st == BM_OK && info != NULL) {
                info->iters = ss.iters;
                info->converged = ss.converged != 0u ? 1 : 0;
                info->rel_residual = (double)ss.metric1;
                info->gpu_verts = nv;
                info->gpu_ns = gns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_mesh_geodesic_heat_f32(bm_gpu_mesh *ctx,
                                        const bm_gpu_mesh_topo *topo,
                                        void *verts_buf, void *edge_w_buf,
                                        void *diag_buf, void *area_buf,
                                        uint32_t n_sources, void *sources_buf,
                                        void *dist_out_buf,
                                        const bm_mesh_geodesic_params *params,
                                        bm_mesh_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_mesh_geodesic_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || topo == NULL || topo->dev != ctx->dev) return BM_ERR_ARG;
    const uint32_t nv = topo->host.n_verts;
    if (n_sources < 1u || n_sources > nv) return BM_ERR_RANGE;

    @autoreleasepool {
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)verts_buf;
        id<MTLBuffer> ewb = (__bridge id<MTLBuffer>)edge_w_buf;
        id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)diag_buf;
        id<MTLBuffer> arb = (__bridge id<MTLBuffer>)area_buf;
        id<MTLBuffer> srcb = (__bridge id<MTLBuffer>)sources_buf;
        id<MTLBuffer> distb = (__bridge id<MTLBuffer>)dist_out_buf;

        const int have_w = (ewb != nil || dgb != nil || arb != nil);
        if (have_w && (ewb == nil || dgb == nil || arb == nil)) {
            return BM_ERR_ARG;
        }
        const uint32_t nf = topo->host.n_faces;
        const size_t v_b = (size_t)nv * 3u * sizeof(float);
        const size_t w_b = (size_t)topo->host.nnz_off * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        const size_t src_b = (size_t)n_sources * sizeof(uint32_t);
        const size_t fg_b = (size_t)nf * 3u * sizeof(float);
        if (!check_range(vb, 0u, v_b, 4u) ||
            (ewb != nil && !check_range(ewb, 0u, w_b, 4u)) ||
            (dgb != nil && !check_range(dgb, 0u, s_b, 4u)) ||
            (arb != nil && !check_range(arb, 0u, s_b, 4u)) ||
            !check_range(srcb, 0u, src_b, 4u) ||
            !check_range(distb, 0u, s_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {distb};
        size_t ooffs[1] = {0u};
        size_t olens[1] = {s_b};
        id<MTLBuffer> ins[5] = {vb, ewb, dgb, arb, srcb};
        size_t ioffs[5] = {0u, 0u, 0u, 0u, 0u};
        size_t ilens[5] = {v_b, ewb != nil ? w_b : 0u, dgb != nil ? s_b : 0u,
                           arb != nil ? s_b : 0u, src_b};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 1, ins, ioffs, ilens, 5);
        if (st != BM_OK) return st;

        id<MTLBuffer> active[6] = {vb, ewb, dgb, arb, srcb, distb};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 6, &any_priv);
        if (st != BM_OK) return st;

        const bm_mesh_mode eff = resolve_mode(ctx, any_priv, nv);
        if (eff == BM_MESH_CPU) {
            return bm_cpu_mesh_geodesic_heat_f32(
                &topo->host, (const float *)vb.contents,
                ewb != nil ? (const float *)ewb.contents : NULL,
                dgb != nil ? (const float *)dgb.contents : NULL,
                arb != nil ? (const float *)arb.contents : NULL, n_sources,
                (const uint32_t *)srcb.contents, (float *)distb.contents,
                params, info);
        }

        st = check_geo_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;
        const uint32_t req_t = params != NULL ? params->threads : 0u;
        const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                    ? params->cot_clamp
                                    : BM_MESH_DEFAULT_COT_CLAMP;
        const float t_scale = (params != NULL && params->time_scale > 0.0f)
                                  ? params->time_scale
                                  : 1.0f;
        const float explicit_dt =
            (params != NULL && params->dt > 0.0f) ? params->dt : 0.0f;
        const float p_reg = params != NULL ? params->poisson_reg : 0.0f;
        const uint32_t max_heat =
            (params != NULL && params->max_heat_iters > 0u)
                ? params->max_heat_iters
                : 100u;
        const uint32_t max_pois =
            (params != NULL && params->max_poisson_iters > 0u)
                ? params->max_poisson_iters
                : 500u;
        const double rtol =
            (params != NULL && params->rtol > 0.0) ? params->rtol : 1.0e-5;
        const int fixed_it =
            (params != NULL &&
             (params->flags & BM_MESH_FLAG_PCG_FIXED_ITERS) != 0u);

        pthread_mutex_lock(&ctx->lock);
        BmMeshScratch *sc = ctx->sync_scratch;
        const size_t w2_b = fg_b > s_b ? fg_b : s_b;
        int ok = ensure_common_priv(sc, ctx->dev) &&
                 ensure_sh(sc, ctx->dev, MESH_SC_SH_STAT, 64u) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W1, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W2, w2_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W3, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W4, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W5, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W6, s_b);
        if (!have_w) {
            ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_EW, w_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_DG, s_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_AR, s_b);
        }
        if (!ok) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_MESH_HETERO) {
            const uint32_t ex1 = (have_w ? 1u : 0u) |
                                 (p_reg > 0.0f ? 2u : 0u) |
                                 (explicit_dt > 0.0f ? 4u : 0u) |
                                 (fixed_it ? 8u : 0u) | (n_sources << 8);
            const uint32_t ex2 = (max_heat << 16) ^ max_pois;
            const uint64_t key =
                shape_key_mesh(MESH_OP_GEO, nv, nf, topo->host.nnz_off, ex1,
                               ex2);
            const double frac = hetero_choose_frac(ctx, MESH_OP_GEO, key,
                                                   (double)nv, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_mesh_geodesic_heat_f32(
                    &topo->host, (const float *)vb.contents,
                    ewb != nil ? (const float *)ewb.contents : NULL,
                    dgb != nil ? (const float *)dgb.contents : NULL,
                    arb != nil ? (const float *)arb.contents : NULL, n_sources,
                    (const uint32_t *)srcb.contents, (float *)distb.contents,
                    params, info);
            }
            const uint64_t align = cacheline_step_u64(4u); // 32 verts = 128 B
            const uint32_t g_v = compute_aligned_gpu_count(nv, align, frac);
            if (g_v < nv) {
                // Validate sources on host up front before CB1.
                const uint32_t *sp = (const uint32_t *)srcb.contents;
                for (uint32_t k = 0u; k < n_sources; k++) {
                    if (sp[k] >= nv) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_RANGE;
                    }
                }
                if (!ensure_sh(sc, ctx->dev, MESH_SC_SH_HET1, fg_b) ||
                    !ensure_sh(sc, ctx->dev, MESH_SC_SH_HET2, s_b)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLBuffer> fg_sh = sc->_sh[MESH_SC_SH_HET1];
                id<MTLBuffer> rhs_sh = sc->_sh[MESH_SC_SH_HET2];

                const uint32_t ng_v = red_groups_for(nv);
                const uint32_t ntg_f = (nf + MESH_TG - 1u) / MESH_TG;
                const uint32_t ntg_v = (nv + MESH_TG - 1u) / MESH_TG;
                gpu_mesh_geo_p gp;
                memset(&gp, 0, sizeof gp);
                gp.n_verts = nv;
                gp.n_faces = nf;
                gp.nnz_off = topo->host.nnz_off;
                gp.n_sources = n_sources;
                gp.v_start = 0u;
                gp.v_count = g_v;
                gp.pin_mode = (p_reg == 0.0f) ? 1u : 0u;
                gp.n_groups = ng_v;
                gp.time_scale = t_scale;
                gp.explicit_dt = explicit_dt;
                gp.cot_clamp = cot_clamp;

                // CB1: optional DDG + Stage 1 heat PCG + Stage 2a face_grad -> fg_sh
                id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                if (cb1 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
                if (enc1 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                enc_zero_u32(enc1, lazy_cache_get(ctx), sc->_priv[MESH_SC_PRIV_ERR], 4u);
                id<MTLBuffer> use_ew =
                    have_w ? ewb : sc->_priv[MESH_SC_PRIV_EW];
                id<MTLBuffer> use_dg =
                    have_w ? dgb : sc->_priv[MESH_SC_PRIV_DG];
                id<MTLBuffer> use_ar =
                    have_w ? arb : sc->_priv[MESH_SC_PRIV_AR];
                if (!have_w) {
                    enc_ddg_core(enc1, lazy_cache_get(ctx), topo, vb, 0u, use_ew, 0u,
                                 use_dg, 0u, use_ar, 0u, nil, 0u, nil, 0u, nil,
                                 0u, nil, 0u, sc, 0u, nv, cot_clamp, 0, 0,
                                 NULL);
                }
                id<MTLBuffer> u_b = sc->_priv[MESH_SC_PRIV_W6];
                id<MTLBuffer> rhs_p = sc->_priv[MESH_SC_PRIV_W1];
                enc_zero_f32(enc1, lazy_cache_get(ctx), u_b, 0u, nv);
                enc_zero_f32(enc1, lazy_cache_get(ctx), rhs_p, 0u, nv);
                if (explicit_dt <= 0.0f) {
                    [enc1 setComputePipelineState:lazy_cache_get(ctx)->geo_hmean_part];
                    [enc1 setBuffer:topo->adj_ptr_b offset:0u atIndex:0u];
                    [enc1 setBuffer:topo->adj_col_b offset:0u atIndex:1u];
                    [enc1 setBuffer:vb offset:0u atIndex:2u];
                    [enc1 setBuffer:sc->_priv[MESH_SC_PRIV_PARTA] offset:0u atIndex:3u];
                    [enc1 setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:4u];
                    [enc1 setBytes:&gp length:sizeof gp atIndex:5u];
                    [enc1 dispatchThreadgroups:MTLSizeMake(ng_v, 1u, 1u)
                         threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
                }
                [enc1 setComputePipelineState:lazy_cache_get(ctx)->geo_prep_heat];
                [enc1 setBuffer:sc->_priv[MESH_SC_PRIV_PARTA] offset:0u atIndex:0u];
                [enc1 setBuffer:srcb offset:0u atIndex:1u];
                [enc1 setBuffer:use_ar offset:0u atIndex:2u];
                [enc1 setBuffer:use_dg offset:0u atIndex:3u];
                [enc1 setBuffer:rhs_p offset:0u atIndex:4u];
                [enc1 setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:5u];
                [enc1 setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:6u];
                [enc1 setBytes:&gp length:sizeof gp atIndex:7u];
                [enc1 dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                     threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
                enc_pcg_core(enc1, lazy_cache_get(ctx), topo, use_ew, 0u, use_dg, 0u,
                             use_ar, 0u, nil, 0u, rhs_p, 0u, u_b, 0u, sc, 1u,
                             1.0f, 1.0f, UINT32_MAX, 1u, max_heat, rtol,
                             fixed_it, 0);
                [enc1 setComputePipelineState:lazy_cache_get(ctx)->geo_save_heat];
                [enc1 setBuffer:sc->_priv[MESH_SC_PRIV_PCG_ST] offset:0u atIndex:0u];
                [enc1 setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:1u];
                [enc1 dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                     threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
                [enc1 setComputePipelineState:lazy_cache_get(ctx)->geo_face_grad];
                [enc1 setBuffer:topo->faces_b offset:0u atIndex:0u];
                [enc1 setBuffer:vb offset:0u atIndex:1u];
                [enc1 setBuffer:u_b offset:0u atIndex:2u];
                [enc1 setBuffer:fg_sh offset:0u atIndex:3u];
                [enc1 setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:4u];
                [enc1 setBytes:&gp length:sizeof gp atIndex:5u];
                [enc1 dispatchThreadgroups:MTLSizeMake(ntg_f > 0u ? ntg_f : 1u, 1u, 1u)
                     threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
                enc_finalize(enc1, lazy_cache_get(ctx), sc, 1u, 1u, 0u, nil, 0u, 1);
                [enc1 endEncoding];

                double gns1 = 0.0;
                bm_status st1 = commit_and_wait_locked(
                    ctx, cb1, 0, info != NULL ? &gns1 : NULL);
                if (st1 == BM_OK) {
                    mesh_sync_stat ss1;
                    memcpy(&ss1,
                           (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents +
                               16u,
                           sizeof ss1);
                    st1 = err_code_to_status(ss1.err_code);
                }
                if (st1 != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st1;
                }

                // CB2: Stage 2b vertex divergence concurrently GPU [0, g_v) + CPU [g_v, nv)
                const int cal_wait =
                    want_hetero_cal_wait(ctx, MESH_OP_GEO, key);
                id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                if (cb2 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                if (enc2 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                [enc2 setComputePipelineState:lazy_cache_get(ctx)->geo_vert_div];
                [enc2 setBuffer:topo->vf_ptr_b offset:0u atIndex:0u];
                [enc2 setBuffer:topo->vf_fc_b offset:0u atIndex:1u];
                [enc2 setBuffer:topo->faces_b offset:0u atIndex:2u];
                [enc2 setBuffer:vb offset:0u atIndex:3u];
                [enc2 setBuffer:fg_sh offset:0u atIndex:4u];
                [enc2 setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:5u];
                [enc2 setBuffer:rhs_sh offset:0u atIndex:6u];
                [enc2 setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:7u];
                [enc2 setBytes:&gp length:sizeof gp atIndex:8u];
                const uint32_t ntg_g = (g_v + MESH_TG - 1u) / MESH_TG;
                [enc2 dispatchThreadgroups:MTLSizeMake(ntg_g > 0u ? ntg_g : 1u, 1u, 1u)
                     threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
                enc_finalize(enc2, lazy_cache_get(ctx), sc, 1u, 1u, 0u, nil, 0u, 1);
                [enc2 endEncoding];

                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb2 encodeSignalEvent:ctx->event value:sig];
                const uint64_t t_sub = bm_cpu_now_ns();
                [cb2 commit];

                const uint32_t pin_v = (p_reg == 0.0f) ? sp[0] : UINT32_MAX;
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_mesh_geodesic_div_range(
                    &topo->host, (const float *)vb.contents,
                    (const float *)fg_sh.contents, (float *)rhs_sh.contents,
                    cot_clamp, pin_v, g_v, nv, req_t);
                const uint64_t cns = bm_cpu_now_ns() - t_c0;

                uint64_t gns2 = 0ull, lns2 = 0ull;
                bm_status gst2 = wait_hetero_cb(ctx, cb2, sig, t_sub, cns,
                                                &gns2, &lns2);
                if (gst2 == BM_OK) {
                    mesh_sync_stat ss2;
                    memcpy(&ss2,
                           (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents +
                               16u,
                           sizeof ss2);
                    gst2 = err_code_to_status(ss2.err_code);
                }
                bm_status fst = merge_err(gst2, cst);
                if (fst != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return fst;
                }

                // CB3: Stage 3 Poisson solve + source-min shift on GPU.
                id<MTLCommandBuffer> cb3 = [ctx->queue commandBuffer];
                if (cb3 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLComputeCommandEncoder> enc3 = [cb3 computeCommandEncoder];
                if (enc3 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                enc_zero_f32(enc3, lazy_cache_get(ctx), distb, 0u, nv);
                enc_pcg_core(enc3, lazy_cache_get(ctx), topo, use_ew, 0u, use_dg, 0u,
                             use_ar, 0u, nil, 0u, rhs_sh, 0u, distb, 0u, sc, 1u,
                             p_reg, 1.0f, UINT32_MAX, (p_reg == 0.0f) ? 2u : 0u,
                             max_pois, rtol, fixed_it, 0);
                [enc3 setComputePipelineState:lazy_cache_get(ctx)->geo_min_src];
                [enc3 setBuffer:srcb offset:0u atIndex:0u];
                [enc3 setBuffer:distb offset:0u atIndex:1u];
                [enc3 setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:2u];
                [enc3 setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:3u];
                [enc3 setBytes:&gp length:sizeof gp atIndex:4u];
                [enc3 dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                     threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
                [enc3 setComputePipelineState:lazy_cache_get(ctx)->geo_shift];
                [enc3 setBuffer:distb offset:0u atIndex:0u];
                [enc3 setBuffer:sc->_priv[MESH_SC_PRIV_META] offset:0u atIndex:1u];
                [enc3 setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:2u];
                [enc3 setBytes:&gp length:sizeof gp atIndex:3u];
                [enc3 dispatchThreadgroups:MTLSizeMake(ntg_v > 0u ? ntg_v : 1u, 1u, 1u)
                     threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
                enc_finalize(enc3, lazy_cache_get(ctx), sc, 4u, 1u, 0u, nil, 0u, 1);
                [enc3 endEncoding];

                double gns3 = 0.0;
                fst = commit_and_wait_locked(ctx, cb3, 0,
                                             info != NULL ? &gns3 : NULL);
                mesh_sync_stat ss3;
                memset(&ss3, 0, sizeof ss3);
                if (fst == BM_OK) {
                    memcpy(&ss3,
                           (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents +
                               16u,
                           sizeof ss3);
                    fst = err_code_to_status(ss3.err_code);
                    if (fst == BM_OK &&
                        (!isfinite(ss3.metric1) || !isfinite(ss3.metric2))) {
                        fst = BM_ERR_NONFINITE;
                    }
                }
                if (fst == BM_OK) {
                    hetero_record(ctx, MESH_OP_GEO, key, (double)g_v,
                                  (double)(nv - g_v), gns2, cns, lns2,
                                  sig == 0ull);
                    if (info != NULL) {
                        info->iters = ss3.iters;
                        info->aux_iters = ss3.aux_iters;
                        info->converged = ss3.converged != 0u ? 1 : 0;
                        info->rel_residual = (double)ss3.metric1;
                        info->heat_dt = (double)ss3.metric2;
                        info->gpu_verts = g_v;
                        info->cpu_verts = nv - g_v;
                        info->gpu_ns = gns1 + (double)gns2 + gns3;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        // Pure GPU single-CB path.
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_geodesic_core(enc, lazy_cache_get(ctx), topo, vb, 0u, ewb, 0u, dgb, 0u, arb,
                          0u, n_sources, srcb, 0u, distb, 0u, nil, 0u, 1, sc,
                          params);
        [enc endEncoding];

        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            mesh_sync_stat ss;
            memcpy(&ss,
                   (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents + 16u,
                   sizeof ss);
            st = err_code_to_status(ss.err_code);
            if (st == BM_OK && info != NULL) {
                info->iters = ss.iters;
                info->aux_iters = ss.aux_iters;
                info->converged = ss.converged != 0u ? 1 : 0;
                info->rel_residual = (double)ss.metric1;
                info->heat_dt = (double)ss.metric2;
                info->gpu_verts = nv;
                info->gpu_ns = gns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_mesh_arap_f32(bm_gpu_mesh *ctx, const bm_gpu_mesh_topo *topo,
                               void *verts_rest_buf, void *verts_init_buf,
                               void *edge_w_buf, void *diag_buf,
                               void *fixed_buf, void *handle_pos_buf,
                               void *verts_out_buf, void *rotations_out_buf,
                               const bm_mesh_arap_params *params,
                               bm_mesh_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_mesh_arap_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || topo == NULL || topo->dev != ctx->dev) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLBuffer> vrb = (__bridge id<MTLBuffer>)verts_rest_buf;
        id<MTLBuffer> vib = (__bridge id<MTLBuffer>)verts_init_buf;
        id<MTLBuffer> ewb = (__bridge id<MTLBuffer>)edge_w_buf;
        id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)diag_buf;
        id<MTLBuffer> fxb = (__bridge id<MTLBuffer>)fixed_buf;
        id<MTLBuffer> hpb = (__bridge id<MTLBuffer>)handle_pos_buf;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)verts_out_buf;
        id<MTLBuffer> rotb = (__bridge id<MTLBuffer>)rotations_out_buf;

        const int have_w = (ewb != nil || dgb != nil);
        if (have_w && (ewb == nil || dgb == nil)) return BM_ERR_ARG;

        const uint32_t nv = topo->host.n_verts;
        const size_t v_b = (size_t)nv * 3u * sizeof(float);
        const size_t w_b = (size_t)topo->host.nnz_off * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        const size_t r_b = (size_t)nv * 9u * sizeof(float);
        if (!check_range(vrb, 0u, v_b, 4u) ||
            (vib != nil && !check_range(vib, 0u, v_b, 4u)) ||
            (ewb != nil && !check_range(ewb, 0u, w_b, 4u)) ||
            (dgb != nil && !check_range(dgb, 0u, s_b, 4u)) ||
            !check_range(fxb, 0u, (size_t)nv, 1u) ||
            !check_range(hpb, 0u, v_b, 4u) || !check_range(vob, 0u, v_b, 4u) ||
            (rotb != nil && !check_range(rotb, 0u, r_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {vob, rotb};
        size_t ooffs[2] = {0u, 0u};
        size_t olens[2] = {v_b, rotb != nil ? r_b : 0u};
        id<MTLBuffer> ins[6] = {vrb, vib, ewb, dgb, fxb, hpb};
        size_t ioffs[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        size_t ilens[6] = {v_b,
                           vib != nil ? v_b : 0u,
                           ewb != nil ? w_b : 0u,
                           dgb != nil ? s_b : 0u,
                           (size_t)nv,
                           v_b};
        st = check_m_x_n_overlaps(outs, ooffs, olens, 2, ins, ioffs, ilens, 6);
        if (st != BM_OK) return st;

        id<MTLBuffer> active[8] = {vrb, vib, ewb, dgb, fxb, hpb, vob, rotb};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 8, &any_priv);
        if (st != BM_OK) return st;

        const bm_mesh_mode eff = resolve_mode(ctx, any_priv, nv);
        if (eff == BM_MESH_CPU) {
            return bm_cpu_mesh_arap_f32(
                &topo->host, (const float *)vrb.contents,
                vib != nil ? (const float *)vib.contents : NULL,
                ewb != nil ? (const float *)ewb.contents : NULL,
                dgb != nil ? (const float *)dgb.contents : NULL,
                (const uint8_t *)fxb.contents, (const float *)hpb.contents,
                (float *)vob.contents,
                rotb != nil ? (float *)rotb.contents : NULL, params, info);
        }

        st = check_arap_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;
        const uint32_t n_iters =
            (params != NULL && params->n_iters > 0u) ? params->n_iters : 10u;
        const uint32_t max_pcg = (params != NULL && params->max_pcg_iters > 0u)
                                     ? params->max_pcg_iters
                                     : 100u;
        const double pcg_rtol = (params != NULL && params->pcg_rtol > 0.0)
                                    ? params->pcg_rtol
                                    : 1.0e-5;
        const double en_rtol = params != NULL ? params->energy_rtol : 0.0;
        const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                    ? params->cot_clamp
                                    : BM_MESH_DEFAULT_COT_CLAMP;
        const int fixed_it =
            (params != NULL &&
             (params->flags & BM_MESH_FLAG_PCG_FIXED_ITERS) != 0u);
        const uint32_t req_t = params != NULL ? params->threads : 0u;

        pthread_mutex_lock(&ctx->lock);
        BmMeshScratch *sc = ctx->sync_scratch;
        int ok = ensure_common_priv(sc, ctx->dev) &&
                 ensure_sh(sc, ctx->dev, MESH_SC_SH_STAT, 64u) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W1, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W2, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W3, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W4, v_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W5, s_b);
        if (rotb == nil) {
            ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_W6, r_b);
        }
        if (!have_w) {
            ok = ok && ensure_priv(sc, ctx->dev, MESH_SC_PRIV_EW, w_b) &&
                 ensure_priv(sc, ctx->dev, MESH_SC_PRIV_DG, s_b);
        }
        if (!ok) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_MESH_HETERO) {
            const uint32_t ex1 = (have_w ? 1u : 0u) | (vib != nil ? 2u : 0u) |
                                 (rotb != nil ? 4u : 0u) |
                                 (en_rtol > 0.0 ? 8u : 0u) |
                                 (fixed_it ? 16u : 0u) | (n_iters << 8);
            const uint64_t key =
                shape_key_mesh(MESH_OP_ARAP, nv, topo->host.n_faces,
                               topo->host.nnz_off, ex1, max_pcg);
            const double frac = hetero_choose_frac(ctx, MESH_OP_ARAP, key,
                                                   (double)nv, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_mesh_arap_f32(
                    &topo->host, (const float *)vrb.contents,
                    vib != nil ? (const float *)vib.contents : NULL,
                    ewb != nil ? (const float *)ewb.contents : NULL,
                    dgb != nil ? (const float *)dgb.contents : NULL,
                    (const uint8_t *)fxb.contents, (const float *)hpb.contents,
                    (float *)vob.contents,
                    rotb != nil ? (float *)rotb.contents : NULL, params, info);
            }
            // LCM of 36 B (9 floats) and 12 B (3 floats) = 32 verts (1152 B).
            const uint64_t align = cacheline_step_u64(36u);
            const uint32_t g_v = compute_aligned_gpu_count(nv, align, frac);
            if (g_v < nv) {
                int sh_ok = (rotb != nil ||
                             ensure_sh(sc, ctx->dev, MESH_SC_SH_HET1, r_b));
                if (!have_w) {
                    sh_ok = sh_ok &&
                            ensure_sh(sc, ctx->dev, MESH_SC_SH_HET2, w_b) &&
                            ensure_sh(sc, ctx->dev, MESH_SC_SH_HET3, s_b);
                }
                if (!sh_ok) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLBuffer> use_rot =
                    rotb != nil ? rotb : sc->_sh[MESH_SC_SH_HET1];
                id<MTLBuffer> use_ew =
                    have_w ? ewb : sc->_sh[MESH_SC_SH_HET2];
                id<MTLBuffer> use_dg =
                    have_w ? dgb : sc->_sh[MESH_SC_SH_HET3];
                if (!have_w) {
                    st = bm_cpu_mesh_cotan_range(
                        &topo->host, (const float *)vrb.contents,
                        (float *)use_ew.contents, (float *)use_dg.contents,
                        NULL, cot_clamp, 0u, nv, req_t, NULL);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                }
                // Initialize verts_out and validate pinned handles on host.
                const float *vrp = (const float *)vrb.contents;
                const float *vip =
                    vib != nil ? (const float *)vib.contents : vrp;
                const uint8_t *fxp = (const uint8_t *)fxb.contents;
                const float *hpp = (const float *)hpb.contents;
                float *vop = (float *)vob.contents;
                uint32_t n_pinned = 0u;
                for (uint32_t i = 0u; i < nv; i++) {
                    const size_t o = 3u * (size_t)i;
                    if (!isfinite(vrp[o]) || !isfinite(vrp[o + 1u]) ||
                        !isfinite(vrp[o + 2u])) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_NONFINITE;
                    }
                    if (fxp[i] != 0u) {
                        n_pinned++;
                        if (!isfinite(hpp[o]) || !isfinite(hpp[o + 1u]) ||
                            !isfinite(hpp[o + 2u])) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_NONFINITE;
                        }
                        vop[o] = hpp[o];
                        vop[o + 1u] = hpp[o + 1u];
                        vop[o + 2u] = hpp[o + 2u];
                    } else {
                        if (!isfinite(vip[o]) || !isfinite(vip[o + 1u]) ||
                            !isfinite(vip[o + 2u])) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_NONFINITE;
                        }
                        vop[o] = vip[o];
                        vop[o + 1u] = vip[o + 1u];
                        vop[o + 2u] = vip[o + 2u];
                    }
                }
                if (n_pinned == 0u) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_RANGE;
                }

                const int cal_wait =
                    want_hetero_cal_wait(ctx, MESH_OP_ARAP, key);
                const uint32_t ng_v = red_groups_for(nv);
                const uint32_t ntg_v = (nv + MESH_TG - 1u) / MESH_TG;
                const uint32_t ntg_g = (g_v + MESH_TG - 1u) / MESH_TG;
                uint64_t gns_loc = 0ull, gns_glb = 0ull, cpu_tot = 0ull;
                uint64_t lns_last = 0ull;
                int any_wait_ts = 0;
                uint32_t outer_done = 0u, tot_pcg = 0u;
                int all_conv = 1;
                double last_res = 0.0, prev_en = 1.0e300, curr_en = 0.0;
                bm_status fst = BM_OK;

                for (uint32_t iter = 0u; iter < n_iters && fst == BM_OK;
                     iter++) {
                    // Local step: concurrent GPU [0, g_v) + CPU [g_v, nv) 3x3 SVD
                    id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                    if (cb1 == nil) {
                        fst = BM_ERR_METAL;
                        break;
                    }
                    id<MTLComputeCommandEncoder> enc1 =
                        [cb1 computeCommandEncoder];
                    if (enc1 == nil) {
                        fst = BM_ERR_METAL;
                        break;
                    }
                    enc_zero_u32(enc1, lazy_cache_get(ctx), sc->_priv[MESH_SC_PRIV_ERR],
                                 4u);
                    gpu_mesh_arap_p ap;
                    memset(&ap, 0, sizeof ap);
                    ap.v_start = 0u;
                    ap.v_count = g_v;
                    ap.n_verts = nv;
                    ap.n_groups = ng_v;
                    ap.n_tg_v = ntg_v;
                    ap.iter_idx = 0xffffffffu; // unconditional
                    [enc1 setComputePipelineState:lazy_cache_get(ctx)->arap_local_svd];
                    [enc1 setBuffer:topo->adj_ptr_b offset:0u atIndex:0u];
                    [enc1 setBuffer:topo->adj_col_b offset:0u atIndex:1u];
                    [enc1 setBuffer:vrb offset:0u atIndex:2u];
                    [enc1 setBuffer:vob offset:0u atIndex:3u];
                    [enc1 setBuffer:use_ew offset:0u atIndex:4u];
                    [enc1 setBuffer:use_rot offset:0u atIndex:5u];
                    [enc1 setBuffer:sc->_priv[MESH_SC_PRIV_ARAP_ST] offset:0u atIndex:6u];
                    [enc1 setBuffer:sc->_priv[MESH_SC_PRIV_ERR] offset:0u atIndex:7u];
                    [enc1 setBytes:&ap length:sizeof ap atIndex:8u];
                    [enc1 dispatchThreadgroups:MTLSizeMake(ntg_g > 0u ? ntg_g : 1u, 1u, 1u)
                         threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
                    enc_finalize(enc1, lazy_cache_get(ctx), sc, 1u, 1u, 0u, nil, 0u, 1);
                    [enc1 endEncoding];

                    const uint64_t sig =
                        (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                    if (sig == 0ull) any_wait_ts = 1;
                    if (sig != 0ull) {
                        [cb1 encodeSignalEvent:ctx->event value:sig];
                    }
                    const uint64_t t_sub = bm_cpu_now_ns();
                    [cb1 commit];

                    const uint64_t t_c0 = bm_cpu_now_ns();
                    bm_status cst = bm_cpu_mesh_arap_local_range(
                        &topo->host, vrp, vop, (const float *)use_ew.contents,
                        (float *)use_rot.contents, g_v, nv, req_t, 0, NULL);
                    const uint64_t cns = bm_cpu_now_ns() - t_c0;
                    cpu_tot += cns;

                    uint64_t gns1 = 0ull, lns1 = 0ull;
                    bm_status gst1 = wait_hetero_cb(ctx, cb1, sig, t_sub, cns,
                                                    &gns1, &lns1);
                    gns_loc += gns1;
                    lns_last = lns1;
                    if (gst1 == BM_OK) {
                        mesh_sync_stat ss1;
                        memcpy(&ss1,
                               (const uint8_t *)sc->_sh[MESH_SC_SH_STAT]
                                       .contents +
                                   16u,
                               sizeof ss1);
                        gst1 = err_code_to_status(ss1.err_code);
                    }
                    fst = merge_err(gst1, cst);
                    if (fst != BM_OK) break;

                    // Global step: RHS + 3-channel PCG + optional energy on GPU.
                    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                    if (cb2 == nil) {
                        fst = BM_ERR_METAL;
                        break;
                    }
                    id<MTLComputeCommandEncoder> enc2 =
                        [cb2 computeCommandEncoder];
                    if (enc2 == nil) {
                        fst = BM_ERR_METAL;
                        break;
                    }
                    ap.v_start = 0u;
                    ap.v_count = nv;
                    ap.iter_idx = 0xffffffffu;
                    id<MTLBuffer> rhs_p = sc->_priv[MESH_SC_PRIV_W1];
                    [enc2 setComputePipelineState:lazy_cache_get(ctx)->arap_build_rhs];
                    [enc2 setBuffer:topo->adj_ptr_b offset:0u atIndex:0u];
                    [enc2 setBuffer:topo->adj_col_b offset:0u atIndex:1u];
                    [enc2 setBuffer:vrb offset:0u atIndex:2u];
                    [enc2 setBuffer:use_ew offset:0u atIndex:3u];
                    [enc2 setBuffer:use_rot offset:0u atIndex:4u];
                    [enc2 setBuffer:fxb offset:0u atIndex:5u];
                    [enc2 setBuffer:hpb offset:0u atIndex:6u];
                    [enc2 setBuffer:rhs_p offset:0u atIndex:7u];
                    [enc2 setBuffer:sc->_priv[MESH_SC_PRIV_ARAP_ST] offset:0u atIndex:8u];
                    [enc2 setBytes:&ap length:sizeof ap atIndex:9u];
                    [enc2 dispatchThreadgroups:MTLSizeMake(ntg_v > 0u ? ntg_v : 1u, 1u, 1u)
                         threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
                    enc_pcg_core(enc2, lazy_cache_get(ctx), topo, use_ew, 0u, use_dg, 0u,
                                 nil, 0u, fxb, 0u, rhs_p, 0u, vob, 0u, sc, 3u,
                                 0.0f, 1.0f, UINT32_MAX, 0u, max_pcg, pcg_rtol,
                                 fixed_it, 0);
                    const int need_en =
                        (en_rtol > 0.0 ||
                         (iter + 1u == n_iters && info != NULL));
                    if (need_en) {
                        [enc2 setComputePipelineState:lazy_cache_get(ctx)
                                                          ->arap_energy_part];
                        [enc2 setBuffer:topo->adj_ptr_b offset:0u atIndex:0u];
                        [enc2 setBuffer:topo->adj_col_b offset:0u atIndex:1u];
                        [enc2 setBuffer:vrb offset:0u atIndex:2u];
                        [enc2 setBuffer:vob offset:0u atIndex:3u];
                        [enc2 setBuffer:use_ew offset:0u atIndex:4u];
                        [enc2 setBuffer:use_rot offset:0u atIndex:5u];
                        [enc2 setBuffer:sc->_priv[MESH_SC_PRIV_PARTA] offset:0u atIndex:6u];
                        [enc2 setBuffer:sc->_priv[MESH_SC_PRIV_ARAP_ST] offset:0u atIndex:7u];
                        [enc2 setBytes:&ap length:sizeof ap atIndex:8u];
                        [enc2 dispatchThreadgroups:MTLSizeMake(ng_v, 1u, 1u)
                             threadsPerThreadgroup:MTLSizeMake(MESH_TG, 1u, 1u)];
                    }
                    enc_finalize(enc2, lazy_cache_get(ctx), sc,
                                 need_en ? 6u : 3u, ng_v, 0u, nil, 0u, 1);
                    [enc2 endEncoding];
                    double gns2 = 0.0;
                    fst = commit_and_wait_locked(
                        ctx, cb2, 0, info != NULL ? &gns2 : NULL);
                    gns_glb += (uint64_t)llround(gns2);
                    if (fst != BM_OK) break;

                    mesh_sync_stat ss2;
                    memcpy(&ss2,
                           (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents +
                               16u,
                           sizeof ss2);
                    fst = err_code_to_status(ss2.err_code);
                    if (fst != BM_OK) break;
                    outer_done = iter + 1u;
                    tot_pcg += ss2.iters;
                    all_conv = all_conv && (ss2.converged != 0u);
                    last_res = (double)ss2.metric1;
                    if (!isfinite(last_res)) {
                        fst = BM_ERR_NONFINITE;
                        break;
                    }
                    if (need_en) {
                        curr_en = (double)ss2.metric0;
                        if (!isfinite(curr_en)) {
                            fst = BM_ERR_NONFINITE;
                            break;
                        }
                        if (en_rtol > 0.0) {
                            if (curr_en <= 1.0e-30 ||
                                (iter > 0u &&
                                 (prev_en - curr_en) <=
                                     en_rtol * fmax(prev_en, 1.0e-30))) {
                                all_conv = 1;
                                break;
                            }
                            prev_en = curr_en;
                        }
                    }
                }

                if (fst == BM_OK && rotb != nil) {
                    double fin_en = 0.0;
                    fst = bm_cpu_mesh_arap_local_range(
                        &topo->host, vrp, vop, (const float *)use_ew.contents,
                        (float *)rotb.contents, 0u, nv, req_t, info != NULL,
                        info != NULL ? &fin_en : NULL);
                    if (fst == BM_OK && info != NULL) curr_en = fin_en;
                }
                if (fst == BM_OK && info != NULL && !isfinite(curr_en)) {
                    fst = BM_ERR_NONFINITE;
                }
                if (fst == BM_OK) {
                    hetero_record(ctx, MESH_OP_ARAP, key,
                                  (double)g_v * (double)outer_done,
                                  (double)(nv - g_v) * (double)outer_done,
                                  gns_loc, cpu_tot, lns_last, any_wait_ts);
                    if (info != NULL) {
                        info->iters = outer_done;
                        info->aux_iters = tot_pcg;
                        info->converged = all_conv;
                        info->rel_residual = last_res;
                        info->energy = curr_en;
                        info->gpu_verts = g_v;
                        info->cpu_verts = nv - g_v;
                        info->gpu_ns = (double)(gns_loc + gns_glb);
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        // Pure GPU single-CB path.
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_arap_core(enc, lazy_cache_get(ctx), topo, vrb, 0u, vib, 0u, ewb, 0u, dgb, 0u,
                      fxb, 0u, hpb, 0u, vob, 0u, rotb, 0u, nil, 0u, 1, sc,
                      params);
        [enc endEncoding];

        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            mesh_sync_stat ss;
            memcpy(&ss,
                   (const uint8_t *)sc->_sh[MESH_SC_SH_STAT].contents + 16u,
                   sizeof ss);
            st = err_code_to_status(ss.err_code);
            if (st == BM_OK && info != NULL) {
                info->iters = ss.iters;
                info->aux_iters = ss.aux_iters;
                info->converged = ss.converged != 0u ? 1 : 0;
                info->energy = (double)ss.metric0;
                info->rel_residual = (double)ss.metric1;
                info->gpu_verts = nv;
                info->gpu_ns = gns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
