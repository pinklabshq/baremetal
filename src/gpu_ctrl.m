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

#include <baremetal/ctrl.h>
#include <baremetal/timing.h>

#define CTRL_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_ctrl.c for zero-copy HETERO execution
CTRL_HIDDEN uint32_t bm_ctrl_pcores(void);
CTRL_HIDDEN bm_status bm_ctrl_cpu_riccati_range(
    const float *A, const float *B_mat, const float *Q, const float *R,
    float *P_out, float *K_out, float *rho_out, uint32_t *stable_out,
    const bm_ctrl_riccati_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, uint32_t *stable_cnt_out, double *sum_out,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
CTRL_HIDDEN bm_status bm_ctrl_cpu_lyapunov_range(
    const float *A, const float *B_mat, const float *C_mat, float *X_out,
    const bm_ctrl_lyap_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, double *sum_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
CTRL_HIDDEN bm_status bm_ctrl_cpu_mpc_range(
    const float *A, const float *B_mat, const float *c_drift, const float *Q,
    const float *R, const float *Qf, const float *q_lin, const float *r_lin,
    const float *qf_lin, const float *x0, const float *x_min,
    const float *x_max, const float *u_min, const float *u_max, float *X_out,
    float *U_out, float *cost_out, uint32_t *iters_out,
    const bm_ctrl_mpc_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, double *sum_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
CTRL_HIDDEN bm_status bm_ctrl_cpu_balred_range(
    const float *A, const float *B_mat, const float *C_mat, float *Ar_out,
    float *Br_out, float *Cr_out, float *hsv_out,
    const bm_ctrl_balred_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, double *sum_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
CTRL_HIDDEN bm_status bm_ctrl_cpu_zonotope_range(
    const float *A, const float *B_mat, const float *c0, const float *G0,
    const float *cu, const float *Gu, const float *cw, const float *Gw,
    const float *H_mat, const float *h_vec, float *c_out, float *G_out,
    float *margin_out, uint32_t *safe_out,
    const bm_ctrl_zonotope_params *params, uint32_t b0, uint32_t b1,
    uint32_t *safe_cnt_out, double *sum_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
CTRL_HIDDEN bm_status bm_ctrl_cpu_mppi_range(
    const float *A, const float *B_mat, const float *c_drift, const float *Q,
    const float *R, const float *Qf, const float *x0, const float *x_ref,
    const float *u_nom, const float *u_min, const float *u_max,
    const float *obstacles, float *U_out, float *X_out, float *cost_out,
    const bm_ctrl_mppi_params *params, uint32_t b0, uint32_t b1,
    double *sum_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out);

#define CTRL_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define CTRL_POOL_KEEP 8u
#define CTRL_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define CTRL_TG 256u
#define CTRL_MPPI_CHUNK 64u
#define CTRL_SUM_BYTES ((size_t)BM_CTRL_SUMMARY_WORDS * sizeof(uint32_t))
#define CTRL_ST_NONFINITE 1u
#define CTRL_ST_RANGE 2u
#define CTRL_ST_MEMORY 4u

#define CTRL_HETERO_CAL_CALLS 4u
#define CTRL_HETERO_WINDOW 64u
#define CTRL_HETERO_ALONE_TICK 32u
#define CTRL_HETERO_MIN_FRAC 0.05
#define CTRL_HETERO_MAX_FRAC 0.97
#define CTRL_HETERO_HYSTERESIS 0.02
#define CTRL_HETERO_RATE_ALPHA 0.50
#define CTRL_HETERO_SNAP_RATIO 1.25
#define CTRL_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_ctrl_mode m)
{
    return m >= BM_CTRL_AUTO && m <= BM_CTRL_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// 4-byte alignment, device match, bounds, and 32-bit shader-offset wraparound guard.
static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct ctrl_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} ctrl_mtl_range;

static inline int mtl_ranges_overlap(ctrl_mtl_range a, ctrl_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const ctrl_mtl_range *outs, size_t n_outs,
                              const ctrl_mtl_range *ins, size_t n_ins)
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

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & CTRL_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & CTRL_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & CTRL_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline double merge_ssq_rms(float g_sc, float g_ss, double c_sc,
                                   double c_ss, size_t total_n)
{
    if (total_n == 0u) return 0.0;
    double a_sc = (double)g_sc, a_ss = (double)g_ss;
    if (!isfinite(a_sc) || !isfinite(a_ss) || !isfinite(c_sc) ||
        !isfinite(c_ss)) {
        return 0.0;
    }
    if (a_sc == 0.0) {
        return c_sc > 0.0 ? c_sc * sqrt(c_ss / (double)total_n) : 0.0;
    }
    if (c_sc == 0.0) return a_sc * sqrt(a_ss / (double)total_n);
    if (a_sc >= c_sc) {
        double r = c_sc / a_sc;
        return a_sc * sqrt((a_ss + c_ss * (r * r)) / (double)total_n);
    }
    double r = a_sc / c_sc;
    return c_sc * sqrt((c_ss + a_ss * (r * r)) / (double)total_n);
}

typedef struct ctrl_out_stride {
    bm_ctrl_buf buf;
    uint64_t item_bytes;
} ctrl_out_stride;

// Choose split in [1, total - 1] nearest frac * total such that EVERY active
// output buffer has a 128-byte cacheline-disjoint boundary at item `split`.
// Returns 0 if no cacheline-disjoint split exists.
static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const ctrl_out_stride *outs,
                                           size_t n_outs)
{
    if (total <= 1u || frac <= 0.0 || frac >= 1.0) return 0u;
    uint32_t target = (uint32_t)(frac * (double)total + 0.5);
    if (target < 1u) target = 1u;
    if (target >= total) target = total - 1u;

    uint32_t best = 0u;
    uint32_t best_dist = UINT32_MAX;
    for (uint32_t s = 1u; s < total; s++) {
        int ok = 1;
        for (size_t k = 0u; k < n_outs; k++) {
            if (outs[k].buf.buf == NULL || outs[k].item_bytes == 0ull) continue;
            id<MTLBuffer> mb = (__bridge id<MTLBuffer>)outs[k].buf.buf;
            uintptr_t addr = (uintptr_t)mb.contents + outs[k].buf.off +
                             (uintptr_t)((uint64_t)s * outs[k].item_bytes);
            if ((addr & 127u) != 0u) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            uint32_t d = s > target ? (s - target) : (target - s);
            if (d < best_dist) {
                best_dist = d;
                best = s;
            }
        }
    }
    return best;
}

// Host/device shared status structure (64 bytes)
typedef struct CtrlSsq {
    float sc;
    float ss;
} CtrlSsq;

typedef struct CtrlStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t counts[4];
    uint32_t pad0[2];
    float total;
    float aux;
    CtrlSsq ssq;
    float peak;
    float pad1;
    uint32_t pad2[2];
} CtrlStatHost;

_Static_assert(sizeof(CtrlSsq) == 8u, "CtrlSsq size");
_Static_assert(sizeof(CtrlStatHost) == 64u, "CtrlStatHost size");

typedef struct CtrlRiccatiP {
    uint32_t batch, b0, b1, n, m;
    uint32_t kind, max_iters;
    uint32_t has_K, has_rho, has_stable, has_sum, pad0;
    float tol, cayley_gamma;
    uint32_t pad1, pad2;
} CtrlRiccatiP;

typedef struct CtrlLyapP {
    uint32_t batch, b0, b1, n, m;
    uint32_t kind, max_iters, has_sum;
    float tol, cayley_gamma;
    uint32_t pad0, pad1;
} CtrlLyapP;

typedef struct CtrlMpcP {
    uint32_t batch, b0, b1, T, n, m;
    uint32_t max_iters, has_c, has_Qf, has_q, has_r, has_qf;
    uint32_t has_xmin, has_xmax, has_umin, has_umax;
    uint32_t has_cost, has_iters, has_sum, pad0;
    float rho, alpha, eps_abs, eps_rel;
} CtrlMpcP;

typedef struct CtrlBalredP {
    uint32_t batch, b0, b1, n, p, q, r;
    uint32_t kind, max_iters, has_hsv, has_sum, pad0;
    float tol;
    uint32_t pad1, pad2, pad3;
} CtrlBalredP;

typedef struct CtrlZonoP {
    uint32_t batch, b0, b1, T, n, m;
    uint32_t g0, gu, gw, max_gens, nh;
    uint32_t has_cu, has_cw, has_margin, has_safe, has_sum;
} CtrlZonoP;

typedef struct CtrlMppiP {
    uint32_t batch, b0, b1, K, T, n, m;
    uint32_t n_obs, n_iters, n_chunks, iter_idx;
    uint32_t has_c, has_Qf, has_xref, has_unom;
    uint32_t has_umin, has_umax, has_Xout, has_cost, has_sum;
    uint32_t seed_lo, seed_hi;
    float lambda, noise_std;
} CtrlMppiP;

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 1: Shared Primitives & SRAM LinAlg
// ---------------------------------------------------------------------------

static NSString *ctrl_metal_source_part1(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint CTRL_ST_NONFINITE = 1u;\n"
        "constant uint CTRL_ST_RANGE = 2u;\n"
        "constant uint CTRL_ST_MEMORY = 4u;\n"
        "constant uint CTRL_MPPI_CHUNK = 64u;\n"
        "\n"
        "struct CtrlSsq { float sc; float ss; };\n"
        "\n"
        "struct CtrlStatDev {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint counts[4];\n"
        "    uint pad0[2];\n"
        "    float total;\n"
        "    float aux;\n"
        "    CtrlSsq ssq;\n"
        "    float peak;\n"
        "    float pad1;\n"
        "    uint pad2[2];\n"
        "};\n"
        "\n"
        "struct CtrlRiccatiP {\n"
        "    uint batch, b0, b1, n, m;\n"
        "    uint kind, max_iters;\n"
        "    uint has_K, has_rho, has_stable, has_sum, pad0;\n"
        "    float tol, cayley_gamma;\n"
        "    uint pad1, pad2;\n"
        "};\n"
        "\n"
        "struct CtrlLyapP {\n"
        "    uint batch, b0, b1, n, m;\n"
        "    uint kind, max_iters, has_sum;\n"
        "    float tol, cayley_gamma;\n"
        "    uint pad0, pad1;\n"
        "};\n"
        "\n"
        "struct CtrlMpcP {\n"
        "    uint batch, b0, b1, T, n, m;\n"
        "    uint max_iters, has_c, has_Qf, has_q, has_r, has_qf;\n"
        "    uint has_xmin, has_xmax, has_umin, has_umax;\n"
        "    uint has_cost, has_iters, has_sum, pad0;\n"
        "    float rho, alpha, eps_abs, eps_rel;\n"
        "};\n"
        "\n"
        "struct CtrlBalredP {\n"
        "    uint batch, b0, b1, n, p, q, r;\n"
        "    uint kind, max_iters, has_hsv, has_sum, pad0;\n"
        "    float tol;\n"
        "    uint pad1, pad2, pad3;\n"
        "};\n"
        "\n"
        "struct CtrlZonoP {\n"
        "    uint batch, b0, b1, T, n, m;\n"
        "    uint g0, gu, gw, max_gens, nh;\n"
        "    uint has_cu, has_cw, has_margin, has_safe, has_sum;\n"
        "};\n"
        "\n"
        "struct CtrlMppiP {\n"
        "    uint batch, b0, b1, K, T, n, m;\n"
        "    uint n_obs, n_iters, n_chunks, iter_idx;\n"
        "    uint has_c, has_Qf, has_xref, has_unom;\n"
        "    uint has_umin, has_umax, has_Xout, has_cost, has_sum;\n"
        "    uint seed_lo, seed_hi;\n"
        "    float lambda, noise_std;\n"
        "};\n"
        "\n"
        "static inline float ctrl_hypot_safe(float a, float b) {\n"
        "    float aa = fabs(a), bb = fabs(b);\n"
        "    float m = aa > bb ? aa : bb;\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    if (!isfinite(m)) return m;\n"
        "    float ra = a / m, rb = b / m;\n"
        "    return m * precise::sqrt(fma(ra, ra, rb * rb));\n"
        "}\n"
        "\n"
        "static inline CtrlSsq ssq_add(CtrlSsq q, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f || !isfinite(ax)) return q;\n"
        "    if (q.sc == 0.0f) return {ax, 1.0f};\n"
        "    if (ax <= q.sc) {\n"
        "        float r = ax / q.sc;\n"
        "        q.ss = fma(r, r, q.ss);\n"
        "    } else {\n"
        "        float r = q.sc / ax;\n"
        "        q.ss = fma(q.ss, r * r, 1.0f);\n"
        "        q.sc = ax;\n"
        "    }\n"
        "    return q;\n"
        "}\n"
        "\n"
        "static inline CtrlSsq ssq_merge(CtrlSsq a, CtrlSsq b) {\n"
        "    if (a.sc == 0.0f || !isfinite(a.sc) || !isfinite(a.ss)) return b;\n"
        "    if (b.sc == 0.0f || !isfinite(b.sc) || !isfinite(b.ss)) return a;\n"
        "    if (a.sc >= b.sc) {\n"
        "        float r = b.sc / a.sc;\n"
        "        a.ss = fma(b.ss, r * r, a.ss);\n"
        "        return a;\n"
        "    }\n"
        "    float r = a.sc / b.sc;\n"
        "    b.ss = fma(a.ss, r * r, b.ss);\n"
        "    return b;\n"
        "}\n"
        "\n"
        "static inline float status_to_code(uint fl) {\n"
        "    if ((fl & CTRL_ST_MEMORY) != 0u) return 3.0f;\n"
        "    if ((fl & CTRL_ST_NONFINITE) != 0u) return 1.0f;\n"
        "    if ((fl & CTRL_ST_RANGE) != 0u) return 2.0f;\n"
        "    return 0.0f;\n"
        "}\n"
        "\n"
        "static inline void write_summary(device CtrlStatDev *st,\n"
        "                                 device uint *sum_u, uint has_sum,\n"
        "                                 float tot, float aux, float pk,\n"
        "                                 CtrlSsq ssq, uint c0, uint c1,\n"
        "                                 uint c2, uint c3) {\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    uint it = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    st->total = tot;\n"
        "    st->aux = aux;\n"
        "    st->peak = pk;\n"
        "    st->ssq = ssq;\n"
        "    atomic_store_explicit(&st->counts[0], c0, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[1], c1, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[2], c2, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[3], c3, memory_order_relaxed);\n"
        "    if (has_sum != 0u) {\n"
        "        device float *sum_f = (device float *)sum_u;\n"
        "        sum_f[0] = tot;\n"
        "        sum_f[1] = aux;\n"
        "        sum_f[2] = pk;\n"
        "        sum_f[3] = status_to_code(fl);\n"
        "        sum_u[4] = c0;\n"
        "        sum_u[5] = c1;\n"
        "        sum_u[6] = c2;\n"
        "        sum_u[7] = c3;\n"
        "        sum_u[8] = it;\n"
        "        sum_f[9] = ssq.sc;\n"
        "        sum_f[10] = ssq.ss;\n"
        "        sum_u[11] = fl;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ctrl_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                          constant uint &n [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "// ---- Hardware simdgroup_float8x8 SRAM Matrix Multiplies (LD=16,24,32) ----\n"
        "template<uint LD>\n"
        "static inline void tg_mma_nn(threadgroup const float *A,\n"
        "                             threadgroup const float *B,\n"
        "                             threadgroup float *C, uint tid) {\n"
        "    uint sg = tid >> 5;\n"
        "    if (LD == 24u) {\n"
        "        if (sg > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); return; }\n"
        "        simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f);\n"
        "        simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f);\n"
        "        simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f);\n"
        "        for (uint k = 0u; k < 24u; k += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, a2, b0, b1, b2;\n"
        "            simdgroup_load(a0, A, 24u, ulong2(k, 0u), false);\n"
        "            simdgroup_load(a1, A, 24u, ulong2(k, 8u), false);\n"
        "            simdgroup_load(a2, A, 24u, ulong2(k, 16u), false);\n"
        "            simdgroup_load(b0, B, 24u, ulong2(0u, k), false);\n"
        "            simdgroup_load(b1, B, 24u, ulong2(8u, k), false);\n"
        "            simdgroup_load(b2, B, 24u, ulong2(16u, k), false);\n"
        "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c02, a0, b2, c02);\n"
        "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "            simdgroup_multiply_accumulate(c12, a1, b2, c12);\n"
        "            simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
        "            simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
        "            simdgroup_multiply_accumulate(c22, a2, b2, c22);\n"
        "        }\n"
        "        simdgroup_store(c00, C, 24u, ulong2(0u, 0u), false);\n"
        "        simdgroup_store(c01, C, 24u, ulong2(8u, 0u), false);\n"
        "        simdgroup_store(c02, C, 24u, ulong2(16u, 0u), false);\n"
        "        simdgroup_store(c10, C, 24u, ulong2(0u, 8u), false);\n"
        "        simdgroup_store(c11, C, 24u, ulong2(8u, 8u), false);\n"
        "        simdgroup_store(c12, C, 24u, ulong2(16u, 8u), false);\n"
        "        simdgroup_store(c20, C, 24u, ulong2(0u, 16u), false);\n"
        "        simdgroup_store(c21, C, 24u, ulong2(8u, 16u), false);\n"
        "        simdgroup_store(c22, C, 24u, ulong2(16u, 16u), false);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    uint r0 = (LD == 32u) ? ((sg >> 1) * 16u) : 0u;\n"
        "    uint c0 = (LD == 32u) ? ((sg & 1u) * 16u) : 0u;\n"
        "    if (LD == 16u && sg > 0u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "    for (uint k = 0u; k < LD; k += 8u) {\n"
        "        simdgroup_float8x8 a0, a1, b0, b1;\n"
        "        simdgroup_load(a0, A, LD, ulong2(k, r0), false);\n"
        "        simdgroup_load(a1, A, LD, ulong2(k, r0 + 8u), false);\n"
        "        simdgroup_load(b0, B, LD, ulong2(c0, k), false);\n"
        "        simdgroup_load(b1, B, LD, ulong2(c0 + 8u, k), false);\n"
        "        simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "        simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "        simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "        simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "    }\n"
        "    simdgroup_store(c00, C, LD, ulong2(c0, r0), false);\n"
        "    simdgroup_store(c01, C, LD, ulong2(c0 + 8u, r0), false);\n"
        "    simdgroup_store(c10, C, LD, ulong2(c0, r0 + 8u), false);\n"
        "    simdgroup_store(c11, C, LD, ulong2(c0 + 8u, r0 + 8u), false);\n"
        "    if (LD == 16u) simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    else threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "template<uint LD>\n"
        "static inline void tg_mma_nt(threadgroup const float *A,\n"
        "                             threadgroup const float *B,\n"
        "                             threadgroup float *C, uint tid) {\n"
        "    uint sg = tid >> 5;\n"
        "    if (LD == 24u) {\n"
        "        if (sg > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); return; }\n"
        "        simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f);\n"
        "        simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f);\n"
        "        simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f);\n"
        "        for (uint k = 0u; k < 24u; k += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, a2, b0, b1, b2;\n"
        "            simdgroup_load(a0, A, 24u, ulong2(k, 0u), false);\n"
        "            simdgroup_load(a1, A, 24u, ulong2(k, 8u), false);\n"
        "            simdgroup_load(a2, A, 24u, ulong2(k, 16u), false);\n"
        "            simdgroup_load(b0, B, 24u, ulong2(k, 0u), true);\n"
        "            simdgroup_load(b1, B, 24u, ulong2(k, 8u), true);\n"
        "            simdgroup_load(b2, B, 24u, ulong2(k, 16u), true);\n"
        "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c02, a0, b2, c02);\n"
        "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "            simdgroup_multiply_accumulate(c12, a1, b2, c12);\n"
        "            simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
        "            simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
        "            simdgroup_multiply_accumulate(c22, a2, b2, c22);\n"
        "        }\n"
        "        simdgroup_store(c00, C, 24u, ulong2(0u, 0u), false);\n"
        "        simdgroup_store(c01, C, 24u, ulong2(8u, 0u), false);\n"
        "        simdgroup_store(c02, C, 24u, ulong2(16u, 0u), false);\n"
        "        simdgroup_store(c10, C, 24u, ulong2(0u, 8u), false);\n"
        "        simdgroup_store(c11, C, 24u, ulong2(8u, 8u), false);\n"
        "        simdgroup_store(c12, C, 24u, ulong2(16u, 8u), false);\n"
        "        simdgroup_store(c20, C, 24u, ulong2(0u, 16u), false);\n"
        "        simdgroup_store(c21, C, 24u, ulong2(8u, 16u), false);\n"
        "        simdgroup_store(c22, C, 24u, ulong2(16u, 16u), false);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    uint r0 = (LD == 32u) ? ((sg >> 1) * 16u) : 0u;\n"
        "    uint c0 = (LD == 32u) ? ((sg & 1u) * 16u) : 0u;\n"
        "    if (LD == 16u && sg > 0u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "    for (uint k = 0u; k < LD; k += 8u) {\n"
        "        simdgroup_float8x8 a0, a1, b0, b1;\n"
        "        simdgroup_load(a0, A, LD, ulong2(k, r0), false);\n"
        "        simdgroup_load(a1, A, LD, ulong2(k, r0 + 8u), false);\n"
        "        simdgroup_load(b0, B, LD, ulong2(k, c0), true);\n"
        "        simdgroup_load(b1, B, LD, ulong2(k, c0 + 8u), true);\n"
        "        simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "        simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "        simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "        simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "    }\n"
        "    simdgroup_store(c00, C, LD, ulong2(c0, r0), false);\n"
        "    simdgroup_store(c01, C, LD, ulong2(c0 + 8u, r0), false);\n"
        "    simdgroup_store(c10, C, LD, ulong2(c0, r0 + 8u), false);\n"
        "    simdgroup_store(c11, C, LD, ulong2(c0 + 8u, r0 + 8u), false);\n"
        "    if (LD == 16u) simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    else threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "template<uint LD>\n"
        "static inline void tg_mma_tn(threadgroup const float *A,\n"
        "                             threadgroup const float *B,\n"
        "                             threadgroup float *C, uint tid) {\n"
        "    uint sg = tid >> 5;\n"
        "    if (LD == 24u) {\n"
        "        if (sg > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); return; }\n"
        "        simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f);\n"
        "        simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f);\n"
        "        simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f);\n"
        "        for (uint k = 0u; k < 24u; k += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, a2, b0, b1, b2;\n"
        "            simdgroup_load(a0, A, 24u, ulong2(0u, k), true);\n"
        "            simdgroup_load(a1, A, 24u, ulong2(8u, k), true);\n"
        "            simdgroup_load(a2, A, 24u, ulong2(16u, k), true);\n"
        "            simdgroup_load(b0, B, 24u, ulong2(0u, k), false);\n"
        "            simdgroup_load(b1, B, 24u, ulong2(8u, k), false);\n"
        "            simdgroup_load(b2, B, 24u, ulong2(16u, k), false);\n"
        "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c02, a0, b2, c02);\n"
        "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "            simdgroup_multiply_accumulate(c12, a1, b2, c12);\n"
        "            simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
        "            simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
        "            simdgroup_multiply_accumulate(c22, a2, b2, c22);\n"
        "        }\n"
        "        simdgroup_store(c00, C, 24u, ulong2(0u, 0u), false);\n"
        "        simdgroup_store(c01, C, 24u, ulong2(8u, 0u), false);\n"
        "        simdgroup_store(c02, C, 24u, ulong2(16u, 0u), false);\n"
        "        simdgroup_store(c10, C, 24u, ulong2(0u, 8u), false);\n"
        "        simdgroup_store(c11, C, 24u, ulong2(8u, 8u), false);\n"
        "        simdgroup_store(c12, C, 24u, ulong2(16u, 8u), false);\n"
        "        simdgroup_store(c20, C, 24u, ulong2(0u, 16u), false);\n"
        "        simdgroup_store(c21, C, 24u, ulong2(8u, 16u), false);\n"
        "        simdgroup_store(c22, C, 24u, ulong2(16u, 16u), false);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    uint r0 = (LD == 32u) ? ((sg >> 1) * 16u) : 0u;\n"
        "    uint c0 = (LD == 32u) ? ((sg & 1u) * 16u) : 0u;\n"
        "    if (LD == 16u && sg > 0u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "    for (uint k = 0u; k < LD; k += 8u) {\n"
        "        simdgroup_float8x8 a0, a1, b0, b1;\n"
        "        simdgroup_load(a0, A, LD, ulong2(r0, k), true);\n"
        "        simdgroup_load(a1, A, LD, ulong2(r0 + 8u, k), true);\n"
        "        simdgroup_load(b0, B, LD, ulong2(c0, k), false);\n"
        "        simdgroup_load(b1, B, LD, ulong2(c0 + 8u, k), false);\n"
        "        simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "        simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "        simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "        simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "    }\n"
        "    simdgroup_store(c00, C, LD, ulong2(c0, r0), false);\n"
        "    simdgroup_store(c01, C, LD, ulong2(c0 + 8u, r0), false);\n"
        "    simdgroup_store(c10, C, LD, ulong2(c0, r0 + 8u), false);\n"
        "    simdgroup_store(c11, C, LD, ulong2(c0 + 8u, r0 + 8u), false);\n"
        "    if (LD == 16u) simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    else threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "// ---- Threadgroup SRAM Helpers (LD=16/24 TG=32, LD=32 TG=128) ----\n"
        "template<uint TG>\n"
        "static inline void tg_sync() {\n"
        "    if (TG == 32u) simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    else threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "template<uint TG>\n"
        "static inline float tg_max_nan(float val, uint nf, uint tid, threadgroup float *sred) {\n"
        "    if (TG == 32u) {\n"
        "        if (simd_any(nf != 0u)) return NAN;\n"
        "        return simd_max(val);\n"
        "    }\n"
        "    sred[tid] = nf ? NAN : val;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = TG >> 1; s > 0u; s >>= 1) {\n"
        "        if (tid < s) {\n"
        "            float a = sred[tid], b = sred[tid + s];\n"
        "            sred[tid] = (isnan(a) || isnan(b)) ? NAN : fmax(a, b);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float r = sred[0];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return r;\n"
        "}\n"
        "\n"
        "template<uint TG>\n"
        "static inline float tg_sum_f(float val, uint tid, threadgroup float *sred) {\n"
        "    if (TG == 32u) return simd_sum(val);\n"
        "    sred[tid] = val;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = TG >> 1; s > 0u; s >>= 1) {\n"
        "        if (tid < s) sred[tid] += sred[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float r = sred[0];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return r;\n"
        "}\n"
        "\n"
        "template<uint LD, uint TG>\n"
        "static inline void tg_zero(threadgroup float *M, uint tid) {\n"
        "    for (uint i = tid; i < LD * LD; i += TG) M[i] = 0.0f;\n"
        "    tg_sync<TG>();\n"
        "}\n"
        "\n"
        "template<uint LD, uint TG>\n"
        "static inline void tg_copy(threadgroup const float *src,\n"
        "                           threadgroup float *dst, uint tid) {\n"
        "    for (uint i = tid; i < LD * LD; i += TG) dst[i] = src[i];\n"
        "    tg_sync<TG>();\n"
        "}\n"
        "\n"
        "template<uint LD, uint TG>\n"
        "static inline void tg_sym(threadgroup float *M, uint n, uint tid) {\n"
        "    for (uint idx = tid; idx < n * n; idx += TG) {\n"
        "        uint i = idx / n, j = idx - i * n;\n"
        "        if (i < j) {\n"
        "            float v = 0.5f * M[i * LD + j] + 0.5f * M[j * LD + i];\n"
        "            M[i * LD + j] = v;\n"
        "            M[j * LD + i] = v;\n"
        "        }\n"
        "    }\n"
        "    tg_sync<TG>();\n"
        "}\n"
        "\n"
        "template<uint LD, uint TG>\n"
        "static inline float tg_frob(threadgroup const float *M, uint rows,\n"
        "                            uint cols, uint tid,\n"
        "                            threadgroup float *sred) {\n"
        "    float lmx = 0.0f;\n"
        "    uint nf = 0u;\n"
        "    for (uint idx = tid; idx < rows * cols; idx += TG) {\n"
        "        uint r = idx / cols, c = idx - r * cols;\n"
        "        float v = M[r * LD + c];\n"
        "        if (!isfinite(v)) nf = 1u;\n"
        "        else lmx = fmax(lmx, fabs(v));\n"
        "    }\n"
        "    float mx = tg_max_nan<TG>(lmx, nf, tid, sred);\n"
        "    if (isnan(mx) || mx == 0.0f) return mx;\n"
        "    float lss = 0.0f;\n"
        "    for (uint idx = tid; idx < rows * cols; idx += TG) {\n"
        "        uint r = idx / cols, c = idx - r * cols;\n"
        "        float v = M[r * LD + c] / mx;\n"
        "        lss = fma(v, v, lss);\n"
        "    }\n"
        "    return mx * sqrt(tg_sum_f<TG>(lss, tid, sred));\n"
        "}\n"
        "\n"
        "// Scaled lower-triangular Cholesky A = L * L^T (n <= LD) in SRAM.\n"
        "// Returns 1 on SPD success, 0 on failure (broadcast to all threads).\n"
        "template<uint LD, uint TG>\n"
        "static inline int tg_chol(threadgroup const float *A,\n"
        "                          threadgroup float *L, uint n, uint tid,\n"
        "                          threadgroup float *sred,\n"
        "                          threadgroup int *sok) {\n"
        "    float lmx = 0.0f;\n"
        "    uint nf = 0u;\n"
        "    for (uint idx = tid; idx < n * n; idx += TG) {\n"
        "        uint r = idx / n, c = idx - r * n;\n"
        "        float v = A[r * LD + c];\n"
        "        if (!isfinite(v)) nf = 1u;\n"
        "        else lmx = fmax(lmx, fabs(v));\n"
        "    }\n"
        "    float mx = tg_max_nan<TG>(lmx, nf, tid, sred);\n"
        "    if (tid == 0u) *sok = (isfinite(mx) && mx > 0.0f) ? 1 : 0;\n"
        "    tg_sync<TG>();\n"
        "    if (*sok == 0) return 0;\n"
        "    for (uint i = tid; i < LD * LD; i += TG) L[i] = 0.0f;\n"
        "    tg_sync<TG>();\n"
        "    float s_rt = precise::sqrt(mx);\n"
        "    for (uint j = 0u; j < n; j++) {\n"
        "        if (tid == 0u) {\n"
        "            float sum = A[j * LD + j] / mx;\n"
        "            for (uint k = 0u; k < j; k++) {\n"
        "                float ljk = L[j * LD + k];\n"
        "                sum = fma(-ljk, ljk, sum);\n"
        "            }\n"
        "            if (!(sum > 0.0f) || !isfinite(sum)) {\n"
        "                *sok = 0;\n"
        "            } else {\n"
        "                L[j * LD + j] = precise::sqrt(sum);\n"
        "            }\n"
        "        }\n"
        "        tg_sync<TG>();\n"
        "        if (*sok == 0) return 0;\n"
        "        float ljj = L[j * LD + j];\n"
        "        for (uint i = j + 1u + tid; i < n; i += TG) {\n"
        "            float sum = A[i * LD + j] / mx;\n"
        "            for (uint k = 0u; k < j; k++) {\n"
        "                sum = fma(-L[i * LD + k], L[j * LD + k], sum);\n"
        "            }\n"
        "            L[i * LD + j] = sum / ljj;\n"
        "        }\n"
        "        tg_sync<TG>();\n"
        "    }\n"
        "    uint bad = 0u;\n"
        "    for (uint idx = tid; idx < n * n; idx += TG) {\n"
        "        uint r = idx / n, c = idx - r * n;\n"
        "        if (c <= r) {\n"
        "            float v = L[r * LD + c] * s_rt;\n"
        "            L[r * LD + c] = v;\n"
        "            if (!isfinite(v)) bad = 1u;\n"
        "        }\n"
        "    }\n"
        "    if (TG == 32u) {\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return simd_any(bad != 0u) ? 0 : 1;\n"
        "    }\n"
        "    if (bad != 0u) *sok = 0;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return *sok;\n"
        "}\n"
        "\n"
        "// Solve L * X = B (n x nrhs, stride LD)\n"
        "template<uint LD, uint TG>\n"
        "static inline void tg_trsm_l(threadgroup const float *L,\n"
        "                             threadgroup const float *B,\n"
        "                             threadgroup float *X, uint n, uint nrhs,\n"
        "                             uint tid) {\n"
        "    for (uint i = tid; i < LD * LD; i += TG) X[i] = 0.0f;\n"
        "    tg_sync<TG>();\n"
        "    for (uint c = tid; c < nrhs; c += TG) {\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            float s = B[i * LD + c];\n"
        "            for (uint k = 0u; k < i; k++) s = fma(-L[i * LD + k], X[k * LD + c], s);\n"
        "            X[i * LD + c] = s / L[i * LD + i];\n"
        "        }\n"
        "    }\n"
        "    tg_sync<TG>();\n"
        "}\n"
        "\n"
        "// Solve L^T * X = B (n x nrhs, stride LD)\n"
        "template<uint LD, uint TG>\n"
        "static inline void tg_trsm_lt(threadgroup const float *L,\n"
        "                              threadgroup const float *B,\n"
        "                              threadgroup float *X, uint n, uint nrhs,\n"
        "                              uint tid) {\n"
        "    for (uint i = tid; i < LD * LD; i += TG) X[i] = 0.0f;\n"
        "    tg_sync<TG>();\n"
        "    for (uint c = tid; c < nrhs; c += TG) {\n"
        "        for (int i = int(n) - 1; i >= 0; i--) {\n"
        "            float s = B[uint(i) * LD + c];\n"
        "            for (uint k = uint(i) + 1u; k < n; k++) {\n"
        "                s = fma(-L[k * LD + uint(i)], X[k * LD + c], s);\n"
        "            }\n"
        "            X[uint(i) * LD + c] = s / L[uint(i) * LD + uint(i)];\n"
        "        }\n"
        "    }\n"
        "    tg_sync<TG>();\n"
        "}\n"
        "\n"
        "// Validate symmetry + PSD/SPD in SRAM. Returns 0, NONFINITE, or RANGE.\n"
        "template<uint LD, uint TG>\n"
        "static inline uint tg_validate_sym(device const float *M_dev,\n"
        "                                   threadgroup float *S,\n"
        "                                   threadgroup float *L_out,\n"
        "                                   threadgroup float *tmp,\n"
        "                                   uint n, bool req_spd, uint tid,\n"
        "                                   threadgroup float *sred,\n"
        "                                   threadgroup int *sok) {\n"
        "    float lmx = 0.0f, lasym = 0.0f;\n"
        "    uint nf = 0u;\n"
        "    for (uint i = tid; i < LD * LD; i += TG) S[i] = 0.0f;\n"
        "    tg_sync<TG>();\n"
        "    for (uint idx = tid; idx < n * n; idx += TG) {\n"
        "        uint r = idx / n, c = idx - r * n;\n"
        "        float a = M_dev[r * n + c];\n"
        "        float b = M_dev[c * n + r];\n"
        "        if (!isfinite(a) || !isfinite(b)) nf = 1u;\n"
        "        else {\n"
        "            lmx = fmax(lmx, fabs(a));\n"
        "            lasym = fmax(lasym, fabs(0.5f * a - 0.5f * b));\n"
        "            S[r * LD + c] = 0.5f * a + 0.5f * b;\n"
        "        }\n"
        "    }\n"
        "    float mx = tg_max_nan<TG>(lmx, nf, tid, sred);\n"
        "    if (isnan(mx)) return CTRL_ST_NONFINITE;\n"
        "    float asym = tg_max_nan<TG>(lasym, 0u, tid, sred);\n"
        "    if (mx == 0.0f) return req_spd ? CTRL_ST_RANGE : 0u;\n"
        "    if (asym > 0.5e-3f * mx) return CTRL_ST_RANGE;\n"
        "    if (req_spd) {\n"
        "        return tg_chol<LD, TG>(S, L_out, n, tid, sred, sok) ? 0u : CTRL_ST_RANGE;\n"
        "    }\n"
        "    float eps = 1.0e-5f * mx;\n"
        "    for (uint i = tid; i < LD * LD; i += TG) tmp[i] = S[i];\n"
        "    tg_sync<TG>();\n"
        "    for (uint i = tid; i < n; i += TG) tmp[i * LD + i] += eps;\n"
        "    tg_sync<TG>();\n"
        "    return tg_chol<LD, TG>(tmp, L_out, n, tid, sred, sok) ? 0u : CTRL_ST_RANGE;\n"
        "}\n"
        "\n"
        "// Parallel partial-pivoting LU in SRAM (P * A = L * U)\n"
        "template<uint LD, uint TG>\n"
        "static inline int tg_lu(threadgroup float *LU, threadgroup uint *piv,\n"
        "                        uint n, uint tid, threadgroup float *sred,\n"
        "                        threadgroup int *sok) {\n"
        "    float lmx = 0.0f;\n"
        "    uint nf = 0u;\n"
        "    for (uint idx = tid; idx < n * n; idx += TG) {\n"
        "        uint r = idx / n, c = idx - r * n;\n"
        "        float v = LU[r * LD + c];\n"
        "        if (!isfinite(v)) nf = 1u;\n"
        "        else lmx = fmax(lmx, fabs(v));\n"
        "    }\n"
        "    float mx = tg_max_nan<TG>(lmx, nf, tid, sred);\n"
        "    if (tid == 0u) *sok = (isfinite(mx) && mx > 0.0f) ? 1 : 0;\n"
        "    for (uint i = tid; i < n; i += TG) piv[i] = i;\n"
        "    tg_sync<TG>();\n"
        "    if (*sok == 0) return 0;\n"
        "    float min_piv = 1.0e-12f * mx;\n"
        "    for (uint k = 0u; k < n; k++) {\n"
        "        uint p = k;\n"
        "        if (TG == 32u) {\n"
        "            float lv = (tid >= k && tid < n) ? fabs(LU[tid * LD + k]) : -1.0f;\n"
        "            float best = simd_max(lv);\n"
        "            if (!(best > min_piv) || !isfinite(best)) return 0;\n"
        "            p = simd_min(lv == best ? tid : 64u);\n"
        "            if (tid == 0u && p != k) { uint tp = piv[k]; piv[k] = piv[p]; piv[p] = tp; }\n"
        "        } else {\n"
        "            if (tid == 0u) {\n"
        "                float best = fabs(LU[k * LD + k]);\n"
        "                for (uint i = k + 1u; i < n; i++) {\n"
        "                    float v = fabs(LU[i * LD + k]);\n"
        "                    if (v > best) { best = v; p = i; }\n"
        "                }\n"
        "                if (!(best > min_piv) || !isfinite(best)) *sok = 0;\n"
        "                else {\n"
        "                    uint tp = piv[k]; piv[k] = piv[p]; piv[p] = tp;\n"
        "                    sred[0] = float(p);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (*sok == 0) return 0;\n"
        "            p = uint(sred[0]);\n"
        "        }\n"
        "        if (p != k) {\n"
        "            for (uint j = tid; j < n; j += TG) {\n"
        "                float tv = LU[k * LD + j];\n"
        "                LU[k * LD + j] = LU[p * LD + j];\n"
        "                LU[p * LD + j] = tv;\n"
        "            }\n"
        "            tg_sync<TG>();\n"
        "        }\n"
        "        float diag = LU[k * LD + k];\n"
        "        uint rem = n - 1u - k;\n"
        "        for (uint r0 = tid; r0 < rem; r0 += TG) {\n"
        "            LU[(k + 1u + r0) * LD + k] /= diag;\n"
        "        }\n"
        "        tg_sync<TG>();\n"
        "        for (uint idx = tid; idx < rem * rem; idx += TG) {\n"
        "            uint r0 = idx / rem, c0 = idx - r0 * rem;\n"
        "            uint i = k + 1u + r0, j = k + 1u + c0;\n"
        "            LU[i * LD + j] = fma(-LU[i * LD + k], LU[k * LD + j], LU[i * LD + j]);\n"
        "        }\n"
        "        tg_sync<TG>();\n"
        "    }\n"
        "    return 1;\n"
        "}\n"
        "\n"
        "// Solve A * X0 = B0 and A * X1 = B1 simultaneously across 2*n columns\n"
        "template<uint LD, uint TG>\n"
        "static inline int tg_lu_solve2(threadgroup const float *LU,\n"
        "                               threadgroup const uint *piv,\n"
        "                               threadgroup const float *B0,\n"
        "                               threadgroup const float *B1,\n"
        "                               threadgroup float *X0,\n"
        "                               threadgroup float *X1,\n"
        "                               uint n, uint tid, threadgroup int *sok) {\n"
        "    if (tid == 0u) *sok = 1;\n"
        "    for (uint i = tid; i < LD * LD; i += TG) { X0[i] = 0.0f; X1[i] = 0.0f; }\n"
        "    tg_sync<TG>();\n"
        "    uint bad = 0u;\n"
        "    for (uint col = tid; col < 2u * n; col += TG) {\n"
        "        bool second = (col >= n);\n"
        "        uint c = second ? (col - n) : col;\n"
        "        threadgroup const float *B = second ? B1 : B0;\n"
        "        threadgroup float *X = second ? X1 : X0;\n"
        "        for (uint i = 0u; i < n; i++) X[i * LD + c] = B[piv[i] * LD + c];\n"
        "        for (uint i = 1u; i < n; i++) {\n"
        "            float s = X[i * LD + c];\n"
        "            for (uint k = 0u; k < i; k++) s = fma(-LU[i * LD + k], X[k * LD + c], s);\n"
        "            X[i * LD + c] = s;\n"
        "        }\n"
        "        for (int i = int(n) - 1; i >= 0; i--) {\n"
        "            float s = X[uint(i) * LD + c];\n"
        "            for (uint k = uint(i) + 1u; k < n; k++) {\n"
        "                s = fma(-LU[uint(i) * LD + k], X[k * LD + c], s);\n"
        "            }\n"
        "            float v = s / LU[uint(i) * LD + uint(i)];\n"
        "            if (!isfinite(v)) bad = 1u;\n"
        "            X[uint(i) * LD + c] = v;\n"
        "        }\n"
        "    }\n"
        "    if (TG == 32u) {\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return simd_any(bad != 0u) ? 0 : 1;\n"
        "    }\n"
        "    if (bad != 0u) *sok = 0;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return *sok;\n"
        "}\n"
        "\n"
        "// Solve A * X = B using LU in SRAM (parallel over RHS columns)\n"
        "template<uint LD, uint TG>\n"
        "static inline int tg_lu_solve(threadgroup const float *LU,\n"
        "                              threadgroup const uint *piv,\n"
        "                              threadgroup const float *B,\n"
        "                              threadgroup float *X, uint n, uint nrhs,\n"
        "                              uint tid, threadgroup int *sok) {\n"
        "    if (tid == 0u) *sok = 1;\n"
        "    for (uint i = tid; i < LD * LD; i += TG) X[i] = 0.0f;\n"
        "    tg_sync<TG>();\n"
        "    uint bad = 0u;\n"
        "    for (uint c = tid; c < nrhs; c += TG) {\n"
        "        for (uint i = 0u; i < n; i++) X[i * LD + c] = B[piv[i] * LD + c];\n"
        "        for (uint i = 1u; i < n; i++) {\n"
        "            float s = X[i * LD + c];\n"
        "            for (uint k = 0u; k < i; k++) s = fma(-LU[i * LD + k], X[k * LD + c], s);\n"
        "            X[i * LD + c] = s;\n"
        "        }\n"
        "        for (int i = int(n) - 1; i >= 0; i--) {\n"
        "            float s = X[uint(i) * LD + c];\n"
        "            for (uint k = uint(i) + 1u; k < n; k++) {\n"
        "                s = fma(-LU[uint(i) * LD + k], X[k * LD + c], s);\n"
        "            }\n"
        "            float v = s / LU[uint(i) * LD + uint(i)];\n"
        "            if (!isfinite(v)) bad = 1u;\n"
        "            X[uint(i) * LD + c] = v;\n"
        "        }\n"
        "    }\n"
        "    if (TG == 32u) {\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return simd_any(bad != 0u) ? 0 : 1;\n"
        "    }\n"
        "    if (bad != 0u) *sok = 0;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return *sok;\n"
        "}\n"
        "\n"
        "// Solve A^T * X = B using LU in SRAM (uses tmp buffer Y of size LD*LD)\n"
        "template<uint LD, uint TG>\n"
        "static inline int tg_lu_solve_t(threadgroup const float *LU,\n"
        "                                threadgroup const uint *piv,\n"
        "                                threadgroup const float *B,\n"
        "                                threadgroup float *Y,\n"
        "                                threadgroup float *X, uint n, uint nrhs,\n"
        "                                uint tid, threadgroup int *sok) {\n"
        "    if (tid == 0u) *sok = 1;\n"
        "    for (uint i = tid; i < LD * LD; i += TG) X[i] = 0.0f;\n"
        "    tg_sync<TG>();\n"
        "    uint bad = 0u;\n"
        "    for (uint c = tid; c < nrhs; c += TG) {\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            float s = B[i * LD + c];\n"
        "            for (uint k = 0u; k < i; k++) s = fma(-LU[k * LD + i], Y[k * LD + c], s);\n"
        "            float v = s / LU[i * LD + i];\n"
        "            if (!isfinite(v)) bad = 1u;\n"
        "            Y[i * LD + c] = v;\n"
        "        }\n"
        "        for (int i = int(n) - 1; i >= 0; i--) {\n"
        "            float s = Y[uint(i) * LD + c];\n"
        "            for (uint k = uint(i) + 1u; k < n; k++) {\n"
        "                s = fma(-LU[k * LD + uint(i)], Y[k * LD + c], s);\n"
        "            }\n"
        "            Y[uint(i) * LD + c] = s;\n"
        "            X[piv[uint(i)] * LD + c] = s;\n"
        "        }\n"
        "    }\n"
        "    if (TG == 32u) {\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return simd_any(bad != 0u) ? 0 : 1;\n"
        "    }\n"
        "    if (bad != 0u) *sok = 0;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return *sok;\n"
        "}\n"
        "\n"
        "// Parallel tournament One-Sided Hestenes-Jacobi SVD in SRAM:\n"
        "// Z_in (n x n, stride LD) -> U (in W), sigma[n], V (stride LD)\n"
        "template<uint LD, uint TG>\n"
        "static inline int tg_svd_jacobi(threadgroup const float *Z_in,\n"
        "                                threadgroup float *W,\n"
        "                                threadgroup float *V,\n"
        "                                threadgroup float *sig,\n"
        "                                uint n, uint tid,\n"
        "                                threadgroup float *sred,\n"
        "                                threadgroup int *sok) {\n"
        "    float lmx = 0.0f;\n"
        "    uint nf = 0u;\n"
        "    for (uint idx = tid; idx < n * n; idx += TG) {\n"
        "        uint r = idx / n, c = idx - r * n;\n"
        "        float v = Z_in[r * LD + c];\n"
        "        if (!isfinite(v)) nf = 1u;\n"
        "        else lmx = fmax(lmx, fabs(v));\n"
        "    }\n"
        "    float mx = tg_max_nan<TG>(lmx, nf, tid, sred);\n"
        "    if (isnan(mx)) return 0;\n"
        "    for (uint idx = tid; idx < LD * LD; idx += TG) {\n"
        "        uint r = idx / LD, c = idx - r * LD;\n"
        "        V[idx] = (r == c && r < n) ? 1.0f : 0.0f;\n"
        "        W[idx] = (r < n && c < n && mx > 0.0f) ? (Z_in[idx] / mx) : 0.0f;\n"
        "    }\n"
        "    tg_sync<TG>();\n"
        "    if (mx == 0.0f) {\n"
        "        for (uint i = tid; i < n; i += TG) sig[i] = 0.0f;\n"
        "        for (uint idx = tid; idx < LD * LD; idx += TG) W[idx] = V[idx];\n"
        "        tg_sync<TG>();\n"
        "        return 1;\n"
        "    }\n"
        "    // Cyclic parallel pairing: np = even >= n, np/2 disjoint pairs/step\n"
        "    uint np = (n + 1u) & ~1u;\n"
        "    uint half_p = np >> 1;\n"
        "    for (uint sweep = 0u; sweep < 20u; sweep++) {\n"
        "        if (TG != 32u) {\n"
        "            if (tid == 0u) *sok = 0;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        uint loc_rot = 0u;\n"
        "        for (uint step = 0u; step < np - 1u; step++) {\n"
        "            if (tid < half_p) {\n"
        "                uint a = (tid == 0u) ? 0u : (((tid - 1u + step) % (np - 1u)) + 1u);\n"
        "                uint b = ((np - 2u - tid + step) % (np - 1u)) + 1u;\n"
        "                uint p = a < b ? a : b;\n"
        "                uint q = a < b ? b : a;\n"
        "                if (p < n && q < n) {\n"
        "                    float gpp = 0.0f, gqq = 0.0f, gpq = 0.0f;\n"
        "                    for (uint i = 0u; i < n; i++) {\n"
        "                        float wp = W[i * LD + p], wq = W[i * LD + q];\n"
        "                        gpp = fma(wp, wp, gpp);\n"
        "                        gqq = fma(wq, wq, gqq);\n"
        "                        gpq = fma(wp, wq, gpq);\n"
        "                    }\n"
        "                    float den = sqrt(gpp) * sqrt(gqq);\n"
        "                    if (den > 0.0f && fabs(gpq) > 1.0e-7f * den) {\n"
        "                        loc_rot = 1u;\n"
        "                        float tau = (gqq - gpp) / (2.0f * gpq);\n"
        "                        float t = (tau >= 0.0f)\n"
        "                                      ? (1.0f / (tau + ctrl_hypot_safe(1.0f, tau)))\n"
        "                                      : (-1.0f / (-tau + ctrl_hypot_safe(1.0f, tau)));\n"
        "                        float c = 1.0f / sqrt(fma(t, t, 1.0f));\n"
        "                        float s = t * c;\n"
        "                        for (uint i = 0u; i < n; i++) {\n"
        "                            float wp = W[i * LD + p], wq = W[i * LD + q];\n"
        "                            W[i * LD + p] = fma(c, wp, -s * wq);\n"
        "                            W[i * LD + q] = fma(s, wp, c * wq);\n"
        "                            float vp = V[i * LD + p], vq = V[i * LD + q];\n"
        "                            V[i * LD + p] = fma(c, vp, -s * vq);\n"
        "                            V[i * LD + q] = fma(s, vp, c * vq);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            tg_sync<TG>();\n"
        "        }\n"
        "        if (TG == 32u) {\n"
        "            if (!simd_any(loc_rot != 0u)) break;\n"
        "        } else {\n"
        "            if (loc_rot != 0u) *sok = 1;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (*sok == 0) break;\n"
        "        }\n"
        "    }\n"
        "    // Compute norms & normalize U in W, then sort columns descending\n"
        "    if (tid < n) {\n"
        "        float cmx = 0.0f;\n"
        "        for (uint i = 0u; i < n; i++) cmx = fmax(cmx, fabs(W[i * LD + tid]));\n"
        "        float ss = 0.0f;\n"
        "        if (cmx > 0.0f) {\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float r = W[i * LD + tid] / cmx;\n"
        "                ss = fma(r, r, ss);\n"
        "            }\n"
        "        }\n"
        "        float sj = cmx * sqrt(ss);\n"
        "        sig[tid] = sj;\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            W[i * LD + tid] = sj > 0.0f ? (W[i * LD + tid] / sj) : (i == tid ? 1.0f : 0.0f);\n"
        "        }\n"
        "    }\n"
        "    tg_sync<TG>();\n"
        "    if (tid == 0u) {\n"
        "        *sok = 1;\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            uint best = i;\n"
        "            for (uint j = i + 1u; j < n; j++) {\n"
        "                if (sig[j] > sig[best]) best = j;\n"
        "            }\n"
        "            if (best != i) {\n"
        "                float ts = sig[i]; sig[i] = sig[best]; sig[best] = ts;\n"
        "                for (uint r = 0u; r < n; r++) {\n"
        "                    float tw = W[r * LD + i]; W[r * LD + i] = W[r * LD + best]; W[r * LD + best] = tw;\n"
        "                    float tv = V[r * LD + i]; V[r * LD + i] = V[r * LD + best]; V[r * LD + best] = tv;\n"
        "                }\n"
        "            }\n"
        "            float sc_v = sig[i] * mx;\n"
        "            if (!isfinite(sc_v)) *sok = 0;\n"
        "            sig[i] = sc_v;\n"
        "        }\n"
        "    }\n"
        "    tg_sync<TG>();\n"
        "    return *sok;\n"
        "}\n"
        "\n"
        "// PSD square-root factor W = L * L^T (Cholesky fast path + parallel Jacobi fallback)\n"
        "template<uint LD, uint TG>\n"
        "static inline int tg_psd_sqrt(threadgroup const float *W,\n"
        "                              threadgroup float *L,\n"
        "                              threadgroup float *V,\n"
        "                              threadgroup float *tmp,\n"
        "                              uint n, uint tid,\n"
        "                              threadgroup float *sred,\n"
        "                              threadgroup int *sok) {\n"
        "    if (tg_chol<LD, TG>(W, L, n, tid, sred, sok)) return 1;\n"
        "    // Parallel cyclic two-sided symmetric Jacobi fallback (rank-deficient PSD case)\n"
        "    tg_copy<LD, TG>(W, tmp, tid);\n"
        "    float mx = tg_frob<LD, TG>(W, n, n, tid, sred);\n"
        "    if (!isfinite(mx)) return 0;\n"
        "    for (uint idx = tid; idx < LD * LD; idx += TG) {\n"
        "        uint r = idx / LD, c = idx - r * LD;\n"
        "        V[idx] = (r == c && r < n) ? 1.0f : 0.0f;\n"
        "        L[idx] = 0.0f;\n"
        "        if (mx > 0.0f && r < n && c < n) tmp[idx] /= mx;\n"
        "    }\n"
        "    tg_sync<TG>();\n"
        "    if (mx == 0.0f) return 1;\n"
        "    uint np = (n + 1u) & ~1u;\n"
        "    uint half_p = np >> 1;\n"
        "    for (uint sw = 0u; sw < 24u; sw++) {\n"
        "        float loff = 0.0f;\n"
        "        for (uint idx = tid; idx < n * n; idx += TG) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            if (r < c) loff = fmax(loff, fabs(tmp[r * LD + c]));\n"
        "        }\n"
        "        if (tg_max_nan<TG>(loff, 0u, tid, sred) <= 1.0e-7f) break;\n"
        "        for (uint step = 0u; step < np - 1u; step++) {\n"
        "            uint p = n, q = n;\n"
        "            float cs = 1.0f, sn = 0.0f;\n"
        "            bool do_rot = false;\n"
        "            if (tid < half_p) {\n"
        "                uint a = (tid == 0u) ? 0u : (((tid - 1u + step) % (np - 1u)) + 1u);\n"
        "                uint b = ((np - 2u - tid + step) % (np - 1u)) + 1u;\n"
        "                p = a < b ? a : b;\n"
        "                q = a < b ? b : a;\n"
        "                if (p < n && q < n) {\n"
        "                    float apq = tmp[p * LD + q];\n"
        "                    if (fabs(apq) > 1.0e-8f) {\n"
        "                        float app = tmp[p * LD + p], aqq = tmp[q * LD + q];\n"
        "                        float tau = (aqq - app) / (2.0f * apq);\n"
        "                        float t = (tau >= 0.0f)\n"
        "                                      ? (1.0f / (tau + ctrl_hypot_safe(1.0f, tau)))\n"
        "                                      : (-1.0f / (-tau + ctrl_hypot_safe(1.0f, tau)));\n"
        "                        cs = 1.0f / sqrt(fma(t, t, 1.0f));\n"
        "                        sn = t * cs;\n"
        "                        do_rot = true;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            tg_sync<TG>();\n"
        "            if (do_rot) {\n"
        "                for (uint k = 0u; k < n; k++) {\n"
        "                    float akp = tmp[k * LD + p], akq = tmp[k * LD + q];\n"
        "                    tmp[k * LD + p] = fma(cs, akp, -sn * akq);\n"
        "                    tmp[k * LD + q] = fma(sn, akp, cs * akq);\n"
        "                    float vkp = V[k * LD + p], vkq = V[k * LD + q];\n"
        "                    V[k * LD + p] = fma(cs, vkp, -sn * vkq);\n"
        "                    V[k * LD + q] = fma(sn, vkp, cs * vkq);\n"
        "                }\n"
        "            }\n"
        "            tg_sync<TG>();\n"
        "            if (do_rot) {\n"
        "                for (uint k = 0u; k < n; k++) {\n"
        "                    float apk = tmp[p * LD + k], aqk = tmp[q * LD + k];\n"
        "                    tmp[p * LD + k] = fma(cs, apk, -sn * aqk);\n"
        "                    tmp[q * LD + k] = fma(sn, apk, cs * aqk);\n"
        "                }\n"
        "            }\n"
        "            tg_sync<TG>();\n"
        "        }\n"
        "        tg_sym<LD, TG>(tmp, n, tid);\n"
        "    }\n"
        "    float lwmax = 0.0f;\n"
        "    uint wbad = 0u;\n"
        "    for (uint i = tid; i < n; i += TG) {\n"
        "        float wi = tmp[i * LD + i] * mx;\n"
        "        if (!isfinite(wi)) wbad = 1u;\n"
        "        else lwmax = fmax(lwmax, wi);\n"
        "    }\n"
        "    float wmax = tg_max_nan<TG>(lwmax, wbad, tid, sred);\n"
        "    if (isnan(wmax)) return 0;\n"
        "    float ntol = -1.0e-3f * (wmax > 0.0f ? wmax : 1.0f);\n"
        "    uint neg = 0u;\n"
        "    for (uint j = tid; j < n; j += TG) {\n"
        "        float wj = tmp[j * LD + j] * mx;\n"
        "        if (wj < ntol) neg = 1u;\n"
        "        else {\n"
        "            float sj = wj > 0.0f ? sqrt(wj) : 0.0f;\n"
        "            for (uint i = 0u; i < n; i++) L[i * LD + j] = V[i * LD + j] * sj;\n"
        "        }\n"
        "    }\n"
        "    if (isnan(tg_max_nan<TG>(0.0f, neg, tid, sred))) return 0;\n"
        "    tg_sync<TG>();\n"
        "    return 1;\n"
        "}\n"
        "\n"
        "// Householder Hessenberg + Francis Double-Shift QR Real Schur in SRAM\n"
        "template<uint LD>\n"
        "static inline int dev_real_schur(threadgroup float *H,\n"
        "                                 threadgroup float *U, uint n) {\n"
        "    float mx = 0.0f;\n"
        "    for (uint i = 0u; i < n; i++)\n"
        "        for (uint j = 0u; j < n; j++) {\n"
        "            float av = fabs(H[i * LD + j]);\n"
        "            if (!isfinite(av)) return 0;\n"
        "            mx = fmax(mx, av);\n"
        "        }\n"
        "    for (uint i = 0u; i < LD; i++)\n"
        "        for (uint j = 0u; j < LD; j++)\n"
        "            U[i * LD + j] = (i == j && i < n) ? 1.0f : 0.0f;\n"
        "    if (mx == 0.0f) return 1;\n"
        "    for (uint i = 0u; i < n; i++)\n"
        "        for (uint j = 0u; j < n; j++) H[i * LD + j] /= mx;\n"
        "    for (uint k = 0u; k + 2u < n; k++) {\n"
        "        float cmx = 0.0f;\n"
        "        for (uint i = k + 1u; i < n; i++) cmx = fmax(cmx, fabs(H[i * LD + k]));\n"
        "        if (cmx == 0.0f) continue;\n"
        "        float v[32];\n"
        "        float ss = 0.0f;\n"
        "        for (uint i = k + 1u; i < n; i++) {\n"
        "            v[i] = H[i * LD + k] / cmx;\n"
        "            ss = fma(v[i], v[i], ss);\n"
        "        }\n"
        "        float nrm = sqrt(ss);\n"
        "        float v0 = v[k + 1u] + (v[k + 1u] >= 0.0f ? nrm : -nrm);\n"
        "        if (v0 == 0.0f) continue;\n"
        "        v[k + 1u] = 1.0f;\n"
        "        float v2 = 1.0f;\n"
        "        for (uint i = k + 2u; i < n; i++) { v[i] /= v0; v2 = fma(v[i], v[i], v2); }\n"
        "        float beta = 2.0f / v2;\n"
        "        for (uint j = k; j < n; j++) {\n"
        "            float dot = 0.0f;\n"
        "            for (uint i = k + 1u; i < n; i++) dot = fma(v[i], H[i * LD + j], dot);\n"
        "            float d = beta * dot;\n"
        "            for (uint i = k + 1u; i < n; i++) H[i * LD + j] = fma(-d, v[i], H[i * LD + j]);\n"
        "        }\n"
        "        for (uint i = k + 2u; i < n; i++) H[i * LD + k] = 0.0f;\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            float dot = 0.0f;\n"
        "            for (uint j = k + 1u; j < n; j++) dot = fma(H[i * LD + j], v[j], dot);\n"
        "            float d = beta * dot;\n"
        "            for (uint j = k + 1u; j < n; j++) H[i * LD + j] = fma(-d, v[j], H[i * LD + j]);\n"
        "        }\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            float dot = 0.0f;\n"
        "            for (uint j = k + 1u; j < n; j++) dot = fma(U[i * LD + j], v[j], dot);\n"
        "            float d = beta * dot;\n"
        "            for (uint j = k + 1u; j < n; j++) U[i * LD + j] = fma(-d, v[j], U[i * LD + j]);\n"
        "        }\n"
        "    }\n"
        "    const float eps = 1.1920929e-7f;\n"
        "    int hi = int(n) - 1;\n"
        "    uint tot_it = 0u, blk_it = 0u, max_it = 60u * n + 64u;\n"
        "    while (hi > 0 && tot_it < max_it) {\n"
        "        int lo = hi;\n"
        "        while (lo > 0) {\n"
        "            float s = fabs(H[(lo - 1) * LD + (lo - 1)]) + fabs(H[lo * LD + lo]);\n"
        "            if (s == 0.0f) s = 1.0f;\n"
        "            if (fabs(H[lo * LD + (lo - 1)]) <= eps * s) {\n"
        "                H[lo * LD + (lo - 1)] = 0.0f; break;\n"
        "            }\n"
        "            lo--;\n"
        "        }\n"
        "        if (lo == hi) { hi--; blk_it = 0u; continue; }\n"
        "        if (lo == hi - 1) {\n"
        "            float a = H[lo * LD + lo], b = H[lo * LD + hi];\n"
        "            float c = H[hi * LD + lo], d = H[hi * LD + hi];\n"
        "            float p = 0.5f * (a - d), disc = fma(p, p, b * c);\n"
        "            if (disc >= 0.0f && c != 0.0f) {\n"
        "                float z = p + (p >= 0.0f ? sqrt(disc) : -sqrt(disc));\n"
        "                float r = ctrl_hypot_safe(z, c);\n"
        "                if (r > 0.0f) {\n"
        "                    float cs = z / r, sn = c / r;\n"
        "                    for (uint j = uint(lo); j < n; j++) {\n"
        "                        float t0 = H[lo * LD + j], t1 = H[hi * LD + j];\n"
        "                        H[lo * LD + j] = fma(cs, t0, sn * t1);\n"
        "                        H[hi * LD + j] = fma(-sn, t0, cs * t1);\n"
        "                    }\n"
        "                    for (uint i = 0u; i <= uint(hi); i++) {\n"
        "                        float t0 = H[i * LD + lo], t1 = H[i * LD + hi];\n"
        "                        H[i * LD + lo] = fma(cs, t0, sn * t1);\n"
        "                        H[i * LD + hi] = fma(-sn, t0, cs * t1);\n"
        "                    }\n"
        "                    for (uint i = 0u; i < n; i++) {\n"
        "                        float t0 = U[i * LD + lo], t1 = U[i * LD + hi];\n"
        "                        U[i * LD + lo] = fma(cs, t0, sn * t1);\n"
        "                        U[i * LD + hi] = fma(-sn, t0, cs * t1);\n"
        "                    }\n"
        "                    H[hi * LD + lo] = 0.0f;\n"
        "                }\n"
        "            }\n"
        "            hi -= 2; blk_it = 0u; continue;\n"
        "        }\n"
        "        blk_it++; tot_it++;\n"
        "        float s_tr, t_det;\n"
        "        if (blk_it == 10u || blk_it == 20u || (blk_it % 15u) == 0u) {\n"
        "            float sc = fabs(H[hi * LD + (hi - 1)]) + fabs(H[(hi - 1) * LD + (hi - 2)]);\n"
        "            s_tr = 1.5f * sc; t_det = 0.75f * sc * sc;\n"
        "        } else {\n"
        "            float h11 = H[(hi - 1) * LD + (hi - 1)], h12 = H[(hi - 1) * LD + hi];\n"
        "            float h21 = H[hi * LD + (hi - 1)], h22 = H[hi * LD + hi];\n"
        "            s_tr = h11 + h22; t_det = fma(h11, h22, -h12 * h21);\n"
        "        }\n"
        "        float h00 = H[lo * LD + lo], h01 = H[lo * LD + (lo + 1)];\n"
        "        float h10 = H[(lo + 1) * LD + lo], h11 = H[(lo + 1) * LD + (lo + 1)];\n"
        "        float h21 = H[(lo + 2) * LD + (lo + 1)];\n"
        "        float x = fma(h00, h00 - s_tr, fma(h01, h10, t_det));\n"
        "        float y = h10 * (h00 + h11 - s_tr), z = h10 * h21;\n"
        "        for (int k = lo; k <= hi - 1; k++) {\n"
        "            int nr = (k < hi - 1) ? 3 : 2;\n"
        "            float sc = fabs(x) + fabs(y) + (nr == 3 ? fabs(z) : 0.0f);\n"
        "            if (sc == 0.0f) {\n"
        "                if (k + 1 <= hi - 1) {\n"
        "                    x = H[(k + 1) * LD + k]; y = H[(k + 2) * LD + k];\n"
        "                    z = (k + 3 <= hi) ? H[(k + 3) * LD + k] : 0.0f;\n"
        "                }\n"
        "                continue;\n"
        "            }\n"
        "            float xs = x / sc, ys = y / sc, zs = nr == 3 ? (z / sc) : 0.0f;\n"
        "            float nrm = sqrt(fma(xs, xs, fma(ys, ys, zs * zs)));\n"
        "            if (xs < 0.0f) nrm = -nrm;\n"
        "            float v0 = xs + nrm;\n"
        "            if (v0 == 0.0f) continue;\n"
        "            float v1 = ys / v0, v2 = nr == 3 ? (zs / v0) : 0.0f;\n"
        "            float beta = 2.0f / fma(v1, v1, fma(v2, v2, 1.0f));\n"
        "            int c0 = k > lo ? k - 1 : lo;\n"
        "            for (uint j = uint(c0); j < n; j++) {\n"
        "                float dot = H[k * LD + j] + v1 * H[(k + 1) * LD + j] +\n"
        "                            (nr == 3 ? v2 * H[(k + 2) * LD + j] : 0.0f);\n"
        "                float d = beta * dot;\n"
        "                H[k * LD + j] -= d;\n"
        "                H[(k + 1) * LD + j] = fma(-d, v1, H[(k + 1) * LD + j]);\n"
        "                if (nr == 3) H[(k + 2) * LD + j] = fma(-d, v2, H[(k + 2) * LD + j]);\n"
        "            }\n"
        "            if (k > lo) {\n"
        "                H[(k + 1) * LD + (k - 1)] = 0.0f;\n"
        "                if (nr == 3) H[(k + 2) * LD + (k - 1)] = 0.0f;\n"
        "            }\n"
        "            int r1 = k + 3 < hi ? k + 3 : hi;\n"
        "            for (int i = 0; i <= r1; i++) {\n"
        "                float dot = H[i * LD + k] + v1 * H[i * LD + (k + 1)] +\n"
        "                            (nr == 3 ? v2 * H[i * LD + (k + 2)] : 0.0f);\n"
        "                float d = beta * dot;\n"
        "                H[i * LD + k] -= d;\n"
        "                H[i * LD + (k + 1)] = fma(-d, v1, H[i * LD + (k + 1)]);\n"
        "                if (nr == 3) H[i * LD + (k + 2)] = fma(-d, v2, H[i * LD + (k + 2)]);\n"
        "            }\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float dot = U[i * LD + k] + v1 * U[i * LD + (k + 1)] +\n"
        "                            (nr == 3 ? v2 * U[i * LD + (k + 2)] : 0.0f);\n"
        "                float d = beta * dot;\n"
        "                U[i * LD + k] -= d;\n"
        "                U[i * LD + (k + 1)] = fma(-d, v1, U[i * LD + (k + 1)]);\n"
        "                if (nr == 3) U[i * LD + (k + 2)] = fma(-d, v2, U[i * LD + (k + 2)]);\n"
        "            }\n"
        "            if (k + 1 <= hi - 1) {\n"
        "                x = H[(k + 1) * LD + k]; y = H[(k + 2) * LD + k];\n"
        "                z = (k + 3 <= hi) ? H[(k + 3) * LD + k] : 0.0f;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (hi > 0) return 0;\n"
        "    for (uint i = 0u; i < n; i++)\n"
        "        for (uint j = 0u; j < n; j++) {\n"
        "            H[i * LD + j] *= mx;\n"
        "            if (!isfinite(H[i * LD + j]) || !isfinite(U[i * LD + j])) return 0;\n"
        "        }\n"
        "    return 1;\n"
        "}\n"
        "\n"
        "static inline int dev_solve_tiny4(thread float M[4][4],\n"
        "                                  thread float rhs[4],\n"
        "                                  thread float x[4], uint k,\n"
        "                                  float ref_scale) {\n"
        "    uint cp[4] = {0u, 1u, 2u, 3u};\n"
        "    float piv_tol = 1.0e-7f * (ref_scale > 0.0f ? ref_scale : 1.0f);\n"
        "    for (uint p = 0u; p < k; p++) {\n"
        "        uint br = p, bc = p; float best = 0.0f;\n"
        "        for (uint r = p; r < k; r++)\n"
        "            for (uint c = p; c < k; c++) {\n"
        "                float av = fabs(M[r][c]);\n"
        "                if (!isfinite(av)) return 0;\n"
        "                if (av > best) { best = av; br = r; bc = c; }\n"
        "            }\n"
        "        if (!(best > piv_tol) || !isfinite(best)) return 0;\n"
        "        if (br != p) {\n"
        "            for (uint c = 0u; c < k; c++) { float t = M[p][c]; M[p][c] = M[br][c]; M[br][c] = t; }\n"
        "            float tr = rhs[p]; rhs[p] = rhs[br]; rhs[br] = tr;\n"
        "        }\n"
        "        if (bc != p) {\n"
        "            for (uint r = 0u; r < k; r++) { float t = M[r][p]; M[r][p] = M[r][bc]; M[r][bc] = t; }\n"
        "            uint tc = cp[p]; cp[p] = cp[bc]; cp[bc] = tc;\n"
        "        }\n"
        "        float diag = M[p][p];\n"
        "        for (uint r = p + 1u; r < k; r++) {\n"
        "            float mult = M[r][p] / diag;\n"
        "            M[r][p] = 0.0f;\n"
        "            for (uint c = p + 1u; c < k; c++) M[r][c] = fma(-mult, M[p][c], M[r][c]);\n"
        "            rhs[r] = fma(-mult, rhs[p], rhs[r]);\n"
        "        }\n"
        "    }\n"
        "    float xp[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
        "    for (int r = int(k) - 1; r >= 0; r--) {\n"
        "        float s = rhs[r];\n"
        "        for (uint c = uint(r) + 1u; c < k; c++) s = fma(-M[r][c], xp[c], s);\n"
        "        xp[r] = s / M[r][r];\n"
        "        if (!isfinite(xp[r])) return 0;\n"
        "    }\n"
        "    for (uint c = 0u; c < k; c++) x[cp[c]] = xp[c];\n"
        "    return 1;\n"
        "}\n"
        "\n"
        "// Quasi-triangular Sylvester R*Y + Y*S = Y_in (in-place in Y, thread 0)\n"
        "template<uint LD>\n"
        "static inline int dev_sylv_quasi(threadgroup const float *R,\n"
        "                                 threadgroup const float *S,\n"
        "                                 threadgroup float *Y, uint n, uint m) {\n"
        "    uint l = 0u;\n"
        "    while (l < m) {\n"
        "        uint dl = (l + 1u < m && S[(l + 1u) * LD + l] != 0.0f) ? 2u : 1u;\n"
        "        int ke = int(n) - 1;\n"
        "        while (ke >= 0) {\n"
        "            uint dk = (ke > 0 && R[ke * LD + (ke - 1)] != 0.0f) ? 2u : 1u;\n"
        "            uint k = uint(ke) + 1u - dk;\n"
        "            float rhs[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
        "            for (uint a = 0u; a < dk; a++) {\n"
        "                for (uint b = 0u; b < dl; b++) {\n"
        "                    float val = Y[(k + a) * LD + (l + b)];\n"
        "                    for (uint i = k + dk; i < n; i++)\n"
        "                        val = fma(-R[(k + a) * LD + i], Y[i * LD + (l + b)], val);\n"
        "                    for (uint j = 0u; j < l; j++)\n"
        "                        val = fma(-Y[(k + a) * LD + j], S[j * LD + (l + b)], val);\n"
        "                    rhs[b * dk + a] = val;\n"
        "                }\n"
        "            }\n"
        "            float M4[4][4];\n"
        "            for (uint r = 0u; r < 4u; r++)\n"
        "                for (uint c = 0u; c < 4u; c++) M4[r][c] = 0.0f;\n"
        "            for (uint b = 0u; b < dl; b++) {\n"
        "                for (uint a = 0u; a < dk; a++) {\n"
        "                    for (uint a2 = 0u; a2 < dk; a2++)\n"
        "                        M4[b * dk + a][b * dk + a2] += R[(k + a) * LD + (k + a2)];\n"
        "                    for (uint b2 = 0u; b2 < dl; b2++)\n"
        "                        M4[b * dk + a][b2 * dk + a] += S[(l + b2) * LD + (l + b)];\n"
        "                }\n"
        "            }\n"
        "            float sol[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
        "            if (!dev_solve_tiny4(M4, rhs, sol, dk * dl, 1.0f)) return 0;\n"
        "            for (uint a = 0u; a < dk; a++)\n"
        "                for (uint b = 0u; b < dl; b++)\n"
        "                    Y[(k + a) * LD + (l + b)] = sol[b * dk + a];\n"
        "            ke -= int(dk);\n"
        "        }\n"
        "        l += dl;\n"
        "    }\n"
        "    return 1;\n"
        "}\n"
        "\n"
        "// Quasi-triangular discrete Lyapunov R*Y*R^T - Y = Y_in (in-place, t0)\n"
        "template<uint LD>\n"
        "static inline int dev_dlyap_quasi(threadgroup const float *R,\n"
        "                                  threadgroup float *Y, uint n,\n"
        "                                  float ref_scale) {\n"
        "    int le = int(n) - 1;\n"
        "    while (le >= 0) {\n"
        "        uint dl = (le > 0 && R[le * LD + (le - 1)] != 0.0f) ? 2u : 1u;\n"
        "        uint l = uint(le) + 1u - dl;\n"
        "        int ke = int(n) - 1;\n"
        "        while (ke >= 0) {\n"
        "            uint dk = (ke > 0 && R[ke * LD + (ke - 1)] != 0.0f) ? 2u : 1u;\n"
        "            uint k = uint(ke) + 1u - dk;\n"
        "            float rhs[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
        "            for (uint a = 0u; a < dk; a++) {\n"
        "                for (uint b = 0u; b < dl; b++) {\n"
        "                    float val = Y[(k + a) * LD + (l + b)];\n"
        "                    for (uint p = k; p < n; p++) {\n"
        "                        float rap = R[(k + a) * LD + p];\n"
        "                        if (rap == 0.0f) continue;\n"
        "                        uint qs = (p < k + dk) ? (l + dl) : l;\n"
        "                        for (uint q = qs; q < n; q++) {\n"
        "                            val = fma(-rap * Y[p * LD + q], R[(l + b) * LD + q], val);\n"
        "                        }\n"
        "                    }\n"
        "                    rhs[b * dk + a] = val;\n"
        "                }\n"
        "            }\n"
        "            float M4[4][4];\n"
        "            for (uint b = 0u; b < dl; b++) {\n"
        "                for (uint a = 0u; a < dk; a++) {\n"
        "                    for (uint b2 = 0u; b2 < dl; b2++)\n"
        "                        for (uint a2 = 0u; a2 < dk; a2++)\n"
        "                            M4[b * dk + a][b2 * dk + a2] =\n"
        "                                R[(k + a) * LD + (k + a2)] * R[(l + b) * LD + (l + b2)];\n"
        "                    M4[b * dk + a][b * dk + a] -= 1.0f;\n"
        "                }\n"
        "            }\n"
        "            float sol[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
        "            if (!dev_solve_tiny4(M4, rhs, sol, dk * dl, ref_scale)) return 0;\n"
        "            for (uint a = 0u; a < dk; a++)\n"
        "                for (uint b = 0u; b < dl; b++)\n"
        "                    Y[(k + a) * LD + (l + b)] = sol[b * dk + a];\n"
        "            ke -= int(dk);\n"
        "        }\n"
        "        le -= int(dl);\n"
        "    }\n"
        "    return 1;\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 2: Riccati, Lyapunov/Sylvester, BalRed
// ---------------------------------------------------------------------------

static NSString *ctrl_metal_source_part2(void)
{
    static const char src[] =
        "// ---- Op 1: Batched DARE / CARE Riccati SDA (LD=16 TG=32, LD=32 TG=128) ----\n"
        "template<uint LD, uint TG>\n"
        "static inline void riccati_kernel_impl(\n"
        "    device const float *A_all, device const float *B_all,\n"
        "    device const float *Q_all, device const float *R_all,\n"
        "    device float *P_all, device float *K_all,\n"
        "    device float *rho_all, device uint *stable_all,\n"
        "    device CtrlStatDev *st, constant CtrlRiccatiP &p,\n"
        "    threadgroup float *s0, threadgroup float *s1, threadgroup float *s2,\n"
        "    threadgroup float *s3, threadgroup float *s4, threadgroup float *s5,\n"
        "    threadgroup float *s6, threadgroup float *sred,\n"
        "    threadgroup uint *piv, threadgroup uint *piv2, threadgroup int &sok,\n"
        "    uint bid, uint tid) {\n"
        "    uint b = p.b0 + bid;\n"
        "    if (b >= p.b1) return;\n"
        "    const uint n = p.n, m = p.m, nn = n * n, nm = n * m, mm = m * m;\n"
        "    device const float *Ad = A_all + size_t(b) * nn;\n"
        "    device const float *Bd = B_all + size_t(b) * nm;\n"
        "    device const float *Qd = Q_all + size_t(b) * nn;\n"
        "    device const float *Rd = R_all + size_t(b) * mm;\n"
        "    device float *Pd = P_all + size_t(b) * nn;\n"
        "\n"
        "    // 1. Validate finiteness of A, B, Q, R FIRST (NONFINITE > RANGE)\n"
        "    uint nf = 0u;\n"
        "    for (uint i = tid; i < nn; i += TG) {\n"
        "        if (!isfinite(Ad[i]) || !isfinite(Qd[i])) nf = 1u;\n"
        "    }\n"
        "    for (uint i = tid; i < nm; i += TG) if (!isfinite(Bd[i])) nf = 1u;\n"
        "    for (uint i = tid; i < mm; i += TG) if (!isfinite(Rd[i])) nf = 1u;\n"
        "    if (isnan(tg_max_nan<TG>(0.0f, nf, tid, sred))) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 2. Validate Q PSD (into s6) and R SPD (LR into s1, Rs into s2)\n"
        "    uint qst = tg_validate_sym<LD, TG>(Qd, s6, s3, s4, n, false, tid, sred, &sok);\n"
        "    if (qst != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, qst, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    uint rst = tg_validate_sym<LD, TG>(Rd, s2, s1, s4, m, true, tid, sred, &sok);\n"
        "    if (rst != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, rst, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 3. G0 = B * R^{-1} * B^T = Y^T * Y where LR * Y = B^T\n"
        "    tg_zero<LD, TG>(s3, tid);\n"
        "    for (uint idx = tid; idx < nm; idx += TG) {\n"
        "        uint r = idx / m, c = idx - r * m;\n"
        "        s3[c * LD + r] = Bd[idx];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_trsm_l<LD, TG>(s1, s3, s4, m, n, tid);\n"
        "    tg_mma_tn<LD>(s4, s4, s5, tid);\n"
        "    tg_sym<LD, TG>(s5, n, tid);\n"
        "\n"
        "    // Compute scales sQ, sG for balancing\n"
        "    float fQ = tg_frob<LD, TG>(s6, n, n, tid, sred);\n"
        "    float fG = tg_frob<LD, TG>(s5, n, n, tid, sred);\n"
        "    if (!isfinite(fQ) || !isfinite(fG)) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    float p_scale = 1.0f;\n"
        "    if (fQ > 0.0f && fG > 0.0f) {\n"
        "        float ratio = fQ / fG;\n"
        "        if (ratio > 1.0e6f || ratio < 1.0e-6f) {\n"
        "            p_scale = sqrt(ratio);\n"
        "            if (!isfinite(p_scale) || p_scale == 0.0f) p_scale = 1.0f;\n"
        "        }\n"
        "    } else if (fQ > 1.0e10f || (fQ > 0.0f && fQ < 1.0e-10f)) {\n"
        "        p_scale = fQ;\n"
        "    }\n"
        "    uint sc_bad = 0u;\n"
        "    for (uint i = tid; i < LD * LD; i += TG) {\n"
        "        uint r = i / LD, c = i - r * LD;\n"
        "        if (r < n && c < n) {\n"
        "            s6[i] /= p_scale;\n"
        "            s5[i] *= p_scale;\n"
        "            if (!isfinite(s6[i]) || !isfinite(s5[i])) sc_bad = 1u;\n"
        "        } else {\n"
        "            s6[i] = 0.0f; s5[i] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    if (isnan(tg_max_nan<TG>(0.0f, sc_bad, tid, sred))) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 4. Initialize Ak (s0): direct for DARE, exact Cayley transform for CARE\n"
        "    for (uint i = tid; i < LD * LD; i += TG) {\n"
        "        uint r = i / LD, c = i - r * LD;\n"
        "        s0[i] = (r < n && c < n) ? Ad[r * n + c] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (p.kind == 1u) {\n"
        "        float a_frob = tg_frob<LD, TG>(s0, n, n, tid, sred);\n"
        "        float h_frob = tg_frob<LD, TG>(s6, n, n, tid, sred);\n"
        "        float g_frob = tg_frob<LD, TG>(s5, n, n, tid, sred);\n"
        "        float g_base = p.cayley_gamma;\n"
        "        if (g_base == 0.0f) {\n"
        "            float g1 = a_frob / sqrt(float(n));\n"
        "            float g2 = sqrt(h_frob * g_frob) / sqrt(float(n));\n"
        "            g_base = fmax(g1, g2);\n"
        "            if (g_base < 1.0e-3f) g_base = 1.0f;\n"
        "        }\n"
        "        const float mults[5] = {1.0f, 1.73f, 0.57f, 3.17f, 0.31f};\n"
        "        int ok_c = 0;\n"
        "        int dirty = 0;\n"
        "        for (int tries = 0; tries < 5; tries++) {\n"
        "            if (p.cayley_gamma > 0.0f && tries > 0) break;\n"
        "            if (dirty != 0) {\n"
        "                for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                    uint r = i / LD, c = i - r * LD;\n"
        "                    s6[i] = (r < n && c < n) ? ((0.5f * Qd[r * n + c] + 0.5f * Qd[c * n + r]) / p_scale) : 0.0f;\n"
        "                    s2[i] = (r < m && c < m) ? (0.5f * Rd[r * m + c] + 0.5f * Rd[c * m + r]) : 0.0f;\n"
        "                    s3[i] = (r < m && c < n) ? Bd[c * m + r] : 0.0f;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (!tg_chol<LD, TG>(s2, s1, m, tid, sred, &sok)) break;\n"
        "                tg_trsm_l<LD, TG>(s1, s3, s4, m, n, tid);\n"
        "                tg_mma_tn<LD>(s4, s4, s5, tid);\n"
        "                tg_sym<LD, TG>(s5, n, tid);\n"
        "                for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                    uint r = i / LD, c = i - r * LD;\n"
        "                    s5[i] = (r < n && c < n) ? (s5[i] * p_scale) : 0.0f;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                dirty = 0;\n"
        "            }\n"
        "            float gam = g_base * mults[tries];\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                s0[i] = (r < n && c < n) ? (Ad[r * n + c] - (r == c ? gam : 0.0f)) : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (!tg_lu<LD, TG>(s0, piv, n, tid, sred, &sok)) continue;\n"
        "            if (!tg_lu_solve<LD, TG>(s0, piv, s5, s1, n, n, tid, &sok)) continue;\n"
        "            tg_mma_nn<LD>(s6, s1, s2, tid);\n"
        "            for (uint idx = tid; idx < n * n; idx += TG) {\n"
        "                uint r = idx / n, c = idx - r * n;\n"
        "                s2[r * LD + c] += Ad[c * n + r] - (r == c ? gam : 0.0f);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (!tg_lu<LD, TG>(s2, piv2, n, tid, sred, &sok)) continue;\n"
        "            // H0' = 2*gam * C^{-1} * H * Ag^{-1}\n"
        "            if (!tg_lu_solve_t<LD, TG>(s0, piv, s6, s3, s4, n, n, tid, &sok)) continue;\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                s3[i] = (r < n && c < n) ? s4[c * LD + r] : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (!tg_lu_solve<LD, TG>(s2, piv2, s3, s4, n, n, tid, &sok)) continue;\n"
        "            dirty = 1;\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                s6[i] = (r < n && c < n) ? (2.0f * gam * s4[i]) : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            tg_sym<LD, TG>(s6, n, tid);\n"
        "            // G0' = 2*gam * W * C^{-1}\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                s3[i] = (r < n && c < n) ? s1[c * LD + r] : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (!tg_lu_solve_t<LD, TG>(s2, piv2, s3, s4, s5, n, n, tid, &sok)) continue;\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                s3[i] = (r < n && c < n) ? (2.0f * gam * s5[c * LD + r]) : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            tg_copy<LD, TG>(s3, s5, tid);\n"
        "            tg_sym<LD, TG>(s5, n, tid);\n"
        "            // A0 = I + 2*gam * C^{-T}\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                s3[i] = (r == c && r < n) ? 1.0f : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (!tg_lu_solve_t<LD, TG>(s2, piv2, s3, s4, s0, n, n, tid, &sok)) continue;\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                if (r < n && c < n) s0[i] = fma(2.0f * gam, s0[i], r == c ? 1.0f : 0.0f);\n"
        "                else s0[i] = 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            ok_c = 1;\n"
        "            break;\n"
        "        }\n"
        "        if (ok_c == 0) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // 5. Quadratic-convergence SDA iterations\n"
        "    uint it_used = 0u;\n"
        "    int conv = 0;\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        it_used = it + 1u;\n"
        "        float an = tg_frob<LD, TG>(s0, n, n, tid, sred);\n"
        "        if (!isfinite(an)) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (an <= 1.0e-7f) { conv = 1; break; }\n"
        "        // s2 = I + s5 * s6\n"
        "        tg_mma_nn<LD>(s5, s6, s2, tid);\n"
        "        for (uint i = tid; i < n; i += TG) s2[i * LD + i] += 1.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (!tg_lu<LD, TG>(s2, piv, n, tid, sred, &sok)) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        // s1 = W = M^{-1} * Ak, s4 = Z = M^{-1} * Gk (fused 2*n col solve)\n"
        "        if (!tg_lu_solve2<LD, TG>(s2, piv, s0, s5, s1, s4, n, tid, &sok)) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        // H_next: s3 = s6 * s1, s2 = s0^T * s3, s6 += s2\n"
        "        tg_mma_nn<LD>(s6, s1, s3, tid);\n"
        "        tg_mma_tn<LD>(s0, s3, s2, tid);\n"
        "        float ldiff = 0.0f, lh = 0.0f;\n"
        "        uint hbad = 0u;\n"
        "        for (uint idx = tid; idx < n * n; idx += TG) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            uint id = r * LD + c;\n"
        "            float d = s2[id];\n"
        "            float nv = s6[id] + d;\n"
        "            if (!isfinite(nv)) hbad = 1u;\n"
        "            else {\n"
        "                ldiff = fmax(ldiff, fabs(d));\n"
        "                lh = fmax(lh, fabs(nv));\n"
        "            }\n"
        "            s6[id] = nv;\n"
        "        }\n"
        "        tg_sync<TG>();\n"
        "        tg_sym<LD, TG>(s6, n, tid);\n"
        "        // G_next: s3 = s0 * s4, s2 = s3 * s0^T, s5 += s2\n"
        "        tg_mma_nn<LD>(s0, s4, s3, tid);\n"
        "        tg_mma_nt<LD>(s3, s0, s2, tid);\n"
        "        for (uint idx = tid; idx < n * n; idx += TG) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            uint id = r * LD + c;\n"
        "            float nv = s5[id] + s2[id];\n"
        "            if (!isfinite(nv)) hbad = 1u;\n"
        "            s5[id] = nv;\n"
        "        }\n"
        "        tg_sync<TG>();\n"
        "        tg_sym<LD, TG>(s5, n, tid);\n"
        "        // A_next = s0 * s1 -> s3 -> s0\n"
        "        tg_mma_nn<LD>(s0, s1, s3, tid);\n"
        "        tg_copy<LD, TG>(s3, s0, tid);\n"
        "        float diff = tg_max_nan<TG>(ldiff, hbad, tid, sred);\n"
        "        if (isnan(diff)) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        float h_norm = tg_max_nan<TG>(lh, 0u, tid, sred);\n"
        "        float an_next = tg_frob<LD, TG>(s0, n, n, tid, sred);\n"
        "        if (diff <= p.tol * (h_norm + 1.0e-12f) && an_next <= 1.0e-3f) {\n"
        "            conv = 1;\n"
        "            break;\n"
        "        }\n"
        "    }\n"
        "    if (conv == 0 && tg_frob<LD, TG>(s0, n, n, tid, sred) > 1.0e-2f) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 6. Unscale P = p_scale * s6 and write P_out\n"
        "    uint pbad = 0u;\n"
        "    for (uint idx = tid; idx < nn; idx += TG) {\n"
        "        uint r = idx / n, c = idx - r * n;\n"
        "        float v = s6[r * LD + c] * p_scale;\n"
        "        if (!isfinite(v)) pbad = 1u;\n"
        "        s6[r * LD + c] = v;\n"
        "        Pd[idx] = v;\n"
        "    }\n"
        "    if (isnan(tg_max_nan<TG>(0.0f, pbad, tid, sred))) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 7. Optimal LQR gain K and optional exact Real-Schur stability\n"
        "    uint is_stb = 1u;\n"
        "    if (p.has_K != 0u || p.has_rho != 0u || p.has_stable != 0u) {\n"
        "        // Load B -> s0 (n x m)\n"
        "        for (uint i = tid; i < LD * LD; i += TG) {\n"
        "            uint r = i / LD, c = i - r * LD;\n"
        "            s0[i] = (r < n && c < m) ? Bd[r * m + c] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // PB = P * B -> s1\n"
        "        tg_mma_nn<LD>(s6, s0, s1, tid);\n"
        "        if (p.kind == 0u) {\n"
        "            // S = R + B^T * PB -> s2\n"
        "            tg_mma_tn<LD>(s0, s1, s2, tid);\n"
        "            for (uint idx = tid; idx < mm; idx += TG) {\n"
        "                uint r = idx / m, c = idx - r * m;\n"
        "                s2[r * LD + c] += 0.5f * Rd[r * m + c] + 0.5f * Rd[c * m + r];\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            tg_sym<LD, TG>(s2, m, tid);\n"
        "            if (!tg_chol<LD, TG>(s2, s3, m, tid, sred, &sok)) {\n"
        "                if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "                return;\n"
        "            }\n"
        "            // rhs = PB^T * A -> s4\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                s5[i] = (r < n && c < n) ? Ad[r * n + c] : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            tg_mma_tn<LD>(s1, s5, s4, tid);\n"
        "            tg_trsm_l<LD, TG>(s3, s4, s2, m, n, tid);\n"
        "            tg_trsm_lt<LD, TG>(s3, s2, s4, m, n, tid);\n"
        "        } else {\n"
        "            // CARE: K = R^{-1} * PB^T\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                s2[i] = (r < m && c < m) ? (0.5f * Rd[r * m + c] + 0.5f * Rd[c * m + r]) : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (!tg_chol<LD, TG>(s2, s3, m, tid, sred, &sok)) {\n"
        "                if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "                return;\n"
        "            }\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                s5[i] = (r < m && c < n) ? s1[c * LD + r] : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            tg_trsm_l<LD, TG>(s3, s5, s2, m, n, tid);\n"
        "            tg_trsm_lt<LD, TG>(s3, s2, s4, m, n, tid);\n"
        "        }\n"
        "        uint kbad = 0u;\n"
        "        for (uint idx = tid; idx < nm; idx += TG) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float kv = s4[r * LD + c];\n"
        "            if (!isfinite(kv)) kbad = 1u;\n"
        "            if (p.has_K != 0u) K_all[size_t(b) * nm + idx] = kv;\n"
        "        }\n"
        "        if (isnan(tg_max_nan<TG>(0.0f, kbad, tid, sred))) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (p.has_rho != 0u || p.has_stable != 0u) {\n"
        "            tg_mma_nn<LD>(s0, s4, s2, tid);\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                s3[i] = (r < n && c < n) ? (Ad[r * n + c] - s2[i]) : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                if (!dev_real_schur<LD>(s3, s5, n)) {\n"
        "                    atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "                    sok = 0;\n"
        "                } else {\n"
        "                    float met = (p.kind == 0u) ? 0.0f : -FLT_MAX;\n"
        "                    uint i = 0u;\n"
        "                    while (i < n) {\n"
        "                        if (i + 1u < n && s3[(i + 1u) * LD + i] != 0.0f) {\n"
        "                            float a = s3[i * LD + i], bv = s3[i * LD + (i + 1u)];\n"
        "                            float cv = s3[(i + 1u) * LD + i], dv = s3[(i + 1u) * LD + (i + 1u)];\n"
        "                            float re = 0.5f * (a + dv), pv = 0.5f * (a - dv);\n"
        "                            float disc = fma(pv, pv, bv * cv);\n"
        "                            if (disc < 0.0f) {\n"
        "                                float v = (p.kind == 0u) ? ctrl_hypot_safe(re, sqrt(-disc)) : re;\n"
        "                                met = fmax(met, v);\n"
        "                            } else {\n"
        "                                float sd = sqrt(disc);\n"
        "                                float v0 = (p.kind == 0u) ? fabs(re + sd) : (re + sd);\n"
        "                                float v1 = (p.kind == 0u) ? fabs(re - sd) : (re - sd);\n"
        "                                met = fmax(met, fmax(v0, v1));\n"
        "                            }\n"
        "                            i += 2u;\n"
        "                        } else {\n"
        "                            float lam = s3[i * LD + i];\n"
        "                            met = fmax(met, (p.kind == 0u) ? fabs(lam) : lam);\n"
        "                            i += 1u;\n"
        "                        }\n"
        "                    }\n"
        "                    is_stb = (p.kind == 0u) ? (met < 1.0f ? 1u : 0u) : (met < 0.0f ? 1u : 0u);\n"
        "                    if (p.has_rho != 0u) rho_all[b] = met;\n"
        "                    if (p.has_stable != 0u) stable_all[b] = is_stb;\n"
        "                    sok = 1;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (sok == 0) return;\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_used, memory_order_relaxed);\n"
        "        if (is_stb != 0u) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ctrl_riccati_16(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *Q [[buffer(2)]], device const float *R [[buffer(3)]],\n"
        "    device float *P [[buffer(4)]], device float *K [[buffer(5)]],\n"
        "    device float *rho [[buffer(6)]], device uint *stb [[buffer(7)]],\n"
        "    device CtrlStatDev *st [[buffer(8)]], constant CtrlRiccatiP &p [[buffer(9)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[256], s1[256], s2[256], s3[256], s4[256], s5[256], s6[256];\n"
        "    threadgroup float sred[32];\n"
        "    threadgroup uint piv[16], piv2[16];\n"
        "    threadgroup int sok;\n"
        "    riccati_kernel_impl<16u, 32u>(A, B, Q, R, P, K, rho, stb, st, p,\n"
        "                                  s0, s1, s2, s3, s4, s5, s6, sred, piv, piv2, sok, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_riccati_24(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *Q [[buffer(2)]], device const float *R [[buffer(3)]],\n"
        "    device float *P [[buffer(4)]], device float *K [[buffer(5)]],\n"
        "    device float *rho [[buffer(6)]], device uint *stb [[buffer(7)]],\n"
        "    device CtrlStatDev *st [[buffer(8)]], constant CtrlRiccatiP &p [[buffer(9)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[576], s1[576], s2[576], s3[576], s4[576], s5[576], s6[576];\n"
        "    threadgroup float sred[1];\n"
        "    threadgroup uint piv[24], piv2[24];\n"
        "    threadgroup int sok;\n"
        "    riccati_kernel_impl<24u, 32u>(A, B, Q, R, P, K, rho, stb, st, p,\n"
        "                                  s0, s1, s2, s3, s4, s5, s6, sred, piv, piv2, sok, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_riccati_32(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *Q [[buffer(2)]], device const float *R [[buffer(3)]],\n"
        "    device float *P [[buffer(4)]], device float *K [[buffer(5)]],\n"
        "    device float *rho [[buffer(6)]], device uint *stb [[buffer(7)]],\n"
        "    device CtrlStatDev *st [[buffer(8)]], constant CtrlRiccatiP &p [[buffer(9)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[1024], s1[1024], s2[1024], s3[1024], s4[1024], s5[1024], s6[1024];\n"
        "    threadgroup float sred[128];\n"
        "    threadgroup uint piv[32], piv2[32];\n"
        "    threadgroup int sok;\n"
        "    riccati_kernel_impl<32u, 128u>(A, B, Q, R, P, K, rho, stb, st, p,\n"
        "                                   s0, s1, s2, s3, s4, s5, s6, sred, piv, piv2, sok, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_riccati_summary(\n"
        "    device const float *P [[buffer(0)]], device CtrlStatDev *st [[buffer(1)]],\n"
        "    device uint *sum_u [[buffer(2)]], constant CtrlRiccatiP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float stot[256], spk[256];\n"
        "    threadgroup CtrlSsq ssq_t[256];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lt = 0.0f, lp = 0.0f;\n"
        "    CtrlSsq lq = {0.0f, 0.0f};\n"
        "    const uint nn = p.n * p.n;\n"
        "    const uint nb = p.b1 - p.b0;\n"
        "    if (fl == 0u) {\n"
        "        size_t total_el = size_t(nb) * nn;\n"
        "        device const float *base = P + size_t(p.b0) * nn;\n"
        "        for (size_t i = tid; i < total_el; i += 256u) {\n"
        "            float v = base[i];\n"
        "            if ((i % nn) % (p.n + 1u) == 0u) lt += v;\n"
        "            lp = fmax(lp, fabs(v));\n"
        "            lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    stot[tid] = lt; spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) {\n"
        "            stot[tid] += stot[tid + s];\n"
        "            spk[tid] = fmax(spk[tid], spk[tid + s]);\n"
        "            ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint stb = atomic_load_explicit(&st->counts[1], memory_order_relaxed);\n"
        "        write_summary(st, sum_u, p.has_sum, stot[0], spk[0], spk[0], ssq_t[0],\n"
        "                      nb, stb, 0u, 0u);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 2: Batched Lyapunov / Sylvester (LD=16 TG=32, LD=32 TG=128) ----\n"
        "template<uint LD, uint TG>\n"
        "static inline void lyap_kernel_impl(\n"
        "    device const float *A_all, device const float *B_all,\n"
        "    device const float *C_all, device float *X_all,\n"
        "    device CtrlStatDev *st, constant CtrlLyapP &p,\n"
        "    threadgroup float *s0, threadgroup float *s1, threadgroup float *s2,\n"
        "    threadgroup float *s3, threadgroup float *s4, threadgroup float *s5,\n"
        "    threadgroup float *s6, threadgroup float *sred,\n"
        "    threadgroup uint *piv, threadgroup int &sok,\n"
        "    uint bid, uint tid) {\n"
        "    uint b = p.b0 + bid;\n"
        "    if (b >= p.b1) return;\n"
        "    if (p.pad0 != 0u && atomic_load_explicit(&st->counts[2], memory_order_relaxed) == 0u) return;\n"
        "    const uint n = p.n, m = p.m, nn = n * n, mm = m * m, nm = n * m;\n"
        "    device const float *Ad = A_all + size_t(b) * nn;\n"
        "    device const float *Bd = B_all + size_t(b) * mm;\n"
        "    device const float *Cd = C_all + size_t(b) * nm;\n"
        "    device float *Xd = X_all + size_t(b) * nm;\n"
        "\n"
        "    // Validate finiteness FIRST (NONFINITE > RANGE)\n"
        "    float lA = 0.0f, lB = 0.0f, lC = 0.0f;\n"
        "    uint nf = 0u;\n"
        "    for (uint i = tid; i < nn; i += TG) {\n"
        "        float v = Ad[i];\n"
        "        if (!isfinite(v)) nf = 1u; else lA = fmax(lA, fabs(v));\n"
        "    }\n"
        "    if (p.kind == 2u) {\n"
        "        for (uint i = tid; i < mm; i += TG) {\n"
        "            float v = Bd[i];\n"
        "            if (!isfinite(v)) nf = 1u; else lB = fmax(lB, fabs(v));\n"
        "        }\n"
        "    }\n"
        "    for (uint i = tid; i < nm; i += TG) {\n"
        "        float v = Cd[i];\n"
        "        if (!isfinite(v)) nf = 1u; else lC = fmax(lC, fabs(v));\n"
        "    }\n"
        "    float sAB = tg_max_nan<TG>(fmax(lA, lB), nf, tid, sred);\n"
        "    if (isnan(sAB)) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    float sC = tg_max_nan<TG>(lC, 0u, tid, sred);\n"
        "\n"
        "    if (p.kind == 2u) {\n"
        "        // General Sylvester A*X + X*B + C = 0 via Bartels-Stewart\n"
        "        if (sAB == 0.0f) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        float cn = sC > 0.0f ? sC : 1.0f;\n"
        "        for (uint i = tid; i < LD * LD; i += TG) {\n"
        "            uint r = i / LD, c = i - r * LD;\n"
        "            s0[i] = (r < n && c < n) ? (Ad[r * n + c] / sAB) : 0.0f;\n"
        "            s2[i] = (r < m && c < m) ? (Bd[r * m + c] / sAB) : 0.0f;\n"
        "            s4[i] = (r < n && c < m) ? (-(Cd[r * m + c] / cn)) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) sok = (dev_real_schur<LD>(s0, s1, n) && dev_real_schur<LD>(s2, s3, m)) ? 1 : 0;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sok == 0) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        // Y = U^T * (-C/cn) * V -> s5 -> s6\n"
        "        tg_mma_tn<LD>(s1, s4, s5, tid);\n"
        "        tg_mma_nn<LD>(s5, s3, s6, tid);\n"
        "        if (tid == 0u) sok = dev_sylv_quasi<LD>(s0, s2, s6, n, m);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sok == 0) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        tg_mma_nn<LD>(s1, s6, s5, tid);\n"
        "        tg_mma_nt<LD>(s5, s3, s4, tid);\n"
        "        uint xbad = 0u;\n"
        "        for (uint idx = tid; idx < nm; idx += TG) {\n"
        "            uint r = idx / m, c = idx - r * m;\n"
        "            float v = sC == 0.0f ? 0.0f : ((s4[r * LD + c] * sC) / sAB);\n"
        "            if (!isfinite(v)) xbad = 1u;\n"
        "            Xd[idx] = v;\n"
        "        }\n"
        "        if (isnan(tg_max_nan<TG>(0.0f, xbad, tid, sred))) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (tid == 0u) atomic_fetch_max_explicit(&st->max_iters, 1u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Discrete (kind==0) or Continuous (kind==1) Lyapunov via Smith/Cayley doubling\n"
        "    float q_scale = sC > 0.0f ? sC : 1.0f;\n"
        "    int do_fallback = 0;\n"
        "    if (p.kind == 0u) {\n"
        "        for (uint i = tid; i < LD * LD; i += TG) {\n"
        "            uint r = i / LD, c = i - r * LD;\n"
        "            s0[i] = (r < n && c < n) ? Ad[r * n + c] : 0.0f;\n"
        "            s1[i] = (r < n && c < n) ? (Cd[r * n + c] / q_scale) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        for (uint i = tid; i < LD * LD; i += TG) {\n"
        "            uint r = i / LD, c = i - r * LD;\n"
        "            s0[i] = (r < n && c < n) ? Ad[r * n + c] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float af = tg_frob<LD, TG>(s0, n, n, tid, sred);\n"
        "        float gam = p.cayley_gamma > 0.0f ? p.cayley_gamma : (af > 0.0f ? af / sqrt(float(n)) : 1.0f);\n"
        "        for (uint i = tid; i < LD * LD; i += TG) {\n"
        "            uint r = i / LD, c = i - r * LD;\n"
        "            float a = (r < n && c < n) ? Ad[r * n + c] : 0.0f;\n"
        "            s2[i] = (r < n && c < n) ? (a - (r == c ? gam : 0.0f)) : 0.0f;\n"
        "            s3[i] = (r < n && c < n) ? (a + (r == c ? gam : 0.0f)) : 0.0f;\n"
        "            s4[i] = (r < n && c < n) ? (Cd[r * n + c] / q_scale) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sAB == 0.0f || !tg_lu<LD, TG>(s2, piv, n, tid, sred, &sok) ||\n"
        "            !tg_lu_solve<LD, TG>(s2, piv, s3, s0, n, n, tid, &sok) ||\n"
        "            !tg_lu_solve<LD, TG>(s2, piv, s4, s5, n, n, tid, &sok)) {\n"
        "            do_fallback = 1;\n"
        "        } else {\n"
        "            for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                uint r = i / LD, c = i - r * LD;\n"
        "                s3[i] = (r < n && c < n) ? s5[c * LD + r] : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (!tg_lu_solve<LD, TG>(s2, piv, s3, s5, n, n, tid, &sok)) {\n"
        "                do_fallback = 1;\n"
        "            } else {\n"
        "                for (uint i = tid; i < LD * LD; i += TG) {\n"
        "                    uint r = i / LD, c = i - r * LD;\n"
        "                    s1[i] = (r < n && c < n) ? (2.0f * gam * s5[c * LD + r]) : 0.0f;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    uint it_used = 0u;\n"
        "    int conv = 0;\n"
        "    if (do_fallback == 0) {\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            it_used = it + 1u;\n"
        "            float an = tg_frob<LD, TG>(s0, n, n, tid, sred);\n"
        "            if (!isfinite(an) || an > 1.0e5f) break;\n"
        "            if (an <= 1.0e-7f) { conv = 1; break; }\n"
        "            tg_mma_nn<LD>(s0, s1, s2, tid);\n"
        "            tg_mma_nt<LD>(s2, s0, s3, tid);\n"
        "            float ldiff = 0.0f, lx = 0.0f;\n"
        "            uint xbad = 0u;\n"
        "            for (uint idx = tid; idx < nn; idx += TG) {\n"
        "                uint r = idx / n, c = idx - r * n;\n"
        "                uint id = r * LD + c;\n"
        "                float d = s3[id];\n"
        "                float nv = s1[id] + d;\n"
        "                if (!isfinite(nv)) xbad = 1u;\n"
        "                else { ldiff = fmax(ldiff, fabs(d)); lx = fmax(lx, fabs(nv)); }\n"
        "                s1[id] = nv;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            tg_mma_nn<LD>(s0, s0, s2, tid);\n"
        "            tg_copy<LD, TG>(s2, s0, tid);\n"
        "            float diff = tg_max_nan<TG>(ldiff, xbad, tid, sred);\n"
        "            if (isnan(diff)) break;\n"
        "            float xmx = tg_max_nan<TG>(lx, 0u, tid, sred);\n"
        "            if (diff <= p.tol * (xmx + 1.0e-12f) && tg_frob<LD, TG>(s0, n, n, tid, sred) <= 1.0e-3f) {\n"
        "                conv = 1; break;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (conv != 0) {\n"
        "        uint xbad = 0u;\n"
        "        for (uint idx = tid; idx < nn; idx += TG) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float v = sC == 0.0f ? 0.0f : (s1[r * LD + c] * q_scale);\n"
        "            if (!isfinite(v)) xbad = 1u;\n"
        "            Xd[idx] = v;\n"
        "        }\n"
        "        if (isnan(tg_max_nan<TG>(0.0f, xbad, tid, sred))) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (tid == 0u) atomic_fetch_max_explicit(&st->max_iters, it_used, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Bartels-Stewart fallback for indefinite / non-Schur / non-Hurwitz systems\n"
        "    if (p.kind == 1u) {\n"
        "        if (sAB == 0.0f) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        for (uint i = tid; i < LD * LD; i += TG) {\n"
        "            uint r = i / LD, c = i - r * LD;\n"
        "            s0[i] = (r < n && c < n) ? (Ad[r * n + c] / sAB) : 0.0f;\n"
        "            s2[i] = (r < n && c < n) ? (Ad[c * n + r] / sAB) : 0.0f;\n"
        "            s4[i] = (r < n && c < n) ? (-(Cd[r * n + c] / q_scale)) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) sok = (dev_real_schur<LD>(s0, s1, n) && dev_real_schur<LD>(s2, s3, n)) ? 1 : 0;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sok == 0) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        tg_mma_tn<LD>(s1, s4, s5, tid);\n"
        "        tg_mma_nn<LD>(s5, s3, s6, tid);\n"
        "        if (tid == 0u) sok = dev_sylv_quasi<LD>(s0, s2, s6, n, n);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sok == 0) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        tg_mma_nn<LD>(s1, s6, s5, tid);\n"
        "        tg_mma_nt<LD>(s5, s3, s4, tid);\n"
        "        uint xbad = 0u;\n"
        "        for (uint idx = tid; idx < nn; idx += TG) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float v = sC == 0.0f ? 0.0f : ((s4[r * LD + c] * sC) / sAB);\n"
        "            if (!isfinite(v)) xbad = 1u;\n"
        "            Xd[idx] = v;\n"
        "        }\n"
        "        if (isnan(tg_max_nan<TG>(0.0f, xbad, tid, sred))) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (tid == 0u) atomic_fetch_max_explicit(&st->max_iters, it_used > 0u ? it_used : 1u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    // Discrete Bartels-Stewart fallback\n"
        "    for (uint i = tid; i < LD * LD; i += TG) {\n"
        "        uint r = i / LD, c = i - r * LD;\n"
        "        s0[i] = (r < n && c < n) ? Ad[r * n + c] : 0.0f;\n"
        "        s4[i] = (r < n && c < n) ? (-(Cd[r * n + c] / q_scale)) : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) sok = dev_real_schur<LD>(s0, s1, n);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sok == 0) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    tg_mma_tn<LD>(s1, s4, s5, tid);\n"
        "    tg_mma_nn<LD>(s5, s1, s6, tid);\n"
        "    float ref_s = 1.0f;\n"
        "    if (sAB > 1.0f) {\n"
        "        float s2 = sAB * sAB;\n"
        "        ref_s = isfinite(s2) ? s2 : FLT_MAX;\n"
        "    }\n"
        "    if (tid == 0u) sok = dev_dlyap_quasi<LD>(s0, s6, n, ref_s);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sok == 0) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    tg_mma_nn<LD>(s1, s6, s5, tid);\n"
        "    tg_mma_nt<LD>(s5, s1, s4, tid);\n"
        "    uint xbad = 0u;\n"
        "    for (uint idx = tid; idx < nn; idx += TG) {\n"
        "        uint r = idx / n, c = idx - r * n;\n"
        "        float v = sC == 0.0f ? 0.0f : (s4[r * LD + c] * sC);\n"
        "        if (!isfinite(v)) xbad = 1u;\n"
        "        Xd[idx] = v;\n"
        "    }\n"
        "    if (isnan(tg_max_nan<TG>(0.0f, xbad, tid, sred))) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (tid == 0u) atomic_fetch_max_explicit(&st->max_iters, it_used > 0u ? it_used : 1u, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Ultra-lean 4-matrix Discrete Smith Doubling kernel (high occupancy!)\n"
        "template<uint LD, uint TG>\n"
        "static inline void lyap_disc_impl(\n"
        "    device const float *A_all, device const float *C_all, device float *X_all,\n"
        "    device CtrlStatDev *st, constant CtrlLyapP &p,\n"
        "    threadgroup float *s0, threadgroup float *s1,\n"
        "    threadgroup float *s2, threadgroup float *s3,\n"
        "    threadgroup float *sred, uint bid, uint tid) {\n"
        "    uint b = p.b0 + bid;\n"
        "    if (b >= p.b1) return;\n"
        "    const uint n = p.n, nn = n * n;\n"
        "    device const float *Ad = A_all + size_t(b) * nn;\n"
        "    device const float *Cd = C_all + size_t(b) * nn;\n"
        "    device float *Xd = X_all + size_t(b) * nn;\n"
        "\n"
        "    float lC = 0.0f;\n"
        "    uint nf = 0u;\n"
        "    for (uint i = tid; i < LD * LD; i += TG) {\n"
        "        uint r = i / LD, c = i - r * LD;\n"
        "        if (r < n && c < n) {\n"
        "            float a = Ad[r * n + c], qv = Cd[r * n + c];\n"
        "            if (!isfinite(a) || !isfinite(qv)) nf = 1u;\n"
        "            else lC = fmax(lC, fabs(qv));\n"
        "            s0[i] = a; s1[i] = qv;\n"
        "        } else {\n"
        "            s0[i] = 0.0f; s1[i] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    float sC = tg_max_nan<TG>(lC, nf, tid, sred);\n"
        "    if (isnan(sC)) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    float q_scale = sC > 0.0f ? sC : 1.0f;\n"
        "    if (sC > 0.0f) {\n"
        "        for (uint i = tid; i < LD * LD; i += TG) s1[i] /= q_scale;\n"
        "    }\n"
        "    tg_sync<TG>();\n"
        "\n"
        "    uint it_used = 0u;\n"
        "    int conv = 0;\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        it_used = it + 1u;\n"
        "        tg_mma_nn<LD>(s0, s1, s2, tid);\n"
        "        tg_mma_nt<LD>(s2, s0, s3, tid);\n"
        "        tg_mma_nn<LD>(s0, s0, s2, tid);\n"
        "        float ldiff = 0.0f, lx = 0.0f, la = 0.0f;\n"
        "        uint bad = 0u;\n"
        "        for (uint idx = tid; idx < nn; idx += TG) {\n"
        "            uint r = idx / n, c = idx - r * n, id = r * LD + c;\n"
        "            float d = s3[id], nv = s1[id] + d, anv = s2[id];\n"
        "            if (!isfinite(nv) || !isfinite(anv)) bad = 1u;\n"
        "            else {\n"
        "                ldiff = fmax(ldiff, fabs(d));\n"
        "                lx = fmax(lx, fabs(nv));\n"
        "                la = fmax(la, fabs(anv));\n"
        "            }\n"
        "            s1[id] = nv;\n"
        "            s0[id] = anv;\n"
        "        }\n"
        "        tg_sync<TG>();\n"
        "        float diff = tg_max_nan<TG>(ldiff, bad, tid, sred);\n"
        "        float amx = tg_max_nan<TG>(la, bad, tid, sred);\n"
        "        if (isnan(diff) || isnan(amx) || amx > 1.0e5f) break;\n"
        "        float xmx = tg_max_nan<TG>(lx, 0u, tid, sred);\n"
        "        if (amx <= 1.0e-7f || (diff <= p.tol * (xmx + 1.0e-12f) && amx * float(n) <= 1.0e-3f)) {\n"
        "            conv = 1;\n"
        "            break;\n"
        "        }\n"
        "    }\n"
        "    if (conv == 0) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->counts[2], 1u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    uint xbad = 0u;\n"
        "    for (uint idx = tid; idx < nn; idx += TG) {\n"
        "        uint r = idx / n, c = idx - r * n;\n"
        "        float v = sC == 0.0f ? 0.0f : (s1[r * LD + c] * q_scale);\n"
        "        if (!isfinite(v)) xbad = 1u;\n"
        "        Xd[idx] = v;\n"
        "    }\n"
        "    if (isnan(tg_max_nan<TG>(0.0f, xbad, tid, sred))) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (tid == 0u) atomic_fetch_max_explicit(&st->max_iters, it_used, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void ctrl_lyap_disc_16(\n"
        "    device const float *A [[buffer(0)]], device const float *C [[buffer(1)]],\n"
        "    device float *X [[buffer(2)]], device CtrlStatDev *st [[buffer(3)]],\n"
        "    constant CtrlLyapP &p [[buffer(4)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[256], s1[256], s2[256], s3[256], sred[32];\n"
        "    lyap_disc_impl<16u, 32u>(A, C, X, st, p, s0, s1, s2, s3, sred, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_lyap_disc_24(\n"
        "    device const float *A [[buffer(0)]], device const float *C [[buffer(1)]],\n"
        "    device float *X [[buffer(2)]], device CtrlStatDev *st [[buffer(3)]],\n"
        "    constant CtrlLyapP &p [[buffer(4)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[576], s1[576], s2[576], s3[576], sred[32];\n"
        "    lyap_disc_impl<24u, 32u>(A, C, X, st, p, s0, s1, s2, s3, sred, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_lyap_disc_32(\n"
        "    device const float *A [[buffer(0)]], device const float *C [[buffer(1)]],\n"
        "    device float *X [[buffer(2)]], device CtrlStatDev *st [[buffer(3)]],\n"
        "    constant CtrlLyapP &p [[buffer(4)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[1024], s1[1024], s2[1024], s3[1024], sred[128];\n"
        "    lyap_disc_impl<32u, 128u>(A, C, X, st, p, s0, s1, s2, s3, sred, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_lyap_16(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *C [[buffer(2)]], device float *X [[buffer(3)]],\n"
        "    device CtrlStatDev *st [[buffer(4)]], constant CtrlLyapP &p [[buffer(5)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[256], s1[256], s2[256], s3[256], s4[256], s5[256], s6[256];\n"
        "    threadgroup float sred[32];\n"
        "    threadgroup uint piv[16];\n"
        "    threadgroup int sok;\n"
        "    lyap_kernel_impl<16u, 32u>(A, B, C, X, st, p,\n"
        "                               s0, s1, s2, s3, s4, s5, s6, sred, piv, sok, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_lyap_24(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *C [[buffer(2)]], device float *X [[buffer(3)]],\n"
        "    device CtrlStatDev *st [[buffer(4)]], constant CtrlLyapP &p [[buffer(5)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[576], s1[576], s2[576], s3[576], s4[576], s5[576], s6[576];\n"
        "    threadgroup float sred[1];\n"
        "    threadgroup uint piv[24];\n"
        "    threadgroup int sok;\n"
        "    lyap_kernel_impl<24u, 32u>(A, B, C, X, st, p,\n"
        "                               s0, s1, s2, s3, s4, s5, s6, sred, piv, sok, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_lyap_32(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *C [[buffer(2)]], device float *X [[buffer(3)]],\n"
        "    device CtrlStatDev *st [[buffer(4)]], constant CtrlLyapP &p [[buffer(5)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[1024], s1[1024], s2[1024], s3[1024], s4[1024], s5[1024], s6[1024];\n"
        "    threadgroup float sred[128];\n"
        "    threadgroup uint piv[32];\n"
        "    threadgroup int sok;\n"
        "    lyap_kernel_impl<32u, 128u>(A, B, C, X, st, p,\n"
        "                                s0, s1, s2, s3, s4, s5, s6, sred, piv, sok, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_lyap_summary(\n"
        "    device const float *X [[buffer(0)]], device CtrlStatDev *st [[buffer(1)]],\n"
        "    device uint *sum_u [[buffer(2)]], constant CtrlLyapP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float stot[256], spk[256];\n"
        "    threadgroup CtrlSsq ssq_t[256];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lt = 0.0f, lp = 0.0f;\n"
        "    CtrlSsq lq = {0.0f, 0.0f};\n"
        "    const uint nm = p.n * p.m, nb = p.b1 - p.b0;\n"
        "    if (fl == 0u) {\n"
        "        size_t total_el = size_t(nb) * nm;\n"
        "        device const float *base = X + size_t(p.b0) * nm;\n"
        "        for (size_t i = tid; i < total_el; i += 256u) {\n"
        "            float v = base[i];\n"
        "            lt += v; lp = fmax(lp, fabs(v)); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    stot[tid] = lt; spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) {\n"
        "            stot[tid] += stot[tid + s];\n"
        "            spk[tid] = fmax(spk[tid], spk[tid + s]);\n"
        "            ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        write_summary(st, sum_u, p.has_sum, stot[0], spk[0], spk[0], ssq_t[0],\n"
        "                      nb, 0u, 0u, 0u);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 4: Batched Balanced Truncation Model Order Reduction (MOR) ----\n"
        "template<uint LD, uint TG>\n"
        "static inline int tg_gramian_doubling(\n"
        "    threadgroup float *Ak, threadgroup float *Xk,\n"
        "    threadgroup float *T0, threadgroup float *T1, threadgroup float *T2,\n"
        "    uint n, uint kind, uint max_it, float tol, uint tid,\n"
        "    threadgroup float *sred, threadgroup uint *piv, threadgroup int *sok,\n"
        "    thread uint &it_out) {\n"
        "    float q_scale = tg_frob<LD, TG>(Xk, n, n, tid, sred);\n"
        "    if (!isfinite(q_scale)) return 0;\n"
        "    if (q_scale == 0.0f) { it_out = 1u; return 1; }\n"
        "    for (uint i = tid; i < LD * LD; i += TG) Xk[i] /= q_scale;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (kind == 1u) {\n"
        "        float af = tg_frob<LD, TG>(Ak, n, n, tid, sred);\n"
        "        if (!isfinite(af) || af == 0.0f) return 0;\n"
        "        float gam = af / sqrt(float(n));\n"
        "        for (uint i = tid; i < LD * LD; i += TG) {\n"
        "            uint r = i / LD, c = i - r * LD;\n"
        "            float a = Ak[i];\n"
        "            T0[i] = (r < n && c < n) ? (a - (r == c ? gam : 0.0f)) : 0.0f;\n"
        "            T1[i] = (r < n && c < n) ? (a + (r == c ? gam : 0.0f)) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (!tg_lu<LD, TG>(T0, piv, n, tid, sred, sok) ||\n"
        "            !tg_lu_solve<LD, TG>(T0, piv, T1, Ak, n, n, tid, sok) ||\n"
        "            !tg_lu_solve<LD, TG>(T0, piv, Xk, T2, n, n, tid, sok)) return 0;\n"
        "        for (uint i = tid; i < LD * LD; i += TG) {\n"
        "            uint r = i / LD, c = i - r * LD;\n"
        "            T1[i] = (r < n && c < n) ? T2[c * LD + r] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (!tg_lu_solve<LD, TG>(T0, piv, T1, T2, n, n, tid, sok)) return 0;\n"
        "        for (uint i = tid; i < LD * LD; i += TG) {\n"
        "            uint r = i / LD, c = i - r * LD;\n"
        "            Xk[i] = (r < n && c < n) ? (2.0f * gam * T2[c * LD + r]) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_sym<LD, TG>(Xk, n, tid);\n"
        "    }\n"
        "    int conv = 0;\n"
        "    it_out = 0u;\n"
        "    for (uint it = 0u; it < max_it; it++) {\n"
        "        it_out = it + 1u;\n"
        "        float an = tg_frob<LD, TG>(Ak, n, n, tid, sred);\n"
        "        if (!isfinite(an) || an > 1.0e5f) return 0;\n"
        "        if (an <= 1.0e-7f) { conv = 1; break; }\n"
        "        tg_mma_nn<LD>(Ak, Xk, T0, tid);\n"
        "        tg_mma_nt<LD>(T0, Ak, T1, tid);\n"
        "        float ldiff = 0.0f, lx = 0.0f;\n"
        "        uint bad = 0u;\n"
        "        for (uint idx = tid; idx < n * n; idx += TG) {\n"
        "            uint r = idx / n, c = idx - r * n, id = r * LD + c;\n"
        "            float d = T1[id], nv = Xk[id] + d;\n"
        "            if (!isfinite(nv)) bad = 1u;\n"
        "            else { ldiff = fmax(ldiff, fabs(d)); lx = fmax(lx, fabs(nv)); }\n"
        "            Xk[id] = nv;\n"
        "        }\n"
        "        tg_sync<TG>();\n"
        "        tg_sym<LD, TG>(Xk, n, tid);\n"
        "        tg_mma_nn<LD>(Ak, Ak, T0, tid);\n"
        "        tg_copy<LD, TG>(T0, Ak, tid);\n"
        "        float diff = tg_max_nan<TG>(ldiff, bad, tid, sred);\n"
        "        if (isnan(diff)) return 0;\n"
        "        float xmx = tg_max_nan<TG>(lx, 0u, tid, sred);\n"
        "        if (diff <= tol * (xmx + 1.0e-12f) && tg_frob<LD, TG>(Ak, n, n, tid, sred) <= 1.0e-3f) {\n"
        "            conv = 1; break;\n"
        "        }\n"
        "    }\n"
        "    if (conv == 0) return 0;\n"
        "    for (uint i = tid; i < LD * LD; i += TG) Xk[i] *= q_scale;\n"
        "    tg_sync<TG>();\n"
        "    return 1;\n"
        "}\n"
        "\n"
        "template<uint LD, uint TG>\n"
        "static inline void balred_kernel_impl(\n"
        "    device const float *A_all, device const float *B_all,\n"
        "    device const float *C_all, device float *Ar_all,\n"
        "    device float *Br_all, device float *Cr_all,\n"
        "    device float *hsv_all, device CtrlStatDev *st,\n"
        "    constant CtrlBalredP &pm,\n"
        "    threadgroup float *s0, threadgroup float *s1, threadgroup float *s2,\n"
        "    threadgroup float *s3, threadgroup float *s4, threadgroup float *s5,\n"
        "    threadgroup float *s6, threadgroup float *ssig, threadgroup float *sred,\n"
        "    threadgroup uint *piv, threadgroup int &sok,\n"
        "    uint bid, uint tid) {\n"
        "    uint b = pm.b0 + bid;\n"
        "    if (b >= pm.b1) return;\n"
        "    const uint n = pm.n, p = pm.p, q = pm.q, r = pm.r;\n"
        "    device const float *Ad = A_all + size_t(b) * n * n;\n"
        "    device const float *Bd = B_all + size_t(b) * n * p;\n"
        "    device const float *Cd = C_all + size_t(b) * q * n;\n"
        "    device float *Ard = Ar_all + size_t(b) * r * r;\n"
        "    device float *Brd = Br_all + size_t(b) * r * p;\n"
        "    device float *Crd = Cr_all + size_t(b) * q * r;\n"
        "\n"
        "    uint nf = 0u;\n"
        "    for (uint i = tid; i < n * n; i += TG) if (!isfinite(Ad[i])) nf = 1u;\n"
        "    for (uint i = tid; i < n * p; i += TG) if (!isfinite(Bd[i])) nf = 1u;\n"
        "    for (uint i = tid; i < q * n; i += TG) if (!isfinite(Cd[i])) nf = 1u;\n"
        "    if (isnan(tg_max_nan<TG>(0.0f, nf, tid, sred))) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 1. Controllability Gramian Wc -> Lc in s5\n"
        "    for (uint i = tid; i < LD * LD; i += TG) {\n"
        "        uint row = i / LD, col = i - row * LD;\n"
        "        s0[i] = (row < n && col < n) ? Ad[row * n + col] : 0.0f;\n"
        "        s2[i] = (row < n && col < p) ? Bd[row * p + col] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_mma_nt<LD>(s2, s2, s1, tid);\n"
        "    tg_sym<LD, TG>(s1, n, tid);\n"
        "    uint it_c = 0u, it_o = 0u;\n"
        "    if (!tg_gramian_doubling<LD, TG>(s0, s1, s2, s3, s4, n, pm.kind, pm.max_iters, pm.tol, tid, sred, piv, &sok, it_c) ||\n"
        "        !tg_psd_sqrt<LD, TG>(s1, s5, s2, s3, n, tid, sred, &sok)) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 2. Observability Gramian Wo -> Lo in s6\n"
        "    for (uint i = tid; i < LD * LD; i += TG) {\n"
        "        uint row = i / LD, col = i - row * LD;\n"
        "        s0[i] = (row < n && col < n) ? Ad[col * n + row] : 0.0f;\n"
        "        s2[i] = (row < q && col < n) ? Cd[row * n + col] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_mma_tn<LD>(s2, s2, s1, tid);\n"
        "    tg_sym<LD, TG>(s1, n, tid);\n"
        "    if (!tg_gramian_doubling<LD, TG>(s0, s1, s2, s3, s4, n, pm.kind, pm.max_iters, pm.tol, tid, sred, piv, &sok, it_o) ||\n"
        "        !tg_psd_sqrt<LD, TG>(s1, s6, s2, s3, n, tid, sred, &sok)) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 3. SVD of Z = Lo^T * Lc (s0) -> U (s1), V (s2), ssig\n"
        "    tg_mma_tn<LD>(s6, s5, s0, tid);\n"
        "    if (!tg_svd_jacobi<LD, TG>(s0, s1, s2, ssig, n, tid, sred, &sok)) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (pm.has_hsv != 0u) {\n"
        "        for (uint i = tid; i < n; i += TG) hsv_all[size_t(b) * n + i] = ssig[i];\n"
        "    }\n"
        "    if (!(ssig[0] > 0.0f) || !(ssig[r - 1u] > 1.0e-12f * ssig[0])) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 4. TL (r x n) = Sigma_r^{-1/2} * U_r^T * Lo^T -> s3\n"
        "    //    TR (n x r) = Lc * V_r * Sigma_r^{-1/2} -> s4\n"
        "    for (uint i = tid; i < LD * LD; i += TG) {\n"
        "        uint row = i / LD, col = i - row * LD;\n"
        "        s0[i] = (row < r && col < n) ? (s1[col * LD + row] / sqrt(ssig[row])) : 0.0f;\n"
        "        s3[i] = (row < n && col < r) ? (s2[row * LD + col] / sqrt(ssig[col])) : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_mma_nt<LD>(s0, s6, s1, tid); // TL in s1\n"
        "    tg_mma_nn<LD>(s5, s3, s4, tid); // TR in s4\n"
        "\n"
        "    // 5. Ar = TL * A * TR, Br = TL * B, Cr = C * TR\n"
        "    for (uint i = tid; i < LD * LD; i += TG) {\n"
        "        uint row = i / LD, col = i - row * LD;\n"
        "        s0[i] = (row < n && col < n) ? Ad[row * n + col] : 0.0f;\n"
        "        s2[i] = (row < n && col < p) ? Bd[row * p + col] : 0.0f;\n"
        "        s5[i] = (row < q && col < n) ? Cd[row * n + col] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_mma_nn<LD>(s1, s0, s3, tid);\n"
        "    tg_mma_nn<LD>(s3, s4, s0, tid); // Ar in s0\n"
        "    tg_mma_nn<LD>(s1, s2, s3, tid); // Br in s3\n"
        "    tg_mma_nn<LD>(s5, s4, s6, tid); // Cr in s6\n"
        "\n"
        "    uint bad = 0u;\n"
        "    for (uint idx = tid; idx < r * r; idx += TG) {\n"
        "        uint row = idx / r, col = idx - row * r;\n"
        "        float v = s0[row * LD + col];\n"
        "        if (!isfinite(v)) bad = 1u;\n"
        "        Ard[idx] = v;\n"
        "    }\n"
        "    for (uint idx = tid; idx < r * p; idx += TG) {\n"
        "        uint row = idx / p, col = idx - row * p;\n"
        "        float v = s3[row * LD + col];\n"
        "        if (!isfinite(v)) bad = 1u;\n"
        "        Brd[idx] = v;\n"
        "    }\n"
        "    for (uint idx = tid; idx < q * r; idx += TG) {\n"
        "        uint row = idx / r, col = idx - row * r;\n"
        "        float v = s6[row * LD + col];\n"
        "        if (!isfinite(v)) bad = 1u;\n"
        "        Crd[idx] = v;\n"
        "    }\n"
        "    if (isnan(tg_max_nan<TG>(0.0f, bad, tid, sred))) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_c > it_o ? it_c : it_o, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ctrl_balred_16(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *C [[buffer(2)]], device float *Ar [[buffer(3)]],\n"
        "    device float *Br [[buffer(4)]], device float *Cr [[buffer(5)]],\n"
        "    device float *hsv [[buffer(6)]], device CtrlStatDev *st [[buffer(7)]],\n"
        "    constant CtrlBalredP &pm [[buffer(8)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[256], s1[256], s2[256], s3[256], s4[256], s5[256], s6[256];\n"
        "    threadgroup float ssig[16], sred[1];\n"
        "    threadgroup uint piv[16];\n"
        "    threadgroup int sok;\n"
        "    balred_kernel_impl<16u, 32u>(A, B, C, Ar, Br, Cr, hsv, st, pm,\n"
        "                                 s0, s1, s2, s3, s4, s5, s6, ssig, sred, piv, sok, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_balred_24(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *C [[buffer(2)]], device float *Ar [[buffer(3)]],\n"
        "    device float *Br [[buffer(4)]], device float *Cr [[buffer(5)]],\n"
        "    device float *hsv [[buffer(6)]], device CtrlStatDev *st [[buffer(7)]],\n"
        "    constant CtrlBalredP &pm [[buffer(8)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[576], s1[576], s2[576], s3[576], s4[576], s5[576], s6[576];\n"
        "    threadgroup float ssig[24], sred[1];\n"
        "    threadgroup uint piv[24];\n"
        "    threadgroup int sok;\n"
        "    balred_kernel_impl<24u, 32u>(A, B, C, Ar, Br, Cr, hsv, st, pm,\n"
        "                                 s0, s1, s2, s3, s4, s5, s6, ssig, sred, piv, sok, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_balred_32(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *C [[buffer(2)]], device float *Ar [[buffer(3)]],\n"
        "    device float *Br [[buffer(4)]], device float *Cr [[buffer(5)]],\n"
        "    device float *hsv [[buffer(6)]], device CtrlStatDev *st [[buffer(7)]],\n"
        "    constant CtrlBalredP &pm [[buffer(8)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float s0[1024], s1[1024], s2[1024], s3[1024], s4[1024], s5[1024], s6[1024];\n"
        "    threadgroup float ssig[32], sred[128];\n"
        "    threadgroup uint piv[32];\n"
        "    threadgroup int sok;\n"
        "    balred_kernel_impl<32u, 128u>(A, B, C, Ar, Br, Cr, hsv, st, pm,\n"
        "                                  s0, s1, s2, s3, s4, s5, s6, ssig, sred, piv, sok, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_balred_summary(\n"
        "    device const float *Ar [[buffer(0)]], device CtrlStatDev *st [[buffer(1)]],\n"
        "    device uint *sum_u [[buffer(2)]], constant CtrlBalredP &pm [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float stot[256], spk[256];\n"
        "    threadgroup CtrlSsq ssq_t[256];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lt = 0.0f, lp = 0.0f;\n"
        "    CtrlSsq lq = {0.0f, 0.0f};\n"
        "    const uint rr = pm.r * pm.r, nb = pm.b1 - pm.b0;\n"
        "    if (fl == 0u) {\n"
        "        size_t total_el = size_t(nb) * rr;\n"
        "        device const float *base = Ar + size_t(pm.b0) * rr;\n"
        "        for (size_t i = tid; i < total_el; i += 256u) {\n"
        "            float v = base[i];\n"
        "            lt += v; lp = fmax(lp, fabs(v)); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    stot[tid] = lt; spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) {\n"
        "            stot[tid] += stot[tid + s];\n"
        "            spk[tid] = fmax(spk[tid], spk[tid + s]);\n"
        "            ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        write_summary(st, sum_u, pm.has_sum, stot[0], spk[0], spk[0], ssq_t[0],\n"
        "                      nb, 0u, 0u, 0u);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 3: Stage-Wise Riccati MPC & Zonotope
// ---------------------------------------------------------------------------

static NSString *ctrl_metal_source_part3(void)
{
    static const char src[] =
        "// ---- Op 3: Stage-Wise Riccati-ADMM Linear MPC ----\n"
        "// Shared template supporting threadgroup-resident (SRAM) and device-scratch\n"
        "// trajectory storage with identical exact Riccati + ADMM math.\n"
        "template<uint NMAX, uint MMAX, uint TG>\n"
        "struct MpcTg {\n"
        "    float sA[NMAX * NMAX], sB[NMAX * MMAX];\n"
        "    float sQ[NMAX * NMAX], sR[MMAX * MMAX];\n"
        "    float sP[NMAX * NMAX], sPA[NMAX * NMAX], sPB[NMAX * MMAX];\n"
        "    float sMk[MMAX * NMAX], sLk[MMAX * MMAX];\n"
        "    float sYm[MMAX * NMAX];\n"
        "    float s_pk[NMAX], s_vk[NMAX], s_wk[MMAX], s_yv[MMAX];\n"
        "    float s_xmin[NMAX], s_xmax[NMAX], s_umin[MMAX], s_umax[MMAX];\n"
        "    float sred[TG];\n"
        "    int sok;\n"
        "};\n"
        "\n"
        "template<uint NMAX, uint MMAX, uint TG, typename WsPtr>\n"
        "static inline void mpc_kernel_core(\n"
        "    device const float *A_all, device const float *B_all,\n"
        "    device const float *c_all, device const float *Q_all,\n"
        "    device const float *R_all, device const float *Qf_all,\n"
        "    device const float *q_all, device const float *r_all,\n"
        "    device const float *qf_all, device const float *x0_all,\n"
        "    device const float *xmin_all, device const float *xmax_all,\n"
        "    device const float *umin_all, device const float *umax_all,\n"
        "    device float *X_all, device float *U_all,\n"
        "    device float *cost_all, device uint *iters_all,\n"
        "    device CtrlStatDev *st, constant CtrlMpcP &p,\n"
        "    threadgroup MpcTg<NMAX, MMAX, TG> *tg,\n"
        "    WsPtr ws, uint bid, uint tid) {\n"
        "    uint b = p.b0 + bid;\n"
        "    if (b >= p.b1) return;\n"
        "    const uint T = p.T, n = p.n, m = p.m;\n"
        "    const uint nn = n * n, nm = n * m, mm = m * m;\n"
        "    const uint tn = T * n, tm = T * m, xsz = (T + 1u) * n;\n"
        "    device const float *Ad = A_all + size_t(b) * nn;\n"
        "    device const float *Bd = B_all + size_t(b) * nm;\n"
        "    device const float *cd = c_all + size_t(b) * tn;\n"
        "    device const float *Qd = Q_all + size_t(b) * nn;\n"
        "    device const float *Rd = R_all + size_t(b) * mm;\n"
        "    device const float *Qfd = Qf_all + size_t(b) * nn;\n"
        "    device const float *qd = q_all + size_t(b) * tn;\n"
        "    device const float *rd = r_all + size_t(b) * tm;\n"
        "    device const float *qfd = qf_all + size_t(b) * n;\n"
        "    device const float *x0d = x0_all + size_t(b) * n;\n"
        "    device const float *xmind = xmin_all + size_t(b) * n;\n"
        "    device const float *xmaxd = xmax_all + size_t(b) * n;\n"
        "    device const float *umind = umin_all + size_t(b) * m;\n"
        "    device const float *umaxd = umax_all + size_t(b) * m;\n"
        "    device float *Xd = X_all + size_t(b) * xsz;\n"
        "    device float *Ud = U_all + size_t(b) * tm;\n"
        "\n"
        "    threadgroup float *sA = tg->sA, *sB = tg->sB;\n"
        "    threadgroup float *sQ = tg->sQ, *sR = tg->sR;\n"
        "    threadgroup float *sP = tg->sP, *sPA = tg->sPA, *sPB = tg->sPB;\n"
        "    threadgroup float *sMk = tg->sMk, *sLk = tg->sLk, *sYm = tg->sYm;\n"
        "    threadgroup float *s_pk = tg->s_pk, *s_vk = tg->s_vk, *s_wk = tg->s_wk, *s_yv = tg->s_yv;\n"
        "    threadgroup float *s_xmin = tg->s_xmin, *s_xmax = tg->s_xmax, *s_umin = tg->s_umin, *s_umax = tg->s_umax;\n"
        "    threadgroup float *sred = tg->sred;\n"
        "    threadgroup int &sok = tg->sok;\n"
        "\n"
        "    // 1. Validate finiteness FIRST across all active inputs (NONFINITE > RANGE)\n"
        "    uint nf = 0u;\n"
        "    float lQ = 0.0f, lR = 0.0f;\n"
        "    for (uint i = tid; i < nn; i += TG) {\n"
        "        float a = Ad[i], qv = Qd[i];\n"
        "        if (!isfinite(a) || !isfinite(qv)) nf = 1u;\n"
        "        else { lQ = fmax(lQ, fabs(qv)); }\n"
        "        if (p.has_Qf != 0u && !isfinite(Qfd[i])) nf = 1u;\n"
        "    }\n"
        "    for (uint i = tid; i < nm; i += TG) if (!isfinite(Bd[i])) nf = 1u;\n"
        "    for (uint i = tid; i < mm; i += TG) {\n"
        "        float rv = Rd[i];\n"
        "        if (!isfinite(rv)) nf = 1u; else lR = fmax(lR, fabs(rv));\n"
        "    }\n"
        "    if (p.has_c != 0u) for (uint i = tid; i < tn; i += TG) if (!isfinite(cd[i])) nf = 1u;\n"
        "    if (p.has_q != 0u) for (uint i = tid; i < tn; i += TG) if (!isfinite(qd[i])) nf = 1u;\n"
        "    if (p.has_r != 0u) for (uint i = tid; i < tm; i += TG) if (!isfinite(rd[i])) nf = 1u;\n"
        "    if (p.has_qf != 0u) for (uint i = tid; i < n; i += TG) if (!isfinite(qfd[i])) nf = 1u;\n"
        "    for (uint i = tid; i < n; i += TG) {\n"
        "        if (!isfinite(x0d[i])) nf = 1u;\n"
        "        if (p.has_xmin != 0u) { float v = xmind[i]; if (!isfinite(v)) nf = 1u; s_xmin[i] = v; }\n"
        "        if (p.has_xmax != 0u) { float v = xmaxd[i]; if (!isfinite(v)) nf = 1u; s_xmax[i] = v; }\n"
        "    }\n"
        "    for (uint j = tid; j < m; j += TG) {\n"
        "        if (p.has_umin != 0u) { float v = umind[j]; if (!isfinite(v)) nf = 1u; s_umin[j] = v; }\n"
        "        if (p.has_umax != 0u) { float v = umaxd[j]; if (!isfinite(v)) nf = 1u; s_umax[j] = v; }\n"
        "    }\n"
        "    float sQv = tg_max_nan<TG>(lQ, nf, tid, sred);\n"
        "    if (isnan(sQv)) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    float sRv = tg_max_nan<TG>(lR, 0u, tid, sred);\n"
        "\n"
        "    // 2. Validate Q/Qf PSD, R SPD, and box ordering\n"
        "    uint qst = tg_validate_sym<NMAX, TG>(Qd, sQ, sP, sPA, n, false, tid, sred, &sok);\n"
        "    if (qst != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, qst, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (p.has_Qf != 0u) {\n"
        "        uint qfst = tg_validate_sym<NMAX, TG>(Qfd, sP, sA, sPA, n, false, tid, sred, &sok);\n"
        "        if (qfst != 0u) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, qfst, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint i = tid; i < NMAX * NMAX; i += TG) sP[i] = sQ[i];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint rst = tg_validate_sym<MMAX, TG>(Rd, sR, sLk, sYm, m, true, tid, sred, &sok);\n"
        "    if (rst != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, rst, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    uint bad_bnd = 0u;\n"
        "    if (p.has_xmin != 0u && p.has_xmax != 0u) {\n"
        "        for (uint i = tid; i < n; i += TG) if (s_xmin[i] > s_xmax[i]) bad_bnd = 1u;\n"
        "    }\n"
        "    if (p.has_umin != 0u && p.has_umax != 0u) {\n"
        "        for (uint j = tid; j < m; j += TG) if (s_umin[j] > s_umax[j]) bad_bnd = 1u;\n"
        "    }\n"
        "    if (isnan(tg_max_nan<TG>(0.0f, bad_bnd, tid, sred))) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Load A, B into SRAM (stride NMAX / MMAX)\n"
        "    for (uint i = tid; i < NMAX * NMAX; i += TG) {\n"
        "        uint r = i / NMAX, c = i - r * NMAX;\n"
        "        sA[i] = (r < n && c < n) ? Ad[r * n + c] : 0.0f;\n"
        "    }\n"
        "    for (uint i = tid; i < NMAX * MMAX; i += TG) {\n"
        "        uint r = i / MMAX, c = i - r * MMAX;\n"
        "        sB[i] = (r < n && c < m) ? Bd[r * m + c] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const bool has_x_bnd = (p.has_xmin != 0u || p.has_xmax != 0u);\n"
        "    const bool has_u_bnd = (p.has_umin != 0u || p.has_umax != 0u);\n"
        "    const bool constrained = has_x_bnd || has_u_bnd;\n"
        "    float rho = p.rho;\n"
        "    if (rho == 0.0f) {\n"
        "        float sc = sQv > 0.0f ? (sqrt(sQv) * sqrt(sRv)) : sRv;\n"
        "        rho = clamp(sc, 1.0e-2f, 1.0e3f);\n"
        "    }\n"
        "    const float rho_x = has_x_bnd ? rho : 0.0f;\n"
        "    const float rho_u = has_u_bnd ? rho : 0.0f;\n"
        "\n"
        "    // Workspace offsets inside ws:\n"
        "    // K_all [T*nm], L_all [T*mm], Pc_all [T*n], d_all [T*m],\n"
        "    // x_cur [(T+1)*n], u_cur [T*m], zx [(T+1)*n], yx [(T+1)*n], zu [T*m], yu [T*m]\n"
        "    const uint off_K = 0u;\n"
        "    const uint off_L = off_K + T * nm;\n"
        "    const uint off_Pc = off_L + T * mm;\n"
        "    const uint off_d = off_Pc + T * n;\n"
        "    const uint off_x = off_d + T * m;\n"
        "    const uint off_u = off_x + xsz;\n"
        "    const uint off_zx = off_u + tm;\n"
        "    const uint off_yx = off_zx + xsz;\n"
        "    const uint off_zu = off_yx + xsz;\n"
        "    const uint off_yu = off_zu + tm;\n"
        "\n"
        "    // 3. ONCE-PER-SOLVE Backward Riccati Factorization (sP already holds Qf)\n"
        "    if (rho_x > 0.0f) {\n"
        "        for (uint i = tid; i < n; i += TG) sP[i * NMAX + i] += rho_x;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (int k = int(T) - 1; k >= 0; k--) {\n"
        "        uint ku = uint(k);\n"
        "        // Pc_k = P * c_k\n"
        "        for (uint i = tid; i < n; i += TG) {\n"
        "            float s = 0.0f;\n"
        "            if (p.has_c != 0u) {\n"
        "                for (uint l = 0u; l < n; l++) s = fma(sP[i * NMAX + l], cd[ku * n + l], s);\n"
        "            }\n"
        "            ws[off_Pc + ku * n + i] = s;\n"
        "        }\n"
        "        // PB = P * B (n x m)\n"
        "        for (uint idx = tid; idx < nm; idx += TG) {\n"
        "            uint r = idx / m, c = idx - r * m;\n"
        "            float s = 0.0f;\n"
        "            for (uint l = 0u; l < n; l++) s = fma(sP[r * NMAX + l], sB[l * MMAX + c], s);\n"
        "            sPB[r * MMAX + c] = s;\n"
        "        }\n"
        "        // PA = P * A (n x n)\n"
        "        for (uint idx = tid; idx < nn; idx += TG) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float s = 0.0f;\n"
        "            for (uint l = 0u; l < n; l++) s = fma(sP[r * NMAX + l], sA[l * NMAX + c], s);\n"
        "            sPA[r * NMAX + c] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Sk = R + rho_u*I + B^T * PB (m x m, staged in sYm with stride MMAX)\n"
        "        for (uint i = tid; i < MMAX * MMAX; i += TG) sYm[i] = 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < mm; idx += TG) {\n"
        "            uint r = idx / m, c = idx - r * m;\n"
        "            float s = sR[r * MMAX + c] + (r == c ? rho_u : 0.0f);\n"
        "            for (uint l = 0u; l < n; l++) s = fma(sB[l * MMAX + r], sPB[l * MMAX + c], s);\n"
        "            sYm[r * MMAX + c] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_sym<MMAX, TG>(sYm, m, tid);\n"
        "        if (!tg_chol<MMAX, TG>(sYm, sLk, m, tid, sred, &sok)) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        for (uint idx = tid; idx < mm; idx += TG) {\n"
        "            uint r = idx / m, c = idx - r * m;\n"
        "            ws[off_L + ku * mm + idx] = sLk[r * MMAX + c];\n"
        "        }\n"
        "        // Mk = B^T * PA (m x n)\n"
        "        for (uint idx = tid; idx < nm; idx += TG) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float s = 0.0f;\n"
        "            for (uint l = 0u; l < n; l++) s = fma(sB[l * MMAX + r], sPA[l * NMAX + c], s);\n"
        "            sMk[r * NMAX + c] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Solve Lk * Lk^T * Kk = Mk (parallel over n cols)\n"
        "        for (uint c = tid; c < n; c += TG) {\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float s = sMk[i * NMAX + c];\n"
        "                for (uint l = 0u; l < i; l++) s = fma(-sLk[i * MMAX + l], sYm[l * NMAX + c], s);\n"
        "                sYm[i * NMAX + c] = s / sLk[i * MMAX + i];\n"
        "            }\n"
        "            for (int i = int(m) - 1; i >= 0; i--) {\n"
        "                float s = sYm[uint(i) * NMAX + c];\n"
        "                for (uint l = uint(i) + 1u; l < m; l++) s = fma(-sLk[l * MMAX + uint(i)], sYm[l * NMAX + c], s);\n"
        "                float kv = s / sLk[uint(i) * MMAX + uint(i)];\n"
        "                sYm[uint(i) * NMAX + c] = kv;\n"
        "                ws[off_K + ku * nm + uint(i) * n + c] = kv;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // P = Q + (k>0 ? rho_x*I : 0) + A^T * PA - Mk^T * Kk\n"
        "        for (uint idx = tid; idx < nn; idx += TG) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float s = sQ[r * NMAX + c] + ((k > 0 && r == c) ? rho_x : 0.0f);\n"
        "            for (uint l = 0u; l < n; l++) s = fma(sA[l * NMAX + r], sPA[l * NMAX + c], s);\n"
        "            for (uint j = 0u; j < m; j++) s = fma(-sMk[j * NMAX + r], sYm[j * NMAX + c], s);\n"
        "            sP[r * NMAX + c] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_sym<NMAX, TG>(sP, n, tid);\n"
        "    }\n"
        "\n"
        "    if (constrained) {\n"
        "        for (uint i = tid; i < xsz; i += TG) { ws[off_zx + i] = 0.0f; ws[off_yx + i] = 0.0f; }\n"
        "        for (uint i = tid; i < tm; i += TG) { ws[off_zu + i] = 0.0f; ws[off_yu + i] = 0.0f; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // 4. Stage-Wise ADMM Loop (1 exact pass when unconstrained)\n"
        "    const uint n_loop = constrained ? p.max_iters : 1u;\n"
        "    uint it_used = 0u;\n"
        "    if (TG == 32u) {\n"
        "        // Zero-barrier register-resident single-simdgroup Riccati-ADMM\n"
        "        for (uint it = 0u; it < n_loop; it++) {\n"
        "            it_used = it + 1u;\n"
        "            float p_i = 0.0f;\n"
        "            if (tid < n) {\n"
        "                float qfi = p.has_qf != 0u ? qfd[tid] : 0.0f;\n"
        "                p_i = has_x_bnd ? fma(-rho_x, ws[off_zx + T * n + tid] - ws[off_yx + T * n + tid], qfi) : qfi;\n"
        "            }\n"
        "            for (int k = int(T) - 1; k >= 0; k--) {\n"
        "                uint ku = uint(k);\n"
        "                float v_i = (tid < n) ? (p_i + ws[off_Pc + ku * n + tid]) : 0.0f;\n"
        "                float w_j = 0.0f;\n"
        "                if (tid < m) {\n"
        "                    float rj = p.has_r != 0u ? rd[ku * m + tid] : 0.0f;\n"
        "                    w_j = has_u_bnd ? fma(-rho_u, ws[off_zu + ku * m + tid] - ws[off_yu + ku * m + tid], rj) : rj;\n"
        "                }\n"
        "                for (uint i = 0u; i < n; i++) {\n"
        "                    float vi = simd_shuffle(v_i, i);\n"
        "                    if (tid < m) w_j = fma(sB[i * MMAX + tid], vi, w_j);\n"
        "                }\n"
        "                // Register-resident Cholesky solve L_k * L_k^T * d_k = w_k\n"
        "                float y_j = w_j;\n"
        "                for (uint l = 0u; l < m; l++) {\n"
        "                    float yl = (tid == l) ? (y_j / ws[off_L + ku * mm + l * m + l]) : 0.0f;\n"
        "                    float yb = simd_shuffle(yl, l);\n"
        "                    if (tid == l) y_j = yb;\n"
        "                    else if (tid > l && tid < m) y_j = fma(-ws[off_L + ku * mm + tid * m + l], yb, y_j);\n"
        "                }\n"
        "                float d_j = y_j;\n"
        "                for (int l = int(m) - 1; l >= 0; l--) {\n"
        "                    uint lu = uint(l);\n"
        "                    float dl = (tid == lu) ? (d_j / ws[off_L + ku * mm + lu * m + lu]) : 0.0f;\n"
        "                    float db = simd_shuffle(dl, lu);\n"
        "                    if (tid == lu) d_j = db;\n"
        "                    else if (tid < lu) d_j = fma(-ws[off_L + ku * mm + lu * m + tid], db, d_j);\n"
        "                }\n"
        "                if (tid < m) ws[off_d + ku * m + tid] = d_j;\n"
        "                if (k > 0) {\n"
        "                    float np_i = 0.0f;\n"
        "                    if (tid < n) {\n"
        "                        float qi = p.has_q != 0u ? qd[ku * n + tid] : 0.0f;\n"
        "                        np_i = has_x_bnd ? fma(-rho_x, ws[off_zx + ku * n + tid] - ws[off_yx + ku * n + tid], qi) : qi;\n"
        "                    }\n"
        "                    for (uint l = 0u; l < n; l++) {\n"
        "                        float vl = simd_shuffle(v_i, l);\n"
        "                        if (tid < n) np_i = fma(sA[l * NMAX + tid], vl, np_i);\n"
        "                    }\n"
        "                    for (uint j = 0u; j < m; j++) {\n"
        "                        float wj = simd_shuffle(w_j, j);\n"
        "                        if (tid < n) np_i = fma(-ws[off_K + ku * nm + j * n + tid], wj, np_i);\n"
        "                    }\n"
        "                    p_i = np_i;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            // Exact forward rollout + fused ADMM box projection in registers\n"
        "            float x_i = (tid < n) ? x0d[tid] : 0.0f;\n"
        "            if (tid < n) ws[off_x + tid] = x_i;\n"
        "            uint fbad = 0u;\n"
        "            float lrp = 0.0f, lrd = 0.0f, lnx = 0.0f, lnz = 0.0f, lny = 0.0f;\n"
        "            for (uint k = 0u; k < T; k++) {\n"
        "                float u_j = (tid < m) ? -ws[off_d + k * m + tid] : 0.0f;\n"
        "                for (uint i = 0u; i < n; i++) {\n"
        "                    float xi = simd_shuffle(x_i, i);\n"
        "                    if (tid < m) u_j = fma(-ws[off_K + k * nm + tid * n + i], xi, u_j);\n"
        "                }\n"
        "                if (tid < m) {\n"
        "                    if (!isfinite(u_j)) fbad = 1u;\n"
        "                    ws[off_u + k * m + tid] = u_j;\n"
        "                }\n"
        "                float xn_i = (tid < n && p.has_c != 0u) ? cd[k * n + tid] : 0.0f;\n"
        "                for (uint l = 0u; l < n; l++) {\n"
        "                    float xl = simd_shuffle(x_i, l);\n"
        "                    if (tid < n) xn_i = fma(sA[tid * NMAX + l], xl, xn_i);\n"
        "                }\n"
        "                for (uint j = 0u; j < m; j++) {\n"
        "                    float uj = simd_shuffle(u_j, j);\n"
        "                    if (tid < n) xn_i = fma(sB[tid * MMAX + j], uj, xn_i);\n"
        "                }\n"
        "                if (tid < n) {\n"
        "                    if (!isfinite(xn_i)) fbad = 1u;\n"
        "                    ws[off_x + (k + 1u) * n + tid] = xn_i;\n"
        "                }\n"
        "                x_i = xn_i;\n"
        "                if (constrained) {\n"
        "                    if (has_u_bnd && tid < m) {\n"
        "                        uint idx = k * m + tid;\n"
        "                        float zold = ws[off_zu + idx];\n"
        "                        float uhat = fma(p.alpha, u_j, (1.0f - p.alpha) * zold);\n"
        "                        float znew = uhat + ws[off_yu + idx];\n"
        "                        if (p.has_umin != 0u && znew < s_umin[tid]) znew = s_umin[tid];\n"
        "                        if (p.has_umax != 0u && znew > s_umax[tid]) znew = s_umax[tid];\n"
        "                        float ynew = ws[off_yu + idx] + uhat - znew;\n"
        "                        ws[off_yu + idx] = ynew;\n"
        "                        ws[off_zu + idx] = znew;\n"
        "                        lrp = fmax(lrp, fabs(u_j - znew));\n"
        "                        lrd = fmax(lrd, rho_u * fabs(znew - zold));\n"
        "                        lnx = fmax(lnx, fabs(u_j));\n"
        "                        lnz = fmax(lnz, fabs(znew));\n"
        "                        lny = fmax(lny, rho_u * fabs(ynew));\n"
        "                    }\n"
        "                    if (has_x_bnd && tid < n) {\n"
        "                        uint idx = (k + 1u) * n + tid;\n"
        "                        float zold = ws[off_zx + idx];\n"
        "                        float xhat = fma(p.alpha, x_i, (1.0f - p.alpha) * zold);\n"
        "                        float znew = xhat + ws[off_yx + idx];\n"
        "                        if (p.has_xmin != 0u && znew < s_xmin[tid]) znew = s_xmin[tid];\n"
        "                        if (p.has_xmax != 0u && znew > s_xmax[tid]) znew = s_xmax[tid];\n"
        "                        float ynew = ws[off_yx + idx] + xhat - znew;\n"
        "                        ws[off_yx + idx] = ynew;\n"
        "                        ws[off_zx + idx] = znew;\n"
        "                        lrp = fmax(lrp, fabs(x_i - znew));\n"
        "                        lrd = fmax(lrd, rho_x * fabs(znew - zold));\n"
        "                        lnx = fmax(lnx, fabs(x_i));\n"
        "                        lnz = fmax(lnz, fabs(znew));\n"
        "                        lny = fmax(lny, rho_x * fabs(ynew));\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (simd_any(fbad != 0u)) {\n"
        "                if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "                return;\n"
        "            }\n"
        "            if (!constrained) break;\n"
        "            float rp = simd_max(lrp);\n"
        "            float rd_v = simd_max(lrd);\n"
        "            float nxz = simd_max(fmax(lnx, lnz));\n"
        "            float ny = simd_max(lny);\n"
        "            if (rp <= p.eps_abs + p.eps_rel * nxz && rd_v <= p.eps_abs + p.eps_rel * ny) break;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    } else {\n"
        "    for (uint it = 0u; it < n_loop; it++) {\n"
        "        it_used = it + 1u;\n"
        "        // Backward linear pass\n"
        "        for (uint i = tid; i < n; i += TG) {\n"
        "            float qfi = p.has_qf != 0u ? qfd[i] : 0.0f;\n"
        "            s_pk[i] = has_x_bnd ? fma(-rho_x, ws[off_zx + T * n + i] - ws[off_yx + T * n + i], qfi) : qfi;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (int k = int(T) - 1; k >= 0; k--) {\n"
        "            uint ku = uint(k);\n"
        "            for (uint i = tid; i < n; i += TG) s_vk[i] = s_pk[i] + ws[off_Pc + ku * n + i];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint j = tid; j < m; j += TG) {\n"
        "                float rj = p.has_r != 0u ? rd[ku * m + j] : 0.0f;\n"
        "                float s = has_u_bnd ? fma(-rho_u, ws[off_zu + ku * m + j] - ws[off_yu + ku * m + j], rj) : rj;\n"
        "                for (uint i = 0u; i < n; i++) s = fma(sB[i * MMAX + j], s_vk[i], s);\n"
        "                s_wk[j] = s;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                for (uint i = 0u; i < m; i++) {\n"
        "                    float s = s_wk[i];\n"
        "                    for (uint l = 0u; l < i; l++) s = fma(-ws[off_L + ku * mm + i * m + l], s_yv[l], s);\n"
        "                    s_yv[i] = s / ws[off_L + ku * mm + i * m + i];\n"
        "                }\n"
        "                for (int i = int(m) - 1; i >= 0; i--) {\n"
        "                    float s = s_yv[uint(i)];\n"
        "                    for (uint l = uint(i) + 1u; l < m; l++) s = fma(-ws[off_L + ku * mm + l * m + uint(i)], s_yv[l], s);\n"
        "                    float dv = s / ws[off_L + ku * mm + uint(i) * m + uint(i)];\n"
        "                    s_yv[uint(i)] = dv;\n"
        "                    ws[off_d + ku * m + uint(i)] = dv;\n"
        "                }\n"
        "            }\n"
        "            if (k > 0) {\n"
        "                for (uint i = tid; i < n; i += TG) {\n"
        "                    float qi = p.has_q != 0u ? qd[ku * n + i] : 0.0f;\n"
        "                    float s = has_x_bnd ? fma(-rho_x, ws[off_zx + ku * n + i] - ws[off_yx + ku * n + i], qi) : qi;\n"
        "                    for (uint l = 0u; l < n; l++) s = fma(sA[l * NMAX + i], s_vk[l], s);\n"
        "                    for (uint j = 0u; j < m; j++) s = fma(-ws[off_K + ku * nm + j * n + i], s_wk[j], s);\n"
        "                    s_pk[i] = s;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "\n"
        "        // Exact forward dynamics rollout\n"
        "        for (uint i = tid; i < n; i += TG) ws[off_x + i] = x0d[i];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint fbad = 0u;\n"
        "        for (uint k = 0u; k < T; k++) {\n"
        "            for (uint j = tid; j < m; j += TG) {\n"
        "                float s = -ws[off_d + k * m + j];\n"
        "                for (uint i = 0u; i < n; i++) s = fma(-ws[off_K + k * nm + j * n + i], ws[off_x + k * n + i], s);\n"
        "                if (!isfinite(s)) fbad = 1u;\n"
        "                ws[off_u + k * m + j] = s;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint i = tid; i < n; i += TG) {\n"
        "                float s = p.has_c != 0u ? cd[k * n + i] : 0.0f;\n"
        "                for (uint l = 0u; l < n; l++) s = fma(sA[i * NMAX + l], ws[off_x + k * n + l], s);\n"
        "                for (uint j = 0u; j < m; j++) s = fma(sB[i * MMAX + j], ws[off_u + k * m + j], s);\n"
        "                if (!isfinite(s)) fbad = 1u;\n"
        "                ws[off_x + (k + 1u) * n + i] = s;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (isnan(tg_max_nan<TG>(0.0f, fbad, tid, sred))) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (!constrained) break;\n"
        "\n"
        "        // Box projection & dual update with over-relaxation\n"
        "        float lrp = 0.0f, lrd = 0.0f, lnx = 0.0f, lnz = 0.0f, lny = 0.0f;\n"
        "        if (has_u_bnd) {\n"
        "            for (uint idx = tid; idx < tm; idx += TG) {\n"
        "                uint j = idx % m;\n"
        "                float uv = ws[off_u + idx], zold = ws[off_zu + idx];\n"
        "                float uhat = fma(p.alpha, uv, (1.0f - p.alpha) * zold);\n"
        "                float znew = uhat + ws[off_yu + idx];\n"
        "                if (p.has_umin != 0u && znew < s_umin[j]) znew = s_umin[j];\n"
        "                if (p.has_umax != 0u && znew > s_umax[j]) znew = s_umax[j];\n"
        "                float ynew = ws[off_yu + idx] + uhat - znew;\n"
        "                ws[off_yu + idx] = ynew;\n"
        "                ws[off_zu + idx] = znew;\n"
        "                lrp = fmax(lrp, fabs(uv - znew));\n"
        "                lrd = fmax(lrd, rho_u * fabs(znew - zold));\n"
        "                lnx = fmax(lnx, fabs(uv));\n"
        "                lnz = fmax(lnz, fabs(znew));\n"
        "                lny = fmax(lny, rho_u * fabs(ynew));\n"
        "            }\n"
        "        }\n"
        "        if (has_x_bnd) {\n"
        "            for (uint idx = n + tid; idx < xsz; idx += TG) {\n"
        "                uint i = idx % n;\n"
        "                float xv = ws[off_x + idx], zold = ws[off_zx + idx];\n"
        "                float xhat = fma(p.alpha, xv, (1.0f - p.alpha) * zold);\n"
        "                float znew = xhat + ws[off_yx + idx];\n"
        "                if (p.has_xmin != 0u && znew < s_xmin[i]) znew = s_xmin[i];\n"
        "                if (p.has_xmax != 0u && znew > s_xmax[i]) znew = s_xmax[i];\n"
        "                float ynew = ws[off_yx + idx] + xhat - znew;\n"
        "                ws[off_yx + idx] = ynew;\n"
        "                ws[off_zx + idx] = znew;\n"
        "                lrp = fmax(lrp, fabs(xv - znew));\n"
        "                lrd = fmax(lrd, rho_x * fabs(znew - zold));\n"
        "                lnx = fmax(lnx, fabs(xv));\n"
        "                lnz = fmax(lnz, fabs(znew));\n"
        "                lny = fmax(lny, rho_x * fabs(ynew));\n"
        "            }\n"
        "        }\n"
        "        sred[tid] = lrp; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = TG >> 1; s > 0u; s >>= 1) { if (tid < s) sred[tid] = fmax(sred[tid], sred[tid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "        float rp = sred[0]; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sred[tid] = lrd; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = TG >> 1; s > 0u; s >>= 1) { if (tid < s) sred[tid] = fmax(sred[tid], sred[tid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "        float rd_v = sred[0]; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sred[tid] = fmax(lnx, lnz); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = TG >> 1; s > 0u; s >>= 1) { if (tid < s) sred[tid] = fmax(sred[tid], sred[tid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "        float nxz = sred[0]; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sred[tid] = lny; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = TG >> 1; s > 0u; s >>= 1) { if (tid < s) sred[tid] = fmax(sred[tid], sred[tid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "        float ny = sred[0]; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (rp <= p.eps_abs + p.eps_rel * nxz && rd_v <= p.eps_abs + p.eps_rel * ny) break;\n"
        "    }\n"
        "    }\n"
        "\n"
        "    // 5. Write final X_out, U_out, optional cost_out, iters_out\n"
        "    for (uint i = tid; i < xsz; i += TG) Xd[i] = ws[off_x + i];\n"
        "    for (uint i = tid; i < tm; i += TG) Ud[i] = ws[off_u + i];\n"
        "    if (p.has_cost != 0u) {\n"
        "        float lc = 0.0f;\n"
        "        for (uint k = tid; k < T; k += TG) {\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float s = 0.0f, xi = ws[off_x + k * n + i];\n"
        "                for (uint l = 0u; l < n; l++) s = fma(sQ[i * NMAX + l], ws[off_x + k * n + l], s);\n"
        "                lc = fma(0.5f * xi, s, lc);\n"
        "                if (p.has_q != 0u) lc = fma(qd[k * n + i], xi, lc);\n"
        "            }\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float s = 0.0f, ui = ws[off_u + k * m + i];\n"
        "                for (uint j = 0u; j < m; j++) s = fma(sR[i * MMAX + j], ws[off_u + k * m + j], s);\n"
        "                lc = fma(0.5f * ui, s, lc);\n"
        "                if (p.has_r != 0u) lc = fma(rd[k * m + i], ui, lc);\n"
        "            }\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float s = 0.0f, xi = ws[off_x + T * n + i];\n"
        "                for (uint l = 0u; l < n; l++) {\n"
        "                    float qfil = p.has_Qf != 0u ? (0.5f * Qfd[i * n + l] + 0.5f * Qfd[l * n + i]) : sQ[i * NMAX + l];\n"
        "                    s = fma(qfil, ws[off_x + T * n + l], s);\n"
        "                }\n"
        "                lc = fma(0.5f * xi, s, lc);\n"
        "                if (p.has_qf != 0u) lc = fma(qfd[i], xi, lc);\n"
        "            }\n"
        "        }\n"
        "        float tot_c = tg_sum_f<TG>(lc, tid, sred);\n"
        "        if (tid == 0u) {\n"
        "            if (!isfinite(tot_c)) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "            cost_all[b] = tot_c;\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (p.has_iters != 0u) iters_all[b] = it_used;\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_used, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ctrl_mpc_12(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *c [[buffer(2)]], device const float *Q [[buffer(3)]],\n"
        "    device const float *R [[buffer(4)]], device const float *Qf [[buffer(5)]],\n"
        "    device const float *q [[buffer(6)]], device const float *r [[buffer(7)]],\n"
        "    device const float *qf [[buffer(8)]], device const float *x0 [[buffer(9)]],\n"
        "    device const float *xmin [[buffer(10)]], device const float *xmax [[buffer(11)]],\n"
        "    device const float *umin [[buffer(12)]], device const float *umax [[buffer(13)]],\n"
        "    device float *X [[buffer(14)]], device float *U [[buffer(15)]],\n"
        "    device float *cost [[buffer(16)]], device uint *iters [[buffer(17)]],\n"
        "    device CtrlStatDev *st [[buffer(18)]], constant CtrlMpcP &p [[buffer(19)]],\n"
        "    device float *ws_all [[buffer(20)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup MpcTg<12u, 4u, 32u> tg;\n"
        "    size_t per_b = size_t(p.T) * (p.n * p.m + p.m * p.m + p.n + 4u * p.m) +\n"
        "                   3u * size_t(p.T + 1u) * p.n;\n"
        "    mpc_kernel_core<12u, 4u, 32u>(A, B, c, Q, R, Qf, q, r, qf, x0, xmin, xmax,\n"
        "                                  umin, umax, X, U, cost, iters, st, p, &tg,\n"
        "                                  ws_all + size_t(bid) * per_b, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_mpc_sram(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *c [[buffer(2)]], device const float *Q [[buffer(3)]],\n"
        "    device const float *R [[buffer(4)]], device const float *Qf [[buffer(5)]],\n"
        "    device const float *q [[buffer(6)]], device const float *r [[buffer(7)]],\n"
        "    device const float *qf [[buffer(8)]], device const float *x0 [[buffer(9)]],\n"
        "    device const float *xmin [[buffer(10)]], device const float *xmax [[buffer(11)]],\n"
        "    device const float *umin [[buffer(12)]], device const float *umax [[buffer(13)]],\n"
        "    device float *X [[buffer(14)]], device float *U [[buffer(15)]],\n"
        "    device float *cost [[buffer(16)]], device uint *iters [[buffer(17)]],\n"
        "    device CtrlStatDev *st [[buffer(18)]], constant CtrlMpcP &p [[buffer(19)]],\n"
        "    device float *ws_all [[buffer(20)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup MpcTg<16u, 8u, 32u> tg;\n"
        "    size_t per_b = size_t(p.T) * (p.n * p.m + p.m * p.m + p.n + 4u * p.m) +\n"
        "                   3u * size_t(p.T + 1u) * p.n;\n"
        "    mpc_kernel_core<16u, 8u, 32u>(A, B, c, Q, R, Qf, q, r, qf, x0, xmin, xmax,\n"
        "                                  umin, umax, X, U, cost, iters, st, p, &tg,\n"
        "                                  ws_all + size_t(bid) * per_b, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_mpc_general(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *c [[buffer(2)]], device const float *Q [[buffer(3)]],\n"
        "    device const float *R [[buffer(4)]], device const float *Qf [[buffer(5)]],\n"
        "    device const float *q [[buffer(6)]], device const float *r [[buffer(7)]],\n"
        "    device const float *qf [[buffer(8)]], device const float *x0 [[buffer(9)]],\n"
        "    device const float *xmin [[buffer(10)]], device const float *xmax [[buffer(11)]],\n"
        "    device const float *umin [[buffer(12)]], device const float *umax [[buffer(13)]],\n"
        "    device float *X [[buffer(14)]], device float *U [[buffer(15)]],\n"
        "    device float *cost [[buffer(16)]], device uint *iters [[buffer(17)]],\n"
        "    device CtrlStatDev *st [[buffer(18)]], constant CtrlMpcP &p [[buffer(19)]],\n"
        "    device float *ws_all [[buffer(20)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup MpcTg<32u, 16u, 64u> tg;\n"
        "    size_t per_b = size_t(p.T) * (p.n * p.m + p.m * p.m + p.n + 4u * p.m) +\n"
        "                   3u * size_t(p.T + 1u) * p.n;\n"
        "    mpc_kernel_core<32u, 16u, 64u>(A, B, c, Q, R, Qf, q, r, qf, x0, xmin, xmax,\n"
        "                                   umin, umax, X, U, cost, iters, st, p, &tg,\n"
        "                                   ws_all + size_t(bid) * per_b, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_mpc_summary(\n"
        "    device const float *U [[buffer(0)]], device CtrlStatDev *st [[buffer(1)]],\n"
        "    device uint *sum_u [[buffer(2)]], constant CtrlMpcP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float stot[256], spk[256];\n"
        "    threadgroup CtrlSsq ssq_t[256];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lt = 0.0f, lp = 0.0f;\n"
        "    CtrlSsq lq = {0.0f, 0.0f};\n"
        "    const uint tm = p.T * p.m, nb = p.b1 - p.b0;\n"
        "    if (fl == 0u) {\n"
        "        size_t total_el = size_t(nb) * tm;\n"
        "        device const float *base = U + size_t(p.b0) * tm;\n"
        "        for (size_t i = tid; i < total_el; i += 256u) {\n"
        "            float v = base[i];\n"
        "            lt += v; lp = fmax(lp, fabs(v)); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    stot[tid] = lt; spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) {\n"
        "            stot[tid] += stot[tid + s];\n"
        "            spk[tid] = fmax(spk[tid], spk[tid + s]);\n"
        "            ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        write_summary(st, sum_u, p.has_sum, stot[0], spk[0], spk[0], ssq_t[0],\n"
        "                      nb, 0u, 0u, 0u);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 5: Zonotope Reachability & Halfspace Safety Tube ----\n"
        "static inline bool zono_better(float sc_a, float l1_a, uint id_a,\n"
        "                               float sc_b, float l1_b, uint id_b) {\n"
        "    if (sc_a != sc_b) return sc_a > sc_b;\n"
        "    if (l1_a != l1_b) return l1_a > l1_b;\n"
        "    return id_a < id_b;\n"
        "}\n"
        "\n"
        "// Parallel Girard reduction (exact bitonic sort with strict total order)\n"
        "template<uint TG, typename SrcPtr, typename DstPtr>\n"
        "static inline void tg_girard_reduce(SrcPtr G_in, uint g_in, uint n,\n"
        "                                    uint mg, DstPtr G_out, uint tid,\n"
        "                                    threadgroup float *s_sc,\n"
        "                                    threadgroup float *s_l1,\n"
        "                                    threadgroup uint *s_id) {\n"
        "    if (g_in <= mg) {\n"
        "        for (uint idx = tid; idx < n * mg; idx += TG) {\n"
        "            uint r = idx / mg, c = idx - r * mg;\n"
        "            G_out[idx] = (c < g_in) ? G_in[r * g_in + c] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        return;\n"
        "    }\n"
        "    uint np = 1u;\n"
        "    while (np < g_in) np <<= 1;\n"
        "    for (uint j = tid; j < np; j += TG) {\n"
        "        if (j < g_in) {\n"
        "            float s1 = 0.0f, si = 0.0f;\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float av = fabs(G_in[i * g_in + j]);\n"
        "                s1 += av; si = fmax(si, av);\n"
        "            }\n"
        "            s_l1[j] = s1; s_sc[j] = s1 - si; s_id[j] = j;\n"
        "        } else {\n"
        "            s_l1[j] = -1.0f; s_sc[j] = -1.0f; s_id[j] = 0xFFFFFFFFu;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = 2u; k <= np; k <<= 1) {\n"
        "        for (uint j = k >> 1; j > 0u; j >>= 1) {\n"
        "            for (uint i = tid; i < np; i += TG) {\n"
        "                uint ixj = i ^ j;\n"
        "                if (ixj > i) {\n"
        "                    bool desc = ((i & k) == 0u);\n"
        "                    bool a_gt_b = zono_better(s_sc[i], s_l1[i], s_id[i],\n"
        "                                              s_sc[ixj], s_l1[ixj], s_id[ixj]);\n"
        "                    if ((desc && !a_gt_b) || (!desc && a_gt_b)) {\n"
        "                        float ts = s_sc[i]; s_sc[i] = s_sc[ixj]; s_sc[ixj] = ts;\n"
        "                        float tl = s_l1[i]; s_l1[i] = s_l1[ixj]; s_l1[ixj] = tl;\n"
        "                        uint ti = s_id[i]; s_id[i] = s_id[ixj]; s_id[ixj] = ti;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    const uint keep = mg - n;\n"
        "    for (uint idx = tid; idx < n * keep; idx += TG) {\n"
        "        uint r = idx / keep, c = idx - r * keep;\n"
        "        G_out[r * mg + c] = G_in[r * g_in + s_id[c]];\n"
        "    }\n"
        "    for (uint r = tid; r < n; r += TG) {\n"
        "        float bx = 0.0f;\n"
        "        for (uint c = keep; c < g_in; c++) bx += fabs(G_in[r * g_in + s_id[c]]);\n"
        "        for (uint c = 0u; c < n; c++) G_out[r * mg + (keep + c)] = (c == r) ? bx : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "template<uint TG, uint NMAX, uint GMAX>\n"
        "struct ZonoTg {\n"
        "    float sA[NMAX * NMAX], sc_cur[NMAX], sc_nxt[NMAX], sc_add[NMAX];\n"
        "    float s_sc[GMAX], s_l1[GMAX];\n"
        "    uint s_id[GMAX];\n"
        "    uint s_flags[TG];\n"
        "};\n"
        "\n"
        "template<uint TG, uint NMAX, uint GMAX, typename WsPtr>\n"
        "static inline void zono_kernel_core(\n"
        "    device const float *A_all, device const float *B_all,\n"
        "    device const float *c0_all, device const float *G0_all,\n"
        "    device const float *cu_all, device const float *Gu_all,\n"
        "    device const float *cw_all, device const float *Gw_all,\n"
        "    device const float *H_all, device const float *h_all,\n"
        "    device float *c_out_all, device float *G_out_all,\n"
        "    device float *margin_all, device uint *safe_all,\n"
        "    device CtrlStatDev *st, constant CtrlZonoP &p,\n"
        "    threadgroup ZonoTg<TG, NMAX, GMAX> *tg,\n"
        "    WsPtr ws, uint bid, uint tid) {\n"
        "    uint b = p.b0 + bid;\n"
        "    if (b >= p.b1) return;\n"
        "    const uint T = p.T, n = p.n, m = p.m, g0 = p.g0;\n"
        "    const uint gu = p.gu, gw = p.gw, mg = p.max_gens, nh = p.nh;\n"
        "    const uint g_add = gu + gw;\n"
        "    device const float *Ad = A_all + size_t(b) * n * n;\n"
        "    device const float *Bd = B_all + size_t(b) * n * m;\n"
        "    device const float *c0d = c0_all + size_t(b) * n;\n"
        "    device const float *G0d = G0_all + size_t(b) * n * g0;\n"
        "    device const float *cud = cu_all + size_t(b) * m;\n"
        "    device const float *Gud = Gu_all + size_t(b) * m * gu;\n"
        "    device const float *cwd = cw_all + size_t(b) * n;\n"
        "    device const float *Gwd = Gw_all + size_t(b) * n * gw;\n"
        "    device const float *Hd = H_all + size_t(b) * nh * n;\n"
        "    device const float *hd = h_all + size_t(b) * nh;\n"
        "    device float *cod = c_out_all + size_t(b) * (T + 1u) * n;\n"
        "    device float *God = G_out_all + size_t(b) * (T + 1u) * n * mg;\n"
        "    device float *md = margin_all + size_t(b) * (T + 1u) * nh;\n"
        "\n"
        "    threadgroup float *sA = tg->sA, *sc_cur = tg->sc_cur, *sc_nxt = tg->sc_nxt, *sc_add = tg->sc_add;\n"
        "    threadgroup float *s_sc = tg->s_sc, *s_l1 = tg->s_l1;\n"
        "    threadgroup uint *s_id = tg->s_id, *s_flags = tg->s_flags;\n"
        "\n"
        "    // Validate finiteness FIRST\n"
        "    uint nf = 0u;\n"
        "    for (uint i = tid; i < n * n; i += TG) {\n"
        "        float v = Ad[i]; if (!isfinite(v)) nf = 1u; sA[i] = v;\n"
        "    }\n"
        "    if (m > 0u) for (uint i = tid; i < n * m; i += TG) if (!isfinite(Bd[i])) nf = 1u;\n"
        "    for (uint i = tid; i < n; i += TG) {\n"
        "        float v = c0d[i]; if (!isfinite(v)) nf = 1u; sc_cur[i] = v;\n"
        "    }\n"
        "    for (uint i = tid; i < n * g0; i += TG) if (!isfinite(G0d[i])) nf = 1u;\n"
        "    if (p.has_cu != 0u) for (uint i = tid; i < m; i += TG) if (!isfinite(cud[i])) nf = 1u;\n"
        "    if (gu > 0u) for (uint i = tid; i < m * gu; i += TG) if (!isfinite(Gud[i])) nf = 1u;\n"
        "    if (p.has_cw != 0u) for (uint i = tid; i < n; i += TG) if (!isfinite(cwd[i])) nf = 1u;\n"
        "    if (gw > 0u) for (uint i = tid; i < n * gw; i += TG) if (!isfinite(Gwd[i])) nf = 1u;\n"
        "    if (nh > 0u) {\n"
        "        for (uint i = tid; i < nh * n; i += TG) if (!isfinite(Hd[i])) nf = 1u;\n"
        "        for (uint i = tid; i < nh; i += TG) if (!isfinite(hd[i])) nf = 1u;\n"
        "    }\n"
        "    s_flags[tid] = nf;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = TG >> 1; s > 0u; s >>= 1) {\n"
        "        if (tid < s) s_flags[tid] |= s_flags[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (s_flags[0] != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Workspace layout inside ws:\n"
        "    // G_cur [n * mg], G_add [n * g_add], G_raw [n * (mg + g_add)]\n"
        "    const uint off_Gc = 0u;\n"
        "    const uint off_Ga = n * mg;\n"
        "    const uint off_Gr = off_Ga + n * g_add;\n"
        "\n"
        "    uint bad = 0u;\n"
        "    for (uint i = tid; i < n; i += TG) {\n"
        "        float s = p.has_cw != 0u ? cwd[i] : 0.0f;\n"
        "        if (m > 0u && p.has_cu != 0u) {\n"
        "            for (uint j = 0u; j < m; j++) s = fma(Bd[i * m + j], cud[j], s);\n"
        "        }\n"
        "        if (!isfinite(s)) bad = 1u;\n"
        "        sc_add[i] = s;\n"
        "    }\n"
        "    if (gu > 0u) {\n"
        "        for (uint idx = tid; idx < n * gu; idx += TG) {\n"
        "            uint r = idx / gu, c = idx - r * gu;\n"
        "            float s = 0.0f;\n"
        "            for (uint j = 0u; j < m; j++) s = fma(Bd[r * m + j], Gud[j * gu + c], s);\n"
        "            if (!isfinite(s)) bad = 1u;\n"
        "            ws[off_Ga + r * g_add + c] = s;\n"
        "        }\n"
        "    }\n"
        "    if (gw > 0u) {\n"
        "        for (uint idx = tid; idx < n * gw; idx += TG) {\n"
        "            uint r = idx / gw, c = idx - r * gw;\n"
        "            ws[off_Ga + r * g_add + (gu + c)] = Gwd[idx];\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Step k = 0\n"
        "    for (uint i = tid; i < n; i += TG) cod[i] = sc_cur[i];\n"
        "    tg_girard_reduce<TG>(G0d, g0, n, mg, ws + off_Gc, tid, s_sc, s_l1, s_id);\n"
        "    for (uint i = tid; i < n * mg; i += TG) God[i] = ws[off_Gc + i];\n"
        "    uint g_cur = g0 < mg ? g0 : mg;\n"
        "    uint is_safe = 1u;\n"
        "\n"
        "    for (uint k = 0u; k <= T; k++) {\n"
        "        if (nh > 0u) {\n"
        "            if (TG == 32u) {\n"
        "                for (uint r = 0u; r < nh; r++) {\n"
        "                    float hc = 0.0f;\n"
        "                    for (uint i = 0u; i < n; i++) hc = fma(Hd[r * n + i], sc_cur[i], hc);\n"
        "                    float lsum = 0.0f;\n"
        "                    for (uint j = tid; j < g_cur; j += 32u) {\n"
        "                        float d = 0.0f;\n"
        "                        for (uint i = 0u; i < n; i++) d = fma(Hd[r * n + i], ws[off_Gc + i * mg + j], d);\n"
        "                        lsum += fabs(d);\n"
        "                    }\n"
        "                    float hG = simd_sum(lsum);\n"
        "                    float mgv = hd[r] - (hc + hG);\n"
        "                    if (tid == 0u) {\n"
        "                        if (!isfinite(mgv)) bad = 1u;\n"
        "                        if (p.has_margin != 0u) md[k * nh + r] = mgv;\n"
        "                        if (mgv < 0.0f) is_safe = 0u;\n"
        "                    }\n"
        "                }\n"
        "            } else {\n"
        "                uint loc_unsafe = 0u;\n"
        "                for (uint r = tid; r < nh; r += TG) {\n"
        "                    float hc = 0.0f;\n"
        "                    for (uint i = 0u; i < n; i++) hc = fma(Hd[r * n + i], sc_cur[i], hc);\n"
        "                    float hG = 0.0f;\n"
        "                    for (uint j = 0u; j < g_cur; j++) {\n"
        "                        float d = 0.0f;\n"
        "                        for (uint i = 0u; i < n; i++) d = fma(Hd[r * n + i], ws[off_Gc + i * mg + j], d);\n"
        "                        hG += fabs(d);\n"
        "                    }\n"
        "                    float mgv = hd[r] - (hc + hG);\n"
        "                    if (!isfinite(mgv)) bad = 1u;\n"
        "                    if (p.has_margin != 0u) md[k * nh + r] = mgv;\n"
        "                    if (mgv < 0.0f) loc_unsafe = 1u;\n"
        "                }\n"
        "                s_flags[tid] = loc_unsafe;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint s = TG >> 1; s > 0u; s >>= 1) {\n"
        "                    if (tid < s) s_flags[tid] |= s_flags[tid + s];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                if (s_flags[0] != 0u) is_safe = 0u;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "        if (k == T) break;\n"
        "\n"
        "        // Propagate k -> k + 1\n"
        "        for (uint i = tid; i < n; i += TG) {\n"
        "            float s = sc_add[i];\n"
        "            for (uint l = 0u; l < n; l++) s = fma(sA[i * n + l], sc_cur[l], s);\n"
        "            if (!isfinite(s)) bad = 1u;\n"
        "            sc_nxt[i] = s;\n"
        "            cod[(k + 1u) * n + i] = s;\n"
        "        }\n"
        "        const uint g_tot = g_cur + g_add;\n"
        "        for (uint idx = tid; idx < n * g_cur; idx += TG) {\n"
        "            uint r = idx / g_cur, c = idx - r * g_cur;\n"
        "            float s = 0.0f;\n"
        "            for (uint l = 0u; l < n; l++) s = fma(sA[r * n + l], ws[off_Gc + l * mg + c], s);\n"
        "            if (!isfinite(s)) bad = 1u;\n"
        "            ws[off_Gr + r * g_tot + c] = s;\n"
        "        }\n"
        "        if (g_add > 0u) {\n"
        "            for (uint idx = tid; idx < n * g_add; idx += TG) {\n"
        "                uint r = idx / g_add, c = idx - r * g_add;\n"
        "                ws[off_Gr + r * g_tot + (g_cur + c)] = ws[off_Ga + idx];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint i = tid; i < n; i += TG) sc_cur[i] = sc_nxt[i];\n"
        "        tg_girard_reduce<TG>(ws + off_Gr, g_tot, n, mg, ws + off_Gc, tid, s_sc, s_l1, s_id);\n"
        "        device float *Gk_dst = God + size_t(k + 1u) * n * mg;\n"
        "        for (uint i = tid; i < n * mg; i += TG) Gk_dst[i] = ws[off_Gc + i];\n"
        "        g_cur = g_tot < mg ? g_tot : mg;\n"
        "    }\n"
        "    s_flags[tid] = bad;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = TG >> 1; s > 0u; s >>= 1) {\n"
        "        if (tid < s) s_flags[tid] |= s_flags[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (s_flags[0] != 0u) {\n"
        "            atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        } else {\n"
        "            if (p.has_safe != 0u) safe_all[b] = is_safe;\n"
        "            if (is_safe != 0u) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "            atomic_fetch_max_explicit(&st->max_iters, T, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ctrl_zono_sram_fast(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *c0 [[buffer(2)]], device const float *G0 [[buffer(3)]],\n"
        "    device const float *cu [[buffer(4)]], device const float *Gu [[buffer(5)]],\n"
        "    device const float *cw [[buffer(6)]], device const float *Gw [[buffer(7)]],\n"
        "    device const float *H [[buffer(8)]], device const float *h [[buffer(9)]],\n"
        "    device float *co [[buffer(10)]], device float *Go [[buffer(11)]],\n"
        "    device float *mg [[buffer(12)]], device uint *sf [[buffer(13)]],\n"
        "    device CtrlStatDev *st [[buffer(14)]], constant CtrlZonoP &p [[buffer(15)]],\n"
        "    threadgroup float *dyn [[threadgroup(0)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup ZonoTg<32u, 16u, 64u> tg;\n"
        "    zono_kernel_core<32u, 16u, 64u>(A, B, c0, G0, cu, Gu, cw, Gw, H, h, co, Go, mg, sf,\n"
        "                                    st, p, &tg, dyn, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_zono_sram(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *c0 [[buffer(2)]], device const float *G0 [[buffer(3)]],\n"
        "    device const float *cu [[buffer(4)]], device const float *Gu [[buffer(5)]],\n"
        "    device const float *cw [[buffer(6)]], device const float *Gw [[buffer(7)]],\n"
        "    device const float *H [[buffer(8)]], device const float *h [[buffer(9)]],\n"
        "    device float *co [[buffer(10)]], device float *Go [[buffer(11)]],\n"
        "    device float *mg [[buffer(12)]], device uint *sf [[buffer(13)]],\n"
        "    device CtrlStatDev *st [[buffer(14)]], constant CtrlZonoP &p [[buffer(15)]],\n"
        "    threadgroup float *dyn [[threadgroup(0)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup ZonoTg<64u, 32u, 512u> tg;\n"
        "    zono_kernel_core<64u, 32u, 512u>(A, B, c0, G0, cu, Gu, cw, Gw, H, h, co, Go, mg, sf,\n"
        "                                     st, p, &tg, dyn, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_zono_general(\n"
        "    device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],\n"
        "    device const float *c0 [[buffer(2)]], device const float *G0 [[buffer(3)]],\n"
        "    device const float *cu [[buffer(4)]], device const float *Gu [[buffer(5)]],\n"
        "    device const float *cw [[buffer(6)]], device const float *Gw [[buffer(7)]],\n"
        "    device const float *H [[buffer(8)]], device const float *h [[buffer(9)]],\n"
        "    device float *co [[buffer(10)]], device float *Go [[buffer(11)]],\n"
        "    device float *mg [[buffer(12)]], device uint *sf [[buffer(13)]],\n"
        "    device CtrlStatDev *st [[buffer(14)]], constant CtrlZonoP &p [[buffer(15)]],\n"
        "    device float *ws_all [[buffer(16)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup ZonoTg<64u, 32u, 512u> tg;\n"
        "    size_t g_add = size_t(p.gu) + size_t(p.gw);\n"
        "    size_t per_b = size_t(p.n) * (2u * size_t(p.max_gens) + 2u * g_add);\n"
        "    zono_kernel_core<64u, 32u, 512u>(A, B, c0, G0, cu, Gu, cw, Gw, H, h, co, Go, mg, sf,\n"
        "                                     st, p, &tg, ws_all + size_t(bid) * per_b, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void ctrl_zono_summary(\n"
        "    device const float *co [[buffer(0)]], device CtrlStatDev *st [[buffer(1)]],\n"
        "    device uint *sum_u [[buffer(2)]], constant CtrlZonoP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float stot[256], spk[256];\n"
        "    threadgroup CtrlSsq ssq_t[256];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lt = 0.0f, lp = 0.0f;\n"
        "    CtrlSsq lq = {0.0f, 0.0f};\n"
        "    const uint csz = (p.T + 1u) * p.n, nb = p.b1 - p.b0;\n"
        "    if (fl == 0u) {\n"
        "        size_t total_el = size_t(nb) * csz;\n"
        "        device const float *base = co + size_t(p.b0) * csz;\n"
        "        for (size_t i = tid; i < total_el; i += 256u) {\n"
        "            float v = base[i];\n"
        "            lt += v; lp = fmax(lp, fabs(v)); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    stot[tid] = lt; spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) {\n"
        "            stot[tid] += stot[tid + s];\n"
        "            spk[tid] = fmax(spk[tid], spk[tid + s]);\n"
        "            ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint sf = atomic_load_explicit(&st->counts[1], memory_order_relaxed);\n"
        "        write_summary(st, sum_u, p.has_sum, stot[0], spk[0], spk[0], ssq_t[0],\n"
        "                      nb, sf, 0u, 0u);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 4: Bit-Identical Batched MPPI
// ---------------------------------------------------------------------------

static NSString *ctrl_metal_source_part4(void)
{
    static const char src[] =
        "// ---- Shared Bit-Exact Philox4x32-10 & Minimax Box-Muller / Exp ----\n"
        "#pragma clang fp contract(off)\n"
        "static inline uint4 ctrl_philox4x32_10(uint c0, uint c1, uint c2, uint c3,\n"
        "                                       uint k0, uint k1) {\n"
        "    const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;\n"
        "    const uint W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;\n"
        "    for (uint it = 0u; it < 10u; it++) {\n"
        "        uint hi0 = mulhi(M0, c0), lo0 = M0 * c0;\n"
        "        uint hi1 = mulhi(M1, c2), lo1 = M1 * c2;\n"
        "        c0 = hi1 ^ c1 ^ k0; c1 = lo1;\n"
        "        c2 = hi0 ^ c3 ^ k1; c3 = lo0;\n"
        "        k0 += W0; k1 += W1;\n"
        "    }\n"
        "    return uint4(c0, c1, c2, c3);\n"
        "}\n"
        "\n"
        "static inline float ctrl_logf(float x) {\n"
        "    uint ix = as_type<uint>(x);\n"
        "    int e = int(ix >> 23) - 127;\n"
        "    uint im = (ix & 0x007FFFFFu) | 0x3F800000u;\n"
        "    if (im > 0x3FB504F3u) { im -= 0x00800000u; e += 1; }\n"
        "    float m = as_type<float>(im);\n"
        "    float t = (m - 1.0f) / (m + 1.0f);\n"
        "    float t2 = t * t;\n"
        "    float p = fma(t2, 0.11111111f, 0.14285714f);\n"
        "    p = fma(t2, p, 0.2f);\n"
        "    p = fma(t2, p, 0.33333334f);\n"
        "    float t2x = 2.0f * t;\n"
        "    float lm = fma(t2x * t2, p, t2x);\n"
        "    float ef = float(e);\n"
        "    return fma(ef, 0.693145751953125f, fma(ef, 1.4286068203094172e-6f, lm));\n"
        "}\n"
        "\n"
        "static inline float ctrl_expf(float x) {\n"
        "    if (x <= -87.0f) return 0.0f;\n"
        "    if (x >= 88.0f) return 3.4028234e38f;\n"
        "    float nf = floor(fma(x, 1.4426950408889634f, 0.5f));\n"
        "    int n = int(nf);\n"
        "    float r = fma(nf, -0.693145751953125f, x);\n"
        "    r = fma(nf, -1.4286068203094172e-6f, r);\n"
        "    float p = fma(r, 1.98412698e-4f, 1.38888889e-3f);\n"
        "    p = fma(r, p, 8.33333333e-3f);\n"
        "    p = fma(r, p, 4.16666667e-2f);\n"
        "    p = fma(r, p, 1.66666667e-1f);\n"
        "    p = fma(r, p, 0.5f);\n"
        "    p = fma(r, p, 1.0f);\n"
        "    p = fma(r, p, 1.0f);\n"
        "    float pow2 = as_type<float>(uint(n + 127) << 23);\n"
        "    return p * pow2;\n"
        "}\n"
        "\n"
        "static inline float2 ctrl_sincos_turn(float u) {\n"
        "    float qf = floor(fma(4.0f, u, 0.5f));\n"
        "    uint q = uint(int(qf));\n"
        "    float r = fma(4.0f, u, -qf) * 1.5707963267948966f;\n"
        "    float r2 = r * r;\n"
        "    float sp = fma(r2, 2.75573192e-6f, -1.98412698e-4f);\n"
        "    sp = fma(r2, sp, 8.33333333e-3f);\n"
        "    sp = fma(r2, sp, -1.66666667e-1f);\n"
        "    float sr = fma(r * r2, sp, r);\n"
        "    float cp = fma(r2, 2.48015873e-5f, -1.38888889e-3f);\n"
        "    cp = fma(r2, cp, 4.16666667e-2f);\n"
        "    cp = fma(r2, cp, -0.5f);\n"
        "    float cr = fma(r2, cp, 1.0f);\n"
        "    switch (q & 3u) {\n"
        "    case 0u: return float2(sr, cr);\n"
        "    case 1u: return float2(cr, -sr);\n"
        "    case 2u: return float2(-sr, -cr);\n"
        "    default: return float2(-cr, sr);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float2 ctrl_box_muller(uint r0, uint r1) {\n"
        "    float u0 = (float(r0 >> 8) + 0.5f) * 5.9604644775390625e-8f;\n"
        "    float u1 = (float(r1 >> 8) + 0.5f) * 5.9604644775390625e-8f;\n"
        "    float rad = precise::sqrt(-2.0f * ctrl_logf(u0));\n"
        "    float2 sc = ctrl_sincos_turn(u1);\n"
        "    return float2(rad * sc.y, rad * sc.x);\n"
        "}\n"
        "\n"
        "static inline void mppi_sample_eps_dev(uint batch_id, uint k_idx,\n"
        "                                       uint iter_step, uint m,\n"
        "                                       uint seed_lo, uint seed_hi,\n"
        "                                       float noise_std,\n"
        "                                       threadgroup const float *E_mat,\n"
        "                                       thread float *eps_out) {\n"
        "    float z[16];\n"
        "    for (uint blk = 0u; blk * 4u < m; blk++) {\n"
        "        uint4 r = ctrl_philox4x32_10(batch_id, k_idx, iter_step, blk, seed_lo, seed_hi);\n"
        "        float2 z01 = ctrl_box_muller(r.x, r.y);\n"
        "        float2 z23 = ctrl_box_muller(r.z, r.w);\n"
        "        uint base = blk * 4u;\n"
        "        if (base + 0u < m) z[base + 0u] = z01.x;\n"
        "        if (base + 1u < m) z[base + 1u] = z01.y;\n"
        "        if (base + 2u < m) z[base + 2u] = z23.x;\n"
        "        if (base + 3u < m) z[base + 3u] = z23.y;\n"
        "    }\n"
        "    if (noise_std > 0.0f) {\n"
        "        for (uint j = 0u; j < m; j++) eps_out[j] = noise_std * z[j];\n"
        "    } else {\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            float s = 0.0f;\n"
        "            for (uint j = i; j < m; j++) s = fma(E_mat[i * m + j], z[j], s);\n"
        "            eps_out[i] = s;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float mppi_obs_cost_dev(thread const float *x, uint n,\n"
        "                                      threadgroup const float *obs,\n"
        "                                      uint n_obs) {\n"
        "    float c = 0.0f;\n"
        "    float x0 = x[0], x1 = n > 1u ? x[1] : 0.0f;\n"
        "    for (uint o = 0u; o < n_obs; o++) {\n"
        "        float cx = obs[4u * o + 0u], cy = obs[4u * o + 1u];\n"
        "        float rad = obs[4u * o + 2u], wt = obs[4u * o + 3u];\n"
        "        float d = ctrl_hypot_safe(x0 - cx, n > 1u ? (x1 - cy) : 0.0f);\n"
        "        if (d < rad) {\n"
        "            float pen = 1.0f - (d / rad);\n"
        "            c = fma(wt, pen * pen, c);\n"
        "        }\n"
        "    }\n"
        "    return c;\n"
        "}\n"
        "\n"
        "// Pass 0: Validate ALL MPPI inputs, factor R -> E_mat, store Qs/Qfs/Rs, init U_out\n"
        "kernel void ctrl_mppi_prep(\n"
        "    device const float *A_all [[buffer(0)]], device const float *B_all [[buffer(1)]],\n"
        "    device const float *c_all [[buffer(2)]], device const float *Q_all [[buffer(3)]],\n"
        "    device const float *R_all [[buffer(4)]], device const float *Qf_all [[buffer(5)]],\n"
        "    device const float *x0_all [[buffer(6)]], device const float *xref_all [[buffer(7)]],\n"
        "    device const float *unom_all [[buffer(8)]], device const float *umin_all [[buffer(9)]],\n"
        "    device const float *umax_all [[buffer(10)]], device const float *obs_all [[buffer(11)]],\n"
        "    device float *U_all [[buffer(12)]],\n"
        "    device float *E_buf [[buffer(13)]], device float *Qs_buf [[buffer(14)]],\n"
        "    device float *Qfs_buf [[buffer(15)]], device float *Rs_buf [[buffer(16)]],\n"
        "    device CtrlStatDev *st [[buffer(17)]], constant CtrlMppiP &p [[buffer(18)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint b = p.b0 + bid;\n"
        "    if (b >= p.b1) return;\n"
        "    const uint T = p.T, n = p.n, m = p.m;\n"
        "    const uint nn = n * n, nm = n * m, mm = m * m, tn = T * n, tm = T * m;\n"
        "    const uint xsz = (T + 1u) * n;\n"
        "    device const float *Ad = A_all + size_t(b) * nn;\n"
        "    device const float *Bd = B_all + size_t(b) * nm;\n"
        "    device const float *cd = c_all + size_t(b) * tn;\n"
        "    device const float *Qd = Q_all + size_t(b) * nn;\n"
        "    device const float *Rd = R_all + size_t(b) * mm;\n"
        "    device const float *Qfd = Qf_all + size_t(b) * nn;\n"
        "    device const float *x0d = x0_all + size_t(b) * n;\n"
        "    device const float *xrefd = xref_all + size_t(b) * xsz;\n"
        "    device const float *unomd = unom_all + size_t(b) * tm;\n"
        "    device const float *umind = umin_all + size_t(b) * m;\n"
        "    device const float *umaxd = umax_all + size_t(b) * m;\n"
        "    device const float *obsd = obs_all + size_t(b) * p.n_obs * 4u;\n"
        "    device float *Ud = U_all + size_t(b) * tm;\n"
        "\n"
        "    threadgroup float sQ[32 * 32], sL[32 * 32], sT[32 * 32];\n"
        "    threadgroup float sR[16 * 16], sLR[16 * 16], sE[16 * 16];\n"
        "    threadgroup float sred[32];\n"
        "    threadgroup int sok;\n"
        "\n"
        "    // 1. Finiteness FIRST across ALL inputs (NONFINITE > RANGE)\n"
        "    uint nf = 0u;\n"
        "    for (uint i = tid; i < nn; i += 32u) {\n"
        "        if (!isfinite(Ad[i]) || !isfinite(Qd[i])) nf = 1u;\n"
        "        if (p.has_Qf != 0u && !isfinite(Qfd[i])) nf = 1u;\n"
        "    }\n"
        "    for (uint i = tid; i < nm; i += 32u) if (!isfinite(Bd[i])) nf = 1u;\n"
        "    for (uint i = tid; i < mm; i += 32u) if (!isfinite(Rd[i])) nf = 1u;\n"
        "    if (p.has_c != 0u) for (uint i = tid; i < tn; i += 32u) if (!isfinite(cd[i])) nf = 1u;\n"
        "    for (uint i = tid; i < n; i += 32u) if (!isfinite(x0d[i])) nf = 1u;\n"
        "    if (p.has_xref != 0u) for (uint i = tid; i < xsz; i += 32u) if (!isfinite(xrefd[i])) nf = 1u;\n"
        "    if (p.has_unom != 0u) for (uint i = tid; i < tm; i += 32u) if (!isfinite(unomd[i])) nf = 1u;\n"
        "    if (p.has_umin != 0u) for (uint i = tid; i < m; i += 32u) if (!isfinite(umind[i])) nf = 1u;\n"
        "    if (p.has_umax != 0u) for (uint i = tid; i < m; i += 32u) if (!isfinite(umaxd[i])) nf = 1u;\n"
        "    for (uint i = tid; i < p.n_obs * 4u; i += 32u) if (!isfinite(obsd[i])) nf = 1u;\n"
        "    sred[tid] = float(nf);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 16u; s > 0u; s >>= 1) { if (tid < s) sred[tid] = fmax(sred[tid], sred[tid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "    if (sred[0] > 0.0f) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 2. PSD/SPD + bounds + obstacles checks\n"
        "    uint qst = tg_validate_sym<32u, 32u>(Qd, sQ, sL, sT, n, false, tid, sred, &sok);\n"
        "    if (qst != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, qst, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    for (uint idx = tid; idx < nn; idx += 32u) {\n"
        "        uint r = idx / n, c = idx - r * n;\n"
        "        Qs_buf[size_t(bid) * nn + idx] = sQ[r * 32u + c];\n"
        "    }\n"
        "    if (p.has_Qf != 0u) {\n"
        "        uint qfst = tg_validate_sym<32u, 32u>(Qfd, sQ, sL, sT, n, false, tid, sred, &sok);\n"
        "        if (qfst != 0u) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, qfst, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "    for (uint idx = tid; idx < nn; idx += 32u) {\n"
        "        uint r = idx / n, c = idx - r * n;\n"
        "        Qfs_buf[size_t(bid) * nn + idx] = sQ[r * 32u + c];\n"
        "    }\n"
        "    uint rst = tg_validate_sym<16u, 32u>(Rd, sR, sLR, sE, m, true, tid, sred, &sok);\n"
        "    if (rst != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, rst, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    for (uint idx = tid; idx < mm; idx += 32u) {\n"
        "        uint r = idx / m, c = idx - r * m;\n"
        "        Rs_buf[size_t(bid) * mm + idx] = sR[r * 16u + c];\n"
        "    }\n"
        "    uint rng_bad = 0u;\n"
        "    if (p.has_umin != 0u && p.has_umax != 0u) {\n"
        "        for (uint j = tid; j < m; j += 32u) if (umind[j] > umaxd[j]) rng_bad = 1u;\n"
        "    }\n"
        "    for (uint o = tid; o < p.n_obs; o += 32u) {\n"
        "        if (!(obsd[4u * o + 2u] > 0.0f) || obsd[4u * o + 3u] < 0.0f) rng_bad = 1u;\n"
        "    }\n"
        "    sred[tid] = float(rng_bad);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 16u; s > 0u; s >>= 1) { if (tid < s) sred[tid] = fmax(sred[tid], sred[tid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "    if (sred[0] > 0.0f) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_RANGE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 3. E_mat = sqrt(lambda) * L_R^{-T} (when noise_std == 0)\n"
        "    if (p.noise_std == 0.0f) {\n"
        "        float sl = precise::sqrt(p.lambda);\n"
        "        for (uint i = tid; i < 256u; i += 32u) {\n"
        "            uint r = i >> 4, c = i & 15u;\n"
        "            sE[i] = (r == c && r < m) ? sl : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_trsm_lt<16u, 32u>(sLR, sE, sR, m, m, tid);\n"
        "        uint ebad = 0u;\n"
        "        for (uint idx = tid; idx < mm; idx += 32u) {\n"
        "            uint r = idx / m, c = idx - r * m;\n"
        "            float v = sR[r * 16u + c];\n"
        "            if (!isfinite(v)) ebad = 1u;\n"
        "            E_buf[size_t(bid) * mm + idx] = v;\n"
        "        }\n"
        "        sred[tid] = float(ebad);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = 16u; s > 0u; s >>= 1) { if (tid < s) sred[tid] = fmax(sred[tid], sred[tid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "        if (sred[0] > 0.0f) {\n"
        "            if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint idx = tid; idx < mm; idx += 32u) E_buf[size_t(bid) * mm + idx] = 0.0f;\n"
        "    }\n"
        "\n"
        "    // 4. Initialize U_out\n"
        "    for (uint idx = tid; idx < tm; idx += 32u) {\n"
        "        uint j = idx % m;\n"
        "        float u = p.has_unom != 0u ? unomd[idx] : 0.0f;\n"
        "        if (p.has_umin != 0u && u < umind[j]) u = umind[j];\n"
        "        if (p.has_umax != 0u && u > umaxd[j]) u = umaxd[j];\n"
        "        Ud[idx] = u;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 1 (Fast Register-Resident n<=16, m<=8): 64 rollouts/TG, zero DRAM spill\n"
        "kernel void ctrl_mppi_rollout_16(\n"
        "    device const float *A_all [[buffer(0)]], device const float *B_all [[buffer(1)]],\n"
        "    device const float *c_all [[buffer(2)]], device const float *Qs_buf [[buffer(3)]],\n"
        "    device const float *Rs_buf [[buffer(4)]], device const float *Qfs_buf [[buffer(5)]],\n"
        "    device const float *x0_all [[buffer(6)]], device const float *xref_all [[buffer(7)]],\n"
        "    device const float *U_all [[buffer(8)]], device const float *umin_all [[buffer(9)]],\n"
        "    device const float *umax_all [[buffer(10)]], device const float *obs_all [[buffer(11)]],\n"
        "    device const float *E_buf [[buffer(12)]],\n"
        "    device float *J_buf [[buffer(13)]], device float *chunk_Jmin [[buffer(14)]],\n"
        "    device CtrlStatDev *st [[buffer(15)]], constant CtrlMppiP &p [[buffer(16)]],\n"
        "    uint gid_tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b_loc = gid_tg / p.n_chunks;\n"
        "    uint ch = gid_tg - b_loc * p.n_chunks;\n"
        "    uint b = p.b0 + b_loc;\n"
        "    if (b >= p.b1) return;\n"
        "    const uint K = p.K, T = p.T, n = p.n, m = p.m;\n"
        "    const uint nn = n * n, nm = n * m, mm = m * m, tn = T * n, tm = T * m;\n"
        "    const uint xsz = (T + 1u) * n;\n"
        "\n"
        "    threadgroup float sA[16 * 16], sB[16 * 8], sQ[16 * 16], sQf[16 * 16];\n"
        "    threadgroup float sR[8 * 8], sE[8 * 8], s_x0[16];\n"
        "    threadgroup float s_umin[8], s_umax[8], s_obs[32 * 4];\n"
        "    threadgroup float s_uRu[256], s_Ru[512], s_jmin[64];\n"
        "\n"
        "    device const float *Ad = A_all + size_t(b) * nn;\n"
        "    device const float *Bd = B_all + size_t(b) * nm;\n"
        "    device const float *cd = c_all + size_t(b) * tn;\n"
        "    device const float *Qd = Qs_buf + size_t(b_loc) * nn;\n"
        "    device const float *Qfd = Qfs_buf + size_t(b_loc) * nn;\n"
        "    device const float *Rd = Rs_buf + size_t(b_loc) * mm;\n"
        "    device const float *Ed = E_buf + size_t(b_loc) * mm;\n"
        "    device const float *x0d = x0_all + size_t(b) * n;\n"
        "    device const float *xrefd = xref_all + size_t(b) * xsz;\n"
        "    device const float *Ud = U_all + size_t(b) * tm;\n"
        "    device const float *umind = umin_all + size_t(b) * m;\n"
        "    device const float *umaxd = umax_all + size_t(b) * m;\n"
        "    device const float *obsd = obs_all + size_t(b) * p.n_obs * 4u;\n"
        "\n"
        "    for (uint i = tid; i < nn; i += 64u) { sA[i] = Ad[i]; sQ[i] = Qd[i]; sQf[i] = Qfd[i]; }\n"
        "    for (uint i = tid; i < nm; i += 64u) sB[i] = Bd[i];\n"
        "    for (uint i = tid; i < mm; i += 64u) { sR[i] = Rd[i]; sE[i] = Ed[i]; }\n"
        "    for (uint i = tid; i < n; i += 64u) s_x0[i] = x0d[i];\n"
        "    for (uint j = tid; j < m; j += 64u) {\n"
        "        if (p.has_umin != 0u) s_umin[j] = umind[j];\n"
        "        if (p.has_umax != 0u) s_umax[j] = umaxd[j];\n"
        "    }\n"
        "    for (uint i = tid; i < p.n_obs * 4u; i += 64u) s_obs[i] = obsd[i];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const bool cache_Ru = (tm <= 512u);\n"
        "    for (uint t = tid; t < T; t += 64u) {\n"
        "        float qu = 0.0f;\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            float s = 0.0f;\n"
        "            for (uint j = 0u; j < m; j++) s = fma(sR[i * m + j], Ud[t * m + j], s);\n"
        "            if (cache_Ru) s_Ru[t * m + i] = s;\n"
        "            qu = fma(Ud[t * m + i], s, qu);\n"
        "        }\n"
        "        s_uRu[t] = 0.5f * qu;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint k = ch * CTRL_MPPI_CHUNK + tid;\n"
        "    float J_loc = FLT_MAX;\n"
        "    if (k < K) {\n"
        "        float x[16], xn[16], eps[8];\n"
        "        for (uint i = 0u; i < n; i++) x[i] = s_x0[i];\n"
        "        float J = 0.0f;\n"
        "        for (uint t = 0u; t < T; t++) {\n"
        "            float qx = 0.0f;\n"
        "            if (p.has_xref == 0u) {\n"
        "                for (uint i = 0u; i < n; i++) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint l = 0u; l < n; l++) s = fma(sQ[i * n + l], x[l], s);\n"
        "                    qx = fma(x[i], s, qx);\n"
        "                }\n"
        "            } else {\n"
        "                for (uint i = 0u; i < n; i++) xn[i] = x[i] - xrefd[t * n + i];\n"
        "                for (uint i = 0u; i < n; i++) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint l = 0u; l < n; l++) s = fma(sQ[i * n + l], xn[l], s);\n"
        "                    qx = fma(xn[i], s, qx);\n"
        "                }\n"
        "            }\n"
        "            J += 0.5f * qx;\n"
        "            uint is_key = (p.iter_idx << 16) | t;\n"
        "            mppi_sample_eps_dev(b, k, is_key, m, p.seed_lo, p.seed_hi, p.noise_std, sE, eps);\n"
        "            float uRe = 0.0f;\n"
        "            for (uint j = 0u; j < m; j++) {\n"
        "                float uj = Ud[t * m + j];\n"
        "                float vj = uj + eps[j];\n"
        "                if (p.has_umin != 0u && vj < s_umin[j]) vj = s_umin[j];\n"
        "                if (p.has_umax != 0u && vj > s_umax[j]) vj = s_umax[j];\n"
        "                float Ruj;\n"
        "                if (cache_Ru) {\n"
        "                    Ruj = s_Ru[t * m + j];\n"
        "                } else {\n"
        "                    Ruj = 0.0f;\n"
        "                    for (uint l = 0u; l < m; l++) Ruj = fma(sR[j * m + l], Ud[t * m + l], Ruj);\n"
        "                }\n"
        "                uRe = fma(Ruj, vj - uj, uRe);\n"
        "                eps[j] = vj;\n"
        "            }\n"
        "            J += s_uRu[t] + uRe;\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float s = p.has_c != 0u ? cd[t * n + i] : 0.0f;\n"
        "                for (uint l = 0u; l < n; l++) s = fma(sA[i * n + l], x[l], s);\n"
        "                for (uint j = 0u; j < m; j++) s = fma(sB[i * m + j], eps[j], s);\n"
        "                xn[i] = s;\n"
        "            }\n"
        "            for (uint i = 0u; i < n; i++) x[i] = xn[i];\n"
        "            if (p.n_obs > 0u) J += mppi_obs_cost_dev(x, n, s_obs, p.n_obs);\n"
        "        }\n"
        "        float qf_v = 0.0f;\n"
        "        if (p.has_xref == 0u) {\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float s = 0.0f;\n"
        "                for (uint l = 0u; l < n; l++) s = fma(sQf[i * n + l], x[l], s);\n"
        "                qf_v = fma(x[i], s, qf_v);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint i = 0u; i < n; i++) xn[i] = x[i] - xrefd[T * n + i];\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float s = 0.0f;\n"
        "                for (uint l = 0u; l < n; l++) s = fma(sQf[i * n + l], xn[l], s);\n"
        "                qf_v = fma(xn[i], s, qf_v);\n"
        "            }\n"
        "        }\n"
        "        J += 0.5f * qf_v;\n"
        "        if (!isfinite(J)) {\n"
        "            atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        } else {\n"
        "            J_buf[size_t(b_loc) * K + k] = J;\n"
        "            J_loc = J;\n"
        "        }\n"
        "    }\n"
        "    if (tid >= 32u) s_jmin[tid - 32u] = J_loc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid < 32u) {\n"
        "        float mn = fmin(J_loc, s_jmin[tid]);\n"
        "        mn = simd_min(mn);\n"
        "        if (tid == 0u) chunk_Jmin[size_t(b_loc) * p.n_chunks + ch] = mn;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 1 (General n<=32, m<=16): Parallel 64-rollout chunks\n"
        "kernel void ctrl_mppi_rollout(\n"
        "    device const float *A_all [[buffer(0)]], device const float *B_all [[buffer(1)]],\n"
        "    device const float *c_all [[buffer(2)]], device const float *Qs_buf [[buffer(3)]],\n"
        "    device const float *Rs_buf [[buffer(4)]], device const float *Qfs_buf [[buffer(5)]],\n"
        "    device const float *x0_all [[buffer(6)]], device const float *xref_all [[buffer(7)]],\n"
        "    device const float *U_all [[buffer(8)]], device const float *umin_all [[buffer(9)]],\n"
        "    device const float *umax_all [[buffer(10)]], device const float *obs_all [[buffer(11)]],\n"
        "    device const float *E_buf [[buffer(12)]],\n"
        "    device float *J_buf [[buffer(13)]], device float *chunk_Jmin [[buffer(14)]],\n"
        "    device CtrlStatDev *st [[buffer(15)]], constant CtrlMppiP &p [[buffer(16)]],\n"
        "    uint gid_tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b_loc = gid_tg / p.n_chunks;\n"
        "    uint ch = gid_tg - b_loc * p.n_chunks;\n"
        "    uint b = p.b0 + b_loc;\n"
        "    if (b >= p.b1) return;\n"
        "    const uint K = p.K, T = p.T, n = p.n, m = p.m;\n"
        "    const uint nn = n * n, nm = n * m, mm = m * m, tn = T * n, tm = T * m;\n"
        "    const uint xsz = (T + 1u) * n;\n"
        "\n"
        "    threadgroup float sA[32 * 32], sB[32 * 16], sQ[32 * 32], sQf[32 * 32];\n"
        "    threadgroup float sR[16 * 16], sE[16 * 16], s_x0[32];\n"
        "    threadgroup float s_umin[16], s_umax[16], s_obs[32 * 4];\n"
        "    threadgroup float s_uRu[256], s_jmin[64];\n"
        "\n"
        "    device const float *Ad = A_all + size_t(b) * nn;\n"
        "    device const float *Bd = B_all + size_t(b) * nm;\n"
        "    device const float *cd = c_all + size_t(b) * tn;\n"
        "    device const float *Qd = Qs_buf + size_t(b_loc) * nn;\n"
        "    device const float *Qfd = Qfs_buf + size_t(b_loc) * nn;\n"
        "    device const float *Rd = Rs_buf + size_t(b_loc) * mm;\n"
        "    device const float *Ed = E_buf + size_t(b_loc) * mm;\n"
        "    device const float *x0d = x0_all + size_t(b) * n;\n"
        "    device const float *xrefd = xref_all + size_t(b) * xsz;\n"
        "    device const float *Ud = U_all + size_t(b) * tm;\n"
        "    device const float *umind = umin_all + size_t(b) * m;\n"
        "    device const float *umaxd = umax_all + size_t(b) * m;\n"
        "    device const float *obsd = obs_all + size_t(b) * p.n_obs * 4u;\n"
        "\n"
        "    for (uint i = tid; i < nn; i += 64u) { sA[i] = Ad[i]; sQ[i] = Qd[i]; sQf[i] = Qfd[i]; }\n"
        "    for (uint i = tid; i < nm; i += 64u) sB[i] = Bd[i];\n"
        "    for (uint i = tid; i < mm; i += 64u) { sR[i] = Rd[i]; sE[i] = Ed[i]; }\n"
        "    for (uint i = tid; i < n; i += 64u) s_x0[i] = x0d[i];\n"
        "    for (uint j = tid; j < m; j += 64u) {\n"
        "        if (p.has_umin != 0u) s_umin[j] = umind[j];\n"
        "        if (p.has_umax != 0u) s_umax[j] = umaxd[j];\n"
        "    }\n"
        "    for (uint i = tid; i < p.n_obs * 4u; i += 64u) s_obs[i] = obsd[i];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Precompute 0.5 * u^T R u per stage in parallel\n"
        "    for (uint t = tid; t < T; t += 64u) {\n"
        "        float qu = 0.0f;\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            float s = 0.0f;\n"
        "            for (uint j = 0u; j < m; j++) s = fma(sR[i * m + j], Ud[t * m + j], s);\n"
        "            qu = fma(Ud[t * m + i], s, qu);\n"
        "        }\n"
        "        s_uRu[t] = 0.5f * qu;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint k = ch * CTRL_MPPI_CHUNK + tid;\n"
        "    float J_loc = FLT_MAX;\n"
        "    if (k < K) {\n"
        "        float x[32], xn[32], dx[32], eps[16], v[16];\n"
        "        for (uint i = 0u; i < n; i++) x[i] = s_x0[i];\n"
        "        float J = 0.0f;\n"
        "        for (uint t = 0u; t < T; t++) {\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                dx[i] = p.has_xref != 0u ? (x[i] - xrefd[t * n + i]) : x[i];\n"
        "            }\n"
        "            float qx = 0.0f;\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float s = 0.0f;\n"
        "                for (uint l = 0u; l < n; l++) s = fma(sQ[i * n + l], dx[l], s);\n"
        "                qx = fma(dx[i], s, qx);\n"
        "            }\n"
        "            J += 0.5f * qx;\n"
        "            uint is_key = (p.iter_idx << 16) | t;\n"
        "            mppi_sample_eps_dev(b, k, is_key, m, p.seed_lo, p.seed_hi, p.noise_std, sE, eps);\n"
        "            float uRe = 0.0f;\n"
        "            for (uint j = 0u; j < m; j++) {\n"
        "                float uj = Ud[t * m + j];\n"
        "                float vj = uj + eps[j];\n"
        "                if (p.has_umin != 0u && vj < s_umin[j]) vj = s_umin[j];\n"
        "                if (p.has_umax != 0u && vj > s_umax[j]) vj = s_umax[j];\n"
        "                v[j] = vj;\n"
        "                float Ruj = 0.0f;\n"
        "                for (uint l = 0u; l < m; l++) Ruj = fma(sR[j * m + l], Ud[t * m + l], Ruj);\n"
        "                uRe = fma(Ruj, vj - uj, uRe);\n"
        "            }\n"
        "            J += s_uRu[t] + uRe;\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float s = p.has_c != 0u ? cd[t * n + i] : 0.0f;\n"
        "                for (uint l = 0u; l < n; l++) s = fma(sA[i * n + l], x[l], s);\n"
        "                for (uint j = 0u; j < m; j++) s = fma(sB[i * m + j], v[j], s);\n"
        "                xn[i] = s;\n"
        "            }\n"
        "            for (uint i = 0u; i < n; i++) x[i] = xn[i];\n"
        "            if (p.n_obs > 0u) J += mppi_obs_cost_dev(x, n, s_obs, p.n_obs);\n"
        "        }\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            dx[i] = p.has_xref != 0u ? (x[i] - xrefd[T * n + i]) : x[i];\n"
        "        }\n"
        "        float qf_v = 0.0f;\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            float s = 0.0f;\n"
        "            for (uint l = 0u; l < n; l++) s = fma(sQf[i * n + l], dx[l], s);\n"
        "            qf_v = fma(dx[i], s, qf_v);\n"
        "        }\n"
        "        J += 0.5f * qf_v;\n"
        "        if (!isfinite(J)) {\n"
        "            atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        } else {\n"
        "            J_buf[size_t(b_loc) * K + k] = J;\n"
        "            J_loc = J;\n"
        "        }\n"
        "    }\n"
        "    s_jmin[tid] = J_loc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 32u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) s_jmin[tid] = fmin(s_jmin[tid], s_jmin[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) chunk_Jmin[size_t(b_loc) * p.n_chunks + ch] = s_jmin[0];\n"
        "}\n"
        "\n"
        "// Pass 2: Canonical 64-slot binary-tree weighted chunk reduction (bit-exact!)\n"
        "kernel void ctrl_mppi_weight_chunk(\n"
        "    device const float *U_all [[buffer(0)]], device const float *umin_all [[buffer(1)]],\n"
        "    device const float *umax_all [[buffer(2)]], device const float *E_buf [[buffer(3)]],\n"
        "    device const float *J_buf [[buffer(4)]], device const float *chunk_Jmin [[buffer(5)]],\n"
        "    device float *chunk_Z [[buffer(6)]], device float *chunk_num [[buffer(7)]],\n"
        "    device CtrlStatDev *st [[buffer(8)]], constant CtrlMppiP &p [[buffer(9)]],\n"
        "    uint gid_tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b_loc = gid_tg / p.n_chunks;\n"
        "    uint ch = gid_tg - b_loc * p.n_chunks;\n"
        "    uint b = p.b0 + b_loc;\n"
        "    if (b >= p.b1) return;\n"
        "    const uint K = p.K, T = p.T, m = p.m, mm = m * m, tm = T * m;\n"
        "\n"
        "    threadgroup float sE[16 * 16], s_umin[16], s_umax[16];\n"
        "    threadgroup float s_red[64], s_we[16 * 64];\n"
        "\n"
        "    device const float *Ud = U_all + size_t(b) * tm;\n"
        "    device const float *umind = umin_all + size_t(b) * m;\n"
        "    device const float *umaxd = umax_all + size_t(b) * m;\n"
        "    device const float *Ed = E_buf + size_t(b_loc) * mm;\n"
        "    for (uint i = tid; i < mm; i += 64u) sE[i] = Ed[i];\n"
        "    for (uint j = tid; j < m; j += 64u) {\n"
        "        if (p.has_umin != 0u) s_umin[j] = umind[j];\n"
        "        if (p.has_umax != 0u) s_umax[j] = umaxd[j];\n"
        "    }\n"
        "    // Global J_min across all chunks of batch b\n"
        "    float lmin = FLT_MAX;\n"
        "    for (uint c = tid; c < p.n_chunks; c += 64u) {\n"
        "        lmin = fmin(lmin, chunk_Jmin[size_t(b_loc) * p.n_chunks + c]);\n"
        "    }\n"
        "    float slmin = simd_min(lmin);\n"
        "    if (tid == 0u) s_red[0] = slmin;\n"
        "    if (tid == 32u) s_red[1] = slmin;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float J_min = fmin(s_red[0], s_red[1]);\n"
        "\n"
        "    uint k = ch * CTRL_MPPI_CHUNK + tid;\n"
        "    float wk = 0.0f;\n"
        "    if (k < K) {\n"
        "        float dJ = J_buf[size_t(b_loc) * K + k] - J_min;\n"
        "        wk = ctrl_expf(-(dJ / p.lambda));\n"
        "    }\n"
        "    // Bit-exact 64-slot binary tree for Z matching CPU tree_sum_64\n"
        "    if (tid >= 32u) s_red[tid - 32u] = wk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid < 32u) {\n"
        "        float z = wk + s_red[tid];\n"
        "        z += simd_shuffle_down(z, 16u);\n"
        "        z += simd_shuffle_down(z, 8u);\n"
        "        z += simd_shuffle_down(z, 4u);\n"
        "        z += simd_shuffle_down(z, 2u);\n"
        "        z += simd_shuffle_down(z, 1u);\n"
        "        if (tid == 0u) chunk_Z[size_t(b_loc) * p.n_chunks + ch] = z;\n"
        "    }\n"
        "\n"
        "    device float *cn_dst = chunk_num + (size_t(b_loc) * p.n_chunks + ch) * tm;\n"
        "    if (m <= 8u) {\n"
        "        for (uint t = 0u; t < T; t++) {\n"
        "            uint is_key = (p.iter_idx << 16) | t;\n"
        "            float lv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
        "            if (k < K && wk != 0.0f) {\n"
        "                float eps[8];\n"
        "                mppi_sample_eps_dev(b, k, is_key, m, p.seed_lo, p.seed_hi, p.noise_std, sE, eps);\n"
        "                for (uint j = 0u; j < m; j++) {\n"
        "                    float uj = Ud[t * m + j];\n"
        "                    float vj = uj + eps[j];\n"
        "                    if (p.has_umin != 0u && vj < s_umin[j]) vj = s_umin[j];\n"
        "                    if (p.has_umax != 0u && vj > s_umax[j]) vj = s_umax[j];\n"
        "                    lv[j] = wk * (vj - uj);\n"
        "                }\n"
        "            }\n"
        "            if (tid >= 32u) {\n"
        "                for (uint j = 0u; j < m; j++) s_we[j * 32u + (tid - 32u)] = lv[j];\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid < 32u) {\n"
        "                for (uint j = 0u; j < m; j++) {\n"
        "                    float v = lv[j] + s_we[j * 32u + tid];\n"
        "                    v += simd_shuffle_down(v, 16u);\n"
        "                    v += simd_shuffle_down(v, 8u);\n"
        "                    v += simd_shuffle_down(v, 4u);\n"
        "                    v += simd_shuffle_down(v, 2u);\n"
        "                    v += simd_shuffle_down(v, 1u);\n"
        "                    if (tid == 0u) cn_dst[t * m + j] = v;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint t = 0u; t < T; t++) {\n"
        "            uint is_key = (p.iter_idx << 16) | t;\n"
        "            if (k < K && wk != 0.0f) {\n"
        "                float eps[16];\n"
        "                mppi_sample_eps_dev(b, k, is_key, m, p.seed_lo, p.seed_hi, p.noise_std, sE, eps);\n"
        "                for (uint j = 0u; j < m; j++) {\n"
        "                    float uj = Ud[t * m + j];\n"
        "                    float vj = uj + eps[j];\n"
        "                    if (p.has_umin != 0u && vj < s_umin[j]) vj = s_umin[j];\n"
        "                    if (p.has_umax != 0u && vj > s_umax[j]) vj = s_umax[j];\n"
        "                    s_we[j * 64u + tid] = wk * (vj - uj);\n"
        "                }\n"
        "            } else {\n"
        "                for (uint j = 0u; j < m; j++) s_we[j * 64u + tid] = 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint s = 32u; s > 0u; s >>= 1) {\n"
        "                if (tid < s) {\n"
        "                    for (uint j = 0u; j < m; j++) s_we[j * 64u + tid] += s_we[j * 64u + tid + s];\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (tid < m) cn_dst[t * m + tid] = s_we[tid * 64u];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 3: Sequential chunk sum (bit-exact with CPU) + control update\n"
        "kernel void ctrl_mppi_update(\n"
        "    device float *U_all [[buffer(0)]], device const float *umin_all [[buffer(1)]],\n"
        "    device const float *umax_all [[buffer(2)]],\n"
        "    device const float *chunk_Z [[buffer(3)]], device const float *chunk_num [[buffer(4)]],\n"
        "    device CtrlStatDev *st [[buffer(5)]], constant CtrlMppiP &p [[buffer(6)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b0 + bid;\n"
        "    if (b >= p.b1) return;\n"
        "    const uint T = p.T, m = p.m, tm = T * m;\n"
        "    threadgroup float sZ;\n"
        "    if (tid == 0u) {\n"
        "        float Z = 0.0f;\n"
        "        for (uint c = 0u; c < p.n_chunks; c++) Z += chunk_Z[size_t(bid) * p.n_chunks + c];\n"
        "        sZ = Z;\n"
        "        if (!(Z > 0.0f) || !isfinite(Z)) {\n"
        "            atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float Z = sZ;\n"
        "    if (!(Z > 0.0f) || !isfinite(Z)) return;\n"
        "\n"
        "    device float *Ud = U_all + size_t(b) * tm;\n"
        "    device const float *umind = umin_all + size_t(b) * m;\n"
        "    device const float *umaxd = umax_all + size_t(b) * m;\n"
        "    for (uint idx = tid; idx < tm; idx += 64u) {\n"
        "        float num = 0.0f;\n"
        "        for (uint c = 0u; c < p.n_chunks; c++) {\n"
        "            num += chunk_num[(size_t(bid) * p.n_chunks + c) * tm + idx];\n"
        "        }\n"
        "        uint j = idx % m;\n"
        "        float u = Ud[idx] + (num / Z);\n"
        "        if (p.has_umin != 0u && u < umind[j]) u = umind[j];\n"
        "        if (p.has_umax != 0u && u > umaxd[j]) u = umaxd[j];\n"
        "        if (!isfinite(u)) {\n"
        "            atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "        }\n"
        "        Ud[idx] = u;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pass 4: Optional deterministic trajectory X_out and cost_out evaluation\n"
        "kernel void ctrl_mppi_finalize(\n"
        "    device const float *A_all [[buffer(0)]], device const float *B_all [[buffer(1)]],\n"
        "    device const float *c_all [[buffer(2)]], device const float *Qs_buf [[buffer(3)]],\n"
        "    device const float *Rs_buf [[buffer(4)]], device const float *Qfs_buf [[buffer(5)]],\n"
        "    device const float *x0_all [[buffer(6)]], device const float *xref_all [[buffer(7)]],\n"
        "    device const float *U_all [[buffer(8)]], device const float *obs_all [[buffer(9)]],\n"
        "    device float *X_all [[buffer(10)]], device float *cost_all [[buffer(11)]],\n"
        "    device CtrlStatDev *st [[buffer(12)]], constant CtrlMppiP &p [[buffer(13)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b0 + bid;\n"
        "    if (b >= p.b1) return;\n"
        "    if (tid > 0u) return;\n"
        "    const uint T = p.T, n = p.n, m = p.m;\n"
        "    const uint nn = n * n, nm = n * m, mm = m * m, tn = T * n, tm = T * m;\n"
        "    const uint xsz = (T + 1u) * n;\n"
        "    device const float *Ad = A_all + size_t(b) * nn;\n"
        "    device const float *Bd = B_all + size_t(b) * nm;\n"
        "    device const float *cd = c_all + size_t(b) * tn;\n"
        "    device const float *Qd = Qs_buf + size_t(bid) * nn;\n"
        "    device const float *Qfd = Qfs_buf + size_t(bid) * nn;\n"
        "    device const float *Rd = Rs_buf + size_t(bid) * mm;\n"
        "    device const float *x0d = x0_all + size_t(b) * n;\n"
        "    device const float *xrefd = xref_all + size_t(b) * xsz;\n"
        "    device const float *Ud = U_all + size_t(b) * tm;\n"
        "    device const float *obsd = obs_all + size_t(b) * p.n_obs * 4u;\n"
        "    device float *Xd = X_all + size_t(b) * xsz;\n"
        "\n"
        "    threadgroup float s_obs[32 * 4];\n"
        "    for (uint i = 0u; i < p.n_obs * 4u; i++) s_obs[i] = obsd[i];\n"
        "    float x[32], xn[32], dx[32];\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        x[i] = x0d[i];\n"
        "        if (p.has_Xout != 0u) Xd[i] = x[i];\n"
        "    }\n"
        "    float tot = 0.0f;\n"
        "    for (uint t = 0u; t < T; t++) {\n"
        "        if (p.has_cost != 0u) {\n"
        "            for (uint i = 0u; i < n; i++) dx[i] = p.has_xref != 0u ? (x[i] - xrefd[t * n + i]) : x[i];\n"
        "            float qx = 0.0f;\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float s = 0.0f;\n"
        "                for (uint l = 0u; l < n; l++) s = fma(Qd[i * n + l], dx[l], s);\n"
        "                qx = fma(dx[i], s, qx);\n"
        "            }\n"
        "            float qu = 0.0f;\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float s = 0.0f;\n"
        "                for (uint j = 0u; j < m; j++) s = fma(Rd[i * m + j], Ud[t * m + j], s);\n"
        "                qu = fma(Ud[t * m + i], s, qu);\n"
        "            }\n"
        "            tot += 0.5f * qx + 0.5f * qu;\n"
        "        }\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            float s = p.has_c != 0u ? cd[t * n + i] : 0.0f;\n"
        "            for (uint l = 0u; l < n; l++) s = fma(Ad[i * n + l], x[l], s);\n"
        "            for (uint j = 0u; j < m; j++) s = fma(Bd[i * m + j], Ud[t * m + j], s);\n"
        "            if (!isfinite(s)) {\n"
        "                atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "                return;\n"
        "            }\n"
        "            xn[i] = s;\n"
        "        }\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            x[i] = xn[i];\n"
        "            if (p.has_Xout != 0u) Xd[(t + 1u) * n + i] = x[i];\n"
        "        }\n"
        "        if (p.has_cost != 0u && p.n_obs > 0u) tot += mppi_obs_cost_dev(x, n, s_obs, p.n_obs);\n"
        "    }\n"
        "    if (p.has_cost != 0u) {\n"
        "        for (uint i = 0u; i < n; i++) dx[i] = p.has_xref != 0u ? (x[i] - xrefd[T * n + i]) : x[i];\n"
        "        float qfv = 0.0f;\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            float s = 0.0f;\n"
        "            for (uint l = 0u; l < n; l++) s = fma(Qfd[i * n + l], dx[l], s);\n"
        "            qfv = fma(dx[i], s, qfv);\n"
        "        }\n"
        "        tot += 0.5f * qfv;\n"
        "        if (!isfinite(tot)) {\n"
        "            atomic_fetch_or_explicit(&st->status_flags, CTRL_ST_NONFINITE, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        cost_all[b] = tot;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ctrl_mppi_summary(\n"
        "    device const float *U [[buffer(0)]], device CtrlStatDev *st [[buffer(1)]],\n"
        "    device uint *sum_u [[buffer(2)]], constant CtrlMppiP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float stot[256], spk[256];\n"
        "    threadgroup CtrlSsq ssq_t[256];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lt = 0.0f, lp = 0.0f;\n"
        "    CtrlSsq lq = {0.0f, 0.0f};\n"
        "    const uint tm = p.T * p.m, nb = p.b1 - p.b0;\n"
        "    if (fl == 0u) {\n"
        "        size_t total_el = size_t(nb) * tm;\n"
        "        device const float *base = U + size_t(p.b0) * tm;\n"
        "        for (size_t i = tid; i < total_el; i += 256u) {\n"
        "            float v = base[i];\n"
        "            lt += v; lp = fmax(lp, fabs(v)); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    stot[tid] = lt; spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) {\n"
        "            stot[tid] += stot[tid + s];\n"
        "            spk[tid] = fmax(spk[tid], spk[tid + s]);\n"
        "            ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        atomic_fetch_max_explicit(&st->max_iters, p.n_iters, memory_order_relaxed);\n"
        "        write_summary(st, sum_u, p.has_sum, stot[0], spk[0], spk[0], ssq_t[0],\n"
        "                      nb, p.K, 0u, 0u);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Pipeline Cache, Per-Slot MTLSharedEvent Scratch Pool & Adaptive HETERO
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_RICCATI_16,
    K_RICCATI_24,
    K_RICCATI_32,
    K_RICCATI_SUMMARY,
    K_LYAP_DISC_16,
    K_LYAP_DISC_24,
    K_LYAP_DISC_32,
    K_LYAP_16,
    K_LYAP_24,
    K_LYAP_32,
    K_LYAP_SUMMARY,
    K_MPC_12,
    K_MPC_SRAM,
    K_MPC_GENERAL,
    K_MPC_SUMMARY,
    K_BALRED_16,
    K_BALRED_24,
    K_BALRED_32,
    K_BALRED_SUMMARY,
    K_ZONO_SRAM_FAST,
    K_ZONO_SRAM,
    K_ZONO_GENERAL,
    K_ZONO_SUMMARY,
    K_MPPI_PREP,
    K_MPPI_ROLLOUT_16,
    K_MPPI_ROLLOUT,
    K_MPPI_WEIGHT,
    K_MPPI_UPDATE,
    K_MPPI_FINALIZE,
    K_MPPI_SUMMARY,
    K_COUNT
};

static const char *const k_ctrl_names[K_COUNT] = {
    "ctrl_zero_u32",       "ctrl_riccati_16",     "ctrl_riccati_24",
    "ctrl_riccati_32",     "ctrl_riccati_summary","ctrl_lyap_disc_16",
    "ctrl_lyap_disc_24",   "ctrl_lyap_disc_32",   "ctrl_lyap_16",
    "ctrl_lyap_24",        "ctrl_lyap_32",        "ctrl_lyap_summary",
    "ctrl_mpc_12",         "ctrl_mpc_sram",       "ctrl_mpc_general",
    "ctrl_mpc_summary",
    "ctrl_balred_16",      "ctrl_balred_24",      "ctrl_balred_32",
    "ctrl_balred_summary", "ctrl_zono_sram_fast", "ctrl_zono_sram",
    "ctrl_zono_general",   "ctrl_zono_summary",   "ctrl_mppi_prep",
    "ctrl_mppi_rollout_16","ctrl_mppi_rollout",   "ctrl_mppi_weight_chunk",
    "ctrl_mppi_update",    "ctrl_mppi_finalize",  "ctrl_mppi_summary",
};

typedef struct ctrl_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct ctrl_gpu_cache *next;
} ctrl_gpu_cache;

static pthread_mutex_t g_ctrl_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static ctrl_gpu_cache *g_ctrl_cache_head = NULL;

static void clear_ctrl_cache(ctrl_gpu_cache *n)
{
    if (n == NULL) return;
    for (int i = 0; i < K_COUNT; i++) n->pso[i] = nil;
    n->lib = nil;
    n->dev = nil;
}

static ctrl_gpu_cache *get_ctrl_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msz)
{
    pthread_mutex_lock(&g_ctrl_cache_lock);
    for (ctrl_gpu_cache *p = g_ctrl_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_ctrl_cache_lock);
            return p;
        }
    }
    NSString *src = [[[ctrl_metal_source_part1()
        stringByAppendingString:ctrl_metal_source_part2()]
        stringByAppendingString:ctrl_metal_source_part3()]
        stringByAppendingString:ctrl_metal_source_part4()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile ctrl Metal library");
        pthread_mutex_unlock(&g_ctrl_cache_lock);
        return NULL;
    }
    ctrl_gpu_cache *node = (ctrl_gpu_cache *)calloc(1u, sizeof(ctrl_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating ctrl GPU cache");
        pthread_mutex_unlock(&g_ctrl_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_ctrl_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing ctrl Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build ctrl compute pipeline");
            ok = 0;
            break;
        }
    }
    if (!ok) {
        clear_ctrl_cache(node);
        free(node);
        pthread_mutex_unlock(&g_ctrl_cache_lock);
        return NULL;
    }
    node->next = g_ctrl_cache_head;
    g_ctrl_cache_head = node;
    pthread_mutex_unlock(&g_ctrl_cache_lock);
    return node;
}

static inline int pso_fits(const ctrl_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const ctrl_gpu_cache *c, int k, uint32_t tg)
{
    return pso_fits(c, k, tg) && c->pso[k].threadExecutionWidth == 32u;
}

enum {
    SC_0 = 0, SC_1, SC_2, SC_3, SC_4, SC_5, SC_6, SC_7, SC_DUMMY,
    SC_PRIV_COUNT
};
enum { SH_STAT = 0, SH_COUNT };

typedef struct ctrl_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} ctrl_need;

@interface BmCtrlScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmCtrlScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmCtrlScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmCtrlScratch *> *_free;
}
- (BmCtrlScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmCtrlScratch *)sc;
@end

@implementation BmCtrlScratchPool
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
- (BmCtrlScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmCtrlScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmCtrlScratch *cand = _free[i];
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
    BmCtrlScratch *sc = [[BmCtrlScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmCtrlScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < CTRL_POOL_KEEP) {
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

static int sc_prepare(BmCtrlScratch *sc, id<MTLDevice> dev,
                      const ctrl_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > CTRL_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > CTRL_SCRATCH_MAX_TOTAL - total) return 0;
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
    HOP_RICCATI = 0,
    HOP_LYAP = 1,
    HOP_MPC = 2,
    HOP_BALRED = 3,
    HOP_ZONO = 4,
    HOP_MPPI = 5,
    HOP_COUNT = 6
};
#define CTRL_HETERO_SLOTS 8u

typedef struct ctrl_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} ctrl_hetero_track;

struct bm_gpu_ctrl {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    ctrl_gpu_cache *cache;
    BmCtrlScratchPool *pool;
    bm_ctrl_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    ctrl_hetero_track tracks[HOP_COUNT][CTRL_HETERO_SLOTS];
    uint32_t next_evict[HOP_COUNT];
};

static pthread_mutex_t g_ctrl_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static ctrl_gpu_cache *lazy_cache_build(bm_gpu_ctrl *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    ctrl_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_ctrl_build_lock);
    if (c->cache == NULL) {
        ctrl_gpu_cache *built = get_ctrl_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    ctrl_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_ctrl_build_lock);
    return out;
}

static ctrl_gpu_cache *lazy_cache_get(const bm_gpu_ctrl *ctx_in)
{
    return lazy_cache_build((bm_gpu_ctrl *)ctx_in, NULL, 0u);
}

static inline uint64_t ctrl_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static ctrl_hetero_track *hetero_find_locked(bm_gpu_ctrl *ctx, uint32_t op,
                                             uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < CTRL_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % CTRL_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    ctrl_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_ctrl *ctx, uint32_t op, uint64_t key,
                                 double init_frac, int *is_probe_out,
                                 int *has_override_out)
{
    *is_probe_out = 0;
    *has_override_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        *has_override_out = 1;
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    ctrl_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    uint32_t c = tr->calls++;
    double f = tr->frac;
    if (c == 0u) {
        *is_probe_out = 0;
        f = init_frac;
    } else if (c == 1u) {
        *is_probe_out = 1;
        f = init_frac;
    } else if (c == 2u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if (c == 3u) {
        if (tr->frac >= 0.65) {
            *is_probe_out = 2;
            f = 1.0;
        } else if (tr->frac <= 0.25) {
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == CTRL_HETERO_CAL_CALLS) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if ((c & (CTRL_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (f <= 0.0) f = CTRL_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = 0.85;
    } else if ((c & (CTRL_HETERO_WINDOW - 1u)) == CTRL_HETERO_ALONE_TICK) {
        if (f >= 0.65) {
            *is_probe_out = 2;
            f = 1.0;
        } else if (f > 0.0 && f <= 0.25) {
            *is_probe_out = 2;
            f = 0.0;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_ctrl *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    ctrl_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
                               : (1.0 - CTRL_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     CTRL_HETERO_RATE_ALPHA * r;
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
                               : (1.0 - CTRL_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     CTRL_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    double oh = (double)CTRL_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * CTRL_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * CTRL_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - CTRL_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           CTRL_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * CTRL_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * CTRL_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - CTRL_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           CTRL_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < CTRL_HETERO_MIN_FRAC) nf = 0.0;
        else if (nf > CTRL_HETERO_MAX_FRAC) nf = 1.0;
        if (tr->calls > 3u) {
            if (tr->gpu_alone_ns > 0.0 && wall_ns > tr->gpu_alone_ns * 1.03) {
                nf = 1.0;
            } else if (tr->cpu_alone_ns > 0.0 && wall_ns > tr->cpu_alone_ns * 1.03) {
                nf = 0.0;
            }
        }
        if (fabs(nf - tr->frac) >= CTRL_HETERO_HYSTERESIS || tr->frac <= 0.0 ||
            tr->frac >= 1.0) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

bm_status bm_gpu_ctrl_create(void *device, void *queue, bm_ctrl_mode mode,
                             bm_gpu_ctrl **out, char *message,
                             size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_ctrl_mode");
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
        BmCtrlScratchPool *pool = [[BmCtrlScratchPool alloc] init];
        if (pool == nil) {
            set_msg(message, message_size, "failed to create scratch pool");
            return BM_ERR_MEMORY;
        }
        bm_gpu_ctrl *ctx = (bm_gpu_ctrl *)calloc(1u, sizeof(bm_gpu_ctrl));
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
    if (mode != BM_CTRL_CPU && mode != BM_CTRL_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_ctrl_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_ctrl_free(bm_gpu_ctrl *ctx)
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

bm_status bm_gpu_ctrl_set_split(bm_gpu_ctrl *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static inline int any_private_bufs(const bm_ctrl_buf *bufs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (bufs[i].buf != NULL &&
            is_private_buf((__bridge id<MTLBuffer>)bufs[i].buf)) {
            return 1;
        }
    }
    return 0;
}

static inline void *shared_ptr(bm_ctrl_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint8_t *)mb.contents + b.off;
}

static bm_status wait_cb_sc(id<MTLCommandBuffer> cb, BmCtrlScratch *sc,
                            int want_gpu_ts, double *gpu_ns_out)
{
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sc.doneSig) {
        if (bm_cpu_now_ns() - t0 > CTRL_GPU_SPIN_TIMEOUT_NS) {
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
                         const ctrl_gpu_cache *c, id<MTLBuffer> buf,
                         size_t off, uint32_t n)
{
    if (n == 0u) return;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n length:sizeof(n) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, CTRL_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CTRL_TG, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Composable Single-CB _encode Implementations (Ops 1-6)
// Pre-encoder atomicity: validate ALL args, bounds, overlaps, PSO limits,
// and pre-allocate ALL scratch BEFORE calling [cb computeCommandEncoder].
// ---------------------------------------------------------------------------

// 1. Riccati _encode
static bm_status encode_riccati_internal(
    bm_gpu_ctrl *ctx, id<MTLCommandBuffer> cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf P_out, bm_ctrl_buf K_out,
    bm_ctrl_buf rho_out, bm_ctrl_buf stable_out, bm_ctrl_buf summary,
    const bm_ctrl_riccati_params *params, uint32_t b0, uint32_t b1,
    int want_summary, BmCtrlScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ctrl_riccati_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> a_b = (__bridge id<MTLBuffer>)A.buf;
    id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)B_mat.buf;
    id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)Q.buf;
    id<MTLBuffer> r_b = (__bridge id<MTLBuffer>)R.buf;
    id<MTLBuffer> p_b = (__bridge id<MTLBuffer>)P_out.buf;
    id<MTLBuffer> k_b = (__bridge id<MTLBuffer>)K_out.buf;
    id<MTLBuffer> rh_b = (__bridge id<MTLBuffer>)rho_out.buf;
    id<MTLBuffer> st_b = (__bridge id<MTLBuffer>)stable_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t B = params->batch, n = params->n, m = params->m;
    const size_t nn_b = B * n * n * 4u, nm_b = B * n * m * 4u, mm_b = B * m * m * 4u;
    if (!check_range(ctx->dev, a_b, A.off, nn_b) || !check_range(ctx->dev, b_b, B_mat.off, nm_b) ||
        !check_range(ctx->dev, q_b, Q.off, nn_b) || !check_range(ctx->dev, r_b, R.off, mm_b) ||
        !check_range(ctx->dev, p_b, P_out.off, nn_b)) {
        return BM_ERR_ARG;
    }
    if (k_b != nil && !check_range(ctx->dev, k_b, K_out.off, nm_b)) return BM_ERR_ARG;
    if (rh_b != nil && !check_range(ctx->dev, rh_b, rho_out.off, B * 4u)) return BM_ERR_ARG;
    if (st_b != nil && !check_range(ctx->dev, st_b, stable_out.off, B * 4u)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, CTRL_SUM_BYTES)) return BM_ERR_ARG;

    ctrl_mtl_range outs[5] = {
        {p_b, P_out.off, nn_b},
        {k_b, K_out.off, k_b != nil ? nm_b : 0u},
        {rh_b, rho_out.off, rh_b != nil ? B * 4u : 0u},
        {st_b, stable_out.off, st_b != nil ? B * 4u : 0u},
        {sm_b, summary.off, sm_b != nil ? CTRL_SUM_BYTES : 0u},
    };
    ctrl_mtl_range ins[4] = {
        {a_b, A.off, nn_b}, {b_b, B_mat.off, nm_b},
        {q_b, Q.off, nn_b}, {r_b, R.off, mm_b},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;

    const int k_id = (params->n <= 16u && params->m <= 16u)
                         ? K_RICCATI_16
                         : (params->n <= 24u && params->m <= 24u)
                               ? K_RICCATI_24
                               : K_RICCATI_32;
    const uint32_t tg = (k_id == K_RICCATI_32) ? 128u : 32u;
    const ctrl_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, CTRL_TG) || !pso_fits_sg32(c, k_id, tg) ||
        !pso_fits(c, K_RICCATI_SUMMARY, CTRL_TG)) {
        return BM_ERR_METAL;
    }

    ctrl_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(CtrlStatHost);
    need.priv[SC_DUMMY] = 64u;
    BmCtrlScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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

    CtrlRiccatiP rp = {
        params->batch, b0, b1, params->n, params->m,
        (uint32_t)params->kind,
        params->max_iters == 0u ? 32u : params->max_iters,
        k_b != nil ? 1u : 0u,
        rh_b != nil ? 1u : 0u,
        st_b != nil ? 1u : 0u,
        sm_b != nil ? 1u : 0u,
        0u,
        params->tol == 0.0f ? 1.0e-6f : params->tol,
        params->cayley_gamma,
        0u, 0u,
    };

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(CtrlStatHost) / 4u));
    if (b1 > b0) {
        [enc setComputePipelineState:c->pso[k_id]];
        [enc setBuffer:a_b offset:A.off atIndex:0];
        [enc setBuffer:b_b offset:B_mat.off atIndex:1];
        [enc setBuffer:q_b offset:Q.off atIndex:2];
        [enc setBuffer:r_b offset:R.off atIndex:3];
        [enc setBuffer:p_b offset:P_out.off atIndex:4];
        [enc setBuffer:(k_b != nil ? k_b : sc->_priv[SC_DUMMY])
                offset:(k_b != nil ? K_out.off : 0u) atIndex:5];
        [enc setBuffer:(rh_b != nil ? rh_b : sc->_priv[SC_DUMMY])
                offset:(rh_b != nil ? rho_out.off : 0u) atIndex:6];
        [enc setBuffer:(st_b != nil ? st_b : sc->_priv[SC_DUMMY])
                offset:(st_b != nil ? stable_out.off : 0u) atIndex:7];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:8];
        [enc setBytes:&rp length:sizeof(rp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(b1 - b0, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }
    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_RICCATI_SUMMARY]];
        [enc setBuffer:p_b offset:P_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u) atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(CTRL_TG, 1u, 1u)];
    }
    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ctrl_riccati_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf P_out, bm_ctrl_buf K_out,
    bm_ctrl_buf rho_out, bm_ctrl_buf stable_out, bm_ctrl_buf summary,
    const bm_ctrl_riccati_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_riccati_internal(ctx, (__bridge id<MTLCommandBuffer>)cb,
                                       A, B_mat, Q, R, P_out, K_out, rho_out,
                                       stable_out, summary, params, 0u,
                                       params->batch, 0, NULL);
    }
}

// 2. Lyapunov / Sylvester _encode
static bm_status encode_lyap_internal(
    bm_gpu_ctrl *ctx, id<MTLCommandBuffer> cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf C_mat, bm_ctrl_buf X_out, bm_ctrl_buf summary,
    const bm_ctrl_lyap_params *params, uint32_t b0, uint32_t b1,
    int want_summary, BmCtrlScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ctrl_lyap_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> a_b = (__bridge id<MTLBuffer>)A.buf;
    id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)B_mat.buf;
    id<MTLBuffer> c_b = (__bridge id<MTLBuffer>)C_mat.buf;
    id<MTLBuffer> x_b = (__bridge id<MTLBuffer>)X_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    if (params->kind == BM_CTRL_SYLVESTER && b_b == nil) return BM_ERR_ARG;
    if (params->kind != BM_CTRL_SYLVESTER && b_b != nil) return BM_ERR_ARG;

    const size_t B = params->batch, n = params->n, m = params->m;
    const size_t nn_b = B * n * n * 4u, mm_b = B * m * m * 4u, nm_b = B * n * m * 4u;
    if (!check_range(ctx->dev, a_b, A.off, nn_b) || !check_range(ctx->dev, c_b, C_mat.off, nm_b) ||
        !check_range(ctx->dev, x_b, X_out.off, nm_b)) {
        return BM_ERR_ARG;
    }
    if (b_b != nil && !check_range(ctx->dev, b_b, B_mat.off, mm_b)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, CTRL_SUM_BYTES)) return BM_ERR_ARG;

    ctrl_mtl_range outs[2] = {
        {x_b, X_out.off, nm_b},
        {sm_b, summary.off, sm_b != nil ? CTRL_SUM_BYTES : 0u},
    };
    ctrl_mtl_range ins[3] = {
        {a_b, A.off, nn_b},
        {b_b, B_mat.off, b_b != nil ? mm_b : 0u},
        {c_b, C_mat.off, nm_b},
    };
    if (check_mtl_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

    const uint32_t max_nm = params->n > params->m ? params->n : params->m;
    const int k_gen = (max_nm <= 16u) ? K_LYAP_16 : (max_nm <= 24u) ? K_LYAP_24 : K_LYAP_32;
    const int k_disc = (max_nm <= 16u) ? K_LYAP_DISC_16 : (max_nm <= 24u) ? K_LYAP_DISC_24 : K_LYAP_DISC_32;
    const uint32_t tg = (max_nm <= 24u) ? 32u : 128u;
    const int use_disc = (params->kind == BM_CTRL_LYAP_DISCRETE);
    const ctrl_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, CTRL_TG) || !pso_fits_sg32(c, k_gen, tg) ||
        (use_disc && !pso_fits_sg32(c, k_disc, tg)) ||
        !pso_fits(c, K_LYAP_SUMMARY, CTRL_TG)) {
        return BM_ERR_METAL;
    }

    ctrl_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(CtrlStatHost);
    need.priv[SC_DUMMY] = 64u;
    BmCtrlScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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

    CtrlLyapP lp = {
        params->batch, b0, b1, params->n, params->m,
        (uint32_t)params->kind,
        params->max_iters == 0u ? 32u : params->max_iters,
        sm_b != nil ? 1u : 0u,
        params->tol == 0.0f ? 1.0e-6f : params->tol,
        params->cayley_gamma,
        0u, 0u,
    };

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(CtrlStatHost) / 4u));
    if (b1 > b0) {
        if (use_disc) {
            [enc setComputePipelineState:c->pso[k_disc]];
            [enc setBuffer:a_b offset:A.off atIndex:0];
            [enc setBuffer:c_b offset:C_mat.off atIndex:1];
            [enc setBuffer:x_b offset:X_out.off atIndex:2];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(b1 - b0, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
            // Conditional Bartels-Stewart fallback pass (early-exits immediately on Schur systems)
            CtrlLyapP lp_fb = lp;
            lp_fb.pad0 = 1u;
            [enc setComputePipelineState:c->pso[k_gen]];
            [enc setBuffer:a_b offset:A.off atIndex:0];
            [enc setBuffer:sc->_priv[SC_DUMMY] offset:0u atIndex:1];
            [enc setBuffer:c_b offset:C_mat.off atIndex:2];
            [enc setBuffer:x_b offset:X_out.off atIndex:3];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
            [enc setBytes:&lp_fb length:sizeof(lp_fb) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(b1 - b0, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->pso[k_gen]];
            [enc setBuffer:a_b offset:A.off atIndex:0];
            [enc setBuffer:(b_b != nil ? b_b : sc->_priv[SC_DUMMY])
                    offset:(b_b != nil ? B_mat.off : 0u) atIndex:1];
            [enc setBuffer:c_b offset:C_mat.off atIndex:2];
            [enc setBuffer:x_b offset:X_out.off atIndex:3];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(b1 - b0, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        }
    }
    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_LYAP_SUMMARY]];
        [enc setBuffer:x_b offset:X_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u) atIndex:2];
        [enc setBytes:&lp length:sizeof(lp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(CTRL_TG, 1u, 1u)];
    }
    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ctrl_lyapunov_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf C_mat, bm_ctrl_buf X_out, bm_ctrl_buf summary,
    const bm_ctrl_lyap_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_lyap_internal(ctx, (__bridge id<MTLCommandBuffer>)cb, A,
                                    B_mat, C_mat, X_out, summary, params, 0u,
                                    params->batch, 0, NULL);
    }
}

// 3. Stage-Wise Riccati-ADMM Linear MPC _encode
static bm_status encode_mpc_internal(
    bm_gpu_ctrl *ctx, id<MTLCommandBuffer> cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf c_drift, bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf Qf,
    bm_ctrl_buf q_lin, bm_ctrl_buf r_lin, bm_ctrl_buf qf_lin, bm_ctrl_buf x0,
    bm_ctrl_buf x_min, bm_ctrl_buf x_max, bm_ctrl_buf u_min, bm_ctrl_buf u_max,
    bm_ctrl_buf X_out, bm_ctrl_buf U_out, bm_ctrl_buf cost_out,
    bm_ctrl_buf iters_out, bm_ctrl_buf summary,
    const bm_ctrl_mpc_params *params, uint32_t b0, uint32_t b1,
    int want_summary, BmCtrlScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ctrl_mpc_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> a_b = (__bridge id<MTLBuffer>)A.buf;
    id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)B_mat.buf;
    id<MTLBuffer> cd_b = (__bridge id<MTLBuffer>)c_drift.buf;
    id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)Q.buf;
    id<MTLBuffer> r_b = (__bridge id<MTLBuffer>)R.buf;
    id<MTLBuffer> qf_b = (__bridge id<MTLBuffer>)Qf.buf;
    id<MTLBuffer> ql_b = (__bridge id<MTLBuffer>)q_lin.buf;
    id<MTLBuffer> rl_b = (__bridge id<MTLBuffer>)r_lin.buf;
    id<MTLBuffer> qfl_b = (__bridge id<MTLBuffer>)qf_lin.buf;
    id<MTLBuffer> x0_b = (__bridge id<MTLBuffer>)x0.buf;
    id<MTLBuffer> xmn_b = (__bridge id<MTLBuffer>)x_min.buf;
    id<MTLBuffer> xmx_b = (__bridge id<MTLBuffer>)x_max.buf;
    id<MTLBuffer> umn_b = (__bridge id<MTLBuffer>)u_min.buf;
    id<MTLBuffer> umx_b = (__bridge id<MTLBuffer>)u_max.buf;
    id<MTLBuffer> xo_b = (__bridge id<MTLBuffer>)X_out.buf;
    id<MTLBuffer> uo_b = (__bridge id<MTLBuffer>)U_out.buf;
    id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)cost_out.buf;
    id<MTLBuffer> io_b = (__bridge id<MTLBuffer>)iters_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t B = params->batch, T = params->horizon, n = params->n, m = params->m;
    const size_t nn_b = B * n * n * 4u, nm_b = B * n * m * 4u, mm_b = B * m * m * 4u;
    const size_t tn_b = B * T * n * 4u, tm_b = B * T * m * 4u;
    const size_t bn_b = B * n * 4u, bm_b = B * m * 4u, xo_len = B * (T + 1u) * n * 4u;

    if (!check_range(ctx->dev, a_b, A.off, nn_b) || !check_range(ctx->dev, b_b, B_mat.off, nm_b) ||
        !check_range(ctx->dev, q_b, Q.off, nn_b) || !check_range(ctx->dev, r_b, R.off, mm_b) ||
        !check_range(ctx->dev, x0_b, x0.off, bn_b) || !check_range(ctx->dev, xo_b, X_out.off, xo_len) ||
        !check_range(ctx->dev, uo_b, U_out.off, tm_b)) {
        return BM_ERR_ARG;
    }
    if (cd_b != nil && !check_range(ctx->dev, cd_b, c_drift.off, tn_b)) return BM_ERR_ARG;
    if (qf_b != nil && !check_range(ctx->dev, qf_b, Qf.off, nn_b)) return BM_ERR_ARG;
    if (ql_b != nil && !check_range(ctx->dev, ql_b, q_lin.off, tn_b)) return BM_ERR_ARG;
    if (rl_b != nil && !check_range(ctx->dev, rl_b, r_lin.off, tm_b)) return BM_ERR_ARG;
    if (qfl_b != nil && !check_range(ctx->dev, qfl_b, qf_lin.off, bn_b)) return BM_ERR_ARG;
    if (xmn_b != nil && !check_range(ctx->dev, xmn_b, x_min.off, bn_b)) return BM_ERR_ARG;
    if (xmx_b != nil && !check_range(ctx->dev, xmx_b, x_max.off, bn_b)) return BM_ERR_ARG;
    if (umn_b != nil && !check_range(ctx->dev, umn_b, u_min.off, bm_b)) return BM_ERR_ARG;
    if (umx_b != nil && !check_range(ctx->dev, umx_b, u_max.off, bm_b)) return BM_ERR_ARG;
    if (co_b != nil && !check_range(ctx->dev, co_b, cost_out.off, B * 4u)) return BM_ERR_ARG;
    if (io_b != nil && !check_range(ctx->dev, io_b, iters_out.off, B * 4u)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, CTRL_SUM_BYTES)) return BM_ERR_ARG;

    ctrl_mtl_range outs[5] = {
        {xo_b, X_out.off, xo_len},
        {uo_b, U_out.off, tm_b},
        {co_b, cost_out.off, co_b != nil ? B * 4u : 0u},
        {io_b, iters_out.off, io_b != nil ? B * 4u : 0u},
        {sm_b, summary.off, sm_b != nil ? CTRL_SUM_BYTES : 0u},
    };
    ctrl_mtl_range ins[14] = {
        {a_b, A.off, nn_b}, {b_b, B_mat.off, nm_b},
        {cd_b, c_drift.off, cd_b != nil ? tn_b : 0u},
        {q_b, Q.off, nn_b}, {r_b, R.off, mm_b},
        {qf_b, Qf.off, qf_b != nil ? nn_b : 0u},
        {ql_b, q_lin.off, ql_b != nil ? tn_b : 0u},
        {rl_b, r_lin.off, rl_b != nil ? tm_b : 0u},
        {qfl_b, qf_lin.off, qfl_b != nil ? bn_b : 0u},
        {x0_b, x0.off, bn_b},
        {xmn_b, x_min.off, xmn_b != nil ? bn_b : 0u},
        {xmx_b, x_max.off, xmx_b != nil ? bn_b : 0u},
        {umn_b, u_min.off, umn_b != nil ? bm_b : 0u},
        {umx_b, u_max.off, umx_b != nil ? bm_b : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 14u)) return BM_ERR_ARG;

    const size_t per_b_floats = T * (n * m + m * m + n + 4u * m) + 3u * (T + 1u) * n;
    const int k_id = (params->n <= 12u && params->m <= 4u)
                         ? K_MPC_12
                         : (params->n <= 16u && params->m <= 8u)
                               ? K_MPC_SRAM
                               : K_MPC_GENERAL;
    const uint32_t tg = (k_id == K_MPC_GENERAL) ? 64u : 32u;
    const ctrl_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, CTRL_TG) ||
        !(tg == 32u ? pso_fits_sg32(c, k_id, tg) : pso_fits(c, k_id, tg)) ||
        !pso_fits(c, K_MPC_SUMMARY, CTRL_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t nb = b1 - b0;
    ctrl_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(CtrlStatHost);
    need.priv[SC_DUMMY] = 64u;
    if (nb > 0u) {
        if (per_b_floats > (size_t)UINT32_MAX / 4u / (size_t)nb) return BM_ERR_METAL;
        need.priv[SC_0] = (size_t)nb * per_b_floats * 4u;
    }
    BmCtrlScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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

    CtrlMpcP mp = {
        params->batch, b0, b1, params->horizon, params->n, params->m,
        params->max_iters == 0u ? 100u : params->max_iters,
        cd_b != nil ? 1u : 0u, qf_b != nil ? 1u : 0u,
        ql_b != nil ? 1u : 0u, rl_b != nil ? 1u : 0u, qfl_b != nil ? 1u : 0u,
        xmn_b != nil ? 1u : 0u, xmx_b != nil ? 1u : 0u,
        umn_b != nil ? 1u : 0u, umx_b != nil ? 1u : 0u,
        co_b != nil ? 1u : 0u, io_b != nil ? 1u : 0u,
        sm_b != nil ? 1u : 0u, 0u,
        params->rho,
        params->alpha == 0.0f ? 1.6f : params->alpha,
        params->eps_abs == 0.0f ? 1.0e-5f : params->eps_abs,
        params->eps_rel == 0.0f ? 1.0e-5f : params->eps_rel,
    };

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(CtrlStatHost) / 4u));
    if (nb > 0u) {
        [enc setComputePipelineState:c->pso[k_id]];
        [enc setBuffer:a_b offset:A.off atIndex:0];
        [enc setBuffer:b_b offset:B_mat.off atIndex:1];
        [enc setBuffer:(cd_b != nil ? cd_b : sc->_priv[SC_DUMMY]) offset:(cd_b != nil ? c_drift.off : 0u) atIndex:2];
        [enc setBuffer:q_b offset:Q.off atIndex:3];
        [enc setBuffer:r_b offset:R.off atIndex:4];
        [enc setBuffer:(qf_b != nil ? qf_b : sc->_priv[SC_DUMMY]) offset:(qf_b != nil ? Qf.off : 0u) atIndex:5];
        [enc setBuffer:(ql_b != nil ? ql_b : sc->_priv[SC_DUMMY]) offset:(ql_b != nil ? q_lin.off : 0u) atIndex:6];
        [enc setBuffer:(rl_b != nil ? rl_b : sc->_priv[SC_DUMMY]) offset:(rl_b != nil ? r_lin.off : 0u) atIndex:7];
        [enc setBuffer:(qfl_b != nil ? qfl_b : sc->_priv[SC_DUMMY]) offset:(qfl_b != nil ? qf_lin.off : 0u) atIndex:8];
        [enc setBuffer:x0_b offset:x0.off atIndex:9];
        [enc setBuffer:(xmn_b != nil ? xmn_b : sc->_priv[SC_DUMMY]) offset:(xmn_b != nil ? x_min.off : 0u) atIndex:10];
        [enc setBuffer:(xmx_b != nil ? xmx_b : sc->_priv[SC_DUMMY]) offset:(xmx_b != nil ? x_max.off : 0u) atIndex:11];
        [enc setBuffer:(umn_b != nil ? umn_b : sc->_priv[SC_DUMMY]) offset:(umn_b != nil ? u_min.off : 0u) atIndex:12];
        [enc setBuffer:(umx_b != nil ? umx_b : sc->_priv[SC_DUMMY]) offset:(umx_b != nil ? u_max.off : 0u) atIndex:13];
        [enc setBuffer:xo_b offset:X_out.off atIndex:14];
        [enc setBuffer:uo_b offset:U_out.off atIndex:15];
        [enc setBuffer:(co_b != nil ? co_b : sc->_priv[SC_DUMMY]) offset:(co_b != nil ? cost_out.off : 0u) atIndex:16];
        [enc setBuffer:(io_b != nil ? io_b : sc->_priv[SC_DUMMY]) offset:(io_b != nil ? iters_out.off : 0u) atIndex:17];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:18];
        [enc setBytes:&mp length:sizeof(mp) atIndex:19];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:20];
        [enc dispatchThreadgroups:MTLSizeMake(nb, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }
    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_MPC_SUMMARY]];
        [enc setBuffer:uo_b offset:U_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u) atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(CTRL_TG, 1u, 1u)];
    }
    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ctrl_mpc_solve_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf c_drift, bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf Qf,
    bm_ctrl_buf q_lin, bm_ctrl_buf r_lin, bm_ctrl_buf qf_lin, bm_ctrl_buf x0,
    bm_ctrl_buf x_min, bm_ctrl_buf x_max, bm_ctrl_buf u_min, bm_ctrl_buf u_max,
    bm_ctrl_buf X_out, bm_ctrl_buf U_out, bm_ctrl_buf cost_out,
    bm_ctrl_buf iters_out, bm_ctrl_buf summary,
    const bm_ctrl_mpc_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_mpc_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, A, B_mat, c_drift, Q, R, Qf,
            q_lin, r_lin, qf_lin, x0, x_min, x_max, u_min, u_max, X_out, U_out,
            cost_out, iters_out, summary, params, 0u, params->batch, 0, NULL);
    }
}

// 4. Balanced Truncation Model Order Reduction _encode
static bm_status encode_balred_internal(
    bm_gpu_ctrl *ctx, id<MTLCommandBuffer> cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf C_mat, bm_ctrl_buf Ar_out, bm_ctrl_buf Br_out,
    bm_ctrl_buf Cr_out, bm_ctrl_buf hsv_out, bm_ctrl_buf summary,
    const bm_ctrl_balred_params *params, uint32_t b0, uint32_t b1,
    int want_summary, BmCtrlScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ctrl_balred_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> a_b = (__bridge id<MTLBuffer>)A.buf;
    id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)B_mat.buf;
    id<MTLBuffer> c_b = (__bridge id<MTLBuffer>)C_mat.buf;
    id<MTLBuffer> ar_b = (__bridge id<MTLBuffer>)Ar_out.buf;
    id<MTLBuffer> br_b = (__bridge id<MTLBuffer>)Br_out.buf;
    id<MTLBuffer> cr_b = (__bridge id<MTLBuffer>)Cr_out.buf;
    id<MTLBuffer> hs_b = (__bridge id<MTLBuffer>)hsv_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t B = params->batch, n = params->n, p = params->p, q = params->q, r = params->r;
    if (!check_range(ctx->dev, a_b, A.off, B * n * n * 4u) ||
        !check_range(ctx->dev, b_b, B_mat.off, B * n * p * 4u) ||
        !check_range(ctx->dev, c_b, C_mat.off, B * q * n * 4u) ||
        !check_range(ctx->dev, ar_b, Ar_out.off, B * r * r * 4u) ||
        !check_range(ctx->dev, br_b, Br_out.off, B * r * p * 4u) ||
        !check_range(ctx->dev, cr_b, Cr_out.off, B * q * r * 4u)) {
        return BM_ERR_ARG;
    }
    if (hs_b != nil && !check_range(ctx->dev, hs_b, hsv_out.off, B * n * 4u)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, CTRL_SUM_BYTES)) return BM_ERR_ARG;

    ctrl_mtl_range outs[5] = {
        {ar_b, Ar_out.off, B * r * r * 4u},
        {br_b, Br_out.off, B * r * p * 4u},
        {cr_b, Cr_out.off, B * q * r * 4u},
        {hs_b, hsv_out.off, hs_b != nil ? B * n * 4u : 0u},
        {sm_b, summary.off, sm_b != nil ? CTRL_SUM_BYTES : 0u},
    };
    ctrl_mtl_range ins[3] = {
        {a_b, A.off, B * n * n * 4u},
        {b_b, B_mat.off, B * n * p * 4u},
        {c_b, C_mat.off, B * q * n * 4u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    const uint32_t max_d = params->n > params->p
                               ? (params->n > params->q ? params->n : params->q)
                               : (params->p > params->q ? params->p : params->q);
    const int k_id = (max_d <= 16u) ? K_BALRED_16 : (max_d <= 24u) ? K_BALRED_24 : K_BALRED_32;
    const uint32_t tg = (max_d <= 24u) ? 32u : 128u;
    const ctrl_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, CTRL_TG) || !pso_fits_sg32(c, k_id, tg) ||
        !pso_fits(c, K_BALRED_SUMMARY, CTRL_TG)) {
        return BM_ERR_METAL;
    }

    ctrl_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(CtrlStatHost);
    need.priv[SC_DUMMY] = 64u;
    BmCtrlScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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

    CtrlBalredP bp = {
        params->batch, b0, b1, params->n, params->p, params->q, params->r,
        (uint32_t)params->kind,
        params->max_iters == 0u ? 32u : params->max_iters,
        hs_b != nil ? 1u : 0u,
        sm_b != nil ? 1u : 0u,
        0u,
        params->tol == 0.0f ? 1.0e-6f : params->tol,
        0u, 0u, 0u,
    };

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(CtrlStatHost) / 4u));
    if (b1 > b0) {
        [enc setComputePipelineState:c->pso[k_id]];
        [enc setBuffer:a_b offset:A.off atIndex:0];
        [enc setBuffer:b_b offset:B_mat.off atIndex:1];
        [enc setBuffer:c_b offset:C_mat.off atIndex:2];
        [enc setBuffer:ar_b offset:Ar_out.off atIndex:3];
        [enc setBuffer:br_b offset:Br_out.off atIndex:4];
        [enc setBuffer:cr_b offset:Cr_out.off atIndex:5];
        [enc setBuffer:(hs_b != nil ? hs_b : sc->_priv[SC_DUMMY])
                offset:(hs_b != nil ? hsv_out.off : 0u) atIndex:6];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
        [enc setBytes:&bp length:sizeof(bp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(b1 - b0, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }
    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_BALRED_SUMMARY]];
        [enc setBuffer:ar_b offset:Ar_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u) atIndex:2];
        [enc setBytes:&bp length:sizeof(bp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(CTRL_TG, 1u, 1u)];
    }
    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ctrl_balred_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf C_mat, bm_ctrl_buf Ar_out, bm_ctrl_buf Br_out,
    bm_ctrl_buf Cr_out, bm_ctrl_buf hsv_out, bm_ctrl_buf summary,
    const bm_ctrl_balred_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_balred_internal(ctx, (__bridge id<MTLCommandBuffer>)cb, A,
                                      B_mat, C_mat, Ar_out, Br_out, Cr_out,
                                      hsv_out, summary, params, 0u,
                                      params->batch, 0, NULL);
    }
}

// 5. Zonotope Reachability _encode
static bm_status encode_zono_internal(
    bm_gpu_ctrl *ctx, id<MTLCommandBuffer> cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf c0, bm_ctrl_buf G0, bm_ctrl_buf cu, bm_ctrl_buf Gu,
    bm_ctrl_buf cw, bm_ctrl_buf Gw, bm_ctrl_buf H_mat, bm_ctrl_buf h_vec,
    bm_ctrl_buf c_out, bm_ctrl_buf G_out, bm_ctrl_buf margin_out,
    bm_ctrl_buf safe_out, bm_ctrl_buf summary,
    const bm_ctrl_zonotope_params *params, uint32_t b0, uint32_t b1,
    int want_summary, BmCtrlScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ctrl_zonotope_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> a_b = (__bridge id<MTLBuffer>)A.buf;
    id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)B_mat.buf;
    id<MTLBuffer> c0_b = (__bridge id<MTLBuffer>)c0.buf;
    id<MTLBuffer> g0_b = (__bridge id<MTLBuffer>)G0.buf;
    id<MTLBuffer> cu_b = (__bridge id<MTLBuffer>)cu.buf;
    id<MTLBuffer> gu_b = (__bridge id<MTLBuffer>)Gu.buf;
    id<MTLBuffer> cw_b = (__bridge id<MTLBuffer>)cw.buf;
    id<MTLBuffer> gw_b = (__bridge id<MTLBuffer>)Gw.buf;
    id<MTLBuffer> hm_b = (__bridge id<MTLBuffer>)H_mat.buf;
    id<MTLBuffer> hv_b = (__bridge id<MTLBuffer>)h_vec.buf;
    id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)c_out.buf;
    id<MTLBuffer> go_b = (__bridge id<MTLBuffer>)G_out.buf;
    id<MTLBuffer> mg_b = (__bridge id<MTLBuffer>)margin_out.buf;
    id<MTLBuffer> sf_b = (__bridge id<MTLBuffer>)safe_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    if (params->m > 0u && b_b == nil) return BM_ERR_ARG;
    if (params->m == 0u && (b_b != nil || cu_b != nil || gu_b != nil)) return BM_ERR_ARG;
    if (params->gu > 0u && gu_b == nil) return BM_ERR_ARG;
    if (params->gu == 0u && gu_b != nil) return BM_ERR_ARG;
    if (params->gw > 0u && gw_b == nil) return BM_ERR_ARG;
    if (params->gw == 0u && gw_b != nil) return BM_ERR_ARG;
    if (params->n_halfspaces > 0u && (hm_b == nil || hv_b == nil)) return BM_ERR_ARG;
    if (params->n_halfspaces == 0u &&
        (hm_b != nil || hv_b != nil || mg_b != nil || sf_b != nil)) {
        return BM_ERR_ARG;
    }

    const size_t B = params->batch, T = params->horizon, n = params->n, m = params->m;
    const size_t g0 = params->g0, gu = params->gu, gw = params->gw;
    const size_t mg = params->max_gens, nh = params->n_halfspaces;
    if (!check_range(ctx->dev, a_b, A.off, B * n * n * 4u) ||
        !check_range(ctx->dev, c0_b, c0.off, B * n * 4u) ||
        !check_range(ctx->dev, g0_b, G0.off, B * n * g0 * 4u) ||
        !check_range(ctx->dev, co_b, c_out.off, B * (T + 1u) * n * 4u) ||
        !check_range(ctx->dev, go_b, G_out.off, B * (T + 1u) * n * mg * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_b != nil && !check_range(ctx->dev, b_b, B_mat.off, B * n * m * 4u)) return BM_ERR_ARG;
    if (cu_b != nil && !check_range(ctx->dev, cu_b, cu.off, B * m * 4u)) return BM_ERR_ARG;
    if (gu_b != nil && !check_range(ctx->dev, gu_b, Gu.off, B * m * gu * 4u)) return BM_ERR_ARG;
    if (cw_b != nil && !check_range(ctx->dev, cw_b, cw.off, B * n * 4u)) return BM_ERR_ARG;
    if (gw_b != nil && !check_range(ctx->dev, gw_b, Gw.off, B * n * gw * 4u)) return BM_ERR_ARG;
    if (hm_b != nil && !check_range(ctx->dev, hm_b, H_mat.off, B * nh * n * 4u)) return BM_ERR_ARG;
    if (hv_b != nil && !check_range(ctx->dev, hv_b, h_vec.off, B * nh * 4u)) return BM_ERR_ARG;
    if (mg_b != nil && !check_range(ctx->dev, mg_b, margin_out.off, B * (T + 1u) * nh * 4u)) return BM_ERR_ARG;
    if (sf_b != nil && !check_range(ctx->dev, sf_b, safe_out.off, B * 4u)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, CTRL_SUM_BYTES)) return BM_ERR_ARG;

    ctrl_mtl_range outs[5] = {
        {co_b, c_out.off, B * (T + 1u) * n * 4u},
        {go_b, G_out.off, B * (T + 1u) * n * mg * 4u},
        {mg_b, margin_out.off, mg_b != nil ? B * (T + 1u) * nh * 4u : 0u},
        {sf_b, safe_out.off, sf_b != nil ? B * 4u : 0u},
        {sm_b, summary.off, sm_b != nil ? CTRL_SUM_BYTES : 0u},
    };
    ctrl_mtl_range ins[10] = {
        {a_b, A.off, B * n * n * 4u},
        {b_b, B_mat.off, b_b != nil ? B * n * m * 4u : 0u},
        {c0_b, c0.off, B * n * 4u},
        {g0_b, G0.off, B * n * g0 * 4u},
        {cu_b, cu.off, cu_b != nil ? B * m * 4u : 0u},
        {gu_b, Gu.off, gu_b != nil ? B * m * gu * 4u : 0u},
        {cw_b, cw.off, cw_b != nil ? B * n * 4u : 0u},
        {gw_b, Gw.off, gw_b != nil ? B * n * gw * 4u : 0u},
        {hm_b, H_mat.off, hm_b != nil ? B * nh * n * 4u : 0u},
        {hv_b, h_vec.off, hv_b != nil ? B * nh * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 10u)) return BM_ERR_ARG;

    const size_t g_add = gu + gw;
    const size_t g_max_in = (mg + g_add > g0) ? (mg + g_add) : g0;
    const size_t per_b_floats = n * (2u * mg + 2u * g_add);
    const size_t dyn_bytes = ((per_b_floats * 4u + 15u) & ~(size_t)15u);
    const int use_fast = (n <= 16u && g_max_in <= 64u && dyn_bytes <= 26624u);
    const int use_sram = use_fast || (dyn_bytes <= 19456u);
    const int k_id = use_fast ? K_ZONO_SRAM_FAST : (use_sram ? K_ZONO_SRAM : K_ZONO_GENERAL);
    const uint32_t tg = use_fast ? 32u : 64u;
    const ctrl_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, CTRL_TG) ||
        !(use_fast ? pso_fits_sg32(c, k_id, tg) : pso_fits(c, k_id, tg)) ||
        !pso_fits(c, K_ZONO_SUMMARY, CTRL_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t nb = b1 - b0;
    ctrl_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(CtrlStatHost);
    need.priv[SC_DUMMY] = 64u;
    if (!use_sram && nb > 0u) {
        if (per_b_floats > (size_t)UINT32_MAX / 4u / (size_t)nb) return BM_ERR_METAL;
        need.priv[SC_0] = (size_t)nb * per_b_floats * 4u;
    }
    BmCtrlScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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

    CtrlZonoP zp = {
        params->batch, b0, b1, params->horizon, params->n, params->m,
        params->g0, params->gu, params->gw, params->max_gens, params->n_halfspaces,
        cu_b != nil ? 1u : 0u, cw_b != nil ? 1u : 0u,
        mg_b != nil ? 1u : 0u, sf_b != nil ? 1u : 0u, sm_b != nil ? 1u : 0u,
    };

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(CtrlStatHost) / 4u));
    if (nb > 0u) {
        [enc setComputePipelineState:c->pso[k_id]];
        [enc setBuffer:a_b offset:A.off atIndex:0];
        [enc setBuffer:(b_b != nil ? b_b : sc->_priv[SC_DUMMY]) offset:(b_b != nil ? B_mat.off : 0u) atIndex:1];
        [enc setBuffer:c0_b offset:c0.off atIndex:2];
        [enc setBuffer:g0_b offset:G0.off atIndex:3];
        [enc setBuffer:(cu_b != nil ? cu_b : sc->_priv[SC_DUMMY]) offset:(cu_b != nil ? cu.off : 0u) atIndex:4];
        [enc setBuffer:(gu_b != nil ? gu_b : sc->_priv[SC_DUMMY]) offset:(gu_b != nil ? Gu.off : 0u) atIndex:5];
        [enc setBuffer:(cw_b != nil ? cw_b : sc->_priv[SC_DUMMY]) offset:(cw_b != nil ? cw.off : 0u) atIndex:6];
        [enc setBuffer:(gw_b != nil ? gw_b : sc->_priv[SC_DUMMY]) offset:(gw_b != nil ? Gw.off : 0u) atIndex:7];
        [enc setBuffer:(hm_b != nil ? hm_b : sc->_priv[SC_DUMMY]) offset:(hm_b != nil ? H_mat.off : 0u) atIndex:8];
        [enc setBuffer:(hv_b != nil ? hv_b : sc->_priv[SC_DUMMY]) offset:(hv_b != nil ? h_vec.off : 0u) atIndex:9];
        [enc setBuffer:co_b offset:c_out.off atIndex:10];
        [enc setBuffer:go_b offset:G_out.off atIndex:11];
        [enc setBuffer:(mg_b != nil ? mg_b : sc->_priv[SC_DUMMY]) offset:(mg_b != nil ? margin_out.off : 0u) atIndex:12];
        [enc setBuffer:(sf_b != nil ? sf_b : sc->_priv[SC_DUMMY]) offset:(sf_b != nil ? safe_out.off : 0u) atIndex:13];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:14];
        [enc setBytes:&zp length:sizeof(zp) atIndex:15];
        if (use_sram) {
            [enc setThreadgroupMemoryLength:(dyn_bytes > 16u ? dyn_bytes : 16u) atIndex:0];
        } else {
            [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:16];
        }
        [enc dispatchThreadgroups:MTLSizeMake(nb, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }
    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_ZONO_SUMMARY]];
        [enc setBuffer:co_b offset:c_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u) atIndex:2];
        [enc setBytes:&zp length:sizeof(zp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(CTRL_TG, 1u, 1u)];
    }
    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ctrl_zonotope_reach_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf c0, bm_ctrl_buf G0, bm_ctrl_buf cu, bm_ctrl_buf Gu,
    bm_ctrl_buf cw, bm_ctrl_buf Gw, bm_ctrl_buf H_mat, bm_ctrl_buf h_vec,
    bm_ctrl_buf c_out, bm_ctrl_buf G_out, bm_ctrl_buf margin_out,
    bm_ctrl_buf safe_out, bm_ctrl_buf summary,
    const bm_ctrl_zonotope_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_zono_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, A, B_mat, c0, G0, cu, Gu,
            cw, Gw, H_mat, h_vec, c_out, G_out, margin_out, safe_out, summary,
            params, 0u, params->batch, 0, NULL);
    }
}

// 6. Bit-Identical Batched MPPI _encode
static bm_status encode_mppi_internal(
    bm_gpu_ctrl *ctx, id<MTLCommandBuffer> cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf c_drift, bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf Qf,
    bm_ctrl_buf x0, bm_ctrl_buf x_ref, bm_ctrl_buf u_nom, bm_ctrl_buf u_min,
    bm_ctrl_buf u_max, bm_ctrl_buf obstacles, bm_ctrl_buf U_out,
    bm_ctrl_buf X_out, bm_ctrl_buf cost_out, bm_ctrl_buf summary,
    const bm_ctrl_mppi_params *params, uint32_t b0, uint32_t b1,
    int want_summary, BmCtrlScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ctrl_mppi_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> a_b = (__bridge id<MTLBuffer>)A.buf;
    id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)B_mat.buf;
    id<MTLBuffer> cd_b = (__bridge id<MTLBuffer>)c_drift.buf;
    id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)Q.buf;
    id<MTLBuffer> r_b = (__bridge id<MTLBuffer>)R.buf;
    id<MTLBuffer> qf_b = (__bridge id<MTLBuffer>)Qf.buf;
    id<MTLBuffer> x0_b = (__bridge id<MTLBuffer>)x0.buf;
    id<MTLBuffer> xr_b = (__bridge id<MTLBuffer>)x_ref.buf;
    id<MTLBuffer> un_b = (__bridge id<MTLBuffer>)u_nom.buf;
    id<MTLBuffer> umn_b = (__bridge id<MTLBuffer>)u_min.buf;
    id<MTLBuffer> umx_b = (__bridge id<MTLBuffer>)u_max.buf;
    id<MTLBuffer> ob_b = (__bridge id<MTLBuffer>)obstacles.buf;
    id<MTLBuffer> uo_b = (__bridge id<MTLBuffer>)U_out.buf;
    id<MTLBuffer> xo_b = (__bridge id<MTLBuffer>)X_out.buf;
    id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)cost_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    if (params->n_obstacles > 0u && ob_b == nil) return BM_ERR_ARG;
    if (params->n_obstacles == 0u && ob_b != nil) return BM_ERR_ARG;

    const size_t B = params->batch, T = params->horizon, n = params->n, m = params->m;
    const size_t nobs = params->n_obstacles;
    const size_t nn_b = B * n * n * 4u, nm_b = B * n * m * 4u, mm_b = B * m * m * 4u;
    const size_t tn_b = B * T * n * 4u, tm_b = B * T * m * 4u;
    const size_t xsz_b = B * (T + 1u) * n * 4u;

    if (!check_range(ctx->dev, a_b, A.off, nn_b) || !check_range(ctx->dev, b_b, B_mat.off, nm_b) ||
        !check_range(ctx->dev, q_b, Q.off, nn_b) || !check_range(ctx->dev, r_b, R.off, mm_b) ||
        !check_range(ctx->dev, x0_b, x0.off, B * n * 4u) ||
        !check_range(ctx->dev, uo_b, U_out.off, tm_b)) {
        return BM_ERR_ARG;
    }
    if (cd_b != nil && !check_range(ctx->dev, cd_b, c_drift.off, tn_b)) return BM_ERR_ARG;
    if (qf_b != nil && !check_range(ctx->dev, qf_b, Qf.off, nn_b)) return BM_ERR_ARG;
    if (xr_b != nil && !check_range(ctx->dev, xr_b, x_ref.off, xsz_b)) return BM_ERR_ARG;
    if (un_b != nil && !check_range(ctx->dev, un_b, u_nom.off, tm_b)) return BM_ERR_ARG;
    if (umn_b != nil && !check_range(ctx->dev, umn_b, u_min.off, B * m * 4u)) return BM_ERR_ARG;
    if (umx_b != nil && !check_range(ctx->dev, umx_b, u_max.off, B * m * 4u)) return BM_ERR_ARG;
    if (ob_b != nil && !check_range(ctx->dev, ob_b, obstacles.off, B * nobs * 16u)) return BM_ERR_ARG;
    if (xo_b != nil && !check_range(ctx->dev, xo_b, X_out.off, xsz_b)) return BM_ERR_ARG;
    if (co_b != nil && !check_range(ctx->dev, co_b, cost_out.off, B * 4u)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, CTRL_SUM_BYTES)) return BM_ERR_ARG;

    ctrl_mtl_range outs[4] = {
        {uo_b, U_out.off, tm_b},
        {xo_b, X_out.off, xo_b != nil ? xsz_b : 0u},
        {co_b, cost_out.off, co_b != nil ? B * 4u : 0u},
        {sm_b, summary.off, sm_b != nil ? CTRL_SUM_BYTES : 0u},
    };
    ctrl_mtl_range ins[12] = {
        {a_b, A.off, nn_b}, {b_b, B_mat.off, nm_b},
        {cd_b, c_drift.off, cd_b != nil ? tn_b : 0u},
        {q_b, Q.off, nn_b}, {r_b, R.off, mm_b},
        {qf_b, Qf.off, qf_b != nil ? nn_b : 0u},
        {x0_b, x0.off, B * n * 4u},
        {xr_b, x_ref.off, xr_b != nil ? xsz_b : 0u},
        {un_b, u_nom.off, un_b != nil ? tm_b : 0u},
        {umn_b, u_min.off, umn_b != nil ? B * m * 4u : 0u},
        {umx_b, u_max.off, umx_b != nil ? B * m * 4u : 0u},
        {ob_b, obstacles.off, ob_b != nil ? B * nobs * 16u : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 12u)) return BM_ERR_ARG;

    const int k_roll = (params->n <= 16u && params->m <= 8u) ? K_MPPI_ROLLOUT_16 : K_MPPI_ROLLOUT;
    const ctrl_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, CTRL_TG) || !pso_fits(c, K_MPPI_PREP, 32u) ||
        !pso_fits_sg32(c, k_roll, 64u) || !pso_fits_sg32(c, K_MPPI_WEIGHT, 64u) ||
        !pso_fits(c, K_MPPI_UPDATE, 64u) || !pso_fits(c, K_MPPI_FINALIZE, 32u) ||
        !pso_fits(c, K_MPPI_SUMMARY, CTRL_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t nb = b1 - b0;
    const uint32_t n_chunks = div_up(params->n_samples, CTRL_MPPI_CHUNK);
    const uint32_t n_iters = params->n_iters == 0u ? 1u : params->n_iters;
    const size_t nb_safe = nb > 0u ? (size_t)nb : 1u;
    const size_t total_chunks = nb_safe * (size_t)n_chunks;
    if (total_chunks > (size_t)UINT32_MAX / (T * m * 4u)) return BM_ERR_METAL;

    ctrl_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(CtrlStatHost);
    need.priv[SC_0] = nb_safe * m * m * 4u;               // E_buf
    need.priv[SC_1] = nb_safe * n * n * 4u;               // Qs_buf
    need.priv[SC_2] = nb_safe * n * n * 4u;               // Qfs_buf
    need.priv[SC_3] = nb_safe * m * m * 4u;               // Rs_buf
    need.priv[SC_4] = nb_safe * params->n_samples * 4u;   // J_buf
    need.priv[SC_5] = total_chunks * 4u;                  // chunk_Jmin
    need.priv[SC_6] = total_chunks * 4u;                  // chunk_Z
    need.priv[SC_7] = total_chunks * T * m * 4u;          // chunk_num
    need.priv[SC_DUMMY] = 64u;

    BmCtrlScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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

    CtrlMppiP mp = {
        params->batch, b0, b1, params->n_samples, params->horizon,
        params->n, params->m, params->n_obstacles, n_iters, n_chunks, 0u,
        cd_b != nil ? 1u : 0u, qf_b != nil ? 1u : 0u,
        xr_b != nil ? 1u : 0u, un_b != nil ? 1u : 0u,
        umn_b != nil ? 1u : 0u, umx_b != nil ? 1u : 0u,
        xo_b != nil ? 1u : 0u, co_b != nil ? 1u : 0u, sm_b != nil ? 1u : 0u,
        (uint32_t)params->seed, (uint32_t)(params->seed >> 32),
        params->lambda, params->noise_std,
    };

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(CtrlStatHost) / 4u));
    if (nb > 0u) {
        [enc setComputePipelineState:c->pso[K_MPPI_PREP]];
        [enc setBuffer:a_b offset:A.off atIndex:0];
        [enc setBuffer:b_b offset:B_mat.off atIndex:1];
        [enc setBuffer:(cd_b != nil ? cd_b : sc->_priv[SC_DUMMY]) offset:(cd_b != nil ? c_drift.off : 0u) atIndex:2];
        [enc setBuffer:q_b offset:Q.off atIndex:3];
        [enc setBuffer:r_b offset:R.off atIndex:4];
        [enc setBuffer:(qf_b != nil ? qf_b : sc->_priv[SC_DUMMY]) offset:(qf_b != nil ? Qf.off : 0u) atIndex:5];
        [enc setBuffer:x0_b offset:x0.off atIndex:6];
        [enc setBuffer:(xr_b != nil ? xr_b : sc->_priv[SC_DUMMY]) offset:(xr_b != nil ? x_ref.off : 0u) atIndex:7];
        [enc setBuffer:(un_b != nil ? un_b : sc->_priv[SC_DUMMY]) offset:(un_b != nil ? u_nom.off : 0u) atIndex:8];
        [enc setBuffer:(umn_b != nil ? umn_b : sc->_priv[SC_DUMMY]) offset:(umn_b != nil ? u_min.off : 0u) atIndex:9];
        [enc setBuffer:(umx_b != nil ? umx_b : sc->_priv[SC_DUMMY]) offset:(umx_b != nil ? u_max.off : 0u) atIndex:10];
        [enc setBuffer:(ob_b != nil ? ob_b : sc->_priv[SC_DUMMY]) offset:(ob_b != nil ? obstacles.off : 0u) atIndex:11];
        [enc setBuffer:uo_b offset:U_out.off atIndex:12];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:13];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:14];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:15];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:16];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:17];
        [enc setBytes:&mp length:sizeof(mp) atIndex:18];
        [enc dispatchThreadgroups:MTLSizeMake(nb, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        for (uint32_t it = 0u; it < n_iters; it++) {
            mp.iter_idx = it;
            [enc setComputePipelineState:c->pso[k_roll]];
            [enc setBuffer:a_b offset:A.off atIndex:0];
            [enc setBuffer:b_b offset:B_mat.off atIndex:1];
            [enc setBuffer:(cd_b != nil ? cd_b : sc->_priv[SC_DUMMY]) offset:(cd_b != nil ? c_drift.off : 0u) atIndex:2];
            [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:5];
            [enc setBuffer:x0_b offset:x0.off atIndex:6];
            [enc setBuffer:(xr_b != nil ? xr_b : sc->_priv[SC_DUMMY]) offset:(xr_b != nil ? x_ref.off : 0u) atIndex:7];
            [enc setBuffer:uo_b offset:U_out.off atIndex:8];
            [enc setBuffer:(umn_b != nil ? umn_b : sc->_priv[SC_DUMMY]) offset:(umn_b != nil ? u_min.off : 0u) atIndex:9];
            [enc setBuffer:(umx_b != nil ? umx_b : sc->_priv[SC_DUMMY]) offset:(umx_b != nil ? u_max.off : 0u) atIndex:10];
            [enc setBuffer:(ob_b != nil ? ob_b : sc->_priv[SC_DUMMY]) offset:(ob_b != nil ? obstacles.off : 0u) atIndex:11];
            [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:12];
            [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:13];
            [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:14];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:15];
            [enc setBytes:&mp length:sizeof(mp) atIndex:16];
            [enc dispatchThreadgroups:MTLSizeMake(nb * n_chunks, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_MPPI_WEIGHT]];
            [enc setBuffer:uo_b offset:U_out.off atIndex:0];
            [enc setBuffer:(umn_b != nil ? umn_b : sc->_priv[SC_DUMMY]) offset:(umn_b != nil ? u_min.off : 0u) atIndex:1];
            [enc setBuffer:(umx_b != nil ? umx_b : sc->_priv[SC_DUMMY]) offset:(umx_b != nil ? u_max.off : 0u) atIndex:2];
            [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:5];
            [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:6];
            [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:7];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(nb * n_chunks, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_MPPI_UPDATE]];
            [enc setBuffer:uo_b offset:U_out.off atIndex:0];
            [enc setBuffer:(umn_b != nil ? umn_b : sc->_priv[SC_DUMMY]) offset:(umn_b != nil ? u_min.off : 0u) atIndex:1];
            [enc setBuffer:(umx_b != nil ? umx_b : sc->_priv[SC_DUMMY]) offset:(umx_b != nil ? u_max.off : 0u) atIndex:2];
            [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:4];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(nb, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        }

        if (xo_b != nil || co_b != nil) {
            [enc setComputePipelineState:c->pso[K_MPPI_FINALIZE]];
            [enc setBuffer:a_b offset:A.off atIndex:0];
            [enc setBuffer:b_b offset:B_mat.off atIndex:1];
            [enc setBuffer:(cd_b != nil ? cd_b : sc->_priv[SC_DUMMY]) offset:(cd_b != nil ? c_drift.off : 0u) atIndex:2];
            [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:5];
            [enc setBuffer:x0_b offset:x0.off atIndex:6];
            [enc setBuffer:(xr_b != nil ? xr_b : sc->_priv[SC_DUMMY]) offset:(xr_b != nil ? x_ref.off : 0u) atIndex:7];
            [enc setBuffer:uo_b offset:U_out.off atIndex:8];
            [enc setBuffer:(ob_b != nil ? ob_b : sc->_priv[SC_DUMMY]) offset:(ob_b != nil ? obstacles.off : 0u) atIndex:9];
            [enc setBuffer:(xo_b != nil ? xo_b : sc->_priv[SC_DUMMY]) offset:(xo_b != nil ? X_out.off : 0u) atIndex:10];
            [enc setBuffer:(co_b != nil ? co_b : sc->_priv[SC_DUMMY]) offset:(co_b != nil ? cost_out.off : 0u) atIndex:11];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:12];
            [enc setBytes:&mp length:sizeof(mp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(nb, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        }
    }
    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_MPPI_SUMMARY]];
        [enc setBuffer:uo_b offset:U_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sm_b != nil ? sm_b : sc->_priv[SC_DUMMY])
                offset:(sm_b != nil ? summary.off : 0u) atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(CTRL_TG, 1u, 1u)];
    }
    [enc endEncoding];
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ctrl_mppi_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf c_drift, bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf Qf,
    bm_ctrl_buf x0, bm_ctrl_buf x_ref, bm_ctrl_buf u_nom, bm_ctrl_buf u_min,
    bm_ctrl_buf u_max, bm_ctrl_buf obstacles, bm_ctrl_buf U_out,
    bm_ctrl_buf X_out, bm_ctrl_buf cost_out, bm_ctrl_buf summary,
    const bm_ctrl_mppi_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_mppi_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, A, B_mat, c_drift, Q, R, Qf,
            x0, x_ref, u_nom, u_min, u_max, obstacles, U_out, X_out, cost_out,
            summary, params, 0u, params->batch, 0, NULL);
    }
}

// ---------------------------------------------------------------------------
// Synchronous GPU & Whole-Machine (HETERO / AUTO / CPU) Entry Points (Ops 1-6)
// ---------------------------------------------------------------------------

// 1. Synchronous Riccati (DARE / CARE) with BM_CTRL_HETERO batch split
bm_status bm_gpu_ctrl_riccati_f32(bm_gpu_ctrl *ctx, bm_ctrl_buf A,
                                  bm_ctrl_buf B_mat, bm_ctrl_buf Q,
                                  bm_ctrl_buf R, bm_ctrl_buf P_out,
                                  bm_ctrl_buf K_out, bm_ctrl_buf rho_out,
                                  bm_ctrl_buf stable_out,
                                  const bm_ctrl_riccati_params *params,
                                  bm_ctrl_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_ctrl_riccati_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_ctrl_buf active[8] = {A, B_mat, Q, R, P_out, K_out, rho_out, stable_out};
        int has_priv = any_private_bufs(active, 8u);
        if ((ctx->mode == BM_CTRL_CPU || ctx->mode == BM_CTRL_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }
        const size_t B = params->batch, n = params->n, m = params->m;
        const size_t nn_b = B * n * n * 4u, nm_b = B * n * m * 4u, mm_b = B * m * m * 4u;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)A.buf, A.off, nn_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, nm_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)Q.buf, Q.off, nn_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)R.buf, R.off, mm_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)P_out.buf, P_out.off, nn_b)) {
            return BM_ERR_ARG;
        }
        if (K_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)K_out.buf, K_out.off, nm_b)) return BM_ERR_ARG;
        if (rho_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)rho_out.buf, rho_out.off, B * 4u)) return BM_ERR_ARG;
        if (stable_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)stable_out.buf, stable_out.off, B * 4u)) return BM_ERR_ARG;

        ctrl_mtl_range outs[4] = {
            {(__bridge id<MTLBuffer>)P_out.buf, P_out.off, nn_b},
            {(__bridge id<MTLBuffer>)K_out.buf, K_out.off, K_out.buf != NULL ? nm_b : 0u},
            {(__bridge id<MTLBuffer>)rho_out.buf, rho_out.off, rho_out.buf != NULL ? B * 4u : 0u},
            {(__bridge id<MTLBuffer>)stable_out.buf, stable_out.off, stable_out.buf != NULL ? B * 4u : 0u},
        };
        ctrl_mtl_range ins[4] = {
            {(__bridge id<MTLBuffer>)A.buf, A.off, nn_b},
            {(__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, nm_b},
            {(__bridge id<MTLBuffer>)Q.buf, Q.off, nn_b},
            {(__bridge id<MTLBuffer>)R.buf, R.off, mm_b},
        };
        if (check_mtl_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

        bm_ctrl_mode eff = ctx->mode;
        if (eff == BM_CTRL_AUTO) {
            if (has_priv) eff = BM_CTRL_GPU;
            else if (B >= 64u && n >= 8u) eff = BM_CTRL_HETERO;
            else if (B >= 32u && n >= 8u) eff = BM_CTRL_GPU;
            else eff = BM_CTRL_CPU;
        }
        if (eff == BM_CTRL_CPU) {
            return bm_cpu_ctrl_riccati_f32(
                (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                (const float *)shared_ptr(Q), (const float *)shared_ptr(R),
                (float *)shared_ptr(P_out), (float *)shared_ptr(K_out),
                (float *)shared_ptr(rho_out), (uint32_t *)shared_ptr(stable_out),
                params, info);
        }

        uint64_t key = ctrl_shape_key(
            HOP_RICCATI, B, ((uint64_t)n << 8) | m, (uint64_t)params->kind,
            ((K_out.buf != NULL ? 1ull : 0ull) | (rho_out.buf != NULL ? 2ull : 0ull) |
             (stable_out.buf != NULL ? 4ull : 0ull)));

        int is_probe = 0, has_override = 0;
        if (eff == BM_CTRL_HETERO) {
            double frac = hetero_choose_frac(ctx, HOP_RICCATI, key, 0.72, &is_probe, &has_override);
            if (frac <= 0.0 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_riccati_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(Q), (const float *)shared_ptr(R),
                    (float *)shared_ptr(P_out), (float *)shared_ptr(K_out),
                    (float *)shared_ptr(rho_out), (uint32_t *)shared_ptr(stable_out),
                    params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_RICCATI, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }
            ctrl_out_stride prim[2] = {
                {P_out, (uint64_t)n * n * 4ull},
                {K_out, K_out.buf != NULL ? (uint64_t)n * m * 4ull : 0ull},
            };
            uint32_t split = choose_aligned_split_multi(params->batch, frac, prim, 2u);
            if (split == 0u && frac < 0.5 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_riccati_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(Q), (const float *)shared_ptr(R),
                    (float *)shared_ptr(P_out), (float *)shared_ptr(K_out),
                    (float *)shared_ptr(rho_out), (uint32_t *)shared_ptr(stable_out),
                    params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_RICCATI, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }
            if (split > 0u && split < params->batch) {
                uint32_t cpu_n = params->batch - split;
                float *rho_stage = NULL;
                uint32_t *stb_stage = NULL;
                if (rho_out.buf != NULL) {
                    rho_stage = (float *)malloc((size_t)params->batch * sizeof(float));
                    if (rho_stage == NULL) return BM_ERR_MEMORY;
                }
                if (stable_out.buf != NULL) {
                    stb_stage = (uint32_t *)malloc((size_t)params->batch * sizeof(uint32_t));
                    if (stb_stage == NULL) { free(rho_stage); return BM_ERR_MEMORY; }
                }
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) { free(rho_stage); free(stb_stage); return BM_ERR_METAL; }
                BmCtrlScratch *sc = nil;
                bm_ctrl_buf no_sum = {NULL, 0u};
                st = encode_riccati_internal(
                    ctx, cb, A, B_mat, Q, R, P_out, K_out, rho_out, stable_out,
                    no_sum, params, 0u, split, info != NULL, &sc);
                if (st != BM_OK) { free(rho_stage); free(stb_stage); return st; }
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                uint32_t cit = 0u, cstb = 0u;
                double cs = 0.0, csc = 0.0, css = 0.0, cpk = 0.0;
                bm_status cst = bm_ctrl_cpu_riccati_range(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(Q), (const float *)shared_ptr(R),
                    (float *)shared_ptr(P_out), (float *)shared_ptr(K_out),
                    rho_stage, stb_stage, params, split, params->batch,
                    &cit, &cstb, &cs, &csc, &css, &cpk);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe != 0, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];

                if (wst == BM_OK && cst == BM_OK && flags_to_status(stat.status_flags) == BM_OK) {
                    if (rho_stage != NULL) {
                        memcpy((float *)shared_ptr(rho_out) + split, rho_stage + split,
                               (size_t)cpu_n * sizeof(float));
                    }
                    if (stb_stage != NULL) {
                        memcpy((uint32_t *)shared_ptr(stable_out) + split, stb_stage + split,
                               (size_t)cpu_n * sizeof(uint32_t));
                    }
                }
                free(rho_stage);
                free(stb_stage);
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, HOP_RICCATI, key, split, cpu_n,
                                  gpu_ns + 40000.0, (double)(tc1 - tc0),
                                  (double)(tw1 - tw0), 0.72);
                }
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = cpu_n;
                    info->iterations = stat.max_iters > cit ? stat.max_iters : cit;
                    info->counts[0] = params->batch;
                    info->counts[1] = stat.counts[1] + cstb;
                    info->total_value = (double)stat.total + cs;
                    info->output_peak = (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->aux_value = info->output_peak;
                    info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss,
                                                     csc, css, B * n * n);
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmCtrlScratch *sc = nil;
        bm_ctrl_buf no_sum = {NULL, 0u};
        st = encode_riccati_internal(ctx, cb, A, B_mat, Q, R, P_out, K_out,
                                     rho_out, stable_out, no_sum, params, 0u,
                                     params->batch, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_CTRL_HETERO && is_probe != 0) {
            hetero_record(ctx, HOP_RICCATI, key, params->batch, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.72);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->batch;
            info->iterations = stat.max_iters;
            info->counts[0] = params->batch;
            info->counts[1] = stat.counts[1];
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_peak = (double)stat.peak;
            info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, 0.0, 0.0, B * n * n);
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 2. Synchronous Lyapunov / Sylvester with BM_CTRL_HETERO batch split
bm_status bm_gpu_ctrl_lyapunov_f32(bm_gpu_ctrl *ctx, bm_ctrl_buf A,
                                   bm_ctrl_buf B_mat, bm_ctrl_buf C_mat,
                                   bm_ctrl_buf X_out,
                                   const bm_ctrl_lyap_params *params,
                                   bm_ctrl_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_ctrl_lyap_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_ctrl_buf active[4] = {A, B_mat, C_mat, X_out};
        int has_priv = any_private_bufs(active, 4u);
        if ((ctx->mode == BM_CTRL_CPU || ctx->mode == BM_CTRL_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }
        if (params->kind == BM_CTRL_SYLVESTER && B_mat.buf == NULL) return BM_ERR_ARG;
        if (params->kind != BM_CTRL_SYLVESTER && B_mat.buf != NULL) return BM_ERR_ARG;

        const size_t B = params->batch, n = params->n, m = params->m;
        const size_t nn_b = B * n * n * 4u, mm_b = B * m * m * 4u, nm_b = B * n * m * 4u;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)A.buf, A.off, nn_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)C_mat.buf, C_mat.off, nm_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)X_out.buf, X_out.off, nm_b)) {
            return BM_ERR_ARG;
        }
        if (B_mat.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, mm_b)) {
            return BM_ERR_ARG;
        }
        ctrl_mtl_range outs[1] = {{(__bridge id<MTLBuffer>)X_out.buf, X_out.off, nm_b}};
        ctrl_mtl_range ins[3] = {
            {(__bridge id<MTLBuffer>)A.buf, A.off, nn_b},
            {(__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, B_mat.buf != NULL ? mm_b : 0u},
            {(__bridge id<MTLBuffer>)C_mat.buf, C_mat.off, nm_b},
        };
        if (check_mtl_overlaps(outs, 1u, ins, 3u)) return BM_ERR_ARG;

        bm_ctrl_mode eff = ctx->mode;
        if (eff == BM_CTRL_AUTO) {
            if (has_priv) eff = BM_CTRL_GPU;
            else if (B >= 128u && n >= 8u) eff = BM_CTRL_HETERO;
            else if (B >= 64u && n >= 8u) eff = BM_CTRL_GPU;
            else eff = BM_CTRL_CPU;
        }
        if (eff == BM_CTRL_CPU) {
            return bm_cpu_ctrl_lyapunov_f32(
                (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                (const float *)shared_ptr(C_mat), (float *)shared_ptr(X_out),
                params, info);
        }

        uint64_t key = ctrl_shape_key(HOP_LYAP, B, ((uint64_t)n << 8) | m,
                                      (uint64_t)params->kind, 0ull);
        int is_probe = 0, has_override = 0;
        if (eff == BM_CTRL_HETERO) {
            double frac = hetero_choose_frac(ctx, HOP_LYAP, key, 0.72, &is_probe, &has_override);
            if (frac <= 0.0 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_lyapunov_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(C_mat), (float *)shared_ptr(X_out),
                    params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_LYAP, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }
            ctrl_out_stride prim[1] = {{X_out, (uint64_t)n * m * 4ull}};
            uint32_t split = choose_aligned_split_multi(params->batch, frac, prim, 1u);
            if (split == 0u && frac < 0.5 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_lyapunov_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(C_mat), (float *)shared_ptr(X_out),
                    params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_LYAP, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }
            if (split > 0u && split < params->batch) {
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmCtrlScratch *sc = nil;
                bm_ctrl_buf no_sum = {NULL, 0u};
                st = encode_lyap_internal(ctx, cb, A, B_mat, C_mat, X_out, no_sum,
                                          params, 0u, split, info != NULL, &sc);
                if (st != BM_OK) return st;
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                uint32_t cit = 0u;
                double cs = 0.0, csc = 0.0, css = 0.0, cpk = 0.0;
                bm_status cst = bm_ctrl_cpu_lyapunov_range(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(C_mat), (float *)shared_ptr(X_out),
                    params, split, params->batch, &cit, &cs, &csc, &css, &cpk);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe != 0, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, HOP_LYAP, key, split, params->batch - split,
                                  gpu_ns + 40000.0, (double)(tc1 - tc0),
                                  (double)(tw1 - tw0), 0.72);
                }
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = params->batch - split;
                    info->iterations = stat.max_iters > cit ? stat.max_iters : cit;
                    info->counts[0] = params->batch;
                    info->total_value = (double)stat.total + cs;
                    info->output_peak = (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->aux_value = info->output_peak;
                    info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, csc, css, B * n * m);
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmCtrlScratch *sc = nil;
        bm_ctrl_buf no_sum = {NULL, 0u};
        st = encode_lyap_internal(ctx, cb, A, B_mat, C_mat, X_out, no_sum,
                                  params, 0u, params->batch, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_CTRL_HETERO && is_probe != 0) {
            hetero_record(ctx, HOP_LYAP, key, params->batch, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.72);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->batch;
            info->iterations = stat.max_iters;
            info->counts[0] = params->batch;
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_peak = (double)stat.peak;
            info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, 0.0, 0.0, B * n * m);
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 3. Synchronous Stage-Wise Riccati-ADMM Linear MPC with BM_CTRL_HETERO split
bm_status bm_gpu_ctrl_mpc_solve_f32(
    bm_gpu_ctrl *ctx, bm_ctrl_buf A, bm_ctrl_buf B_mat, bm_ctrl_buf c_drift,
    bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf Qf, bm_ctrl_buf q_lin,
    bm_ctrl_buf r_lin, bm_ctrl_buf qf_lin, bm_ctrl_buf x0, bm_ctrl_buf x_min,
    bm_ctrl_buf x_max, bm_ctrl_buf u_min, bm_ctrl_buf u_max, bm_ctrl_buf X_out,
    bm_ctrl_buf U_out, bm_ctrl_buf cost_out, bm_ctrl_buf iters_out,
    const bm_ctrl_mpc_params *params, bm_ctrl_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_ctrl_mpc_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_ctrl_buf active[18] = {
            A, B_mat, c_drift, Q, R, Qf, q_lin, r_lin, qf_lin, x0,
            x_min, x_max, u_min, u_max, X_out, U_out, cost_out, iters_out,
        };
        int has_priv = any_private_bufs(active, 18u);
        if ((ctx->mode == BM_CTRL_CPU || ctx->mode == BM_CTRL_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }
        const size_t B = params->batch, T = params->horizon, n = params->n, m = params->m;
        const size_t nn_b = B * n * n * 4u, nm_b = B * n * m * 4u, mm_b = B * m * m * 4u;
        const size_t tn_b = B * T * n * 4u, tm_b = B * T * m * 4u;
        const size_t bn_b = B * n * 4u, bm_b = B * m * 4u, xo_len = B * (T + 1u) * n * 4u;

        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)A.buf, A.off, nn_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, nm_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)Q.buf, Q.off, nn_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)R.buf, R.off, mm_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)x0.buf, x0.off, bn_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)X_out.buf, X_out.off, xo_len) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)U_out.buf, U_out.off, tm_b)) {
            return BM_ERR_ARG;
        }
        if (c_drift.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)c_drift.buf, c_drift.off, tn_b)) return BM_ERR_ARG;
        if (Qf.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)Qf.buf, Qf.off, nn_b)) return BM_ERR_ARG;
        if (q_lin.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)q_lin.buf, q_lin.off, tn_b)) return BM_ERR_ARG;
        if (r_lin.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)r_lin.buf, r_lin.off, tm_b)) return BM_ERR_ARG;
        if (qf_lin.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)qf_lin.buf, qf_lin.off, bn_b)) return BM_ERR_ARG;
        if (x_min.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)x_min.buf, x_min.off, bn_b)) return BM_ERR_ARG;
        if (x_max.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)x_max.buf, x_max.off, bn_b)) return BM_ERR_ARG;
        if (u_min.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)u_min.buf, u_min.off, bm_b)) return BM_ERR_ARG;
        if (u_max.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)u_max.buf, u_max.off, bm_b)) return BM_ERR_ARG;
        if (cost_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)cost_out.buf, cost_out.off, B * 4u)) return BM_ERR_ARG;
        if (iters_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)iters_out.buf, iters_out.off, B * 4u)) return BM_ERR_ARG;

        ctrl_mtl_range outs[4] = {
            {(__bridge id<MTLBuffer>)X_out.buf, X_out.off, xo_len},
            {(__bridge id<MTLBuffer>)U_out.buf, U_out.off, tm_b},
            {(__bridge id<MTLBuffer>)cost_out.buf, cost_out.off, cost_out.buf != NULL ? B * 4u : 0u},
            {(__bridge id<MTLBuffer>)iters_out.buf, iters_out.off, iters_out.buf != NULL ? B * 4u : 0u},
        };
        ctrl_mtl_range ins[14] = {
            {(__bridge id<MTLBuffer>)A.buf, A.off, nn_b},
            {(__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, nm_b},
            {(__bridge id<MTLBuffer>)c_drift.buf, c_drift.off, c_drift.buf != NULL ? tn_b : 0u},
            {(__bridge id<MTLBuffer>)Q.buf, Q.off, nn_b},
            {(__bridge id<MTLBuffer>)R.buf, R.off, mm_b},
            {(__bridge id<MTLBuffer>)Qf.buf, Qf.off, Qf.buf != NULL ? nn_b : 0u},
            {(__bridge id<MTLBuffer>)q_lin.buf, q_lin.off, q_lin.buf != NULL ? tn_b : 0u},
            {(__bridge id<MTLBuffer>)r_lin.buf, r_lin.off, r_lin.buf != NULL ? tm_b : 0u},
            {(__bridge id<MTLBuffer>)qf_lin.buf, qf_lin.off, qf_lin.buf != NULL ? bn_b : 0u},
            {(__bridge id<MTLBuffer>)x0.buf, x0.off, bn_b},
            {(__bridge id<MTLBuffer>)x_min.buf, x_min.off, x_min.buf != NULL ? bn_b : 0u},
            {(__bridge id<MTLBuffer>)x_max.buf, x_max.off, x_max.buf != NULL ? bn_b : 0u},
            {(__bridge id<MTLBuffer>)u_min.buf, u_min.off, u_min.buf != NULL ? bm_b : 0u},
            {(__bridge id<MTLBuffer>)u_max.buf, u_max.off, u_max.buf != NULL ? bm_b : 0u},
        };
        if (check_mtl_overlaps(outs, 4u, ins, 14u)) return BM_ERR_ARG;

        bm_ctrl_mode eff = ctx->mode;
        if (eff == BM_CTRL_AUTO) {
            if (has_priv) eff = BM_CTRL_GPU;
            else if (B >= 32u) eff = BM_CTRL_HETERO;
            else eff = BM_CTRL_CPU;
        }
        if (eff == BM_CTRL_CPU) {
            return bm_cpu_ctrl_mpc_solve_f32(
                (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                (const float *)shared_ptr(c_drift), (const float *)shared_ptr(Q),
                (const float *)shared_ptr(R), (const float *)shared_ptr(Qf),
                (const float *)shared_ptr(q_lin), (const float *)shared_ptr(r_lin),
                (const float *)shared_ptr(qf_lin), (const float *)shared_ptr(x0),
                (const float *)shared_ptr(x_min), (const float *)shared_ptr(x_max),
                (const float *)shared_ptr(u_min), (const float *)shared_ptr(u_max),
                (float *)shared_ptr(X_out), (float *)shared_ptr(U_out),
                (float *)shared_ptr(cost_out), (uint32_t *)shared_ptr(iters_out),
                params, info);
        }

        uint64_t key = ctrl_shape_key(
            HOP_MPC, B, ((uint64_t)T << 16) | ((uint64_t)n << 8) | m,
            (x_min.buf != NULL || x_max.buf != NULL ? 1ull : 0ull) |
                (u_min.buf != NULL || u_max.buf != NULL ? 2ull : 0ull),
            (uint64_t)params->max_iters);

        int is_probe = 0, has_override = 0;
        if (eff == BM_CTRL_HETERO) {
            double frac = hetero_choose_frac(ctx, HOP_MPC, key, 0.72, &is_probe, &has_override);
            if (frac <= 0.0 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_mpc_solve_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(c_drift), (const float *)shared_ptr(Q),
                    (const float *)shared_ptr(R), (const float *)shared_ptr(Qf),
                    (const float *)shared_ptr(q_lin), (const float *)shared_ptr(r_lin),
                    (const float *)shared_ptr(qf_lin), (const float *)shared_ptr(x0),
                    (const float *)shared_ptr(x_min), (const float *)shared_ptr(x_max),
                    (const float *)shared_ptr(u_min), (const float *)shared_ptr(u_max),
                    (float *)shared_ptr(X_out), (float *)shared_ptr(U_out),
                    (float *)shared_ptr(cost_out), (uint32_t *)shared_ptr(iters_out),
                    params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_MPC, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }
            ctrl_out_stride prim[2] = {
                {X_out, (uint64_t)(T + 1u) * n * 4ull},
                {U_out, (uint64_t)T * m * 4ull},
            };
            uint32_t split = choose_aligned_split_multi(params->batch, frac, prim, 2u);
            if (split == 0u && frac < 0.5 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_mpc_solve_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(c_drift), (const float *)shared_ptr(Q),
                    (const float *)shared_ptr(R), (const float *)shared_ptr(Qf),
                    (const float *)shared_ptr(q_lin), (const float *)shared_ptr(r_lin),
                    (const float *)shared_ptr(qf_lin), (const float *)shared_ptr(x0),
                    (const float *)shared_ptr(x_min), (const float *)shared_ptr(x_max),
                    (const float *)shared_ptr(u_min), (const float *)shared_ptr(u_max),
                    (float *)shared_ptr(X_out), (float *)shared_ptr(U_out),
                    (float *)shared_ptr(cost_out), (uint32_t *)shared_ptr(iters_out),
                    params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_MPC, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }
            if (split > 0u && split < params->batch) {
                uint32_t cpu_n = params->batch - split;
                float *cost_stage = NULL;
                uint32_t *it_stage = NULL;
                if (cost_out.buf != NULL) {
                    cost_stage = (float *)malloc((size_t)params->batch * sizeof(float));
                    if (cost_stage == NULL) return BM_ERR_MEMORY;
                }
                if (iters_out.buf != NULL) {
                    it_stage = (uint32_t *)malloc((size_t)params->batch * sizeof(uint32_t));
                    if (it_stage == NULL) { free(cost_stage); return BM_ERR_MEMORY; }
                }
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) { free(cost_stage); free(it_stage); return BM_ERR_METAL; }
                BmCtrlScratch *sc = nil;
                bm_ctrl_buf no_sum = {NULL, 0u};
                st = encode_mpc_internal(
                    ctx, cb, A, B_mat, c_drift, Q, R, Qf, q_lin, r_lin, qf_lin,
                    x0, x_min, x_max, u_min, u_max, X_out, U_out, cost_out,
                    iters_out, no_sum, params, 0u, split, info != NULL, &sc);
                if (st != BM_OK) { free(cost_stage); free(it_stage); return st; }
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                uint32_t cit = 0u;
                double cs = 0.0, csc = 0.0, css = 0.0, cpk = 0.0;
                bm_status cst = bm_ctrl_cpu_mpc_range(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(c_drift), (const float *)shared_ptr(Q),
                    (const float *)shared_ptr(R), (const float *)shared_ptr(Qf),
                    (const float *)shared_ptr(q_lin), (const float *)shared_ptr(r_lin),
                    (const float *)shared_ptr(qf_lin), (const float *)shared_ptr(x0),
                    (const float *)shared_ptr(x_min), (const float *)shared_ptr(x_max),
                    (const float *)shared_ptr(u_min), (const float *)shared_ptr(u_max),
                    (float *)shared_ptr(X_out), (float *)shared_ptr(U_out),
                    cost_stage, it_stage, params, split, params->batch,
                    &cit, &cs, &csc, &css, &cpk);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe != 0, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];

                if (wst == BM_OK && cst == BM_OK && flags_to_status(stat.status_flags) == BM_OK) {
                    if (cost_stage != NULL) {
                        memcpy((float *)shared_ptr(cost_out) + split, cost_stage + split,
                               (size_t)cpu_n * sizeof(float));
                    }
                    if (it_stage != NULL) {
                        memcpy((uint32_t *)shared_ptr(iters_out) + split, it_stage + split,
                               (size_t)cpu_n * sizeof(uint32_t));
                    }
                }
                free(cost_stage);
                free(it_stage);
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, HOP_MPC, key, split, cpu_n,
                                  gpu_ns + 40000.0, (double)(tc1 - tc0),
                                  (double)(tw1 - tw0), 0.72);
                }
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = cpu_n;
                    info->iterations = stat.max_iters > cit ? stat.max_iters : cit;
                    info->counts[0] = params->batch;
                    info->total_value = (double)stat.total + cs;
                    info->output_peak = (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->aux_value = info->output_peak;
                    info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, csc, css, B * T * m);
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmCtrlScratch *sc = nil;
        bm_ctrl_buf no_sum = {NULL, 0u};
        st = encode_mpc_internal(
            ctx, cb, A, B_mat, c_drift, Q, R, Qf, q_lin, r_lin, qf_lin, x0,
            x_min, x_max, u_min, u_max, X_out, U_out, cost_out, iters_out,
            no_sum, params, 0u, params->batch, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_CTRL_HETERO && is_probe != 0) {
            hetero_record(ctx, HOP_MPC, key, params->batch, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.72);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->batch;
            info->iterations = stat.max_iters;
            info->counts[0] = params->batch;
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_peak = (double)stat.peak;
            info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, 0.0, 0.0, B * T * m);
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 4. Synchronous Balanced Truncation MOR with BM_CTRL_HETERO batch split
bm_status bm_gpu_ctrl_balred_f32(bm_gpu_ctrl *ctx, bm_ctrl_buf A,
                                 bm_ctrl_buf B_mat, bm_ctrl_buf C_mat,
                                 bm_ctrl_buf Ar_out, bm_ctrl_buf Br_out,
                                 bm_ctrl_buf Cr_out, bm_ctrl_buf hsv_out,
                                 const bm_ctrl_balred_params *params,
                                 bm_ctrl_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_ctrl_balred_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_ctrl_buf active[7] = {A, B_mat, C_mat, Ar_out, Br_out, Cr_out, hsv_out};
        int has_priv = any_private_bufs(active, 7u);
        if ((ctx->mode == BM_CTRL_CPU || ctx->mode == BM_CTRL_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }
        const size_t B = params->batch, n = params->n, p = params->p, q = params->q, r = params->r;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)A.buf, A.off, B * n * n * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, B * n * p * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)C_mat.buf, C_mat.off, B * q * n * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)Ar_out.buf, Ar_out.off, B * r * r * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)Br_out.buf, Br_out.off, B * r * p * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)Cr_out.buf, Cr_out.off, B * q * r * 4u)) {
            return BM_ERR_ARG;
        }
        if (hsv_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)hsv_out.buf, hsv_out.off, B * n * 4u)) {
            return BM_ERR_ARG;
        }
        ctrl_mtl_range outs[4] = {
            {(__bridge id<MTLBuffer>)Ar_out.buf, Ar_out.off, B * r * r * 4u},
            {(__bridge id<MTLBuffer>)Br_out.buf, Br_out.off, B * r * p * 4u},
            {(__bridge id<MTLBuffer>)Cr_out.buf, Cr_out.off, B * q * r * 4u},
            {(__bridge id<MTLBuffer>)hsv_out.buf, hsv_out.off, hsv_out.buf != NULL ? B * n * 4u : 0u},
        };
        ctrl_mtl_range ins[3] = {
            {(__bridge id<MTLBuffer>)A.buf, A.off, B * n * n * 4u},
            {(__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, B * n * p * 4u},
            {(__bridge id<MTLBuffer>)C_mat.buf, C_mat.off, B * q * n * 4u},
        };
        if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

        bm_ctrl_mode eff = ctx->mode;
        if (eff == BM_CTRL_AUTO) {
            if (has_priv) eff = BM_CTRL_GPU;
            else if (B >= 32u && n >= 8u) eff = BM_CTRL_HETERO;
            else eff = BM_CTRL_CPU;
        }
        if (eff == BM_CTRL_CPU) {
            return bm_cpu_ctrl_balred_f32(
                (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                (const float *)shared_ptr(C_mat), (float *)shared_ptr(Ar_out),
                (float *)shared_ptr(Br_out), (float *)shared_ptr(Cr_out),
                (float *)shared_ptr(hsv_out), params, info);
        }

        uint64_t key = ctrl_shape_key(
            HOP_BALRED, B, ((uint64_t)n << 16) | ((uint64_t)p << 8) | q,
            ((uint64_t)r << 8) | (uint64_t)params->kind,
            hsv_out.buf != NULL ? 1ull : 0ull);

        int is_probe = 0, has_override = 0;
        if (eff == BM_CTRL_HETERO) {
            double frac = hetero_choose_frac(ctx, HOP_BALRED, key, 0.72, &is_probe, &has_override);
            if (frac <= 0.0 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_balred_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(C_mat), (float *)shared_ptr(Ar_out),
                    (float *)shared_ptr(Br_out), (float *)shared_ptr(Cr_out),
                    (float *)shared_ptr(hsv_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_BALRED, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }
            ctrl_out_stride prim[4] = {
                {Ar_out, (uint64_t)r * r * 4ull},
                {Br_out, (uint64_t)r * p * 4ull},
                {Cr_out, (uint64_t)q * r * 4ull},
                {hsv_out, hsv_out.buf != NULL ? (uint64_t)n * 4ull : 0ull},
            };
            uint32_t split = choose_aligned_split_multi(params->batch, frac, prim, 4u);
            if (split == 0u && frac < 0.5 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_balred_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(C_mat), (float *)shared_ptr(Ar_out),
                    (float *)shared_ptr(Br_out), (float *)shared_ptr(Cr_out),
                    (float *)shared_ptr(hsv_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_BALRED, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }
            if (split > 0u && split < params->batch) {
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmCtrlScratch *sc = nil;
                bm_ctrl_buf no_sum = {NULL, 0u};
                st = encode_balred_internal(ctx, cb, A, B_mat, C_mat, Ar_out,
                                            Br_out, Cr_out, hsv_out, no_sum,
                                            params, 0u, split, info != NULL, &sc);
                if (st != BM_OK) return st;
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                uint32_t cit = 0u;
                double cs = 0.0, csc = 0.0, css = 0.0, cpk = 0.0;
                bm_status cst = bm_ctrl_cpu_balred_range(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(C_mat), (float *)shared_ptr(Ar_out),
                    (float *)shared_ptr(Br_out), (float *)shared_ptr(Cr_out),
                    (float *)shared_ptr(hsv_out), params, split, params->batch,
                    &cit, &cs, &csc, &css, &cpk);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe != 0, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, HOP_BALRED, key, split, params->batch - split,
                                  gpu_ns + 40000.0, (double)(tc1 - tc0),
                                  (double)(tw1 - tw0), 0.72);
                }
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = params->batch - split;
                    info->iterations = stat.max_iters > cit ? stat.max_iters : cit;
                    info->counts[0] = params->batch;
                    info->total_value = (double)stat.total + cs;
                    info->output_peak = (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->aux_value = info->output_peak;
                    info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, csc, css, B * r * r);
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmCtrlScratch *sc = nil;
        bm_ctrl_buf no_sum = {NULL, 0u};
        st = encode_balred_internal(ctx, cb, A, B_mat, C_mat, Ar_out, Br_out,
                                    Cr_out, hsv_out, no_sum, params, 0u,
                                    params->batch, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_CTRL_HETERO && is_probe != 0) {
            hetero_record(ctx, HOP_BALRED, key, params->batch, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.72);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->batch;
            info->iterations = stat.max_iters;
            info->counts[0] = params->batch;
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_peak = (double)stat.peak;
            info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, 0.0, 0.0, B * r * r);
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 5. Synchronous Zonotope Reachability with BM_CTRL_HETERO batch split
bm_status bm_gpu_ctrl_zonotope_reach_f32(
    bm_gpu_ctrl *ctx, bm_ctrl_buf A, bm_ctrl_buf B_mat, bm_ctrl_buf c0,
    bm_ctrl_buf G0, bm_ctrl_buf cu, bm_ctrl_buf Gu, bm_ctrl_buf cw,
    bm_ctrl_buf Gw, bm_ctrl_buf H_mat, bm_ctrl_buf h_vec, bm_ctrl_buf c_out,
    bm_ctrl_buf G_out, bm_ctrl_buf margin_out, bm_ctrl_buf safe_out,
    const bm_ctrl_zonotope_params *params, bm_ctrl_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_ctrl_zonotope_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_ctrl_buf active[14] = {
            A, B_mat, c0, G0, cu, Gu, cw, Gw, H_mat, h_vec,
            c_out, G_out, margin_out, safe_out,
        };
        int has_priv = any_private_bufs(active, 14u);
        if ((ctx->mode == BM_CTRL_CPU || ctx->mode == BM_CTRL_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }
        if (params->m > 0u && B_mat.buf == NULL) return BM_ERR_ARG;
        if (params->m == 0u && (B_mat.buf != NULL || cu.buf != NULL || Gu.buf != NULL)) return BM_ERR_ARG;
        if (params->gu > 0u && Gu.buf == NULL) return BM_ERR_ARG;
        if (params->gu == 0u && Gu.buf != NULL) return BM_ERR_ARG;
        if (params->gw > 0u && Gw.buf == NULL) return BM_ERR_ARG;
        if (params->gw == 0u && Gw.buf != NULL) return BM_ERR_ARG;
        if (params->n_halfspaces > 0u && (H_mat.buf == NULL || h_vec.buf == NULL)) return BM_ERR_ARG;
        if (params->n_halfspaces == 0u &&
            (H_mat.buf != NULL || h_vec.buf != NULL || margin_out.buf != NULL || safe_out.buf != NULL)) {
            return BM_ERR_ARG;
        }

        const size_t B = params->batch, T = params->horizon, n = params->n, m = params->m;
        const size_t g0 = params->g0, gu = params->gu, gw = params->gw;
        const size_t mg = params->max_gens, nh = params->n_halfspaces;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)A.buf, A.off, B * n * n * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)c0.buf, c0.off, B * n * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)G0.buf, G0.off, B * n * g0 * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)c_out.buf, c_out.off, B * (T + 1u) * n * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)G_out.buf, G_out.off, B * (T + 1u) * n * mg * 4u)) {
            return BM_ERR_ARG;
        }
        if (B_mat.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, B * n * m * 4u)) return BM_ERR_ARG;
        if (cu.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)cu.buf, cu.off, B * m * 4u)) return BM_ERR_ARG;
        if (Gu.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)Gu.buf, Gu.off, B * m * gu * 4u)) return BM_ERR_ARG;
        if (cw.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)cw.buf, cw.off, B * n * 4u)) return BM_ERR_ARG;
        if (Gw.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)Gw.buf, Gw.off, B * n * gw * 4u)) return BM_ERR_ARG;
        if (H_mat.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)H_mat.buf, H_mat.off, B * nh * n * 4u)) return BM_ERR_ARG;
        if (h_vec.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)h_vec.buf, h_vec.off, B * nh * 4u)) return BM_ERR_ARG;
        if (margin_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)margin_out.buf, margin_out.off, B * (T + 1u) * nh * 4u)) return BM_ERR_ARG;
        if (safe_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)safe_out.buf, safe_out.off, B * 4u)) return BM_ERR_ARG;

        ctrl_mtl_range outs[4] = {
            {(__bridge id<MTLBuffer>)c_out.buf, c_out.off, B * (T + 1u) * n * 4u},
            {(__bridge id<MTLBuffer>)G_out.buf, G_out.off, B * (T + 1u) * n * mg * 4u},
            {(__bridge id<MTLBuffer>)margin_out.buf, margin_out.off, margin_out.buf != NULL ? B * (T + 1u) * nh * 4u : 0u},
            {(__bridge id<MTLBuffer>)safe_out.buf, safe_out.off, safe_out.buf != NULL ? B * 4u : 0u},
        };
        ctrl_mtl_range ins[10] = {
            {(__bridge id<MTLBuffer>)A.buf, A.off, B * n * n * 4u},
            {(__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, B_mat.buf != NULL ? B * n * m * 4u : 0u},
            {(__bridge id<MTLBuffer>)c0.buf, c0.off, B * n * 4u},
            {(__bridge id<MTLBuffer>)G0.buf, G0.off, B * n * g0 * 4u},
            {(__bridge id<MTLBuffer>)cu.buf, cu.off, cu.buf != NULL ? B * m * 4u : 0u},
            {(__bridge id<MTLBuffer>)Gu.buf, Gu.off, Gu.buf != NULL ? B * m * gu * 4u : 0u},
            {(__bridge id<MTLBuffer>)cw.buf, cw.off, cw.buf != NULL ? B * n * 4u : 0u},
            {(__bridge id<MTLBuffer>)Gw.buf, Gw.off, Gw.buf != NULL ? B * n * gw * 4u : 0u},
            {(__bridge id<MTLBuffer>)H_mat.buf, H_mat.off, H_mat.buf != NULL ? B * nh * n * 4u : 0u},
            {(__bridge id<MTLBuffer>)h_vec.buf, h_vec.off, h_vec.buf != NULL ? B * nh * 4u : 0u},
        };
        if (check_mtl_overlaps(outs, 4u, ins, 10u)) return BM_ERR_ARG;

        bm_ctrl_mode eff = ctx->mode;
        if (eff == BM_CTRL_AUTO) {
            if (has_priv) eff = BM_CTRL_GPU;
            else if (B >= 64u) eff = BM_CTRL_HETERO;
            else eff = BM_CTRL_CPU;
        }
        if (eff == BM_CTRL_CPU) {
            return bm_cpu_ctrl_zonotope_reach_f32(
                (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                (const float *)shared_ptr(c0), (const float *)shared_ptr(G0),
                (const float *)shared_ptr(cu), (const float *)shared_ptr(Gu),
                (const float *)shared_ptr(cw), (const float *)shared_ptr(Gw),
                (const float *)shared_ptr(H_mat), (const float *)shared_ptr(h_vec),
                (float *)shared_ptr(c_out), (float *)shared_ptr(G_out),
                (float *)shared_ptr(margin_out), (uint32_t *)shared_ptr(safe_out),
                params, info);
        }

        uint64_t key = ctrl_shape_key(
            HOP_ZONO, B, ((uint64_t)T << 16) | ((uint64_t)n << 8) | m,
            ((uint64_t)mg << 16) | ((uint64_t)gu << 8) | gw, (uint64_t)nh);

        int is_probe = 0, has_override = 0;
        if (eff == BM_CTRL_HETERO) {
            double frac = hetero_choose_frac(ctx, HOP_ZONO, key, 0.72, &is_probe, &has_override);
            if (frac <= 0.0 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_zonotope_reach_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(c0), (const float *)shared_ptr(G0),
                    (const float *)shared_ptr(cu), (const float *)shared_ptr(Gu),
                    (const float *)shared_ptr(cw), (const float *)shared_ptr(Gw),
                    (const float *)shared_ptr(H_mat), (const float *)shared_ptr(h_vec),
                    (float *)shared_ptr(c_out), (float *)shared_ptr(G_out),
                    (float *)shared_ptr(margin_out), (uint32_t *)shared_ptr(safe_out),
                    params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_ZONO, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }
            ctrl_out_stride prim[3] = {
                {c_out, (uint64_t)(T + 1u) * n * 4ull},
                {G_out, (uint64_t)(T + 1u) * n * mg * 4ull},
                {margin_out, margin_out.buf != NULL ? (uint64_t)(T + 1u) * nh * 4ull : 0ull},
            };
            uint32_t split = choose_aligned_split_multi(params->batch, frac, prim, 3u);
            if (split == 0u && frac < 0.5 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_zonotope_reach_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(c0), (const float *)shared_ptr(G0),
                    (const float *)shared_ptr(cu), (const float *)shared_ptr(Gu),
                    (const float *)shared_ptr(cw), (const float *)shared_ptr(Gw),
                    (const float *)shared_ptr(H_mat), (const float *)shared_ptr(h_vec),
                    (float *)shared_ptr(c_out), (float *)shared_ptr(G_out),
                    (float *)shared_ptr(margin_out), (uint32_t *)shared_ptr(safe_out),
                    params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_ZONO, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }
            if (split > 0u && split < params->batch) {
                uint32_t cpu_n = params->batch - split;
                uint32_t *safe_stage = NULL;
                if (safe_out.buf != NULL) {
                    safe_stage = (uint32_t *)malloc((size_t)params->batch * sizeof(uint32_t));
                    if (safe_stage == NULL) return BM_ERR_MEMORY;
                }
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) { free(safe_stage); return BM_ERR_METAL; }
                BmCtrlScratch *sc = nil;
                bm_ctrl_buf no_sum = {NULL, 0u};
                st = encode_zono_internal(
                    ctx, cb, A, B_mat, c0, G0, cu, Gu, cw, Gw, H_mat, h_vec,
                    c_out, G_out, margin_out, safe_out, no_sum, params, 0u,
                    split, info != NULL, &sc);
                if (st != BM_OK) { free(safe_stage); return st; }
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                uint32_t csafe = 0u;
                double cs = 0.0, csc = 0.0, css = 0.0, cpk = 0.0;
                bm_status cst = bm_ctrl_cpu_zonotope_range(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(c0), (const float *)shared_ptr(G0),
                    (const float *)shared_ptr(cu), (const float *)shared_ptr(Gu),
                    (const float *)shared_ptr(cw), (const float *)shared_ptr(Gw),
                    (const float *)shared_ptr(H_mat), (const float *)shared_ptr(h_vec),
                    (float *)shared_ptr(c_out), (float *)shared_ptr(G_out),
                    (float *)shared_ptr(margin_out), safe_stage, params, split,
                    params->batch, &csafe, &cs, &csc, &css, &cpk);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe != 0, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];

                if (wst == BM_OK && cst == BM_OK && flags_to_status(stat.status_flags) == BM_OK) {
                    if (safe_stage != NULL) {
                        memcpy((uint32_t *)shared_ptr(safe_out) + split, safe_stage + split,
                               (size_t)cpu_n * sizeof(uint32_t));
                    }
                }
                free(safe_stage);
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, HOP_ZONO, key, split, cpu_n,
                                  gpu_ns + 40000.0, (double)(tc1 - tc0),
                                  (double)(tw1 - tw0), 0.72);
                }
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = cpu_n;
                    info->iterations = params->horizon;
                    info->counts[0] = params->batch;
                    info->counts[1] = stat.counts[1] + csafe;
                    info->total_value = (double)stat.total + cs;
                    info->output_peak = (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->aux_value = info->output_peak;
                    info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, csc, css, B * (T + 1u) * n);
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmCtrlScratch *sc = nil;
        bm_ctrl_buf no_sum = {NULL, 0u};
        st = encode_zono_internal(
            ctx, cb, A, B_mat, c0, G0, cu, Gu, cw, Gw, H_mat, h_vec, c_out,
            G_out, margin_out, safe_out, no_sum, params, 0u, params->batch,
            info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_CTRL_HETERO && is_probe != 0) {
            hetero_record(ctx, HOP_ZONO, key, params->batch, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.72);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->batch;
            info->iterations = params->horizon;
            info->counts[0] = params->batch;
            info->counts[1] = stat.counts[1];
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_peak = (double)stat.peak;
            info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, 0.0, 0.0, B * (T + 1u) * n);
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 6. Synchronous Bit-Identical MPPI with BM_CTRL_HETERO batch split
bm_status bm_gpu_ctrl_mppi_f32(
    bm_gpu_ctrl *ctx, bm_ctrl_buf A, bm_ctrl_buf B_mat, bm_ctrl_buf c_drift,
    bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf Qf, bm_ctrl_buf x0,
    bm_ctrl_buf x_ref, bm_ctrl_buf u_nom, bm_ctrl_buf u_min, bm_ctrl_buf u_max,
    bm_ctrl_buf obstacles, bm_ctrl_buf U_out, bm_ctrl_buf X_out,
    bm_ctrl_buf cost_out, const bm_ctrl_mppi_params *params, bm_ctrl_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_ctrl_mppi_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_ctrl_buf active[15] = {
            A, B_mat, c_drift, Q, R, Qf, x0, x_ref, u_nom, u_min, u_max,
            obstacles, U_out, X_out, cost_out,
        };
        int has_priv = any_private_bufs(active, 15u);
        if ((ctx->mode == BM_CTRL_CPU || ctx->mode == BM_CTRL_HETERO) && has_priv) {
            return BM_ERR_ARG;
        }
        if (params->n_obstacles > 0u && obstacles.buf == NULL) return BM_ERR_ARG;
        if (params->n_obstacles == 0u && obstacles.buf != NULL) return BM_ERR_ARG;

        const size_t B = params->batch, T = params->horizon, n = params->n, m = params->m;
        const size_t nobs = params->n_obstacles;
        const size_t nn_b = B * n * n * 4u, nm_b = B * n * m * 4u, mm_b = B * m * m * 4u;
        const size_t tn_b = B * T * n * 4u, tm_b = B * T * m * 4u;
        const size_t xsz_b = B * (T + 1u) * n * 4u;

        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)A.buf, A.off, nn_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, nm_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)Q.buf, Q.off, nn_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)R.buf, R.off, mm_b) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)x0.buf, x0.off, B * n * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)U_out.buf, U_out.off, tm_b)) {
            return BM_ERR_ARG;
        }
        if (c_drift.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)c_drift.buf, c_drift.off, tn_b)) return BM_ERR_ARG;
        if (Qf.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)Qf.buf, Qf.off, nn_b)) return BM_ERR_ARG;
        if (x_ref.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)x_ref.buf, x_ref.off, xsz_b)) return BM_ERR_ARG;
        if (u_nom.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)u_nom.buf, u_nom.off, tm_b)) return BM_ERR_ARG;
        if (u_min.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)u_min.buf, u_min.off, B * m * 4u)) return BM_ERR_ARG;
        if (u_max.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)u_max.buf, u_max.off, B * m * 4u)) return BM_ERR_ARG;
        if (obstacles.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)obstacles.buf, obstacles.off, B * nobs * 16u)) return BM_ERR_ARG;
        if (X_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)X_out.buf, X_out.off, xsz_b)) return BM_ERR_ARG;
        if (cost_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)cost_out.buf, cost_out.off, B * 4u)) return BM_ERR_ARG;

        ctrl_mtl_range outs[3] = {
            {(__bridge id<MTLBuffer>)U_out.buf, U_out.off, tm_b},
            {(__bridge id<MTLBuffer>)X_out.buf, X_out.off, X_out.buf != NULL ? xsz_b : 0u},
            {(__bridge id<MTLBuffer>)cost_out.buf, cost_out.off, cost_out.buf != NULL ? B * 4u : 0u},
        };
        ctrl_mtl_range ins[12] = {
            {(__bridge id<MTLBuffer>)A.buf, A.off, nn_b},
            {(__bridge id<MTLBuffer>)B_mat.buf, B_mat.off, nm_b},
            {(__bridge id<MTLBuffer>)c_drift.buf, c_drift.off, c_drift.buf != NULL ? tn_b : 0u},
            {(__bridge id<MTLBuffer>)Q.buf, Q.off, nn_b},
            {(__bridge id<MTLBuffer>)R.buf, R.off, mm_b},
            {(__bridge id<MTLBuffer>)Qf.buf, Qf.off, Qf.buf != NULL ? nn_b : 0u},
            {(__bridge id<MTLBuffer>)x0.buf, x0.off, B * n * 4u},
            {(__bridge id<MTLBuffer>)x_ref.buf, x_ref.off, x_ref.buf != NULL ? xsz_b : 0u},
            {(__bridge id<MTLBuffer>)u_nom.buf, u_nom.off, u_nom.buf != NULL ? tm_b : 0u},
            {(__bridge id<MTLBuffer>)u_min.buf, u_min.off, u_min.buf != NULL ? B * m * 4u : 0u},
            {(__bridge id<MTLBuffer>)u_max.buf, u_max.off, u_max.buf != NULL ? B * m * 4u : 0u},
            {(__bridge id<MTLBuffer>)obstacles.buf, obstacles.off, obstacles.buf != NULL ? B * nobs * 16u : 0u},
        };
        if (check_mtl_overlaps(outs, 3u, ins, 12u)) return BM_ERR_ARG;

        bm_ctrl_mode eff = ctx->mode;
        if (eff == BM_CTRL_AUTO) {
            if (has_priv) eff = BM_CTRL_GPU;
            else if (B >= 8u && (uint64_t)B * params->n_samples * T >= 65536ull) eff = BM_CTRL_HETERO;
            else if ((uint64_t)B * params->n_samples * T >= 32768ull) eff = BM_CTRL_GPU;
            else eff = BM_CTRL_CPU;
        }
        if (eff == BM_CTRL_CPU) {
            return bm_cpu_ctrl_mppi_f32(
                (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                (const float *)shared_ptr(c_drift), (const float *)shared_ptr(Q),
                (const float *)shared_ptr(R), (const float *)shared_ptr(Qf),
                (const float *)shared_ptr(x0), (const float *)shared_ptr(x_ref),
                (const float *)shared_ptr(u_nom), (const float *)shared_ptr(u_min),
                (const float *)shared_ptr(u_max), (const float *)shared_ptr(obstacles),
                (float *)shared_ptr(U_out), (float *)shared_ptr(X_out),
                (float *)shared_ptr(cost_out), params, info);
        }

        uint64_t key = ctrl_shape_key(
            HOP_MPPI, B, params->n_samples,
            ((uint64_t)T << 16) | ((uint64_t)n << 8) | m,
            ((uint64_t)nobs << 8) | (params->n_iters == 0u ? 1ull : params->n_iters));

        int is_probe = 0, has_override = 0;
        if (eff == BM_CTRL_HETERO) {
            double frac = hetero_choose_frac(ctx, HOP_MPPI, key, 0.78, &is_probe, &has_override);
            if (frac <= 0.0 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_mppi_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(c_drift), (const float *)shared_ptr(Q),
                    (const float *)shared_ptr(R), (const float *)shared_ptr(Qf),
                    (const float *)shared_ptr(x0), (const float *)shared_ptr(x_ref),
                    (const float *)shared_ptr(u_nom), (const float *)shared_ptr(u_min),
                    (const float *)shared_ptr(u_max), (const float *)shared_ptr(obstacles),
                    (float *)shared_ptr(U_out), (float *)shared_ptr(X_out),
                    (float *)shared_ptr(cost_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_MPPI, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.78);
                }
                return st;
            }
            ctrl_out_stride prim[2] = {
                {U_out, (uint64_t)T * m * 4ull},
                {X_out, X_out.buf != NULL ? (uint64_t)(T + 1u) * n * 4ull : 0ull},
            };
            uint32_t split = choose_aligned_split_multi(params->batch, frac, prim, 2u);
            if (split == 0u && frac < 0.5 && has_override == 0) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_ctrl_mppi_f32(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(c_drift), (const float *)shared_ptr(Q),
                    (const float *)shared_ptr(R), (const float *)shared_ptr(Qf),
                    (const float *)shared_ptr(x0), (const float *)shared_ptr(x_ref),
                    (const float *)shared_ptr(u_nom), (const float *)shared_ptr(u_min),
                    (const float *)shared_ptr(u_max), (const float *)shared_ptr(obstacles),
                    (float *)shared_ptr(U_out), (float *)shared_ptr(X_out),
                    (float *)shared_ptr(cost_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK && is_probe != 0) {
                    hetero_record(ctx, HOP_MPPI, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.78);
                }
                return st;
            }
            if (split > 0u && split < params->batch) {
                uint32_t cpu_n = params->batch - split;
                float *cost_stage = NULL;
                if (cost_out.buf != NULL) {
                    cost_stage = (float *)malloc((size_t)params->batch * sizeof(float));
                    if (cost_stage == NULL) return BM_ERR_MEMORY;
                }
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) { free(cost_stage); return BM_ERR_METAL; }
                BmCtrlScratch *sc = nil;
                bm_ctrl_buf no_sum = {NULL, 0u};
                st = encode_mppi_internal(
                    ctx, cb, A, B_mat, c_drift, Q, R, Qf, x0, x_ref, u_nom,
                    u_min, u_max, obstacles, U_out, X_out, cost_out, no_sum,
                    params, 0u, split, info != NULL, &sc);
                if (st != BM_OK) { free(cost_stage); return st; }
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                double cs = 0.0, csc = 0.0, css = 0.0, cpk = 0.0;
                bm_status cst = bm_ctrl_cpu_mppi_range(
                    (const float *)shared_ptr(A), (const float *)shared_ptr(B_mat),
                    (const float *)shared_ptr(c_drift), (const float *)shared_ptr(Q),
                    (const float *)shared_ptr(R), (const float *)shared_ptr(Qf),
                    (const float *)shared_ptr(x0), (const float *)shared_ptr(x_ref),
                    (const float *)shared_ptr(u_nom), (const float *)shared_ptr(u_min),
                    (const float *)shared_ptr(u_max), (const float *)shared_ptr(obstacles),
                    (float *)shared_ptr(U_out), (float *)shared_ptr(X_out),
                    cost_stage, params, split, params->batch, &cs, &csc, &css, &cpk);
                uint64_t tc1 = bm_cpu_now_ns();

                double gpu_ns = 0.0;
                bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe != 0, &gpu_ns);
                uint64_t tw1 = bm_cpu_now_ns();
                CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];

                if (wst == BM_OK && cst == BM_OK && flags_to_status(stat.status_flags) == BM_OK) {
                    if (cost_stage != NULL) {
                        memcpy((float *)shared_ptr(cost_out) + split, cost_stage + split,
                               (size_t)cpu_n * sizeof(float));
                    }
                }
                free(cost_stage);
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                if (is_probe != 0 && gpu_ns > 0.0) {
                    hetero_record(ctx, HOP_MPPI, key, split, cpu_n,
                                  gpu_ns + 40000.0, (double)(tc1 - tc0),
                                  (double)(tw1 - tw0), 0.78);
                }
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = cpu_n;
                    info->iterations = params->n_iters == 0u ? 1u : params->n_iters;
                    info->counts[0] = params->batch;
                    info->counts[1] = params->n_samples;
                    info->total_value = (double)stat.total + cs;
                    info->output_peak = (double)stat.peak > cpk ? (double)stat.peak : cpk;
                    info->aux_value = info->output_peak;
                    info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, csc, css, B * T * m);
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmCtrlScratch *sc = nil;
        bm_ctrl_buf no_sum = {NULL, 0u};
        st = encode_mppi_internal(
            ctx, cb, A, B_mat, c_drift, Q, R, Qf, x0, x_ref, u_nom, u_min,
            u_max, obstacles, U_out, X_out, cost_out, no_sum, params, 0u,
            params->batch, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        CtrlStatHost stat = *(const CtrlStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_CTRL_HETERO && is_probe != 0) {
            hetero_record(ctx, HOP_MPPI, key, params->batch, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.78);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->batch;
            info->iterations = params->n_iters == 0u ? 1u : params->n_iters;
            info->counts[0] = params->batch;
            info->counts[1] = params->n_samples;
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_peak = (double)stat.peak;
            info->output_rms = merge_ssq_rms(stat.ssq.sc, stat.ssq.ss, 0.0, 0.0, B * T * m);
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}
