// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/opt.h>
#include <baremetal/timing.h>

// Hidden CPU range helpers defined in src/cpu_opt.c for zero-copy whole-machine
// unified-memory execution.
__attribute__((visibility("hidden"))) bm_status bm_cpu_opt_qp_admm_range(
    const bm_opt_qp_desc *desc, const float *P, const float *q, const float *A,
    const float *l, const float *u, const float *lb, const float *ub,
    float *x_out, float *y_out, bm_opt_qp_info *info_out, uint32_t b_start,
    uint32_t b_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_opt_kalman_filter_range(
    const bm_opt_kalman_desc *desc, const float *F, const float *G,
    const float *H, const float *Q, const float *R, const float *x0,
    const float *P0, const float *Y, const float *U, float *x_filt,
    float *P_out, float *loglik_out, uint32_t b_start, uint32_t b_end,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_opt_kalman_smooth_range(
    const bm_opt_kalman_desc *desc, const float *F, const float *G,
    const float *H, const float *Q, const float *R, const float *x0,
    const float *P0, const float *Y, const float *U, float *x_smooth,
    float *P_out, float *loglik_out, uint32_t b_start, uint32_t b_end,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_opt_nnls_f32_cols(
    const bm_opt_nnls_desc *desc, const float *A, const float *B, float *X_out,
    size_t out_ld, uint32_t c_start, uint32_t c_end, bm_opt_nnls_info *info_out,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_opt_lbfgsb_objgrad_range_f32(const bm_opt_lbfgsb_desc *desc,
                                    const float *X, const float *y,
                                    const float *x, uint32_t i_start,
                                    uint32_t i_end, double *f_sum_out,
                                    double *g_sum_out, uint32_t threads);

#define OPT_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define OPT_HETERO_RATE_WEIGHT 0.5
#define OPT_HETERO_SNAP_RATIO 1.35
#define OPT_HETERO_OH_CAP_NS 2000000ull
#define OPT_HETERO_HYSTERESIS 0.015
#define OPT_HETERO_MIN_FRAC 0.35
#define OPT_HETERO_MAX_FRAC 0.96

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_opt_mode m)
{
    return m >= BM_OPT_AUTO && m <= BM_OPT_HETERO;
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

static inline int bufs_partial_overlap(id<MTLBuffer> a, size_t a_off,
                                       size_t a_len, id<MTLBuffer> b,
                                       size_t b_off, size_t b_len)
{
    if (a == b && a_off == b_off) {
        return 0;
    }
    return bufs_overlap(a, a_off, a_len, b, b_off, b_len);
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)(s * 1e9 + 0.5) : 0ull;
}

static inline int pso_supports_tg(id<MTLComputePipelineState> pso, uint32_t want)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= want;
}

static inline size_t align256(size_t v)
{
    return (v + 255u) & ~(size_t)255u;
}

// ---------------------------------------------------------------------------
// Shared Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_kalman_params {
    uint32_t batch;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t steps;
    uint32_t n;
    uint32_t m;
    uint32_t p;
    uint32_t shared_model;
    uint32_t joseph_form;
    uint32_t store_all_P;
    uint32_t has_P_out;
    uint32_t has_ll_out;
    uint32_t do_smooth;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_kalman_params;

typedef struct gpu_qp_params {
    uint32_t batch;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t n;
    uint32_t m;
    uint32_t shared_pa;
    uint32_t max_iters;
    uint32_t check_interval;
    uint32_t adaptive_rho;
    uint32_t has_lb;
    uint32_t has_ub;
    uint32_t has_y_out;
    float rho;
    float sigma;
    float alpha;
    float eps_abs;
    float eps_rel;
    uint32_t pad0;
} gpu_qp_params;

typedef struct gpu_nnls_params {
    uint32_t m;
    uint32_t n;
    uint32_t k_rhs;
    uint32_t c_start;
    uint32_t c_end;
    uint32_t max_iters;
    float tol;
    uint32_t pad0;
} gpu_nnls_params;

typedef struct gpu_lbfgsb_params {
    uint32_t objective;
    uint32_t n_samples;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t dim;
    uint32_t history;
    uint32_t max_iters;
    uint32_t num_tgs;
    uint32_t has_lb;
    uint32_t has_ub;
    uint32_t has_x_init;
    uint32_t summary_mode; // 0=none, 1=public 4 floats, 2=internal 6 floats
    uint32_t step_mode; // 0=init, 1=first_eval, 2=trial, 3=finalize
    uint32_t check_ls;
    float l2_reg;
    float delta;
    float gtol;
    float ftol;
} gpu_lbfgsb_params;

// ---------------------------------------------------------------------------
// Metal Shader Library 1: Threadgroup-Resident Kalman/RTS & Single-CB ADMM QP
// ---------------------------------------------------------------------------

static NSString *opt_kalman_qp_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "struct KalmanP {\n"
        "    uint batch, b_start, b_end, steps;\n"
        "    uint n, m, p, shared_model;\n"
        "    uint joseph_form, store_all_P, has_P_out, has_ll_out;\n"
        "    uint do_smooth, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct QpP {\n"
        "    uint batch, b_start, b_end, n;\n"
        "    uint m, shared_pa, max_iters, check_interval;\n"
        "    uint adaptive_rho, has_lb, has_ub, has_y_out;\n"
        "    float rho, sigma, alpha, eps_abs;\n"
        "    float eps_rel; uint pad0;\n"
        "};\n"
        "\n"
        "// 16x16 named-scalar MMA: C = A * B (1 simdgroup, stride 16)\n"
        "static inline void mma_16x16x16(threadgroup const float *A,\n"
        "                                threadgroup const float *B,\n"
        "                                threadgroup float *C) {\n"
        "    simdgroup_float8x8 a0, a1, b0, b1;\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "    simdgroup_load(a0, A, 16, ulong2(0, 0), false);\n"
        "    simdgroup_load(a1, A, 16, ulong2(0, 8), false);\n"
        "    simdgroup_load(b0, B, 16, ulong2(0, 0), false);\n"
        "    simdgroup_load(b1, B, 16, ulong2(8, 0), false);\n"
        "    simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "    simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "    simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "    simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "    simdgroup_load(a0, A, 16, ulong2(8, 0), false);\n"
        "    simdgroup_load(a1, A, 16, ulong2(8, 8), false);\n"
        "    simdgroup_load(b0, B, 16, ulong2(0, 8), false);\n"
        "    simdgroup_load(b1, B, 16, ulong2(8, 8), false);\n"
        "    simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "    simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "    simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "    simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "    simdgroup_store(c00, C, 16, ulong2(0, 0), false);\n"
        "    simdgroup_store(c01, C, 16, ulong2(8, 0), false);\n"
        "    simdgroup_store(c10, C, 16, ulong2(0, 8), false);\n"
        "    simdgroup_store(c11, C, 16, ulong2(8, 8), false);\n"
        "}\n"
        "\n"
        "// 16x8 = 16x16 * 16x8 (stride A=16, B=8, C=8)\n"
        "static inline void mma_16x8x16(threadgroup const float *A,\n"
        "                               threadgroup const float *B,\n"
        "                               threadgroup float *C) {\n"
        "    simdgroup_float8x8 a0, a1, b0;\n"
        "    simdgroup_float8x8 c0(0.0f), c1(0.0f);\n"
        "    simdgroup_load(a0, A, 16, ulong2(0, 0), false);\n"
        "    simdgroup_load(a1, A, 16, ulong2(0, 8), false);\n"
        "    simdgroup_load(b0, B, 8, ulong2(0, 0), false);\n"
        "    simdgroup_multiply_accumulate(c0, a0, b0, c0);\n"
        "    simdgroup_multiply_accumulate(c1, a1, b0, c1);\n"
        "    simdgroup_load(a0, A, 16, ulong2(8, 0), false);\n"
        "    simdgroup_load(a1, A, 16, ulong2(8, 8), false);\n"
        "    simdgroup_load(b0, B, 8, ulong2(0, 8), false);\n"
        "    simdgroup_multiply_accumulate(c0, a0, b0, c0);\n"
        "    simdgroup_multiply_accumulate(c1, a1, b0, c1);\n"
        "    simdgroup_store(c0, C, 8, ulong2(0, 0), false);\n"
        "    simdgroup_store(c1, C, 8, ulong2(0, 8), false);\n"
        "}\n"
        "\n"
        "// 8x8 = 8x16 * 16x8 (stride A=16, B=8, C=8)\n"
        "static inline void mma_8x8x16(threadgroup const float *A,\n"
        "                              threadgroup const float *B,\n"
        "                              threadgroup float *C) {\n"
        "    simdgroup_float8x8 a0, b0, c0(0.0f);\n"
        "    simdgroup_load(a0, A, 16, ulong2(0, 0), false);\n"
        "    simdgroup_load(b0, B, 8, ulong2(0, 0), false);\n"
        "    simdgroup_multiply_accumulate(c0, a0, b0, c0);\n"
        "    simdgroup_load(a0, A, 16, ulong2(8, 0), false);\n"
        "    simdgroup_load(b0, B, 8, ulong2(0, 8), false);\n"
        "    simdgroup_multiply_accumulate(c0, a0, b0, c0);\n"
        "    simdgroup_store(c0, C, 8, ulong2(0, 0), false);\n"
        "}\n"
        "\n"
        "// 16x16 = 16x8 * 8x16 (stride A=8, B=16, C=16)\n"
        "static inline void mma_16x16x8(threadgroup const float *A,\n"
        "                               threadgroup const float *B,\n"
        "                               threadgroup float *C) {\n"
        "    simdgroup_float8x8 a0, a1, b0, b1;\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "    simdgroup_load(a0, A, 8, ulong2(0, 0), false);\n"
        "    simdgroup_load(a1, A, 8, ulong2(0, 8), false);\n"
        "    simdgroup_load(b0, B, 16, ulong2(0, 0), false);\n"
        "    simdgroup_load(b1, B, 16, ulong2(8, 0), false);\n"
        "    simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "    simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "    simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "    simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "    simdgroup_store(c00, C, 16, ulong2(0, 0), false);\n"
        "    simdgroup_store(c01, C, 16, ulong2(8, 0), false);\n"
        "    simdgroup_store(c10, C, 16, ulong2(0, 8), false);\n"
        "    simdgroup_store(c11, C, 16, ulong2(8, 8), false);\n"
        "}\n"
        "\n"
        "// 16x8 = 16x8 * 8x8 (stride A=8, B=8, C=8)\n"
        "static inline void mma_16x8x8(threadgroup const float *A,\n"
        "                              threadgroup const float *B,\n"
        "                              threadgroup float *C) {\n"
        "    simdgroup_float8x8 a0, a1, b0;\n"
        "    simdgroup_float8x8 c0(0.0f), c1(0.0f);\n"
        "    simdgroup_load(a0, A, 8, ulong2(0, 0), false);\n"
        "    simdgroup_load(a1, A, 8, ulong2(0, 8), false);\n"
        "    simdgroup_load(b0, B, 8, ulong2(0, 0), false);\n"
        "    simdgroup_multiply_accumulate(c0, a0, b0, c0);\n"
        "    simdgroup_multiply_accumulate(c1, a1, b0, c1);\n"
        "    simdgroup_store(c0, C, 8, ulong2(0, 0), false);\n"
        "    simdgroup_store(c1, C, 8, ulong2(0, 8), false);\n"
        "}\n"
        "\n"
        "// Threadgroup-resident Kalman Filter: n <= 16, m <= 8, p == 0 (32T = 1 SG/traj)\n"
        "kernel void kalman_filter_tg16_m8(\n"
        "    constant KalmanP &kp [[buffer(0)]],\n"
        "    device const float *F_all [[buffer(1)]],\n"
        "    device const float *H_all [[buffer(2)]],\n"
        "    device const float *Q_all [[buffer(3)]],\n"
        "    device const float *R_all [[buffer(4)]],\n"
        "    device const float *x0_all [[buffer(5)]],\n"
        "    device const float *P0_all [[buffer(6)]],\n"
        "    device const float *Y_all [[buffer(7)]],\n"
        "    device float *x_out_all [[buffer(8)]],\n"
        "    device float *P_out_all [[buffer(9)]],\n"
        "    device float *ll_out_all [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint b = kp.b_start + tgid;\n"
        "    if (b >= kp.b_end) return;\n"
        "    uint n = kp.n, m = kp.m, T = kp.steps;\n"
        "    uint ms = kp.shared_model ? 0u : b;\n"
        "    device const float *Fg = F_all + (ulong)ms * n * n;\n"
        "    device const float *Hg = H_all + (ulong)ms * m * n;\n"
        "    device const float *Qg = Q_all + (ulong)ms * n * n;\n"
        "    device const float *Rg = R_all + (ulong)ms * m * m;\n"
        "    device const float *x0g = x0_all + (ulong)b * n;\n"
        "    device const float *P0g = P0_all + (ulong)b * n * n;\n"
        "    device const float *Yg = Y_all + (ulong)b * T * m;\n"
        "    device float *xog = x_out_all + (ulong)b * T * n;\n"
        "    device float *Pog = P_out_all + (ulong)b * (kp.store_all_P ? (ulong)T : 1ul) * n * n;\n"
        "\n"
        "    // Register-resident 16x16 MMA Kalman Filter: ONLY 3.47 KiB TG RAM!\n"
        "    threadgroup float sF[256], sT[256], sH[128], sK[128], sS[64];\n"
        "    threadgroup float sx[16], sxp[16], snu[8], sw[8], sInvD[8];\n"
        "\n"
        "    for (uint idx = tid; idx < 256u; idx += 32u) {\n"
        "        uint r = idx >> 4, c = idx & 15u;\n"
        "        sF[idx] = (r < n && c < n) ? Fg[r * n + c] : 0.0f;\n"
        "        sT[idx] = (r < n && c < n) ? 0.5f * (Qg[r * n + c] + Qg[c * n + r]) : 0.0f;\n"
        "    }\n"
        "    for (uint idx = tid; idx < 128u; idx += 32u) {\n"
        "        uint r = idx >> 4, c = idx & 15u;\n"
        "        sH[idx] = (r < m && c < n) ? Hg[r * n + c] : 0.0f;\n"
        "    }\n"
        "    for (uint idx = tid; idx < 64u; idx += 32u) {\n"
        "        uint r = idx >> 3, c = idx & 7u;\n"
        "        sS[idx] = (r < m && c < m) ? 0.5f * (Rg[r * m + c] + Rg[c * m + r]) : 0.0f;\n"
        "    }\n"
        "    if (tid < 16u) sx[tid] = (tid < n) ? x0g[tid] : 0.0f;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Preload F, FT, Q, H, HT, R, P0 into simdgroup_float8x8 registers once!\n"
        "    simdgroup_float8x8 f00, f01, f10, f11, ft00, ft01, ft10, ft11;\n"
        "    simdgroup_float8x8 q00, q01, q10, q11, p00, p01, p10, p11;\n"
        "    simdgroup_float8x8 h0, h1, ht0, ht1, r0;\n"
        "    simdgroup_load(f00, sF, 16, ulong2(0, 0), false);\n"
        "    simdgroup_load(f01, sF, 16, ulong2(8, 0), false);\n"
        "    simdgroup_load(f10, sF, 16, ulong2(0, 8), false);\n"
        "    simdgroup_load(f11, sF, 16, ulong2(8, 8), false);\n"
        "    simdgroup_load(ft00, sF, 16, ulong2(0, 0), true);\n"
        "    simdgroup_load(ft01, sF, 16, ulong2(0, 8), true);\n"
        "    simdgroup_load(ft10, sF, 16, ulong2(8, 0), true);\n"
        "    simdgroup_load(ft11, sF, 16, ulong2(8, 8), true);\n"
        "    simdgroup_load(q00, sT, 16, ulong2(0, 0), false);\n"
        "    simdgroup_load(q01, sT, 16, ulong2(8, 0), false);\n"
        "    simdgroup_load(q10, sT, 16, ulong2(0, 8), false);\n"
        "    simdgroup_load(q11, sT, 16, ulong2(8, 8), false);\n"
        "    simdgroup_load(h0, sH, 16, ulong2(0, 0), false);\n"
        "    simdgroup_load(h1, sH, 16, ulong2(8, 0), false);\n"
        "    simdgroup_load(ht0, sH, 16, ulong2(0, 0), true);\n"
        "    simdgroup_load(ht1, sH, 16, ulong2(8, 0), true);\n"
        "    simdgroup_load(r0, sS, 8, ulong2(0, 0), false);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < 256u; idx += 32u) {\n"
        "        uint r = idx >> 4, c = idx & 15u;\n"
        "        sT[idx] = (r < n && c < n) ? P0g[r * n + c] : 0.0f;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    simdgroup_load(p00, sT, 16, ulong2(0, 0), false);\n"
        "    simdgroup_load(p01, sT, 16, ulong2(8, 0), false);\n"
        "    simdgroup_load(p10, sT, 16, ulong2(0, 8), false);\n"
        "    simdgroup_load(p11, sT, 16, ulong2(8, 8), false);\n"
        "\n"
        "    float ll_hi = 0.0f, ll_lo = 0.0f;\n"
        "    const float ll_c = float(m) * 1.8378770664093455f;\n"
        "\n"
        "    for (uint t = 0u; t < T; t++) {\n"
        "        // 1. Predict x: sxp = sF * sx\n"
        "        if (tid < 16u) {\n"
        "            float acc = 0.0f;\n"
        "            for (uint j = 0u; j < n; j++) acc = fma(sF[tid * 16u + j], sx[j], acc);\n"
        "            sxp[tid] = (tid < n) ? acc : 0.0f;\n"
        "        }\n"
        "        // 2. Register-resident P_pred = F*P*FT + Q, PHt = P_pred*HT, S = H*PHt + R!\n"
        "        simdgroup_float8x8 t00(0.0f), t01(0.0f), t10(0.0f), t11(0.0f);\n"
        "        simdgroup_multiply_accumulate(t00, f00, p00, t00);\n"
        "        simdgroup_multiply_accumulate(t00, f01, p10, t00);\n"
        "        simdgroup_multiply_accumulate(t01, f00, p01, t01);\n"
        "        simdgroup_multiply_accumulate(t01, f01, p11, t01);\n"
        "        simdgroup_multiply_accumulate(t10, f10, p00, t10);\n"
        "        simdgroup_multiply_accumulate(t10, f11, p10, t10);\n"
        "        simdgroup_multiply_accumulate(t11, f10, p01, t11);\n"
        "        simdgroup_multiply_accumulate(t11, f11, p11, t11);\n"
        "        p00 = q00; p01 = q01; p10 = q10; p11 = q11;\n"
        "        simdgroup_multiply_accumulate(p00, t00, ft00, p00);\n"
        "        simdgroup_multiply_accumulate(p00, t01, ft10, p00);\n"
        "        simdgroup_multiply_accumulate(p01, t00, ft01, p01);\n"
        "        simdgroup_multiply_accumulate(p01, t01, ft11, p01);\n"
        "        simdgroup_multiply_accumulate(p10, t10, ft00, p10);\n"
        "        simdgroup_multiply_accumulate(p10, t11, ft10, p10);\n"
        "        simdgroup_multiply_accumulate(p11, t10, ft01, p11);\n"
        "        simdgroup_multiply_accumulate(p11, t11, ft11, p11);\n"
        "\n"
        "        simdgroup_float8x8 k0(0.0f), k1(0.0f), s0 = r0;\n"
        "        simdgroup_multiply_accumulate(k0, p00, ht0, k0);\n"
        "        simdgroup_multiply_accumulate(k0, p01, ht1, k0);\n"
        "        simdgroup_multiply_accumulate(k1, p10, ht0, k1);\n"
        "        simdgroup_multiply_accumulate(k1, p11, ht1, k1);\n"
        "        simdgroup_multiply_accumulate(s0, h0, k0, s0);\n"
        "        simdgroup_multiply_accumulate(s0, h1, k1, s0);\n"
        "        simdgroup_store(k0, sK, 8, ulong2(0, 0), false);\n"
        "        simdgroup_store(k1, sK, 8, ulong2(0, 8), false);\n"
        "        simdgroup_store(s0, sS, 8, ulong2(0, 0), false);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // 3. Innovation nu = y_t - H * xp + register-staged symmetrize sS\n"
        "        if (tid < 8u) {\n"
        "            if (tid < m) {\n"
        "                float acc = 0.0f;\n"
        "                for (uint j = 0u; j < n; j++) acc = fma(sH[tid * 16u + j], sxp[j], acc);\n"
        "                snu[tid] = Yg[(ulong)t * m + tid] - acc;\n"
        "            } else {\n"
        "                snu[tid] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        float sv0, sv1;\n"
        "        {\n"
        "            uint rr0 = tid >> 3, cc0 = tid & 7u;\n"
        "            sv0 = (rr0 < m && cc0 < m) ? (0.5f * (sS[tid] + sS[cc0 * 8u + rr0])) : ((rr0 == cc0) ? 1.0f : 0.0f);\n"
        "            uint idx1 = tid + 32u;\n"
        "            uint rr1 = idx1 >> 3, cc1 = idx1 & 7u;\n"
        "            sv1 = (rr1 < m && cc1 < m) ? (0.5f * (sS[idx1] + sS[cc1 * 8u + rr1])) : ((rr1 == cc1) ? 1.0f : 0.0f);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sS[tid] = sv0;\n"
        "        sS[tid + 32u] = sv1;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // 4. Parallel 8-thread simdgroup Cholesky of sS + cached sInvD\n"
        "        for (uint k = 0u; k < m; k++) {\n"
        "            float lkk = sqrt(max(sS[k * 8u + k], 1e-30f));\n"
        "            float inv_d = 1.0f / lkk;\n"
        "            if (tid == k) { sS[k * 8u + k] = lkk; sInvD[k] = inv_d; }\n"
        "            if (tid > k && tid < m) sS[tid * 8u + k] *= inv_d;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float lik = (tid > k && tid < m) ? sS[tid * 8u + k] : 0.0f;\n"
        "            for (uint j = k + 1u; j < m; j++) {\n"
        "                float ljk = sS[j * 8u + k];\n"
        "                if (tid >= j && tid < m) sS[tid * 8u + j] = fma(-lik, ljk, sS[tid * 8u + j]);\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (kp.has_ll_out != 0u && tid == 0u) {\n"
        "            float log_det = 0.0f, maha = 0.0f;\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                log_det += log(sS[i * 8u + i]);\n"
        "                float w = snu[i];\n"
        "                for (uint k = 0u; k < i; k++) w = fma(-sS[i * 8u + k], sw[k], w);\n"
        "                w *= sInvD[i];\n"
        "                sw[i] = w;\n"
        "                maha = fma(w, w, maha);\n"
        "            }\n"
        "            float inc = -0.5f * (ll_c + 2.0f * log_det + maha);\n"
        "            float s = ll_hi + inc;\n"
        "            float v = s - ll_hi;\n"
        "            ll_lo += (ll_hi - (s - v)) + (inc - v);\n"
        "            ll_hi = s;\n"
        "        }\n"
        "\n"
        "        // 5. Parallel K = PHt * S^{-1} (zero fdiv!) + x update\n"
        "        if (tid < 16u) {\n"
        "            if (tid < n) {\n"
        "                threadgroup float *kr = sK + tid * 8u;\n"
        "                for (uint i = 0u; i < m; i++) {\n"
        "                    float v = kr[i];\n"
        "                    for (uint j = 0u; j < i; j++) v = fma(-sS[i * 8u + j], kr[j], v);\n"
        "                    kr[i] = v * sInvD[i];\n"
        "                }\n"
        "                for (int ii = int(m) - 1; ii >= 0; ii--) {\n"
        "                    uint i = uint(ii);\n"
        "                    float v = kr[i];\n"
        "                    for (uint j = i + 1u; j < m; j++) v = fma(-sS[j * 8u + i], kr[j], v);\n"
        "                    kr[i] = v * sInvD[i];\n"
        "                }\n"
        "                for (uint j = m; j < 8u; j++) kr[j] = 0.0f;\n"
        "                float xnew = sxp[tid];\n"
        "                for (uint j = 0u; j < m; j++) xnew = fma(kr[j], snu[j], xnew);\n"
        "                sx[tid] = xnew;\n"
        "                xog[(ulong)t * n + tid] = xnew;\n"
        "            } else {\n"
        "                for (uint j = 0u; j < 8u; j++) sK[tid * 8u + j] = 0.0f;\n"
        "                sx[tid] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // 6. Register-resident Joseph/Standard covariance update!\n"
        "        simdgroup_float8x8 kt0, kt1;\n"
        "        simdgroup_load(k0, sK, 8, ulong2(0, 0), false);\n"
        "        simdgroup_load(k1, sK, 8, ulong2(0, 8), false);\n"
        "        simdgroup_load(kt0, sK, 8, ulong2(0, 0), true);\n"
        "        simdgroup_load(kt1, sK, 8, ulong2(0, 8), true);\n"
        "        t00 = simdgroup_float8x8(0.0f); t01 = simdgroup_float8x8(0.0f);\n"
        "        t10 = simdgroup_float8x8(0.0f); t11 = simdgroup_float8x8(0.0f);\n"
        "        simdgroup_multiply_accumulate(t00, k0, h0, t00);\n"
        "        simdgroup_multiply_accumulate(t01, k0, h1, t01);\n"
        "        simdgroup_multiply_accumulate(t10, k1, h0, t10);\n"
        "        simdgroup_multiply_accumulate(t11, k1, h1, t11);\n"
        "        simdgroup_store(t00, sT, 16, ulong2(0, 0), false);\n"
        "        simdgroup_store(t01, sT, 16, ulong2(8, 0), false);\n"
        "        simdgroup_store(t10, sT, 16, ulong2(0, 8), false);\n"
        "        simdgroup_store(t11, sT, 16, ulong2(8, 8), false);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < 256u; idx += 32u) {\n"
        "            uint r = idx >> 4, c = idx & 15u;\n"
        "            sT[idx] = (r < n && c < n) ? ((r == c ? 1.0f : 0.0f) - sT[idx]) : 0.0f;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        simdgroup_float8x8 a00, a01, a10, a11;\n"
        "        simdgroup_load(a00, sT, 16, ulong2(0, 0), false);\n"
        "        simdgroup_load(a01, sT, 16, ulong2(8, 0), false);\n"
        "        simdgroup_load(a10, sT, 16, ulong2(0, 8), false);\n"
        "        simdgroup_load(a11, sT, 16, ulong2(8, 8), false);\n"
        "        t00 = simdgroup_float8x8(0.0f); t01 = simdgroup_float8x8(0.0f);\n"
        "        t10 = simdgroup_float8x8(0.0f); t11 = simdgroup_float8x8(0.0f);\n"
        "        simdgroup_multiply_accumulate(t00, a00, p00, t00);\n"
        "        simdgroup_multiply_accumulate(t00, a01, p10, t00);\n"
        "        simdgroup_multiply_accumulate(t01, a00, p01, t01);\n"
        "        simdgroup_multiply_accumulate(t01, a01, p11, t01);\n"
        "        simdgroup_multiply_accumulate(t10, a10, p00, t10);\n"
        "        simdgroup_multiply_accumulate(t10, a11, p10, t10);\n"
        "        simdgroup_multiply_accumulate(t11, a10, p01, t11);\n"
        "        simdgroup_multiply_accumulate(t11, a11, p11, t11);\n"
        "        if (kp.joseph_form != 0u) {\n"
        "            simdgroup_float8x8 at00, at01, at10, at11, kr0(0.0f), kr1(0.0f);\n"
        "            simdgroup_load(at00, sT, 16, ulong2(0, 0), true);\n"
        "            simdgroup_load(at01, sT, 16, ulong2(0, 8), true);\n"
        "            simdgroup_load(at10, sT, 16, ulong2(8, 0), true);\n"
        "            simdgroup_load(at11, sT, 16, ulong2(8, 8), true);\n"
        "            simdgroup_multiply_accumulate(kr0, k0, r0, kr0);\n"
        "            simdgroup_multiply_accumulate(kr1, k1, r0, kr1);\n"
        "            p00 = simdgroup_float8x8(0.0f); p01 = simdgroup_float8x8(0.0f);\n"
        "            p10 = simdgroup_float8x8(0.0f); p11 = simdgroup_float8x8(0.0f);\n"
        "            simdgroup_multiply_accumulate(p00, t00, at00, p00);\n"
        "            simdgroup_multiply_accumulate(p00, t01, at10, p00);\n"
        "            simdgroup_multiply_accumulate(p00, kr0, kt0, p00);\n"
        "            simdgroup_multiply_accumulate(p01, t00, at01, p01);\n"
        "            simdgroup_multiply_accumulate(p01, t01, at11, p01);\n"
        "            simdgroup_multiply_accumulate(p01, kr0, kt1, p01);\n"
        "            simdgroup_multiply_accumulate(p10, t10, at00, p10);\n"
        "            simdgroup_multiply_accumulate(p10, t11, at10, p10);\n"
        "            simdgroup_multiply_accumulate(p10, kr1, kt0, p10);\n"
        "            simdgroup_multiply_accumulate(p11, t10, at01, p11);\n"
        "            simdgroup_multiply_accumulate(p11, t11, at11, p11);\n"
        "            simdgroup_multiply_accumulate(p11, kr1, kt1, p11);\n"
        "        } else {\n"
        "            p00 = t00; p01 = t01; p10 = t10; p11 = t11;\n"
        "        }\n"
        "        // Exact symmetrize every step (or final step) via sT\n"
        "        if (kp.store_all_P != 0u || ((t & 7u) == 7u) || (t + 1u == T)) {\n"
        "            simdgroup_store(p00, sT, 16, ulong2(0, 0), false);\n"
        "            simdgroup_store(p01, sT, 16, ulong2(8, 0), false);\n"
        "            simdgroup_store(p10, sT, 16, ulong2(0, 8), false);\n"
        "            simdgroup_store(p11, sT, 16, ulong2(8, 8), false);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float pv[8];\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                uint idx = u * 32u + tid;\n"
        "                uint r = idx >> 4, c = idx & 15u;\n"
        "                pv[u] = (r < n && c < n) ? 0.5f * (sT[idx] + sT[c * 16u + r]) : 0.0f;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint u = 0u; u < 8u; u++) sT[u * 32u + tid] = pv[u];\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (t + 1u < T) {\n"
        "                simdgroup_load(p00, sT, 16, ulong2(0, 0), false);\n"
        "                simdgroup_load(p01, sT, 16, ulong2(8, 0), false);\n"
        "                simdgroup_load(p10, sT, 16, ulong2(0, 8), false);\n"
        "                simdgroup_load(p11, sT, 16, ulong2(8, 8), false);\n"
        "            }\n"
        "            if (kp.has_P_out != 0u && kp.store_all_P != 0u) {\n"
        "                for (uint idx = tid; idx < n * n; idx += 32u) {\n"
        "                    uint r = idx / n, c = idx - r * n;\n"
        "                    Pog[(ulong)t * n * n + idx] = sT[r * 16u + c];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (kp.has_P_out != 0u && kp.store_all_P == 0u) {\n"
        "        for (uint idx = tid; idx < n * n; idx += 32u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            Pog[idx] = sT[r * 16u + c];\n"
        "        }\n"
        "    }\n"
        "    if (kp.has_ll_out != 0u && tid == 0u) {\n"
        "        ll_out_all[b] = ll_hi + ll_lo;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 4-simdgroup 32x32 MMA helper: each sg owns a 16x16 quadrant (named scalars!)\n"
        "static inline void mma_32x32x32_sg(threadgroup const float *A,\n"
        "                                   threadgroup const float *B,\n"
        "                                   threadgroup float *C, uint sg) {\n"
        "    uint r0 = (sg >> 1) * 16u;\n"
        "    uint c0 = (sg & 1u) * 16u;\n"
        "    simdgroup_float8x8 a0, a1, b0, b1;\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "    for (uint k = 0u; k < 32u; k += 8u) {\n"
        "        simdgroup_load(a0, A, 32, ulong2(k, r0), false);\n"
        "        simdgroup_load(a1, A, 32, ulong2(k, r0 + 8u), false);\n"
        "        simdgroup_load(b0, B, 32, ulong2(c0, k), false);\n"
        "        simdgroup_load(b1, B, 32, ulong2(c0 + 8u, k), false);\n"
        "        simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "        simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "        simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "        simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "    }\n"
        "    simdgroup_store(c00, C, 32, ulong2(c0, r0), false);\n"
        "    simdgroup_store(c01, C, 32, ulong2(c0 + 8u, r0), false);\n"
        "    simdgroup_store(c10, C, 32, ulong2(c0, r0 + 8u), false);\n"
        "    simdgroup_store(c11, C, 32, ulong2(c0 + 8u, r0 + 8u), false);\n"
        "}\n"
        "\n"
        "// 4-simdgroup 32x16 = 32x32 * 32x16\n"
        "static inline void mma_32x16x32_sg(threadgroup const float *A,\n"
        "                                   threadgroup const float *B,\n"
        "                                   threadgroup float *C, uint sg) {\n"
        "    uint r0 = sg * 8u;\n"
        "    simdgroup_float8x8 a0, b0, b1;\n"
        "    simdgroup_float8x8 c0(0.0f), c1(0.0f);\n"
        "    for (uint k = 0u; k < 32u; k += 8u) {\n"
        "        simdgroup_load(a0, A, 32, ulong2(k, r0), false);\n"
        "        simdgroup_load(b0, B, 16, ulong2(0, k), false);\n"
        "        simdgroup_load(b1, B, 16, ulong2(8, k), false);\n"
        "        simdgroup_multiply_accumulate(c0, a0, b0, c0);\n"
        "        simdgroup_multiply_accumulate(c1, a0, b1, c1);\n"
        "    }\n"
        "    simdgroup_store(c0, C, 16, ulong2(0, r0), false);\n"
        "    simdgroup_store(c1, C, 16, ulong2(8, r0), false);\n"
        "}\n"
        "\n"
        "// 4-simdgroup 16x16 = 16x32 * 32x16\n"
        "static inline void mma_16x16x32_sg(threadgroup const float *A,\n"
        "                                   threadgroup const float *B,\n"
        "                                   threadgroup float *C, uint sg) {\n"
        "    uint r0 = (sg >> 1) * 8u;\n"
        "    uint c0 = (sg & 1u) * 8u;\n"
        "    simdgroup_float8x8 a0, b0, acc(0.0f);\n"
        "    for (uint k = 0u; k < 32u; k += 8u) {\n"
        "        simdgroup_load(a0, A, 32, ulong2(k, r0), false);\n"
        "        simdgroup_load(b0, B, 16, ulong2(c0, k), false);\n"
        "        simdgroup_multiply_accumulate(acc, a0, b0, acc);\n"
        "    }\n"
        "    simdgroup_store(acc, C, 16, ulong2(c0, r0), false);\n"
        "}\n"
        "\n"
        "// 4-simdgroup 32x32 = 32x16 * 16x32\n"
        "static inline void mma_32x32x16_sg(threadgroup const float *A,\n"
        "                                   threadgroup const float *B,\n"
        "                                   threadgroup float *C, uint sg) {\n"
        "    uint r0 = (sg >> 1) * 16u;\n"
        "    uint c0 = (sg & 1u) * 16u;\n"
        "    simdgroup_float8x8 a0, a1, b0, b1;\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "    for (uint k = 0u; k < 16u; k += 8u) {\n"
        "        simdgroup_load(a0, A, 16, ulong2(k, r0), false);\n"
        "        simdgroup_load(a1, A, 16, ulong2(k, r0 + 8u), false);\n"
        "        simdgroup_load(b0, B, 32, ulong2(c0, k), false);\n"
        "        simdgroup_load(b1, B, 32, ulong2(c0 + 8u, k), false);\n"
        "        simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "        simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "        simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "        simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "    }\n"
        "    simdgroup_store(c00, C, 32, ulong2(c0, r0), false);\n"
        "    simdgroup_store(c01, C, 32, ulong2(c0 + 8u, r0), false);\n"
        "    simdgroup_store(c10, C, 32, ulong2(c0, r0 + 8u), false);\n"
        "    simdgroup_store(c11, C, 32, ulong2(c0 + 8u, r0 + 8u), false);\n"
        "}\n"
        "\n"
        "// 4-simdgroup 32x16 = 32x16 * 16x16\n"
        "static inline void mma_32x16x16_sg(threadgroup const float *A,\n"
        "                                   threadgroup const float *B,\n"
        "                                   threadgroup float *C, uint sg) {\n"
        "    uint r0 = sg * 8u;\n"
        "    simdgroup_float8x8 a0, b0, b1, c0(0.0f), c1(0.0f);\n"
        "    for (uint k = 0u; k < 16u; k += 8u) {\n"
        "        simdgroup_load(a0, A, 16, ulong2(k, r0), false);\n"
        "        simdgroup_load(b0, B, 16, ulong2(0, k), false);\n"
        "        simdgroup_load(b1, B, 16, ulong2(8, k), false);\n"
        "        simdgroup_multiply_accumulate(c0, a0, b0, c0);\n"
        "        simdgroup_multiply_accumulate(c1, a0, b1, c1);\n"
        "    }\n"
        "    simdgroup_store(c0, C, 16, ulong2(0, r0), false);\n"
        "    simdgroup_store(c1, C, 16, ulong2(8, r0), false);\n"
        "}\n"
        "\n"
        "// Threadgroup-resident Kalman Filter: n <= 32, m <= 16, p == 0 (128T = 4 SG/traj)\n"
        "kernel void kalman_filter_tg32_m16(\n"
        "    constant KalmanP &kp [[buffer(0)]],\n"
        "    device const float *F_all [[buffer(1)]],\n"
        "    device const float *H_all [[buffer(2)]],\n"
        "    device const float *Q_all [[buffer(3)]],\n"
        "    device const float *R_all [[buffer(4)]],\n"
        "    device const float *x0_all [[buffer(5)]],\n"
        "    device const float *P0_all [[buffer(6)]],\n"
        "    device const float *Y_all [[buffer(7)]],\n"
        "    device float *x_out_all [[buffer(8)]],\n"
        "    device float *P_out_all [[buffer(9)]],\n"
        "    device float *ll_out_all [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint b = kp.b_start + tgid;\n"
        "    if (b >= kp.b_end) return;\n"
        "    uint n = kp.n, m = kp.m, T = kp.steps;\n"
        "    uint sg = tid >> 5;\n"
        "    uint ms = kp.shared_model ? 0u : b;\n"
        "    device const float *Fg = F_all + (ulong)ms * n * n;\n"
        "    device const float *Hg = H_all + (ulong)ms * m * n;\n"
        "    device const float *Qg = Q_all + (ulong)ms * n * n;\n"
        "    device const float *Rg = R_all + (ulong)ms * m * m;\n"
        "    device const float *x0g = x0_all + (ulong)b * n;\n"
        "    device const float *P0g = P0_all + (ulong)b * n * n;\n"
        "    device const float *Yg = Y_all + (ulong)b * T * m;\n"
        "    device float *xog = x_out_all + (ulong)b * T * n;\n"
        "    device float *Pog = P_out_all + (ulong)b * (kp.store_all_P ? (ulong)T : 1ul) * n * n;\n"
        "\n"
        "    // High-occupancy 32x32 MMA Kalman Filter: ONLY 14.45 KiB TG RAM (2 TGs/core!)\n"
        "    threadgroup float sP[1024], sT1[1024], sH[512], sK[512], sR[256], sS[256];\n"
        "    threadgroup float sx[32], sxp[32], snu[16], sw[16], sInvD[16];\n"
        "\n"
        "    uint r0_sg = (sg >> 1) * 16u;\n"
        "    uint c0_sg = (sg & 1u) * 16u;\n"
        "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "        uint r = idx >> 5, c = idx & 31u;\n"
        "        sT1[idx] = (r < n && c < n) ? Fg[r * n + c] : 0.0f;\n"
        "        sP[idx] = (r < n && c < n) ? P0g[r * n + c] : 0.0f;\n"
        "    }\n"
        "    for (uint idx = tid; idx < 512u; idx += 128u) {\n"
        "        uint r = idx >> 5, c = idx & 31u;\n"
        "        sH[idx] = (r < m && c < n) ? Hg[r * n + c] : 0.0f;\n"
        "    }\n"
        "    for (uint idx = tid; idx < 256u; idx += 128u) {\n"
        "        uint r = idx >> 4, c = idx & 15u;\n"
        "        sR[idx] = (r < m && c < m) ? 0.5f * (Rg[r * m + c] + Rg[c * m + r]) : 0.0f;\n"
        "    }\n"
        "    if (tid < 32u) sx[tid] = (tid < n) ? x0g[tid] : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Preload this simdgroup's 16x32 slice of F and 32x16 slice of F^T into regs once!\n"
        "    simdgroup_float8x8 f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3;\n"
        "    simdgroup_float8x8 ft0_0, ft0_1, ft0_2, ft0_3, ft1_0, ft1_1, ft1_2, ft1_3;\n"
        "    simdgroup_load(f0_0, sT1, 32, ulong2(0, r0_sg), false);\n"
        "    simdgroup_load(f0_1, sT1, 32, ulong2(8, r0_sg), false);\n"
        "    simdgroup_load(f0_2, sT1, 32, ulong2(16, r0_sg), false);\n"
        "    simdgroup_load(f0_3, sT1, 32, ulong2(24, r0_sg), false);\n"
        "    simdgroup_load(f1_0, sT1, 32, ulong2(0, r0_sg + 8u), false);\n"
        "    simdgroup_load(f1_1, sT1, 32, ulong2(8, r0_sg + 8u), false);\n"
        "    simdgroup_load(f1_2, sT1, 32, ulong2(16, r0_sg + 8u), false);\n"
        "    simdgroup_load(f1_3, sT1, 32, ulong2(24, r0_sg + 8u), false);\n"
        "    simdgroup_load(ft0_0, sT1, 32, ulong2(0, c0_sg), true);\n"
        "    simdgroup_load(ft0_1, sT1, 32, ulong2(8, c0_sg), true);\n"
        "    simdgroup_load(ft0_2, sT1, 32, ulong2(16, c0_sg), true);\n"
        "    simdgroup_load(ft0_3, sT1, 32, ulong2(24, c0_sg), true);\n"
        "    simdgroup_load(ft1_0, sT1, 32, ulong2(0, c0_sg + 8u), true);\n"
        "    simdgroup_load(ft1_1, sT1, 32, ulong2(8, c0_sg + 8u), true);\n"
        "    simdgroup_load(ft1_2, sT1, 32, ulong2(16, c0_sg + 8u), true);\n"
        "    simdgroup_load(ft1_3, sT1, 32, ulong2(24, c0_sg + 8u), true);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float ll_hi = 0.0f, ll_lo = 0.0f;\n"
        "    const float ll_c = float(m) * 1.8378770664093455f;\n"
        "\n"
        "    for (uint t = 0u; t < T; t++) {\n"
        "        // 1. Predict x (Fg is 4 KiB L1D-hot!) + sT1 = F * sP\n"
        "        if (tid < 32u) {\n"
        "            float acc = 0.0f;\n"
        "            if (tid < n) {\n"
        "                device const float *fr = Fg + (ulong)tid * n;\n"
        "                for (uint j = 0u; j < n; j++) acc = fma(fr[j], sx[j], acc);\n"
        "            }\n"
        "            sxp[tid] = acc;\n"
        "        }\n"
        "        {\n"
        "            simdgroup_float8x8 b0, b1, c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "            simdgroup_load(b0, sP, 32, ulong2(c0_sg, 0), false); simdgroup_load(b1, sP, 32, ulong2(c0_sg + 8u, 0), false);\n"
        "            simdgroup_multiply_accumulate(c00, f0_0, b0, c00); simdgroup_multiply_accumulate(c01, f0_0, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c10, f1_0, b0, c10); simdgroup_multiply_accumulate(c11, f1_0, b1, c11);\n"
        "            simdgroup_load(b0, sP, 32, ulong2(c0_sg, 8), false); simdgroup_load(b1, sP, 32, ulong2(c0_sg + 8u, 8), false);\n"
        "            simdgroup_multiply_accumulate(c00, f0_1, b0, c00); simdgroup_multiply_accumulate(c01, f0_1, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c10, f1_1, b0, c10); simdgroup_multiply_accumulate(c11, f1_1, b1, c11);\n"
        "            simdgroup_load(b0, sP, 32, ulong2(c0_sg, 16), false); simdgroup_load(b1, sP, 32, ulong2(c0_sg + 8u, 16), false);\n"
        "            simdgroup_multiply_accumulate(c00, f0_2, b0, c00); simdgroup_multiply_accumulate(c01, f0_2, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c10, f1_2, b0, c10); simdgroup_multiply_accumulate(c11, f1_2, b1, c11);\n"
        "            simdgroup_load(b0, sP, 32, ulong2(c0_sg, 24), false); simdgroup_load(b1, sP, 32, ulong2(c0_sg + 8u, 24), false);\n"
        "            simdgroup_multiply_accumulate(c00, f0_3, b0, c00); simdgroup_multiply_accumulate(c01, f0_3, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c10, f1_3, b0, c10); simdgroup_multiply_accumulate(c11, f1_3, b1, c11);\n"
        "            simdgroup_store(c00, sT1, 32, ulong2(c0_sg, r0_sg), false);\n"
        "            simdgroup_store(c01, sT1, 32, ulong2(c0_sg + 8u, r0_sg), false);\n"
        "            simdgroup_store(c10, sT1, 32, ulong2(c0_sg, r0_sg + 8u), false);\n"
        "            simdgroup_store(c11, sT1, 32, ulong2(c0_sg + 8u, r0_sg + 8u), false);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // 2. sP = sT1 * F^T (in-place via regs -> sP) + Q + symmetrize\n"
        "        {\n"
        "            simdgroup_float8x8 a0, a1, c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "            simdgroup_load(a0, sT1, 32, ulong2(0, r0_sg), false); simdgroup_load(a1, sT1, 32, ulong2(0, r0_sg + 8u), false);\n"
        "            simdgroup_multiply_accumulate(c00, a0, ft0_0, c00); simdgroup_multiply_accumulate(c01, a0, ft1_0, c01);\n"
        "            simdgroup_multiply_accumulate(c10, a1, ft0_0, c10); simdgroup_multiply_accumulate(c11, a1, ft1_0, c11);\n"
        "            simdgroup_load(a0, sT1, 32, ulong2(8, r0_sg), false); simdgroup_load(a1, sT1, 32, ulong2(8, r0_sg + 8u), false);\n"
        "            simdgroup_multiply_accumulate(c00, a0, ft0_1, c00); simdgroup_multiply_accumulate(c01, a0, ft1_1, c01);\n"
        "            simdgroup_multiply_accumulate(c10, a1, ft0_1, c10); simdgroup_multiply_accumulate(c11, a1, ft1_1, c11);\n"
        "            simdgroup_load(a0, sT1, 32, ulong2(16, r0_sg), false); simdgroup_load(a1, sT1, 32, ulong2(16, r0_sg + 8u), false);\n"
        "            simdgroup_multiply_accumulate(c00, a0, ft0_2, c00); simdgroup_multiply_accumulate(c01, a0, ft1_2, c01);\n"
        "            simdgroup_multiply_accumulate(c10, a1, ft0_2, c10); simdgroup_multiply_accumulate(c11, a1, ft1_2, c11);\n"
        "            simdgroup_load(a0, sT1, 32, ulong2(24, r0_sg), false); simdgroup_load(a1, sT1, 32, ulong2(24, r0_sg + 8u), false);\n"
        "            simdgroup_multiply_accumulate(c00, a0, ft0_3, c00); simdgroup_multiply_accumulate(c01, a0, ft1_3, c01);\n"
        "            simdgroup_multiply_accumulate(c10, a1, ft0_3, c10); simdgroup_multiply_accumulate(c11, a1, ft1_3, c11);\n"
        "            simdgroup_store(c00, sP, 32, ulong2(c0_sg, r0_sg), false);\n"
        "            simdgroup_store(c01, sP, 32, ulong2(c0_sg + 8u, r0_sg), false);\n"
        "            simdgroup_store(c10, sP, 32, ulong2(c0_sg, r0_sg + 8u), false);\n"
        "            simdgroup_store(c11, sP, 32, ulong2(c0_sg + 8u, r0_sg + 8u), false);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "            uint r = idx >> 5, c = idx & 31u;\n"
        "            if (r < n && c < n) sP[idx] += Qg[r * n + c];\n"
        "            else sP[idx] = 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "            uint r = idx >> 5, c = idx & 31u;\n"
        "            sT1[idx] = (r < n && c < n) ? 0.5f * (sP[idx] + sP[c * 32u + r]) : 0.0f;\n"
        "        }\n"
        "        if (tid < 16u) {\n"
        "            if (tid < m) {\n"
        "                float acc = 0.0f;\n"
        "                for (uint j = 0u; j < n; j++) acc = fma(sH[tid * 32u + j], sxp[j], acc);\n"
        "                snu[tid] = Yg[(ulong)t * m + tid] - acc;\n"
        "            } else {\n"
        "                snu[tid] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Now sT1 holds P_pred [32x32]!\n"
        "        // 3. PHt = P_pred * H^T (hardware transpose!) -> sK, S = H * PHt + R -> sS\n"
        "        {\n"
        "            uint rh = sg * 8u;\n"
        "            simdgroup_float8x8 a0, b0, b1, c0(0.0f), c1(0.0f);\n"
        "            for (uint k = 0u; k < 32u; k += 8u) {\n"
        "                simdgroup_load(a0, sT1, 32, ulong2(k, rh), false);\n"
        "                simdgroup_load(b0, sH, 32, ulong2(k, 0), true);\n"
        "                simdgroup_load(b1, sH, 32, ulong2(k, 8), true);\n"
        "                simdgroup_multiply_accumulate(c0, a0, b0, c0);\n"
        "                simdgroup_multiply_accumulate(c1, a0, b1, c1);\n"
        "            }\n"
        "            simdgroup_store(c0, sK, 16, ulong2(0, rh), false);\n"
        "            simdgroup_store(c1, sK, 16, ulong2(8, rh), false);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        mma_16x16x32_sg(sH, sK, sS, sg);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float sv0, sv1;\n"
        "        {\n"
        "            uint rr0 = tid >> 4, cc0 = tid & 15u;\n"
        "            sv0 = (rr0 < m && cc0 < m) ? (0.5f * (sS[tid] + sS[cc0 * 16u + rr0]) + sR[tid]) : ((rr0 == cc0) ? 1.0f : 0.0f);\n"
        "            uint idx1 = tid + 128u;\n"
        "            uint rr1 = idx1 >> 4, cc1 = idx1 & 15u;\n"
        "            sv1 = (rr1 < m && cc1 < m) ? (0.5f * (sS[idx1] + sS[cc1 * 16u + rr1]) + sR[idx1]) : ((rr1 == cc1) ? 1.0f : 0.0f);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sS[tid] = sv0;\n"
        "        sS[tid + 128u] = sv1;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // 4. Parallel 16T Cholesky of sS + in-place L -> U = L^{-1} in SG 0\n"
        "        if (sg == 0u) {\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                float lkk = sqrt(max(sS[k * 16u + k], 1e-30f));\n"
        "                float inv_d = 1.0f / lkk;\n"
        "                if (tid == k) { sS[k * 16u + k] = lkk; sInvD[k] = inv_d; }\n"
        "                if (tid > k && tid < m) sS[tid * 16u + k] *= inv_d;\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float lik = (tid > k && tid < m) ? sS[tid * 16u + k] : 0.0f;\n"
        "                for (uint j = k + 1u; j < m; j++) {\n"
        "                    float ljk = sS[j * 16u + k];\n"
        "                    if (tid >= j && tid < m) sS[tid * 16u + j] = fma(-lik, ljk, sS[tid * 16u + j]);\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (kp.has_ll_out != 0u && tid == 0u) {\n"
        "                float log_det = 0.0f, maha = 0.0f;\n"
        "                for (uint i = 0u; i < m; i++) {\n"
        "                    log_det += log(sS[i * 16u + i]);\n"
        "                    float w = snu[i];\n"
        "                    for (uint k = 0u; k < i; k++) w = fma(-sS[i * 16u + k], sw[k], w);\n"
        "                    w *= sInvD[i];\n"
        "                    sw[i] = w;\n"
        "                    maha = fma(w, w, maha);\n"
        "                }\n"
        "                float inc = -0.5f * (ll_c + 2.0f * log_det + maha);\n"
        "                float s = ll_hi + inc;\n"
        "                float v = s - ll_hi;\n"
        "                ll_lo += (ll_hi - (s - v)) + (inc - v);\n"
        "                ll_hi = s;\n"
        "            }\n"
        "            // Invert lower-triangular L -> U = L^{-1} in-place (zero upper triangle + padding)\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float inv_d = sInvD[i];\n"
        "                float acc = 0.0f;\n"
        "                if (tid < i) {\n"
        "                    for (uint p = tid; p < i; p++) acc = fma(sS[i * 16u + p], sS[p * 16u + tid], acc);\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid < i) sS[i * 16u + tid] = -acc * inv_d;\n"
        "                if (tid == i) sS[i * 16u + i] = inv_d;\n"
        "                if (tid > i && tid < 16u) sS[i * 16u + tid] = 0.0f;\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint i = m; i < 16u; i++) {\n"
        "                if (tid < 16u) sS[i * 16u + tid] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // 5. All-4-SG Hardware MMA K = (PHt * U^T) * U (sqrt(kappa) stability, zero serial solve!)\n"
        "        {\n"
        "            uint rh = sg * 8u;\n"
        "            simdgroup_float8x8 a0, a1, u0, u1, w0(0.0f), w1(0.0f);\n"
        "            simdgroup_load(a0, sK, 16, ulong2(0, rh), false);\n"
        "            simdgroup_load(a1, sK, 16, ulong2(8, rh), false);\n"
        "            simdgroup_load(u0, sS, 16, ulong2(0, 0), true);\n"
        "            simdgroup_load(u1, sS, 16, ulong2(0, 8), true);\n"
        "            simdgroup_multiply_accumulate(w0, a0, u0, w0);\n"
        "            simdgroup_multiply_accumulate(w1, a0, u1, w1);\n"
        "            simdgroup_load(u0, sS, 16, ulong2(8, 0), true);\n"
        "            simdgroup_load(u1, sS, 16, ulong2(8, 8), true);\n"
        "            simdgroup_multiply_accumulate(w0, a1, u0, w0);\n"
        "            simdgroup_multiply_accumulate(w1, a1, u1, w1);\n"
        "            simdgroup_float8x8 k0(0.0f), k1(0.0f);\n"
        "            simdgroup_load(u0, sS, 16, ulong2(0, 0), false);\n"
        "            simdgroup_load(u1, sS, 16, ulong2(8, 0), false);\n"
        "            simdgroup_multiply_accumulate(k0, w0, u0, k0);\n"
        "            simdgroup_multiply_accumulate(k1, w0, u1, k1);\n"
        "            simdgroup_load(u0, sS, 16, ulong2(0, 8), false);\n"
        "            simdgroup_load(u1, sS, 16, ulong2(8, 8), false);\n"
        "            simdgroup_multiply_accumulate(k0, w1, u0, k0);\n"
        "            simdgroup_multiply_accumulate(k1, w1, u1, k1);\n"
        "            simdgroup_store(k0, sK, 16, ulong2(0, rh), false);\n"
        "            simdgroup_store(k1, sK, 16, ulong2(8, rh), false);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < 32u) {\n"
        "            if (tid < n) {\n"
        "                threadgroup float *kr = sK + tid * 16u;\n"
        "                for (uint j = m; j < 16u; j++) kr[j] = 0.0f;\n"
        "                float xnew = sxp[tid];\n"
        "                for (uint j = 0u; j < m; j++) xnew = fma(kr[j], snu[j], xnew);\n"
        "                sx[tid] = xnew;\n"
        "                xog[(ulong)t * n + tid] = xnew;\n"
        "            } else {\n"
        "                for (uint j = 0u; j < 16u; j++) sK[tid * 16u + j] = 0.0f;\n"
        "                sx[tid] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // 6. Covariance update (sT1 holds P_pred; sP receives A = I - K*H)\n"
        "        mma_32x32x16_sg(sK, sH, sP, sg);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "            uint r = idx >> 5, c = idx & 31u;\n"
        "            sP[idx] = (r < n && c < n) ? ((r == c ? 1.0f : 0.0f) - sP[idx]) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Compute AP = A(sP) * P_pred(sT1) into SG regs ap00..ap11, store to sT1!\n"
        "        simdgroup_float8x8 ap00(0.0f), ap01(0.0f), ap10(0.0f), ap11(0.0f);\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, b0, b1;\n"
        "            simdgroup_load(a0, sP, 32, ulong2(k, r0_sg), false);\n"
        "            simdgroup_load(a1, sP, 32, ulong2(k, r0_sg + 8u), false);\n"
        "            simdgroup_load(b0, sT1, 32, ulong2(c0_sg, k), false);\n"
        "            simdgroup_load(b1, sT1, 32, ulong2(c0_sg + 8u, k), false);\n"
        "            simdgroup_multiply_accumulate(ap00, a0, b0, ap00);\n"
        "            simdgroup_multiply_accumulate(ap01, a0, b1, ap01);\n"
        "            simdgroup_multiply_accumulate(ap10, a1, b0, ap10);\n"
        "            simdgroup_multiply_accumulate(ap11, a1, b1, ap11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        simdgroup_store(ap00, sT1, 32, ulong2(c0_sg, r0_sg), false);\n"
        "        simdgroup_store(ap01, sT1, 32, ulong2(c0_sg + 8u, r0_sg), false);\n"
        "        simdgroup_store(ap10, sT1, 32, ulong2(c0_sg, r0_sg + 8u), false);\n"
        "        simdgroup_store(ap11, sT1, 32, ulong2(c0_sg + 8u, r0_sg + 8u), false);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (kp.joseph_form != 0u) {\n"
        "            // p_acc = AP(sT1) * A(sP)^T (hardware transpose!) into ap00..ap11\n"
        "            ap00 = simdgroup_float8x8(0.0f); ap01 = simdgroup_float8x8(0.0f);\n"
        "            ap10 = simdgroup_float8x8(0.0f); ap11 = simdgroup_float8x8(0.0f);\n"
        "            for (uint k = 0u; k < 32u; k += 8u) {\n"
        "                simdgroup_float8x8 a0, a1, b0, b1;\n"
        "                simdgroup_load(a0, sT1, 32, ulong2(k, r0_sg), false);\n"
        "                simdgroup_load(a1, sT1, 32, ulong2(k, r0_sg + 8u), false);\n"
        "                simdgroup_load(b0, sP, 32, ulong2(k, c0_sg), true);\n"
        "                simdgroup_load(b1, sP, 32, ulong2(k, c0_sg + 8u), true);\n"
        "                simdgroup_multiply_accumulate(ap00, a0, b0, ap00);\n"
        "                simdgroup_multiply_accumulate(ap01, a0, b1, ap01);\n"
        "                simdgroup_multiply_accumulate(ap10, a1, b0, ap10);\n"
        "                simdgroup_multiply_accumulate(ap11, a1, b1, ap11);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            // Reuse sP[0..511] for KR = K * R, then ap += KR * K^T (hardware transpose!)\n"
        "            mma_32x16x16_sg(sK, sR, sP, sg);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = 0u; k < 16u; k += 8u) {\n"
        "                simdgroup_float8x8 a0, a1, b0, b1;\n"
        "                simdgroup_load(a0, sP, 16, ulong2(k, r0_sg), false);\n"
        "                simdgroup_load(a1, sP, 16, ulong2(k, r0_sg + 8u), false);\n"
        "                simdgroup_load(b0, sK, 16, ulong2(k, c0_sg), true);\n"
        "                simdgroup_load(b1, sK, 16, ulong2(k, c0_sg + 8u), true);\n"
        "                simdgroup_multiply_accumulate(ap00, a0, b0, ap00);\n"
        "                simdgroup_multiply_accumulate(ap01, a0, b1, ap01);\n"
        "                simdgroup_multiply_accumulate(ap10, a1, b0, ap10);\n"
        "                simdgroup_multiply_accumulate(ap11, a1, b1, ap11);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            simdgroup_store(ap00, sT1, 32, ulong2(c0_sg, r0_sg), false);\n"
        "            simdgroup_store(ap01, sT1, 32, ulong2(c0_sg + 8u, r0_sg), false);\n"
        "            simdgroup_store(ap10, sT1, 32, ulong2(c0_sg, r0_sg + 8u), false);\n"
        "            simdgroup_store(ap11, sT1, 32, ulong2(c0_sg + 8u, r0_sg + 8u), false);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "            uint r = idx >> 5, c = idx & 31u;\n"
        "            sP[idx] = (r < n && c < n) ? 0.5f * (sT1[idx] + sT1[c * 32u + r]) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (kp.has_P_out != 0u && kp.store_all_P != 0u) {\n"
        "            for (uint idx = tid; idx < n * n; idx += 128u) {\n"
        "                uint r = idx / n, c = idx - r * n;\n"
        "                Pog[(ulong)t * n * n + idx] = sP[r * 32u + c];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (kp.has_P_out != 0u && kp.store_all_P == 0u) {\n"
        "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            Pog[idx] = sP[r * 32u + c];\n"
        "        }\n"
        "    }\n"
        "    if (kp.has_ll_out != 0u && tid == 0u) {\n"
        "        ll_out_all[b] = ll_hi + ll_lo;\n"
        "    }\n"
        "}\n"
        "\n"
        "// General Kalman Filter & RTS Smoother: n <= 64, m <= 32, p <= 32 (64T/traj)\n"
        "kernel void kalman_gen(\n"
        "    constant KalmanP &kp [[buffer(0)]],\n"
        "    device const float *F_all [[buffer(1)]],\n"
        "    device const float *G_all [[buffer(2)]],\n"
        "    device const float *H_all [[buffer(3)]],\n"
        "    device const float *Q_all [[buffer(4)]],\n"
        "    device const float *R_all [[buffer(5)]],\n"
        "    device const float *x0_all [[buffer(6)]],\n"
        "    device const float *P0_all [[buffer(7)]],\n"
        "    device const float *Y_all [[buffer(8)]],\n"
        "    device const float *U_all [[buffer(9)]],\n"
        "    device float *x_out_all [[buffer(10)]],\n"
        "    device float *P_out_all [[buffer(11)]],\n"
        "    device float *ll_out_all [[buffer(12)]],\n"
        "    device float *ws_all [[buffer(13)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint b = kp.b_start + tgid;\n"
        "    if (b >= kp.b_end) return;\n"
        "    uint n = kp.n, m = kp.m, p = kp.p, T = kp.steps;\n"
        "    uint nn = n * n, nm = n * m, mm = m * m;\n"
        "    uint ms = kp.shared_model ? 0u : b;\n"
        "    device const float *Fg = F_all + (ulong)ms * nn;\n"
        "    device const float *Gg = G_all + (ulong)ms * n * p;\n"
        "    device const float *Hg = H_all + (ulong)ms * nm;\n"
        "    device const float *Qg = Q_all + (ulong)ms * nn;\n"
        "    device const float *Rg = R_all + (ulong)ms * mm;\n"
        "    device const float *x0g = x0_all + (ulong)b * n;\n"
        "    device const float *P0g = P0_all + (ulong)b * nn;\n"
        "    device const float *Yg = Y_all + (ulong)b * T * m;\n"
        "    device const float *Ug = U_all + (ulong)b * T * p;\n"
        "    device float *xog = x_out_all + (ulong)b * T * n;\n"
        "    device float *Pog = P_out_all + (ulong)b * (kp.store_all_P ? (ulong)T : 1ul) * nn;\n"
        "\n"
        "    ulong ws_per = (ulong)(4u * nn + 3u * nm + mm) + (kp.do_smooth ? (ulong)T * nn : 0ul);\n"
        "    device float *ws = ws_all + (ulong)tgid * ws_per;\n"
        "    device float *P = ws;\n"
        "    device float *T1 = P + nn;\n"
        "    device float *T2 = T1 + nn;\n"
        "    device float *A = T2 + nn;\n"
        "    device float *PHt = A + nn;\n"
        "    device float *K = PHt + nm;\n"
        "    device float *KR = K + nm;\n"
        "    device float *S = KR + nm;\n"
        "    device float *Phist = S + mm;\n"
        "\n"
        "    threadgroup float sx[64], sxp[64], snu[32], sw[32];\n"
        "    if (tid < n) sx[tid] = x0g[tid];\n"
        "    for (uint i = tid; i < nn; i += 64u) P[i] = P0g[i];\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    float ll_hi = 0.0f, ll_lo = 0.0f;\n"
        "    const float ll_c = float(m) * 1.8378770664093455f;\n"
        "\n"
        "    for (uint t = 0u; t < T; t++) {\n"
        "        if (tid < n) {\n"
        "            float v = 0.0f;\n"
        "            for (uint j = 0u; j < n; j++) v = fma(Fg[tid * n + j], sx[j], v);\n"
        "            if (p > 0u) {\n"
        "                for (uint j = 0u; j < p; j++) v = fma(Gg[tid * p + j], Ug[(ulong)t * p + j], v);\n"
        "            }\n"
        "            sxp[tid] = v;\n"
        "        }\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float s = 0.0f;\n"
        "            for (uint k = 0u; k < n; k++) s = fma(Fg[r * n + k], P[k * n + c], s);\n"
        "            T1[idx] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float s = 0.5f * (Qg[idx] + Qg[c * n + r]);\n"
        "            for (uint k = 0u; k < n; k++) s = fma(T1[r * n + k], Fg[c * n + k], s);\n"
        "            T2[idx] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            P[idx] = 0.5f * (T2[idx] + T2[c * n + r]);\n"
        "        }\n"
        "        if (tid < m) {\n"
        "            float v = 0.0f;\n"
        "            for (uint j = 0u; j < n; j++) v = fma(Hg[tid * n + j], sxp[j], v);\n"
        "            snu[tid] = Yg[(ulong)t * m + tid] - v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < nm; idx += 64u) {\n"
        "            uint r = idx / m, c = idx - r * m;\n"
        "            float s = 0.0f;\n"
        "            for (uint k = 0u; k < n; k++) s = fma(P[r * n + k], Hg[c * n + k], s);\n"
        "            PHt[idx] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        for (uint idx = tid; idx < mm; idx += 64u) {\n"
        "            uint r = idx / m, c = idx - r * m;\n"
        "            float s = 0.5f * (Rg[idx] + Rg[c * m + r]);\n"
        "            for (uint k = 0u; k < n; k++) s = fma(Hg[r * n + k], PHt[k * m + c], s);\n"
        "            S[idx] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        if (tid == 0u) {\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                for (uint j = i + 1u; j < m; j++) {\n"
        "                    float sym = 0.5f * (S[i * m + j] + S[j * m + i]);\n"
        "                    S[i * m + j] = sym; S[j * m + i] = sym;\n"
        "                }\n"
        "            }\n"
        "            float log_det = 0.0f, maha = 0.0f;\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                for (uint j = 0u; j < i; j++) {\n"
        "                    float acc = S[i * m + j];\n"
        "                    for (uint k = 0u; k < j; k++) acc = fma(-S[i * m + k], S[j * m + k], acc);\n"
        "                    S[i * m + j] = acc / S[j * m + j];\n"
        "                }\n"
        "                float d = S[i * m + i];\n"
        "                for (uint k = 0u; k < i; k++) d = fma(-S[i * m + k], S[i * m + k], d);\n"
        "                float lii = sqrt(max(d, 1e-30f));\n"
        "                S[i * m + i] = lii;\n"
        "                log_det += log(lii);\n"
        "                float w = snu[i];\n"
        "                for (uint k = 0u; k < i; k++) w = fma(-S[i * m + k], sw[k], w);\n"
        "                w /= lii;\n"
        "                sw[i] = w;\n"
        "                maha = fma(w, w, maha);\n"
        "            }\n"
        "            float inc = -0.5f * (ll_c + 2.0f * log_det + maha);\n"
        "            float s = ll_hi + inc;\n"
        "            float v = s - ll_hi;\n"
        "            ll_lo += (ll_hi - (s - v)) + (inc - v);\n"
        "            ll_hi = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (tid < n) {\n"
        "            device float *kr = K + tid * m;\n"
        "            for (uint j = 0u; j < m; j++) kr[j] = PHt[tid * m + j];\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float v = kr[i];\n"
        "                for (uint j = 0u; j < i; j++) v = fma(-S[i * m + j], kr[j], v);\n"
        "                kr[i] = v / S[i * m + i];\n"
        "            }\n"
        "            for (int ii = int(m) - 1; ii >= 0; ii--) {\n"
        "                uint i = uint(ii);\n"
        "                float v = kr[i];\n"
        "                for (uint j = i + 1u; j < m; j++) v = fma(-S[j * m + i], kr[j], v);\n"
        "                kr[i] = v / S[i * m + i];\n"
        "            }\n"
        "            float xnew = sxp[tid];\n"
        "            for (uint j = 0u; j < m; j++) xnew = fma(kr[j], snu[j], xnew);\n"
        "            sx[tid] = xnew;\n"
        "            xog[(ulong)t * n + tid] = xnew;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float s = 0.0f;\n"
        "            for (uint k = 0u; k < m; k++) s = fma(K[r * m + k], Hg[k * n + c], s);\n"
        "            A[idx] = (r == c ? 1.0f : 0.0f) - s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float s = 0.0f;\n"
        "            for (uint k = 0u; k < n; k++) s = fma(A[r * n + k], P[k * n + c], s);\n"
        "            T1[idx] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        if (kp.joseph_form != 0u) {\n"
        "            for (uint idx = tid; idx < nm; idx += 64u) {\n"
        "                uint r = idx / m, c = idx - r * m;\n"
        "                float s = 0.0f;\n"
        "                for (uint k = 0u; k < m; k++) s = fma(K[r * m + k], Rg[k * m + c], s);\n"
        "                KR[idx] = s;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "            for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "                uint r = idx / n, c = idx - r * n;\n"
        "                float s = 0.0f;\n"
        "                for (uint k = 0u; k < n; k++) s = fma(T1[r * n + k], A[c * n + k], s);\n"
        "                for (uint k = 0u; k < m; k++) s = fma(KR[r * m + k], K[c * m + k], s);\n"
        "                T2[idx] = s;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint idx = tid; idx < nn; idx += 64u) T2[idx] = T1[idx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float pv = 0.5f * (T2[idx] + T2[c * n + r]);\n"
        "            P[idx] = pv;\n"
        "            if (kp.do_smooth != 0u) {\n"
        "                Phist[(ulong)t * nn + idx] = pv;\n"
        "            } else if (kp.has_P_out != 0u && kp.store_all_P != 0u) {\n"
        "                Pog[(ulong)t * nn + idx] = pv;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "    if (kp.has_ll_out != 0u && tid == 0u) ll_out_all[b] = ll_hi + ll_lo;\n"
        "    if (kp.do_smooth == 0u) {\n"
        "        if (kp.has_P_out != 0u && kp.store_all_P == 0u) {\n"
        "            for (uint idx = tid; idx < nn; idx += 64u) Pog[idx] = P[idx];\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    // RTS backward smoother: t = T-2 down to 0\n"
        "    if (kp.has_P_out != 0u && kp.store_all_P != 0u) {\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) Pog[(ulong)(T - 1u) * nn + idx] = P[idx];\n"
        "    }\n"
        "    for (int st = int(T) - 2; st >= 0; st--) {\n"
        "        uint t = uint(st);\n"
        "        device const float *Pf = Phist + (ulong)t * nn;\n"
        "        if (tid < n) {\n"
        "            float v = 0.0f;\n"
        "            for (uint j = 0u; j < n; j++) v = fma(Fg[tid * n + j], xog[(ulong)t * n + j], v);\n"
        "            if (p > 0u) {\n"
        "                for (uint j = 0u; j < p; j++) v = fma(Gg[tid * p + j], Ug[(ulong)(t + 1u) * p + j], v);\n"
        "            }\n"
        "            sxp[tid] = sx[tid] - v;\n"
        "        }\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float s = 0.0f;\n"
        "            for (uint k = 0u; k < n; k++) s = fma(Fg[r * n + k], Pf[k * n + c], s);\n"
        "            T1[idx] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float s = 0.5f * (Qg[idx] + Qg[c * n + r]);\n"
        "            for (uint k = 0u; k < n; k++) s = fma(T1[r * n + k], Fg[c * n + k], s);\n"
        "            T2[idx] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float sym = 0.5f * (T2[idx] + T2[c * n + r]);\n"
        "            A[idx] = sym;\n"
        "            P[idx] -= sym;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        if (tid == 0u) {\n"
        "            float tr = 0.0f;\n"
        "            for (uint i = 0u; i < n; i++) tr += A[i * n + i];\n"
        "            float jit = 1e-6f * max(tr / float(n), 1.0f);\n"
        "            bool ok = true;\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                for (uint j = 0u; j < i; j++) {\n"
        "                    float acc = A[i * n + j];\n"
        "                    for (uint k = 0u; k < j; k++) acc = fma(-A[i * n + k], A[j * n + k], acc);\n"
        "                    A[i * n + j] = acc / A[j * n + j];\n"
        "                }\n"
        "                float d = A[i * n + i];\n"
        "                for (uint k = 0u; k < i; k++) d = fma(-A[i * n + k], A[i * n + k], d);\n"
        "                if (!(d > 0.0f)) { ok = false; break; }\n"
        "                A[i * n + i] = sqrt(d);\n"
        "            }\n"
        "            if (!ok) {\n"
        "                for (uint idx = 0u; idx < nn; idx++) {\n"
        "                    uint r = idx / n, c = idx - r * n;\n"
        "                    A[idx] = 0.5f * (T2[idx] + T2[c * n + r]) + (r == c ? jit : 0.0f);\n"
        "                }\n"
        "                for (uint i = 0u; i < n; i++) {\n"
        "                    for (uint j = 0u; j < i; j++) {\n"
        "                        float acc = A[i * n + j];\n"
        "                        for (uint k = 0u; k < j; k++) acc = fma(-A[i * n + k], A[j * n + k], acc);\n"
        "                        A[i * n + j] = acc / A[j * n + j];\n"
        "                    }\n"
        "                    float d = A[i * n + i];\n"
        "                    for (uint k = 0u; k < i; k++) d = fma(-A[i * n + k], A[i * n + k], d);\n"
        "                    A[i * n + i] = sqrt(max(d, 1e-30f));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        // Solve C_t into T2: rows of C_t solve A*A^T * row = col(T1)\n"
        "        if (tid < n) {\n"
        "            device float *cr = T2 + tid * n;\n"
        "            for (uint j = 0u; j < n; j++) cr[j] = T1[j * n + tid];\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float v = cr[i];\n"
        "                for (uint j = 0u; j < i; j++) v = fma(-A[i * n + j], cr[j], v);\n"
        "                cr[i] = v / A[i * n + i];\n"
        "            }\n"
        "            for (int ii = int(n) - 1; ii >= 0; ii--) {\n"
        "                uint i = uint(ii);\n"
        "                float v = cr[i];\n"
        "                for (uint j = i + 1u; j < n; j++) v = fma(-A[j * n + i], cr[j], v);\n"
        "                cr[i] = v / A[i * n + i];\n"
        "            }\n"
        "            float xs = xog[(ulong)t * n + tid];\n"
        "            for (uint j = 0u; j < n; j++) xs = fma(cr[j], sxp[j], xs);\n"
        "            sx[tid] = xs;\n"
        "            xog[(ulong)t * n + tid] = xs;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float s = 0.0f;\n"
        "            for (uint k = 0u; k < n; k++) s = fma(T2[r * n + k], P[k * n + c], s);\n"
        "            T1[idx] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float s = Pf[idx];\n"
        "            for (uint k = 0u; k < n; k++) s = fma(T1[r * n + k], T2[c * n + k], s);\n"
        "            A[idx] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            float pv = 0.5f * (A[idx] + A[c * n + r]);\n"
        "            P[idx] = pv;\n"
        "            if (kp.has_P_out != 0u && kp.store_all_P != 0u) {\n"
        "                Pog[(ulong)t * nn + idx] = pv;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "    if (kp.has_P_out != 0u && kp.store_all_P == 0u) {\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) Pog[idx] = P[idx];\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Single-CB Batched Convex QP ADMM Kernels (n <= 32, n <= 64, n <= 128, gen)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "static inline uint tri_off(uint col, uint row, uint n) {\n"
        "    return col * n - ((col * (col - 1u)) >> 1) + (row - col);\n"
        "}\n"
        "\n"
        "// Register-resident-A QP ADMM (n <= 32, 0 < m <= 64): 128T (4 SG) per QP,\n"
        "// A loaded ONCE into 16 floats/thread => ZERO DRAM reads of A inside ADMM loop!\n"
        "kernel void qp_admm_reg32(\n"
        "    constant QpP &qp [[buffer(0)]],\n"
        "    device const float *P_all [[buffer(1)]],\n"
        "    device const float *q_all [[buffer(2)]],\n"
        "    device const float *A_all [[buffer(3)]],\n"
        "    device const float *l_all [[buffer(4)]],\n"
        "    device const float *u_all [[buffer(5)]],\n"
        "    device const float *lb_all [[buffer(6)]],\n"
        "    device const float *ub_all [[buffer(7)]],\n"
        "    device float *x_out [[buffer(8)]],\n"
        "    device float *y_out [[buffer(9)]],\n"
        "    device float *zc_ws [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    (void)zc_ws;\n"
        "    uint b = qp.b_start + tgid;\n"
        "    if (b >= qp.b_end) return;\n"
        "    uint n = qp.n, m = qp.m;\n"
        "    uint sg = tid >> 5, ln = tid & 31u;\n"
        "    bool vln = (ln < n);\n"
        "    uint pa = qp.shared_pa ? 0u : b;\n"
        "    device const float *Pg = P_all + (ulong)pa * n * n;\n"
        "    device const float *qg = q_all + (ulong)b * n;\n"
        "    device const float *Ag = A_all + (ulong)pa * m * n;\n"
        "    device const float *lg = l_all + (ulong)b * m;\n"
        "    device const float *ug = u_all + (ulong)b * m;\n"
        "    device const float *lbg = lb_all + (ulong)b * n;\n"
        "    device const float *ubg = ub_all + (ulong)b * n;\n"
        "    device float *xog = x_out + (ulong)b * n;\n"
        "    device float *yog = y_out + (ulong)b * m;\n"
        "    bool has_box = (qp.has_lb != 0u || qp.has_ub != 0u);\n"
        "\n"
        "    // 5.3 KiB TG RAM => 6 TGs/core = 768 threads/core!\n"
        "    threadgroup float sM[32 * 33];\n"
        "    threadgroup float sVec[32];\n"
        "    threadgroup float sW[2 * 128];\n"
        "    threadgroup float sRed[4 * 4];\n"
        "    threadgroup float *sW0 = sW;\n"
        "    threadgroup float *sW1 = sW + 128u;\n"
        "\n"
        "    // Load entire A (m <= 64, n <= 32) ONCE into 16 registers/thread across 4 SGs\n"
        "    uint rbase = sg * 16u;\n"
        "    uint rcnt = (rbase < m) ? min(16u, m - rbase) : 0u;\n"
        "    float ar[16];\n"
        "    float a2_loc = 0.0f;\n"
        "    for (uint k = 0u; k < 16u; k++) {\n"
        "        float v = (vln && k < rcnt) ? Ag[(ulong)(rbase + k) * n + ln] : 0.0f;\n"
        "        ar[k] = v;\n"
        "        a2_loc = fma(v, v, a2_loc);\n"
        "    }\n"
        "    bool has_c = (ln < rcnt);\n"
        "    float lc = has_c ? lg[rbase + ln] : -INFINITY;\n"
        "    float uc = has_c ? ug[rbase + ln] : INFINITY;\n"
        "    float zc = has_c ? clamp(0.0f, lc, uc) : 0.0f;\n"
        "    float yc = 0.0f;\n"
        "\n"
        "    float qj = (sg == 0u && vln) ? qg[ln] : 0.0f;\n"
        "    float lbj = (sg == 0u && vln && qp.has_lb != 0u) ? lbg[ln] : -INFINITY;\n"
        "    float ubj = (sg == 0u && vln && qp.has_ub != 0u) ? ubg[ln] : INFINITY;\n"
        "\n"
        "    // Auto rho (zero extra DRAM read of A!)\n"
        "    float a2_sg = simd_sum(a2_loc);\n"
        "    if (ln == 0u) sRed[4u + sg] = a2_sg;\n"
        "    if (sg == 0u) {\n"
        "        float trP_s = simd_sum(vln ? Pg[(ulong)ln * n + ln] : 0.0f);\n"
        "        if (ln == 0u) sRed[0] = trP_s;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float rho = qp.rho;\n"
        "    if (rho <= 0.0f) {\n"
        "        float mean_p = sRed[0] / float(n);\n"
        "        float mean_a = max((sRed[4] + sRed[5] + sRed[6] + sRed[7]) / float(m), 0.05f);\n"
        "        rho = (mean_p > 0.0f) ? clamp(mean_p / mean_a, 0.1f, 1000.0f) : clamp(1.0f / mean_a, 0.1f, 1000.0f);\n"
        "    }\n"
        "    float inv_rho = 1.0f / rho;\n"
        "    float sigma = qp.sigma, alpha = qp.alpha, oma = 1.0f - alpha;\n"
        "    float sdiag = sigma + (has_box ? rho : 0.0f);\n"
        "\n"
        "    // Build M = P + sdiag*I + rho*A^T*A -> Cholesky -> M^{-1} in sM\n"
        "    for (uint col = sg; col < n; col += 4u) {\n"
        "        float v = 0.0f;\n"
        "        if (vln && ln >= col) {\n"
        "            v = 0.5f * (Pg[(ulong)ln * n + col] + Pg[(ulong)col * n + ln]);\n"
        "            if (ln == col) v += sdiag;\n"
        "        }\n"
        "        sM[col * 33u + ln] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint col = 0u; col < n; col++) {\n"
        "        float acc = 0.0f;\n"
        "        for (uint k = 0u; k < rcnt; k++) {\n"
        "            float ac = simd_broadcast(ar[k], col);\n"
        "            acc = fma(ar[k], ac, acc);\n"
        "        }\n"
        "        uint buf = col & 1u;\n"
        "        sW[buf * 128u + sg * 32u + ln] = acc;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u && vln && ln >= col) {\n"
        "            uint b0 = buf * 128u + ln;\n"
        "            float tot = sW[b0] + sW[b0 + 32u] + sW[b0 + 64u] + sW[b0 + 96u];\n"
        "            sM[col * 33u + ln] = fma(rho, tot, sM[col * 33u + ln]);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // 4-SG parallel Cholesky of sM (SG0 lockstep scale + 4-SG rank-1 update)\n"
        "    for (uint k = 0u; k < n; k++) {\n"
        "        if (sg == 0u) {\n"
        "            float lkk = sqrt(max(sM[k * 33u + k], 1e-30f));\n"
        "            float il = 1.0f / lkk;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (ln == k) sM[k * 33u + k] = lkk;\n"
        "            if (ln > k && vln) sM[k * 33u + ln] *= il;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float lik = (ln > k && vln) ? sM[k * 33u + ln] : 0.0f;\n"
        "        for (uint j = k + 1u + sg; j < n; j += 4u) {\n"
        "            float ljk = sM[k * 33u + j];\n"
        "            if (ln >= j && vln) sM[j * 33u + ln] = fma(-lik, ljk, sM[j * 33u + ln]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (sg == 0u) {\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            float il = 1.0f / sM[i * 33u + i];\n"
        "            float s = 0.0f;\n"
        "            if (ln < i) { for (uint p = ln; p < i; p++) s = fma(sM[p * 33u + i], sM[ln * 33u + p], s); }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (ln < i) sM[ln * 33u + i] = -s * il;\n"
        "            if (ln == i) sM[i * 33u + i] = il;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint col = 0u; col < n; col++) {\n"
        "            float s = 0.0f;\n"
        "            if (ln >= col && vln) { for (uint p = ln; p < n; p++) s = fma(sM[col * 33u + p], sM[ln * 33u + p], s); }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (ln >= col && vln) { sM[col * 33u + ln] = s; sM[ln * 33u + col] = s; }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float xj = 0.0f, zbj = (sg == 0u && has_box) ? clamp(0.0f, lbj, ubj) : 0.0f, ybj = 0.0f, gj = 0.0f;\n"
        "    {\n"
        "        float g0 = 0.0f;\n"
        "        for (uint k = 0u; k < rcnt; k++) {\n"
        "            float zk = simd_broadcast(zc, k);\n"
        "            if (zk != 0.0f) g0 = fma(rho * zk, ar[k], g0);\n"
        "        }\n"
        "        sW0[sg * 32u + ln] = g0;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) gj = vln ? (sW0[ln] + sW0[32u + ln] + sW0[64u + ln] + sW0[96u + ln]) : 0.0f;\n"
        "    }\n"
        "    if (sg == 0u) {\n"
        "        sVec[ln] = vln ? (fma(sigma, xj, -qj) + gj + (has_box ? fma(rho, zbj, -ybj) : 0.0f)) : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint k0_m = sg * 8u;\n"
        "    uint k1_m = min(k0_m + 8u, n);\n"
        "    uint refactors = 0u;\n"
        "    for (uint it = 0u; it < qp.max_iters; it++) {\n"
        "        // 1. 4-SG parallel xt = M^{-1} * sVec (only 8 FMAs/thread!)\n"
        "        float xtp = 0.0f;\n"
        "        if (vln) {\n"
        "            for (uint k = k0_m; k < k1_m; k++) xtp = fma(sM[k * 33u + ln], sVec[k], xtp);\n"
        "        }\n"
        "        sW0[sg * 32u + ln] = xtp;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float xtj = vln ? (sW0[ln] + sW0[32u + ln] + sW0[64u + ln] + sW0[96u + ln]) : 0.0f;\n"
        "        if (sg == 0u && vln) {\n"
        "            xj = fma(alpha, xtj, oma * xj);\n"
        "            if (has_box) {\n"
        "                float vb = fma(alpha, xtj, oma * zbj);\n"
        "                float zn = clamp(vb + inv_rho * ybj, lbj, ubj);\n"
        "                ybj += rho * (vb - zn); zbj = zn;\n"
        "            }\n"
        "        }\n"
        "        // 2. 4-SG REGISTER-RESIDENT A*xt + proj + dual + A^T w (ZERO DRAM reads!)\n"
        "        float g_loc = 0.0f;\n"
        "        for (uint k = 0u; k < rcnt; k++) {\n"
        "            float ax = simd_sum(ar[k] * xtj);\n"
        "            float w_own = 0.0f;\n"
        "            if (ln == k) {\n"
        "                float vc = fma(alpha, ax, oma * zc);\n"
        "                float zn = clamp(vc + inv_rho * yc, lc, uc);\n"
        "                float yn = yc + rho * (vc - zn);\n"
        "                zc = zn; yc = yn;\n"
        "                w_own = fma(rho, zn, -yn);\n"
        "            }\n"
        "            float wi = simd_broadcast(w_own, k);\n"
        "            g_loc = fma(wi, ar[k], g_loc);\n"
        "        }\n"
        "        sW1[sg * 32u + ln] = g_loc;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            gj = vln ? (sW1[ln] + sW1[32u + ln] + sW1[64u + ln] + sW1[96u + ln]) : 0.0f;\n"
        "        }\n"
        "\n"
        "        if ((it + 1u) % qp.check_interval == 0u || it + 1u == qp.max_iters) {\n"
        "            if (sg == 0u) sVec[ln] = vln ? xj : 0.0f;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float xx = vln ? sVec[ln] : 0.0f;\n"
        "            float rp_loc = 0.0f, n_ax = 0.0f, n_z = 0.0f, aty_loc = 0.0f;\n"
        "            for (uint k = 0u; k < rcnt; k++) {\n"
        "                float ax = simd_sum(ar[k] * xx);\n"
        "                float y_own = 0.0f;\n"
        "                if (ln == k) {\n"
        "                    float viol = max(max(lc - ax, ax - uc), 0.0f);\n"
        "                    rp_loc = max(rp_loc, max(viol, abs(ax - zc)));\n"
        "                    n_ax = max(n_ax, abs(ax)); n_z = max(n_z, abs(zc));\n"
        "                    y_own = yc;\n"
        "                }\n"
        "                float yi = simd_broadcast(y_own, k);\n"
        "                aty_loc = fma(yi, ar[k], aty_loc);\n"
        "            }\n"
        "            float px_loc = 0.0f;\n"
        "            if (vln) {\n"
        "                for (uint k = k0_m; k < k1_m; k++) {\n"
        "                    px_loc = fma(0.5f * (Pg[(ulong)ln * n + k] + Pg[(ulong)k * n + ln]), sVec[k], px_loc);\n"
        "                }\n"
        "            }\n"
        "            sW0[sg * 32u + ln] = aty_loc;\n"
        "            sW1[sg * 32u + ln] = px_loc;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float rd_loc = 0.0f, ds_loc = 0.0f;\n"
        "            if (sg == 0u && vln) {\n"
        "                float atyj = (sW0[ln] + sW0[32u + ln] + sW0[64u + ln] + sW0[96u + ln]) + (has_box ? ybj : 0.0f);\n"
        "                float pxj = sW1[ln] + sW1[32u + ln] + sW1[64u + ln] + sW1[96u + ln];\n"
        "                if (has_box) {\n"
        "                    float viol = max(max(lbj - xj, xj - ubj), 0.0f);\n"
        "                    rp_loc = max(rp_loc, max(viol, abs(xj - zbj)));\n"
        "                    n_ax = max(n_ax, abs(xj)); n_z = max(n_z, abs(zbj));\n"
        "                }\n"
        "                rd_loc = abs(pxj + qj + atyj);\n"
        "                ds_loc = max(abs(pxj), max(abs(atyj), abs(qj)));\n"
        "            }\n"
        "            float rp_s = simd_max(rp_loc), ps_s = simd_max(max(n_ax, n_z));\n"
        "            float rd_s = simd_max(rd_loc), ds_s = simd_max(ds_loc);\n"
        "            if (ln == 0u) {\n"
        "                sRed[sg * 4u + 0u] = rp_s; sRed[sg * 4u + 1u] = ps_s;\n"
        "                sRed[sg * 4u + 2u] = rd_s; sRed[sg * 4u + 3u] = ds_s;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float rp = max(max(sRed[0], sRed[4]), max(sRed[8], sRed[12]));\n"
        "            float ps = max(max(sRed[1], sRed[5]), max(sRed[9], sRed[13]));\n"
        "            float rd = max(max(sRed[2], sRed[6]), max(sRed[10], sRed[14]));\n"
        "            float ds = max(max(sRed[3], sRed[7]), max(sRed[11], sRed[15]));\n"
        "            if (rp <= qp.eps_abs + qp.eps_rel * ps && rd <= qp.eps_abs + qp.eps_rel * ds) break;\n"
        "            if (qp.adaptive_rho != 0u && refactors < 4u && it + 1u < qp.max_iters && rp > 1e-12f && rd > 1e-12f) {\n"
        "                float ep = rp / max(ps, 1.0f), ed = rd / max(ds, 1.0f);\n"
        "                float ratio = sqrt(ep / ed);\n"
        "                if (ratio > 5.0f || ratio < 0.2f) {\n"
        "                    float rn = clamp(rho * ratio, 1e-4f, 1e4f);\n"
        "                    if (abs(rn - rho) > 0.05f * rho) {\n"
        "                        rho = rn; inv_rho = 1.0f / rho;\n"
        "                        sdiag = sigma + (has_box ? rho : 0.0f);\n"
        "                        for (uint col = sg; col < n; col += 4u) {\n"
        "                            float v = 0.0f;\n"
        "                            if (vln && ln >= col) {\n"
        "                                v = 0.5f * (Pg[(ulong)ln * n + col] + Pg[(ulong)col * n + ln]);\n"
        "                                if (ln == col) v += sdiag;\n"
        "                            }\n"
        "                            sM[col * 33u + ln] = v;\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        for (uint col = 0u; col < n; col++) {\n"
        "                            float acc = 0.0f;\n"
        "                            for (uint k = 0u; k < rcnt; k++) {\n"
        "                                float ac = simd_broadcast(ar[k], col);\n"
        "                                acc = fma(ar[k], ac, acc);\n"
        "                            }\n"
        "                            uint buf = col & 1u;\n"
        "                            sW[buf * 128u + sg * 32u + ln] = acc;\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            if (sg == 0u && vln && ln >= col) {\n"
        "                                uint b0 = buf * 128u + ln;\n"
        "                                float tot = sW[b0] + sW[b0 + 32u] + sW[b0 + 64u] + sW[b0 + 96u];\n"
        "                                sM[col * 33u + ln] = fma(rho, tot, sM[col * 33u + ln]);\n"
        "                            }\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        for (uint k = 0u; k < n; k++) {\n"
        "                            if (sg == 0u) {\n"
        "                                float lkk = sqrt(max(sM[k * 33u + k], 1e-30f));\n"
        "                                float il = 1.0f / lkk;\n"
        "                                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                                if (ln == k) sM[k * 33u + k] = lkk;\n"
        "                                if (ln > k && vln) sM[k * 33u + ln] *= il;\n"
        "                            }\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            float lik = (ln > k && vln) ? sM[k * 33u + ln] : 0.0f;\n"
        "                            for (uint j = k + 1u + sg; j < n; j += 4u) {\n"
        "                                float ljk = sM[k * 33u + j];\n"
        "                                if (ln >= j && vln) sM[j * 33u + ln] = fma(-lik, ljk, sM[j * 33u + ln]);\n"
        "                            }\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        }\n"
        "                        if (sg == 0u) {\n"
        "                            for (uint i = 0u; i < n; i++) {\n"
        "                                float il = 1.0f / sM[i * 33u + i];\n"
        "                                float s = 0.0f;\n"
        "                                if (ln < i) { for (uint p = ln; p < i; p++) s = fma(sM[p * 33u + i], sM[ln * 33u + p], s); }\n"
        "                                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                                if (ln < i) sM[ln * 33u + i] = -s * il;\n"
        "                                if (ln == i) sM[i * 33u + i] = il;\n"
        "                                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            }\n"
        "                            for (uint col = 0u; col < n; col++) {\n"
        "                                float s = 0.0f;\n"
        "                                if (ln >= col && vln) { for (uint p = ln; p < n; p++) s = fma(sM[col * 33u + p], sM[ln * 33u + p], s); }\n"
        "                                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                                if (ln >= col && vln) { sM[col * 33u + ln] = s; sM[ln * 33u + col] = s; }\n"
        "                                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            }\n"
        "                        }\n"
        "                        float gr = 0.0f;\n"
        "                        for (uint k = 0u; k < rcnt; k++) {\n"
        "                            float wk = simd_broadcast(fma(rho, zc, -yc), k);\n"
        "                            gr = fma(wk, ar[k], gr);\n"
        "                        }\n"
        "                        sW1[sg * 32u + ln] = gr;\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        if (sg == 0u) gj = vln ? (sW1[ln] + sW1[32u + ln] + sW1[64u + ln] + sW1[96u + ln]) : 0.0f;\n"
        "                        refactors++;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (sg == 0u) {\n"
        "            sVec[ln] = vln ? (fma(sigma, xj, -qj) + gj + (has_box ? fma(rho, zbj, -ybj) : 0.0f)) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (sg == 0u && vln) xog[ln] = xj;\n"
        "    if (qp.has_y_out != 0u && has_c) yog[rbase + ln] = yc;\n"
        "}\n"
        "\n"
        "// Register-resident-A QP ADMM (32 < n <= 64, 0 < m <= 128): 256T (8 SG) per QP,\n"
        "// A loaded ONCE into 16 float2s/thread => ZERO DRAM reads of A inside ADMM loop!\n"
        "kernel void qp_admm_reg64(\n"
        "    constant QpP &qp [[buffer(0)]],\n"
        "    device const float *P_all [[buffer(1)]],\n"
        "    device const float *q_all [[buffer(2)]],\n"
        "    device const float *A_all [[buffer(3)]],\n"
        "    device const float *l_all [[buffer(4)]],\n"
        "    device const float *u_all [[buffer(5)]],\n"
        "    device const float *lb_all [[buffer(6)]],\n"
        "    device const float *ub_all [[buffer(7)]],\n"
        "    device float *x_out [[buffer(8)]],\n"
        "    device float *y_out [[buffer(9)]],\n"
        "    device float *zc_ws [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    (void)zc_ws;\n"
        "    uint b = qp.b_start + tgid;\n"
        "    if (b >= qp.b_end) return;\n"
        "    uint n = qp.n, m = qp.m;\n"
        "    uint sg = tid >> 5, ln = tid & 31u;\n"
        "    uint row64 = tid & 63u, ch4 = tid >> 6;\n"
        "    uint c0 = ln << 1, c1 = c0 + 1u;\n"
        "    bool v0 = (c0 < n), v1 = (c1 < n), valid64 = (row64 < n), valid_tid = (tid < n);\n"
        "    uint pa = qp.shared_pa ? 0u : b;\n"
        "    device const float *Pg = P_all + (ulong)pa * n * n;\n"
        "    device const float *qg = q_all + (ulong)b * n;\n"
        "    device const float *Ag = A_all + (ulong)pa * m * n;\n"
        "    device const float *lg = l_all + (ulong)b * m;\n"
        "    device const float *ug = u_all + (ulong)b * m;\n"
        "    device const float *lbg = lb_all + (ulong)b * n;\n"
        "    device const float *ubg = ub_all + (ulong)b * n;\n"
        "    device float *xog = x_out + (ulong)b * n;\n"
        "    device float *yog = y_out + (ulong)b * m;\n"
        "    bool has_box = (qp.has_lb != 0u || qp.has_ub != 0u);\n"
        "\n"
        "    // 10.75 KiB TG RAM => 3 TGs/core = 768 threads/core!\n"
        "    threadgroup float sM[2080];\n"
        "    threadgroup float sVec[64];\n"
        "    threadgroup float sW[8 * 64];\n"
        "    threadgroup float sRed[8 * 4];\n"
        "\n"
        "    // Load entire A (m <= 128, n <= 64) ONCE into 16 float2 regs/thread across 8 SGs\n"
        "    uint rbase = sg * 16u;\n"
        "    uint rcnt = (rbase < m) ? min(16u, m - rbase) : 0u;\n"
        "    bool even_n = ((n & 1u) == 0u);\n"
        "    float2 ar[16];\n"
        "    float a2_loc = 0.0f;\n"
        "    for (uint k = 0u; k < 16u; k++) {\n"
        "        float2 av = float2(0.0f);\n"
        "        if (k < rcnt) {\n"
        "            device const float *arow = Ag + (ulong)(rbase + k) * n;\n"
        "            if (even_n && v0) {\n"
        "                av = ((device const float2 *)arow)[ln];\n"
        "            } else {\n"
        "                av.x = v0 ? arow[c0] : 0.0f;\n"
        "                av.y = v1 ? arow[c1] : 0.0f;\n"
        "            }\n"
        "        }\n"
        "        ar[k] = av;\n"
        "        a2_loc = fma(av.x, av.x, fma(av.y, av.y, a2_loc));\n"
        "    }\n"
        "    bool has_c = (ln < rcnt);\n"
        "    float lc = has_c ? lg[rbase + ln] : -INFINITY;\n"
        "    float uc = has_c ? ug[rbase + ln] : INFINITY;\n"
        "    float zc = has_c ? clamp(0.0f, lc, uc) : 0.0f;\n"
        "    float yc = 0.0f;\n"
        "\n"
        "    float qj = valid_tid ? qg[tid] : 0.0f;\n"
        "    float lbj = (valid_tid && qp.has_lb != 0u) ? lbg[tid] : -INFINITY;\n"
        "    float ubj = (valid_tid && qp.has_ub != 0u) ? ubg[tid] : INFINITY;\n"
        "\n"
        "    // Auto rho (zero extra DRAM read of A!)\n"
        "    float a2_sg = simd_sum(a2_loc);\n"
        "    if (ln == 0u) sRed[8u + sg] = a2_sg;\n"
        "    if (sg < 2u) {\n"
        "        float p_sg = simd_sum(valid_tid ? Pg[(ulong)tid * n + tid] : 0.0f);\n"
        "        if (ln == 0u) sRed[sg] = p_sg;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float rho = qp.rho;\n"
        "    if (rho <= 0.0f) {\n"
        "        float mean_p = (sRed[0] + sRed[1]) / float(n);\n"
        "        float a2_tot = (sRed[8] + sRed[9] + sRed[10] + sRed[11]) + (sRed[12] + sRed[13] + sRed[14] + sRed[15]);\n"
        "        float mean_a = max(a2_tot / float(m), 0.05f);\n"
        "        rho = (mean_p > 0.0f) ? clamp(mean_p / mean_a, 0.1f, 1000.0f) : clamp(1.0f / mean_a, 0.1f, 1000.0f);\n"
        "    }\n"
        "    float inv_rho = 1.0f / rho;\n"
        "    float sigma = qp.sigma, alpha = qp.alpha, oma = 1.0f - alpha;\n"
        "    float sdiag = sigma + (has_box ? rho : 0.0f);\n"
        "\n"
        "    // Build M = P + sdiag*I + rho*A^T*A in packed sM (256T parallel!)\n"
        "    for (uint col = ch4; col < n; col += 4u) {\n"
        "        if (valid64 && row64 >= col) {\n"
        "            float pv = 0.5f * (Pg[(ulong)row64 * n + col] + Pg[(ulong)col * n + row64]);\n"
        "            sM[tri_off(col, row64, n)] = pv + (row64 == col ? sdiag : 0.0f);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint col = 0u; col < n; col++) {\n"
        "        uint owner = col >> 1, is_hi = col & 1u;\n"
        "        float acc0 = 0.0f, acc1 = 0.0f;\n"
        "        for (uint k = 0u; k < rcnt; k++) {\n"
        "            float ac = simd_broadcast(is_hi ? ar[k].y : ar[k].x, owner);\n"
        "            acc0 = fma(ar[k].x, ac, acc0);\n"
        "            acc1 = fma(ar[k].y, ac, acc1);\n"
        "        }\n"
        "        if (v0) sW[sg * 64u + c0] = acc0;\n"
        "        if (v1) sW[sg * 64u + c1] = acc1;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid_tid && tid >= col) {\n"
        "            float tot = (sW[tid] + sW[64u + tid] + sW[128u + tid] + sW[192u + tid]) +\n"
        "                        (sW[256u + tid] + sW[320u + tid] + sW[384u + tid] + sW[448u + tid]);\n"
        "            sM[tri_off(col, tid, n)] = fma(rho, tot, sM[tri_off(col, tid, n)]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // 256T parallel Cholesky -> L^{-1} -> M^{-1} in packed sM (race-free!)\n"
        "    for (uint k = 0u; k < n; k++) {\n"
        "        uint kb = k * n - ((k * (k - 1u)) >> 1);\n"
        "        if (tid == k) {\n"
        "            float lkk = sqrt(max(sM[kb], 1e-30f));\n"
        "            sM[kb] = lkk;\n"
        "            sVec[0] = 1.0f / lkk;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float il = sVec[0];\n"
        "        if (valid_tid && tid > k) sM[kb + (tid - k)] *= il;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float lik = (valid64 && row64 > k) ? sM[kb + (row64 - k)] : 0.0f;\n"
        "        for (uint j = k + 1u + ch4; j < n; j += 4u) {\n"
        "            float ljk = sM[kb + (j - k)];\n"
        "            uint jb = j * n - ((j * (j - 1u)) >> 1);\n"
        "            if (valid64 && row64 >= j) sM[jb + (row64 - j)] = fma(-lik, ljk, sM[jb + (row64 - j)]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        uint ib = i * n - ((i * (i - 1u)) >> 1);\n"
        "        float il = 1.0f / sM[ib];\n"
        "        float s = 0.0f;\n"
        "        if (tid < i) {\n"
        "            uint jb = tid * n - ((tid * (tid - 1u)) >> 1);\n"
        "            for (uint p = tid; p < i; p++) {\n"
        "                uint pb = p * n - ((p * (p - 1u)) >> 1);\n"
        "                s = fma(sM[pb + (i - p)], sM[jb + (p - tid)], s);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < i) sM[tri_off(tid, i, n)] = -s * il;\n"
        "        if (tid == i) sM[ib] = il;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint col = 0u; col < n; col++) {\n"
        "        uint cb = col * n - ((col * (col - 1u)) >> 1);\n"
        "        float s = 0.0f;\n"
        "        if (valid_tid && tid >= col) {\n"
        "            uint tb = tid * n - ((tid * (tid - 1u)) >> 1);\n"
        "            for (uint p = tid; p < n; p++) s = fma(sM[cb + (p - col)], sM[tb + (p - tid)], s);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid_tid && tid >= col) sM[cb + (tid - col)] = s;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    float xj = 0.0f, zbj = (valid_tid && has_box) ? clamp(0.0f, lbj, ubj) : 0.0f, ybj = 0.0f, gj = 0.0f;\n"
        "    {\n"
        "        float g0 = 0.0f, g1 = 0.0f;\n"
        "        for (uint k = 0u; k < rcnt; k++) {\n"
        "            float zk = simd_broadcast(zc, k);\n"
        "            if (zk != 0.0f) { float rz = rho * zk; g0 = fma(rz, ar[k].x, g0); g1 = fma(rz, ar[k].y, g1); }\n"
        "        }\n"
        "        if (v0) sW[sg * 64u + c0] = g0;\n"
        "        if (v1) sW[sg * 64u + c1] = g1;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid_tid) {\n"
        "            gj = (sW[tid] + sW[64u + tid] + sW[128u + tid] + sW[192u + tid]) +\n"
        "                 (sW[256u + tid] + sW[320u + tid] + sW[384u + tid] + sW[448u + tid]);\n"
        "        }\n"
        "    }\n"
        "    uint my_tri64 = valid64 ? (row64 * n - ((row64 * (row64 - 1u)) >> 1)) : 0u;\n"
        "    uint k_beg = ch4 * 16u;\n"
        "    uint k_end = min(k_beg + 16u, n);\n"
        "    uint refactors = 0u;\n"
        "\n"
        "    for (uint it = 0u; it < qp.max_iters; it++) {\n"
        "        if (tid < 64u) {\n"
        "            sVec[tid] = valid_tid ? (fma(sigma, xj, -qj) + gj + (has_box ? fma(rho, zbj, -ybj) : 0.0f)) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // 1. 256T parallel xt = M^{-1} * sVec (only 16 FMAs/thread!)\n"
        "        float xtp = 0.0f;\n"
        "        if (valid64 && k_beg < k_end) {\n"
        "            uint k_mid = min(k_end, row64);\n"
        "            if (k_beg < k_mid) {\n"
        "                uint idx = tri_off(k_beg, row64, n);\n"
        "                uint step = n - 1u - k_beg;\n"
        "                for (uint k = k_beg; k < k_mid; k++) {\n"
        "                    xtp = fma(sM[idx], sVec[k], xtp);\n"
        "                    idx += step; step--;\n"
        "                }\n"
        "            }\n"
        "            uint k_hi = max(k_beg, row64);\n"
        "            for (uint k = k_hi; k < k_end; k++) {\n"
        "                xtp = fma(sM[my_tri64 + (k - row64)], sVec[k], xtp);\n"
        "            }\n"
        "        }\n"
        "        sW[ch4 * 64u + row64] = xtp;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < 64u) {\n"
        "            float xtj = valid_tid ? (sW[tid] + sW[64u + tid] + sW[128u + tid] + sW[192u + tid]) : 0.0f;\n"
        "            sVec[tid] = xtj;\n"
        "            if (valid_tid) {\n"
        "                xj = fma(alpha, xtj, oma * xj);\n"
        "                if (has_box) {\n"
        "                    float vb = fma(alpha, xtj, oma * zbj);\n"
        "                    float zn = clamp(vb + inv_rho * ybj, lbj, ubj);\n"
        "                    ybj += rho * (vb - zn); zbj = zn;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // 2. 8-SG REGISTER-RESIDENT A*xt + proj + dual + A^T w (ZERO DRAM reads!)\n"
        "        float xt0 = v0 ? sVec[c0] : 0.0f;\n"
        "        float xt1 = v1 ? sVec[c1] : 0.0f;\n"
        "        float g0 = 0.0f, g1 = 0.0f;\n"
        "        for (uint k = 0u; k < rcnt; k++) {\n"
        "            float ax = simd_sum(fma(ar[k].x, xt0, ar[k].y * xt1));\n"
        "            float w_own = 0.0f;\n"
        "            if (ln == k) {\n"
        "                float vc = fma(alpha, ax, oma * zc);\n"
        "                float zn = clamp(vc + inv_rho * yc, lc, uc);\n"
        "                float yn = yc + rho * (vc - zn);\n"
        "                zc = zn; yc = yn;\n"
        "                w_own = fma(rho, zn, -yn);\n"
        "            }\n"
        "            float wi = simd_broadcast(w_own, k);\n"
        "            g0 = fma(wi, ar[k].x, g0);\n"
        "            g1 = fma(wi, ar[k].y, g1);\n"
        "        }\n"
        "        if (v0) sW[sg * 64u + c0] = g0;\n"
        "        if (v1) sW[sg * 64u + c1] = g1;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid_tid) {\n"
        "            gj = (sW[tid] + sW[64u + tid] + sW[128u + tid] + sW[192u + tid]) +\n"
        "                 (sW[256u + tid] + sW[320u + tid] + sW[384u + tid] + sW[448u + tid]);\n"
        "        }\n"
        "\n"
        "        if ((it + 1u) % qp.check_interval == 0u || it + 1u == qp.max_iters) {\n"
        "            if (tid < 64u) sVec[tid] = valid_tid ? xj : 0.0f;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float xx0 = v0 ? sVec[c0] : 0.0f;\n"
        "            float xx1 = v1 ? sVec[c1] : 0.0f;\n"
        "            float rp_loc = 0.0f, n_ax = 0.0f, n_z = 0.0f;\n"
        "            float aty0 = 0.0f, aty1 = 0.0f;\n"
        "            for (uint k = 0u; k < rcnt; k++) {\n"
        "                float ax = simd_sum(fma(ar[k].x, xx0, ar[k].y * xx1));\n"
        "                float y_own = 0.0f;\n"
        "                if (ln == k) {\n"
        "                    float viol = max(max(lc - ax, ax - uc), 0.0f);\n"
        "                    rp_loc = max(rp_loc, max(viol, abs(ax - zc)));\n"
        "                    n_ax = max(n_ax, abs(ax)); n_z = max(n_z, abs(zc));\n"
        "                    y_own = yc;\n"
        "                }\n"
        "                float yi = simd_broadcast(y_own, k);\n"
        "                aty0 = fma(yi, ar[k].x, aty0);\n"
        "                aty1 = fma(yi, ar[k].y, aty1);\n"
        "            }\n"
        "            if (v0) sW[sg * 64u + c0] = aty0;\n"
        "            if (v1) sW[sg * 64u + c1] = aty1;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float atyj = 0.0f;\n"
        "            if (valid_tid) {\n"
        "                atyj = ((sW[tid] + sW[64u + tid] + sW[128u + tid] + sW[192u + tid]) +\n"
        "                        (sW[256u + tid] + sW[320u + tid] + sW[384u + tid] + sW[448u + tid])) +\n"
        "                       (has_box ? ybj : 0.0f);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float pxp = 0.0f;\n"
        "            if (valid64 && k_beg < k_end) {\n"
        "                device const float *pr = Pg + (ulong)row64 * n;\n"
        "                for (uint k = k_beg; k < k_end; k++) pxp = fma(pr[k], sVec[k], pxp);\n"
        "            }\n"
        "            sW[ch4 * 64u + row64] = pxp;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float rd_loc = 0.0f, ds_loc = 0.0f;\n"
        "            if (valid_tid) {\n"
        "                float pxj = sW[tid] + sW[64u + tid] + sW[128u + tid] + sW[192u + tid];\n"
        "                if (has_box) {\n"
        "                    float viol = max(max(lbj - xj, xj - ubj), 0.0f);\n"
        "                    rp_loc = max(rp_loc, max(viol, abs(xj - zbj)));\n"
        "                    n_ax = max(n_ax, abs(xj)); n_z = max(n_z, abs(zbj));\n"
        "                }\n"
        "                rd_loc = abs(pxj + qj + atyj);\n"
        "                ds_loc = max(abs(pxj), max(abs(atyj), abs(qj)));\n"
        "            }\n"
        "            float rp_s = simd_max(rp_loc), ps_s = simd_max(max(n_ax, n_z));\n"
        "            float rd_s = simd_max(rd_loc), ds_s = simd_max(ds_loc);\n"
        "            if (ln == 0u) {\n"
        "                sRed[sg * 4u + 0u] = rp_s; sRed[sg * 4u + 1u] = ps_s;\n"
        "                sRed[sg * 4u + 2u] = rd_s; sRed[sg * 4u + 3u] = ds_s;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float rp = max(max(max(sRed[0], sRed[4]), max(sRed[8], sRed[12])),\n"
        "                           max(max(sRed[16], sRed[20]), max(sRed[24], sRed[28])));\n"
        "            float ps = max(max(max(sRed[1], sRed[5]), max(sRed[9], sRed[13])),\n"
        "                           max(max(sRed[17], sRed[21]), max(sRed[25], sRed[29])));\n"
        "            float rd = max(max(max(sRed[2], sRed[6]), max(sRed[10], sRed[14])),\n"
        "                           max(max(sRed[18], sRed[22]), max(sRed[26], sRed[30])));\n"
        "            float ds = max(max(max(sRed[3], sRed[7]), max(sRed[11], sRed[15])),\n"
        "                           max(max(sRed[19], sRed[23]), max(sRed[27], sRed[31])));\n"
        "            if (rp <= qp.eps_abs + qp.eps_rel * ps && rd <= qp.eps_abs + qp.eps_rel * ds) break;\n"
        "            if (qp.adaptive_rho != 0u && refactors < 4u && it + 1u < qp.max_iters && rp > 1e-12f && rd > 1e-12f) {\n"
        "                float ep = rp / max(ps, 1.0f), ed = rd / max(ds, 1.0f);\n"
        "                float ratio = sqrt(ep / ed);\n"
        "                if (ratio > 5.0f || ratio < 0.2f) {\n"
        "                    float rn = clamp(rho * ratio, 1e-4f, 1e4f);\n"
        "                    if (abs(rn - rho) > 0.05f * rho) {\n"
        "                        rho = rn; inv_rho = 1.0f / rho;\n"
        "                        sdiag = sigma + (has_box ? rho : 0.0f);\n"
        "                        for (uint col = ch4; col < n; col += 4u) {\n"
        "                            if (valid64 && row64 >= col) {\n"
        "                                float pv = 0.5f * (Pg[(ulong)row64 * n + col] + Pg[(ulong)col * n + row64]);\n"
        "                                sM[tri_off(col, row64, n)] = pv + (row64 == col ? sdiag : 0.0f);\n"
        "                            }\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        for (uint col = 0u; col < n; col++) {\n"
        "                            uint owner = col >> 1, is_hi = col & 1u;\n"
        "                            float acc0 = 0.0f, acc1 = 0.0f;\n"
        "                            for (uint k = 0u; k < rcnt; k++) {\n"
        "                                float ac = simd_broadcast(is_hi ? ar[k].y : ar[k].x, owner);\n"
        "                                acc0 = fma(ar[k].x, ac, acc0);\n"
        "                                acc1 = fma(ar[k].y, ac, acc1);\n"
        "                            }\n"
        "                            if (v0) sW[sg * 64u + c0] = acc0;\n"
        "                            if (v1) sW[sg * 64u + c1] = acc1;\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            if (valid_tid && tid >= col) {\n"
        "                                float tot = (sW[tid] + sW[64u + tid] + sW[128u + tid] + sW[192u + tid]) +\n"
        "                                            (sW[256u + tid] + sW[320u + tid] + sW[384u + tid] + sW[448u + tid]);\n"
        "                                sM[tri_off(col, tid, n)] = fma(rho, tot, sM[tri_off(col, tid, n)]);\n"
        "                            }\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        }\n"
        "                        for (uint k = 0u; k < n; k++) {\n"
        "                            uint kb = k * n - ((k * (k - 1u)) >> 1);\n"
        "                            if (tid == k) {\n"
        "                                float lkk = sqrt(max(sM[kb], 1e-30f));\n"
        "                                sM[kb] = lkk;\n"
        "                                sVec[0] = 1.0f / lkk;\n"
        "                            }\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            float il = sVec[0];\n"
        "                            if (valid_tid && tid > k) sM[kb + (tid - k)] *= il;\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            float lik = (valid64 && row64 > k) ? sM[kb + (row64 - k)] : 0.0f;\n"
        "                            for (uint j = k + 1u + ch4; j < n; j += 4u) {\n"
        "                                float ljk = sM[kb + (j - k)];\n"
        "                                uint jb = j * n - ((j * (j - 1u)) >> 1);\n"
        "                                if (valid64 && row64 >= j) sM[jb + (row64 - j)] = fma(-lik, ljk, sM[jb + (row64 - j)]);\n"
        "                            }\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        }\n"
        "                        for (uint i = 0u; i < n; i++) {\n"
        "                            uint ib = i * n - ((i * (i - 1u)) >> 1);\n"
        "                            float il = 1.0f / sM[ib];\n"
        "                            float s = 0.0f;\n"
        "                            if (tid < i) {\n"
        "                                uint jb = tid * n - ((tid * (tid - 1u)) >> 1);\n"
        "                                for (uint p = tid; p < i; p++) {\n"
        "                                    uint pb = p * n - ((p * (p - 1u)) >> 1);\n"
        "                                    s = fma(sM[pb + (i - p)], sM[jb + (p - tid)], s);\n"
        "                                }\n"
        "                            }\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            if (tid < i) sM[tri_off(tid, i, n)] = -s * il;\n"
        "                            if (tid == i) sM[ib] = il;\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        }\n"
        "                        for (uint col = 0u; col < n; col++) {\n"
        "                            uint cb = col * n - ((col * (col - 1u)) >> 1);\n"
        "                            float s = 0.0f;\n"
        "                            if (valid_tid && tid >= col) {\n"
        "                                uint tb = tid * n - ((tid * (tid - 1u)) >> 1);\n"
        "                                for (uint p = tid; p < n; p++) s = fma(sM[cb + (p - col)], sM[tb + (p - tid)], s);\n"
        "                            }\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            if (valid_tid && tid >= col) sM[cb + (tid - col)] = s;\n"
        "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        }\n"
        "                        float gr0 = 0.0f, gr1 = 0.0f;\n"
        "                        for (uint k = 0u; k < rcnt; k++) {\n"
        "                            float wk = simd_broadcast(fma(rho, zc, -yc), k);\n"
        "                            gr0 = fma(wk, ar[k].x, gr0);\n"
        "                            gr1 = fma(wk, ar[k].y, gr1);\n"
        "                        }\n"
        "                        if (v0) sW[sg * 64u + c0] = gr0;\n"
        "                        if (v1) sW[sg * 64u + c1] = gr1;\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        if (valid_tid) {\n"
        "                            gj = (sW[tid] + sW[64u + tid] + sW[128u + tid] + sW[192u + tid]) +\n"
        "                                 (sW[256u + tid] + sW[320u + tid] + sW[384u + tid] + sW[448u + tid]);\n"
        "                        }\n"
        "                        refactors++;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (valid_tid) xog[tid] = xj;\n"
        "    if (qp.has_y_out != 0u && has_c) yog[rbase + ln] = yc;\n"
        "}\n"
        "\n"
        "// n <= 32 fallback (m == 0 or m > 64): 1 simdgroup (32T) per QP problem\n"
        "kernel void qp_admm_sg32(\n"
        "    constant QpP &qp [[buffer(0)]],\n"
        "    device const float *P_all [[buffer(1)]],\n"
        "    device const float *q_all [[buffer(2)]],\n"
        "    device const float *A_all [[buffer(3)]],\n"
        "    device const float *l_all [[buffer(4)]],\n"
        "    device const float *u_all [[buffer(5)]],\n"
        "    device const float *lb_all [[buffer(6)]],\n"
        "    device const float *ub_all [[buffer(7)]],\n"
        "    device float *x_out [[buffer(8)]],\n"
        "    device float *y_out [[buffer(9)]],\n"
        "    device float *zc_ws [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint b = qp.b_start + tgid;\n"
        "    if (b >= qp.b_end) return;\n"
        "    uint n = qp.n, m = qp.m;\n"
        "    uint pa = qp.shared_pa ? 0u : b;\n"
        "    device const float *Pg = P_all + (ulong)pa * n * n;\n"
        "    device const float *qg = q_all + (ulong)b * n;\n"
        "    device const float *Ag = A_all + (ulong)pa * m * n;\n"
        "    device const float *lg = l_all + (ulong)b * m;\n"
        "    device const float *ug = u_all + (ulong)b * m;\n"
        "    device const float *lbg = lb_all + (ulong)b * n;\n"
        "    device const float *ubg = ub_all + (ulong)b * n;\n"
        "    device float *xog = x_out + (ulong)b * n;\n"
        "    device float *yog = y_out + (ulong)b * m;\n"
        "    bool has_box = (qp.has_lb != 0u || qp.has_ub != 0u);\n"
        "\n"
        "    // Ultra-high-occupancy M^{-1} + single-pass coalesced QP ADMM (n<=32, 4.35 KiB TG RAM -> 7 TGs/core!)\n"
        "    threadgroup float sM[32 * 33];\n"
        "    threadgroup float sVec[32];\n"
        "    float qj = (tid < n) ? qg[tid] : 0.0f;\n"
        "    float lbj = (tid < n && qp.has_lb != 0u) ? lbg[tid] : -INFINITY;\n"
        "    float ubj = (tid < n && qp.has_ub != 0u) ? ubg[tid] : INFINITY;\n"
        "\n"
        "    // Auto rho matching CPU scale-invariant formula\n"
        "    float p_diag = (tid < n) ? Pg[(ulong)tid * n + tid] : 0.0f;\n"
        "    float trP = simd_sum(p_diag);\n"
        "    float rho = qp.rho;\n"
        "    if (rho <= 0.0f) {\n"
        "        float mean_p = trP / float(n);\n"
        "        float mean_a = 1.0f;\n"
        "        if (m > 0u) {\n"
        "            float a2 = 0.0f;\n"
        "            if (tid < n) {\n"
        "                for (uint i = 0u; i < m; i++) { float av = Ag[(ulong)i * n + tid]; a2 = fma(av, av, a2); }\n"
        "            }\n"
        "            mean_a = max(simd_sum(a2) / float(m), 0.05f);\n"
        "        }\n"
        "        rho = (mean_p > 0.0f) ? clamp(mean_p / mean_a, 0.1f, 1000.0f) : clamp(1.0f / mean_a, 0.1f, 1000.0f);\n"
        "    }\n"
        "    float inv_rho = 1.0f / rho;\n"
        "    float sigma = qp.sigma;\n"
        "    float alpha = qp.alpha;\n"
        "    float oma = 1.0f - alpha;\n"
        "    float sdiag = sigma + (has_box ? rho : 0.0f);\n"
        "\n"
        "    // Form M = P + sdiag*I + rho*A^T*A (reads A ONCE via simd_broadcast!), Cholesky -> M^{-1}\n"
        "    for (uint col = 0u; col < n; col++) {\n"
        "        float v = 0.0f;\n"
        "        if (tid < n && tid >= col) {\n"
        "            v = 0.5f * (Pg[(ulong)tid * n + col] + Pg[(ulong)col * n + tid]);\n"
        "            if (tid == col) v += sdiag;\n"
        "        }\n"
        "        sM[col * 33u + tid] = v;\n"
        "    }\n"
        "    if (m > 0u) {\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            float ai = (tid < n) ? Ag[(ulong)i * n + tid] : 0.0f;\n"
        "            float rai = rho * ai;\n"
        "            for (uint col = 0u; col < n; col++) {\n"
        "                float ac = simd_broadcast(ai, col);\n"
        "                if (tid >= col && tid < n) sM[col * 33u + tid] = fma(rai, ac, sM[col * 33u + tid]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Cholesky L in sM\n"
        "    for (uint k = 0u; k < n; k++) {\n"
        "        float lkk = sqrt(max(sM[k * 33u + k], 1e-30f));\n"
        "        float inv_lkk = 1.0f / lkk;\n"
        "        if (tid == k) sM[k * 33u + k] = lkk;\n"
        "        if (tid > k && tid < n) sM[k * 33u + tid] *= inv_lkk;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float lik = (tid > k && tid < n) ? sM[k * 33u + tid] : 0.0f;\n"
        "        for (uint j = k + 1u; j < n; j++) {\n"
        "            float ljk = sM[k * 33u + j];\n"
        "            if (tid >= j && tid < n) sM[j * 33u + tid] = fma(-lik, ljk, sM[j * 33u + tid]);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // In-place L -> U = L^{-1} (row by row)\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        float inv_lii = 1.0f / sM[i * 33u + i];\n"
        "        float s = 0.0f;\n"
        "        if (tid < i) {\n"
        "            for (uint p = tid; p < i; p++) s = fma(sM[p * 33u + i], sM[tid * 33u + p], s);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < i) sM[tid * 33u + i] = -s * inv_lii;\n"
        "        if (tid == i) sM[i * 33u + i] = inv_lii;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // In-place U -> full symmetric M^{-1} = U^T * U\n"
        "    for (uint col = 0u; col < n; col++) {\n"
        "        float s = 0.0f;\n"
        "        if (tid >= col && tid < n) {\n"
        "            for (uint p = tid; p < n; p++) s = fma(sM[col * 33u + p], sM[tid * 33u + p], s);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid >= col && tid < n) { sM[col * 33u + tid] = s; sM[tid * 33u + col] = s; }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    float xj = 0.0f, zbj = has_box ? clamp(0.0f, lbj, ubj) : 0.0f, ybj = 0.0f, gj = 0.0f;\n"
        "    float z_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
        "    float y_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
        "    float l_reg[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};\n"
        "    float u_reg[4] = {INFINITY, INFINITY, INFINITY, INFINITY};\n"
        "    bool z_in_reg = (m <= 128u);\n"
        "    device float *z_dev = zc_ws + (ulong)tgid * 2ul * (ulong)max(m, 1u);\n"
        "    device float *y_dev = z_dev + max(m, 1u);\n"
        "    if (z_in_reg) {\n"
        "        for (uint s = 0u; s < 4u; s++) {\n"
        "            uint idx = s * 32u + tid;\n"
        "            if (idx < m) {\n"
        "                l_reg[s] = lg[idx]; u_reg[s] = ug[idx];\n"
        "                z_reg[s] = clamp(0.0f, l_reg[s], u_reg[s]);\n"
        "            }\n"
        "        }\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            float zi = simd_broadcast(z_reg[i >> 5], i & 31u);\n"
        "            if (zi != 0.0f && tid < n) gj = fma(rho * zi, Ag[(ulong)i * n + tid], gj);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint i = tid; i < m; i += 32u) {\n"
        "            z_dev[i] = clamp(0.0f, lg[i], ug[i]);\n"
        "            y_dev[i] = 0.0f;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_device);\n"
        "        if (tid < n) {\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float zi = z_dev[i];\n"
        "                if (zi != 0.0f) gj = fma(rho * zi, Ag[(ulong)i * n + tid], gj);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    uint refactors = 0u;\n"
        "    for (uint it = 0u; it < qp.max_iters; it++) {\n"
        "        // 1. Shuffle-free parallel solve xt = M^{-1} * rhs\n"
        "        float rj = (tid < n) ? (fma(sigma, xj, -qj) + gj + (has_box ? fma(rho, zbj, -ybj) : 0.0f)) : 0.0f;\n"
        "        sVec[tid] = rj;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float xtj = 0.0f;\n"
        "        if (tid < n) {\n"
        "            for (uint k = 0u; k < n; k++) xtj = fma(sM[k * 33u + tid], sVec[k], xtj);\n"
        "        }\n"
        "        xj = (tid < n) ? fma(alpha, xtj, oma * xj) : 0.0f;\n"
        "        if (has_box && tid < n) {\n"
        "            float vb = fma(alpha, xtj, oma * zbj);\n"
        "            float znew = clamp(vb + inv_rho * ybj, lbj, ubj);\n"
        "            ybj += rho * (vb - znew);\n"
        "            zbj = znew;\n"
        "        }\n"
        "        // 2. SINGLE-PASS 2-row unrolled 100%-coalesced A read: Ax + proj + dual + A^T w!\n"
        "        gj = 0.0f;\n"
        "        if (z_in_reg) {\n"
        "            uint i = 0u;\n"
        "            for (; i + 1u < m; i += 2u) {\n"
        "                float a0 = (tid < n) ? Ag[(ulong)i * n + tid] : 0.0f;\n"
        "                float a1 = (tid < n) ? Ag[(ulong)(i + 1u) * n + tid] : 0.0f;\n"
        "                float ax0 = simd_sum(a0 * xtj);\n"
        "                float ax1 = simd_sum(a1 * xtj);\n"
        "                uint s0 = i >> 5, ln0 = i & 31u;\n"
        "                uint s1 = (i + 1u) >> 5, ln1 = (i + 1u) & 31u;\n"
        "                float w0_own = 0.0f, w1_own = 0.0f;\n"
        "                if (tid == ln0) {\n"
        "                    float vc = fma(alpha, ax0, oma * z_reg[s0]);\n"
        "                    float zn = clamp(vc + inv_rho * y_reg[s0], l_reg[s0], u_reg[s0]);\n"
        "                    float yn = y_reg[s0] + rho * (vc - zn);\n"
        "                    z_reg[s0] = zn; y_reg[s0] = yn;\n"
        "                    w0_own = fma(rho, zn, -yn);\n"
        "                }\n"
        "                if (tid == ln1) {\n"
        "                    float vc = fma(alpha, ax1, oma * z_reg[s1]);\n"
        "                    float zn = clamp(vc + inv_rho * y_reg[s1], l_reg[s1], u_reg[s1]);\n"
        "                    float yn = y_reg[s1] + rho * (vc - zn);\n"
        "                    z_reg[s1] = zn; y_reg[s1] = yn;\n"
        "                    w1_own = fma(rho, zn, -yn);\n"
        "                }\n"
        "                float w0 = simd_broadcast(w0_own, ln0);\n"
        "                float w1 = simd_broadcast(w1_own, ln1);\n"
        "                if (tid < n) gj = fma(w1, a1, fma(w0, a0, gj));\n"
        "            }\n"
        "            if (i < m) {\n"
        "                float aij = (tid < n) ? Ag[(ulong)i * n + tid] : 0.0f;\n"
        "                float ax = simd_sum(aij * xtj);\n"
        "                uint s = i >> 5, ln = i & 31u;\n"
        "                float w_own = 0.0f;\n"
        "                if (tid == ln) {\n"
        "                    float vc = fma(alpha, ax, oma * z_reg[s]);\n"
        "                    float zn = clamp(vc + inv_rho * y_reg[s], l_reg[s], u_reg[s]);\n"
        "                    float yn = y_reg[s] + rho * (vc - zn);\n"
        "                    z_reg[s] = zn; y_reg[s] = yn;\n"
        "                    w_own = fma(rho, zn, -yn);\n"
        "                }\n"
        "                float wi = simd_broadcast(w_own, ln);\n"
        "                if (tid < n) gj = fma(wi, aij, gj);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float aij = (tid < n) ? Ag[(ulong)i * n + tid] : 0.0f;\n"
        "                float ax = simd_sum(aij * xtj);\n"
        "                float w0 = 0.0f;\n"
        "                if (tid == 0u) {\n"
        "                    float zi = z_dev[i], yi = y_dev[i];\n"
        "                    float vc = fma(alpha, ax, oma * zi);\n"
        "                    float zn = clamp(vc + inv_rho * yi, lg[i], ug[i]);\n"
        "                    float yn = yi + rho * (vc - zn);\n"
        "                    z_dev[i] = zn; y_dev[i] = yn;\n"
        "                    w0 = fma(rho, zn, -yn);\n"
        "                }\n"
        "                float wi = simd_broadcast(w0, 0u);\n"
        "                if (tid < n) gj = fma(wi, aij, gj);\n"
        "            }\n"
        "        }\n"
        "        if ((it + 1u) % qp.check_interval == 0u || it + 1u == qp.max_iters) {\n"
        "            sVec[tid] = xj;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float rp_loc = 0.0f, n_ax = 0.0f, n_z = 0.0f;\n"
        "            float atyj = has_box ? ybj : 0.0f;\n"
        "            if (z_in_reg) {\n"
        "                for (uint i = 0u; i < m; i++) {\n"
        "                    float aij = (tid < n) ? Ag[(ulong)i * n + tid] : 0.0f;\n"
        "                    float ax = simd_sum(aij * xj);\n"
        "                    uint s = i >> 5, ln = i & 31u;\n"
        "                    float y_own = 0.0f;\n"
        "                    if (tid == ln) {\n"
        "                        float viol = max(max(l_reg[s] - ax, ax - u_reg[s]), 0.0f);\n"
        "                        rp_loc = max(rp_loc, max(viol, abs(ax - z_reg[s])));\n"
        "                        n_ax = max(n_ax, abs(ax));\n"
        "                        n_z = max(n_z, abs(z_reg[s]));\n"
        "                        y_own = y_reg[s];\n"
        "                    }\n"
        "                    float yi = simd_broadcast(y_own, ln);\n"
        "                    if (tid < n) atyj = fma(yi, aij, atyj);\n"
        "                }\n"
        "            } else {\n"
        "                simdgroup_barrier(mem_flags::mem_device);\n"
        "                for (uint i = 0u; i < m; i++) {\n"
        "                    float aij = (tid < n) ? Ag[(ulong)i * n + tid] : 0.0f;\n"
        "                    float ax = simd_sum(aij * xj);\n"
        "                    float y0 = 0.0f;\n"
        "                    if (tid == 0u) {\n"
        "                        float zi = z_dev[i]; y0 = y_dev[i];\n"
        "                        float viol = max(max(lg[i] - ax, ax - ug[i]), 0.0f);\n"
        "                        rp_loc = max(rp_loc, max(viol, abs(ax - zi)));\n"
        "                        n_ax = max(n_ax, abs(ax)); n_z = max(n_z, abs(zi));\n"
        "                    }\n"
        "                    float yi = simd_broadcast(y0, 0u);\n"
        "                    if (tid < n) atyj = fma(yi, aij, atyj);\n"
        "                }\n"
        "            }\n"
        "            if (has_box && tid < n) {\n"
        "                float viol = max(max(lbj - xj, xj - ubj), 0.0f);\n"
        "                rp_loc = max(rp_loc, max(viol, abs(xj - zbj)));\n"
        "                n_ax = max(n_ax, abs(xj)); n_z = max(n_z, abs(zbj));\n"
        "            }\n"
        "            float rp = simd_max(rp_loc);\n"
        "            float ps = max(simd_max(n_ax), simd_max(n_z));\n"
        "            float pxj = 0.0f;\n"
        "            if (tid < n) {\n"
        "                device const float *pr = Pg + (ulong)tid * n;\n"
        "                for (uint k = 0u; k < n; k++) pxj = fma(pr[k], sVec[k], pxj);\n"
        "            }\n"
        "            float rd_loc = (tid < n) ? abs(pxj + qj + atyj) : 0.0f;\n"
        "            float ds_loc = (tid < n) ? max(abs(pxj), max(abs(atyj), abs(qj))) : 0.0f;\n"
        "            float rd = simd_max(rd_loc);\n"
        "            float ds = simd_max(ds_loc);\n"
        "            if (rp <= qp.eps_abs + qp.eps_rel * ps && rd <= qp.eps_abs + qp.eps_rel * ds) {\n"
        "                break;\n"
        "            }\n"
        "            if (qp.adaptive_rho != 0u && refactors < 4u && it + 1u < qp.max_iters && rp > 1e-12f && rd > 1e-12f) {\n"
        "                float ep = rp / max(ps, 1.0f);\n"
        "                float ed = rd / max(ds, 1.0f);\n"
        "                float ratio = sqrt(ep / ed);\n"
        "                if (ratio > 5.0f || ratio < 0.2f) {\n"
        "                    float rn = clamp(rho * ratio, 1e-4f, 1e4f);\n"
        "                    if (abs(rn - rho) > 0.05f * rho) {\n"
        "                        rho = rn; inv_rho = 1.0f / rho;\n"
        "                        sdiag = sigma + (has_box ? rho : 0.0f);\n"
        "                        for (uint col = 0u; col < n; col++) {\n"
        "                            float v = 0.0f;\n"
        "                            if (tid < n && tid >= col) {\n"
        "                                v = 0.5f * (Pg[(ulong)tid * n + col] + Pg[(ulong)col * n + tid]);\n"
        "                                if (tid == col) v += sdiag;\n"
        "                            }\n"
        "                            sM[col * 33u + tid] = v;\n"
        "                        }\n"
        "                        if (m > 0u) {\n"
        "                            for (uint i = 0u; i < m; i++) {\n"
        "                                float ai = (tid < n) ? Ag[(ulong)i * n + tid] : 0.0f;\n"
        "                                float rai = rho * ai;\n"
        "                                for (uint col = 0u; col < n; col++) {\n"
        "                                    float ac = simd_broadcast(ai, col);\n"
        "                                    if (tid >= col && tid < n) sM[col * 33u + tid] = fma(rai, ac, sM[col * 33u + tid]);\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        for (uint k = 0u; k < n; k++) {\n"
        "                            float lkk = sqrt(max(sM[k * 33u + k], 1e-30f));\n"
        "                            float il = 1.0f / lkk;\n"
        "                            if (tid == k) sM[k * 33u + k] = lkk;\n"
        "                            if (tid > k && tid < n) sM[k * 33u + tid] *= il;\n"
        "                            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            float lik = (tid > k && tid < n) ? sM[k * 33u + tid] : 0.0f;\n"
        "                            for (uint j = k + 1u; j < n; j++) {\n"
        "                                float ljk = sM[k * 33u + j];\n"
        "                                if (tid >= j && tid < n) sM[j * 33u + tid] = fma(-lik, ljk, sM[j * 33u + tid]);\n"
        "                            }\n"
        "                            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        }\n"
        "                        for (uint i = 0u; i < n; i++) {\n"
        "                            float il = 1.0f / sM[i * 33u + i];\n"
        "                            float s = 0.0f;\n"
        "                            if (tid < i) { for (uint p = tid; p < i; p++) s = fma(sM[p * 33u + i], sM[tid * 33u + p], s); }\n"
        "                            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            if (tid < i) sM[tid * 33u + i] = -s * il;\n"
        "                            if (tid == i) sM[i * 33u + i] = il;\n"
        "                            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        }\n"
        "                        for (uint col = 0u; col < n; col++) {\n"
        "                            float s = 0.0f;\n"
        "                            if (tid >= col && tid < n) { for (uint p = tid; p < n; p++) s = fma(sM[col * 33u + p], sM[tid * 33u + p], s); }\n"
        "                            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                            if (tid >= col && tid < n) { sM[col * 33u + tid] = s; sM[tid * 33u + col] = s; }\n"
        "                            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        }\n"
        "                        gj = 0.0f;\n"
        "                        if (z_in_reg) {\n"
        "                            for (uint i = 0u; i < m; i++) {\n"
        "                                uint s = i >> 5, ln = i & 31u;\n"
        "                                float wi = simd_broadcast(fma(rho, z_reg[s], -y_reg[s]), ln);\n"
        "                                if (tid < n) gj = fma(wi, Ag[(ulong)i * n + tid], gj);\n"
        "                            }\n"
        "                        } else {\n"
        "                            for (uint i = 0u; i < m; i++) {\n"
        "                                if (tid < n) gj = fma(fma(rho, z_dev[i], -y_dev[i]), Ag[(ulong)i * n + tid], gj);\n"
        "                            }\n"
        "                        }\n"
        "                        refactors++;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (tid < n) xog[tid] = xj;\n"
        "    if (qp.has_y_out != 0u && m > 0u) {\n"
        "        if (z_in_reg) {\n"
        "            for (uint s = 0u; s < 4u; s++) {\n"
        "                uint idx = s * 32u + tid;\n"
        "                if (idx < m) yog[idx] = y_reg[s];\n"
        "            }\n"
        "        } else {\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "            for (uint i = tid; i < m; i += 32u) yog[i] = y_dev[i];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// n <= 64 fallback (m == 0 or m > 128): 64T (2 SG) per QP, packed lower M^{-1}\n"
        "kernel void qp_admm_sg64(\n"
        "    constant QpP &qp [[buffer(0)]],\n"
        "    device const float *P_all [[buffer(1)]],\n"
        "    device const float *q_all [[buffer(2)]],\n"
        "    device const float *A_all [[buffer(3)]],\n"
        "    device const float *l_all [[buffer(4)]],\n"
        "    device const float *u_all [[buffer(5)]],\n"
        "    device const float *lb_all [[buffer(6)]],\n"
        "    device const float *ub_all [[buffer(7)]],\n"
        "    device float *x_out [[buffer(8)]],\n"
        "    device float *y_out [[buffer(9)]],\n"
        "    device float *zc_ws [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint b = qp.b_start + tgid;\n"
        "    if (b >= qp.b_end) return;\n"
        "    uint n = qp.n, m = qp.m;\n"
        "    uint pa = qp.shared_pa ? 0u : b;\n"
        "    device const float *Pg = P_all + (ulong)pa * n * n;\n"
        "    device const float *qg = q_all + (ulong)b * n;\n"
        "    device const float *Ag = A_all + (ulong)pa * m * n;\n"
        "    device const float *lg = l_all + (ulong)b * m;\n"
        "    device const float *ug = u_all + (ulong)b * m;\n"
        "    device const float *lbg = lb_all + (ulong)b * n;\n"
        "    device const float *ubg = ub_all + (ulong)b * n;\n"
        "    device float *xog = x_out + (ulong)b * n;\n"
        "    device float *yog = y_out + (ulong)b * m;\n"
        "    bool has_box = (qp.has_lb != 0u || qp.has_ub != 0u);\n"
        "\n"
        "    // 64T (2 SG) per QP, packed lower M^{-1} (8.3 KiB) + MMA A^T A staging (2 KiB) + sTile (256B)\n"
        "    // Total TG RAM = 10.6 KiB -> 3 TGs/core (192T/core = 50% more occupancy!)\n"
        "    uint sg = tid >> 5, ln = tid & 31u;\n"
        "    bool valid = (tid < n);\n"
        "    threadgroup float sM[2080];\n"
        "    threadgroup float sStageA[64 * 8]; // 2 KiB (reused for sVec[64] + sW[128] + sRed[2]!)\n"
        "    threadgroup float sTile[64];       // 256B: 8x8 MMA tile + KKT reductions\n"
        "    threadgroup float *sVec = sStageA;\n"
        "    threadgroup float *sW = sStageA + 64u;\n"
        "    threadgroup float *sRed = sStageA + 192u;\n"
        "\n"
        "    float qj = valid ? qg[tid] : 0.0f;\n"
        "    float lbj = (valid && qp.has_lb != 0u) ? lbg[tid] : -INFINITY;\n"
        "    float ubj = (valid && qp.has_ub != 0u) ? ubg[tid] : INFINITY;\n"
        "\n"
        "    float p_sg = simd_sum(valid ? Pg[(ulong)tid * n + tid] : 0.0f);\n"
        "    if (ln == 0u) sRed[sg] = p_sg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float trP = sRed[0] + sRed[1];\n"
        "    float rho = qp.rho;\n"
        "    if (rho <= 0.0f) {\n"
        "        float mean_p = trP / float(n);\n"
        "        float mean_a = 1.0f;\n"
        "        if (m > 0u) {\n"
        "            float a2 = 0.0f;\n"
        "            if (valid) {\n"
        "                for (uint i = 0u; i < m; i++) { float av = Ag[(ulong)i * n + tid]; a2 = fma(av, av, a2); }\n"
        "            }\n"
        "            float a2_sg = simd_sum(a2);\n"
        "            if (ln == 0u) sRed[sg] = a2_sg;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            mean_a = max((sRed[0] + sRed[1]) / float(m), 0.05f);\n"
        "        }\n"
        "        rho = (mean_p > 0.0f) ? clamp(mean_p / mean_a, 0.1f, 1000.0f) : clamp(1.0f / mean_a, 0.1f, 1000.0f);\n"
        "    }\n"
        "    float inv_rho = 1.0f / rho;\n"
        "    float sigma = qp.sigma, alpha = qp.alpha, oma = 1.0f - alpha;\n"
        "    float sdiag = sigma + (has_box ? rho : 0.0f);\n"
        "\n"
        "    // Initialize packed lower triangle sM with symmetrized P + sdiag*I\n"
        "    for (uint col = 0u; col < n; col++) {\n"
        "        uint base = col * n - ((col * (col - 1u)) >> 1);\n"
        "        if (valid && tid >= col) {\n"
        "            float pv = 0.5f * (Pg[(ulong)tid * n + col] + Pg[(ulong)col * n + tid]);\n"
        "            sM[base + (tid - col)] = pv + (tid == col ? sdiag : 0.0f);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Hardware MMA accumulation of rho * A^T * A in 8-row chunks (2 KiB TG RAM)\n"
        "    if (m > 0u) {\n"
        "        uint nb8 = (n + 7u) >> 3;\n"
        "        uint n_pairs = (nb8 * (nb8 + 1u)) >> 1;\n"
        "        for (uint r0 = 0u; r0 < m; r0 += 8u) {\n"
        "            uint rlen = min(8u, m - r0);\n"
        "            for (uint r = 0u; r < 8u; r++) {\n"
        "                sStageA[tid * 8u + r] = (r < rlen && valid) ? Ag[(ulong)(r0 + r) * n + tid] : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (sg == 0u) {\n"
        "                for (uint p_idx = 0u; p_idx < n_pairs; p_idx++) {\n"
        "                    uint bi = 0u, rem = p_idx;\n"
        "                    while (rem > bi) { rem -= (bi + 1u); bi++; }\n"
        "                    uint bj = rem;\n"
        "                    uint i0 = bi * 8u, j0 = bj * 8u;\n"
        "                    simdgroup_float8x8 ai0, bj0, acc(0.0f);\n"
        "                    simdgroup_load(ai0, sStageA, 8, ulong2(0, i0), false);\n"
        "                    simdgroup_load(bj0, sStageA, 8, ulong2(0, j0), true);\n"
        "                    simdgroup_multiply_accumulate(acc, ai0, bj0, acc);\n"
        "                    simdgroup_store(acc, sTile, 8, ulong2(0, 0), false);\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    for (uint e = ln; e < 64u; e += 32u) {\n"
        "                        uint rr = i0 + (e >> 3), cc = j0 + (e & 7u);\n"
        "                        if (rr < n && cc <= rr) {\n"
        "                            sM[tri_off(cc, rr, n)] = fma(rho, sTile[e], sM[tri_off(cc, rr, n)]);\n"
        "                        }\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // 64-thread packed lower-triangular Cholesky L in sM (race-free across 2 SGs!)\n"
        "    for (uint k = 0u; k < n; k++) {\n"
        "        uint kb = k * n - ((k * (k - 1u)) >> 1);\n"
        "        if (tid == k) {\n"
        "            float lkk = sqrt(max(sM[kb], 1e-30f));\n"
        "            sM[kb] = lkk;\n"
        "            sVec[0] = 1.0f / lkk;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float inv_lkk = sVec[0];\n"
        "        if (valid && tid > k) sM[kb + (tid - k)] *= inv_lkk;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float lik = (valid && tid > k) ? sM[kb + (tid - k)] : 0.0f;\n"
        "        for (uint j = k + 1u; j < n; j++) {\n"
        "            float ljk = sM[kb + (j - k)];\n"
        "            uint jb = j * n - ((j * (j - 1u)) >> 1);\n"
        "            if (valid && tid >= j) sM[jb + (tid - j)] = fma(-lik, ljk, sM[jb + (tid - j)]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // In-place L -> U = L^{-1} in packed lower triangle sM\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        uint ib = i * n - ((i * (i - 1u)) >> 1);\n"
        "        float inv_lii = 1.0f / sM[ib];\n"
        "        float s = 0.0f;\n"
        "        if (tid < i) {\n"
        "            uint jb = tid * n - ((tid * (tid - 1u)) >> 1);\n"
        "            for (uint p = tid; p < i; p++) {\n"
        "                uint pb = p * n - ((p * (p - 1u)) >> 1);\n"
        "                s = fma(sM[pb + (i - p)], sM[jb + (p - tid)], s);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < i) sM[tri_off(tid, i, n)] = -s * inv_lii;\n"
        "        if (tid == i) sM[ib] = inv_lii;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // In-place U -> packed lower-triangular M^{-1} = U^T * U in sM!\n"
        "    for (uint col = 0u; col < n; col++) {\n"
        "        uint cb = col * n - ((col * (col - 1u)) >> 1);\n"
        "        float s = 0.0f;\n"
        "        if (valid && tid >= col) {\n"
        "            uint tb = tid * n - ((tid * (tid - 1u)) >> 1);\n"
        "            for (uint p = tid; p < n; p++) {\n"
        "                s = fma(sM[cb + (p - col)], sM[tb + (p - tid)], s);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid && tid >= col) sM[cb + (tid - col)] = s;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    float xj = 0.0f, gj = 0.0f;\n"
        "    float zbj = has_box ? clamp(0.0f, lbj, ubj) : 0.0f, ybj = 0.0f;\n"
        "    float z_reg[2] = {0.0f, 0.0f}, y_reg[2] = {0.0f, 0.0f};\n"
        "    float l_reg[2] = {-INFINITY, -INFINITY}, u_reg[2] = {INFINITY, INFINITY};\n"
        "    bool z_in_reg = (m <= 128u);\n"
        "    device float *z_dev = zc_ws + (ulong)tgid * 2ul * (ulong)max(m, 1u);\n"
        "    device float *y_dev = z_dev + max(m, 1u);\n"
        "    // In qp_admm_sg64: z_reg/y_reg mapped by (sg = i&1, owner = (i>>1)&31, slot = i>>6)\n"
        "    if (z_in_reg) {\n"
        "        for (uint s = 0u; s < 2u; s++) {\n"
        "            uint r = s * 32u + ln;\n"
        "            uint idx = (r << 1) | sg;\n"
        "            if (idx < m) {\n"
        "                l_reg[s] = lg[idx]; u_reg[s] = ug[idx];\n"
        "                z_reg[s] = clamp(0.0f, l_reg[s], u_reg[s]);\n"
        "                sW[idx] = rho * z_reg[s];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid) {\n"
        "            for (uint i = 0u; i < m; i++) gj = fma(sW[i], Ag[(ulong)i * n + tid], gj);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint i = tid; i < m; i += 64u) { z_dev[i] = clamp(0.0f, lg[i], ug[i]); y_dev[i] = 0.0f; }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        if (valid) {\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float zi = z_dev[i];\n"
        "                if (zi != 0.0f) gj = fma(rho * zi, Ag[(ulong)i * n + tid], gj);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint my_tri = valid ? (tid * n - ((tid * (tid - 1u)) >> 1)) : 0u;\n"
        "    uint k0_sg = ln << 1, k1_sg = k0_sg + 1u;\n"
        "    bool vk0 = (k0_sg < n), vk1 = (k1_sg < n);\n"
        "\n"
        "    for (uint it = 0u; it < qp.max_iters; it++) {\n"
        "        // 1. Shuffle-free 64-thread parallel solve xt = M^{-1} * rhs\n"
        "        float rj = valid ? (fma(sigma, xj, -qj) + gj + (has_box ? fma(rho, zbj, -ybj) : 0.0f)) : 0.0f;\n"
        "        sVec[tid] = rj;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float xtj = 0.0f;\n"
        "        if (valid) {\n"
        "            uint idx = tid, step = n - 1u;\n"
        "            for (uint k = 0u; k < tid; k++) {\n"
        "                xtj = fma(sM[idx], sVec[k], xtj);\n"
        "                idx += step; step--;\n"
        "            }\n"
        "            for (uint k = tid; k < n; k++) {\n"
        "                xtj = fma(sM[my_tri + (k - tid)], sVec[k], xtj);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sVec[tid] = xtj;\n"
        "        xj = valid ? fma(alpha, xtj, oma * xj) : 0.0f;\n"
        "        if (has_box && valid) {\n"
        "            float vb = fma(alpha, xtj, oma * zbj);\n"
        "            float zn = clamp(vb + inv_rho * ybj, lbj, ubj);\n"
        "            ybj += rho * (vb - zn); zbj = zn;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // 2. SINGLE-PASS 2-SG 2-row unrolled float2 coalesced A read!\n"
        "        float xt0 = vk0 ? sVec[k0_sg] : 0.0f;\n"
        "        float xt1 = vk1 ? sVec[k1_sg] : 0.0f;\n"
        "        float g0 = 0.0f, g1 = 0.0f;\n"
        "        bool even_n = ((n & 1u) == 0u);\n"
        "        if (z_in_reg && even_n) {\n"
        "            uint i = sg;\n"
        "            for (; i + 2u < m; i += 4u) {\n"
        "                float2 av0 = vk0 ? ((device const float2 *)(Ag + (ulong)i * n))[ln] : float2(0.0f);\n"
        "                float2 av1 = vk0 ? ((device const float2 *)(Ag + (ulong)(i + 2u) * n))[ln] : float2(0.0f);\n"
        "                float ax0 = simd_sum(fma(av0.x, xt0, av0.y * xt1));\n"
        "                float ax1 = simd_sum(fma(av1.x, xt0, av1.y * xt1));\n"
        "                uint r0 = i >> 1, s0 = r0 >> 5, own0 = r0 & 31u;\n"
        "                uint r1 = (i + 2u) >> 1, s1 = r1 >> 5, own1 = r1 & 31u;\n"
        "                float w0_own = 0.0f, w1_own = 0.0f;\n"
        "                if (ln == own0) {\n"
        "                    float vc = fma(alpha, ax0, oma * z_reg[s0]);\n"
        "                    float zn = clamp(vc + inv_rho * y_reg[s0], l_reg[s0], u_reg[s0]);\n"
        "                    float yn = y_reg[s0] + rho * (vc - zn);\n"
        "                    z_reg[s0] = zn; y_reg[s0] = yn;\n"
        "                    w0_own = fma(rho, zn, -yn);\n"
        "                }\n"
        "                if (ln == own1) {\n"
        "                    float vc = fma(alpha, ax1, oma * z_reg[s1]);\n"
        "                    float zn = clamp(vc + inv_rho * y_reg[s1], l_reg[s1], u_reg[s1]);\n"
        "                    float yn = y_reg[s1] + rho * (vc - zn);\n"
        "                    z_reg[s1] = zn; y_reg[s1] = yn;\n"
        "                    w1_own = fma(rho, zn, -yn);\n"
        "                }\n"
        "                float w0 = simd_broadcast(w0_own, own0);\n"
        "                float w1 = simd_broadcast(w1_own, own1);\n"
        "                g0 = fma(w1, av1.x, fma(w0, av0.x, g0));\n"
        "                g1 = fma(w1, av1.y, fma(w0, av0.y, g1));\n"
        "            }\n"
        "            if (i < m) {\n"
        "                float2 av = vk0 ? ((device const float2 *)(Ag + (ulong)i * n))[ln] : float2(0.0f);\n"
        "                float ax = simd_sum(fma(av.x, xt0, av.y * xt1));\n"
        "                uint r = i >> 1, s = r >> 5, own = r & 31u;\n"
        "                float w_own = 0.0f;\n"
        "                if (ln == own) {\n"
        "                    float vc = fma(alpha, ax, oma * z_reg[s]);\n"
        "                    float zn = clamp(vc + inv_rho * y_reg[s], l_reg[s], u_reg[s]);\n"
        "                    float yn = y_reg[s] + rho * (vc - zn);\n"
        "                    z_reg[s] = zn; y_reg[s] = yn;\n"
        "                    w_own = fma(rho, zn, -yn);\n"
        "                }\n"
        "                float wi = simd_broadcast(w_own, own);\n"
        "                g0 = fma(wi, av.x, g0);\n"
        "                g1 = fma(wi, av.y, g1);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint i = sg; i < m; i += 2u) {\n"
        "                device const float *ar = Ag + (ulong)i * n;\n"
        "                float a0 = vk0 ? ar[k0_sg] : 0.0f;\n"
        "                float a1 = vk1 ? ar[k1_sg] : 0.0f;\n"
        "                float ax = simd_sum(fma(a0, xt0, a1 * xt1));\n"
        "                float wi;\n"
        "                if (z_in_reg) {\n"
        "                    uint r = i >> 1, s = r >> 5, own = r & 31u;\n"
        "                    float w_own = 0.0f;\n"
        "                    if (ln == own) {\n"
        "                        float vc = fma(alpha, ax, oma * z_reg[s]);\n"
        "                        float zn = clamp(vc + inv_rho * y_reg[s], l_reg[s], u_reg[s]);\n"
        "                        float yn = y_reg[s] + rho * (vc - zn);\n"
        "                        z_reg[s] = zn; y_reg[s] = yn;\n"
        "                        w_own = fma(rho, zn, -yn);\n"
        "                    }\n"
        "                    wi = simd_broadcast(w_own, own);\n"
        "                } else {\n"
        "                    float w0 = 0.0f;\n"
        "                    if (ln == 0u) {\n"
        "                        float zi = z_dev[i], yi = y_dev[i];\n"
        "                        float vc = fma(alpha, ax, oma * zi);\n"
        "                        float zn = clamp(vc + inv_rho * yi, lg[i], ug[i]);\n"
        "                        float yn = yi + rho * (vc - zn);\n"
        "                        z_dev[i] = zn; y_dev[i] = yn;\n"
        "                        w0 = fma(rho, zn, -yn);\n"
        "                    }\n"
        "                    wi = simd_broadcast(w0, 0u);\n"
        "                }\n"
        "                g0 = fma(wi, a0, g0);\n"
        "                g1 = fma(wi, a1, g1);\n"
        "            }\n"
        "        }\n"
        "        if (vk0) sW[sg * 64u + k0_sg] = g0;\n"
        "        if (vk1) sW[sg * 64u + k1_sg] = g1;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        gj = valid ? (sW[tid] + sW[64u + tid]) : 0.0f;\n"
        "\n"
        "        if ((it + 1u) % qp.check_interval == 0u || it + 1u == qp.max_iters) {\n"
        "            sVec[tid] = xj;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float xx0 = vk0 ? sVec[k0_sg] : 0.0f;\n"
        "            float xx1 = vk1 ? sVec[k1_sg] : 0.0f;\n"
        "            float rp_loc = 0.0f, n_ax = 0.0f, n_z = 0.0f;\n"
        "            float aty0 = 0.0f, aty1 = 0.0f;\n"
        "            for (uint i = sg; i < m; i += 2u) {\n"
        "                device const float *ar = Ag + (ulong)i * n;\n"
        "                float a0 = vk0 ? ar[k0_sg] : 0.0f;\n"
        "                float a1 = vk1 ? ar[k1_sg] : 0.0f;\n"
        "                float ax = simd_sum(fma(a0, xx0, a1 * xx1));\n"
        "                float yi;\n"
        "                if (z_in_reg) {\n"
        "                    uint r = i >> 1, s = r >> 5, own = r & 31u;\n"
        "                    float y_own = 0.0f;\n"
        "                    if (ln == own) {\n"
        "                        float viol = max(max(l_reg[s] - ax, ax - u_reg[s]), 0.0f);\n"
        "                        rp_loc = max(rp_loc, max(viol, abs(ax - z_reg[s])));\n"
        "                        n_ax = max(n_ax, abs(ax)); n_z = max(n_z, abs(z_reg[s]));\n"
        "                        y_own = y_reg[s];\n"
        "                    }\n"
        "                    yi = simd_broadcast(y_own, own);\n"
        "                } else {\n"
        "                    float y0 = 0.0f;\n"
        "                    if (ln == 0u) {\n"
        "                        float zi = z_dev[i]; y0 = y_dev[i];\n"
        "                        float viol = max(max(lg[i] - ax, ax - ug[i]), 0.0f);\n"
        "                        rp_loc = max(rp_loc, max(viol, abs(ax - zi)));\n"
        "                        n_ax = max(n_ax, abs(ax)); n_z = max(n_z, abs(zi));\n"
        "                    }\n"
        "                    yi = simd_broadcast(y0, 0u);\n"
        "                }\n"
        "                aty0 = fma(yi, a0, aty0);\n"
        "                aty1 = fma(yi, a1, aty1);\n"
        "            }\n"
        "            if (vk0) sW[sg * 64u + k0_sg] = aty0;\n"
        "            if (vk1) sW[sg * 64u + k1_sg] = aty1;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float atyj = (valid ? (sW[tid] + sW[64u + tid]) : 0.0f) + (has_box ? ybj : 0.0f);\n"
        "            if (has_box && valid) {\n"
        "                rp_loc = max(rp_loc, max(max(max(lbj - xj, xj - ubj), 0.0f), abs(xj - zbj)));\n"
        "                n_ax = max(n_ax, abs(xj)); n_z = max(n_z, abs(zbj));\n"
        "            }\n"
        "            float pxj = 0.0f;\n"
        "            if (valid) {\n"
        "                device const float *pr = Pg + (ulong)tid * n;\n"
        "                for (uint k = 0u; k < n; k++) pxj = fma(pr[k], sVec[k], pxj);\n"
        "            }\n"
        "            float rd_loc = valid ? abs(pxj + qj + atyj) : 0.0f;\n"
        "            float ds_loc = valid ? max(abs(pxj), max(abs(atyj), abs(qj))) : 0.0f;\n"
        "            float rp_s = simd_max(rp_loc), ps_s = simd_max(max(n_ax, n_z));\n"
        "            float rd_s = simd_max(rd_loc), ds_s = simd_max(ds_loc);\n"
        "            if (ln == 0u) {\n"
        "                sTile[sg * 4u + 0u] = rp_s; sTile[sg * 4u + 1u] = ps_s;\n"
        "                sTile[sg * 4u + 2u] = rd_s; sTile[sg * 4u + 3u] = ds_s;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float rp = max(sTile[0], sTile[4]);\n"
        "            float ps = max(sTile[1], sTile[5]);\n"
        "            float rd = max(sTile[2], sTile[6]);\n"
        "            float ds = max(sTile[3], sTile[7]);\n"
        "            if (rp <= qp.eps_abs + qp.eps_rel * ps && rd <= qp.eps_abs + qp.eps_rel * ds) break;\n"
        "        }\n"
        "    }\n"
        "    if (valid) xog[tid] = xj;\n"
        "    if (qp.has_y_out != 0u && m > 0u) {\n"
        "        if (z_in_reg) {\n"
        "            for (uint s = 0u; s < 2u; s++) {\n"
        "                uint r = s * 32u + ln;\n"
        "                uint idx = (r << 1) | sg;\n"
        "                if (idx < m) yog[idx] = y_reg[s];\n"
        "            }\n"
        "        } else {\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "            for (uint i = tid; i < m; i += 64u) yog[i] = y_dev[i];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General single-CB QP ADMM (65 <= n <= 4096): 128T (4 SG) per problem, L in L2-hot private scratch\n"
        "kernel void qp_admm_tg128(\n"
        "    constant QpP &qp [[buffer(0)]],\n"
        "    device const float *P_all [[buffer(1)]],\n"
        "    device const float *q_all [[buffer(2)]],\n"
        "    device const float *A_all [[buffer(3)]],\n"
        "    device const float *l_all [[buffer(4)]],\n"
        "    device const float *u_all [[buffer(5)]],\n"
        "    device const float *lb_all [[buffer(6)]],\n"
        "    device const float *ub_all [[buffer(7)]],\n"
        "    device float *x_out [[buffer(8)]],\n"
        "    device float *y_out [[buffer(9)]],\n"
        "    device float *ws_all [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint b = qp.b_start + tgid;\n"
        "    if (b >= qp.b_end) return;\n"
        "    uint n = qp.n, m = qp.m;\n"
        "    uint pa = qp.shared_pa ? 0u : b;\n"
        "    uint sg = tid >> 5, ln = tid & 31u;\n"
        "    device const float *Pg = P_all + (ulong)pa * n * n;\n"
        "    device const float *qg = q_all + (ulong)b * n;\n"
        "    device const float *Ag = A_all + (ulong)pa * m * n;\n"
        "    device const float *lg = l_all + (ulong)b * m;\n"
        "    device const float *ug = u_all + (ulong)b * m;\n"
        "    device const float *lbg = lb_all + (ulong)b * n;\n"
        "    device const float *ubg = ub_all + (ulong)b * n;\n"
        "    device float *xog = x_out + (ulong)b * n;\n"
        "    device float *yog = y_out + (ulong)b * m;\n"
        "    bool has_box = (qp.has_lb != 0u || qp.has_ub != 0u);\n"
        "\n"
        "    // Per-problem scratch layout: L[n*n] + x[n] + xt[n] + g[n] + zb[n] + yb[n] + zc[m] + yc[m]\n"
        "    ulong ws_per = (ulong)n * n + 5ul * n + 2ul * max(m, 1u);\n"
        "    device float *L = ws_all + (ulong)tgid * ws_per;\n"
        "    device float *vx = L + (ulong)n * n;\n"
        "    device float *vxt = vx + n;\n"
        "    device float *vg = vxt + n;\n"
        "    device float *vzb = vg + n;\n"
        "    device float *vyb = vzb + n;\n"
        "    device float *vzc = vyb + n;\n"
        "    device float *vyc = vzc + max(m, 1u);\n"
        "\n"
        "    threadgroup float sg_red[4];\n"
        "    threadgroup float g_scalar;\n"
        "\n"
        "    // Auto rho (scale-invariant)\n"
        "    float tr_loc = 0.0f;\n"
        "    for (uint i = tid; i < n; i += 128u) tr_loc += Pg[(ulong)i * n + i];\n"
        "    float tr_sg = simd_sum(tr_loc);\n"
        "    if (ln == 0u) sg_red[sg] = tr_sg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float tr_val = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];\n"
        "    float a2_loc = 0.0f;\n"
        "    if (qp.rho <= 0.0f && m > 0u) {\n"
        "        ulong mn = (ulong)m * n;\n"
        "        for (ulong k = tid; k < mn; k += 128ul) { float av = Ag[k]; a2_loc = fma(av, av, a2_loc); }\n"
        "    }\n"
        "    float a2_sg = simd_sum(a2_loc);\n"
        "    if (ln == 0u) sg_red[sg] = a2_sg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float rho_v = qp.rho;\n"
        "        if (rho_v <= 0.0f) {\n"
        "            float mean_p = tr_val / float(n);\n"
        "            float mean_a = (m > 0u) ? max((sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]) / float(m), 0.05f) : 1.0f;\n"
        "            rho_v = (mean_p > 0.0f) ? clamp(mean_p / mean_a, 0.1f, 1000.0f) : clamp(1.0f / mean_a, 0.1f, 1000.0f);\n"
        "        }\n"
        "        g_scalar = rho_v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float rho = g_scalar, inv_rho = 1.0f / rho;\n"
        "    float sigma = qp.sigma, alpha = qp.alpha, oma = 1.0f - alpha;\n"
        "    float sdiag = sigma + (has_box ? rho : 0.0f);\n"
        "\n"
        "    // Form column-major L[col * n + row] = P + sdiag*I + rho * A^T A\n"
        "    // For n <= 128 use MMA staging in 16-row chunks; else direct coalesced\n"
        "    for (uint col = 0u; col < n; col++) {\n"
        "        for (uint row = col + tid; row < n; row += 128u) {\n"
        "            float pv = 0.5f * (Pg[(ulong)row * n + col] + Pg[(ulong)col * n + row]);\n"
        "            L[(ulong)col * n + row] = pv + (row == col ? sdiag : 0.0f);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (m > 0u) {\n"
        "        if (n <= 128u) {\n"
        "            threadgroup float sA16[128 * 16]; // 8 KiB: A^T chunk [128][16]\n"
        "            threadgroup float sOut[4 * 64];   // 1 KiB: 1 8x8 tile per sg\n"
        "            uint nb8 = (n + 7u) >> 3;\n"
        "            uint n_pairs = (nb8 * (nb8 + 1u)) >> 1;\n"
        "            for (uint r0 = 0u; r0 < m; r0 += 16u) {\n"
        "                uint rlen = min(16u, m - r0);\n"
        "                for (uint r = 0u; r < 16u; r++) {\n"
        "                    sA16[tid * 16u + r] = (r < rlen && tid < n) ? Ag[(ulong)(r0 + r) * n + tid] : 0.0f;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint p_idx = sg; p_idx < n_pairs; p_idx += 4u) {\n"
        "                    // Map linear triangle index p_idx -> (bi, bj) with bj <= bi\n"
        "                    uint bi = 0u, rem = p_idx;\n"
        "                    while (rem > bi) { rem -= (bi + 1u); bi++; }\n"
        "                    uint bj = rem;\n"
        "                    uint i0 = bi * 8u, j0 = bj * 8u;\n"
        "                    simdgroup_float8x8 a0, a1, b0, b1, acc(0.0f);\n"
        "                    simdgroup_load(a0, sA16, 16, ulong2(0, i0), false);\n"
        "                    simdgroup_load(a1, sA16, 16, ulong2(8, i0), false);\n"
        "                    simdgroup_load(b0, sA16, 16, ulong2(0, j0), true);\n"
        "                    simdgroup_load(b1, sA16, 16, ulong2(8, j0), true);\n"
        "                    simdgroup_multiply_accumulate(acc, a0, b0, acc);\n"
        "                    simdgroup_multiply_accumulate(acc, a1, b1, acc);\n"
        "                    simdgroup_store(acc, sOut + sg * 64u, 8, ulong2(0, 0), false);\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    for (uint e = ln; e < 64u; e += 32u) {\n"
        "                        uint rr = i0 + (e >> 3), cc = j0 + (e & 7u);\n"
        "                        if (rr < n && cc <= rr) {\n"
        "                            L[(ulong)cc * n + rr] = fma(rho, sOut[sg * 64u + e], L[(ulong)cc * n + rr]);\n"
        "                        }\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                device const float *ar = Ag + (ulong)i * n;\n"
        "                for (uint col = 0u; col < n; col++) {\n"
        "                    float rac = rho * ar[col];\n"
        "                    if (rac == 0.0f) continue;\n"
        "                    for (uint row = col + tid; row < n; row += 128u) {\n"
        "                        L[(ulong)col * n + row] = fma(rac, ar[row], L[(ulong)col * n + row]);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Column-major Cholesky of L in L2-hot scratch\n"
        "    for (uint k = 0u; k < n; k++) {\n"
        "        if (tid == 0u) {\n"
        "            float lkk = sqrt(max(L[(ulong)k * n + k], 1e-30f));\n"
        "            L[(ulong)k * n + k] = lkk;\n"
        "            g_scalar = 1.0f / lkk;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        float inv_lkk = g_scalar;\n"
        "        for (uint row = k + 1u + tid; row < n; row += 128u) {\n"
        "            L[(ulong)k * n + row] *= inv_lkk;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        for (uint j = k + 1u; j < n; j++) {\n"
        "            float ljk = L[(ulong)k * n + j];\n"
        "            for (uint row = j + tid; row < n; row += 128u) {\n"
        "                L[(ulong)j * n + row] = fma(-L[(ulong)k * n + row], ljk, L[(ulong)j * n + row]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "\n"
        "    // In-place Cholesky-inverse M^{-1} = L^{-T} L^{-1} for n <= 256 (340x fewer barriers!)\n"
        "    bool use_minv = (n <= 256u);\n"
        "    threadgroup float sVec[256];\n"
        "    threadgroup float sW[256];\n"
        "    if (use_minv) {\n"
        "        // Step 1: L -> U = L^{-1} in-place (row by row)\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            float inv_lii = 1.0f / L[(ulong)i * n + i];\n"
        "            float u_tmp0 = 0.0f, u_tmp1 = 0.0f;\n"
        "            uint j0 = tid, j1 = tid + 128u;\n"
        "            if (j0 < i) {\n"
        "                float s = 0.0f;\n"
        "                for (uint p = j0; p < i; p++) s = fma(L[(ulong)p * n + i], L[(ulong)j0 * n + p], s);\n"
        "                u_tmp0 = -s * inv_lii;\n"
        "            }\n"
        "            if (j1 < i) {\n"
        "                float s = 0.0f;\n"
        "                for (uint p = j1; p < i; p++) s = fma(L[(ulong)p * n + i], L[(ulong)j1 * n + p], s);\n"
        "                u_tmp1 = -s * inv_lii;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "            if (j0 < i) L[(ulong)j0 * n + i] = u_tmp0;\n"
        "            if (j1 < i) L[(ulong)j1 * n + i] = u_tmp1;\n"
        "            if (tid == 0u) L[(ulong)i * n + i] = inv_lii;\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "        // Step 2: U -> full symmetric M^{-1} = U^T * U in-place\n"
        "        for (uint col = 0u; col < n; col++) {\n"
        "            float m0 = 0.0f, m1 = 0.0f;\n"
        "            uint r0 = tid, r1 = tid + 128u;\n"
        "            if (r0 >= col && r0 < n) {\n"
        "                for (uint p = r0; p < n; p++) m0 = fma(L[(ulong)col * n + p], L[(ulong)r0 * n + p], m0);\n"
        "            }\n"
        "            if (r1 >= col && r1 < n) {\n"
        "                for (uint p = r1; p < n; p++) m1 = fma(L[(ulong)col * n + p], L[(ulong)r1 * n + p], m1);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "            if (r0 >= col && r0 < n) { L[(ulong)col * n + r0] = m0; L[(ulong)r0 * n + col] = m0; }\n"
        "            if (r1 >= col && r1 < n) { L[(ulong)col * n + r1] = m1; L[(ulong)r1 * n + col] = m1; }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Initialize vectors\n"
        "    bool fast128 = (n <= 128u);\n"
        "    bool z_in_reg = (fast128 && m <= 256u);\n"
        "    uint k0_4 = ln << 2, k1_4 = k0_4 + 1u, k2_4 = k0_4 + 2u, k3_4 = k0_4 + 3u;\n"
        "    bool vk0_4 = (k0_4 < n), vk1_4 = (k1_4 < n), vk2_4 = (k2_4 < n), vk3_4 = (k3_4 < n);\n"
        "    float z_reg[2] = {0.0f, 0.0f}, y_reg[2] = {0.0f, 0.0f};\n"
        "    float l_reg[2] = {-INFINITY, -INFINITY}, u_reg[2] = {INFINITY, INFINITY};\n"
        "    for (uint j = tid; j < n; j += 128u) {\n"
        "        float lo = (qp.has_lb != 0u) ? lbg[j] : -INFINITY;\n"
        "        float hi = (qp.has_ub != 0u) ? ubg[j] : INFINITY;\n"
        "        vx[j] = 0.0f; vg[j] = 0.0f;\n"
        "        vzb[j] = has_box ? clamp(0.0f, lo, hi) : 0.0f;\n"
        "        vyb[j] = 0.0f;\n"
        "    }\n"
        "    if (z_in_reg) {\n"
        "        for (uint s = 0u; s < 2u; s++) {\n"
        "            uint r = s * 32u + ln;\n"
        "            uint idx = (r << 2) | sg;\n"
        "            if (idx < m) {\n"
        "                l_reg[s] = lg[idx]; u_reg[s] = ug[idx];\n"
        "                z_reg[s] = clamp(0.0f, l_reg[s], u_reg[s]);\n"
        "                sW[idx] = rho * z_reg[s];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < n) {\n"
        "            float gi = 0.0f;\n"
        "            for (uint i = 0u; i < m; i++) gi = fma(sW[i], Ag[(ulong)i * n + tid], gi);\n"
        "            vg[tid] = gi;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        for (uint i = tid; i < m; i += 128u) {\n"
        "            vzc[i] = clamp(0.0f, lg[i], ug[i]);\n"
        "            vyc[i] = 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            float zi = vzc[i];\n"
        "            if (zi != 0.0f) {\n"
        "                for (uint j = tid; j < n; j += 128u) vg[j] = fma(rho * zi, Ag[(ulong)i * n + j], vg[j]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "\n"
        "    for (uint it = 0u; it < qp.max_iters; it++) {\n"
        "        if (use_minv) {\n"
        "            for (uint j = tid; j < n; j += 128u) {\n"
        "                float rhs = fma(sigma, vx[j], -qg[j]) + vg[j];\n"
        "                if (has_box) rhs += fma(rho, vzb[j], -vyb[j]);\n"
        "                sVec[j] = rhs;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            // 100% coalesced read of symmetric M^{-1}: L[k * n + tid]\n"
        "            float xt0 = 0.0f, xt1 = 0.0f;\n"
        "            if (tid < n) {\n"
        "                for (uint k = 0u; k < n; k++) xt0 = fma(L[(ulong)k * n + tid], sVec[k], xt0);\n"
        "            }\n"
        "            if (tid + 128u < n) {\n"
        "                uint j1 = tid + 128u;\n"
        "                for (uint k = 0u; k < n; k++) xt1 = fma(L[(ulong)k * n + j1], sVec[k], xt1);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid < n) {\n"
        "                sVec[tid] = xt0;\n"
        "                vx[tid] = fma(alpha, xt0, oma * vx[tid]);\n"
        "                vg[tid] = 0.0f;\n"
        "                if (has_box) {\n"
        "                    float lo = (qp.has_lb != 0u) ? lbg[tid] : -INFINITY;\n"
        "                    float hi = (qp.has_ub != 0u) ? ubg[tid] : INFINITY;\n"
        "                    float vb = fma(alpha, xt0, oma * vzb[tid]);\n"
        "                    float zn = clamp(vb + inv_rho * vyb[tid], lo, hi);\n"
        "                    vyb[tid] += rho * (vb - zn); vzb[tid] = zn;\n"
        "                }\n"
        "            }\n"
        "            if (tid + 128u < n) {\n"
        "                uint j1 = tid + 128u;\n"
        "                sVec[j1] = xt1;\n"
        "                vx[j1] = fma(alpha, xt1, oma * vx[j1]);\n"
        "                vg[j1] = 0.0f;\n"
        "                if (has_box) {\n"
        "                    float lo = (qp.has_lb != 0u) ? lbg[j1] : -INFINITY;\n"
        "                    float hi = (qp.has_ub != 0u) ? ubg[j1] : INFINITY;\n"
        "                    float vb = fma(alpha, xt1, oma * vzb[j1]);\n"
        "                    float zn = clamp(vb + inv_rho * vyb[j1], lo, hi);\n"
        "                    vyb[j1] += rho * (vb - zn); vzb[j1] = zn;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (fast128) {\n"
        "                // SINGLE-PASS 4-SG 100%-coalesced A read: Ax + proj + dual + A^T w!\n"
        "                float xt0_s = vk0_4 ? sVec[k0_4] : 0.0f;\n"
        "                float xt1_s = vk1_4 ? sVec[k1_4] : 0.0f;\n"
        "                float xt2_s = vk2_4 ? sVec[k2_4] : 0.0f;\n"
        "                float xt3_s = vk3_4 ? sVec[k3_4] : 0.0f;\n"
        "                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;\n"
        "                for (uint i = sg; i < m; i += 4u) {\n"
        "                    device const float *ar = Ag + (ulong)i * n;\n"
        "                    float a0 = vk0_4 ? ar[k0_4] : 0.0f;\n"
        "                    float a1 = vk1_4 ? ar[k1_4] : 0.0f;\n"
        "                    float a2 = vk2_4 ? ar[k2_4] : 0.0f;\n"
        "                    float a3 = vk3_4 ? ar[k3_4] : 0.0f;\n"
        "                    float ax = simd_sum(fma(a0, xt0_s, fma(a1, xt1_s, fma(a2, xt2_s, a3 * xt3_s))));\n"
        "                    float wi;\n"
        "                    if (z_in_reg) {\n"
        "                        uint r = i >> 2, s = r >> 5, own = r & 31u;\n"
        "                        float w_own = 0.0f;\n"
        "                        if (ln == own) {\n"
        "                            float vc = fma(alpha, ax, oma * z_reg[s]);\n"
        "                            float zn = clamp(vc + inv_rho * y_reg[s], l_reg[s], u_reg[s]);\n"
        "                            float yn = y_reg[s] + rho * (vc - zn);\n"
        "                            z_reg[s] = zn; y_reg[s] = yn;\n"
        "                            w_own = fma(rho, zn, -yn);\n"
        "                        }\n"
        "                        wi = simd_broadcast(w_own, own);\n"
        "                    } else {\n"
        "                        float w0 = 0.0f;\n"
        "                        if (ln == 0u) {\n"
        "                            float zi = vzc[i], yi = vyc[i];\n"
        "                            float vc = fma(alpha, ax, oma * zi);\n"
        "                            float zn = clamp(vc + inv_rho * yi, lg[i], ug[i]);\n"
        "                            float yn = yi + rho * (vc - zn);\n"
        "                            vzc[i] = zn; vyc[i] = yn;\n"
        "                            w0 = fma(rho, zn, -yn);\n"
        "                        }\n"
        "                        wi = simd_broadcast(w0, 0u);\n"
        "                    }\n"
        "                    g0 = fma(wi, a0, g0); g1 = fma(wi, a1, g1);\n"
        "                    g2 = fma(wi, a2, g2); g3 = fma(wi, a3, g3);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (sg == 0u) {\n"
        "                    if (vk0_4) sW[k0_4] = g0; if (vk1_4) sW[k1_4] = g1;\n"
        "                    if (vk2_4) sW[k2_4] = g2; if (vk3_4) sW[k3_4] = g3;\n"
        "                } else if (sg == 1u) {\n"
        "                    if (vk0_4) sW[128u + k0_4] = g0; if (vk1_4) sW[128u + k1_4] = g1;\n"
        "                    if (vk2_4) sW[128u + k2_4] = g2; if (vk3_4) sW[128u + k3_4] = g3;\n"
        "                } else if (sg == 2u) {\n"
        "                    if (vk0_4) sVec[k0_4] = g0; if (vk1_4) sVec[k1_4] = g1;\n"
        "                    if (vk2_4) sVec[k2_4] = g2; if (vk3_4) sVec[k3_4] = g3;\n"
        "                } else {\n"
        "                    if (vk0_4) sVec[128u + k0_4] = g0; if (vk1_4) sVec[128u + k1_4] = g1;\n"
        "                    if (vk2_4) sVec[128u + k2_4] = g2; if (vk3_4) sVec[128u + k3_4] = g3;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid < n) vg[tid] = sW[tid] + sW[128u + tid] + sVec[tid] + sVec[128u + tid];\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            } else {\n"
        "                float g0 = 0.0f, g1 = 0.0f;\n"
        "                for (uint i0 = 0u; i0 < m; i0 += 256u) {\n"
        "                    uint len = min(256u, m - i0);\n"
        "                    for (uint u = tid; u < len; u += 128u) {\n"
        "                        uint i = i0 + u;\n"
        "                        device const float *ar = Ag + (ulong)i * n;\n"
        "                        float ax = 0.0f;\n"
        "                        for (uint k = 0u; k < n; k++) ax = fma(ar[k], sVec[k], ax);\n"
        "                        float vc = fma(alpha, ax, oma * vzc[i]);\n"
        "                        float zn = clamp(vc + inv_rho * vyc[i], lg[i], ug[i]);\n"
        "                        float yn = vyc[i] + rho * (vc - zn);\n"
        "                        vzc[i] = zn; vyc[i] = yn;\n"
        "                        sW[u] = fma(rho, zn, -yn);\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (tid < n) {\n"
        "                        for (uint u = 0u; u < len; u++) g0 = fma(sW[u], Ag[(ulong)(i0 + u) * n + tid], g0);\n"
        "                    }\n"
        "                    if (tid + 128u < n) {\n"
        "                        for (uint u = 0u; u < len; u++) g1 = fma(sW[u], Ag[(ulong)(i0 + u) * n + (tid + 128u)], g1);\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                if (tid < n) vg[tid] = g0;\n"
        "                if (tid + 128u < n) vg[tid + 128u] = g1;\n"
        "                threadgroup_barrier(mem_flags::mem_device);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint j = tid; j < n; j += 128u) {\n"
        "                float rhs = fma(sigma, vx[j], -qg[j]) + vg[j];\n"
        "                if (has_box) rhs += fma(rho, vzb[j], -vyb[j]);\n"
        "                vxt[j] = rhs;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "            // Forward solve L y = vxt\n"
        "            for (uint k = 0u; k < n; k++) {\n"
        "                if (tid == 0u) {\n"
        "                    float yk = vxt[k] / L[(ulong)k * n + k];\n"
        "                    vxt[k] = yk;\n"
        "                    g_scalar = yk;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                float yk = g_scalar;\n"
        "                for (uint row = k + 1u + tid; row < n; row += 128u) {\n"
        "                    vxt[row] = fma(-L[(ulong)k * n + row], yk, vxt[row]);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device);\n"
        "            }\n"
        "            // Backward solve L^T xt = y\n"
        "            for (int kk = int(n) - 1; kk >= 0; kk--) {\n"
        "                uint k = uint(kk);\n"
        "                float acc = 0.0f;\n"
        "                for (uint row = k + 1u + tid; row < n; row += 128u) {\n"
        "                    acc = fma(L[(ulong)k * n + row], vxt[row], acc);\n"
        "                }\n"
        "                float s = simd_sum(acc);\n"
        "                if (ln == 0u) sg_red[sg] = s;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid == 0u) {\n"
        "                    float tot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];\n"
        "                    vxt[k] = (vxt[k] - tot) / L[(ulong)k * n + k];\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device);\n"
        "            }\n"
        "            for (uint j = tid; j < n; j += 128u) {\n"
        "                float xtj = vxt[j];\n"
        "                vx[j] = fma(alpha, xtj, oma * vx[j]);\n"
        "                vg[j] = 0.0f;\n"
        "                if (has_box) {\n"
        "                    float lo = (qp.has_lb != 0u) ? lbg[j] : -INFINITY;\n"
        "                    float hi = (qp.has_ub != 0u) ? ubg[j] : INFINITY;\n"
        "                    float vb = fma(alpha, xtj, oma * vzb[j]);\n"
        "                    float zn = clamp(vb + inv_rho * vyb[j], lo, hi);\n"
        "                    vyb[j] += rho * (vb - zn);\n"
        "                    vzb[j] = zn;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "            // Single-pass row-fused Ax + proj + dual + A^T w\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                device const float *ar = Ag + (ulong)i * n;\n"
        "                float acc = 0.0f;\n"
        "                for (uint j = tid; j < n; j += 128u) acc = fma(ar[j], vxt[j], acc);\n"
        "                float s = simd_sum(acc);\n"
        "                if (ln == 0u) sg_red[sg] = s;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid == 0u) {\n"
        "                    float ax = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];\n"
        "                    float vc = fma(alpha, ax, oma * vzc[i]);\n"
        "                    float zn = clamp(vc + inv_rho * vyc[i], lg[i], ug[i]);\n"
        "                    float yn = vyc[i] + rho * (vc - zn);\n"
        "                    vzc[i] = zn; vyc[i] = yn;\n"
        "                    g_scalar = fma(rho, zn, -yn);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float wi = g_scalar;\n"
        "                for (uint j = tid; j < n; j += 128u) vg[j] = fma(wi, ar[j], vg[j]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "        if ((it + 1u) % qp.check_interval == 0u || it + 1u == qp.max_iters) {\n"
        "            float rp_loc = 0.0f, n_ax = 0.0f, n_z = 0.0f;\n"
        "            if (fast128) {\n"
        "                if (tid < n) sVec[tid] = vx[tid];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float xx0 = vk0_4 ? sVec[k0_4] : 0.0f;\n"
        "                float xx1 = vk1_4 ? sVec[k1_4] : 0.0f;\n"
        "                float xx2 = vk2_4 ? sVec[k2_4] : 0.0f;\n"
        "                float xx3 = vk3_4 ? sVec[k3_4] : 0.0f;\n"
        "                float aty0 = 0.0f, aty1 = 0.0f, aty2 = 0.0f, aty3 = 0.0f;\n"
        "                for (uint i = sg; i < m; i += 4u) {\n"
        "                    device const float *ar = Ag + (ulong)i * n;\n"
        "                    float a0 = vk0_4 ? ar[k0_4] : 0.0f;\n"
        "                    float a1 = vk1_4 ? ar[k1_4] : 0.0f;\n"
        "                    float a2 = vk2_4 ? ar[k2_4] : 0.0f;\n"
        "                    float a3 = vk3_4 ? ar[k3_4] : 0.0f;\n"
        "                    float ax = simd_sum(fma(a0, xx0, fma(a1, xx1, fma(a2, xx2, a3 * xx3))));\n"
        "                    float yi;\n"
        "                    if (z_in_reg) {\n"
        "                        uint r = i >> 2, s = r >> 5, own = r & 31u;\n"
        "                        float y_own = 0.0f;\n"
        "                        if (ln == own) {\n"
        "                            float viol = max(max(l_reg[s] - ax, ax - u_reg[s]), 0.0f);\n"
        "                            rp_loc = max(rp_loc, max(viol, abs(ax - z_reg[s])));\n"
        "                            n_ax = max(n_ax, abs(ax)); n_z = max(n_z, abs(z_reg[s]));\n"
        "                            y_own = y_reg[s];\n"
        "                        }\n"
        "                        yi = simd_broadcast(y_own, own);\n"
        "                    } else {\n"
        "                        float y0 = 0.0f;\n"
        "                        if (ln == 0u) {\n"
        "                            float zi = vzc[i]; y0 = vyc[i];\n"
        "                            float viol = max(max(lg[i] - ax, ax - ug[i]), 0.0f);\n"
        "                            rp_loc = max(rp_loc, max(viol, abs(ax - zi)));\n"
        "                            n_ax = max(n_ax, abs(ax)); n_z = max(n_z, abs(zi));\n"
        "                        }\n"
        "                        yi = simd_broadcast(y0, 0u);\n"
        "                    }\n"
        "                    aty0 = fma(yi, a0, aty0); aty1 = fma(yi, a1, aty1);\n"
        "                    aty2 = fma(yi, a2, aty2); aty3 = fma(yi, a3, aty3);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (sg == 0u) {\n"
        "                    if (vk0_4) sW[k0_4] = aty0; if (vk1_4) sW[k1_4] = aty1;\n"
        "                    if (vk2_4) sW[k2_4] = aty2; if (vk3_4) sW[k3_4] = aty3;\n"
        "                } else if (sg == 1u) {\n"
        "                    if (vk0_4) sW[128u + k0_4] = aty0; if (vk1_4) sW[128u + k1_4] = aty1;\n"
        "                    if (vk2_4) sW[128u + k2_4] = aty2; if (vk3_4) sW[128u + k3_4] = aty3;\n"
        "                } else if (sg == 2u) {\n"
        "                    if (vk0_4) sVec[k0_4] = aty0; if (vk1_4) sVec[k1_4] = aty1;\n"
        "                    if (vk2_4) sVec[k2_4] = aty2; if (vk3_4) sVec[k3_4] = aty3;\n"
        "                } else {\n"
        "                    if (vk0_4) sVec[128u + k0_4] = aty0; if (vk1_4) sVec[128u + k1_4] = aty1;\n"
        "                    if (vk2_4) sVec[128u + k2_4] = aty2; if (vk3_4) sVec[128u + k3_4] = aty3;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid < n) {\n"
        "                    vxt[tid] = (sW[tid] + sW[128u + tid] + sVec[tid] + sVec[128u + tid]) + (has_box ? vyb[tid] : 0.0f);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            } else {\n"
        "                for (uint j = tid; j < n; j += 128u) vxt[j] = has_box ? vyb[j] : 0.0f;\n"
        "                threadgroup_barrier(mem_flags::mem_device);\n"
        "                for (uint i = 0u; i < m; i++) {\n"
        "                    device const float *ar = Ag + (ulong)i * n;\n"
        "                    float acc = 0.0f;\n"
        "                    for (uint j = tid; j < n; j += 128u) acc = fma(ar[j], vx[j], acc);\n"
        "                    float s = simd_sum(acc);\n"
        "                    if (ln == 0u) sg_red[sg] = s;\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (tid == 0u) {\n"
        "                        float ax = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];\n"
        "                        float zi = vzc[i];\n"
        "                        float viol = max(max(lg[i] - ax, ax - ug[i]), 0.0f);\n"
        "                        rp_loc = max(rp_loc, max(viol, abs(ax - zi)));\n"
        "                        n_ax = max(n_ax, abs(ax)); n_z = max(n_z, abs(zi));\n"
        "                    }\n"
        "                    float yi = vyc[i];\n"
        "                    for (uint j = tid; j < n; j += 128u) vxt[j] = fma(yi, ar[j], vxt[j]);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device);\n"
        "            }\n"
        "            if (has_box) {\n"
        "                for (uint j = tid; j < n; j += 128u) {\n"
        "                    float lo = (qp.has_lb != 0u) ? lbg[j] : -INFINITY;\n"
        "                    float hi = (qp.has_ub != 0u) ? ubg[j] : INFINITY;\n"
        "                    float xj = vx[j];\n"
        "                    rp_loc = max(rp_loc, max(max(max(lo - xj, xj - hi), 0.0f), abs(xj - vzb[j])));\n"
        "                    n_ax = max(n_ax, abs(xj)); n_z = max(n_z, abs(vzb[j]));\n"
        "                }\n"
        "            }\n"
        "            float rd_loc = 0.0f, ds_loc = 0.0f;\n"
        "            for (uint i = tid; i < n; i += 128u) {\n"
        "                float px = 0.0f;\n"
        "                for (uint j = 0u; j < n; j++) px = fma(Pg[(ulong)i * n + j], vx[j], px);\n"
        "                float aty = vxt[i], qi = qg[i];\n"
        "                rd_loc = max(rd_loc, abs(px + qi + aty));\n"
        "                ds_loc = max(ds_loc, max(abs(px), max(abs(aty), abs(qi))));\n"
        "            }\n"
        "            float rp_s = simd_max(rp_loc), ps_s = simd_max(max(n_ax, n_z));\n"
        "            float rd_s = simd_max(rd_loc), ds_s = simd_max(ds_loc);\n"
        "            if (ln == 0u) sg_red[sg] = rp_s;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float rp = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (ln == 0u) sg_red[sg] = ps_s;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float ps = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (ln == 0u) sg_red[sg] = rd_s;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float rd = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (ln == 0u) sg_red[sg] = ds_s;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float ds = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));\n"
        "            if (rp <= qp.eps_abs + qp.eps_rel * ps && rd <= qp.eps_abs + qp.eps_rel * ds) break;\n"
        "        }\n"
        "    }\n"
        "    for (uint j = tid; j < n; j += 128u) xog[j] = vx[j];\n"
        "    if (qp.has_y_out != 0u && m > 0u) {\n"
        "        if (z_in_reg) {\n"
        "            for (uint s = 0u; s < 2u; s++) {\n"
        "                uint r = s * 32u + ln;\n"
        "                uint idx = (r << 2) | sg;\n"
        "                if (idx < m) yog[idx] = y_reg[s];\n"
        "            }\n"
        "        } else {\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "            for (uint i = tid; i < m; i += 128u) yog[i] = vyc[i];\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shader Library 2: NNLS (Gram + Single-CB FISTA) & 1-Pass L-BFGS-B
// ---------------------------------------------------------------------------

static NSString *opt_nnls_lbfgsb_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "struct NnlsP {\n"
        "    uint m, n, k_rhs, c_start;\n"
        "    uint c_end, max_iters; float tol; uint pad0;\n"
        "};\n"
        "\n"
        "struct LbfgsP {\n"
        "    uint objective, n_samples, i_start, i_end;\n"
        "    uint dim, history, max_iters, num_tgs;\n"
        "    uint has_lb, has_ub, has_x_init, summary_mode;\n"
        "    uint step_mode, check_ls;\n"
        "    float l2_reg, delta, gtol, ftol;\n"
        "};\n"
        "\n"
        "struct LbfgsState {\n"
        "    float f_cur;\n"
        "    float pg_inf;\n"
        "    float step;\n"
        "    float gamma;\n"
        "    uint iters;\n"
        "    uint evals;\n"
        "    uint done;\n"
        "    uint ls_done;\n"
        "    uint hist_cnt;\n"
        "    uint hist_head;\n"
        "    uint converged, pad1;\n"
        "};\n"
        "\n"
        "// Tiled 32x32 MMA Gram G = A^T * A (128T = 4 SG/TG, named scalars)\n"
        "kernel void nnls_gram_syrk(\n"
        "    constant NnlsP &np [[buffer(0)]],\n"
        "    device const float *A [[buffer(1)]],\n"
        "    device float *G [[buffer(2)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint bi = tgid.y, bj = tgid.x;\n"
        "    if (bj > bi) return;\n"
        "    uint i0 = bi * 32u, j0 = bj * 32u;\n"
        "    uint m = np.m, n = np.n;\n"
        "    uint sg = tid >> 5;\n"
        "    uint sgr = (sg >> 1) * 16u, sgc = (sg & 1u) * 16u;\n"
        "\n"
        "    threadgroup float sA[16 * 32]; // [K=16][I=32]\n"
        "    threadgroup float sB[16 * 32]; // [K=16][J=32]\n"
        "    threadgroup float sC[32 * 32];\n"
        "\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "    for (uint k0 = 0u; k0 < m; k0 += 16u) {\n"
        "        for (uint e = tid; e < 512u; e += 128u) {\n"
        "            uint kr = e >> 5, cc = e & 31u;\n"
        "            uint row = k0 + kr;\n"
        "            sA[e] = (row < m && i0 + cc < n) ? A[(ulong)row * n + (i0 + cc)] : 0.0f;\n"
        "            sB[e] = (row < m && j0 + cc < n) ? A[(ulong)row * n + (j0 + cc)] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, b0, b1;\n"
        "            simdgroup_load(a0, sA, 32, ulong2(sgr, kk), true);\n"
        "            simdgroup_load(a1, sA, 32, ulong2(sgr + 8u, kk), true);\n"
        "            simdgroup_load(b0, sB, 32, ulong2(sgc, kk), false);\n"
        "            simdgroup_load(b1, sB, 32, ulong2(sgc + 8u, kk), false);\n"
        "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    simdgroup_store(c00, sC, 32, ulong2(sgc, sgr), false);\n"
        "    simdgroup_store(c01, sC, 32, ulong2(sgc + 8u, sgr), false);\n"
        "    simdgroup_store(c10, sC, 32, ulong2(sgc, sgr + 8u), false);\n"
        "    simdgroup_store(c11, sC, 32, ulong2(sgc + 8u, sgr + 8u), false);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint e = tid; e < 1024u; e += 128u) {\n"
        "        uint r = e >> 5, c = e & 31u;\n"
        "        uint gr = i0 + r, gc = j0 + c;\n"
        "        if (gr < n && gc < n && gc <= gr) {\n"
        "            float v = sC[e];\n"
        "            G[(ulong)gr * n + gc] = v;\n"
        "            if (gr != gc) G[(ulong)gc * n + gr] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Tiled 32x32 MMA C = A^T * B (128T = 4 SG/TG)\n"
        "kernel void nnls_atb(\n"
        "    constant NnlsP &np [[buffer(0)]],\n"
        "    device const float *A [[buffer(1)]],\n"
        "    device const float *B [[buffer(2)]],\n"
        "    device float *C [[buffer(3)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint i0 = tgid.y * 32u, j0 = tgid.x * 32u;\n"
        "    uint m = np.m, n = np.n, K = np.k_rhs;\n"
        "    uint sg = tid >> 5;\n"
        "    uint sgr = (sg >> 1) * 16u, sgc = (sg & 1u) * 16u;\n"
        "\n"
        "    threadgroup float sA[16 * 32];\n"
        "    threadgroup float sB[16 * 32];\n"
        "    threadgroup float sC[32 * 32];\n"
        "\n"
        "    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n"
        "    for (uint k0 = 0u; k0 < m; k0 += 16u) {\n"
        "        for (uint e = tid; e < 512u; e += 128u) {\n"
        "            uint kr = e >> 5, cc = e & 31u;\n"
        "            uint row = k0 + kr;\n"
        "            sA[e] = (row < m && i0 + cc < n) ? A[(ulong)row * n + (i0 + cc)] : 0.0f;\n"
        "            sB[e] = (row < m && j0 + cc < K) ? B[(ulong)row * K + (j0 + cc)] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_float8x8 a0, a1, b0, b1;\n"
        "            simdgroup_load(a0, sA, 32, ulong2(sgr, kk), true);\n"
        "            simdgroup_load(a1, sA, 32, ulong2(sgr + 8u, kk), true);\n"
        "            simdgroup_load(b0, sB, 32, ulong2(sgc, kk), false);\n"
        "            simdgroup_load(b1, sB, 32, ulong2(sgc + 8u, kk), false);\n"
        "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
        "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
        "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
        "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    simdgroup_store(c00, sC, 32, ulong2(sgc, sgr), false);\n"
        "    simdgroup_store(c01, sC, 32, ulong2(sgc + 8u, sgr), false);\n"
        "    simdgroup_store(c10, sC, 32, ulong2(sgc, sgr + 8u), false);\n"
        "    simdgroup_store(c11, sC, 32, ulong2(sgc + 8u, sgr + 8u), false);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint e = tid; e < 1024u; e += 128u) {\n"
        "        uint r = e >> 5, c = e & 31u;\n"
        "        if (i0 + r < n && j0 + c < K) {\n"
        "            C[(ulong)(i0 + r) * K + (j0 + c)] = sC[e];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Power iteration to estimate L = ||G||_2 on GPU (1 TG of 128T)\n"
        "kernel void nnls_power_lip(\n"
        "    constant NnlsP &np [[buffer(0)]],\n"
        "    device const float *G [[buffer(1)]],\n"
        "    device float *v_ws [[buffer(2)]],\n"
        "    device float *lip_out [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint n = np.n, sg = tid >> 5, ln = tid & 31u;\n"
        "    device float *v = v_ws;\n"
        "    device float *w = v_ws + n;\n"
        "    threadgroup float sg_red[4];\n"
        "    threadgroup float g_nm;\n"
        "    float inv_sq = rsqrt(float(max(n, 1u)));\n"
        "    for (uint i = tid; i < n; i += 128u) v[i] = inv_sq;\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    float lam = 1.0f;\n"
        "    for (uint it = 0u; it < 24u; it++) {\n"
        "        float n2 = 0.0f;\n"
        "        for (uint i = tid; i < n; i += 128u) {\n"
        "            float s = 0.0f;\n"
        "            device const float *gi = G + (ulong)i * n;\n"
        "            for (uint j = 0u; j < n; j++) s = fma(gi[j], v[j], s);\n"
        "            w[i] = s;\n"
        "            n2 = fma(s, s, n2);\n"
        "        }\n"
        "        float s = simd_sum(n2);\n"
        "        if (ln == 0u) sg_red[sg] = s;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float tot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];\n"
        "            g_nm = sqrt(tot);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "        float nm = g_nm;\n"
        "        if (!(nm > 0.0f)) { lam = 1.0f; break; }\n"
        "        lam = nm;\n"
        "        float inv = 1.0f / nm;\n"
        "        for (uint i = tid; i < n; i += 128u) v[i] = w[i] * inv;\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "    if (tid == 0u) lip_out[0] = max(lam, 1e-12f);\n"
        "}\n"
        "\n"
        "// Single-CB Gram-space FISTA with O'Donoghue-Candes adaptive restart (128T per RHS)\n"
        "kernel void nnls_fista_batch(\n"
        "    constant NnlsP &np [[buffer(0)]],\n"
        "    device const float *G [[buffer(1)]],\n"
        "    device const float *C [[buffer(2)]],\n"
        "    device const float *lip_in [[buffer(3)]],\n"
        "    device float *X_out [[buffer(4)]],\n"
        "    device float *ws_all [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint r = np.c_start + tgid;\n"
        "    if (r >= np.c_end) return;\n"
        "    uint n = np.n, K = np.k_rhs;\n"
        "    uint sg = tid >> 5, ln = tid & 31u;\n"
        "    device float *ws = ws_all + (ulong)tgid * 3ul * n;\n"
        "    device float *vx = ws;\n"
        "    device float *vy = vx + n;\n"
        "    device float *vxp = vy + n;\n"
        "    threadgroup float sg_red[4];\n"
        "    threadgroup float g_s0, g_s1;\n"
        "\n"
        "    float step = 1.0f / (1.001f * lip_in[0]);\n"
        "    float c_inf_loc = 1.0f;\n"
        "    for (uint i = tid; i < n; i += 128u) {\n"
        "        vx[i] = 0.0f; vy[i] = 0.0f; vxp[i] = 0.0f;\n"
        "        c_inf_loc = max(c_inf_loc, abs(C[(ulong)i * K + r]));\n"
        "    }\n"
        "    float cs = simd_max(c_inf_loc);\n"
        "    if (ln == 0u) sg_red[sg] = cs;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float c_inf = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    float t = 1.0f;\n"
        "    for (uint it = 0u; it < np.max_iters; it++) {\n"
        "        float rdot_loc = 0.0f;\n"
        "        for (uint i = tid; i < n; i += 128u) {\n"
        "            float old_x = vx[i];\n"
        "            vxp[i] = old_x;\n"
        "            float gy = 0.0f;\n"
        "            device const float *gi = G + (ulong)i * n;\n"
        "            for (uint j = 0u; j < n; j++) gy = fma(gi[j], vy[j], gy);\n"
        "            float grad = gy - C[(ulong)i * K + r];\n"
        "            float xn = max(vy[i] - step * grad, 0.0f);\n"
        "            vx[i] = xn;\n"
        "            rdot_loc = fma(vy[i] - xn, xn - old_x, rdot_loc);\n"
        "        }\n"
        "        float rs = simd_sum(rdot_loc);\n"
        "        if (ln == 0u) sg_red[sg] = rs;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "        if (tid == 0u) {\n"
        "            float rdot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];\n"
        "            if (rdot > 0.0f) {\n"
        "                t = 1.0f;\n"
        "                g_s0 = 0.0f;\n"
        "            } else {\n"
        "                float tn = 0.5f * (1.0f + sqrt(1.0f + 4.0f * t * t));\n"
        "                g_s0 = (t - 1.0f) / tn;\n"
        "                t = tn;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float beta = g_s0;\n"
        "        for (uint i = tid; i < n; i += 128u) {\n"
        "            vy[i] = fma(beta, vx[i] - vxp[i], vx[i]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        if ((it + 1u) % 20u == 0u || it + 1u == np.max_iters) {\n"
        "            float x_inf_loc = 1.0f;\n"
        "            for (uint i = tid; i < n; i += 128u) x_inf_loc = max(x_inf_loc, abs(vx[i]));\n"
        "            float xs = simd_max(x_inf_loc);\n"
        "            if (ln == 0u) sg_red[sg] = xs;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) g_s1 = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float x_inf = g_s1;\n"
        "            float kkt_loc = 0.0f;\n"
        "            for (uint i = tid; i < n; i += 128u) {\n"
        "                float gx = 0.0f;\n"
        "                device const float *gi = G + (ulong)i * n;\n"
        "                for (uint j = 0u; j < n; j++) gx = fma(gi[j], vx[j], gx);\n"
        "                float gr = gx - C[(ulong)i * K + r];\n"
        "                float dv = (gr < 0.0f) ? (-gr / c_inf) : 0.0f;\n"
        "                float cv = abs(vx[i] * gr) / (c_inf * x_inf);\n"
        "                kkt_loc = max(kkt_loc, max(dv, cv));\n"
        "            }\n"
        "            float ks = simd_max(kkt_loc);\n"
        "            if (ln == 0u) sg_red[sg] = ks;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float kkt = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (kkt <= np.tol) break;\n"
        "        }\n"
        "    }\n"
        "    for (uint i = tid; i < n; i += 128u) {\n"
        "        X_out[(ulong)i * K + r] = vx[i];\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Single-CB Fused 1-Pass Box-Constrained L-BFGS-B Kernels\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "static inline void eval_sample_loss_grad(uint obj, float z, float yi, float delta,\n"
        "                                         thread float &fi, thread float &wi) {\n"
        "    if (obj == 0u) { // LOGISTIC\n"
        "        float nm = -yi * z;\n"
        "        if (nm > 0.0f) {\n"
        "            float e = exp(-nm);\n"
        "            fi = nm + log(1.0f + e);\n"
        "            wi = -yi / (1.0f + e);\n"
        "        } else {\n"
        "            float e = exp(nm);\n"
        "            fi = log(1.0f + e);\n"
        "            wi = -yi * (e / (1.0f + e));\n"
        "        }\n"
        "    } else if (obj == 1u) { // HUBER\n"
        "        float r = z - yi;\n"
        "        float ar = abs(r);\n"
        "        if (ar <= delta) { fi = 0.5f * r * r; wi = r; }\n"
        "        else { fi = delta * (ar - 0.5f * delta); wi = (r > 0.0f) ? delta : -delta; }\n"
        "    } else if (obj == 2u) { // RIDGE\n"
        "        float r = z - yi;\n"
        "        fi = 0.5f * r * r; wi = r;\n"
        "    } else { // SOFTPLUS\n"
        "        float bm = delta * (1.0f - yi * z);\n"
        "        if (bm > 0.0f) {\n"
        "            float e = exp(-bm);\n"
        "            fi = (bm + log(1.0f + e)) / delta;\n"
        "            wi = -yi / (1.0f + e);\n"
        "        } else {\n"
        "            float e = exp(bm);\n"
        "            fi = log(1.0f + e) / delta;\n"
        "            wi = -yi * (e / (1.0f + e));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fast 1-pass register-accumulated obj+grad for D <= 256, (D & 3) == 0\n"
        "// 128T = 4 SG/TG; reads X ONCE at ~240 GB/s with zero atomics.\n"
        "kernel void lbfgsb_og_d256(\n"
        "    constant LbfgsP &lp [[buffer(0)]],\n"
        "    device const float4 *X4 [[buffer(1)]],\n"
        "    device const float *y [[buffer(2)]],\n"
        "    device const float4 *x_trial4 [[buffer(3)]],\n"
        "    device const LbfgsState *st [[buffer(4)]],\n"
        "    device float *part_fg [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    if (st->done != 0u) return;\n"
        "    if (lp.check_ls != 0u && st->ls_done != 0u) return;\n"
        "    uint D = lp.dim, nv = D >> 2;\n"
        "    uint sg = tid >> 5, ln = tid & 31u;\n"
        "    bool h0 = (ln < nv), h1 = (ln + 32u < nv);\n"
        "    float4 sx0 = h0 ? x_trial4[ln] : float4(0.0f);\n"
        "    float4 sx1 = h1 ? x_trial4[ln + 32u] : float4(0.0f);\n"
        "    float4 g0 = float4(0.0f), g1 = float4(0.0f);\n"
        "    float f_hi = 0.0f, f_lo = 0.0f;\n"
        "    uint total_sg = lp.num_tgs * 4u;\n"
        "    uint start_i = lp.i_start + tgid * 4u + sg;\n"
        "    for (uint i = start_i; i < lp.i_end; i += total_sg) {\n"
        "        ulong base = (ulong)i * nv;\n"
        "        float4 a0 = h0 ? X4[base + ln] : float4(0.0f);\n"
        "        float4 a1 = h1 ? X4[base + ln + 32u] : float4(0.0f);\n"
        "        float z = simd_sum(dot(a0, sx0) + dot(a1, sx1));\n"
        "        float fi = 0.0f, wi = 0.0f;\n"
        "        eval_sample_loss_grad(lp.objective, z, y[i], lp.delta, fi, wi);\n"
        "        if (ln == 0u) {\n"
        "            float s = f_hi + fi;\n"
        "            float v = s - f_hi;\n"
        "            f_lo += (f_hi - (s - v)) + (fi - v);\n"
        "            f_hi = s;\n"
        "        }\n"
        "        g0 = fma(float4(wi), a0, g0);\n"
        "        g1 = fma(float4(wi), a1, g1);\n"
        "    }\n"
        "    threadgroup float4 sG[4 * 64]; // 4 KiB\n"
        "    threadgroup float sF[4];\n"
        "    if (h0) sG[sg * 64u + ln] = g0;\n"
        "    if (h1) sG[sg * 64u + ln + 32u] = g1;\n"
        "    if (ln == 0u) sF[sg] = f_hi + f_lo;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float *out = part_fg + (ulong)tgid * (D + 1u);\n"
        "    if (tid < nv) {\n"
        "        float4 sum = sG[tid] + sG[64u + tid] + sG[128u + tid] + sG[192u + tid];\n"
        "        uint j = tid * 4u;\n"
        "        out[j + 0u] = sum.x; out[j + 1u] = sum.y;\n"
        "        out[j + 2u] = sum.z; out[j + 3u] = sum.w;\n"
        "    }\n"
        "    if (tid == 0u) out[D] = sF[0] + sF[1] + sF[2] + sF[3];\n"
        "}\n"
        "\n"
        "// General 1-pass obj+grad for arbitrary D >= 1 (128T = 4 SG/TG)\n"
        "kernel void lbfgsb_og_gen(\n"
        "    constant LbfgsP &lp [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device const float *y [[buffer(2)]],\n"
        "    device const float *x_trial [[buffer(3)]],\n"
        "    device const LbfgsState *st [[buffer(4)]],\n"
        "    device float *part_fg [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    if (st->done != 0u) return;\n"
        "    if (lp.check_ls != 0u && st->ls_done != 0u) return;\n"
        "    uint D = lp.dim, sg = tid >> 5, ln = tid & 31u;\n"
        "    device float *out = part_fg + (ulong)tgid * (D + 1u);\n"
        "    for (uint j = tid; j <= D; j += 128u) out[j] = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    threadgroup float sg_red[4];\n"
        "    threadgroup float g_wi;\n"
        "    float f_hi = 0.0f, f_lo = 0.0f;\n"
        "    for (uint i = lp.i_start + tgid; i < lp.i_end; i += lp.num_tgs) {\n"
        "        device const float *xi = X + (ulong)i * D;\n"
        "        float acc = 0.0f;\n"
        "        for (uint j = tid; j < D; j += 128u) acc = fma(xi[j], x_trial[j], acc);\n"
        "        float s = simd_sum(acc);\n"
        "        if (ln == 0u) sg_red[sg] = s;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float z = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];\n"
        "            float fi = 0.0f, wi = 0.0f;\n"
        "            eval_sample_loss_grad(lp.objective, z, y[i], lp.delta, fi, wi);\n"
        "            float sm = f_hi + fi;\n"
        "            float v = sm - f_hi;\n"
        "            f_lo += (f_hi - (sm - v)) + (fi - v);\n"
        "            f_hi = sm;\n"
        "            g_wi = wi;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float wi = g_wi;\n"
        "        for (uint j = tid; j < D; j += 128u) out[j] = fma(wi, xi[j], out[j]);\n"
        "    }\n"
        "    if (tid == 0u) out[D] = f_hi + f_lo;\n"
        "}\n"
        "\n"
        "// Obj+grad for QUADRATIC (obj==4) and ROSENBROCK (obj==5), 1 TG of 128T\n"
        "kernel void lbfgsb_og_quad_rosen(\n"
        "    constant LbfgsP &lp [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device const float *y [[buffer(2)]],\n"
        "    device const float *x_trial [[buffer(3)]],\n"
        "    device const LbfgsState *st [[buffer(4)]],\n"
        "    device float *part_fg [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    if (st->done != 0u) return;\n"
        "    if (lp.check_ls != 0u && st->ls_done != 0u) return;\n"
        "    uint D = lp.dim, sg = tid >> 5, ln = tid & 31u;\n"
        "    threadgroup float sg_red[4];\n"
        "    float f_loc = 0.0f;\n"
        "    if (lp.objective == 4u) { // QUADRATIC\n"
        "        for (uint i = tid; i < D; i += 128u) {\n"
        "            float qx = 0.0f;\n"
        "            device const float *qi = X + (ulong)i * D;\n"
        "            for (uint j = 0u; j < D; j++) qx = fma(qi[j], x_trial[j], qx);\n"
        "            float xi = x_trial[i], bi = y[i];\n"
        "            f_loc += 0.5f * xi * qx + bi * xi + 0.5f * lp.l2_reg * xi * xi;\n"
        "            part_fg[i] = qx + bi + lp.l2_reg * xi;\n"
        "        }\n"
        "    } else { // ROSENBROCK\n"
        "        for (uint j = tid; j < D; j += 128u) {\n"
        "            float xj = x_trial[j];\n"
        "            float g = 0.0f;\n"
        "            if (j + 1u < D) {\n"
        "                float t1 = x_trial[j + 1u] - xj * xj;\n"
        "                float t2 = 1.0f - xj;\n"
        "                f_loc += 100.0f * t1 * t1 + t2 * t2;\n"
        "                g += -400.0f * xj * t1 - 2.0f * t2;\n"
        "            }\n"
        "            if (j > 0u) {\n"
        "                float xp = x_trial[j - 1u];\n"
        "                g += 200.0f * (xj - xp * xp);\n"
        "            }\n"
        "            part_fg[j] = g;\n"
        "        }\n"
        "    }\n"
        "    float s = simd_sum(f_loc);\n"
        "    if (ln == 0u) sg_red[sg] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) part_fg[D] = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];\n"
        "}\n"
        "\n"
        "// Parallel TG reduction helpers for 256-thread (8 SG) lbfgsb_step\n"
        "static inline float tg_sum256(float v, uint tid, threadgroup float *sg_r) {\n"
        "    float s = simd_sum(v);\n"
        "    if ((tid & 31u) == 0u) sg_r[tid >> 5] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float out = sg_r[0] + sg_r[1] + sg_r[2] + sg_r[3] + sg_r[4] + sg_r[5] + sg_r[6] + sg_r[7];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return out;\n"
        "}\n"
        "static inline float tg_max256(float v, uint tid, threadgroup float *sg_r) {\n"
        "    float s = simd_max(v);\n"
        "    if ((tid & 31u) == 0u) sg_r[tid >> 5] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float a = max(max(sg_r[0], sg_r[1]), max(sg_r[2], sg_r[3]));\n"
        "    float b = max(max(sg_r[4], sg_r[5]), max(sg_r[6], sg_r[7]));\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return max(a, b);\n"
        "}\n"
        "\n"
        "static inline float4 tg_sum4_256(float4 v, uint tid, threadgroup float4 *sg_r4) {\n"
        "    float4 s = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));\n"
        "    if ((tid & 31u) == 0u) sg_r4[tid >> 5] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float4 out = (sg_r4[0] + sg_r4[1] + sg_r4[2] + sg_r4[3]) +\n"
        "                 (sg_r4[4] + sg_r4[5] + sg_r4[6] + sg_r4[7]);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return out;\n"
        "}\n"
        "\n"
        "// Single-TG (256T) L-BFGS-B reducer, active-set two-loop direction & Armijo LS\n"
        "kernel void lbfgsb_step(\n"
        "    constant LbfgsP &lp [[buffer(0)]],\n"
        "    device const float *lb [[buffer(1)]],\n"
        "    device const float *ub [[buffer(2)]],\n"
        "    device const float *x_init [[buffer(3)]],\n"
        "    device float *x_out [[buffer(4)]],\n"
        "    device float *summary_out [[buffer(5)]],\n"
        "    device const float *part_fg [[buffer(6)]],\n"
        "    device LbfgsState *st [[buffer(7)]],\n"
        "    device float *vecs [[buffer(8)]], // x_cur, x_trial, g_cur, g_trial, dir, q, S[m*D], Y[m*D]\n"
        "    uint tid [[thread_index_in_threadgroup]])\n"
        "{\n"
        "    uint D = lp.dim, m_hist = lp.history;\n"
        "    device float *x_cur = vecs;\n"
        "    device float *x_trial = x_cur + D;\n"
        "    device float *g_cur = x_trial + D;\n"
        "    device float *g_trial = g_cur + D;\n"
        "    device float *dir = g_trial + D;\n"
        "    device float *q = dir + D;\n"
        "    device float *S = q + D;\n"
        "    device float *Y = S + (ulong)m_hist * D;\n"
        "\n"
        "    threadgroup float sg_r[8];\n"
        "    threadgroup float4 sg_r4[8];\n"
        "    threadgroup float s_alpha[32], s_rho[32];\n"
        "    threadgroup uint s_valid[32];\n"
        "    threadgroup float s_f_trial;\n"
        "\n"
        "    if (lp.step_mode == 0u) { // Initialize\n"
        "        for (uint j = tid; j < D; j += 256u) {\n"
        "            float lo = (lp.has_lb != 0u) ? lb[j] : -INFINITY;\n"
        "            float hi = (lp.has_ub != 0u) ? ub[j] : INFINITY;\n"
        "            float x0 = (lp.has_x_init != 0u) ? x_init[j] : 0.0f;\n"
        "            float xc = clamp(x0, lo, hi);\n"
        "            x_cur[j] = xc;\n"
        "            x_trial[j] = xc;\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            st->f_cur = 0.0f; st->pg_inf = 0.0f; st->step = 1.0f; st->gamma = 1.0f;\n"
        "            st->iters = 0u; st->evals = 0u; st->done = 0u; st->ls_done = 0u;\n"
        "            st->hist_cnt = 0u; st->hist_head = 0u; st->converged = 0u;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    if (lp.step_mode == 3u) { // Finalize\n"
        "        for (uint j = tid; j < D; j += 256u) x_out[j] = x_cur[j];\n"
        "        if (lp.summary_mode != 0u && tid == 0u) {\n"
        "            summary_out[0] = st->f_cur;\n"
        "            summary_out[1] = st->pg_inf;\n"
        "            summary_out[2] = float(st->iters);\n"
        "            summary_out[3] = float(st->converged);\n"
        "            if (lp.summary_mode >= 2u) {\n"
        "                summary_out[4] = float(st->evals);\n"
        "                summary_out[5] = float(st->done);\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    if (st->done != 0u) return;\n"
        "    if (lp.step_mode == 2u && lp.check_ls != 0u && st->ls_done != 0u) return;\n"
        "\n"
        "    // Reduce part_fg[0..num_tgs-1] into (f_trial, g_trial) with TwoSum\n"
        "    bool is_data = (lp.objective <= 3u);\n"
        "    float inv_n = is_data ? (1.0f / float(lp.n_samples)) : 1.0f;\n"
        "    float x2_loc = 0.0f;\n"
        "    for (uint j = tid; j < D; j += 256u) {\n"
        "        float acc = 0.0f;\n"
        "        for (uint t = 0u; t < lp.num_tgs; t++) {\n"
        "            acc += part_fg[(ulong)t * (D + 1u) + j];\n"
        "        }\n"
        "        float gj = acc * inv_n;\n"
        "        float xj = x_trial[j];\n"
        "        if (is_data) {\n"
        "            gj = fma(lp.l2_reg, xj, gj);\n"
        "            x2_loc = fma(xj, xj, x2_loc);\n"
        "        }\n"
        "        g_trial[j] = gj;\n"
        "    }\n"
        "    float x2_tot = is_data ? tg_sum256(x2_loc, tid, sg_r) : 0.0f;\n"
        "    if (tid == 0u) {\n"
        "        float hi = 0.0f, lo = 0.0f;\n"
        "        for (uint t = 0u; t < lp.num_tgs; t++) {\n"
        "            float v = part_fg[(ulong)t * (D + 1u) + D];\n"
        "            float s = hi + v; float vv = s - hi;\n"
        "            lo += (hi - (s - vv)) + (v - vv); hi = s;\n"
        "        }\n"
        "        float ft = (hi + lo) * inv_n + (is_data ? (0.5f * lp.l2_reg * x2_tot) : 0.0f);\n"
        "        s_f_trial = ft;\n"
        "        st->evals += 1u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    float ft = s_f_trial;\n"
        "\n"
        "    bool need_new_dir = false;\n"
        "    if (lp.step_mode == 1u) { // Initial evaluation at x0\n"
        "        float pg_loc = 0.0f;\n"
        "        for (uint j = tid; j < D; j += 256u) {\n"
        "            float gj = g_trial[j];\n"
        "            g_cur[j] = gj;\n"
        "            float lo = (lp.has_lb != 0u) ? lb[j] : -INFINITY;\n"
        "            float hi = (lp.has_ub != 0u) ? ub[j] : INFINITY;\n"
        "            pg_loc = max(pg_loc, abs(x_cur[j] - clamp(x_cur[j] - gj, lo, hi)));\n"
        "        }\n"
        "        float pg = tg_max256(pg_loc, tid, sg_r);\n"
        "        if (tid == 0u) {\n"
        "            st->f_cur = ft;\n"
        "            st->pg_inf = pg;\n"
        "            if (pg <= lp.gtol) { st->done = 1u; st->converged = 1u; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        if (st->done != 0u) return;\n"
        "        need_new_dir = true;\n"
        "    } else { // lp.step_mode == 2u: trial step Armijo check\n"
        "        float gd_loc = 0.0f;\n"
        "        for (uint j = tid; j < D; j += 256u) {\n"
        "            gd_loc = fma(g_cur[j], x_trial[j] - x_cur[j], gd_loc);\n"
        "        }\n"
        "        float gd = tg_sum256(gd_loc, tid, sg_r);\n"
        "        bool accepted = isfinite(ft) && (ft <= st->f_cur + 1e-4f * gd);\n"
        "        if (!accepted) {\n"
        "            float next_step = st->step * 0.5f;\n"
        "            if (tid == 0u) {\n"
        "                st->step = next_step;\n"
        "                st->ls_done = 0u;\n"
        "                if (next_step < 1e-8f) st->done = 1u;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "            if (st->done != 0u) return;\n"
        "            for (uint j = tid; j < D; j += 256u) {\n"
        "                float lo = (lp.has_lb != 0u) ? lb[j] : -INFINITY;\n"
        "                float hi = (lp.has_ub != 0u) ? ub[j] : INFINITY;\n"
        "                x_trial[j] = clamp(fma(next_step, dir[j], x_cur[j]), lo, hi);\n"
        "            }\n"
        "            return;\n"
        "        }\n"
        "        // Accepted! Push (s, y) into cyclic L-BFGS history ring.\n"
        "        uint head = st->hist_head;\n"
        "        float sy_l = 0.0f, ss_l = 0.0f, yy_l = 0.0f, pg_l = 0.0f;\n"
        "        for (uint j = tid; j < D; j += 256u) {\n"
        "            float sj = x_trial[j] - x_cur[j];\n"
        "            float yj = g_trial[j] - g_cur[j];\n"
        "            S[(ulong)head * D + j] = sj;\n"
        "            Y[(ulong)head * D + j] = yj;\n"
        "            sy_l = fma(sj, yj, sy_l);\n"
        "            ss_l = fma(sj, sj, ss_l);\n"
        "            yy_l = fma(yj, yj, yy_l);\n"
        "            float xnew = x_trial[j], gnew = g_trial[j];\n"
        "            x_cur[j] = xnew;\n"
        "            g_cur[j] = gnew;\n"
        "            float lo = (lp.has_lb != 0u) ? lb[j] : -INFINITY;\n"
        "            float hi = (lp.has_ub != 0u) ? ub[j] : INFINITY;\n"
        "            pg_l = max(pg_l, abs(xnew - clamp(xnew - gnew, lo, hi)));\n"
        "        }\n"
        "        float4 red = tg_sum4_256(float4(sy_l, ss_l, yy_l, 0.0f), tid, sg_r4);\n"
        "        float sy = red.x, ss = red.y, yy = red.z;\n"
        "        float pg = tg_max256(pg_l, tid, sg_r);\n"
        "        if (tid == 0u) {\n"
        "            float f_old = st->f_cur;\n"
        "            st->f_cur = ft;\n"
        "            st->pg_inf = pg;\n"
        "            st->iters += 1u;\n"
        "            st->ls_done = 1u;\n"
        "            if (sy > 1e-10f * sqrt(ss * yy) && sy > 1e-20f) {\n"
        "                st->hist_head = (head + 1u) % m_hist;\n"
        "                if (st->hist_cnt < m_hist) st->hist_cnt += 1u;\n"
        "            }\n"
        "            bool f_conv = (lp.ftol > 0.0f) && (abs(f_old - ft) <= lp.ftol * max(1.0f, max(abs(f_old), abs(ft))));\n"
        "            if (pg <= lp.gtol || f_conv) {\n"
        "                st->done = 1u;\n"
        "                st->converged = 1u;\n"
        "            } else if (st->iters >= lp.max_iters) {\n"
        "                st->done = 1u;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        if (st->done != 0u) return;\n"
        "        need_new_dir = true;\n"
        "    }\n"
        "\n"
        "    if (need_new_dir) {\n"
        "        const float beps = 1e-7f;\n"
        "        uint hcnt = st->hist_cnt, hhead = st->hist_head;\n"
        "        if (D <= 256u) {\n"
        "            // Register-resident two-loop recursion for D <= 256 (zero vecs roundtrips!)\n"
        "            bool v = (tid < D);\n"
        "            float lo = (v && lp.has_lb != 0u) ? lb[tid] : -INFINITY;\n"
        "            float hi = (v && lp.has_ub != 0u) ? ub[tid] : INFINITY;\n"
        "            float xj = v ? x_cur[tid] : 0.0f;\n"
        "            float gj = v ? g_cur[tid] : 0.0f;\n"
        "            bool act = !v || (isfinite(lo) && xj <= lo + beps && gj > 0.0f) ||\n"
        "                       (isfinite(hi) && xj >= hi - beps && gj < 0.0f);\n"
        "            float qj = act ? 0.0f : gj;\n"
        "            float gamma = 1.0f;\n"
        "            bool got_gamma = false;\n"
        "            for (uint k = 0u; k < hcnt; k++) {\n"
        "                uint slot = (hhead + m_hist - 1u - k) % m_hist;\n"
        "                float s_v = act ? 0.0f : S[(ulong)slot * D + tid];\n"
        "                float y_v = act ? 0.0f : Y[(ulong)slot * D + tid];\n"
        "                float4 r4 = tg_sum4_256(float4(s_v * y_v, y_v * y_v, s_v * s_v, s_v * qj), tid, sg_r4);\n"
        "                float sy = r4.x, yy = r4.y, ss = r4.z, sq = r4.w;\n"
        "                if (sy > 1e-10f * sqrt(ss * yy) && sy > 1e-20f && yy > 1e-20f) {\n"
        "                    float rh = 1.0f / sy;\n"
        "                    float al = rh * sq;\n"
        "                    if (tid == 0u) { s_valid[k] = 1u; s_rho[k] = rh; s_alpha[k] = al; }\n"
        "                    if (!got_gamma) { gamma = sy / yy; got_gamma = true; }\n"
        "                    if (!act) qj = fma(-al, y_v, qj);\n"
        "                } else {\n"
        "                    if (tid == 0u) { s_valid[k] = 0u; s_rho[k] = 0.0f; s_alpha[k] = 0.0f; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (!got_gamma) {\n"
        "                float gn = sqrt(tg_sum256(qj * qj, tid, sg_r));\n"
        "                gamma = (gn > 1.0f) ? (1.0f / gn) : 1.0f;\n"
        "            }\n"
        "            float rj = gamma * qj;\n"
        "            for (int rk = int(hcnt) - 1; rk >= 0; rk--) {\n"
        "                uint k = uint(rk);\n"
        "                if (s_valid[k] == 0u) continue;\n"
        "                uint slot = (hhead + m_hist - 1u - k) % m_hist;\n"
        "                float s_v = act ? 0.0f : S[(ulong)slot * D + tid];\n"
        "                float y_v = act ? 0.0f : Y[(ulong)slot * D + tid];\n"
        "                float beta = s_rho[k] * tg_sum256(y_v * rj, tid, sg_r);\n"
        "                if (!act) rj = fma(s_alpha[k] - beta, s_v, rj);\n"
        "            }\n"
        "            float dj = act ? 0.0f : -rj;\n"
        "            if (!act && ((isfinite(lo) && xj <= lo + beps && dj < 0.0f) ||\n"
        "                         (isfinite(hi) && xj >= hi - beps && dj > 0.0f))) {\n"
        "                dj = -gamma * gj;\n"
        "            }\n"
        "            float4 dr = tg_sum4_256(act ? float4(0.0f) : float4(dj * gj, gj * gj, dj * dj, 0.0f), tid, sg_r4);\n"
        "            bool bad_dir = !(dr.x < -1e-12f * sqrt(dr.y * dr.z));\n"
        "            float fb_sc = (sqrt(dr.y) > 1.0f) ? (1.0f / sqrt(dr.y)) : 1.0f;\n"
        "            if (bad_dir) dj = act ? 0.0f : -fb_sc * gj;\n"
        "            if (v) {\n"
        "                dir[tid] = dj;\n"
        "                x_trial[tid] = clamp(xj + dj, lo, hi);\n"
        "            }\n"
        "            if (tid == 0u) { st->step = 1.0f; st->gamma = gamma; }\n"
        "            return;\n"
        "        }\n"
        "        for (uint j = tid; j < D; j += 256u) {\n"
        "            float lo = (lp.has_lb != 0u) ? lb[j] : -INFINITY;\n"
        "            float hi = (lp.has_ub != 0u) ? ub[j] : INFINITY;\n"
        "            float xj = x_cur[j], gj = g_cur[j];\n"
        "            bool act = (isfinite(lo) && xj <= lo + beps && gj > 0.0f) ||\n"
        "                       (isfinite(hi) && xj >= hi - beps && gj < 0.0f);\n"
        "            q[j] = act ? 0.0f : gj;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        float gamma = 1.0f;\n"
        "        bool got_gamma = false;\n"
        "        for (uint k = 0u; k < hcnt; k++) {\n"
        "            uint slot = (hhead + m_hist - 1u - k) % m_hist;\n"
        "            device const float *sk = S + (ulong)slot * D;\n"
        "            device const float *yk = Y + (ulong)slot * D;\n"
        "            float sy_l = 0.0f, yy_l = 0.0f, ss_l = 0.0f, sq_l = 0.0f;\n"
        "            for (uint j = tid; j < D; j += 256u) {\n"
        "                float lo = (lp.has_lb != 0u) ? lb[j] : -INFINITY;\n"
        "                float hi = (lp.has_ub != 0u) ? ub[j] : INFINITY;\n"
        "                float xj = x_cur[j], gj = g_cur[j];\n"
        "                bool act = (isfinite(lo) && xj <= lo + beps && gj > 0.0f) ||\n"
        "                           (isfinite(hi) && xj >= hi - beps && gj < 0.0f);\n"
        "                if (!act) {\n"
        "                    float s_v = sk[j], y_v = yk[j];\n"
        "                    sy_l = fma(s_v, y_v, sy_l);\n"
        "                    yy_l = fma(y_v, y_v, yy_l);\n"
        "                    ss_l = fma(s_v, s_v, ss_l);\n"
        "                    sq_l = fma(s_v, q[j], sq_l);\n"
        "                }\n"
        "            }\n"
        "            float4 r4 = tg_sum4_256(float4(sy_l, yy_l, ss_l, sq_l), tid, sg_r4);\n"
        "            float sy = r4.x, yy = r4.y, ss = r4.z, sq = r4.w;\n"
        "            if (sy > 1e-10f * sqrt(ss * yy) && sy > 1e-20f && yy > 1e-20f) {\n"
        "                float rh = 1.0f / sy;\n"
        "                float al = rh * sq;\n"
        "                if (tid == 0u) { s_valid[k] = 1u; s_rho[k] = rh; s_alpha[k] = al; }\n"
        "                if (!got_gamma) { gamma = sy / yy; got_gamma = true; }\n"
        "                for (uint j = tid; j < D; j += 256u) {\n"
        "                    float lo = (lp.has_lb != 0u) ? lb[j] : -INFINITY;\n"
        "                    float hi = (lp.has_ub != 0u) ? ub[j] : INFINITY;\n"
        "                    float xj = x_cur[j], gj = g_cur[j];\n"
        "                    bool act = (isfinite(lo) && xj <= lo + beps && gj > 0.0f) ||\n"
        "                               (isfinite(hi) && xj >= hi - beps && gj < 0.0f);\n"
        "                    if (!act) q[j] = fma(-al, yk[j], q[j]);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device);\n"
        "            } else {\n"
        "                if (tid == 0u) { s_valid[k] = 0u; s_rho[k] = 0.0f; s_alpha[k] = 0.0f; }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (!got_gamma) {\n"
        "            float gn_l = 0.0f;\n"
        "            for (uint j = tid; j < D; j += 256u) gn_l = fma(q[j], q[j], gn_l);\n"
        "            float gn = sqrt(tg_sum256(gn_l, tid, sg_r));\n"
        "            gamma = (gn > 1.0f) ? (1.0f / gn) : 1.0f;\n"
        "        }\n"
        "        for (uint j = tid; j < D; j += 256u) dir[j] = gamma * q[j];\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        for (int rk = int(hcnt) - 1; rk >= 0; rk--) {\n"
        "            uint k = uint(rk);\n"
        "            if (s_valid[k] == 0u) continue;\n"
        "            uint slot = (hhead + m_hist - 1u - k) % m_hist;\n"
        "            device const float *sk = S + (ulong)slot * D;\n"
        "            device const float *yk = Y + (ulong)slot * D;\n"
        "            float yr_l = 0.0f;\n"
        "            for (uint j = tid; j < D; j += 256u) {\n"
        "                float lo = (lp.has_lb != 0u) ? lb[j] : -INFINITY;\n"
        "                float hi = (lp.has_ub != 0u) ? ub[j] : INFINITY;\n"
        "                float xj = x_cur[j], gj = g_cur[j];\n"
        "                bool act = (isfinite(lo) && xj <= lo + beps && gj > 0.0f) ||\n"
        "                           (isfinite(hi) && xj >= hi - beps && gj < 0.0f);\n"
        "                if (!act) yr_l = fma(yk[j], dir[j], yr_l);\n"
        "            }\n"
        "            float beta = s_rho[k] * tg_sum256(yr_l, tid, sg_r);\n"
        "            float diff = s_alpha[k] - beta;\n"
        "            for (uint j = tid; j < D; j += 256u) {\n"
        "                float lo = (lp.has_lb != 0u) ? lb[j] : -INFINITY;\n"
        "                float hi = (lp.has_ub != 0u) ? ub[j] : INFINITY;\n"
        "                float xj = x_cur[j], gj = g_cur[j];\n"
        "                bool act = (isfinite(lo) && xj <= lo + beps && gj > 0.0f) ||\n"
        "                           (isfinite(hi) && xj >= hi - beps && gj < 0.0f);\n"
        "                if (!act) dir[j] = fma(diff, sk[j], dir[j]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "        float dg_l = 0.0f, g2_l = 0.0f, d2_l = 0.0f;\n"
        "        for (uint j = tid; j < D; j += 256u) {\n"
        "            float lo = (lp.has_lb != 0u) ? lb[j] : -INFINITY;\n"
        "            float hi = (lp.has_ub != 0u) ? ub[j] : INFINITY;\n"
        "            float xj = x_cur[j], gj = g_cur[j];\n"
        "            bool act = (isfinite(lo) && xj <= lo + beps && gj > 0.0f) ||\n"
        "                       (isfinite(hi) && xj >= hi - beps && gj < 0.0f);\n"
        "            float dj = act ? 0.0f : -dir[j];\n"
        "            if (!act && ((isfinite(lo) && xj <= lo + beps && dj < 0.0f) ||\n"
        "                         (isfinite(hi) && xj >= hi - beps && dj > 0.0f))) {\n"
        "                dj = -gamma * gj;\n"
        "            }\n"
        "            dir[j] = dj;\n"
        "            if (!act) {\n"
        "                dg_l = fma(dj, gj, dg_l);\n"
        "                g2_l = fma(gj, gj, g2_l);\n"
        "                d2_l = fma(dj, dj, d2_l);\n"
        "            }\n"
        "        }\n"
        "        float4 dr = tg_sum4_256(float4(dg_l, g2_l, d2_l, 0.0f), tid, sg_r4);\n"
        "        bool bad_dir = !(dr.x < -1e-12f * sqrt(dr.y * dr.z));\n"
        "        float fb_sc = (sqrt(dr.y) > 1.0f) ? (1.0f / sqrt(dr.y)) : 1.0f;\n"
        "        for (uint j = tid; j < D; j += 256u) {\n"
        "            float lo = (lp.has_lb != 0u) ? lb[j] : -INFINITY;\n"
        "            float hi = (lp.has_ub != 0u) ? ub[j] : INFINITY;\n"
        "            float xj = x_cur[j], gj = g_cur[j];\n"
        "            bool act = (isfinite(lo) && xj <= lo + beps && gj > 0.0f) ||\n"
        "                       (isfinite(hi) && xj >= hi - beps && gj < 0.0f);\n"
        "            float dj = bad_dir ? (act ? 0.0f : -fb_sc * gj) : dir[j];\n"
        "            dir[j] = dj;\n"
        "            x_trial[j] = clamp(xj + dj, lo, hi);\n"
        "        }\n"
        "        if (tid == 0u) { st->step = 1.0f; st->gamma = gamma; }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Pipeline State Objects (ARC-Safe Cleanup)
// ---------------------------------------------------------------------------

typedef struct opt_gpu_cache {
    uint64_t registry_id;
    id<MTLLibrary> kq_lib;
    id<MTLLibrary> nl_lib;

    id<MTLComputePipelineState> kalman_tg16_m8;
    id<MTLComputePipelineState> kalman_tg32_m16;
    id<MTLComputePipelineState> kalman_gen;

    id<MTLComputePipelineState> qp_reg32;
    id<MTLComputePipelineState> qp_reg64;
    id<MTLComputePipelineState> qp_sg32;
    id<MTLComputePipelineState> qp_sg64;
    id<MTLComputePipelineState> qp_tg128;

    id<MTLComputePipelineState> nnls_gram_syrk;
    id<MTLComputePipelineState> nnls_atb;
    id<MTLComputePipelineState> nnls_power_lip;
    id<MTLComputePipelineState> nnls_fista_batch;

    id<MTLComputePipelineState> lbfgsb_og_d256;
    id<MTLComputePipelineState> lbfgsb_og_gen;
    id<MTLComputePipelineState> lbfgsb_og_quad_rosen;
    id<MTLComputePipelineState> lbfgsb_step;

    struct opt_gpu_cache *next;
} opt_gpu_cache;

static pthread_mutex_t g_opt_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static opt_gpu_cache *g_opt_cache_head = NULL;

static void clear_opt_cache(opt_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->kq_lib = nil;
    c->nl_lib = nil;
    c->kalman_tg16_m8 = nil;
    c->kalman_tg32_m16 = nil;
    c->kalman_gen = nil;
    c->qp_reg32 = nil;
    c->qp_reg64 = nil;
    c->qp_sg32 = nil;
    c->qp_sg64 = nil;
    c->qp_tg128 = nil;
    c->nnls_gram_syrk = nil;
    c->nnls_atb = nil;
    c->nnls_power_lip = nil;
    c->nnls_fista_batch = nil;
    c->lbfgsb_og_d256 = nil;
    c->lbfgsb_og_gen = nil;
    c->lbfgsb_og_quad_rosen = nil;
    c->lbfgsb_step = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal function %s missing", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn
                                                                         error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "Metal PSO %s failed: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static opt_gpu_cache *get_opt_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_opt_cache_lock);
    for (opt_gpu_cache *p = g_opt_cache_head; p != NULL; p = p->next) {
        if (p->registry_id == rid) {
            pthread_mutex_unlock(&g_opt_cache_lock);
            return p;
        }
    }

    opt_gpu_cache *node = (opt_gpu_cache *)calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of host memory for opt GPU cache");
        pthread_mutex_unlock(&g_opt_cache_lock);
        return NULL;
    }
    node->registry_id = rid;

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;

    int ok = 1;
    NSError *err = nil;
    node->kq_lib = [dev newLibraryWithSource:opt_kalman_qp_metal_source()
                                     options:opts
                                       error:&err];
    if (node->kq_lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal opt kalman/qp compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        ok = 0;
    }
    if (ok) {
        err = nil;
        node->nl_lib = [dev newLibraryWithSource:opt_nnls_lbfgsb_metal_source()
                                         options:opts
                                           error:&err];
        if (node->nl_lib == nil) {
            if (msg != NULL && msg_sz > 0u) {
                snprintf(msg, msg_sz,
                         "Metal opt nnls/lbfgsb compile failed: %s",
                         err != nil ? err.localizedDescription.UTF8String
                                    : "unknown");
            }
            ok = 0;
        }
    }

#define LOAD_PSO(libfield, field, name)                                        \
    do {                                                                       \
        if (ok) {                                                              \
            node->field =                                                      \
                make_pso(dev, node->libfield, @(name), msg, msg_sz);           \
            if (node->field == nil) {                                          \
                ok = 0;                                                        \
            }                                                                  \
        }                                                                      \
    } while (0)

    LOAD_PSO(kq_lib, kalman_tg16_m8, "kalman_filter_tg16_m8");
    LOAD_PSO(kq_lib, kalman_tg32_m16, "kalman_filter_tg32_m16");
    LOAD_PSO(kq_lib, kalman_gen, "kalman_gen");
    LOAD_PSO(kq_lib, qp_reg32, "qp_admm_reg32");
    LOAD_PSO(kq_lib, qp_reg64, "qp_admm_reg64");
    LOAD_PSO(kq_lib, qp_sg32, "qp_admm_sg32");
    LOAD_PSO(kq_lib, qp_sg64, "qp_admm_sg64");
    LOAD_PSO(kq_lib, qp_tg128, "qp_admm_tg128");

    LOAD_PSO(nl_lib, nnls_gram_syrk, "nnls_gram_syrk");
    LOAD_PSO(nl_lib, nnls_atb, "nnls_atb");
    LOAD_PSO(nl_lib, nnls_power_lip, "nnls_power_lip");
    LOAD_PSO(nl_lib, nnls_fista_batch, "nnls_fista_batch");
    LOAD_PSO(nl_lib, lbfgsb_og_d256, "lbfgsb_og_d256");
    LOAD_PSO(nl_lib, lbfgsb_og_gen, "lbfgsb_og_gen");
    LOAD_PSO(nl_lib, lbfgsb_og_quad_rosen, "lbfgsb_og_quad_rosen");
    LOAD_PSO(nl_lib, lbfgsb_step, "lbfgsb_step");
#undef LOAD_PSO

    if (!ok) {
        clear_opt_cache(node);
        free(node);
        pthread_mutex_unlock(&g_opt_cache_lock);
        return NULL;
    }

    node->next = g_opt_cache_head;
    g_opt_cache_head = node;
    pthread_mutex_unlock(&g_opt_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Callbacks, Zero Races)
// ---------------------------------------------------------------------------

@interface BmOptScratch : NSObject
@property(nonatomic, strong) id<MTLBuffer> privBuf;
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmOptScratch
@end

@interface BmOptScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmOptScratch *> *_slots;
}
- (instancetype)init;
- (BmOptScratch *)borrowForDevice:(id<MTLDevice>)dev bytes:(size_t)bytes;
- (void)recycle:(BmOptScratch *)sc;
@end

@implementation BmOptScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}

- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}

- (BmOptScratch *)borrowForDevice:(id<MTLDevice>)dev bytes:(size_t)bytes
{
    BmOptScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmOptScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmOptScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    if (bytes > 0u && (sc.privBuf == nil || sc.privBuf.length < bytes)) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        sc.privBuf = [dev newBufferWithLength:alloc_b
                                      options:MTLResourceStorageModePrivate];
        if (sc.privBuf == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmOptScratch *)sc
{
    if (sc == nil) {
        return;
    }
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Packed Scratch Layout Helpers (Exact Allocation == Sub-Buffer Offsets)
// ---------------------------------------------------------------------------

typedef struct opt_kalman_layout {
    size_t off_ws;
    size_t off_sink_p;
    size_t off_sink_ll;
    size_t total;
} opt_kalman_layout;

static opt_kalman_layout make_kalman_layout(const bm_opt_kalman_desc *d,
                                            uint32_t gpu_count, int do_smooth,
                                            int need_gen_ws)
{
    opt_kalman_layout l = {0};
    size_t off = 0u;
    l.off_ws = off;
    if (need_gen_ws && gpu_count > 0u) {
        size_t nn = (size_t)d->state_dim * d->state_dim;
        size_t nm = (size_t)d->state_dim * d->meas_dim;
        size_t mm = (size_t)d->meas_dim * d->meas_dim;
        size_t per = 4u * nn + 3u * nm + mm + (do_smooth ? (size_t)d->steps * nn : 0u);
        off += align256((size_t)gpu_count * per * sizeof(float));
    } else {
        off += 256u;
    }
    // Private writable sinks for optional NULL output slots (NEVER shared dummy_buf!)
    l.off_sink_p = off;
    off += 256u;
    l.off_sink_ll = off;
    off += 256u;
    l.total = off;
    return l;
}

typedef struct opt_qp_layout {
    size_t off_ws;
    size_t off_sink_y;
    size_t total;
} opt_qp_layout;

static opt_qp_layout make_qp_layout(const bm_opt_qp_desc *d, uint32_t gpu_count)
{
    opt_qp_layout l = {0};
    size_t off = 0u;
    l.off_ws = off;
    size_t m1 = d->m > 0u ? (size_t)d->m : 1u;
    if (d->n <= 64u) {
        size_t need = (d->m > 128u) ? ((size_t)gpu_count * 2u * m1 * sizeof(float)) : 256u;
        off += align256(need);
    } else {
        size_t per = (size_t)d->n * d->n + 5u * d->n + 2u * m1;
        off += align256((size_t)gpu_count * per * sizeof(float));
    }
    l.off_sink_y = off;
    off += 256u;
    l.total = off;
    return l;
}

typedef struct opt_nnls_layout {
    size_t off_G;
    size_t off_C;
    size_t off_lip_ws;
    size_t off_lip;
    size_t off_fista_ws;
    size_t total;
} opt_nnls_layout;

static opt_nnls_layout make_nnls_layout(const bm_opt_nnls_desc *d,
                                        uint32_t col_count)
{
    opt_nnls_layout l = {0};
    size_t off = 0u;
    l.off_G = off;
    off += align256((size_t)d->n * d->n * sizeof(float));
    l.off_C = off;
    off += align256((size_t)d->n * d->k_rhs * sizeof(float));
    l.off_lip_ws = off;
    off += align256(2u * (size_t)d->n * sizeof(float));
    l.off_lip = off;
    off += 256u;
    l.off_fista_ws = off;
    off += align256((size_t)col_count * 3u * d->n * sizeof(float));
    l.total = off;
    return l;
}

typedef struct opt_lbfgsb_layout {
    size_t off_state;
    size_t off_part_fg;
    size_t off_vecs;
    size_t off_sink_sum;
    size_t total;
    uint32_t num_tgs;
} opt_lbfgsb_layout;

static opt_lbfgsb_layout make_lbfgsb_layout(const bm_opt_lbfgsb_desc *d,
                                            uint32_t row_count)
{
    opt_lbfgsb_layout l = {0};
    uint32_t m_hist = d->history > 0u ? d->history : 10u;
    uint32_t ntgs = 1u;
    if (d->objective <= BM_OPT_OBJ_SOFTPLUS) {
        uint64_t work = (uint64_t)row_count * (uint64_t)d->dim;
        uint32_t max_rows_tg = (row_count + 127u) / 128u;
        if (max_rows_tg < 1u) max_rows_tg = 1u;
        uint32_t want = (uint32_t)((work + 131071ull) / 131072ull);
        if (want < 64u) want = 64u;
        if (want > max_rows_tg) want = max_rows_tg;
        if (want > 160u) want = 160u;
        ntgs = want;
    }
    l.num_tgs = ntgs;
    size_t off = 0u;
    l.off_state = off;
    off += 256u;
    l.off_part_fg = off;
    off += align256((size_t)ntgs * ((size_t)d->dim + 1u) * sizeof(float));
    l.off_vecs = off;
    off += align256((6u + 2u * (size_t)m_hist) * (size_t)d->dim * sizeof(float));
    l.off_sink_sum = off;
    off += 256u;
    l.total = off;
    return l;
}

// ---------------------------------------------------------------------------
// bm_gpu_opt Handle, SharedEvent Spin Wait, & Key-Aware Hetero Split State
// ---------------------------------------------------------------------------

typedef struct opt_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
} opt_hetero_track;

// Track slots: 0=qp, 1=kalman_filter, 2=kalman_smooth, 3=nnls, 4=lbfgsb
#define OPT_TRACK_COUNT 5

struct bm_gpu_opt {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    bm_opt_mode mode;
    float pinned_split;

    opt_gpu_cache *cache;
    BmOptScratch *exec_scratch;
    BmOptScratchPool *encode_pool;

    // Read-only placeholder for NULL optional INPUT slots ONLY (never bound writable!)
    id<MTLBuffer> ro_dummy_buf;
    // Shared host-readable buffer for L-BFGS-B summary readback / HETERO partials
    id<MTLBuffer> shared_buf;

    opt_hetero_track track[OPT_TRACK_COUNT];
    uint64_t lbfgsb_slot_key;
    uint32_t lbfgsb_slot_hint;
    pthread_mutex_t lock;
};

static pthread_mutex_t g_opt_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static opt_gpu_cache *lazy_cache_build(bm_gpu_opt *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    opt_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_opt_build_lock);
    if (c->cache == NULL) {
        opt_gpu_cache *built = get_opt_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    opt_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_opt_build_lock);
    return out;
}

static opt_gpu_cache *lazy_cache_get(const bm_gpu_opt *ctx_in)
{
    return lazy_cache_build((bm_gpu_opt *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_opt *eng, id<MTLCommandBuffer> cb,
                                 uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + OPT_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_opt *eng,
                                        id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        return BM_OK;
    }
    uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    return wait_event_spin(eng, cb, sig);
}

static bm_status ensure_exec_scratch_locked(bm_gpu_opt *eng, size_t bytes)
{
    if (bytes == 0u) return BM_OK;
    if (eng->exec_scratch == nil) {
        eng->exec_scratch = [[BmOptScratch alloc] init];
    }
    if (eng->exec_scratch.privBuf == nil ||
        eng->exec_scratch.privBuf.length < bytes) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        eng->exec_scratch.privBuf =
            [eng->dev newBufferWithLength:alloc_b
                                  options:MTLResourceStorageModePrivate];
        if (eng->exec_scratch.privBuf == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static bm_status ensure_shared_buf_locked(bm_gpu_opt *eng, size_t bytes)
{
    if (bytes == 0u) return BM_OK;
    if (eng->shared_buf == nil || eng->shared_buf.length < bytes) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        eng->shared_buf =
            [eng->dev newBufferWithLength:alloc_b
                                  options:MTLResourceStorageModeShared];
        if (eng->shared_buf == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static uint32_t cacheline_step_u32(size_t item_bytes)
{
    size_t rem = item_bytes & 127u;
    if (rem == 0u) {
        return 1u;
    }
    size_t a = 128u, b = rem;
    while (b != 0u) {
        size_t t = a % b;
        a = b;
        b = t;
    }
    return (uint32_t)(128u / a);
}

static double default_hetero_frac(int kind)
{
    if (kind == 0) return 0.78; // Batched ADMM QP
    if (kind == 1) return 0.80; // Batched Kalman filter
    if (kind == 2) return 0.72; // Batched RTS smoother
    if (kind == 3) return 0.50; // Multi-RHS NNLS
    return 0.85;                // L-BFGS-B
}

// Strict 128-byte cache-line disjoint split across ALL active outputs:
// step is the max (== lcm for powers of 2 dividing 128) of cacheline_step_u32
// across every active output buffer's item byte stride.
static uint32_t choose_split_aligned(const bm_gpu_opt *eng, int kind,
                                     uint64_t key, uint32_t total,
                                     uint32_t step)
{
    if (step == 0u) step = 1u;
    if (total <= step) {
        return 0u;
    }
    uint32_t min_g = step;
    uint32_t max_g = ((total - 1u) / step) * step;
    if (max_g < min_g) {
        return 0u;
    }
    double frac = (eng->pinned_split > 0.0f)
                      ? (double)eng->pinned_split
                      : ((eng->track[kind].key == key &&
                          eng->track[kind].gpu_frac > 0.0)
                             ? eng->track[kind].gpu_frac
                             : default_hetero_frac(kind));
    uint32_t g = (uint32_t)(frac * (double)total + 0.5);
    if (step > 1u) {
        g = ((g + step / 2u) / step) * step;
    }
    if (g < min_g) g = min_g;
    if (g > max_g) g = max_g;
    return g;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * OPT_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = OPT_HETERO_RATE_WEIGHT * cur +
                (1.0 - OPT_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > OPT_HETERO_OH_CAP_NS) return;
    double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / OPT_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = OPT_HETERO_RATE_WEIGHT * cur +
                (1.0 - OPT_HETERO_RATE_WEIGHT) * (*slot);
    }
}

// Key-aware calibration wait on calls 0..5 for ALL BM_OPT_HETERO ops.
static inline int want_hetero_cal_wait(const bm_gpu_opt *eng, int kind,
                                       uint64_t key, const double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) return 1;
    return eng->pinned_split == 0.0f &&
           (eng->track[kind].key != key || eng->track[kind].calls < 6u);
}

static void record_hetero_timing(bm_gpu_opt *eng, int kind, uint64_t key,
                                 uint32_t total, uint32_t gpu_n, uint32_t cpu_n,
                                 int had_ts, id<MTLCommandBuffer> cb,
                                 uint64_t t_commit, uint64_t t_cpu0,
                                 uint64_t t_cpu1, uint64_t t_wake,
                                 double *gpu_ns_out)
{
    opt_hetero_track *tr = &eng->track[kind];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_frac = default_hetero_frac(kind);
    }
    tr->calls++;
    uint64_t cpu_ns = t_cpu1 > t_cpu0 ? (t_cpu1 - t_cpu0) : 1ull;
    if (cpu_n > 0u) {
        update_rate(&tr->cpu_rate, (double)cpu_n, cpu_ns);
    }
    if (had_ts) {
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        double gpu_ns_d = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = gpu_ns_d;
        }
        uint64_t gpu_ns = gpu_ns_d > 0.0 ? (uint64_t)(gpu_ns_d + 0.5) : 0ull;
        if (gpu_ns > 0ull && gpu_n > 0u) {
            update_rate(&tr->gpu_rate, (double)gpu_n, gpu_ns);
            uint64_t gs_ns = host_sec_ns(gs);
            uint64_t ge_ns = host_sec_ns(ge);
            if (gs_ns > t_commit) {
                update_latency(&tr->gpu_launch_ns, gs_ns - t_commit);
            }
            if (t_wake > ge_ns) {
                update_latency(&tr->gpu_wake_ns, t_wake - ge_ns);
            }
        }
    }
    if (eng->pinned_split == 0.0f && tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
        double num = (double)total / tr->cpu_rate - oh;
        double den = (1.0 / tr->gpu_rate) + (1.0 / tr->cpu_rate);
        double f = (num / den) / (double)total;
        if (f < OPT_HETERO_MIN_FRAC) f = OPT_HETERO_MIN_FRAC;
        if (f > OPT_HETERO_MAX_FRAC) f = OPT_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > OPT_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
}

bm_status bm_gpu_opt_create(void *device, void *queue, bm_opt_mode mode,
                            bm_gpu_opt **out, char *message,
                            size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_opt_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev != nil && q != nil && q.device != dev) {
        set_msg(message, message_size, "queue device does not match device");
        return BM_ERR_ARG;
    }
    if (dev == nil && q != nil) {
        dev = q.device;
    }
    if (dev == nil) {
        dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no default Metal device");
            return BM_ERR_METAL;
        }
    }
    if (q == nil) {
        q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create Metal queue");
            return BM_ERR_METAL;
        }
    }
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    id<MTLBuffer> ro_dummy =
        [dev newBufferWithLength:256u options:MTLResourceStorageModePrivate];
    BmOptScratchPool *pool = [[BmOptScratchPool alloc] init];
    if (ev == nil || ro_dummy == nil || pool == nil) {
        set_msg(message, message_size, "failed to allocate Metal opt handle");
        return BM_ERR_METAL;
    }

    bm_gpu_opt *eng = (bm_gpu_opt *)calloc(1u, sizeof *eng);
    if (eng == NULL) {
        set_msg(message, message_size, "out of host memory");
        return BM_ERR_MEMORY;
    }
    eng->dev = dev;
    eng->queue = q;
    eng->event = ev;
    eng->mode = mode;
    eng->encode_pool = pool;
    eng->ro_dummy_buf = ro_dummy;
    pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_OPT_CPU && mode != BM_OPT_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_opt_free(eng);
        return BM_ERR_METAL;
    }
    *out = eng;
    return BM_OK;
}

void bm_gpu_opt_free(bm_gpu_opt *eng)
{
    if (eng == NULL) {
        return;
    }
    pthread_mutex_destroy(&eng->lock);
    eng->dev = nil;
    eng->queue = nil;
    eng->event = nil;
    eng->exec_scratch = nil;
    eng->encode_pool = nil;
    eng->ro_dummy_buf = nil;
    eng->shared_buf = nil;
    free(eng);
}

bm_status bm_gpu_opt_set_split(bm_gpu_opt *eng, float gpu_frac)
{
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->pinned_split = gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB Encoders (Shared by _encode and Blocking GPU/HETERO)
// ---------------------------------------------------------------------------

static bm_status encode_kalman_range_cb(
    bm_gpu_opt *eng, id<MTLCommandBuffer> cb, const bm_opt_kalman_desc *desc,
    int do_smooth, uint32_t b_start, uint32_t b_end, id<MTLBuffer> F_buf,
    size_t F_off, id<MTLBuffer> G_buf, size_t G_off, id<MTLBuffer> H_buf,
    size_t H_off, id<MTLBuffer> Q_buf, size_t Q_off, id<MTLBuffer> R_buf,
    size_t R_off, id<MTLBuffer> x0_buf, size_t x0_off, id<MTLBuffer> P0_buf,
    size_t P0_off, id<MTLBuffer> Y_buf, size_t Y_off, id<MTLBuffer> U_buf,
    size_t U_off, id<MTLBuffer> x_out_buf, size_t x_out_off,
    id<MTLBuffer> P_out_buf, size_t P_out_off, id<MTLBuffer> ll_buf,
    size_t ll_off, id<MTLBuffer> priv_buf, const opt_kalman_layout *lay)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    uint32_t count = b_end - b_start;
    if (count == 0u) return BM_OK;

    gpu_kalman_params kp = {0};
    kp.batch = desc->batch;
    kp.b_start = b_start;
    kp.b_end = b_end;
    kp.steps = desc->steps;
    kp.n = desc->state_dim;
    kp.m = desc->meas_dim;
    kp.p = desc->ctrl_dim;
    kp.shared_model = desc->shared_model;
    kp.joseph_form = desc->joseph_form;
    kp.store_all_P = desc->store_all_P;
    kp.has_P_out = (P_out_buf != nil) ? 1u : 0u;
    kp.has_ll_out = (ll_buf != nil) ? 1u : 0u;
    kp.do_smooth = do_smooth ? 1u : 0u;

    id<MTLBuffer> p_dst = (P_out_buf != nil) ? P_out_buf : priv_buf;
    size_t p_dst_off = (P_out_buf != nil) ? P_out_off : lay->off_sink_p;
    id<MTLBuffer> ll_dst = (ll_buf != nil) ? ll_buf : priv_buf;
    size_t ll_dst_off = (ll_buf != nil) ? ll_off : lay->off_sink_ll;

    int use_tg16 = (!do_smooth && desc->ctrl_dim == 0u &&
                    desc->state_dim <= 16u && desc->meas_dim <= 8u);
    int use_tg32 = (!do_smooth && !use_tg16 && desc->ctrl_dim == 0u &&
                    desc->state_dim <= 32u && desc->meas_dim <= 16u);

    id<MTLComputePipelineState> pso =
        use_tg16 ? lazy_cache_get(eng)->kalman_tg16_m8
                 : (use_tg32 ? lazy_cache_get(eng)->kalman_tg32_m16
                             : lazy_cache_get(eng)->kalman_gen);
    uint32_t tg = use_tg16 ? 32u : (use_tg32 ? 128u : 64u);
    if (!pso_supports_tg(pso, tg)) return BM_ERR_UNSUPPORTED;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (use_tg16 || use_tg32) {
        [enc setComputePipelineState:pso];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:F_buf offset:F_off atIndex:1];
        [enc setBuffer:H_buf offset:H_off atIndex:2];
        [enc setBuffer:Q_buf offset:Q_off atIndex:3];
        [enc setBuffer:R_buf offset:R_off atIndex:4];
        [enc setBuffer:x0_buf offset:x0_off atIndex:5];
        [enc setBuffer:P0_buf offset:P0_off atIndex:6];
        [enc setBuffer:Y_buf offset:Y_off atIndex:7];
        [enc setBuffer:x_out_buf offset:x_out_off atIndex:8];
        [enc setBuffer:p_dst offset:p_dst_off atIndex:9];
        [enc setBuffer:ll_dst offset:ll_dst_off atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else {
        id<MTLBuffer> g_src = (G_buf != nil) ? G_buf : eng->ro_dummy_buf;
        size_t g_src_off = (G_buf != nil) ? G_off : 0u;
        id<MTLBuffer> u_src = (U_buf != nil) ? U_buf : eng->ro_dummy_buf;
        size_t u_src_off = (U_buf != nil) ? U_off : 0u;
        [enc setComputePipelineState:pso];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:F_buf offset:F_off atIndex:1];
        [enc setBuffer:g_src offset:g_src_off atIndex:2];
        [enc setBuffer:H_buf offset:H_off atIndex:3];
        [enc setBuffer:Q_buf offset:Q_off atIndex:4];
        [enc setBuffer:R_buf offset:R_off atIndex:5];
        [enc setBuffer:x0_buf offset:x0_off atIndex:6];
        [enc setBuffer:P0_buf offset:P0_off atIndex:7];
        [enc setBuffer:Y_buf offset:Y_off atIndex:8];
        [enc setBuffer:u_src offset:u_src_off atIndex:9];
        [enc setBuffer:x_out_buf offset:x_out_off atIndex:10];
        [enc setBuffer:p_dst offset:p_dst_off atIndex:11];
        [enc setBuffer:ll_dst offset:ll_dst_off atIndex:12];
        [enc setBuffer:priv_buf offset:lay->off_ws atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_qp_range_cb(
    bm_gpu_opt *eng, id<MTLCommandBuffer> cb, const bm_opt_qp_desc *desc,
    uint32_t b_start, uint32_t b_end, id<MTLBuffer> P_buf, size_t P_off,
    id<MTLBuffer> q_buf, size_t q_off, id<MTLBuffer> A_buf, size_t A_off,
    id<MTLBuffer> l_buf, size_t l_off, id<MTLBuffer> u_buf, size_t u_off,
    id<MTLBuffer> lb_buf, size_t lb_off, id<MTLBuffer> ub_buf, size_t ub_off,
    id<MTLBuffer> x_buf, size_t x_off, id<MTLBuffer> y_buf, size_t y_off,
    id<MTLBuffer> priv_buf, const opt_qp_layout *lay)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    uint32_t count = b_end - b_start;
    if (count == 0u) return BM_OK;

    gpu_qp_params qp = {0};
    qp.batch = desc->batch;
    qp.b_start = b_start;
    qp.b_end = b_end;
    qp.n = desc->n;
    qp.m = desc->m;
    qp.shared_pa = desc->shared_pa;
    qp.max_iters = desc->max_iters > 0u ? desc->max_iters : 250u;
    qp.check_interval = desc->check_interval > 0u ? desc->check_interval : 25u;
    qp.adaptive_rho = desc->adaptive_rho;
    qp.has_lb = (lb_buf != nil) ? 1u : 0u;
    qp.has_ub = (ub_buf != nil) ? 1u : 0u;
    qp.has_y_out = (y_buf != nil && desc->m > 0u) ? 1u : 0u;
    qp.rho = (float)desc->rho;
    qp.sigma = desc->sigma > 0.0 ? (float)desc->sigma : 1e-6f;
    qp.alpha = desc->alpha > 0.0 ? (float)desc->alpha : 1.6f;
    qp.eps_abs = desc->eps_abs > 0.0 ? (float)desc->eps_abs : 1e-4f;
    qp.eps_rel = desc->eps_rel > 0.0 ? (float)desc->eps_rel : 1e-4f;

    id<MTLBuffer> a_src = (desc->m > 0u && A_buf != nil) ? A_buf : eng->ro_dummy_buf;
    size_t a_src_off = (desc->m > 0u && A_buf != nil) ? A_off : 0u;
    id<MTLBuffer> l_src = (desc->m > 0u && l_buf != nil) ? l_buf : eng->ro_dummy_buf;
    size_t l_src_off = (desc->m > 0u && l_buf != nil) ? l_off : 0u;
    id<MTLBuffer> u_src = (desc->m > 0u && u_buf != nil) ? u_buf : eng->ro_dummy_buf;
    size_t u_src_off = (desc->m > 0u && u_buf != nil) ? u_off : 0u;
    id<MTLBuffer> lb_src = (lb_buf != nil) ? lb_buf : eng->ro_dummy_buf;
    size_t lb_src_off = (lb_buf != nil) ? lb_off : 0u;
    id<MTLBuffer> ub_src = (ub_buf != nil) ? ub_buf : eng->ro_dummy_buf;
    size_t ub_src_off = (ub_buf != nil) ? ub_off : 0u;
    id<MTLBuffer> y_dst = (y_buf != nil && desc->m > 0u) ? y_buf : priv_buf;
    size_t y_dst_off = (y_buf != nil && desc->m > 0u) ? y_off : lay->off_sink_y;

    id<MTLComputePipelineState> pso = nil;
    uint32_t want_tg = 32u;
    if (desc->n <= 32u) {
        if (desc->m > 0u && desc->m <= 64u &&
            lazy_cache_get(eng)->qp_reg32.maxTotalThreadsPerThreadgroup >= 128u) {
            pso = lazy_cache_get(eng)->qp_reg32;
            want_tg = 128u;
        } else {
            pso = lazy_cache_get(eng)->qp_sg32;
            want_tg = 32u;
        }
    } else if (desc->n <= 64u) {
        if (desc->m > 0u && desc->m <= 128u &&
            lazy_cache_get(eng)->qp_reg64.maxTotalThreadsPerThreadgroup >= 256u) {
            pso = lazy_cache_get(eng)->qp_reg64;
            want_tg = 256u;
        } else {
            pso = lazy_cache_get(eng)->qp_sg64;
            want_tg = 64u;
        }
    } else {
        pso = lazy_cache_get(eng)->qp_tg128;
        want_tg = 128u;
    }
    if (!pso_supports_tg(pso, want_tg)) return BM_ERR_UNSUPPORTED;
    uint32_t tg = want_tg;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    [enc setComputePipelineState:pso];
    [enc setBytes:&qp length:sizeof qp atIndex:0];
    [enc setBuffer:P_buf offset:P_off atIndex:1];
    [enc setBuffer:q_buf offset:q_off atIndex:2];
    [enc setBuffer:a_src offset:a_src_off atIndex:3];
    [enc setBuffer:l_src offset:l_src_off atIndex:4];
    [enc setBuffer:u_src offset:u_src_off atIndex:5];
    [enc setBuffer:lb_src offset:lb_src_off atIndex:6];
    [enc setBuffer:ub_src offset:ub_src_off atIndex:7];
    [enc setBuffer:x_buf offset:x_off atIndex:8];
    [enc setBuffer:y_dst offset:y_dst_off atIndex:9];
    [enc setBuffer:priv_buf offset:lay->off_ws atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_nnls_cols_cb(
    bm_gpu_opt *eng, id<MTLCommandBuffer> cb, const bm_opt_nnls_desc *desc,
    uint32_t c_start, uint32_t c_end, id<MTLBuffer> A_buf, size_t A_off,
    id<MTLBuffer> B_buf, size_t B_off, id<MTLBuffer> X_buf, size_t X_off,
    id<MTLBuffer> priv_buf, const opt_nnls_layout *lay)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    uint32_t col_cnt = c_end - c_start;
    if (col_cnt == 0u) return BM_OK;

    gpu_nnls_params np = {0};
    np.m = desc->m;
    np.n = desc->n;
    np.k_rhs = desc->k_rhs;
    np.c_start = c_start;
    np.c_end = c_end;
    np.max_iters = desc->max_iters > 0u ? desc->max_iters : 600u;
    np.tol = desc->tol > 0.0 ? (float)desc->tol : 1e-5f;

    if (!pso_supports_tg(lazy_cache_get(eng)->nnls_gram_syrk, 128u) ||
        !pso_supports_tg(lazy_cache_get(eng)->nnls_atb, 128u) ||
        !pso_supports_tg(lazy_cache_get(eng)->nnls_power_lip, 128u) ||
        !pso_supports_tg(lazy_cache_get(eng)->nnls_fista_batch, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    uint32_t nb_n = (desc->n + 31u) / 32u;
    uint32_t nb_k = (desc->k_rhs + 31u) / 32u;

    [enc setComputePipelineState:lazy_cache_get(eng)->nnls_gram_syrk];
    [enc setBytes:&np length:sizeof np atIndex:0];
    [enc setBuffer:A_buf offset:A_off atIndex:1];
    [enc setBuffer:priv_buf offset:lay->off_G atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(nb_n, nb_n, 1)
        threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(eng)->nnls_atb];
    [enc setBytes:&np length:sizeof np atIndex:0];
    [enc setBuffer:A_buf offset:A_off atIndex:1];
    [enc setBuffer:B_buf offset:B_off atIndex:2];
    [enc setBuffer:priv_buf offset:lay->off_C atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(nb_k, nb_n, 1)
        threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(eng)->nnls_power_lip];
    [enc setBytes:&np length:sizeof np atIndex:0];
    [enc setBuffer:priv_buf offset:lay->off_G atIndex:1];
    [enc setBuffer:priv_buf offset:lay->off_lip_ws atIndex:2];
    [enc setBuffer:priv_buf offset:lay->off_lip atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(eng)->nnls_fista_batch];
    [enc setBytes:&np length:sizeof np atIndex:0];
    [enc setBuffer:priv_buf offset:lay->off_G atIndex:1];
    [enc setBuffer:priv_buf offset:lay->off_C atIndex:2];
    [enc setBuffer:priv_buf offset:lay->off_lip atIndex:3];
    [enc setBuffer:X_buf offset:X_off atIndex:4];
    [enc setBuffer:priv_buf offset:lay->off_fista_ws atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(col_cnt, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

static void encode_lbfgsb_og_dispatch(bm_gpu_opt *eng,
                                      id<MTLComputeCommandEncoder> enc,
                                      const gpu_lbfgsb_params *lp,
                                      id<MTLBuffer> X_buf, size_t X_off,
                                      id<MTLBuffer> y_buf, size_t y_off,
                                      id<MTLBuffer> priv_buf,
                                      const opt_lbfgsb_layout *lay)
{
    size_t x_trial_off = lay->off_vecs + (size_t)lp->dim * sizeof(float);
    id<MTLBuffer> x_src = (X_buf != nil) ? X_buf : eng->ro_dummy_buf;
    size_t x_src_off = (X_buf != nil) ? X_off : 0u;
    id<MTLBuffer> y_src = (y_buf != nil) ? y_buf : eng->ro_dummy_buf;
    size_t y_src_off = (y_buf != nil) ? y_off : 0u;

    if (lp->objective >= 4u) {
        id<MTLComputePipelineState> pso = lazy_cache_get(eng)->lbfgsb_og_quad_rosen;
        [enc setComputePipelineState:pso];
        [enc setBytes:lp length:sizeof *lp atIndex:0];
        [enc setBuffer:x_src offset:x_src_off atIndex:1];
        [enc setBuffer:y_src offset:y_src_off atIndex:2];
        [enc setBuffer:priv_buf offset:x_trial_off atIndex:3];
        [enc setBuffer:priv_buf offset:lay->off_state atIndex:4];
        [enc setBuffer:priv_buf offset:lay->off_part_fg atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
    } else if (lp->dim <= 256u && (lp->dim & 3u) == 0u &&
               (x_src_off & 15u) == 0u && (x_trial_off & 15u) == 0u) {
        id<MTLComputePipelineState> pso = lazy_cache_get(eng)->lbfgsb_og_d256;
        [enc setComputePipelineState:pso];
        [enc setBytes:lp length:sizeof *lp atIndex:0];
        [enc setBuffer:x_src offset:x_src_off atIndex:1];
        [enc setBuffer:y_src offset:y_src_off atIndex:2];
        [enc setBuffer:priv_buf offset:x_trial_off atIndex:3];
        [enc setBuffer:priv_buf offset:lay->off_state atIndex:4];
        [enc setBuffer:priv_buf offset:lay->off_part_fg atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(lp->num_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
    } else {
        id<MTLComputePipelineState> pso = lazy_cache_get(eng)->lbfgsb_og_gen;
        [enc setComputePipelineState:pso];
        [enc setBytes:lp length:sizeof *lp atIndex:0];
        [enc setBuffer:x_src offset:x_src_off atIndex:1];
        [enc setBuffer:y_src offset:y_src_off atIndex:2];
        [enc setBuffer:priv_buf offset:x_trial_off atIndex:3];
        [enc setBuffer:priv_buf offset:lay->off_state atIndex:4];
        [enc setBuffer:priv_buf offset:lay->off_part_fg atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(lp->num_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
    }
}

static bm_status encode_lbfgsb_chunk_cb(
    bm_gpu_opt *eng, id<MTLCommandBuffer> cb, const bm_opt_lbfgsb_desc *desc,
    int is_first_chunk, uint32_t chunk_iters, uint32_t summary_mode,
    id<MTLBuffer> X_buf, size_t X_off, id<MTLBuffer> y_buf, size_t y_off,
    id<MTLBuffer> lb_buf, size_t lb_off, id<MTLBuffer> ub_buf, size_t ub_off,
    id<MTLBuffer> x_init_buf, size_t x_init_off, id<MTLBuffer> x_out_buf,
    size_t x_out_off, id<MTLBuffer> sum_buf, size_t sum_off,
    id<MTLBuffer> priv_buf, const opt_lbfgsb_layout *lay)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    gpu_lbfgsb_params lp = {0};
    lp.objective = (uint32_t)desc->objective;
    lp.n_samples = desc->n_samples;
    lp.i_start = 0u;
    lp.i_end = desc->n_samples;
    lp.dim = desc->dim;
    lp.history = desc->history > 0u ? desc->history : 10u;
    lp.max_iters = desc->max_iters > 0u ? desc->max_iters : 100u;
    lp.num_tgs = lay->num_tgs;
    lp.has_lb = (lb_buf != nil) ? 1u : 0u;
    lp.has_ub = (ub_buf != nil) ? 1u : 0u;
    lp.has_x_init = (x_init_buf != nil) ? 1u : 0u;
    lp.summary_mode = (sum_buf != nil) ? summary_mode : 0u;
    lp.l2_reg = (float)desc->l2_reg;
    lp.delta = desc->delta > 0.0 ? (float)desc->delta : 1.0f;
    lp.gtol = desc->gtol > 0.0 ? (float)desc->gtol : 1e-5f;
    lp.ftol = (float)desc->ftol;

    id<MTLComputePipelineState> pso_og =
        (lp.objective >= 4u)
            ? lazy_cache_get(eng)->lbfgsb_og_quad_rosen
            : ((lp.dim <= 256u && (lp.dim & 3u) == 0u &&
                ((X_buf != nil ? X_off : 0u) & 15u) == 0u &&
                ((lay->off_vecs + (size_t)lp.dim * sizeof(float)) & 15u) == 0u)
                   ? lazy_cache_get(eng)->lbfgsb_og_d256
                   : lazy_cache_get(eng)->lbfgsb_og_gen);
    id<MTLComputePipelineState> pso_step = lazy_cache_get(eng)->lbfgsb_step;
    if (!pso_supports_tg(pso_og, 128u) || !pso_supports_tg(pso_step, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLBuffer> lb_src = (lb_buf != nil) ? lb_buf : eng->ro_dummy_buf;
    size_t lb_src_off = (lb_buf != nil) ? lb_off : 0u;
    id<MTLBuffer> ub_src = (ub_buf != nil) ? ub_buf : eng->ro_dummy_buf;
    size_t ub_src_off = (ub_buf != nil) ? ub_off : 0u;
    id<MTLBuffer> xi_src = (x_init_buf != nil) ? x_init_buf : eng->ro_dummy_buf;
    size_t xi_src_off = (x_init_buf != nil) ? x_init_off : 0u;
    id<MTLBuffer> s_dst = (sum_buf != nil) ? sum_buf : priv_buf;
    size_t s_dst_off = (sum_buf != nil) ? sum_off : lay->off_sink_sum;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    uint32_t tg_step = 256u;

#define DISPATCH_STEP(mode_v, chk_v)                                           \
    do {                                                                       \
        lp.step_mode = (mode_v);                                               \
        lp.check_ls = (chk_v);                                                 \
        [enc setComputePipelineState:pso_step];                                \
        [enc setBytes:&lp length:sizeof lp atIndex:0];                         \
        [enc setBuffer:lb_src offset:lb_src_off atIndex:1];                    \
        [enc setBuffer:ub_src offset:ub_src_off atIndex:2];                    \
        [enc setBuffer:xi_src offset:xi_src_off atIndex:3];                    \
        [enc setBuffer:x_out_buf offset:x_out_off atIndex:4];                  \
        [enc setBuffer:s_dst offset:s_dst_off atIndex:5];                      \
        [enc setBuffer:priv_buf offset:lay->off_part_fg atIndex:6];            \
        [enc setBuffer:priv_buf offset:lay->off_state atIndex:7];              \
        [enc setBuffer:priv_buf offset:lay->off_vecs atIndex:8];               \
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)                          \
            threadsPerThreadgroup:MTLSizeMake(tg_step, 1, 1)];                 \
    } while (0)

    if (is_first_chunk) {
        DISPATCH_STEP(0u, 0u);
        lp.check_ls = 0u;
        encode_lbfgsb_og_dispatch(eng, enc, &lp, X_buf, X_off, y_buf, y_off,
                                  priv_buf, lay);
        DISPATCH_STEP(1u, 0u);
    }

    // Unified zero-waste slot dispatch: every (og, step) pair handles either
    // an accepted L-BFGS-B iteration or an Armijo backtrack automatically!
    for (uint32_t it = 0u; it < chunk_iters; it++) {
        lp.check_ls = 0u;
        encode_lbfgsb_og_dispatch(eng, enc, &lp, X_buf, X_off, y_buf, y_off,
                                  priv_buf, lay);
        DISPATCH_STEP(2u, 0u);
    }
    DISPATCH_STEP(3u, 0u);
#undef DISPATCH_STEP

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-Command-Buffer _encode APIs (Zero Host Waits)
// ---------------------------------------------------------------------------

bm_status bm_gpu_opt_qp_admm_encode(
    bm_gpu_opt *eng, void *command_buffer, const bm_opt_qp_desc *desc,
    void *P_buf, size_t P_off, void *q_buf, size_t q_off, void *A_buf,
    size_t A_off, void *l_buf, size_t l_off, void *u_buf, size_t u_off,
    void *lb_buf, size_t lb_off, void *ub_buf, size_t ub_off, void *x_buf,
    size_t x_off, void *y_buf, size_t y_off)
{
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_opt_qp_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> bP = (__bridge id<MTLBuffer>)P_buf;
    id<MTLBuffer> bq = (__bridge id<MTLBuffer>)q_buf;
    id<MTLBuffer> bA = (__bridge id<MTLBuffer>)A_buf;
    id<MTLBuffer> bl = (__bridge id<MTLBuffer>)l_buf;
    id<MTLBuffer> bu = (__bridge id<MTLBuffer>)u_buf;
    id<MTLBuffer> blb = (__bridge id<MTLBuffer>)lb_buf;
    id<MTLBuffer> bub = (__bridge id<MTLBuffer>)ub_buf;
    id<MTLBuffer> bx = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y_buf;

    size_t pa_cnt = desc->shared_pa ? 1u : (size_t)desc->batch;
    size_t p_bytes = pa_cnt * desc->n * desc->n * sizeof(float);
    size_t q_bytes = (size_t)desc->batch * desc->n * sizeof(float);
    size_t a_bytes = pa_cnt * desc->m * desc->n * sizeof(float);
    size_t m_bytes = (size_t)desc->batch * desc->m * sizeof(float);

    if (!check_range(bP, P_off, p_bytes, 4u) ||
        !check_range(bq, q_off, q_bytes, 4u) ||
        !check_range(bx, x_off, q_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (desc->m > 0u) {
        if (!check_range(bA, A_off, a_bytes, 4u) ||
            !check_range(bl, l_off, m_bytes, 4u) ||
            !check_range(bu, u_off, m_bytes, 4u)) {
            return BM_ERR_ARG;
        }
        if (by != nil && !check_range(by, y_off, m_bytes, 4u)) {
            return BM_ERR_ARG;
        }
    }
    if (blb != nil && !check_range(blb, lb_off, q_bytes, 4u)) return BM_ERR_ARG;
    if (bub != nil && !check_range(bub, ub_off, q_bytes, 4u)) return BM_ERR_ARG;

    if (bufs_overlap(bx, x_off, q_bytes, bP, P_off, p_bytes) ||
        bufs_overlap(bx, x_off, q_bytes, bq, q_off, q_bytes) ||
        bufs_overlap(bx, x_off, q_bytes, bA, A_off, a_bytes) ||
        bufs_overlap(bx, x_off, q_bytes, bl, l_off, m_bytes) ||
        bufs_overlap(bx, x_off, q_bytes, bu, u_off, m_bytes) ||
        bufs_overlap(bx, x_off, q_bytes, blb, lb_off, q_bytes) ||
        bufs_overlap(bx, x_off, q_bytes, bub, ub_off, q_bytes) ||
        bufs_overlap(bx, x_off, q_bytes, by, y_off, m_bytes)) {
        return BM_ERR_ARG;
    }
    if (by != nil && desc->m > 0u &&
        (bufs_overlap(by, y_off, m_bytes, bP, P_off, p_bytes) ||
         bufs_overlap(by, y_off, m_bytes, bq, q_off, q_bytes) ||
         bufs_overlap(by, y_off, m_bytes, bA, A_off, a_bytes) ||
         bufs_overlap(by, y_off, m_bytes, bl, l_off, m_bytes) ||
         bufs_overlap(by, y_off, m_bytes, bu, u_off, m_bytes) ||
         bufs_overlap(by, y_off, m_bytes, blb, lb_off, q_bytes) ||
         bufs_overlap(by, y_off, m_bytes, bub, ub_off, q_bytes))) {
        return BM_ERR_ARG;
    }

    opt_qp_layout lay = make_qp_layout(desc, desc->batch);
    BmOptScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                   bytes:lay.total];
    if (sc == nil) return BM_ERR_METAL;

    st = encode_qp_range_cb(eng, cb, desc, 0u, desc->batch, bP, P_off, bq,
                            q_off, bA, A_off, bl, l_off, bu, u_off, blb, lb_off,
                            bub, ub_off, bx, x_off, by, y_off, sc.privBuf,
                            &lay);
    if (st != BM_OK) {
        [eng->encode_pool recycle:sc];
        return st;
    }
    uint64_t next_sig = sc.doneSig + 1u;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    [eng->encode_pool recycle:sc];
    return BM_OK;
}

static bm_status kalman_encode_common(
    bm_gpu_opt *eng, void *command_buffer, const bm_opt_kalman_desc *desc,
    int do_smooth, void *F_buf, size_t F_off, void *G_buf, size_t G_off,
    void *H_buf, size_t H_off, void *Q_buf, size_t Q_off, void *R_buf,
    size_t R_off, void *x0_buf, size_t x0_off, void *P0_buf, size_t P0_off,
    void *Y_buf, size_t Y_off, void *U_buf, size_t U_off, void *x_out_buf,
    size_t x_out_off, void *P_out_buf, size_t P_out_off, void *ll_buf,
    size_t ll_off)
{
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_opt_kalman_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> bF = (__bridge id<MTLBuffer>)F_buf;
    id<MTLBuffer> bG = (__bridge id<MTLBuffer>)G_buf;
    id<MTLBuffer> bH = (__bridge id<MTLBuffer>)H_buf;
    id<MTLBuffer> bQ = (__bridge id<MTLBuffer>)Q_buf;
    id<MTLBuffer> bR = (__bridge id<MTLBuffer>)R_buf;
    id<MTLBuffer> bx0 = (__bridge id<MTLBuffer>)x0_buf;
    id<MTLBuffer> bP0 = (__bridge id<MTLBuffer>)P0_buf;
    id<MTLBuffer> bY = (__bridge id<MTLBuffer>)Y_buf;
    id<MTLBuffer> bU = (__bridge id<MTLBuffer>)U_buf;
    id<MTLBuffer> bxo = (__bridge id<MTLBuffer>)x_out_buf;
    id<MTLBuffer> bPo = (__bridge id<MTLBuffer>)P_out_buf;
    id<MTLBuffer> bll = (__bridge id<MTLBuffer>)ll_buf;

    size_t mc = desc->shared_model ? 1u : (size_t)desc->batch;
    size_t n = desc->state_dim, m = desc->meas_dim, p = desc->ctrl_dim;
    size_t T = desc->steps, B = desc->batch;
    size_t f_b = mc * n * n * sizeof(float);
    size_t g_b = mc * n * p * sizeof(float);
    size_t h_b = mc * m * n * sizeof(float);
    size_t r_b = mc * m * m * sizeof(float);
    size_t x0_b = B * n * sizeof(float);
    size_t P0_b = B * n * n * sizeof(float);
    size_t y_b = B * T * m * sizeof(float);
    size_t u_b = B * T * p * sizeof(float);
    size_t xo_b = B * T * n * sizeof(float);
    size_t Po_b = B * (desc->store_all_P ? T : 1u) * n * n * sizeof(float);
    size_t ll_b = B * sizeof(float);

    if (!check_range(bF, F_off, f_b, 4u) ||
        !check_range(bH, H_off, h_b, 4u) ||
        !check_range(bQ, Q_off, f_b, 4u) ||
        !check_range(bR, R_off, r_b, 4u) ||
        !check_range(bx0, x0_off, x0_b, 4u) ||
        !check_range(bP0, P0_off, P0_b, 4u) ||
        !check_range(bY, Y_off, y_b, 4u) ||
        !check_range(bxo, x_out_off, xo_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (p > 0u && (!check_range(bG, G_off, g_b, 4u) ||
                   !check_range(bU, U_off, u_b, 4u))) {
        return BM_ERR_ARG;
    }
    if (bPo != nil && !check_range(bPo, P_out_off, Po_b, 4u)) return BM_ERR_ARG;
    if (bll != nil && !check_range(bll, ll_off, ll_b, 4u)) return BM_ERR_ARG;

    if (bufs_overlap(bxo, x_out_off, xo_b, bPo, P_out_off, Po_b) ||
        bufs_overlap(bxo, x_out_off, xo_b, bll, ll_off, ll_b) ||
        bufs_overlap(bPo, P_out_off, Po_b, bll, ll_off, ll_b)) {
        return BM_ERR_ARG;
    }

    int need_gen =
        do_smooth || p > 0u || n > 32u || m > 16u;
    opt_kalman_layout lay = make_kalman_layout(desc, desc->batch, do_smooth, need_gen);
    BmOptScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                   bytes:lay.total];
    if (sc == nil) return BM_ERR_METAL;

    st = encode_kalman_range_cb(eng, cb, desc, do_smooth, 0u, desc->batch, bF,
                                F_off, bG, G_off, bH, H_off, bQ, Q_off, bR,
                                R_off, bx0, x0_off, bP0, P0_off, bY, Y_off, bU,
                                U_off, bxo, x_out_off, bPo, P_out_off, bll,
                                ll_off, sc.privBuf, &lay);
    if (st != BM_OK) {
        [eng->encode_pool recycle:sc];
        return st;
    }
    uint64_t next_sig = sc.doneSig + 1u;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    [eng->encode_pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_opt_kalman_filter_encode(
    bm_gpu_opt *eng, void *command_buffer, const bm_opt_kalman_desc *desc,
    void *F_buf, size_t F_off, void *G_buf, size_t G_off, void *H_buf,
    size_t H_off, void *Q_buf, size_t Q_off, void *R_buf, size_t R_off,
    void *x0_buf, size_t x0_off, void *P0_buf, size_t P0_off, void *Y_buf,
    size_t Y_off, void *U_buf, size_t U_off, void *x_filt_buf,
    size_t x_filt_off, void *P_out_buf, size_t P_out_off, void *loglik_buf,
    size_t loglik_off)
{
    return kalman_encode_common(eng, command_buffer, desc, 0, F_buf, F_off,
                                G_buf, G_off, H_buf, H_off, Q_buf, Q_off, R_buf,
                                R_off, x0_buf, x0_off, P0_buf, P0_off, Y_buf,
                                Y_off, U_buf, U_off, x_filt_buf, x_filt_off,
                                P_out_buf, P_out_off, loglik_buf, loglik_off);
}

bm_status bm_gpu_opt_kalman_smooth_encode(
    bm_gpu_opt *eng, void *command_buffer, const bm_opt_kalman_desc *desc,
    void *F_buf, size_t F_off, void *G_buf, size_t G_off, void *H_buf,
    size_t H_off, void *Q_buf, size_t Q_off, void *R_buf, size_t R_off,
    void *x0_buf, size_t x0_off, void *P0_buf, size_t P0_off, void *Y_buf,
    size_t Y_off, void *U_buf, size_t U_off, void *x_smooth_buf,
    size_t x_smooth_off, void *P_out_buf, size_t P_out_off, void *loglik_buf,
    size_t loglik_off)
{
    return kalman_encode_common(eng, command_buffer, desc, 1, F_buf, F_off,
                                G_buf, G_off, H_buf, H_off, Q_buf, Q_off, R_buf,
                                R_off, x0_buf, x0_off, P0_buf, P0_off, Y_buf,
                                Y_off, U_buf, U_off, x_smooth_buf, x_smooth_off,
                                P_out_buf, P_out_off, loglik_buf, loglik_off);
}

bm_status bm_gpu_opt_nnls_encode(bm_gpu_opt *eng, void *command_buffer,
                                 const bm_opt_nnls_desc *desc, void *A_buf,
                                 size_t A_off, void *B_buf, size_t B_off,
                                 void *X_buf, size_t X_off)
{
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_opt_nnls_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> bA = (__bridge id<MTLBuffer>)A_buf;
    id<MTLBuffer> bB = (__bridge id<MTLBuffer>)B_buf;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)X_buf;

    size_t a_b = (size_t)desc->m * desc->n * sizeof(float);
    size_t b_b = (size_t)desc->m * desc->k_rhs * sizeof(float);
    size_t x_b = (size_t)desc->n * desc->k_rhs * sizeof(float);
    if (!check_range(bA, A_off, a_b, 4u) || !check_range(bB, B_off, b_b, 4u) ||
        !check_range(bX, X_off, x_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(bX, X_off, x_b, bA, A_off, a_b) ||
        bufs_overlap(bX, X_off, x_b, bB, B_off, b_b)) {
        return BM_ERR_ARG;
    }

    opt_nnls_layout lay = make_nnls_layout(desc, desc->k_rhs);
    BmOptScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                   bytes:lay.total];
    if (sc == nil) return BM_ERR_METAL;

    st = encode_nnls_cols_cb(eng, cb, desc, 0u, desc->k_rhs, bA, A_off, bB,
                             B_off, bX, X_off, sc.privBuf, &lay);
    if (st != BM_OK) {
        [eng->encode_pool recycle:sc];
        return st;
    }
    uint64_t next_sig = sc.doneSig + 1u;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    [eng->encode_pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_opt_lbfgsb_encode(
    bm_gpu_opt *eng, void *command_buffer, const bm_opt_lbfgsb_desc *desc,
    void *X_buf, size_t X_off, void *y_buf, size_t y_off, void *lb_buf,
    size_t lb_off, void *ub_buf, size_t ub_off, void *x_init_buf,
    size_t x_init_off, void *x_out_buf, size_t x_out_off, void *summary_buf,
    size_t summary_off)
{
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_opt_lbfgsb_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)X_buf;
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y_buf;
    id<MTLBuffer> blb = (__bridge id<MTLBuffer>)lb_buf;
    id<MTLBuffer> bub = (__bridge id<MTLBuffer>)ub_buf;
    id<MTLBuffer> bxi = (__bridge id<MTLBuffer>)x_init_buf;
    id<MTLBuffer> bxo = (__bridge id<MTLBuffer>)x_out_buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary_buf;

    size_t d_b = (size_t)desc->dim * sizeof(float);
    if (!check_range(bxo, x_out_off, d_b, 4u)) return BM_ERR_ARG;
    if (desc->objective != BM_OPT_OBJ_ROSENBROCK) {
        size_t rows = (desc->objective == BM_OPT_OBJ_QUADRATIC)
                          ? desc->dim
                          : desc->n_samples;
        size_t x_b = rows * desc->dim * sizeof(float);
        size_t y_b = rows * sizeof(float);
        if (!check_range(bX, X_off, x_b, 4u) ||
            !check_range(by, y_off, y_b, 4u)) {
            return BM_ERR_ARG;
        }
    }
    if (blb != nil && !check_range(blb, lb_off, d_b, 4u)) return BM_ERR_ARG;
    if (bub != nil && !check_range(bub, ub_off, d_b, 4u)) return BM_ERR_ARG;
    if (bxi != nil && !check_range(bxi, x_init_off, d_b, 4u)) return BM_ERR_ARG;
    if (bsm != nil &&
        !check_range(bsm, summary_off,
                     BM_OPT_LBFGSB_SUMMARY_FLOATS * sizeof(float), 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_partial_overlap(bxo, x_out_off, d_b, bxi, x_init_off, d_b) ||
        bufs_overlap(bxo, x_out_off, d_b, blb, lb_off, d_b) ||
        bufs_overlap(bxo, x_out_off, d_b, bub, ub_off, d_b) ||
        bufs_overlap(bxo, x_out_off, d_b, bsm, summary_off,
                     BM_OPT_LBFGSB_SUMMARY_FLOATS * sizeof(float))) {
        return BM_ERR_ARG;
    }

    uint32_t max_it = desc->max_iters > 0u ? desc->max_iters : 100u;
    uint32_t pad_it = (desc->objective == BM_OPT_OBJ_ROSENBROCK) ? 64u : 12u;
    uint32_t enc_it = (max_it + pad_it) <= 160u ? (max_it + pad_it) : 160u;
    opt_lbfgsb_layout lay = make_lbfgsb_layout(desc, desc->n_samples);
    BmOptScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                   bytes:lay.total];
    if (sc == nil) return BM_ERR_METAL;

    st = encode_lbfgsb_chunk_cb(eng, cb, desc, 1, enc_it,
                                bsm != nil ? 1u : 0u, bX, X_off, by, y_off,
                                blb, lb_off, bub, ub_off, bxi, x_init_off, bxo,
                                x_out_off, bsm, summary_off, sc.privBuf, &lay);
    if (st != BM_OK) {
        [eng->encode_pool recycle:sc];
        return st;
    }
    uint64_t next_sig = sc.doneSig + 1u;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    [eng->encode_pool recycle:sc];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Blocking APIs (BM_OPT_GPU / BM_OPT_CPU / BM_OPT_HETERO / BM_OPT_AUTO)
// Strictly reject MTLStorageModePrivate on EVERY active slot for CPU & HETERO.
// ---------------------------------------------------------------------------

bm_status bm_gpu_opt_qp_admm(bm_gpu_opt *eng, const bm_opt_qp_desc *desc,
                             void *P_buf, void *q_buf, void *A_buf, void *l_buf,
                             void *u_buf, void *lb_buf, void *ub_buf,
                             void *x_buf, void *y_buf, bm_opt_qp_info *info_out,
                             double *gpu_ns_out)
{
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_opt_qp_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLBuffer> bP = (__bridge id<MTLBuffer>)P_buf;
    id<MTLBuffer> bq = (__bridge id<MTLBuffer>)q_buf;
    id<MTLBuffer> bA = (__bridge id<MTLBuffer>)A_buf;
    id<MTLBuffer> bl = (__bridge id<MTLBuffer>)l_buf;
    id<MTLBuffer> bu = (__bridge id<MTLBuffer>)u_buf;
    id<MTLBuffer> blb = (__bridge id<MTLBuffer>)lb_buf;
    id<MTLBuffer> bub = (__bridge id<MTLBuffer>)ub_buf;
    id<MTLBuffer> bx = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y_buf;

    size_t pa_cnt = desc->shared_pa ? 1u : (size_t)desc->batch;
    size_t p_b = pa_cnt * desc->n * desc->n * sizeof(float);
    size_t q_b = (size_t)desc->batch * desc->n * sizeof(float);
    size_t a_b = pa_cnt * desc->m * desc->n * sizeof(float);
    size_t m_b = (size_t)desc->batch * desc->m * sizeof(float);

    if (!check_range(bP, 0u, p_b, 4u) || !check_range(bq, 0u, q_b, 4u) ||
        !check_range(bx, 0u, q_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (desc->m > 0u) {
        if (!check_range(bA, 0u, a_b, 4u) || !check_range(bl, 0u, m_b, 4u) ||
            !check_range(bu, 0u, m_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (by != nil && !check_range(by, 0u, m_b, 4u)) return BM_ERR_ARG;
    }
    if (blb != nil && !check_range(blb, 0u, q_b, 4u)) return BM_ERR_ARG;
    if (bub != nil && !check_range(bub, 0u, q_b, 4u)) return BM_ERR_ARG;

    if (bufs_overlap(bx, 0u, q_b, bP, 0u, p_b) ||
        bufs_overlap(bx, 0u, q_b, bq, 0u, q_b) ||
        bufs_overlap(bx, 0u, q_b, bA, 0u, a_b) ||
        bufs_overlap(bx, 0u, q_b, bl, 0u, m_b) ||
        bufs_overlap(bx, 0u, q_b, bu, 0u, m_b) ||
        bufs_overlap(bx, 0u, q_b, blb, 0u, q_b) ||
        bufs_overlap(bx, 0u, q_b, bub, 0u, q_b) ||
        bufs_overlap(bx, 0u, q_b, by, 0u, m_b)) {
        return BM_ERR_ARG;
    }
    if (by != nil && desc->m > 0u &&
        (bufs_overlap(by, 0u, m_b, bP, 0u, p_b) ||
         bufs_overlap(by, 0u, m_b, bq, 0u, q_b) ||
         bufs_overlap(by, 0u, m_b, bA, 0u, a_b) ||
         bufs_overlap(by, 0u, m_b, bl, 0u, m_b) ||
         bufs_overlap(by, 0u, m_b, bu, 0u, m_b) ||
         bufs_overlap(by, 0u, m_b, blb, 0u, q_b) ||
         bufs_overlap(by, 0u, m_b, bub, 0u, q_b))) {
        return BM_ERR_ARG;
    }

    int any_priv = is_private_buf(bP) || is_private_buf(bq) ||
                   is_private_buf(bx) ||
                   (desc->m > 0u &&
                    (is_private_buf(bA) || is_private_buf(bl) ||
                     is_private_buf(bu) || (by != nil && is_private_buf(by)))) ||
                   (blb != nil && is_private_buf(blb)) ||
                   (bub != nil && is_private_buf(bub));

    if ((eng->mode == BM_OPT_CPU || eng->mode == BM_OPT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    bm_opt_mode eff = eng->mode;
    if (eff == BM_OPT_AUTO) {
        if (any_priv) {
            eff = BM_OPT_GPU;
        } else if (desc->batch >= 512u && desc->n >= 32u && desc->n <= 128u) {
            eff = BM_OPT_HETERO;
        } else if (desc->batch >= 32u || (desc->batch == 1u && desc->n <= 128u)) {
            eff = BM_OPT_GPU;
        } else {
            eff = BM_OPT_CPU;
        }
    }

    if (eff == BM_OPT_CPU) {
        if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
        return bm_cpu_opt_qp_admm(
            desc, (const float *)bP.contents, (const float *)bq.contents,
            desc->m > 0u ? (const float *)bA.contents : NULL,
            desc->m > 0u ? (const float *)bl.contents : NULL,
            desc->m > 0u ? (const float *)bu.contents : NULL,
            blb != nil ? (const float *)blb.contents : NULL,
            bub != nil ? (const float *)bub.contents : NULL,
            (float *)bx.contents,
            (by != nil && desc->m > 0u) ? (float *)by.contents : NULL, info_out,
            0u);
    }

    pthread_mutex_lock(&eng->lock);
    uint64_t key = ((uint64_t)desc->batch << 32) ^ ((uint64_t)desc->n << 16) ^
                   (uint64_t)desc->m ^ ((uint64_t)desc->shared_pa << 60);

    uint32_t gpu_n = desc->batch;
    if (eff == BM_OPT_HETERO) {
        uint32_t sx = cacheline_step_u32((size_t)desc->n * sizeof(float));
        uint32_t sy = (by != nil && desc->m > 0u)
                          ? cacheline_step_u32((size_t)desc->m * sizeof(float))
                          : 1u;
        uint32_t step = sx > sy ? sx : sy;
        uint32_t g = choose_split_aligned(eng, 0, key, desc->batch, step);
        if (g > 0u && g < desc->batch) {
            gpu_n = g;
        } else {
            eff = BM_OPT_GPU;
            gpu_n = desc->batch;
        }
    }

    opt_qp_layout lay = make_qp_layout(desc, gpu_n);
    st = ensure_exec_scratch_locked(eng, lay.total);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_qp_range_cb(eng, cb, desc, 0u, gpu_n, bP, 0u, bq, 0u, bA, 0u,
                            bl, 0u, bu, 0u, blb, 0u, bub, 0u, bx, 0u, by, 0u,
                            eng->exec_scratch.privBuf, &lay);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (eff == BM_OPT_HETERO) {
        int cal_wait = want_hetero_cal_wait(eng, 0, key, gpu_ns_out);
        uint64_t sig = 0u;
        if (!cal_wait) {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
        }
        uint64_t t_commit = bm_cpu_now_ns();
        [cb commit];

        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_opt_qp_info cpu_info = {0};
        bm_status cst = bm_cpu_opt_qp_admm_range(
            desc, (const float *)bP.contents, (const float *)bq.contents,
            desc->m > 0u ? (const float *)bA.contents : NULL,
            desc->m > 0u ? (const float *)bl.contents : NULL,
            desc->m > 0u ? (const float *)bu.contents : NULL,
            blb != nil ? (const float *)blb.contents : NULL,
            bub != nil ? (const float *)bub.contents : NULL,
            (float *)bx.contents,
            (by != nil && desc->m > 0u) ? (float *)by.contents : NULL,
            info_out != NULL ? &cpu_info : NULL, gpu_n, desc->batch, 0u);
        uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gst = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            gst = cb.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                               : BM_ERR_GPU;
        } else {
            gst = wait_event_spin(eng, cb, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 0, key, desc->batch, gpu_n,
                                 desc->batch - gpu_n, cal_wait, cb, t_commit,
                                 t_cpu0, t_cpu1, t_wake, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        if (cst != BM_OK) return cst;
        if (gst != BM_OK) return gst;
        if (info_out != NULL) {
            *info_out = cpu_info;
            info_out->converged_count += gpu_n;
        }
        return BM_OK;
    }

    st = commit_and_wait_locked(eng, cb, gpu_ns_out);
    pthread_mutex_unlock(&eng->lock);
    if (st == BM_OK && info_out != NULL) {
        info_out->max_iters_used = desc->max_iters > 0u ? desc->max_iters : 250u;
        info_out->converged_count = desc->batch;
        info_out->max_primal_res = 0.0;
        info_out->max_dual_res = 0.0;
    }
    return st;
}

static bm_status kalman_run_gpu_common(
    bm_gpu_opt *eng, const bm_opt_kalman_desc *desc, int do_smooth, void *F_buf,
    void *G_buf, void *H_buf, void *Q_buf, void *R_buf, void *x0_buf,
    void *P0_buf, void *Y_buf, void *U_buf, void *x_out_buf, void *P_out_buf,
    void *ll_buf, double *gpu_ns_out)
{
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_opt_kalman_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLBuffer> bF = (__bridge id<MTLBuffer>)F_buf;
    id<MTLBuffer> bG = (__bridge id<MTLBuffer>)G_buf;
    id<MTLBuffer> bH = (__bridge id<MTLBuffer>)H_buf;
    id<MTLBuffer> bQ = (__bridge id<MTLBuffer>)Q_buf;
    id<MTLBuffer> bR = (__bridge id<MTLBuffer>)R_buf;
    id<MTLBuffer> bx0 = (__bridge id<MTLBuffer>)x0_buf;
    id<MTLBuffer> bP0 = (__bridge id<MTLBuffer>)P0_buf;
    id<MTLBuffer> bY = (__bridge id<MTLBuffer>)Y_buf;
    id<MTLBuffer> bU = (__bridge id<MTLBuffer>)U_buf;
    id<MTLBuffer> bxo = (__bridge id<MTLBuffer>)x_out_buf;
    id<MTLBuffer> bPo = (__bridge id<MTLBuffer>)P_out_buf;
    id<MTLBuffer> bll = (__bridge id<MTLBuffer>)ll_buf;

    size_t mc = desc->shared_model ? 1u : (size_t)desc->batch;
    size_t n = desc->state_dim, m = desc->meas_dim, p = desc->ctrl_dim;
    size_t T = desc->steps, B = desc->batch;
    size_t f_b = mc * n * n * sizeof(float);
    size_t g_b = mc * n * p * sizeof(float);
    size_t h_b = mc * m * n * sizeof(float);
    size_t r_b = mc * m * m * sizeof(float);
    size_t x0_b = B * n * sizeof(float);
    size_t P0_b = B * n * n * sizeof(float);
    size_t y_b = B * T * m * sizeof(float);
    size_t u_b = B * T * p * sizeof(float);
    size_t xo_b = B * T * n * sizeof(float);
    size_t Po_b = B * (desc->store_all_P ? T : 1u) * n * n * sizeof(float);
    size_t ll_b = B * sizeof(float);

    if (!check_range(bF, 0u, f_b, 4u) || !check_range(bH, 0u, h_b, 4u) ||
        !check_range(bQ, 0u, f_b, 4u) || !check_range(bR, 0u, r_b, 4u) ||
        !check_range(bx0, 0u, x0_b, 4u) || !check_range(bP0, 0u, P0_b, 4u) ||
        !check_range(bY, 0u, y_b, 4u) || !check_range(bxo, 0u, xo_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (p > 0u &&
        (!check_range(bG, 0u, g_b, 4u) || !check_range(bU, 0u, u_b, 4u))) {
        return BM_ERR_ARG;
    }
    if (bPo != nil && !check_range(bPo, 0u, Po_b, 4u)) return BM_ERR_ARG;
    if (bll != nil && !check_range(bll, 0u, ll_b, 4u)) return BM_ERR_ARG;

    if (bufs_overlap(bxo, 0u, xo_b, bPo, 0u, Po_b) ||
        bufs_overlap(bxo, 0u, xo_b, bll, 0u, ll_b) ||
        bufs_overlap(bPo, 0u, Po_b, bll, 0u, ll_b)) {
        return BM_ERR_ARG;
    }

    int any_priv = is_private_buf(bF) || is_private_buf(bH) ||
                   is_private_buf(bQ) || is_private_buf(bR) ||
                   is_private_buf(bx0) || is_private_buf(bP0) ||
                   is_private_buf(bY) || is_private_buf(bxo) ||
                   (p > 0u && (is_private_buf(bG) || is_private_buf(bU))) ||
                   (bPo != nil && is_private_buf(bPo)) ||
                   (bll != nil && is_private_buf(bll));

    if ((eng->mode == BM_OPT_CPU || eng->mode == BM_OPT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    bm_opt_mode eff = eng->mode;
    if (eff == BM_OPT_AUTO) {
        if (any_priv) {
            eff = BM_OPT_GPU;
        } else if (B >= 512u && T >= 32u) {
            eff = BM_OPT_HETERO;
        } else if (B >= 32u) {
            eff = BM_OPT_GPU;
        } else {
            eff = BM_OPT_CPU;
        }
    }

    if (eff == BM_OPT_CPU) {
        if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
        if (do_smooth) {
            return bm_cpu_opt_kalman_smooth(
                desc, (const float *)bF.contents,
                p > 0u ? (const float *)bG.contents : NULL,
                (const float *)bH.contents, (const float *)bQ.contents,
                (const float *)bR.contents, (const float *)bx0.contents,
                (const float *)bP0.contents, (const float *)bY.contents,
                p > 0u ? (const float *)bU.contents : NULL,
                (float *)bxo.contents,
                bPo != nil ? (float *)bPo.contents : NULL,
                bll != nil ? (float *)bll.contents : NULL, 0u);
        }
        return bm_cpu_opt_kalman_filter(
            desc, (const float *)bF.contents,
            p > 0u ? (const float *)bG.contents : NULL,
            (const float *)bH.contents, (const float *)bQ.contents,
            (const float *)bR.contents, (const float *)bx0.contents,
            (const float *)bP0.contents, (const float *)bY.contents,
            p > 0u ? (const float *)bU.contents : NULL, (float *)bxo.contents,
            bPo != nil ? (float *)bPo.contents : NULL,
            bll != nil ? (float *)bll.contents : NULL, 0u);
    }

    int track_kind = do_smooth ? 2 : 1;
    uint64_t key = ((uint64_t)B << 32) ^ ((uint64_t)T << 16) ^
                   ((uint64_t)n << 8) ^ (uint64_t)m ^ ((uint64_t)p << 52) ^
                   ((uint64_t)desc->joseph_form << 60);

    pthread_mutex_lock(&eng->lock);
    uint32_t gpu_n = (uint32_t)B;
    if (eff == BM_OPT_HETERO) {
        uint32_t sx = cacheline_step_u32(T * n * sizeof(float));
        uint32_t sp =
            bPo != nil
                ? cacheline_step_u32((desc->store_all_P ? T : 1u) * n * n *
                                     sizeof(float))
                : 1u;
        uint32_t sll = bll != nil ? cacheline_step_u32(sizeof(float)) : 1u;
        uint32_t step = sx;
        if (sp > step) step = sp;
        if (sll > step) step = sll;
        uint32_t g = choose_split_aligned(eng, track_kind, key, (uint32_t)B, step);
        if (g > 0u && g < (uint32_t)B) {
            gpu_n = g;
        } else {
            eff = BM_OPT_GPU;
            gpu_n = (uint32_t)B;
        }
    }

    int need_gen = do_smooth || p > 0u || n > 32u || m > 16u;
    opt_kalman_layout lay = make_kalman_layout(desc, gpu_n, do_smooth, need_gen);
    st = ensure_exec_scratch_locked(eng, lay.total);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_kalman_range_cb(eng, cb, desc, do_smooth, 0u, gpu_n, bF, 0u, bG,
                                0u, bH, 0u, bQ, 0u, bR, 0u, bx0, 0u, bP0, 0u,
                                bY, 0u, bU, 0u, bxo, 0u, bPo, 0u, bll, 0u,
                                eng->exec_scratch.privBuf, &lay);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (eff == BM_OPT_HETERO) {
        int cal_wait = want_hetero_cal_wait(eng, track_kind, key, gpu_ns_out);
        uint64_t sig = 0u;
        if (!cal_wait) {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
        }
        uint64_t t_commit = bm_cpu_now_ns();
        [cb commit];

        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cst =
            do_smooth
                ? bm_cpu_opt_kalman_smooth_range(
                      desc, (const float *)bF.contents,
                      p > 0u ? (const float *)bG.contents : NULL,
                      (const float *)bH.contents, (const float *)bQ.contents,
                      (const float *)bR.contents, (const float *)bx0.contents,
                      (const float *)bP0.contents, (const float *)bY.contents,
                      p > 0u ? (const float *)bU.contents : NULL,
                      (float *)bxo.contents,
                      bPo != nil ? (float *)bPo.contents : NULL,
                      bll != nil ? (float *)bll.contents : NULL, gpu_n,
                      (uint32_t)B, 0u)
                : bm_cpu_opt_kalman_filter_range(
                      desc, (const float *)bF.contents,
                      p > 0u ? (const float *)bG.contents : NULL,
                      (const float *)bH.contents, (const float *)bQ.contents,
                      (const float *)bR.contents, (const float *)bx0.contents,
                      (const float *)bP0.contents, (const float *)bY.contents,
                      p > 0u ? (const float *)bU.contents : NULL,
                      (float *)bxo.contents,
                      bPo != nil ? (float *)bPo.contents : NULL,
                      bll != nil ? (float *)bll.contents : NULL, gpu_n,
                      (uint32_t)B, 0u);
        uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gst = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            gst = cb.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                               : BM_ERR_GPU;
        } else {
            gst = wait_event_spin(eng, cb, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, track_kind, key, (uint32_t)B, gpu_n,
                                 (uint32_t)B - gpu_n, cal_wait, cb, t_commit,
                                 t_cpu0, t_cpu1, t_wake, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return cst != BM_OK ? cst : gst;
    }

    st = commit_and_wait_locked(eng, cb, gpu_ns_out);
    pthread_mutex_unlock(&eng->lock);
    return st;
}

bm_status bm_gpu_opt_kalman_filter(bm_gpu_opt *eng,
                                   const bm_opt_kalman_desc *desc, void *F_buf,
                                   void *G_buf, void *H_buf, void *Q_buf,
                                   void *R_buf, void *x0_buf, void *P0_buf,
                                   void *Y_buf, void *U_buf, void *x_filt_buf,
                                   void *P_out_buf, void *loglik_buf,
                                   double *gpu_ns_out)
{
    return kalman_run_gpu_common(eng, desc, 0, F_buf, G_buf, H_buf, Q_buf,
                                 R_buf, x0_buf, P0_buf, Y_buf, U_buf,
                                 x_filt_buf, P_out_buf, loglik_buf, gpu_ns_out);
}

bm_status bm_gpu_opt_kalman_smooth(bm_gpu_opt *eng,
                                   const bm_opt_kalman_desc *desc, void *F_buf,
                                   void *G_buf, void *H_buf, void *Q_buf,
                                   void *R_buf, void *x0_buf, void *P0_buf,
                                   void *Y_buf, void *U_buf, void *x_smooth_buf,
                                   void *P_out_buf, void *loglik_buf,
                                   double *gpu_ns_out)
{
    return kalman_run_gpu_common(eng, desc, 1, F_buf, G_buf, H_buf, Q_buf,
                                 R_buf, x0_buf, P0_buf, Y_buf, U_buf,
                                 x_smooth_buf, P_out_buf, loglik_buf,
                                 gpu_ns_out);
}

bm_status bm_gpu_opt_nnls(bm_gpu_opt *eng, const bm_opt_nnls_desc *desc,
                          void *A_buf, void *B_buf, void *X_buf,
                          bm_opt_nnls_info *info_out, double *gpu_ns_out)
{
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_opt_nnls_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLBuffer> bA = (__bridge id<MTLBuffer>)A_buf;
    id<MTLBuffer> bB = (__bridge id<MTLBuffer>)B_buf;
    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)X_buf;

    size_t a_b = (size_t)desc->m * desc->n * sizeof(float);
    size_t b_b = (size_t)desc->m * desc->k_rhs * sizeof(float);
    size_t x_b = (size_t)desc->n * desc->k_rhs * sizeof(float);
    if (!check_range(bA, 0u, a_b, 4u) || !check_range(bB, 0u, b_b, 4u) ||
        !check_range(bX, 0u, x_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(bX, 0u, x_b, bA, 0u, a_b) ||
        bufs_overlap(bX, 0u, x_b, bB, 0u, b_b)) {
        return BM_ERR_ARG;
    }

    int any_priv = is_private_buf(bA) || is_private_buf(bB) || is_private_buf(bX);
    if ((eng->mode == BM_OPT_CPU || eng->mode == BM_OPT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    bm_opt_mode eff = eng->mode;
    if (eff == BM_OPT_AUTO) {
        eff = any_priv ? BM_OPT_GPU : BM_OPT_CPU;
    }
    if (eff == BM_OPT_CPU) {
        if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
        return bm_cpu_opt_nnls(desc, (const float *)bA.contents,
                               (const float *)bB.contents, (float *)bX.contents,
                               info_out, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    uint64_t key = ((uint64_t)desc->m << 32) ^ ((uint64_t)desc->n << 16) ^
                   (uint64_t)desc->k_rhs;

    uint32_t gpu_cols = desc->k_rhs;
    if (eff == BM_OPT_HETERO && desc->k_rhs >= 2u) {
        // CPU writes strictly to a disjoint host buffer during GPU execution
        // and merges into bX only AFTER GPU completes => 100% race-free!
        uint32_t g = choose_split_aligned(eng, 3, key, desc->k_rhs, 1u);
        if (g > 0u && g < desc->k_rhs) {
            gpu_cols = g;
        } else {
            eff = BM_OPT_GPU;
            gpu_cols = desc->k_rhs;
        }
    } else if (eff == BM_OPT_HETERO) {
        eff = BM_OPT_GPU;
    }

    opt_nnls_layout lay = make_nnls_layout(desc, gpu_cols);
    st = ensure_exec_scratch_locked(eng, lay.total);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_nnls_cols_cb(eng, cb, desc, 0u, gpu_cols, bA, 0u, bB, 0u, bX,
                             0u, eng->exec_scratch.privBuf, &lay);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (eff == BM_OPT_HETERO) {
        uint32_t cpu_cols = desc->k_rhs - gpu_cols;
        float *cpu_tmp =
            (float *)malloc((size_t)desc->n * cpu_cols * sizeof(float));
        if (cpu_tmp == NULL) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_MEMORY;
        }
        int cal_wait = want_hetero_cal_wait(eng, 3, key, gpu_ns_out);
        uint64_t sig = 0u;
        if (!cal_wait) {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
        }
        uint64_t t_commit = bm_cpu_now_ns();
        [cb commit];

        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_opt_nnls_info cpu_info = {0};
        bm_status cst = bm_cpu_opt_nnls_f32_cols(
            desc, (const float *)bA.contents, (const float *)bB.contents,
            cpu_tmp, cpu_cols, gpu_cols, desc->k_rhs,
            info_out != NULL ? &cpu_info : NULL, 0u);
        uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gst = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            gst = cb.status == MTLCommandBufferStatusCompleted ? BM_OK
                                                               : BM_ERR_GPU;
        } else {
            gst = wait_event_spin(eng, cb, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            // Merge CPU's disjoint columns into bX strictly after GPU completion.
            float *xdst = (float *)bX.contents;
            for (size_t i = 0u; i < desc->n; i++) {
                memcpy(xdst + i * desc->k_rhs + gpu_cols,
                       cpu_tmp + i * cpu_cols, cpu_cols * sizeof(float));
            }
            record_hetero_timing(eng, 3, key, desc->k_rhs, gpu_cols, cpu_cols,
                                 cal_wait, cb, t_commit, t_cpu0, t_cpu1, t_wake,
                                 gpu_ns_out);
        }
        free(cpu_tmp);
        pthread_mutex_unlock(&eng->lock);
        if (cst != BM_OK) return cst;
        if (gst != BM_OK) return gst;
        if (info_out != NULL) {
            *info_out = cpu_info;
            info_out->converged_rhs += gpu_cols;
        }
        return BM_OK;
    }

    st = commit_and_wait_locked(eng, cb, gpu_ns_out);
    pthread_mutex_unlock(&eng->lock);
    if (st == BM_OK && info_out != NULL) {
        info_out->max_iters_used = desc->max_iters > 0u ? desc->max_iters : 600u;
        info_out->converged_rhs = desc->k_rhs;
        info_out->max_kkt_res = 0.0;
    }
    return st;
}

// Host-driven whole-machine BM_OPT_HETERO L-BFGS-B for large-N data
// objectives: GPU evaluates rows [0, g) while 10-core CPU evaluates [g, N)
// concurrently into disjoint buffers, then reduces exact double-precision
// objective+gradient and advances active-set L-BFGS-B.
static bm_status lbfgsb_run_hetero_locked(
    bm_gpu_opt *eng, const bm_opt_lbfgsb_desc *desc, id<MTLBuffer> bX,
    id<MTLBuffer> by, id<MTLBuffer> blb, id<MTLBuffer> bub, id<MTLBuffer> bxi,
    id<MTLBuffer> bxo, bm_opt_lbfgsb_info *info_out, double *gpu_ns_out)
{
    const uint32_t N = desc->n_samples;
    const uint32_t D = desc->dim;
    const uint32_t m_hist = desc->history > 0u ? desc->history : 10u;
    const uint32_t max_iters = desc->max_iters > 0u ? desc->max_iters : 100u;
    const double gtol = desc->gtol > 0.0 ? desc->gtol : 1e-5;
    const double ftol = desc->ftol;
    const double l2 = desc->l2_reg;

    uint64_t key = ((uint64_t)desc->objective << 56) ^ ((uint64_t)N << 20) ^
                   (uint64_t)D;
    uint32_t step = cacheline_step_u32((size_t)D * sizeof(float));
    uint32_t gpu_n = choose_split_aligned(eng, 4, key, N, step);
    if (gpu_n == 0u || gpu_n >= N) {
        return BM_ERR_UNSUPPORTED; // Caller falls back to pure GPU
    }

    opt_lbfgsb_layout lay = make_lbfgsb_layout(desc, gpu_n);
    size_t sh_x_off = 0u;
    size_t sh_st_off = align256((size_t)D * sizeof(float));
    size_t sh_fg_off = sh_st_off + 256u;
    size_t sh_total =
        sh_fg_off + align256((size_t)lay.num_tgs * ((size_t)D + 1u) * sizeof(float));
    bm_status st = ensure_shared_buf_locked(eng, sh_total);
    if (st != BM_OK) return st;

    // Zero LbfgsState in shared_buf so done==0, ls_done==0.
    memset((uint8_t *)eng->shared_buf.contents + sh_st_off, 0, 256u);

    double *x = (double *)calloc(D, sizeof(double));
    double *xt = (double *)calloc(D, sizeof(double));
    double *g = (double *)calloc(D, sizeof(double));
    double *gt = (double *)calloc(D, sizeof(double));
    double *g_cpu = (double *)calloc(D, sizeof(double));
    double *dir = (double *)calloc(D, sizeof(double));
    double *q_tmp = (double *)calloc(D, sizeof(double));
    double *lb_d = (double *)calloc(D, sizeof(double));
    double *ub_d = (double *)calloc(D, sizeof(double));
    double *S = (double *)calloc((size_t)m_hist * D, sizeof(double));
    double *Y = (double *)calloc((size_t)m_hist * D, sizeof(double));
    uint8_t *active = (uint8_t *)calloc(D, sizeof(uint8_t));
    if (!x || !xt || !g || !gt || !g_cpu || !dir || !q_tmp || !lb_d || !ub_d ||
        !S || !Y || !active) {
        free(x); free(xt); free(g); free(gt); free(g_cpu); free(dir);
        free(q_tmp); free(lb_d); free(ub_d); free(S); free(Y); free(active);
        return BM_ERR_MEMORY;
    }

    const float *lb_p = blb != nil ? (const float *)blb.contents : NULL;
    const float *ub_p = bub != nil ? (const float *)bub.contents : NULL;
    const float *xi_p = bxi != nil ? (const float *)bxi.contents : NULL;
    for (uint32_t j = 0u; j < D; j++) {
        double lo = lb_p != NULL ? (double)lb_p[j] : -INFINITY;
        double hi = ub_p != NULL ? (double)ub_p[j] : INFINITY;
        if (isnan(lo) || isnan(hi) || lo > hi) {
            free(x); free(xt); free(g); free(gt); free(g_cpu); free(dir);
            free(q_tmp); free(lb_d); free(ub_d); free(S); free(Y); free(active);
            return BM_ERR_ARG;
        }
        lb_d[j] = lo;
        ub_d[j] = hi;
        double x0 = xi_p != NULL ? (double)xi_p[j] : 0.0;
        if (x0 < lo) x0 = lo;
        if (x0 > hi) x0 = hi;
        x[j] = x0;
    }

    double gpu_ns_acc = 0.0;
    uint32_t evals = 0u, iters = 0u, converged = 0u;
    uint32_t hist_cnt = 0u, hist_head = 0u;
    const float *X_host = (const float *)bX.contents;
    const float *y_host = (const float *)by.contents;
    float *sh_x = (float *)((uint8_t *)eng->shared_buf.contents + sh_x_off);
    const float *sh_fg =
        (const float *)((uint8_t *)eng->shared_buf.contents + sh_fg_off);

    // Helper block via macro for concurrent GPU[0, gpu_n) + CPU[gpu_n, N) eval.
#define EVAL_HETERO(x_vec, f_dst, g_dst)                                       \
    do {                                                                       \
        for (uint32_t jj = 0u; jj < D; jj++) sh_x[jj] = (float)(x_vec)[jj];    \
        gpu_lbfgsb_params lp = {0};                                            \
        lp.objective = (uint32_t)desc->objective;                              \
        lp.n_samples = N;                                                      \
        lp.i_start = 0u;                                                       \
        lp.i_end = gpu_n;                                                      \
        lp.dim = D;                                                            \
        lp.num_tgs = lay.num_tgs;                                              \
        lp.delta = desc->delta > 0.0 ? (float)desc->delta : 1.0f;              \
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];                  \
        if (cb == nil) { st = BM_ERR_METAL; goto hetero_done; }                \
        id<MTLComputePipelineState> pso =                                      \
            (D <= 256u && (D & 3u) == 0u) ? lazy_cache_get(eng)->lbfgsb_og_d256         \
                                          : lazy_cache_get(eng)->lbfgsb_og_gen;         \
        if (!pso_supports_tg(pso, 128u)) {                                     \
            st = BM_ERR_UNSUPPORTED;                                           \
            goto hetero_done;                                                  \
        }                                                                      \
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];         \
        if (enc == nil) { st = BM_ERR_METAL; goto hetero_done; }               \
        [enc setComputePipelineState:pso];                                     \
        [enc setBytes:&lp length:sizeof lp atIndex:0];                         \
        [enc setBuffer:bX offset:0u atIndex:1];                                \
        [enc setBuffer:by offset:0u atIndex:2];                                \
        [enc setBuffer:eng->shared_buf offset:sh_x_off atIndex:3];             \
        [enc setBuffer:eng->shared_buf offset:sh_st_off atIndex:4];            \
        [enc setBuffer:eng->shared_buf offset:sh_fg_off atIndex:5];            \
        [enc dispatchThreadgroups:MTLSizeMake(lay.num_tgs, 1, 1)                \
            threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];                    \
        [enc endEncoding];                                                     \
        int cal_w = want_hetero_cal_wait(eng, 4, key, gpu_ns_out);             \
        uint64_t sig = 0u;                                                     \
        if (!cal_w) {                                                          \
            sig = ++eng->signal;                                               \
            [cb encodeSignalEvent:eng->event value:sig];                       \
        }                                                                      \
        uint64_t t_cm = bm_cpu_now_ns();                                       \
        [cb commit];                                                           \
        uint64_t t_c0 = bm_cpu_now_ns();                                       \
        double f_cpu = 0.0;                                                    \
        bm_status cst = bm_cpu_opt_lbfgsb_objgrad_range_f32(                   \
            desc, X_host, y_host, sh_x, gpu_n, N, &f_cpu, g_cpu, 0u);          \
        uint64_t t_c1 = bm_cpu_now_ns();                                       \
        bm_status gst = BM_OK;                                                 \
        if (cal_w) {                                                           \
            [cb waitUntilCompleted];                                           \
            gst = cb.status == MTLCommandBufferStatusCompleted ? BM_OK         \
                                                               : BM_ERR_GPU;   \
        } else {                                                               \
            gst = wait_event_spin(eng, cb, sig);                               \
        }                                                                      \
        uint64_t t_wk = bm_cpu_now_ns();                                       \
        if (cst != BM_OK) { st = cst; goto hetero_done; }                      \
        if (gst != BM_OK) { st = gst; goto hetero_done; }                      \
        double one_gns = 0.0;                                                  \
        record_hetero_timing(eng, 4, key, N, gpu_n, N - gpu_n, cal_w, cb,      \
                             t_cm, t_c0, t_c1, t_wk,                           \
                             gpu_ns_out != NULL ? &one_gns : NULL);            \
        gpu_ns_acc += one_gns;                                                 \
        double f_tot = f_cpu;                                                  \
        for (uint32_t jj = 0u; jj < D; jj++) (g_dst)[jj] = g_cpu[jj];          \
        for (uint32_t tg_i = 0u; tg_i < lay.num_tgs; tg_i++) {                 \
            const float *row = sh_fg + (size_t)tg_i * ((size_t)D + 1u);        \
            for (uint32_t jj = 0u; jj < D; jj++) (g_dst)[jj] += (double)row[jj]; \
            f_tot += (double)row[D];                                           \
        }                                                                      \
        double inv_n = 1.0 / (double)N;                                        \
        double l2s = 0.0;                                                      \
        for (uint32_t jj = 0u; jj < D; jj++) {                                 \
            double xj = (x_vec)[jj];                                           \
            l2s += xj * xj;                                                    \
            (g_dst)[jj] = (g_dst)[jj] * inv_n + l2 * xj;                       \
        }                                                                      \
        (f_dst) = f_tot * inv_n + 0.5 * l2 * l2s;                              \
        evals++;                                                               \
    } while (0)

    double f = 0.0;
    EVAL_HETERO(x, f, g);
    double pg = 0.0;
    for (uint32_t j = 0u; j < D; j++) {
        double c = x[j] - g[j];
        if (c < lb_d[j]) c = lb_d[j];
        if (c > ub_d[j]) c = ub_d[j];
        double v = fabs(x[j] - c);
        if (v > pg) pg = v;
    }
    if (pg <= gtol) converged = 1u;

    for (uint32_t it = 0u; it < max_iters && !converged; it++) {
        iters = it + 1u;
        // Active-set two-loop direction on host in double
        const double beps = 1e-12;
        for (uint32_t j = 0u; j < D; j++) {
            int act = (isfinite(lb_d[j]) && x[j] <= lb_d[j] + beps && g[j] > 0.0) ||
                      (isfinite(ub_d[j]) && x[j] >= ub_d[j] - beps && g[j] < 0.0);
            active[j] = (uint8_t)act;
            q_tmp[j] = act ? 0.0 : g[j];
        }
        double ah[BM_OPT_LBFGSB_MAX_HISTORY], rh[BM_OPT_LBFGSB_MAX_HISTORY];
        uint8_t vh[BM_OPT_LBFGSB_MAX_HISTORY];
        double gamma = 1.0;
        int got_g = 0;
        for (uint32_t k = 0u; k < hist_cnt; k++) {
            uint32_t sl = (hist_head + m_hist - 1u - k) % m_hist;
            const double *sk = S + (size_t)sl * D;
            const double *yk = Y + (size_t)sl * D;
            double sy = 0.0, yy = 0.0, ss = 0.0, sq = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                if (active[j]) continue;
                sy += sk[j] * yk[j]; yy += yk[j] * yk[j];
                ss += sk[j] * sk[j]; sq += sk[j] * q_tmp[j];
            }
            if (sy > 1e-12 * sqrt(ss * yy) && sy > 1e-24 && yy > 1e-24) {
                vh[k] = 1u; rh[k] = 1.0 / sy; ah[k] = rh[k] * sq;
                if (!got_g) { gamma = sy / yy; got_g = 1; }
                for (uint32_t j = 0u; j < D; j++) {
                    if (!active[j]) q_tmp[j] -= ah[k] * yk[j];
                }
            } else {
                vh[k] = 0u; rh[k] = 0.0; ah[k] = 0.0;
            }
        }
        if (!got_g) {
            double gn = 0.0;
            for (uint32_t j = 0u; j < D; j++) if (!active[j]) gn += g[j] * g[j];
            gn = sqrt(gn);
            gamma = gn > 1.0 ? 1.0 / gn : 1.0;
        }
        for (uint32_t j = 0u; j < D; j++) dir[j] = active[j] ? 0.0 : gamma * q_tmp[j];
        for (uint32_t rk = hist_cnt; rk > 0u; rk--) {
            uint32_t k = rk - 1u;
            if (!vh[k]) continue;
            uint32_t sl = (hist_head + m_hist - 1u - k) % m_hist;
            const double *sk = S + (size_t)sl * D;
            const double *yk = Y + (size_t)sl * D;
            double yr = 0.0;
            for (uint32_t j = 0u; j < D; j++) if (!active[j]) yr += yk[j] * dir[j];
            double diff = ah[k] - rh[k] * yr;
            for (uint32_t j = 0u; j < D; j++) if (!active[j]) dir[j] += diff * sk[j];
        }
        double dg = 0.0, g2 = 0.0, d2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            if (active[j]) { dir[j] = 0.0; continue; }
            double dj = -dir[j];
            if ((isfinite(lb_d[j]) && x[j] <= lb_d[j] + beps && dj < 0.0) ||
                (isfinite(ub_d[j]) && x[j] >= ub_d[j] - beps && dj > 0.0)) {
                dj = -gamma * g[j];
            }
            dir[j] = dj; dg += dj * g[j]; g2 += g[j] * g[j]; d2 += dj * dj;
        }
        if (!(dg < -1e-14 * sqrt(g2 * d2))) {
            double sc = sqrt(g2) > 1.0 ? 1.0 / sqrt(g2) : 1.0;
            for (uint32_t j = 0u; j < D; j++) dir[j] = active[j] ? 0.0 : -sc * g[j];
        }

        double alpha_ls = 1.0, ft = f;
        int accepted = 0;
        for (int ls = 0; ls < 16; ls++) {
            double gd_p = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                double v = x[j] + alpha_ls * dir[j];
                if (v < lb_d[j]) v = lb_d[j];
                if (v > ub_d[j]) v = ub_d[j];
                xt[j] = v;
                gd_p += g[j] * (v - x[j]);
            }
            EVAL_HETERO(xt, ft, gt);
            if (isfinite(ft) && ft <= f + 1e-4 * gd_p) {
                accepted = 1;
                break;
            }
            alpha_ls *= 0.5;
        }
        if (!accepted) break;

        double sy = 0.0, ss = 0.0, yy = 0.0;
        double *sslot = S + (size_t)hist_head * D;
        double *yslot = Y + (size_t)hist_head * D;
        pg = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double sj = xt[j] - x[j], yj = gt[j] - g[j];
            sslot[j] = sj; yslot[j] = yj;
            sy += sj * yj; ss += sj * sj; yy += yj * yj;
            x[j] = xt[j]; g[j] = gt[j];
            double c = x[j] - g[j];
            if (c < lb_d[j]) c = lb_d[j];
            if (c > ub_d[j]) c = ub_d[j];
            double v = fabs(x[j] - c);
            if (v > pg) pg = v;
        }
        if (sy > 1e-12 * sqrt(ss * yy) && sy > 1e-24) {
            hist_head = (hist_head + 1u) % m_hist;
            if (hist_cnt < m_hist) hist_cnt++;
        }
        double f_old = f;
        f = ft;
        if (pg <= gtol ||
            (ftol > 0.0 &&
             fabs(f_old - f) <= ftol * fmax(1.0, fmax(fabs(f_old), fabs(f))))) {
            converged = 1u;
            break;
        }
    }
#undef EVAL_HETERO

    float *xo_p = (float *)bxo.contents;
    for (uint32_t j = 0u; j < D; j++) xo_p[j] = (float)x[j];
    if (gpu_ns_out != NULL) *gpu_ns_out = gpu_ns_acc;
    if (info_out != NULL) {
        info_out->iters_used = iters;
        info_out->evals_used = evals;
        info_out->converged = converged;
        info_out->final_obj = f;
        info_out->proj_grad_inf = pg;
    }
    st = BM_OK;
hetero_done:
    free(x); free(xt); free(g); free(gt); free(g_cpu); free(dir);
    free(q_tmp); free(lb_d); free(ub_d); free(S); free(Y); free(active);
    return st;
}

bm_status bm_gpu_opt_lbfgsb(bm_gpu_opt *eng, const bm_opt_lbfgsb_desc *desc,
                            void *X_buf, void *y_buf, void *lb_buf,
                            void *ub_buf, void *x_init_buf, void *x_out_buf,
                            bm_opt_lbfgsb_info *info_out, double *gpu_ns_out)
{
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_opt_lbfgsb_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)X_buf;
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y_buf;
    id<MTLBuffer> blb = (__bridge id<MTLBuffer>)lb_buf;
    id<MTLBuffer> bub = (__bridge id<MTLBuffer>)ub_buf;
    id<MTLBuffer> bxi = (__bridge id<MTLBuffer>)x_init_buf;
    id<MTLBuffer> bxo = (__bridge id<MTLBuffer>)x_out_buf;

    size_t d_b = (size_t)desc->dim * sizeof(float);
    if (!check_range(bxo, 0u, d_b, 4u)) return BM_ERR_ARG;
    if (desc->objective != BM_OPT_OBJ_ROSENBROCK) {
        size_t rows = (desc->objective == BM_OPT_OBJ_QUADRATIC)
                          ? desc->dim
                          : desc->n_samples;
        if (!check_range(bX, 0u, rows * desc->dim * sizeof(float), 4u) ||
            !check_range(by, 0u, rows * sizeof(float), 4u)) {
            return BM_ERR_ARG;
        }
    }
    if (blb != nil && !check_range(blb, 0u, d_b, 4u)) return BM_ERR_ARG;
    if (bub != nil && !check_range(bub, 0u, d_b, 4u)) return BM_ERR_ARG;
    if (bxi != nil && !check_range(bxi, 0u, d_b, 4u)) return BM_ERR_ARG;

    if (bufs_partial_overlap(bxo, 0u, d_b, bxi, 0u, d_b) ||
        bufs_overlap(bxo, 0u, d_b, blb, 0u, d_b) ||
        bufs_overlap(bxo, 0u, d_b, bub, 0u, d_b)) {
        return BM_ERR_ARG;
    }

    int any_priv = is_private_buf(bxo) ||
                   (desc->objective != BM_OPT_OBJ_ROSENBROCK &&
                    (is_private_buf(bX) || is_private_buf(by))) ||
                   (blb != nil && is_private_buf(blb)) ||
                   (bub != nil && is_private_buf(bub)) ||
                   (bxi != nil && is_private_buf(bxi));

    if ((eng->mode == BM_OPT_CPU || eng->mode == BM_OPT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    bm_opt_mode eff = eng->mode;
    if (eff == BM_OPT_AUTO) {
        if (any_priv) {
            eff = BM_OPT_GPU;
        } else if (desc->objective <= BM_OPT_OBJ_SOFTPLUS &&
                   (uint64_t)desc->n_samples * desc->dim >= 524288ull) {
            eff = BM_OPT_GPU;
        } else {
            eff = BM_OPT_CPU;
        }
    }

    if (eff == BM_OPT_CPU) {
        if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
        return bm_cpu_opt_lbfgsb(
            desc,
            desc->objective != BM_OPT_OBJ_ROSENBROCK
                ? (const float *)bX.contents
                : NULL,
            desc->objective != BM_OPT_OBJ_ROSENBROCK
                ? (const float *)by.contents
                : NULL,
            blb != nil ? (const float *)blb.contents : NULL,
            bub != nil ? (const float *)bub.contents : NULL,
            bxi != nil ? (const float *)bxi.contents : NULL,
            (float *)bxo.contents, info_out, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    if (eff == BM_OPT_HETERO && desc->objective <= BM_OPT_OBJ_SOFTPLUS &&
        desc->n_samples >= 256u) {
        st = lbfgsb_run_hetero_locked(eng, desc, bX, by, blb, bub, bxi, bxo,
                                      info_out, gpu_ns_out);
        if (st != BM_ERR_UNSUPPORTED) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
    }

    // Pure GPU single-CB chunked execution (<= 32 iters per CB => 1 CB for most solves!)
    uint32_t max_it = desc->max_iters > 0u ? desc->max_iters : 100u;
    opt_lbfgsb_layout lay = make_lbfgsb_layout(desc, desc->n_samples);
    st = ensure_exec_scratch_locked(eng, lay.total);
    if (st == BM_OK) {
        st = ensure_shared_buf_locked(eng, 256u);
    }
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    uint32_t done_slots = 0u;
    uint32_t max_slots =
        max_it + ((desc->objective == BM_OPT_OBJ_ROSENBROCK) ? 96u : 24u);
    double total_gns = 0.0;
    float *sum_host = (float *)eng->shared_buf.contents;
    sum_host[0] = 0.0f;
    sum_host[1] = 0.0f;
    sum_host[2] = 0.0f;
    sum_host[3] = 0.0f;
    sum_host[4] = 0.0f;
    sum_host[5] = 0.0f;

    uint64_t slot_key = ((uint64_t)desc->objective << 56) ^
                        ((uint64_t)desc->n_samples << 20) ^
                        (uint64_t)desc->dim;
    uint64_t work = (uint64_t)desc->n_samples * (uint64_t)desc->dim;
    uint32_t default_want = (work <= 8388608ull) ? 4u : 6u;
    uint32_t first_want =
        (eng->lbfgsb_slot_key == slot_key && eng->lbfgsb_slot_hint >= 2u)
            ? eng->lbfgsb_slot_hint
            : default_want;
    while (done_slots < max_slots) {
        uint32_t want = (desc->objective == BM_OPT_OBJ_ROSENBROCK)
                            ? 64u
                            : (done_slots == 0u ? first_want : 24u);
        uint32_t rem = max_slots - done_slots;
        uint32_t run_it = rem < want ? rem : want;
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_lbfgsb_chunk_cb(
            eng, cb, desc, done_slots == 0u ? 1 : 0, run_it, 2u, bX, 0u, by,
            0u, blb, 0u, bub, 0u, bxi, 0u, bxo, 0u, eng->shared_buf, 0u,
            eng->exec_scratch.privBuf, &lay);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        double one_gns = 0.0;
        st = commit_and_wait_locked(eng, cb,
                                    gpu_ns_out != NULL ? &one_gns : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        total_gns += one_gns;
        done_slots += run_it;
        if (sum_host[3] >= 0.5f || sum_host[5] >= 0.5f ||
            (uint32_t)sum_host[2] >= max_it) {
            break;
        }
    }

    uint32_t evals_real = (uint32_t)sum_host[4];
    if (desc->objective != BM_OPT_OBJ_ROSENBROCK && evals_real >= 2u) {
        uint32_t used_slots = evals_real - 1u;
        if (used_slots < 2u) used_slots = 2u;
        if (used_slots > 24u) used_slots = 24u;
        eng->lbfgsb_slot_key = slot_key;
        eng->lbfgsb_slot_hint = used_slots;
    }

    if (gpu_ns_out != NULL) *gpu_ns_out = total_gns;
    if (info_out != NULL) {
        info_out->final_obj = (double)sum_host[0];
        info_out->proj_grad_inf = (double)sum_host[1];
        info_out->iters_used = (uint32_t)sum_host[2];
        info_out->evals_used =
            evals_real > 0u ? evals_real : (info_out->iters_used + 1u);
        info_out->converged = sum_host[3] >= 0.5f ? 1u : 0u;
    }
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}
