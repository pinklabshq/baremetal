// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/timing.h>
#include <baremetal/train.h>

// Hidden CPU range-slice helpers defined in src/cpu_train.c for zero-copy
// whole-machine unified-memory execution.
__attribute__((visibility("hidden"))) bm_status bm_cpu_train_xent_rows(
    const bm_train_xent_desc *desc, const void *logits, const int32_t *targets,
    float *loss_out, void *dlogits, bm_train_xent_summary *summary_out,
    uint32_t threads, uint32_t row_start, uint32_t row_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_train_grad_norm_range(
    const void *grad, uint64_t elem_start, uint64_t elem_end,
    bm_train_dtype dtype, uint32_t threads, double *sum_sq_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_train_adamw_range(
    const bm_train_adamw_desc *desc, float *param, const void *grad, float *m,
    float *v, uint16_t *model_param_f16, float extra_scale, uint64_t elem_start,
    uint64_t elem_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_train_sdpa_fwd_lse_groups(const bm_train_sdpa_desc *desc, const void *q,
                                 const void *k, const void *v, void *o,
                                 float *lse, uint32_t threads, uint32_t g_start,
                                 uint32_t g_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_train_sdpa_bwd_groups(
    const bm_train_sdpa_desc *desc, const void *q, const void *k, const void *v,
    const void *o, const void *do_in, const float *lse, void *dq, void *dk,
    void *dv, uint32_t threads, uint32_t g_start, uint32_t g_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_train_rmsnorm_bwd_rows(
    const bm_train_rmsnorm_desc *desc, const void *x, const void *weight,
    const void *dy, void *dx, float *dw_f32_out, uint32_t threads,
    uint32_t row_start, uint32_t row_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_train_swiglu_bwd_range(
    const bm_train_swiglu_desc *desc, const void *gate, const void *up,
    const void *dy, void *dgate, void *dup, uint64_t elem_start,
    uint64_t elem_end, uint32_t threads);

#define TRAIN_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define TRAIN_HETERO_RATE_WEIGHT 0.5
#define TRAIN_HETERO_SNAP_RATIO 1.35
#define TRAIN_HETERO_OH_CAP_NS 2000000ull
#define TRAIN_HETERO_HYSTERESIS 0.02
#define TRAIN_HETERO_MIN_FRAC 0.30
#define TRAIN_HETERO_MAX_FRAC 0.96

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_train_mode m)
{
    return m >= BM_TRAIN_AUTO && m <= BM_TRAIN_HETERO;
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
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static bm_status check_adamw_hyper(const bm_train_adamw_desc *desc,
                                   double *bc1_out, double *bc2_out)
{
    if (desc == NULL ||
        (desc->grad_dtype != BM_TRAIN_F32 && desc->grad_dtype != BM_TRAIN_F16)) {
        return BM_ERR_ARG;
    }
    if (desc->step == 0u || !isfinite(desc->lr) || desc->lr < 0.0f ||
        !isfinite(desc->beta1) || desc->beta1 < 0.0f || desc->beta1 >= 1.0f ||
        !isfinite(desc->beta2) || desc->beta2 < 0.0f || desc->beta2 >= 1.0f ||
        !isfinite(desc->eps) || desc->eps <= 0.0f ||
        !isfinite(desc->weight_decay) || desc->weight_decay < 0.0f ||
        !isfinite(desc->grad_scale)) {
        return BM_ERR_RANGE;
    }
    double bc1 = 1.0 - pow((double)desc->beta1, (double)desc->step);
    double bc2 = 1.0 - pow((double)desc->beta2, (double)desc->step);
    if (!(bc1 > 0.0) || !(bc2 > 0.0) || !isfinite(1.0 / bc1) ||
        !isfinite(1.0 / bc2)) {
        return BM_ERR_RANGE;
    }
    *bc1_out = bc1;
    *bc2_out = bc2;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_xent_params {
    uint32_t row_start;
    uint32_t row_end;
    uint32_t vocab;
    uint32_t nvec;
    int32_t ignore_index;
    uint32_t dtype;
    float label_smoothing;
    float one_m_ls;
    float ls_div_v;
    float grad_scale;
    uint32_t total_rows;
    uint32_t pad0;
} gpu_xent_params;

typedef struct gpu_gnorm_entry {
    uint64_t grad_addr;
    uint64_t count;
    uint64_t tile_start;
    uint64_t pad0;
} gpu_gnorm_entry;

typedef struct gpu_gnorm_params {
    uint64_t count;
    uint32_t ntg;
    uint32_t num_tensors;
    uint32_t dtype;
    float max_norm;
    float eps;
    uint32_t total_tiles;
} gpu_gnorm_params;

typedef struct gpu_adamw_entry {
    uint64_t param_addr;
    uint64_t grad_addr;
    uint64_t m_addr;
    uint64_t v_addr;
    uint64_t model_f16_addr;
    uint64_t count;
    uint64_t tile_start;
    uint32_t has_model_f16;
    uint32_t pad0;
} gpu_adamw_entry;

typedef struct gpu_adamw_params {
    uint64_t count;
    uint32_t num_tensors;
    uint32_t total_tiles;
    uint32_t has_model_f16;
    uint32_t has_clip;
    float gscale;
    float decay_factor;
    float beta1;
    float one_m_b1;
    float beta2;
    float one_m_b2;
    float step_size;
    float inv_bc2;
    float eps;
    uint32_t pad0;
} gpu_adamw_params;

typedef struct gpu_rms_bwd_params {
    uint32_t row_start;
    uint32_t row_end;
    uint32_t dim;
    uint32_t nvec;
    uint32_t dtype;
    uint32_t n_parts;
    float eps;
    float inv_dim;
    uint32_t stride;
    uint32_t pad0;
} gpu_rms_bwd_params;

typedef struct gpu_swiglu_bwd_params {
    uint64_t start;
    uint64_t count;
    uint64_t nvec;
    uint32_t dtype;
    uint32_t pad0;
} gpu_swiglu_bwd_params;

typedef struct gpu_sdpa_params {
    uint32_t batch;
    uint32_t hq;
    uint32_t hkv;
    uint32_t gqa;
    uint32_t nq;
    uint32_t nkv;
    uint32_t causal;
    uint32_t g_start;
    uint32_t g_count;
    uint32_t q_blocks;
    uint32_t kv_blocks;
    float scale;
    float scale_log2;
    uint32_t aligned16;
} gpu_sdpa_params;

// ---------------------------------------------------------------------------
// MSL Source 1: Cross-Entropy, Grad-Norm, AdamW, RMSNorm Bwd, SwiGLU Bwd
// ---------------------------------------------------------------------------

static NSString *train_common_metal_source(void)
{
    return @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant float LOG2E_F = 1.4426950408889634f;\n"
    "\n"
    "struct XentP {\n"
    "    uint row_start, row_end, vocab, nvec;\n"
    "    int ignore_index;\n"
    "    uint dtype;\n"
    "    float label_smoothing, one_m_ls, ls_div_v, grad_scale;\n"
    "    uint total_rows, pad0;\n"
    "};\n"
    "\n"
    "struct GnormEntry {\n"
    "    device const uchar *grad_ptr;\n"
    "    ulong count, tile_start, pad0;\n"
    "};\n"
    "\n"
    "struct GnormP {\n"
    "    ulong count;\n"
    "    uint ntg, num_tensors, dtype;\n"
    "    float max_norm, eps;\n"
    "    uint total_tiles;\n"
    "};\n"
    "\n"
    "struct AdamWEntry {\n"
    "    device float *param_ptr;\n"
    "    device const uchar *grad_ptr;\n"
    "    device float *m_ptr;\n"
    "    device float *v_ptr;\n"
    "    device half *model_f16_ptr;\n"
    "    ulong count, tile_start;\n"
    "    uint has_model_f16, pad0;\n"
    "};\n"
    "\n"
    "struct AdamWP {\n"
    "    ulong count;\n"
    "    uint num_tensors, total_tiles, has_model_f16, has_clip;\n"
    "    float gscale, decay_factor, beta1, one_m_b1;\n"
    "    float beta2, one_m_b2, step_size, inv_bc2, eps;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "struct RmsBwdP {\n"
    "    uint row_start, row_end, dim, nvec, dtype, n_parts;\n"
    "    float eps, inv_dim;\n"
    "    uint stride, pad0;\n"
    "};\n"
    "\n"
    "struct SwigluBwdP {\n"
    "    ulong start, count, nvec;\n"
    "    uint dtype, pad0;\n"
    "};\n"
    "\n"
    "typedef vec<half, 8> h8_t;\n"
    "\n"
    "static inline void unpack_h8(h8_t v, thread float4 &a, thread float4 &b) {\n"
    "    a = float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));\n"
    "    b = float4(float(v[4]), float(v[5]), float(v[6]), float(v[7]));\n"
    "}\n"
    "static inline h8_t pack_h8(float4 a, float4 b) {\n"
    "    return h8_t(half(a[0]), half(a[1]), half(a[2]), half(a[3]),\n"
    "                half(b[0]), half(b[1]), half(b[2]), half(b[3]));\n"
    "}\n"
    "static inline float max_f4(float4 v) {\n"
    "    return max(max(v[0], v[1]), max(v[2], v[3]));\n"
    "}\n"
    "static inline float sum_f4(float4 v) {\n"
    "    return (v[0] + v[1]) + (v[2] + v[3]);\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 1. Online Fused Cross-Entropy Loss + dLogits\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void xent_f16_vec8(\n"
    "    device const half *logits [[buffer(0)]],\n"
    "    device const int *targets [[buffer(1)]],\n"
    "    device float *loss_out [[buffer(2)]],\n"
    "    device half *dlogits [[buffer(3)]],\n"
    "    constant XentP &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint r = p.row_start + tgid;\n"
    "    if (r >= p.row_end) return;\n"
    "    int yi = targets[r];\n"
    "    device const half *row_in = logits + ulong(r) * p.vocab;\n"
    "    device half *row_out = dlogits + ulong(r) * p.vocab;\n"
    "    device const h8_t *vin = (device const h8_t *)row_in;\n"
    "    device h8_t *vout = (device h8_t *)row_out;\n"
    "    if (yi == p.ignore_index || yi < 0 || uint(yi) >= p.vocab) {\n"
    "        if (tid == 0u) loss_out[r] = 0.0f;\n"
    "        h8_t z = h8_t(half(0.0f));\n"
    "        for (uint i = tid; i < p.nvec; i += tg_sz) vout[i] = z;\n"
    "        return;\n"
    "    }\n"
    "    uint y = uint(yi);\n"
    "    float xy = (tid == 0u) ? float(row_in[y]) : 0.0f;\n"
    "    float m = -INFINITY;\n"
    "    float s = 0.0f;\n"
    "    float sx = 0.0f;\n"
    "    bool use_ls = (p.label_smoothing > 0.0f);\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        unpack_h8(vin[i], a, b);\n"
    "        float cm = max(max_f4(a), max_f4(b));\n"
    "        if (cm > m) {\n"
    "            float sc = (m == -INFINITY) ? 0.0f : exp2((m - cm) * LOG2E_F);\n"
    "            s *= sc;\n"
    "            m = cm;\n"
    "        }\n"
    "        float4 ea = exp2((a - m) * LOG2E_F);\n"
    "        float4 eb = exp2((b - m) * LOG2E_F);\n"
    "        s += sum_f4(ea) + sum_f4(eb);\n"
    "        if (use_ls) sx += sum_f4(a) + sum_f4(b);\n"
    "    }\n"
    "    float sg_m = simd_max(m);\n"
    "    float sg_s = simd_sum((m == -INFINITY) ? 0.0f : s * exp2((m - sg_m) * LOG2E_F));\n"
    "    float sg_sx = use_ls ? simd_sum(sx) : 0.0f;\n"
    "    threadgroup float buf_m[32];\n"
    "    threadgroup float buf_s[32];\n"
    "    threadgroup float buf_sx[32];\n"
    "    threadgroup float g_bcast[2];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    if (lid == 0u) {\n"
    "        buf_m[sg] = sg_m;\n"
    "        buf_s[sg] = sg_s;\n"
    "        buf_sx[sg] = sg_sx;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        float lm = (lid < n_sg) ? buf_m[lid] : -INFINITY;\n"
    "        float ls_v = (lid < n_sg) ? buf_s[lid] : 0.0f;\n"
    "        float lsx = (use_ls && lid < n_sg) ? buf_sx[lid] : 0.0f;\n"
    "        float fm = simd_max(lm);\n"
    "        float fs = simd_sum((lm == -INFINITY) ? 0.0f : ls_v * exp2((lm - fm) * LOG2E_F));\n"
    "        float fsx = use_ls ? simd_sum(lsx) : 0.0f;\n"
    "        if (lid == 0u) {\n"
    "            g_bcast[0] = fm;\n"
    "            g_bcast[1] = 1.0f / fs;\n"
    "            float lse = fm + log(fs);\n"
    "            loss_out[r] = lse - p.one_m_ls * xy - (use_ls ? p.ls_div_v * fsx : 0.0f);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float fm = g_bcast[0];\n"
    "    float inv_s = g_bcast[1];\n"
    "    float gs = p.grad_scale;\n"
    "    float ldv = p.ls_div_v;\n"
    "    float tgt_sub = p.one_m_ls * gs;\n"
    "    uint y_vec = y >> 3;\n"
    "    uint y_idx = y & 7u;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a, b;\n"
    "        unpack_h8(vin[i], a, b);\n"
    "        float4 ga = (exp2((a - fm) * LOG2E_F) * inv_s - ldv) * gs;\n"
    "        float4 gb = (exp2((b - fm) * LOG2E_F) * inv_s - ldv) * gs;\n"
    "        if (i == y_vec) {\n"
    "            if (y_idx < 4u) ga[y_idx] -= tgt_sub;\n"
    "            else gb[y_idx - 4u] -= tgt_sub;\n"
    "        }\n"
    "        vout[i] = pack_h8(ga, gb);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void xent_f32_vec4(\n"
    "    device const float *logits [[buffer(0)]],\n"
    "    device const int *targets [[buffer(1)]],\n"
    "    device float *loss_out [[buffer(2)]],\n"
    "    device float *dlogits [[buffer(3)]],\n"
    "    constant XentP &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint r = p.row_start + tgid;\n"
    "    if (r >= p.row_end) return;\n"
    "    int yi = targets[r];\n"
    "    device const float *row_in = logits + ulong(r) * p.vocab;\n"
    "    device float *row_out = dlogits + ulong(r) * p.vocab;\n"
    "    device const float4 *vin = (device const float4 *)row_in;\n"
    "    device float4 *vout = (device float4 *)row_out;\n"
    "    if (yi == p.ignore_index || yi < 0 || uint(yi) >= p.vocab) {\n"
    "        if (tid == 0u) loss_out[r] = 0.0f;\n"
    "        for (uint i = tid; i < p.nvec; i += tg_sz) vout[i] = float4(0.0f);\n"
    "        return;\n"
    "    }\n"
    "    uint y = uint(yi);\n"
    "    float xy = (tid == 0u) ? row_in[y] : 0.0f;\n"
    "    float m = -INFINITY, s = 0.0f, sx = 0.0f;\n"
    "    bool use_ls = (p.label_smoothing > 0.0f);\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a = vin[i];\n"
    "        float cm = max_f4(a);\n"
    "        if (cm > m) {\n"
    "            float sc = (m == -INFINITY) ? 0.0f : exp2((m - cm) * LOG2E_F);\n"
    "            s *= sc;\n"
    "            m = cm;\n"
    "        }\n"
    "        s += sum_f4(exp2((a - m) * LOG2E_F));\n"
    "        if (use_ls) sx += sum_f4(a);\n"
    "    }\n"
    "    float sg_m = simd_max(m);\n"
    "    float sg_s = simd_sum((m == -INFINITY) ? 0.0f : s * exp2((m - sg_m) * LOG2E_F));\n"
    "    float sg_sx = use_ls ? simd_sum(sx) : 0.0f;\n"
    "    threadgroup float buf_m[32], buf_s[32], buf_sx[32];\n"
    "    threadgroup float g_bcast[2];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    if (lid == 0u) {\n"
    "        buf_m[sg] = sg_m;\n"
    "        buf_s[sg] = sg_s;\n"
    "        buf_sx[sg] = sg_sx;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        float lm = (lid < n_sg) ? buf_m[lid] : -INFINITY;\n"
    "        float ls_v = (lid < n_sg) ? buf_s[lid] : 0.0f;\n"
    "        float lsx = (use_ls && lid < n_sg) ? buf_sx[lid] : 0.0f;\n"
    "        float fm = simd_max(lm);\n"
    "        float fs = simd_sum((lm == -INFINITY) ? 0.0f : ls_v * exp2((lm - fm) * LOG2E_F));\n"
    "        float fsx = use_ls ? simd_sum(lsx) : 0.0f;\n"
    "        if (lid == 0u) {\n"
    "            g_bcast[0] = fm;\n"
    "            g_bcast[1] = 1.0f / fs;\n"
    "            loss_out[r] = (fm + log(fs)) - p.one_m_ls * xy - (use_ls ? p.ls_div_v * fsx : 0.0f);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float fm = g_bcast[0], inv_s = g_bcast[1], gs = p.grad_scale, ldv = p.ls_div_v;\n"
    "    float tgt_sub = p.one_m_ls * gs;\n"
    "    uint y_vec = y >> 2, y_idx = y & 3u;\n"
    "    for (uint i = tid; i < p.nvec; i += tg_sz) {\n"
    "        float4 a = vin[i];\n"
    "        float4 g = (exp2((a - fm) * LOG2E_F) * inv_s - ldv) * gs;\n"
    "        if (i == y_vec) g[y_idx] -= tgt_sub;\n"
    "        vout[i] = g;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void xent_gen(\n"
    "    device const uchar *logits_raw [[buffer(0)]],\n"
    "    device const int *targets [[buffer(1)]],\n"
    "    device float *loss_out [[buffer(2)]],\n"
    "    device uchar *dlogits_raw [[buffer(3)]],\n"
    "    constant XentP &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint r = p.row_start + tgid;\n"
    "    if (r >= p.row_end) return;\n"
    "    int yi = targets[r];\n"
    "    ulong base = ulong(r) * p.vocab;\n"
    "    device const float *in_f32 = (device const float *)logits_raw + base;\n"
    "    device const half *in_f16 = (device const half *)logits_raw + base;\n"
    "    device float *out_f32 = (device float *)dlogits_raw + base;\n"
    "    device half *out_f16 = (device half *)dlogits_raw + base;\n"
    "    if (yi == p.ignore_index || yi < 0 || uint(yi) >= p.vocab) {\n"
    "        if (tid == 0u) loss_out[r] = 0.0f;\n"
    "        for (uint i = tid; i < p.vocab; i += tg_sz) {\n"
    "            if (p.dtype == 0u) out_f32[i] = 0.0f;\n"
    "            else out_f16[i] = half(0.0f);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    uint y = uint(yi);\n"
    "    float xy = 0.0f;\n"
    "    if (tid == 0u) xy = (p.dtype == 0u) ? in_f32[y] : float(in_f16[y]);\n"
    "    float m = -INFINITY, s = 0.0f, sx = 0.0f;\n"
    "    bool use_ls = (p.label_smoothing > 0.0f);\n"
    "    for (uint i = tid; i < p.vocab; i += tg_sz) {\n"
    "        float xv = (p.dtype == 0u) ? in_f32[i] : float(in_f16[i]);\n"
    "        if (xv > m) {\n"
    "            float sc = (m == -INFINITY) ? 0.0f : exp2((m - xv) * LOG2E_F);\n"
    "            s *= sc;\n"
    "            m = xv;\n"
    "        }\n"
    "        s += exp2((xv - m) * LOG2E_F);\n"
    "        if (use_ls) sx += xv;\n"
    "    }\n"
    "    float sg_m = simd_max(m);\n"
    "    float sg_s = simd_sum((m == -INFINITY) ? 0.0f : s * exp2((m - sg_m) * LOG2E_F));\n"
    "    float sg_sx = use_ls ? simd_sum(sx) : 0.0f;\n"
    "    threadgroup float buf_m[32], buf_s[32], buf_sx[32];\n"
    "    threadgroup float g_bcast[2];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    if (lid == 0u) {\n"
    "        buf_m[sg] = sg_m;\n"
    "        buf_s[sg] = sg_s;\n"
    "        buf_sx[sg] = sg_sx;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        float lm = (lid < n_sg) ? buf_m[lid] : -INFINITY;\n"
    "        float ls_v = (lid < n_sg) ? buf_s[lid] : 0.0f;\n"
    "        float lsx = (use_ls && lid < n_sg) ? buf_sx[lid] : 0.0f;\n"
    "        float fm = simd_max(lm);\n"
    "        float fs = simd_sum((lm == -INFINITY) ? 0.0f : ls_v * exp2((lm - fm) * LOG2E_F));\n"
    "        float fsx = use_ls ? simd_sum(lsx) : 0.0f;\n"
    "        if (lid == 0u) {\n"
    "            g_bcast[0] = fm;\n"
    "            g_bcast[1] = 1.0f / fs;\n"
    "            loss_out[r] = (fm + log(fs)) - p.one_m_ls * xy - (use_ls ? p.ls_div_v * fsx : 0.0f);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float fm = g_bcast[0], inv_s = g_bcast[1], gs = p.grad_scale, ldv = p.ls_div_v;\n"
    "    for (uint i = tid; i < p.vocab; i += tg_sz) {\n"
    "        float xv = (p.dtype == 0u) ? in_f32[i] : float(in_f16[i]);\n"
    "        float gv = (exp2((xv - fm) * LOG2E_F) * inv_s - ldv - ((i == y) ? p.one_m_ls : 0.0f)) * gs;\n"
    "        if (p.dtype == 0u) out_f32[i] = gv;\n"
    "        else out_f16[i] = half(gv);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct XentSummaryOut {\n"
    "    float sum_loss;\n"
    "    float mean_loss;\n"
    "    uint active_tokens;\n"
    "    uint reserved;\n"
    "};\n"
    "\n"
    "kernel void xent_summary(\n"
    "    device const float *loss_in [[buffer(0)]],\n"
    "    device const int *targets [[buffer(1)]],\n"
    "    device XentSummaryOut *out [[buffer(2)]],\n"
    "    constant XentP &p [[buffer(3)]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    float s = 0.0f;\n"
    "    uint act = 0u;\n"
    "    for (uint r = tid; r < p.total_rows; r += tg_sz) {\n"
    "        int y = targets[r];\n"
    "        if (y != p.ignore_index && y >= 0 && uint(y) < p.vocab) {\n"
    "            s += loss_in[r];\n"
    "            act++;\n"
    "        }\n"
    "    }\n"
    "    float sg_s = simd_sum(s);\n"
    "    uint sg_a = simd_sum(act);\n"
    "    threadgroup float buf_s[32];\n"
    "    threadgroup uint buf_a[32];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    if (lid == 0u) { buf_s[sg] = sg_s; buf_a[sg] = sg_a; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        float fs = simd_sum((lid < n_sg) ? buf_s[lid] : 0.0f);\n"
    "        uint fa = simd_sum((lid < n_sg) ? buf_a[lid] : 0u);\n"
    "        if (lid == 0u) {\n"
    "            out[0].sum_loss = fs;\n"
    "            out[0].mean_loss = (fa > 0u) ? (fs / float(fa)) : 0.0f;\n"
    "            out[0].active_tokens = fa;\n"
    "            out[0].reserved = 0u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 2. Global L2 Grad-Norm & Fused Single-Pass AdamW\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void gnorm_part_multi(\n"
    "    device const GnormEntry *entries [[buffer(0)]],\n"
    "    device float *partials [[buffer(1)]],\n"
    "    constant GnormP &p [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    float acc = 0.0f;\n"
    "    for (uint tile = tgid; tile < p.total_tiles; tile += p.ntg) {\n"
    "        uint lo = 0u, hi = p.num_tensors;\n"
    "        while (lo + 1u < hi) {\n"
    "            uint mid = (lo + hi) >> 1;\n"
    "            if (entries[mid].tile_start <= ulong(tile)) lo = mid;\n"
    "            else hi = mid;\n"
    "        }\n"
    "        GnormEntry e = entries[lo];\n"
    "        ulong base = (ulong(tile) - e.tile_start) * 1024ul;\n"
    "        if (p.dtype == 0u) {\n"
    "            device const float *gp = (device const float *)e.grad_ptr;\n"
    "            for (uint k = tid; k < 1024u; k += tg_sz) {\n"
    "                ulong idx = base + k;\n"
    "                if (idx < e.count) {\n"
    "                    float v = gp[idx];\n"
    "                    acc = fma(v, v, acc);\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            device const half *gp = (device const half *)e.grad_ptr;\n"
    "            for (uint k = tid; k < 1024u; k += tg_sz) {\n"
    "                ulong idx = base + k;\n"
    "                if (idx < e.count) {\n"
    "                    float v = float(gp[idx]);\n"
    "                    acc = fma(v, v, acc);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    float sg_s = simd_sum(acc);\n"
    "    threadgroup float buf[32];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    if (lid == 0u) buf[sg] = sg_s;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        float fs = simd_sum((lid < n_sg) ? buf[lid] : 0.0f);\n"
    "        if (lid == 0u) partials[tgid] = fs;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void gnorm_finalize(\n"
    "    device const float *partials [[buffer(0)]],\n"
    "    device float *out [[buffer(1)]],\n"
    "    constant GnormP &p [[buffer(2)]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    float acc = 0.0f;\n"
    "    for (uint i = tid; i < p.ntg; i += tg_sz) acc += partials[i];\n"
    "    float sg_s = simd_sum(acc);\n"
    "    threadgroup float buf[32];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    if (lid == 0u) buf[sg] = sg_s;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        float fs = simd_sum((lid < n_sg) ? buf[lid] : 0.0f);\n"
    "        if (lid == 0u) {\n"
    "            float norm = sqrt(fs);\n"
    "            float clip = (p.max_norm > 0.0f) ? min(1.0f, p.max_norm / (norm + p.eps)) : 1.0f;\n"
    "            out[0] = norm;\n"
    "            out[1] = clip;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void adamw_f32(\n"
    "    device float *param [[buffer(0)]],\n"
    "    device const float *grad [[buffer(1)]],\n"
    "    device float *m [[buffer(2)]],\n"
    "    device float *v [[buffer(3)]],\n"
    "    device const float *clip_buf [[buffer(4)]],\n"
    "    constant AdamWP &p [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    ulong i = ulong(gid);\n"
    "    if (i >= p.count) return;\n"
    "    float gs = p.has_clip ? (p.gscale * clip_buf[0]) : p.gscale;\n"
    "    float g = grad[i] * gs;\n"
    "    float mv = fma(p.beta1, m[i], p.one_m_b1 * g);\n"
    "    float vv = fma(p.beta2, v[i], p.one_m_b2 * (g * g));\n"
    "    m[i] = mv;\n"
    "    v[i] = vv;\n"
    "    float pv = param[i] * p.decay_factor - (p.step_size * mv) / (sqrt(vv * p.inv_bc2) + p.eps);\n"
    "    param[i] = pv;\n"
    "}\n"
    "\n"
    "kernel void adamw_f16(\n"
    "    device float *param [[buffer(0)]],\n"
    "    device const half *grad [[buffer(1)]],\n"
    "    device float *m [[buffer(2)]],\n"
    "    device float *v [[buffer(3)]],\n"
    "    device half *model_f16 [[buffer(4)]],\n"
    "    device const float *clip_buf [[buffer(5)]],\n"
    "    constant AdamWP &p [[buffer(6)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    ulong i = ulong(gid);\n"
    "    if (i >= p.count) return;\n"
    "    float gs = p.has_clip ? (p.gscale * clip_buf[0]) : p.gscale;\n"
    "    float g = float(grad[i]) * gs;\n"
    "    float mv = fma(p.beta1, m[i], p.one_m_b1 * g);\n"
    "    float vv = fma(p.beta2, v[i], p.one_m_b2 * (g * g));\n"
    "    m[i] = mv;\n"
    "    v[i] = vv;\n"
    "    float pv = param[i] * p.decay_factor - (p.step_size * mv) / (sqrt(vv * p.inv_bc2) + p.eps);\n"
    "    param[i] = pv;\n"
    "    if (p.has_model_f16) model_f16[i] = half(pv);\n"
    "}\n"
    "\n"
    "kernel void adamw_multi_f32(\n"
    "    device const AdamWEntry *entries [[buffer(0)]],\n"
    "    device const float *clip_buf [[buffer(1)]],\n"
    "    constant AdamWP &p [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (tgid >= p.total_tiles) return;\n"
    "    uint lo = 0u, hi = p.num_tensors;\n"
    "    while (lo + 1u < hi) {\n"
    "        uint mid = (lo + hi) >> 1;\n"
    "        if (entries[mid].tile_start <= ulong(tgid)) lo = mid;\n"
    "        else hi = mid;\n"
    "    }\n"
    "    AdamWEntry e = entries[lo];\n"
    "    ulong idx = (ulong(tgid) - e.tile_start) * 256ul + ulong(tid);\n"
    "    if (idx >= e.count) return;\n"
    "    device float *param = e.param_ptr;\n"
    "    device const float *grad = (device const float *)e.grad_ptr;\n"
    "    device float *m = e.m_ptr;\n"
    "    device float *v = e.v_ptr;\n"
    "    float gs = p.has_clip ? (p.gscale * clip_buf[0]) : p.gscale;\n"
    "    float g = grad[idx] * gs;\n"
    "    float mv = fma(p.beta1, m[idx], p.one_m_b1 * g);\n"
    "    float vv = fma(p.beta2, v[idx], p.one_m_b2 * (g * g));\n"
    "    m[idx] = mv;\n"
    "    v[idx] = vv;\n"
    "    param[idx] = param[idx] * p.decay_factor - (p.step_size * mv) / (sqrt(vv * p.inv_bc2) + p.eps);\n"
    "}\n"
    "\n"
    "kernel void adamw_multi_f16(\n"
    "    device const AdamWEntry *entries [[buffer(0)]],\n"
    "    device const float *clip_buf [[buffer(1)]],\n"
    "    constant AdamWP &p [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (tgid >= p.total_tiles) return;\n"
    "    uint lo = 0u, hi = p.num_tensors;\n"
    "    while (lo + 1u < hi) {\n"
    "        uint mid = (lo + hi) >> 1;\n"
    "        if (entries[mid].tile_start <= ulong(tgid)) lo = mid;\n"
    "        else hi = mid;\n"
    "    }\n"
    "    AdamWEntry e = entries[lo];\n"
    "    ulong idx = (ulong(tgid) - e.tile_start) * 256ul + ulong(tid);\n"
    "    if (idx >= e.count) return;\n"
    "    device float *param = e.param_ptr;\n"
    "    device const half *grad = (device const half *)e.grad_ptr;\n"
    "    device float *m = e.m_ptr;\n"
    "    device float *v = e.v_ptr;\n"
    "    float gs = p.has_clip ? (p.gscale * clip_buf[0]) : p.gscale;\n"
    "    float g = float(grad[idx]) * gs;\n"
    "    float mv = fma(p.beta1, m[idx], p.one_m_b1 * g);\n"
    "    float vv = fma(p.beta2, v[idx], p.one_m_b2 * (g * g));\n"
    "    m[idx] = mv;\n"
    "    v[idx] = vv;\n"
    "    float pv = param[idx] * p.decay_factor - (p.step_size * mv) / (sqrt(vv * p.inv_bc2) + p.eps);\n"
    "    param[idx] = pv;\n"
    "    if (e.has_model_f16) e.model_f16_ptr[idx] = half(pv);\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 3. Fused RMSNorm Backward (Persistent 1-Pass Row-Block + L2 DW Reduce)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void rmsnorm_bwd_1vec_f16(\n"
    "    device const half *x [[buffer(0)]],\n"
    "    device const half *w [[buffer(1)]],\n"
    "    device const half *dy [[buffer(2)]],\n"
    "    device half *dx [[buffer(3)]],\n"
    "    device float *part_dw [[buffer(4)]],\n"
    "    constant RmsBwdP &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.n_parts) return;\n"
    "    uint total = p.row_end - p.row_start;\n"
    "    uint r0 = p.row_start + uint((ulong(total) * tgid) / p.n_parts);\n"
    "    uint r1 = p.row_start + uint((ulong(total) * (tgid + 1u)) / p.n_parts);\n"
    "    bool active = (tid < p.nvec);\n"
    "    float4 wa = float4(0.0f), wb = float4(0.0f);\n"
    "    if (active) unpack_h8(((device const h8_t *)w)[tid], wa, wb);\n"
    "    float4 dwa = float4(0.0f), dwb = float4(0.0f);\n"
    "    threadgroup float buf_sq[32], buf_yx[32];\n"
    "    threadgroup float g_bcast[2];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    for (uint r = r0; r < r1; r++) {\n"
    "        ulong off = ulong(r) * p.dim;\n"
    "        float4 xa = float4(0.0f), xb = float4(0.0f);\n"
    "        float4 ga = float4(0.0f), gb = float4(0.0f);\n"
    "        float lsq = 0.0f, lyx = 0.0f;\n"
    "        if (active) {\n"
    "            unpack_h8(((device const h8_t *)(x + off))[tid], xa, xb);\n"
    "            unpack_h8(((device const h8_t *)(dy + off))[tid], ga, gb);\n"
    "            lsq = dot(xa, xa) + dot(xb, xb);\n"
    "            lyx = dot(ga * wa, xa) + dot(gb * wb, xb);\n"
    "        }\n"
    "        float ssq = simd_sum(lsq);\n"
    "        float syx = simd_sum(lyx);\n"
    "        if (lid == 0u) { buf_sq[sg] = ssq; buf_yx[sg] = syx; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float fsq = simd_sum((lid < n_sg) ? buf_sq[lid] : 0.0f);\n"
    "            float fyx = simd_sum((lid < n_sg) ? buf_yx[lid] : 0.0f);\n"
    "            if (lid == 0u) {\n"
    "                float inv = rsqrt(fsq * p.inv_dim + p.eps);\n"
    "                g_bcast[0] = inv;\n"
    "                g_bcast[1] = inv * inv * (fyx * p.inv_dim);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float inv = g_bcast[0];\n"
    "        float coeff = g_bcast[1];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (active) {\n"
    "            float4 dxa = inv * (ga * wa - coeff * xa);\n"
    "            float4 dxb = inv * (gb * wb - coeff * xb);\n"
    "            ((device h8_t *)(dx + off))[tid] = pack_h8(dxa, dxb);\n"
    "            dwa = fma(ga * xa, inv, dwa);\n"
    "            dwb = fma(gb * xb, inv, dwb);\n"
    "        }\n"
    "    }\n"
    "    if (active) {\n"
    "        device float4 *pw = (device float4 *)(part_dw + ulong(tgid) * p.stride);\n"
    "        pw[2u * tid] = dwa;\n"
    "        pw[2u * tid + 1u] = dwb;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rmsnorm_bwd_4vec_f16(\n"
    "    device const h8_t *x [[buffer(0)]],\n"
    "    device const h8_t *w [[buffer(1)]],\n"
    "    device const h8_t *dy [[buffer(2)]],\n"
    "    device h8_t *dx [[buffer(3)]],\n"
    "    device float *part_dw [[buffer(4)]],\n"
    "    constant RmsBwdP &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.n_parts) return;\n"
    "    uint total = p.row_end - p.row_start;\n"
    "    uint r0 = p.row_start + uint((ulong(total) * tgid) / p.n_parts);\n"
    "    uint r1 = p.row_start + uint((ulong(total) * (tgid + 1u)) / p.n_parts);\n"
    "    uint s = uint(tg_sz);\n"
    "    uint v0 = uint(tid), v1 = v0 + s, v2 = v1 + s, v3 = v2 + s;\n"
    "    bool a0 = (v0 < p.nvec), a1 = (v1 < p.nvec), a2 = (v2 < p.nvec), a3 = (v3 < p.nvec);\n"
    "    float4 w0a = float4(0.0f), w0b = float4(0.0f), w1a = float4(0.0f), w1b = float4(0.0f);\n"
    "    float4 w2a = float4(0.0f), w2b = float4(0.0f), w3a = float4(0.0f), w3b = float4(0.0f);\n"
    "    if (a0) unpack_h8(w[v0], w0a, w0b);\n"
    "    if (a1) unpack_h8(w[v1], w1a, w1b);\n"
    "    if (a2) unpack_h8(w[v2], w2a, w2b);\n"
    "    if (a3) unpack_h8(w[v3], w3a, w3b);\n"
    "    float4 d0a = float4(0.0f), d0b = float4(0.0f), d1a = float4(0.0f), d1b = float4(0.0f);\n"
    "    float4 d2a = float4(0.0f), d2b = float4(0.0f), d3a = float4(0.0f), d3b = float4(0.0f);\n"
    "    threadgroup float buf_sq[32], buf_yx[32];\n"
    "    threadgroup float g_bcast[2];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    for (uint r = r0; r < r1; r++) {\n"
    "        ulong off = ulong(r) * p.nvec;\n"
    "        float4 x0a = float4(0.0f), x0b = float4(0.0f), x1a = float4(0.0f), x1b = float4(0.0f);\n"
    "        float4 x2a = float4(0.0f), x2b = float4(0.0f), x3a = float4(0.0f), x3b = float4(0.0f);\n"
    "        float4 g0a = float4(0.0f), g0b = float4(0.0f), g1a = float4(0.0f), g1b = float4(0.0f);\n"
    "        float4 g2a = float4(0.0f), g2b = float4(0.0f), g3a = float4(0.0f), g3b = float4(0.0f);\n"
    "        float lsq = 0.0f, lyx = 0.0f;\n"
    "        if (a0) { unpack_h8(x[off + v0], x0a, x0b); unpack_h8(dy[off + v0], g0a, g0b); lsq += dot(x0a, x0a) + dot(x0b, x0b); lyx += dot(g0a * w0a, x0a) + dot(g0b * w0b, x0b); }\n"
    "        if (a1) { unpack_h8(x[off + v1], x1a, x1b); unpack_h8(dy[off + v1], g1a, g1b); lsq += dot(x1a, x1a) + dot(x1b, x1b); lyx += dot(g1a * w1a, x1a) + dot(g1b * w1b, x1b); }\n"
    "        if (a2) { unpack_h8(x[off + v2], x2a, x2b); unpack_h8(dy[off + v2], g2a, g2b); lsq += dot(x2a, x2a) + dot(x2b, x2b); lyx += dot(g2a * w2a, x2a) + dot(g2b * w2b, x2b); }\n"
    "        if (a3) { unpack_h8(x[off + v3], x3a, x3b); unpack_h8(dy[off + v3], g3a, g3b); lsq += dot(x3a, x3a) + dot(x3b, x3b); lyx += dot(g3a * w3a, x3a) + dot(g3b * w3b, x3b); }\n"
    "        float ssq = simd_sum(lsq);\n"
    "        float syx = simd_sum(lyx);\n"
    "        if (lid == 0u) { buf_sq[sg] = ssq; buf_yx[sg] = syx; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float fsq = simd_sum((lid < n_sg) ? buf_sq[lid] : 0.0f);\n"
    "            float fyx = simd_sum((lid < n_sg) ? buf_yx[lid] : 0.0f);\n"
    "            if (lid == 0u) {\n"
    "                float inv = rsqrt(fsq * p.inv_dim + p.eps);\n"
    "                g_bcast[0] = inv;\n"
    "                g_bcast[1] = inv * inv * (fyx * p.inv_dim);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float inv = g_bcast[0];\n"
    "        float coeff = g_bcast[1];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (a0) { dx[off + v0] = pack_h8(inv * (g0a * w0a - coeff * x0a), inv * (g0b * w0b - coeff * x0b)); d0a = fma(g0a * x0a, inv, d0a); d0b = fma(g0b * x0b, inv, d0b); }\n"
    "        if (a1) { dx[off + v1] = pack_h8(inv * (g1a * w1a - coeff * x1a), inv * (g1b * w1b - coeff * x1b)); d1a = fma(g1a * x1a, inv, d1a); d1b = fma(g1b * x1b, inv, d1b); }\n"
    "        if (a2) { dx[off + v2] = pack_h8(inv * (g2a * w2a - coeff * x2a), inv * (g2b * w2b - coeff * x2b)); d2a = fma(g2a * x2a, inv, d2a); d2b = fma(g2b * x2b, inv, d2b); }\n"
    "        if (a3) { dx[off + v3] = pack_h8(inv * (g3a * w3a - coeff * x3a), inv * (g3b * w3b - coeff * x3b)); d3a = fma(g3a * x3a, inv, d3a); d3b = fma(g3b * x3b, inv, d3b); }\n"
    "    }\n"
    "    device float4 *pw = (device float4 *)(part_dw + ulong(tgid) * p.stride);\n"
    "    if (a0) { pw[2u * v0] = d0a; pw[2u * v0 + 1u] = d0b; }\n"
    "    if (a1) { pw[2u * v1] = d1a; pw[2u * v1 + 1u] = d1b; }\n"
    "    if (a2) { pw[2u * v2] = d2a; pw[2u * v2 + 1u] = d2b; }\n"
    "    if (a3) { pw[2u * v3] = d3a; pw[2u * v3 + 1u] = d3b; }\n"
    "}\n"
    "\n"
    "kernel void rmsnorm_bwd_1vec_f32(\n"
    "    device const float *x [[buffer(0)]],\n"
    "    device const float *w [[buffer(1)]],\n"
    "    device const float *dy [[buffer(2)]],\n"
    "    device float *dx [[buffer(3)]],\n"
    "    device float *part_dw [[buffer(4)]],\n"
    "    constant RmsBwdP &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.n_parts) return;\n"
    "    uint total = p.row_end - p.row_start;\n"
    "    uint r0 = p.row_start + uint((ulong(total) * tgid) / p.n_parts);\n"
    "    uint r1 = p.row_start + uint((ulong(total) * (tgid + 1u)) / p.n_parts);\n"
    "    bool active = (tid < p.nvec);\n"
    "    float4 wv = active ? ((device const float4 *)w)[tid] : float4(0.0f);\n"
    "    float4 dw = float4(0.0f);\n"
    "    threadgroup float buf_sq[32], buf_yx[32];\n"
    "    threadgroup float g_bcast[2];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    for (uint r = r0; r < r1; r++) {\n"
    "        ulong off = ulong(r) * p.dim;\n"
    "        float4 xv = float4(0.0f), gv = float4(0.0f);\n"
    "        float lsq = 0.0f, lyx = 0.0f;\n"
    "        if (active) {\n"
    "            xv = ((device const float4 *)(x + off))[tid];\n"
    "            gv = ((device const float4 *)(dy + off))[tid];\n"
    "            lsq = dot(xv, xv);\n"
    "            lyx = dot(gv * wv, xv);\n"
    "        }\n"
    "        float ssq = simd_sum(lsq);\n"
    "        float syx = simd_sum(lyx);\n"
    "        if (lid == 0u) { buf_sq[sg] = ssq; buf_yx[sg] = syx; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float fsq = simd_sum((lid < n_sg) ? buf_sq[lid] : 0.0f);\n"
    "            float fyx = simd_sum((lid < n_sg) ? buf_yx[lid] : 0.0f);\n"
    "            if (lid == 0u) {\n"
    "                float inv = rsqrt(fsq * p.inv_dim + p.eps);\n"
    "                g_bcast[0] = inv;\n"
    "                g_bcast[1] = inv * inv * (fyx * p.inv_dim);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float inv = g_bcast[0];\n"
    "        float coeff = g_bcast[1];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (active) {\n"
    "            ((device float4 *)(dx + off))[tid] = inv * (gv * wv - coeff * xv);\n"
    "            dw = fma(gv * xv, inv, dw);\n"
    "        }\n"
    "    }\n"
    "    if (active) ((device float4 *)(part_dw + ulong(tgid) * p.stride))[tid] = dw;\n"
    "}\n"
    "\n"
    "kernel void rmsnorm_bwd_gen(\n"
    "    device const uchar *x_raw [[buffer(0)]],\n"
    "    device const uchar *w_raw [[buffer(1)]],\n"
    "    device const uchar *dy_raw [[buffer(2)]],\n"
    "    device uchar *dx_raw [[buffer(3)]],\n"
    "    device float *part_dw [[buffer(4)]],\n"
    "    constant RmsBwdP &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort tg_sz [[threads_per_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (tgid >= p.n_parts) return;\n"
    "    uint total = p.row_end - p.row_start;\n"
    "    uint r0 = p.row_start + uint((ulong(total) * tgid) / p.n_parts);\n"
    "    uint r1 = p.row_start + uint((ulong(total) * (tgid + 1u)) / p.n_parts);\n"
    "    device float *pdw = part_dw + ulong(tgid) * p.stride;\n"
    "    for (uint j = tid; j < p.dim; j += tg_sz) pdw[j] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup float buf_sq[32], buf_yx[32];\n"
    "    threadgroup float g_bcast[2];\n"
    "    ushort n_sg = (tg_sz + 31u) >> 5;\n"
    "    device const float *xf = (device const float *)x_raw;\n"
    "    device const float *wf = (device const float *)w_raw;\n"
    "    device const float *gf = (device const float *)dy_raw;\n"
    "    device float *dxf = (device float *)dx_raw;\n"
    "    device const half *xh = (device const half *)x_raw;\n"
    "    device const half *wh = (device const half *)w_raw;\n"
    "    device const half *gh = (device const half *)dy_raw;\n"
    "    device half *dxh = (device half *)dx_raw;\n"
    "    for (uint r = r0; r < r1; r++) {\n"
    "        ulong off = ulong(r) * p.dim;\n"
    "        float lsq = 0.0f, lyx = 0.0f;\n"
    "        for (uint j = tid; j < p.dim; j += tg_sz) {\n"
    "            float xv = (p.dtype == 0u) ? xf[off + j] : float(xh[off + j]);\n"
    "            float wv = (p.dtype == 0u) ? wf[j] : float(wh[j]);\n"
    "            float gv = (p.dtype == 0u) ? gf[off + j] : float(gh[off + j]);\n"
    "            lsq = fma(xv, xv, lsq);\n"
    "            lyx = fma(gv * wv, xv, lyx);\n"
    "        }\n"
    "        float ssq = simd_sum(lsq), syx = simd_sum(lyx);\n"
    "        if (lid == 0u) { buf_sq[sg] = ssq; buf_yx[sg] = syx; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            float fsq = simd_sum((lid < n_sg) ? buf_sq[lid] : 0.0f);\n"
    "            float fyx = simd_sum((lid < n_sg) ? buf_yx[lid] : 0.0f);\n"
    "            if (lid == 0u) {\n"
    "                float inv = rsqrt(fsq * p.inv_dim + p.eps);\n"
    "                g_bcast[0] = inv;\n"
    "                g_bcast[1] = inv * inv * (fyx * p.inv_dim);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float inv = g_bcast[0], coeff = g_bcast[1];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint j = tid; j < p.dim; j += tg_sz) {\n"
    "            float xv = (p.dtype == 0u) ? xf[off + j] : float(xh[off + j]);\n"
    "            float wv = (p.dtype == 0u) ? wf[j] : float(wh[j]);\n"
    "            float gv = (p.dtype == 0u) ? gf[off + j] : float(gh[off + j]);\n"
    "            float dxv = inv * (gv * wv - coeff * xv);\n"
    "            if (p.dtype == 0u) dxf[off + j] = dxv;\n"
    "            else dxh[off + j] = half(dxv);\n"
    "            pdw[j] = fma(gv * xv, inv, pdw[j]);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rmsnorm_bwd_dw_reduce(\n"
    "    device const float *part_dw [[buffer(0)]],\n"
    "    device uchar *dw_out [[buffer(1)]],\n"
    "    constant RmsBwdP &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid >= p.dim) return;\n"
    "    float acc = 0.0f;\n"
    "    for (uint k = 0u; k < p.n_parts; k++) acc += part_dw[ulong(k) * p.stride + gid];\n"
    "    if (p.dtype == 0u) ((device float *)dw_out)[gid] = acc;\n"
    "    else ((device half *)dw_out)[gid] = half(acc);\n"
    "}\n"
    "\n"
    "kernel void rmsnorm_bwd_dw_reduce_f4(\n"
    "    device const float *part_dw [[buffer(0)]],\n"
    "    device uchar *dw_out [[buffer(1)]],\n"
    "    constant RmsBwdP &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid >= (p.dim >> 2)) return;\n"
    "    float4 acc = float4(0.0f);\n"
    "    for (uint k = 0u; k < p.n_parts; k++) {\n"
    "        acc += ((device const float4 *)(part_dw + ulong(k) * p.stride))[gid];\n"
    "    }\n"
    "    if (p.dtype == 0u) ((device float4 *)dw_out)[gid] = acc;\n"
    "    else ((device half4 *)dw_out)[gid] = half4(acc);\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 4. Fused SwiGLU Backward\n"
    "// ----------------------------------------------------------------------\n"
    "static inline float2 swiglu_bwd_el(float g, float u, float dy) {\n"
    "    float silu, dsilu;\n"
    "    if (g < -88.0f) { silu = 0.0f; dsilu = 0.0f; }\n"
    "    else if (g > 88.0f) { silu = g; dsilu = 1.0f; }\n"
    "    else {\n"
    "        float sig = 1.0f / (1.0f + exp2(-g * LOG2E_F));\n"
    "        silu = g * sig;\n"
    "        dsilu = fma(silu, 1.0f - sig, sig);\n"
    "    }\n"
    "    return float2((dy * u) * dsilu, dy * silu);\n"
    "}\n"
    "\n"
    "kernel void swiglu_bwd_f16_vec8(\n"
    "    device const h8_t *gate [[buffer(0)]],\n"
    "    device const h8_t *up [[buffer(1)]],\n"
    "    device const h8_t *dy [[buffer(2)]],\n"
    "    device h8_t *dgate [[buffer(3)]],\n"
    "    device h8_t *dup [[buffer(4)]],\n"
    "    constant SwigluBwdP &p [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    ulong i = ulong(gid);\n"
    "    if (i >= p.nvec) return;\n"
    "    ulong idx = (p.start >> 3) + i;\n"
    "    float4 ga, gb, ua, ub, ya, yb;\n"
    "    unpack_h8(gate[idx], ga, gb);\n"
    "    unpack_h8(up[idx], ua, ub);\n"
    "    unpack_h8(dy[idx], ya, yb);\n"
    "    float2 r0 = swiglu_bwd_el(ga[0], ua[0], ya[0]);\n"
    "    float2 r1 = swiglu_bwd_el(ga[1], ua[1], ya[1]);\n"
    "    float2 r2 = swiglu_bwd_el(ga[2], ua[2], ya[2]);\n"
    "    float2 r3 = swiglu_bwd_el(ga[3], ua[3], ya[3]);\n"
    "    float2 r4 = swiglu_bwd_el(gb[0], ub[0], yb[0]);\n"
    "    float2 r5 = swiglu_bwd_el(gb[1], ub[1], yb[1]);\n"
    "    float2 r6 = swiglu_bwd_el(gb[2], ub[2], yb[2]);\n"
    "    float2 r7 = swiglu_bwd_el(gb[3], ub[3], yb[3]);\n"
    "    dgate[idx] = pack_h8(float4(r0.x, r1.x, r2.x, r3.x), float4(r4.x, r5.x, r6.x, r7.x));\n"
    "    dup[idx] = pack_h8(float4(r0.y, r1.y, r2.y, r3.y), float4(r4.y, r5.y, r6.y, r7.y));\n"
    "}\n"
    "\n"
    "kernel void swiglu_bwd_f16_vec4(\n"
    "    device const half4 *gate [[buffer(0)]],\n"
    "    device const half4 *up [[buffer(1)]],\n"
    "    device const half4 *dy [[buffer(2)]],\n"
    "    device half4 *dgate [[buffer(3)]],\n"
    "    device half4 *dup [[buffer(4)]],\n"
    "    constant SwigluBwdP &p [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    ulong i = ulong(gid);\n"
    "    if (i >= p.nvec) return;\n"
    "    ulong idx = (p.start >> 2) + i;\n"
    "    float4 g = float4(gate[idx]);\n"
    "    float4 u = float4(up[idx]);\n"
    "    float4 y = float4(dy[idx]);\n"
    "    float2 r0 = swiglu_bwd_el(g[0], u[0], y[0]);\n"
    "    float2 r1 = swiglu_bwd_el(g[1], u[1], y[1]);\n"
    "    float2 r2 = swiglu_bwd_el(g[2], u[2], y[2]);\n"
    "    float2 r3 = swiglu_bwd_el(g[3], u[3], y[3]);\n"
    "    dgate[idx] = half4(r0.x, r1.x, r2.x, r3.x);\n"
    "    dup[idx] = half4(r0.y, r1.y, r2.y, r3.y);\n"
    "}\n"
    "\n"
    "kernel void swiglu_bwd_f32(\n"
    "    device const float *gate [[buffer(0)]],\n"
    "    device const float *up [[buffer(1)]],\n"
    "    device const float *dy [[buffer(2)]],\n"
    "    device float *dgate [[buffer(3)]],\n"
    "    device float *dup [[buffer(4)]],\n"
    "    constant SwigluBwdP &p [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    ulong i = ulong(gid);\n"
    "    if (i >= p.count) return;\n"
    "    ulong idx = p.start + i;\n"
    "    float2 r = swiglu_bwd_el(gate[idx], up[idx], dy[idx]);\n"
    "    dgate[idx] = r.x;\n"
    "    dup[idx] = r.y;\n"
    "}\n"
    "\n"
    "kernel void swiglu_bwd_gen(\n"
    "    device const uchar *g_raw [[buffer(0)]],\n"
    "    device const uchar *u_raw [[buffer(1)]],\n"
    "    device const uchar *y_raw [[buffer(2)]],\n"
    "    device uchar *dg_raw [[buffer(3)]],\n"
    "    device uchar *du_raw [[buffer(4)]],\n"
    "    constant SwigluBwdP &p [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    ulong i = ulong(gid);\n"
    "    if (i >= p.count) return;\n"
    "    ulong idx = p.start + i;\n"
    "    float g = (p.dtype == 0u) ? ((device const float *)g_raw)[idx] : float(((device const half *)g_raw)[idx]);\n"
    "    float u = (p.dtype == 0u) ? ((device const float *)u_raw)[idx] : float(((device const half *)u_raw)[idx]);\n"
    "    float y = (p.dtype == 0u) ? ((device const float *)y_raw)[idx] : float(((device const half *)y_raw)[idx]);\n"
    "    float2 r = swiglu_bwd_el(g, u, y);\n"
    "    if (p.dtype == 0u) {\n"
    "        ((device float *)dg_raw)[idx] = r.x;\n"
    "        ((device float *)du_raw)[idx] = r.y;\n"
    "    } else {\n"
    "        ((device half *)dg_raw)[idx] = half(r.x);\n"
    "        ((device half *)du_raw)[idx] = half(r.y);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 5. FlashAttention-2 Backward Pass 1: D_vec[b, hq, i] = dot(O[i], dO[i])\n"
    "// ----------------------------------------------------------------------\n"
    "struct SdpaP {\n"
    "    uint batch, hq, hkv, gqa, nq, nkv, causal;\n"
    "    uint g_start, g_count, q_blocks, kv_blocks;\n"
    "    float scale, scale_log2;\n"
    "    uint aligned16;\n"
    "};\n"
    "\n"
    "kernel void sdpa_bwd_dvec_f16(\n"
    "    device const half *O [[buffer(0)]],\n"
    "    device const half *dO [[buffer(1)]],\n"
    "    device float *D_out [[buffer(2)]],\n"
    "    constant SdpaP &p [[buffer(3)]],\n"
    "    constant uint &head_dim [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint total_h = p.g_count * p.gqa;\n"
    "    uint row_flat = tgid * 8u + sg;\n"
    "    uint total_rows = total_h * p.nq;\n"
    "    if (row_flat >= total_rows) return;\n"
    "    uint h_rel = row_flat / p.nq;\n"
    "    uint qi = row_flat - h_rel * p.nq;\n"
    "    uint g = p.g_start + (h_rel / p.gqa);\n"
    "    uint g_sub = h_rel % p.gqa;\n"
    "    uint b = g / p.hkv;\n"
    "    uint hkv = g % p.hkv;\n"
    "    uint hq = hkv * p.gqa + g_sub;\n"
    "    ulong base = ((ulong(b) * p.hq + hq) * p.nq + qi) * head_dim;\n"
    "    float acc = 0.0f;\n"
    "    for (uint d = lid * 2u; d < head_dim; d += 64u) {\n"
    "        float2 o2 = float2(*(device const half2 *)(O + base + d));\n"
    "        float2 do2 = float2(*(device const half2 *)(dO + base + d));\n"
    "        acc = fma(o2.x, do2.x, fma(o2.y, do2.y, acc));\n"
    "    }\n"
    "    float s = simd_sum(acc);\n"
    "    if (lid == 0u) D_out[row_flat] = s;\n"
    "}\n"
    "\n"
    "kernel void sdpa_bwd_dvec_f32(\n"
    "    device const float *O [[buffer(0)]],\n"
    "    device const float *dO [[buffer(1)]],\n"
    "    device float *D_out [[buffer(2)]],\n"
    "    constant SdpaP &p [[buffer(3)]],\n"
    "    constant uint &head_dim [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint total_h = p.g_count * p.gqa;\n"
    "    uint row_flat = tgid * 8u + sg;\n"
    "    uint total_rows = total_h * p.nq;\n"
    "    if (row_flat >= total_rows) return;\n"
    "    uint h_rel = row_flat / p.nq;\n"
    "    uint qi = row_flat - h_rel * p.nq;\n"
    "    uint g = p.g_start + (h_rel / p.gqa);\n"
    "    uint g_sub = h_rel % p.gqa;\n"
    "    uint b = g / p.hkv;\n"
    "    uint hkv = g % p.hkv;\n"
    "    uint hq = hkv * p.gqa + g_sub;\n"
    "    ulong base = ((ulong(b) * p.hq + hq) * p.nq + qi) * head_dim;\n"
    "    float acc = 0.0f;\n"
    "    for (uint d = lid * 2u; d < head_dim; d += 64u) {\n"
    "        float2 o2 = float2(*(device const packed_float2 *)(O + base + d));\n"
    "        float2 do2 = float2(*(device const packed_float2 *)(dO + base + d));\n"
    "        acc = fma(o2.x, do2.x, fma(o2.y, do2.y, acc));\n"
    "    }\n"
    "    float s = simd_sum(acc);\n"
    "    if (lid == 0u) D_out[row_flat] = s;\n"
    "}\n";
}

// ---------------------------------------------------------------------------
// MSL Source 2: Named-Scalar FlashAttention-2 Forward-LSE & Backward
// Zero simdgroup_matrix arrays, zero transpose=true hot-loop loads, zero
// global atomics, strict float32 accumulation & intermediates.
// ---------------------------------------------------------------------------

static NSString *train_sdpa_metal_source(uint32_t head_dim, int is_f16)
{
    NSString *hdr = [NSString
        stringWithFormat:@"#include <metal_stdlib>\n"
                          "using namespace metal;\n"
                          "#define FA_D %uu\n"
                          "#define FA_F16 %d\n",
                         head_dim, is_f16 ? 1 : 0];
    NSString *body = @
    "constant float LOG2E_F = 1.4426950408889634f;\n"
    "#define LDF (FA_D + 4u)\n"
    "#define LDH (FA_D + 8u)\n"
    "#define LDS 9u\n"
    "#define LDP 17u\n"
    "#define SG_SCRATCH 144u\n"
    "\n"
    "#if FA_D == 64u\n"
    "#define FOR_D(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)\n"
    "#else\n"
    "#define FOR_D(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) \\\n"
    "                 M(8) M(9) M(10) M(11) M(12) M(13) M(14) M(15)\n"
    "#endif\n"
    "\n"
    "#if FA_F16\n"
    "typedef half elem_t;\n"
    "#else\n"
    "typedef float elem_t;\n"
    "#endif\n"
    "\n"
    "struct SdpaP {\n"
    "    uint batch, hq, hkv, gqa, nq, nkv, causal;\n"
    "    uint g_start, g_count, q_blocks, kv_blocks;\n"
    "    float scale, scale_log2;\n"
    "    uint aligned16;\n"
    "};\n"
    "\n"
    "static inline void load_tile_f32(device const elem_t *base, threadgroup float *dst,\n"
    "                                 uint r0, uint nrows, uint limit, uint tid, uint nthr) {\n"
    "    constexpr uint vpr = FA_D / 4u;\n"
    "    uint total = nrows * vpr;\n"
    "    for (uint idx = tid; idx < total; idx += nthr) {\n"
    "        uint r = idx / vpr;\n"
    "        uint c = (idx - r * vpr) * 4u;\n"
    "        float4 v = float4(0.0f);\n"
    "        if (r0 + r < limit) {\n"
    "#if FA_F16\n"
    "            packed_half4 h = *(device const packed_half4 *)(base + ulong(r0 + r) * FA_D + c);\n"
    "            v = float4(float(h[0]), float(h[1]), float(h[2]), float(h[3]));\n"
    "#else\n"
    "            v = float4(*(device const packed_float4 *)(base + ulong(r0 + r) * FA_D + c));\n"
    "#endif\n"
    "        }\n"
    "        *(threadgroup float4 *)(dst + r * LDF + c) = v;\n"
    "    }\n"
    "}\n"
    "\n"
    "#if FA_F16\n"
    "typedef vec<half, 8> h8_t;\n"
    "#define DS_SCALE 16.0f\n"
    "#define INV_DS_SCALE 0.0625f\n"
    "static inline void load_tile_h16(device const half *base, threadgroup half *dst,\n"
    "                                 uint r0, uint nrows, uint limit, uint tid, uint nthr) {\n"
    "    constexpr uint vpr = FA_D / 4u;\n"
    "    uint total = nrows * vpr;\n"
    "    for (uint idx = tid; idx < total; idx += nthr) {\n"
    "        uint r = idx / vpr;\n"
    "        uint c = (idx - r * vpr) * 4u;\n"
    "        half4 h = half4(0.0h);\n"
    "        if (r0 + r < limit) {\n"
    "            packed_half4 ph = *(device const packed_half4 *)(base + ulong(r0 + r) * FA_D + c);\n"
    "            h = half4(ph[0], ph[1], ph[2], ph[3]);\n"
    "        }\n"
    "        *(threadgroup half4 *)(dst + r * LDH + c) = h;\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void load_tile_h16_opt(device const half *base, threadgroup half *dst,\n"
    "                                     uint r0, uint nrows, uint limit, uint tid,\n"
    "                                     uint nthr, uint aligned16) {\n"
    "    if (aligned16 != 0u) {\n"
    "        constexpr uint vpr = FA_D / 8u;\n"
    "        uint total = nrows * vpr;\n"
    "        for (uint idx = tid; idx < total; idx += nthr) {\n"
    "            uint r = idx / vpr;\n"
    "            uint c = (idx - r * vpr) * 8u;\n"
    "            h8_t h = h8_t(0.0h);\n"
    "            if (r0 + r < limit) {\n"
    "                h = *(device const h8_t *)(base + ulong(r0 + r) * FA_D + c);\n"
    "            }\n"
    "            *(threadgroup h8_t *)(dst + r * LDH + c) = h;\n"
    "        }\n"
    "    } else {\n"
    "        load_tile_h16(base, dst, r0, nrows, limit, tid, nthr);\n"
    "    }\n"
    "}\n"
    "#endif\n"
    "\n"
    "static inline void store_sg_tile(simdgroup_matrix<float, 8, 8> mat,\n"
    "                                 threadgroup float *tmp, device elem_t *dst_base,\n"
    "                                 uint row0, uint col0, uint row_limit,\n"
    "                                 float post_scale, ushort lid) {\n"
    "    simdgroup_store(mat, tmp, LDS);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint e = lid; e < 64u; e += 32u) {\n"
    "        uint r = e >> 3;\n"
    "        uint c = e & 7u;\n"
    "        if (row0 + r < row_limit) {\n"
    "            float v = tmp[r * LDS + c] * post_scale;\n"
    "            dst_base[ulong(row0 + r) * FA_D + col0 + c] = elem_t(v);\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "// ======================================================================\n"
    "// Kernel A: FlashAttention-2 Forward with exact natural-log LSE\n"
    "// NSG = 4 (128 threads), Br = 32 (8 Q rows/sg), Bc = 16\n"
    "// ======================================================================\n"
    "kernel void sdpa_fwd_lse(\n"
    "    device const elem_t *Q [[buffer(0)]],\n"
    "    device const elem_t *K [[buffer(1)]],\n"
    "    device const elem_t *V [[buffer(2)]],\n"
    "    device elem_t *O [[buffer(3)]],\n"
    "    device float *LSE [[buffer(4)]],\n"
    "    constant SdpaP &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint total_h = p.g_count * p.gqa;\n"
    "    uint h_rel = tgid / p.q_blocks;\n"
    "    uint raw_qb = tgid - h_rel * p.q_blocks;\n"
    "    if (h_rel >= total_h) return;\n"
    "    uint qb = p.causal ? (p.q_blocks - 1u - raw_qb) : raw_qb;\n"
    "    uint q0 = qb * 32u;\n"
    "    if (q0 >= p.nq) return;\n"
    "    uint g = p.g_start + (h_rel / p.gqa);\n"
    "    uint g_sub = h_rel % p.gqa;\n"
    "    uint b = g / p.hkv;\n"
    "    uint hkv = g % p.hkv;\n"
    "    uint hq = hkv * p.gqa + g_sub;\n"
    "    uint sg_q0 = q0 + uint(sg) * 8u;\n"
    "    device const elem_t *q_base = Q + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "    device const elem_t *k_base = K + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device const elem_t *v_base = V + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device elem_t *o_base = O + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "    device float *lse_base = LSE + (ulong(b) * p.hq + hq) * p.nq;\n"
    "\n"
    "    threadgroup float smem_k[16u * LDF];\n"
    "    threadgroup float smem_v[16u * LDF];\n"
    "    threadgroup float smem_sg[4u * SG_SCRATCH];\n"
    "    threadgroup float smem_alpha[4u * 8u];\n"
    "    threadgroup float *my_s = smem_sg + uint(sg) * SG_SCRATCH;\n"
    "    threadgroup float *my_alpha = smem_alpha + uint(sg) * 8u;\n"
    "\n"
    "    // Stage Q[q0..q0+32) in two 16-row chunks via smem_k, load Q_sg^T into named scalars.\n"
    "#define DECL_QT(i) simdgroup_matrix<float, 8, 8> qt_##i;\n"
    "    FOR_D(DECL_QT)\n"
    "#undef DECL_QT\n"
    "    load_tile_f32(q_base, smem_k, q0, 16u, p.nq, tid, 128u);\n"
    "    load_tile_f32(q_base, smem_v, q0 + 16u, 16u, p.nq, tid, 128u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup float *q_src = (sg < 2u) ? (smem_k + uint(sg) * 8u * LDF)\n"
    "                                         : (smem_v + uint(sg - 2u) * 8u * LDF);\n"
    "#define LOAD_QT(i) simdgroup_load(qt_##i, q_src + (i) * 8u, LDF, ulong2(0, 0), true);\n"
    "    FOR_D(LOAD_QT)\n"
    "#undef LOAD_QT\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "#define INIT_OA(i) simdgroup_matrix<float, 8, 8> oa_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    FOR_D(INIT_OA)\n"
    "#undef INIT_OA\n"
    "\n"
    "    uint q_c = lid & 7u;\n"
    "    uint grp = lid >> 3;\n"
    "    float m_st = -INFINITY;\n"
    "    float l_st = 0.0f;\n"
    "    int causal_shift = int(p.nkv) - int(p.nq);\n"
    "    uint q_end = min(q0 + 32u, p.nq);\n"
    "    uint k_limit = p.nkv;\n"
    "    if (p.causal) {\n"
    "        int last_v = int(q_end - 1u) + causal_shift + 1;\n"
    "        k_limit = (last_v <= 0) ? 0u : min(p.nkv, uint(last_v));\n"
    "    }\n"
    "\n"
    "    for (uint k0 = 0u; k0 < k_limit; k0 += 16u) {\n"
    "        load_tile_f32(k_base, smem_k, k0, 16u, p.nkv, tid, 128u);\n"
    "        load_tile_f32(v_base, smem_v, k0, 16u, p.nkv, tid, 128u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> km0, km1;\n"
    "#define ACC_ST(i) \\\n"
    "        simdgroup_load(km0, smem_k + (i) * 8u, LDF); \\\n"
    "        simdgroup_load(km1, smem_k + 8u * LDF + (i) * 8u, LDF); \\\n"
    "        simdgroup_multiply_accumulate(s0, km0, qt_##i, s0); \\\n"
    "        simdgroup_multiply_accumulate(s1, km1, qt_##i, s1);\n"
    "        FOR_D(ACC_ST)\n"
    "#undef ACC_ST\n"
    "        simdgroup_store(s0, my_s, LDS);\n"
    "        simdgroup_store(s1, my_s + 8u * LDS, LDS);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        uint q_idx = sg_q0 + q_c;\n"
    "        float sv0 = -INFINITY, sv1 = -INFINITY, sv2 = -INFINITY, sv3 = -INFINITY;\n"
    "        uint r0_k = grp * 4u;\n"
    "        if (q_idx < p.nq) {\n"
    "            uint kj0 = k0 + r0_k;\n"
    "            if (kj0 < p.nkv && (!p.causal || int(kj0) <= int(q_idx) + causal_shift)) sv0 = my_s[(r0_k + 0u) * LDS + q_c] * p.scale;\n"
    "            uint kj1 = kj0 + 1u;\n"
    "            if (kj1 < p.nkv && (!p.causal || int(kj1) <= int(q_idx) + causal_shift)) sv1 = my_s[(r0_k + 1u) * LDS + q_c] * p.scale;\n"
    "            uint kj2 = kj0 + 2u;\n"
    "            if (kj2 < p.nkv && (!p.causal || int(kj2) <= int(q_idx) + causal_shift)) sv2 = my_s[(r0_k + 2u) * LDS + q_c] * p.scale;\n"
    "            uint kj3 = kj0 + 3u;\n"
    "            if (kj3 < p.nkv && (!p.causal || int(kj3) <= int(q_idx) + causal_shift)) sv3 = my_s[(r0_k + 3u) * LDS + q_c] * p.scale;\n"
    "        }\n"
    "        float tmax = max(max(sv0, sv1), max(sv2, sv3));\n"
    "        tmax = max(tmax, simd_shuffle_xor(tmax, 8));\n"
    "        tmax = max(tmax, simd_shuffle_xor(tmax, 16));\n"
    "        float m_old = m_st;\n"
    "        bool has_any = (tmax > -INFINITY);\n"
    "        bool upd = has_any && ((m_old == -INFINITY) || (tmax > m_old + 4.0f));\n"
    "        float m_new = upd ? tmax : m_old;\n"
    "        float alpha = (m_old == -INFINITY) ? 0.0f : (upd ? exp2((m_old - m_new) * LOG2E_F) : 1.0f);\n"
    "        bool do_rescale = (m_old != -INFINITY) && upd;\n"
    "        if (grp == 0u) my_alpha[q_c] = alpha;\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (simd_any(do_rescale)) {\n"
    "#define RESCALE_O(i) \\\n"
    "            simdgroup_store(oa_##i, my_s, LDS); \\\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "            for (uint e = lid; e < 64u; e += 32u) { \\\n"
    "                uint rr = e >> 3; uint cc = e & 7u; \\\n"
    "                my_s[rr * LDS + cc] *= my_alpha[rr]; \\\n"
    "            } \\\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "            simdgroup_load(oa_##i, my_s, LDS); \\\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            FOR_D(RESCALE_O)\n"
    "#undef RESCALE_O\n"
    "        }\n"
    "\n"
    "        float pv0 = (sv0 > -INFINITY) ? exp2((sv0 - m_new) * LOG2E_F) : 0.0f;\n"
    "        float pv1 = (sv1 > -INFINITY) ? exp2((sv1 - m_new) * LOG2E_F) : 0.0f;\n"
    "        float pv2 = (sv2 > -INFINITY) ? exp2((sv2 - m_new) * LOG2E_F) : 0.0f;\n"
    "        float pv3 = (sv3 > -INFINITY) ? exp2((sv3 - m_new) * LOG2E_F) : 0.0f;\n"
    "        float l_part = (pv0 + pv1) + (pv2 + pv3);\n"
    "        l_part += simd_shuffle_xor(l_part, 8);\n"
    "        l_part += simd_shuffle_xor(l_part, 16);\n"
    "        l_st = l_st * alpha + l_part;\n"
    "        m_st = m_new;\n"
    "\n"
    "        my_s[q_c * LDP + r0_k + 0u] = pv0;\n"
    "        my_s[q_c * LDP + r0_k + 1u] = pv1;\n"
    "        my_s[q_c * LDP + r0_k + 2u] = pv2;\n"
    "        my_s[q_c * LDP + r0_k + 3u] = pv3;\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_matrix<float, 8, 8> p0, p1, vm0, vm1;\n"
    "        simdgroup_load(p0, my_s, LDP);\n"
    "        simdgroup_load(p1, my_s + 8u, LDP);\n"
    "#define ACC_O(i) \\\n"
    "        simdgroup_load(vm0, smem_v + (i) * 8u, LDF); \\\n"
    "        simdgroup_load(vm1, smem_v + 8u * LDF + (i) * 8u, LDF); \\\n"
    "        simdgroup_multiply_accumulate(oa_##i, p0, vm0, oa_##i); \\\n"
    "        simdgroup_multiply_accumulate(oa_##i, p1, vm1, oa_##i);\n"
    "        FOR_D(ACC_O)\n"
    "#undef ACC_O\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    if (grp == 0u) {\n"
    "        my_alpha[q_c] = (l_st > 0.0f) ? (1.0f / l_st) : 0.0f;\n"
    "        if (sg_q0 + q_c < p.nq) {\n"
    "            lse_base[sg_q0 + q_c] = (l_st > 0.0f) ? (m_st + log(l_st)) : -INFINITY;\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#define STORE_O(i) \\\n"
    "    simdgroup_store(oa_##i, my_s, LDS); \\\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "    for (uint e = lid; e < 64u; e += 32u) { \\\n"
    "        uint rr = e >> 3; uint cc = e & 7u; \\\n"
    "        if (sg_q0 + rr < p.nq) { \\\n"
    "            o_base[ulong(sg_q0 + rr) * FA_D + (i) * 8u + cc] = elem_t(my_s[rr * LDS + cc] * my_alpha[rr]); \\\n"
    "        } \\\n"
    "    } \\\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    FOR_D(STORE_O)\n"
    "#undef STORE_O\n"
    "}\n"
    "\n"
    "// ======================================================================\n"
    "// Kernel B: FlashAttention-2 Backward Pass 2 (KV-Outer dK, dV)\n"
    "// Zero atomics, GQA loop inside TG, causal-balanced grid, strict float32\n"
    "// accumulation (half x half -> float MMA on FP16 with DS_SCALE=16).\n"
    "// ======================================================================\n"
    "#if FA_F16 && (FA_D == 64u)\n"
    "#define DK_NSG 2u\n"
    "#define DK_BC 32u\n"
    "#define DK_NTHR 64u\n"
    "kernel void sdpa_bwd_dkdv(\n"
    "    device const half *Q [[buffer(0)]],\n"
    "    device const half *K [[buffer(1)]],\n"
    "    device const half *V [[buffer(2)]],\n"
    "    device const half *dO [[buffer(3)]],\n"
    "    device const float *LSE [[buffer(4)]],\n"
    "    device const float *D_vec [[buffer(5)]],\n"
    "    device half *dK [[buffer(6)]],\n"
    "    device half *dV [[buffer(7)]],\n"
    "    constant SdpaP &p [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint kb = tgid / p.g_count;\n"
    "    uint g_rel = tgid - kb * p.g_count;\n"
    "    if (kb >= p.kv_blocks) return;\n"
    "    uint k0 = kb * DK_BC;\n"
    "    if (k0 >= p.nkv) return;\n"
    "    uint g = p.g_start + g_rel;\n"
    "    uint b = g / p.hkv;\n"
    "    uint hkv = g % p.hkv;\n"
    "    uint sg_k0 = k0 + uint(sg) * 16u;\n"
    "    device const half *k_base = K + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device const half *v_base = V + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device half *dk_base = dK + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device half *dv_base = dV + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    threadgroup half smem_qh[16u * LDH];\n"
    "    threadgroup half smem_doh[16u * LDH];\n"
    "    threadgroup float smem_sg[DK_NSG * 512u];\n"
    "    threadgroup float smem_lse2[16u];\n"
    "    threadgroup float smem_d[16u];\n"
    "    threadgroup float *my_s = smem_sg + uint(sg) * 512u;\n"
    "    threadgroup float *my_dp = my_s + 256u;\n"
    "#define DECL_KV2(i) \\\n"
    "    simdgroup_matrix<half, 8, 8> kta_##i; simdgroup_matrix<half, 8, 8> ktb_##i; \\\n"
    "    simdgroup_matrix<half, 8, 8> vta_##i; simdgroup_matrix<half, 8, 8> vtb_##i; \\\n"
    "    simdgroup_matrix<float, 8, 8> dka_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \\\n"
    "    simdgroup_matrix<float, 8, 8> dkb_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \\\n"
    "    simdgroup_matrix<float, 8, 8> dva_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \\\n"
    "    simdgroup_matrix<float, 8, 8> dvb_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    FOR_D(DECL_KV2)\n"
    "#undef DECL_KV2\n"
    "    load_tile_h16_opt(k_base, smem_qh, k0, 16u, p.nkv, tid, DK_NTHR, p.aligned16);\n"
    "    load_tile_h16_opt(k_base, smem_doh, k0 + 16u, 16u, p.nkv, tid, DK_NTHR, p.aligned16);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup half *ks = (sg == 0u) ? smem_qh : smem_doh;\n"
    "#define LD_KT2(i) \\\n"
    "    simdgroup_load(kta_##i, ks + (i) * 8u, LDH, ulong2(0, 0), true); \\\n"
    "    simdgroup_load(ktb_##i, ks + 8u * LDH + (i) * 8u, LDH, ulong2(0, 0), true);\n"
    "    FOR_D(LD_KT2)\n"
    "#undef LD_KT2\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    load_tile_h16_opt(v_base, smem_qh, k0, 16u, p.nkv, tid, DK_NTHR, p.aligned16);\n"
    "    load_tile_h16_opt(v_base, smem_doh, k0 + 16u, 16u, p.nkv, tid, DK_NTHR, p.aligned16);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup half *vs = (sg == 0u) ? smem_qh : smem_doh;\n"
    "#define LD_VT2(i) \\\n"
    "    simdgroup_load(vta_##i, vs + (i) * 8u, LDH, ulong2(0, 0), true); \\\n"
    "    simdgroup_load(vtb_##i, vs + 8u * LDH + (i) * 8u, LDH, ulong2(0, 0), true);\n"
    "    FOR_D(LD_VT2)\n"
    "#undef LD_VT2\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    int causal_shift = int(p.nkv) - int(p.nq);\n"
    "    uint q_start = 0u;\n"
    "    if (p.causal) {\n"
    "        int qs = int(k0) - causal_shift;\n"
    "        q_start = (qs <= 0) ? 0u : min(p.nq, (uint(qs) & ~15u));\n"
    "    }\n"
    "    uint k_c = lid & 15u; uint grp = lid >> 4; uint r0_q = grp * 8u; uint k_idx = sg_k0 + k_c;\n"
    "    for (uint g_sub = 0u; g_sub < p.gqa; g_sub++) {\n"
    "        uint hq = hkv * p.gqa + g_sub;\n"
    "        uint h_rel = g_rel * p.gqa + g_sub;\n"
    "        device const half *q_base = Q + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "        device const half *do_base = dO + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "        device const float *lse_base = LSE + (ulong(b) * p.hq + hq) * p.nq;\n"
    "        device const float *d_base = D_vec + ulong(h_rel) * p.nq;\n"
    "        for (uint q0 = q_start; q0 < p.nq; q0 += 16u) {\n"
    "            load_tile_h16_opt(q_base, smem_qh, q0, 16u, p.nq, tid, DK_NTHR, p.aligned16);\n"
    "            load_tile_h16_opt(do_base, smem_doh, q0, 16u, p.nq, tid, DK_NTHR, p.aligned16);\n"
    "            if (tid < 16u) {\n"
    "                uint qi = q0 + tid;\n"
    "                smem_lse2[tid] = (qi < p.nq) ? (lse_base[qi] * LOG2E_F) : 0.0f;\n"
    "                smem_d[tid] = (qi < p.nq) ? d_base[qi] : 0.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            simdgroup_matrix<float, 8, 8> s00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> s01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> s10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> s11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> p00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> p01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> p10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> p11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<half, 8, 8> qa0, qa1, da0, da1;\n"
    "#define ACC_SDP2(i) \\\n"
    "            simdgroup_load(qa0, smem_qh + (i) * 8u, LDH); \\\n"
    "            simdgroup_load(qa1, smem_qh + 8u * LDH + (i) * 8u, LDH); \\\n"
    "            simdgroup_multiply_accumulate(s00, qa0, kta_##i, s00); \\\n"
    "            simdgroup_multiply_accumulate(s01, qa0, ktb_##i, s01); \\\n"
    "            simdgroup_multiply_accumulate(s10, qa1, kta_##i, s10); \\\n"
    "            simdgroup_multiply_accumulate(s11, qa1, ktb_##i, s11); \\\n"
    "            simdgroup_load(da0, smem_doh + (i) * 8u, LDH); \\\n"
    "            simdgroup_load(da1, smem_doh + 8u * LDH + (i) * 8u, LDH); \\\n"
    "            simdgroup_multiply_accumulate(p00, da0, vta_##i, p00); \\\n"
    "            simdgroup_multiply_accumulate(p01, da0, vtb_##i, p01); \\\n"
    "            simdgroup_multiply_accumulate(p10, da1, vta_##i, p10); \\\n"
    "            simdgroup_multiply_accumulate(p11, da1, vtb_##i, p11);\n"
    "            FOR_D(ACC_SDP2)\n"
    "#undef ACC_SDP2\n"
    "            simdgroup_store(s00, my_s, 16u); simdgroup_store(s01, my_s + 8u, 16u);\n"
    "            simdgroup_store(s10, my_s + 128u, 16u); simdgroup_store(s11, my_s + 136u, 16u);\n"
    "            simdgroup_store(p00, my_dp, 16u); simdgroup_store(p01, my_dp + 8u, 16u);\n"
    "            simdgroup_store(p10, my_dp + 128u, 16u); simdgroup_store(p11, my_dp + 136u, 16u);\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            bool unmasked = (!p.causal || (int(sg_k0 + 15u) <= int(q0) + causal_shift)) &&\n"
    "                            (q0 + 16u <= p.nq) && (sg_k0 + 16u <= p.nkv);\n"
    "            half pv[8], dv[8];\n"
    "            if (unmasked) {\n"
    "                for (uint t = 0u; t < 8u; t++) {\n"
    "                    float p_val = exp2(fma(my_s[(r0_q + t) * 16u + k_c], p.scale_log2, -smem_lse2[r0_q + t]));\n"
    "                    pv[t] = half(p_val);\n"
    "                    dv[t] = half(p_val * (my_dp[(r0_q + t) * 16u + k_c] - smem_d[r0_q + t]) * DS_SCALE);\n"
    "                }\n"
    "            } else {\n"
    "                for (uint t = 0u; t < 8u; t++) {\n"
    "                    uint qi = q0 + r0_q + t;\n"
    "                    float p_val = 0.0f, d_val = 0.0f;\n"
    "                    if (k_idx < p.nkv && qi < p.nq && (!p.causal || int(k_idx) <= int(qi) + causal_shift)) {\n"
    "                        p_val = exp2(fma(my_s[(r0_q + t) * 16u + k_c], p.scale_log2, -smem_lse2[r0_q + t]));\n"
    "                        d_val = p_val * (my_dp[(r0_q + t) * 16u + k_c] - smem_d[r0_q + t]) * DS_SCALE;\n"
    "                    }\n"
    "                    pv[t] = half(p_val); dv[t] = half(d_val);\n"
    "                }\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            threadgroup half *my_ph = (threadgroup half *)my_s;\n"
    "            threadgroup half *my_dsh = (threadgroup half *)my_dp;\n"
    "            for (uint t = 0u; t < 8u; t++) {\n"
    "                my_ph[k_c * 16u + r0_q + t] = pv[t];\n"
    "                my_dsh[k_c * 16u + r0_q + t] = dv[t];\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            simdgroup_matrix<half, 8, 8> pt00, pt01, pt10, pt11, ds00, ds01, ds10, ds11, bm0, bm1;\n"
    "            simdgroup_load(pt00, my_ph, 16u); simdgroup_load(pt01, my_ph + 8u, 16u);\n"
    "            simdgroup_load(pt10, my_ph + 128u, 16u); simdgroup_load(pt11, my_ph + 136u, 16u);\n"
    "            simdgroup_load(ds00, my_dsh, 16u); simdgroup_load(ds01, my_dsh + 8u, 16u);\n"
    "            simdgroup_load(ds10, my_dsh + 128u, 16u); simdgroup_load(ds11, my_dsh + 136u, 16u);\n"
    "#define ACC_DKDV2(i) \\\n"
    "            simdgroup_load(bm0, smem_doh + (i) * 8u, LDH); \\\n"
    "            simdgroup_load(bm1, smem_doh + 8u * LDH + (i) * 8u, LDH); \\\n"
    "            simdgroup_multiply_accumulate(dva_##i, pt00, bm0, dva_##i); \\\n"
    "            simdgroup_multiply_accumulate(dva_##i, pt01, bm1, dva_##i); \\\n"
    "            simdgroup_multiply_accumulate(dvb_##i, pt10, bm0, dvb_##i); \\\n"
    "            simdgroup_multiply_accumulate(dvb_##i, pt11, bm1, dvb_##i); \\\n"
    "            simdgroup_load(bm0, smem_qh + (i) * 8u, LDH); \\\n"
    "            simdgroup_load(bm1, smem_qh + 8u * LDH + (i) * 8u, LDH); \\\n"
    "            simdgroup_multiply_accumulate(dka_##i, ds00, bm0, dka_##i); \\\n"
    "            simdgroup_multiply_accumulate(dka_##i, ds01, bm1, dka_##i); \\\n"
    "            simdgroup_multiply_accumulate(dkb_##i, ds10, bm0, dkb_##i); \\\n"
    "            simdgroup_multiply_accumulate(dkb_##i, ds11, bm1, dkb_##i);\n"
    "            FOR_D(ACC_DKDV2)\n"
    "#undef ACC_DKDV2\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    float dk_sc = p.scale * INV_DS_SCALE;\n"
    "#define ST_DKDV2(i) \\\n"
    "    store_sg_tile(dka_##i, my_s, dk_base, sg_k0, (i) * 8u, p.nkv, dk_sc, lid); \\\n"
    "    store_sg_tile(dkb_##i, my_s, dk_base, sg_k0 + 8u, (i) * 8u, p.nkv, dk_sc, lid); \\\n"
    "    store_sg_tile(dva_##i, my_s, dv_base, sg_k0, (i) * 8u, p.nkv, 1.0f, lid); \\\n"
    "    store_sg_tile(dvb_##i, my_s, dv_base, sg_k0 + 8u, (i) * 8u, p.nkv, 1.0f, lid);\n"
    "    FOR_D(ST_DKDV2)\n"
    "#undef ST_DKDV2\n"
    "}\n"
    "#elif FA_F16\n"
    "#define DK_NSG 4u\n"
    "#define DK_BC 32u\n"
    "#define DK_NTHR 128u\n"
    "kernel void sdpa_bwd_dkdv(\n"
    "    device const half *Q [[buffer(0)]],\n"
    "    device const half *K [[buffer(1)]],\n"
    "    device const half *V [[buffer(2)]],\n"
    "    device const half *dO [[buffer(3)]],\n"
    "    device const float *LSE [[buffer(4)]],\n"
    "    device const float *D_vec [[buffer(5)]],\n"
    "    device half *dK [[buffer(6)]],\n"
    "    device half *dV [[buffer(7)]],\n"
    "    constant SdpaP &p [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint kb = tgid / p.g_count;\n"
    "    uint g_rel = tgid - kb * p.g_count;\n"
    "    if (kb >= p.kv_blocks) return;\n"
    "    uint k0 = kb * DK_BC;\n"
    "    if (k0 >= p.nkv) return;\n"
    "    uint g = p.g_start + g_rel;\n"
    "    uint b = g / p.hkv;\n"
    "    uint hkv = g % p.hkv;\n"
    "    uint sg_k0 = k0 + uint(sg) * 8u;\n"
    "    device const half *k_base = K + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device const half *v_base = V + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device half *dk_base = dK + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device half *dv_base = dV + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    threadgroup half smem_qh[16u * LDH];\n"
    "    threadgroup half smem_doh[16u * LDH];\n"
    "    threadgroup float smem_sg[DK_NSG * 2u * SG_SCRATCH];\n"
    "    threadgroup float smem_lse2[16u];\n"
    "    threadgroup float smem_d[16u];\n"
    "    threadgroup float *my_s = smem_sg + uint(sg) * (2u * SG_SCRATCH);\n"
    "    threadgroup float *my_dp = my_s + SG_SCRATCH;\n"
    "#define DECL_KV(i) simdgroup_matrix<half, 8, 8> kt_##i; simdgroup_matrix<half, 8, 8> vt_##i;\n"
    "    FOR_D(DECL_KV)\n"
    "#undef DECL_KV\n"
    "    load_tile_h16_opt(k_base, smem_qh, k0, 16u, p.nkv, tid, DK_NTHR, p.aligned16);\n"
    "    load_tile_h16_opt(k_base, smem_doh, k0 + 16u, 16u, p.nkv, tid, DK_NTHR, p.aligned16);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup half *k_src = (sg < 2u) ? (smem_qh + uint(sg) * 8u * LDH)\n"
    "                                        : (smem_doh + uint(sg - 2u) * 8u * LDH);\n"
    "#define LOAD_KT_H(i) simdgroup_load(kt_##i, k_src + (i) * 8u, LDH, ulong2(0, 0), true);\n"
    "    FOR_D(LOAD_KT_H)\n"
    "#undef LOAD_KT_H\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    load_tile_h16_opt(v_base, smem_qh, k0, 16u, p.nkv, tid, DK_NTHR, p.aligned16);\n"
    "    load_tile_h16_opt(v_base, smem_doh, k0 + 16u, 16u, p.nkv, tid, DK_NTHR, p.aligned16);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup half *v_src = (sg < 2u) ? (smem_qh + uint(sg) * 8u * LDH)\n"
    "                                        : (smem_doh + uint(sg - 2u) * 8u * LDH);\n"
    "#define LOAD_VT_H(i) simdgroup_load(vt_##i, v_src + (i) * 8u, LDH, ulong2(0, 0), true);\n"
    "    FOR_D(LOAD_VT_H)\n"
    "#undef LOAD_VT_H\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#define INIT_DKDV(i) \\\n"
    "    simdgroup_matrix<float, 8, 8> dk_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \\\n"
    "    simdgroup_matrix<float, 8, 8> dv_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    FOR_D(INIT_DKDV)\n"
    "#undef INIT_DKDV\n"
    "    int causal_shift = int(p.nkv) - int(p.nq);\n"
    "    uint q_start = 0u;\n"
    "    if (p.causal) {\n"
    "        int qs = int(k0) - causal_shift;\n"
    "        q_start = (qs <= 0) ? 0u : min(p.nq, (uint(qs) & ~15u));\n"
    "    }\n"
    "    uint k_c = lid & 7u; uint grp = lid >> 3; uint r0_q = grp * 4u; uint k_idx = sg_k0 + k_c;\n"
    "    for (uint g_sub = 0u; g_sub < p.gqa; g_sub++) {\n"
    "        uint hq = hkv * p.gqa + g_sub;\n"
    "        uint h_rel = g_rel * p.gqa + g_sub;\n"
    "        device const half *q_base = Q + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "        device const half *do_base = dO + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "        device const float *lse_base = LSE + (ulong(b) * p.hq + hq) * p.nq;\n"
    "        device const float *d_base = D_vec + ulong(h_rel) * p.nq;\n"
    "        for (uint q0 = q_start; q0 < p.nq; q0 += 16u) {\n"
    "            load_tile_h16_opt(q_base, smem_qh, q0, 16u, p.nq, tid, DK_NTHR, p.aligned16);\n"
    "            load_tile_h16_opt(do_base, smem_doh, q0, 16u, p.nq, tid, DK_NTHR, p.aligned16);\n"
    "            if (tid < 16u) {\n"
    "                uint qi = q0 + tid;\n"
    "                smem_lse2[tid] = (qi < p.nq) ? (lse_base[qi] * LOG2E_F) : 0.0f;\n"
    "                smem_d[tid] = (qi < p.nq) ? d_base[qi] : 0.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> dp0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> dp1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<half, 8, 8> qa0, qa1, da0, da1;\n"
    "#define ACC_SDP_H(i) \\\n"
    "            simdgroup_load(qa0, smem_qh + (i) * 8u, LDH); \\\n"
    "            simdgroup_load(qa1, smem_qh + 8u * LDH + (i) * 8u, LDH); \\\n"
    "            simdgroup_multiply_accumulate(s0, qa0, kt_##i, s0); \\\n"
    "            simdgroup_multiply_accumulate(s1, qa1, kt_##i, s1); \\\n"
    "            simdgroup_load(da0, smem_doh + (i) * 8u, LDH); \\\n"
    "            simdgroup_load(da1, smem_doh + 8u * LDH + (i) * 8u, LDH); \\\n"
    "            simdgroup_multiply_accumulate(dp0, da0, vt_##i, dp0); \\\n"
    "            simdgroup_multiply_accumulate(dp1, da1, vt_##i, dp1);\n"
    "            FOR_D(ACC_SDP_H)\n"
    "#undef ACC_SDP_H\n"
    "            simdgroup_store(s0, my_s, LDS); simdgroup_store(s1, my_s + 8u * LDS, LDS);\n"
    "            simdgroup_store(dp0, my_dp, LDS); simdgroup_store(dp1, my_dp + 8u * LDS, LDS);\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            bool unmasked = (!p.causal || (int(sg_k0 + 7u) <= int(q0) + causal_shift)) &&\n"
    "                            (q0 + 16u <= p.nq) && (sg_k0 + 8u <= p.nkv);\n"
    "            float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;\n"
    "            float ds0_v = 0.0f, ds1_v = 0.0f, ds2_v = 0.0f, ds3_v = 0.0f;\n"
    "            if (unmasked) {\n"
    "                pv0 = exp2(fma(my_s[(r0_q + 0u) * LDS + k_c], p.scale_log2, -smem_lse2[r0_q + 0u]));\n"
    "                ds0_v = pv0 * (my_dp[(r0_q + 0u) * LDS + k_c] - smem_d[r0_q + 0u]) * DS_SCALE;\n"
    "                pv1 = exp2(fma(my_s[(r0_q + 1u) * LDS + k_c], p.scale_log2, -smem_lse2[r0_q + 1u]));\n"
    "                ds1_v = pv1 * (my_dp[(r0_q + 1u) * LDS + k_c] - smem_d[r0_q + 1u]) * DS_SCALE;\n"
    "                pv2 = exp2(fma(my_s[(r0_q + 2u) * LDS + k_c], p.scale_log2, -smem_lse2[r0_q + 2u]));\n"
    "                ds2_v = pv2 * (my_dp[(r0_q + 2u) * LDS + k_c] - smem_d[r0_q + 2u]) * DS_SCALE;\n"
    "                pv3 = exp2(fma(my_s[(r0_q + 3u) * LDS + k_c], p.scale_log2, -smem_lse2[r0_q + 3u]));\n"
    "                ds3_v = pv3 * (my_dp[(r0_q + 3u) * LDS + k_c] - smem_d[r0_q + 3u]) * DS_SCALE;\n"
    "            } else if (k_idx < p.nkv) {\n"
    "                for (uint t = 0u; t < 4u; t++) {\n"
    "                    uint qi = q0 + r0_q + t;\n"
    "                    if (qi < p.nq && (!p.causal || int(k_idx) <= int(qi) + causal_shift)) {\n"
    "                        float pv = exp2(fma(my_s[(r0_q + t) * LDS + k_c], p.scale_log2, -smem_lse2[r0_q + t]));\n"
    "                        float dv = pv * (my_dp[(r0_q + t) * LDS + k_c] - smem_d[r0_q + t]) * DS_SCALE;\n"
    "                        if (t == 0u) { pv0 = pv; ds0_v = dv; }\n"
    "                        else if (t == 1u) { pv1 = pv; ds1_v = dv; }\n"
    "                        else if (t == 2u) { pv2 = pv; ds2_v = dv; }\n"
    "                        else { pv3 = pv; ds3_v = dv; }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            threadgroup half *my_ph = (threadgroup half *)my_s;\n"
    "            threadgroup half *my_dsh = (threadgroup half *)my_dp;\n"
    "            my_ph[k_c * 16u + r0_q + 0u] = half(pv0);\n"
    "            my_ph[k_c * 16u + r0_q + 1u] = half(pv1);\n"
    "            my_ph[k_c * 16u + r0_q + 2u] = half(pv2);\n"
    "            my_ph[k_c * 16u + r0_q + 3u] = half(pv3);\n"
    "            my_dsh[k_c * 16u + r0_q + 0u] = half(ds0_v);\n"
    "            my_dsh[k_c * 16u + r0_q + 1u] = half(ds1_v);\n"
    "            my_dsh[k_c * 16u + r0_q + 2u] = half(ds2_v);\n"
    "            my_dsh[k_c * 16u + r0_q + 3u] = half(ds3_v);\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            simdgroup_matrix<half, 8, 8> pt0, pt1, dst0, dst1, bm0, bm1;\n"
    "            simdgroup_load(pt0, my_ph, 16u); simdgroup_load(pt1, my_ph + 8u, 16u);\n"
    "            simdgroup_load(dst0, my_dsh, 16u); simdgroup_load(dst1, my_dsh + 8u, 16u);\n"
    "#define ACC_DKDV_H(i) \\\n"
    "            simdgroup_load(bm0, smem_doh + (i) * 8u, LDH); \\\n"
    "            simdgroup_load(bm1, smem_doh + 8u * LDH + (i) * 8u, LDH); \\\n"
    "            simdgroup_multiply_accumulate(dv_##i, pt0, bm0, dv_##i); \\\n"
    "            simdgroup_multiply_accumulate(dv_##i, pt1, bm1, dv_##i); \\\n"
    "            simdgroup_load(bm0, smem_qh + (i) * 8u, LDH); \\\n"
    "            simdgroup_load(bm1, smem_qh + 8u * LDH + (i) * 8u, LDH); \\\n"
    "            simdgroup_multiply_accumulate(dk_##i, dst0, bm0, dk_##i); \\\n"
    "            simdgroup_multiply_accumulate(dk_##i, dst1, bm1, dk_##i);\n"
    "            FOR_D(ACC_DKDV_H)\n"
    "#undef ACC_DKDV_H\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    float dk_sc = p.scale * INV_DS_SCALE;\n"
    "#define STORE_DKDV_H(i) \\\n"
    "    store_sg_tile(dk_##i, my_s, dk_base, sg_k0, (i) * 8u, p.nkv, dk_sc, lid); \\\n"
    "    store_sg_tile(dv_##i, my_s, dv_base, sg_k0, (i) * 8u, p.nkv, 1.0f, lid);\n"
    "    FOR_D(STORE_DKDV_H)\n"
    "#undef STORE_DKDV_H\n"
    "}\n"
    "#else\n"
    "#if (FA_D == 128u)\n"
    "#define DK_NSG 2u\n"
    "#define DK_BC 16u\n"
    "#define DK_NTHR 64u\n"
    "#define DK_K_IN_SMEM 1\n"
    "#else\n"
    "#define DK_NSG 4u\n"
    "#define DK_BC 32u\n"
    "#define DK_NTHR 128u\n"
    "#define DK_K_IN_SMEM 0\n"
    "#endif\n"
    "\n"
    "kernel void sdpa_bwd_dkdv(\n"
    "    device const elem_t *Q [[buffer(0)]],\n"
    "    device const elem_t *K [[buffer(1)]],\n"
    "    device const elem_t *V [[buffer(2)]],\n"
    "    device const elem_t *dO [[buffer(3)]],\n"
    "    device const float *LSE [[buffer(4)]],\n"
    "    device const float *D_vec [[buffer(5)]],\n"
    "    device elem_t *dK [[buffer(6)]],\n"
    "    device elem_t *dV [[buffer(7)]],\n"
    "    constant SdpaP &p [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint kb = tgid / p.g_count;\n"
    "    uint g_rel = tgid - kb * p.g_count;\n"
    "    if (kb >= p.kv_blocks) return;\n"
    "    uint k0 = kb * DK_BC;\n"
    "    if (k0 >= p.nkv) return;\n"
    "    uint g = p.g_start + g_rel;\n"
    "    uint b = g / p.hkv;\n"
    "    uint hkv = g % p.hkv;\n"
    "    uint sg_k0 = k0 + uint(sg) * 8u;\n"
    "    device const elem_t *k_base = K + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device const elem_t *v_base = V + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device elem_t *dk_base = dK + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device elem_t *dv_base = dV + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "\n"
    "    threadgroup float smem_qf[16u * LDF];\n"
    "    threadgroup float smem_dof[16u * LDF];\n"
    "#if DK_K_IN_SMEM\n"
    "    threadgroup float smem_kt[FA_D * 20u];\n"
    "#endif\n"
    "    threadgroup float smem_sg[DK_NSG * 2u * SG_SCRATCH];\n"
    "    threadgroup float smem_lse2[16u];\n"
    "    threadgroup float smem_d[16u];\n"
    "    threadgroup float *my_s = smem_sg + uint(sg) * (2u * SG_SCRATCH);\n"
    "    threadgroup float *my_dp = my_s + SG_SCRATCH;\n"
    "\n"
    "#if DK_K_IN_SMEM\n"
    "#define DECL_V(i) simdgroup_matrix<float, 8, 8> vt_##i;\n"
    "    FOR_D(DECL_V)\n"
    "#undef DECL_V\n"
    "    load_tile_f32(k_base, smem_qf, k0, 16u, p.nkv, tid, DK_NTHR);\n"
    "    load_tile_f32(v_base, smem_dof, k0, 16u, p.nkv, tid, DK_NTHR);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint idx = tid; idx < FA_D * 16u; idx += DK_NTHR) {\n"
    "        uint d = idx >> 4;\n"
    "        uint r = idx & 15u;\n"
    "        smem_kt[d * 20u + r] = smem_qf[r * LDF + d];\n"
    "    }\n"
    "    threadgroup float *v_src = smem_dof + uint(sg) * 8u * LDF;\n"
    "#define LOAD_VT_F(i) simdgroup_load(vt_##i, v_src + (i) * 8u, LDF, ulong2(0, 0), true);\n"
    "    FOR_D(LOAD_VT_F)\n"
    "#undef LOAD_VT_F\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#else\n"
    "#define DECL_KVF(i) simdgroup_matrix<float, 8, 8> kt_##i; simdgroup_matrix<float, 8, 8> vt_##i;\n"
    "    FOR_D(DECL_KVF)\n"
    "#undef DECL_KVF\n"
    "    load_tile_f32(k_base, smem_qf, k0, 16u, p.nkv, tid, DK_NTHR);\n"
    "    load_tile_f32(k_base, smem_dof, k0 + 16u, 16u, p.nkv, tid, DK_NTHR);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup float *k_src = (sg < 2u) ? (smem_qf + uint(sg) * 8u * LDF)\n"
    "                                         : (smem_dof + uint(sg - 2u) * 8u * LDF);\n"
    "#define LOAD_KT_F(i) simdgroup_load(kt_##i, k_src + (i) * 8u, LDF, ulong2(0, 0), true);\n"
    "    FOR_D(LOAD_KT_F)\n"
    "#undef LOAD_KT_F\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    load_tile_f32(v_base, smem_qf, k0, 16u, p.nkv, tid, DK_NTHR);\n"
    "    load_tile_f32(v_base, smem_dof, k0 + 16u, 16u, p.nkv, tid, DK_NTHR);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup float *v_src = (sg < 2u) ? (smem_qf + uint(sg) * 8u * LDF)\n"
    "                                         : (smem_dof + uint(sg - 2u) * 8u * LDF);\n"
    "#define LOAD_VT_F2(i) simdgroup_load(vt_##i, v_src + (i) * 8u, LDF, ulong2(0, 0), true);\n"
    "    FOR_D(LOAD_VT_F2)\n"
    "#undef LOAD_VT_F2\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#endif\n"
    "\n"
    "#define INIT_DKDV(i) \\\n"
    "    simdgroup_matrix<float, 8, 8> dk_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \\\n"
    "    simdgroup_matrix<float, 8, 8> dv_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    FOR_D(INIT_DKDV)\n"
    "#undef INIT_DKDV\n"
    "\n"
    "    int causal_shift = int(p.nkv) - int(p.nq);\n"
    "    uint q_start = 0u;\n"
    "    if (p.causal) {\n"
    "        int qs = int(k0) - causal_shift;\n"
    "        q_start = (qs <= 0) ? 0u : min(p.nq, (uint(qs) & ~15u));\n"
    "    }\n"
    "    uint k_c = lid & 7u;\n"
    "    uint grp = lid >> 3;\n"
    "    uint r0_q = grp * 4u;\n"
    "    uint k_idx = sg_k0 + k_c;\n"
    "\n"
    "    for (uint g_sub = 0u; g_sub < p.gqa; g_sub++) {\n"
    "        uint hq = hkv * p.gqa + g_sub;\n"
    "        uint h_rel = g_rel * p.gqa + g_sub;\n"
    "        device const elem_t *q_base = Q + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "        device const elem_t *do_base = dO + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "        device const float *lse_base = LSE + (ulong(b) * p.hq + hq) * p.nq;\n"
    "        device const float *d_base = D_vec + ulong(h_rel) * p.nq;\n"
    "\n"
    "        for (uint q0 = q_start; q0 < p.nq; q0 += 16u) {\n"
    "            load_tile_f32(q_base, smem_qf, q0, 16u, p.nq, tid, DK_NTHR);\n"
    "            load_tile_f32(do_base, smem_dof, q0, 16u, p.nq, tid, DK_NTHR);\n"
    "            if (tid < 16u) {\n"
    "                uint qi = q0 + tid;\n"
    "                smem_lse2[tid] = (qi < p.nq) ? (lse_base[qi] * LOG2E_F) : 0.0f;\n"
    "                smem_d[tid] = (qi < p.nq) ? d_base[qi] : 0.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "            simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> dp0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_matrix<float, 8, 8> dp1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "#if DK_K_IN_SMEM\n"
    "            simdgroup_matrix<float, 8, 8> qa0, qa1, kt_tmp, da0, da1;\n"
    "#define ACC_SDP_KS(i) \\\n"
    "            simdgroup_load(kt_tmp, smem_kt + ((i) * 8u) * 20u + uint(sg) * 8u, 20u); \\\n"
    "            simdgroup_load(qa0, smem_qf + (i) * 8u, LDF); \\\n"
    "            simdgroup_load(qa1, smem_qf + 8u * LDF + (i) * 8u, LDF); \\\n"
    "            simdgroup_multiply_accumulate(s0, qa0, kt_tmp, s0); \\\n"
    "            simdgroup_multiply_accumulate(s1, qa1, kt_tmp, s1); \\\n"
    "            simdgroup_load(da0, smem_dof + (i) * 8u, LDF); \\\n"
    "            simdgroup_load(da1, smem_dof + 8u * LDF + (i) * 8u, LDF); \\\n"
    "            simdgroup_multiply_accumulate(dp0, da0, vt_##i, dp0); \\\n"
    "            simdgroup_multiply_accumulate(dp1, da1, vt_##i, dp1);\n"
    "            FOR_D(ACC_SDP_KS)\n"
    "#undef ACC_SDP_KS\n"
    "#else\n"
    "            simdgroup_matrix<float, 8, 8> qa0, qa1, da0, da1;\n"
    "#define ACC_SDP_F(i) \\\n"
    "            simdgroup_load(qa0, smem_qf + (i) * 8u, LDF); \\\n"
    "            simdgroup_load(qa1, smem_qf + 8u * LDF + (i) * 8u, LDF); \\\n"
    "            simdgroup_multiply_accumulate(s0, qa0, kt_##i, s0); \\\n"
    "            simdgroup_multiply_accumulate(s1, qa1, kt_##i, s1); \\\n"
    "            simdgroup_load(da0, smem_dof + (i) * 8u, LDF); \\\n"
    "            simdgroup_load(da1, smem_dof + 8u * LDF + (i) * 8u, LDF); \\\n"
    "            simdgroup_multiply_accumulate(dp0, da0, vt_##i, dp0); \\\n"
    "            simdgroup_multiply_accumulate(dp1, da1, vt_##i, dp1);\n"
    "            FOR_D(ACC_SDP_F)\n"
    "#undef ACC_SDP_F\n"
    "#endif\n"
    "            simdgroup_store(s0, my_s, LDS);\n"
    "            simdgroup_store(s1, my_s + 8u * LDS, LDS);\n"
    "            simdgroup_store(dp0, my_dp, LDS);\n"
    "            simdgroup_store(dp1, my_dp + 8u * LDS, LDS);\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "            float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;\n"
    "            float ds0_v = 0.0f, ds1_v = 0.0f, ds2_v = 0.0f, ds3_v = 0.0f;\n"
    "            if (k_idx < p.nkv) {\n"
    "                uint qi0 = q0 + r0_q;\n"
    "                if (qi0 < p.nq && (!p.causal || int(k_idx) <= int(qi0) + causal_shift)) {\n"
    "                    pv0 = exp2(my_s[(r0_q + 0u) * LDS + k_c] * p.scale_log2 - smem_lse2[r0_q + 0u]);\n"
    "                    ds0_v = pv0 * (my_dp[(r0_q + 0u) * LDS + k_c] - smem_d[r0_q + 0u]);\n"
    "                }\n"
    "                uint qi1 = qi0 + 1u;\n"
    "                if (qi1 < p.nq && (!p.causal || int(k_idx) <= int(qi1) + causal_shift)) {\n"
    "                    pv1 = exp2(my_s[(r0_q + 1u) * LDS + k_c] * p.scale_log2 - smem_lse2[r0_q + 1u]);\n"
    "                    ds1_v = pv1 * (my_dp[(r0_q + 1u) * LDS + k_c] - smem_d[r0_q + 1u]);\n"
    "                }\n"
    "                uint qi2 = qi0 + 2u;\n"
    "                if (qi2 < p.nq && (!p.causal || int(k_idx) <= int(qi2) + causal_shift)) {\n"
    "                    pv2 = exp2(my_s[(r0_q + 2u) * LDS + k_c] * p.scale_log2 - smem_lse2[r0_q + 2u]);\n"
    "                    ds2_v = pv2 * (my_dp[(r0_q + 2u) * LDS + k_c] - smem_d[r0_q + 2u]);\n"
    "                }\n"
    "                uint qi3 = qi0 + 3u;\n"
    "                if (qi3 < p.nq && (!p.causal || int(k_idx) <= int(qi3) + causal_shift)) {\n"
    "                    pv3 = exp2(my_s[(r0_q + 3u) * LDS + k_c] * p.scale_log2 - smem_lse2[r0_q + 3u]);\n"
    "                    ds3_v = pv3 * (my_dp[(r0_q + 3u) * LDS + k_c] - smem_d[r0_q + 3u]);\n"
    "                }\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            my_s[k_c * LDP + r0_q + 0u] = pv0;\n"
    "            my_s[k_c * LDP + r0_q + 1u] = pv1;\n"
    "            my_s[k_c * LDP + r0_q + 2u] = pv2;\n"
    "            my_s[k_c * LDP + r0_q + 3u] = pv3;\n"
    "            my_dp[k_c * LDP + r0_q + 0u] = ds0_v;\n"
    "            my_dp[k_c * LDP + r0_q + 1u] = ds1_v;\n"
    "            my_dp[k_c * LDP + r0_q + 2u] = ds2_v;\n"
    "            my_dp[k_c * LDP + r0_q + 3u] = ds3_v;\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "            simdgroup_matrix<float, 8, 8> pt0, pt1, dst0, dst1, bm0, bm1;\n"
    "            simdgroup_load(pt0, my_s, LDP);\n"
    "            simdgroup_load(pt1, my_s + 8u, LDP);\n"
    "            simdgroup_load(dst0, my_dp, LDP);\n"
    "            simdgroup_load(dst1, my_dp + 8u, LDP);\n"
    "#define ACC_DKDV(i) \\\n"
    "            simdgroup_load(bm0, smem_dof + (i) * 8u, LDF); \\\n"
    "            simdgroup_load(bm1, smem_dof + 8u * LDF + (i) * 8u, LDF); \\\n"
    "            simdgroup_multiply_accumulate(dv_##i, pt0, bm0, dv_##i); \\\n"
    "            simdgroup_multiply_accumulate(dv_##i, pt1, bm1, dv_##i); \\\n"
    "            simdgroup_load(bm0, smem_qf + (i) * 8u, LDF); \\\n"
    "            simdgroup_load(bm1, smem_qf + 8u * LDF + (i) * 8u, LDF); \\\n"
    "            simdgroup_multiply_accumulate(dk_##i, dst0, bm0, dk_##i); \\\n"
    "            simdgroup_multiply_accumulate(dk_##i, dst1, bm1, dk_##i);\n"
    "            FOR_D(ACC_DKDV)\n"
    "#undef ACC_DKDV\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "\n"
    "#define STORE_DKDV(i) \\\n"
    "    store_sg_tile(dk_##i, my_s, dk_base, sg_k0, (i) * 8u, p.nkv, p.scale, lid); \\\n"
    "    store_sg_tile(dv_##i, my_s, dv_base, sg_k0, (i) * 8u, p.nkv, 1.0f, lid);\n"
    "    FOR_D(STORE_DKDV)\n"
    "#undef STORE_DKDV\n"
    "}\n"
    "#endif\n"
    "\n"
    "// ======================================================================\n"
    "// Kernel C: FlashAttention-2 Backward Pass 3 (Q-Outer dQ, Zero Atomics)\n"
    "// FP16: 16 Q rows/sg (2x2 tiles/sg), causal-balanced grid, half x half -> f32.\n"
    "// FP32: NSG = 4 (128 threads), Br = 32 (8 Q rows/sg), Bc = 16.\n"
    "// ======================================================================\n"
    "#if FA_F16\n"
    "#if FA_D == 64u\n"
    "#define DQ_NSG 2u\n"
    "#define DQ_BR 32u\n"
    "#define DQ_NTHR 64u\n"
    "#else\n"
    "#define DQ_NSG 4u\n"
    "#define DQ_BR 64u\n"
    "#define DQ_NTHR 128u\n"
    "#endif\n"
    "kernel void sdpa_bwd_dq(\n"
    "    device const half *Q [[buffer(0)]],\n"
    "    device const half *K [[buffer(1)]],\n"
    "    device const half *V [[buffer(2)]],\n"
    "    device const half *dO [[buffer(3)]],\n"
    "    device const float *LSE [[buffer(4)]],\n"
    "    device const float *D_vec [[buffer(5)]],\n"
    "    device half *dQ [[buffer(6)]],\n"
    "    constant SdpaP &p [[buffer(7)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint total_h = p.g_count * p.gqa;\n"
    "    uint raw_qb = tgid / total_h;\n"
    "    uint h_rel = tgid - raw_qb * total_h;\n"
    "    if (raw_qb >= p.q_blocks) return;\n"
    "    uint qb = p.causal ? (p.q_blocks - 1u - raw_qb) : raw_qb;\n"
    "    uint q0 = qb * DQ_BR;\n"
    "    if (q0 >= p.nq) return;\n"
    "    uint g = p.g_start + (h_rel / p.gqa);\n"
    "    uint b = g / p.hkv;\n"
    "    uint hkv = g % p.hkv;\n"
    "    uint hq = hkv * p.gqa + (h_rel % p.gqa);\n"
    "    uint sg_q0 = q0 + uint(sg) * 16u;\n"
    "    device const half *q_base = Q + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "    device const half *k_base = K + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device const half *v_base = V + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device const half *do_base = dO + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "    device const float *lse_base = LSE + (ulong(b) * p.hq + hq) * p.nq;\n"
    "    device const float *d_base = D_vec + ulong(h_rel) * p.nq;\n"
    "    device half *dq_base = dQ + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "    threadgroup half smem_kh[16u * LDH];\n"
    "    threadgroup half smem_vh[16u * LDH];\n"
    "    threadgroup float smem_sg[DQ_NSG * 512u];\n"
    "    threadgroup float *my_s = smem_sg + uint(sg) * 512u;\n"
    "    threadgroup float *my_dp = my_s + 256u;\n"
    "#define DECL_Q2(i) \\\n"
    "    simdgroup_matrix<half, 8, 8> qta_##i; simdgroup_matrix<half, 8, 8> qtb_##i; \\\n"
    "    simdgroup_matrix<half, 8, 8> doa_##i; simdgroup_matrix<half, 8, 8> dob_##i; \\\n"
    "    simdgroup_matrix<float, 8, 8> dqa_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \\\n"
    "    simdgroup_matrix<float, 8, 8> dqb_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    FOR_D(DECL_Q2)\n"
    "#undef DECL_Q2\n"
    "    for (uint s0 = 0u; s0 < DQ_BR; s0 += 32u) {\n"
    "        load_tile_h16_opt(q_base, smem_kh, q0 + s0, 16u, p.nq, tid, DQ_NTHR, p.aligned16);\n"
    "        load_tile_h16_opt(q_base, smem_vh, q0 + s0 + 16u, 16u, p.nq, tid, DQ_NTHR, p.aligned16);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint sg_r = uint(sg) * 16u;\n"
    "        if (sg_r >= s0 && sg_r < s0 + 32u) {\n"
    "            uint rel = sg_r - s0;\n"
    "            threadgroup half *qs = (rel < 16u) ? (smem_kh + rel * LDH) : (smem_vh + (rel - 16u) * LDH);\n"
    "#define LD_Q2(i) \\\n"
    "            simdgroup_load(qta_##i, qs + (i) * 8u, LDH, ulong2(0, 0), true); \\\n"
    "            simdgroup_load(qtb_##i, qs + 8u * LDH + (i) * 8u, LDH, ulong2(0, 0), true);\n"
    "            FOR_D(LD_Q2)\n"
    "#undef LD_Q2\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint s0 = 0u; s0 < DQ_BR; s0 += 32u) {\n"
    "        load_tile_h16_opt(do_base, smem_kh, q0 + s0, 16u, p.nq, tid, DQ_NTHR, p.aligned16);\n"
    "        load_tile_h16_opt(do_base, smem_vh, q0 + s0 + 16u, 16u, p.nq, tid, DQ_NTHR, p.aligned16);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint sg_r = uint(sg) * 16u;\n"
    "        if (sg_r >= s0 && sg_r < s0 + 32u) {\n"
    "            uint rel = sg_r - s0;\n"
    "            threadgroup half *ds = (rel < 16u) ? (smem_kh + rel * LDH) : (smem_vh + (rel - 16u) * LDH);\n"
    "#define LD_DO2(i) \\\n"
    "            simdgroup_load(doa_##i, ds + (i) * 8u, LDH, ulong2(0, 0), true); \\\n"
    "            simdgroup_load(dob_##i, ds + 8u * LDH + (i) * 8u, LDH, ulong2(0, 0), true);\n"
    "            FOR_D(LD_DO2)\n"
    "#undef LD_DO2\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    uint q_c = lid & 15u; uint grp = lid >> 4; uint r0_k = grp * 8u; uint q_idx = sg_q0 + q_c;\n"
    "    float lse2_c = (q_idx < p.nq) ? (lse_base[q_idx] * LOG2E_F) : 0.0f;\n"
    "    float d_c = (q_idx < p.nq) ? d_base[q_idx] : 0.0f;\n"
    "    int causal_shift = int(p.nkv) - int(p.nq);\n"
    "    uint q_end = min(q0 + DQ_BR, p.nq);\n"
    "    uint k_limit = p.nkv;\n"
    "    if (p.causal) {\n"
    "        int last_v = int(q_end - 1u) + causal_shift + 1;\n"
    "        k_limit = (last_v <= 0) ? 0u : min(p.nkv, uint(last_v));\n"
    "    }\n"
    "    for (uint k0 = 0u; k0 < k_limit; k0 += 16u) {\n"
    "        load_tile_h16_opt(k_base, smem_kh, k0, 16u, p.nkv, tid, DQ_NTHR, p.aligned16);\n"
    "        load_tile_h16_opt(v_base, smem_vh, k0, 16u, p.nkv, tid, DQ_NTHR, p.aligned16);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        simdgroup_matrix<float, 8, 8> s00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> s01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> s10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> s11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> p00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> p01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> p10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> p11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<half, 8, 8> km0, km1, vm0, vm1;\n"
    "#define ACC_DQ2_SDP(i) \\\n"
    "        simdgroup_load(km0, smem_kh + (i) * 8u, LDH); \\\n"
    "        simdgroup_load(km1, smem_kh + 8u * LDH + (i) * 8u, LDH); \\\n"
    "        simdgroup_multiply_accumulate(s00, km0, qta_##i, s00); \\\n"
    "        simdgroup_multiply_accumulate(s01, km0, qtb_##i, s01); \\\n"
    "        simdgroup_multiply_accumulate(s10, km1, qta_##i, s10); \\\n"
    "        simdgroup_multiply_accumulate(s11, km1, qtb_##i, s11); \\\n"
    "        simdgroup_load(vm0, smem_vh + (i) * 8u, LDH); \\\n"
    "        simdgroup_load(vm1, smem_vh + 8u * LDH + (i) * 8u, LDH); \\\n"
    "        simdgroup_multiply_accumulate(p00, vm0, doa_##i, p00); \\\n"
    "        simdgroup_multiply_accumulate(p01, vm0, dob_##i, p01); \\\n"
    "        simdgroup_multiply_accumulate(p10, vm1, doa_##i, p10); \\\n"
    "        simdgroup_multiply_accumulate(p11, vm1, dob_##i, p11);\n"
    "        FOR_D(ACC_DQ2_SDP)\n"
    "#undef ACC_DQ2_SDP\n"
    "        simdgroup_store(s00, my_s, 16u); simdgroup_store(s01, my_s + 8u, 16u);\n"
    "        simdgroup_store(s10, my_s + 128u, 16u); simdgroup_store(s11, my_s + 136u, 16u);\n"
    "        simdgroup_store(p00, my_dp, 16u); simdgroup_store(p01, my_dp + 8u, 16u);\n"
    "        simdgroup_store(p10, my_dp + 128u, 16u); simdgroup_store(p11, my_dp + 136u, 16u);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        bool unmasked = (!p.causal || (int(k0 + 15u) <= int(sg_q0) + causal_shift)) &&\n"
    "                        (k0 + 16u <= p.nkv) && (sg_q0 + 16u <= p.nq);\n"
    "        half ds_v[8];\n"
    "        if (unmasked) {\n"
    "            for (uint t = 0u; t < 8u; t++) {\n"
    "                float pv = exp2(fma(my_s[(r0_k + t) * 16u + q_c], p.scale_log2, -lse2_c));\n"
    "                ds_v[t] = half(pv * (my_dp[(r0_k + t) * 16u + q_c] - d_c) * DS_SCALE);\n"
    "            }\n"
    "        } else {\n"
    "            for (uint t = 0u; t < 8u; t++) {\n"
    "                uint ki = k0 + r0_k + t;\n"
    "                float dv = 0.0f;\n"
    "                if (q_idx < p.nq && ki < p.nkv && (!p.causal || int(ki) <= int(q_idx) + causal_shift)) {\n"
    "                    float pv = exp2(fma(my_s[(r0_k + t) * 16u + q_c], p.scale_log2, -lse2_c));\n"
    "                    dv = pv * (my_dp[(r0_k + t) * 16u + q_c] - d_c) * DS_SCALE;\n"
    "                }\n"
    "                ds_v[t] = half(dv);\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        threadgroup half *my_dsh = (threadgroup half *)my_s;\n"
    "        for (uint t = 0u; t < 8u; t++) my_dsh[q_c * 16u + r0_k + t] = ds_v[t];\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        simdgroup_matrix<half, 8, 8> d00, d01, d10, d11;\n"
    "        simdgroup_load(d00, my_dsh, 16u); simdgroup_load(d01, my_dsh + 8u, 16u);\n"
    "        simdgroup_load(d10, my_dsh + 128u, 16u); simdgroup_load(d11, my_dsh + 136u, 16u);\n"
    "#define ACC_DQ2(i) \\\n"
    "        simdgroup_load(km0, smem_kh + (i) * 8u, LDH); \\\n"
    "        simdgroup_load(km1, smem_kh + 8u * LDH + (i) * 8u, LDH); \\\n"
    "        simdgroup_multiply_accumulate(dqa_##i, d00, km0, dqa_##i); \\\n"
    "        simdgroup_multiply_accumulate(dqa_##i, d01, km1, dqa_##i); \\\n"
    "        simdgroup_multiply_accumulate(dqb_##i, d10, km0, dqb_##i); \\\n"
    "        simdgroup_multiply_accumulate(dqb_##i, d11, km1, dqb_##i);\n"
    "        FOR_D(ACC_DQ2)\n"
    "#undef ACC_DQ2\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    float dq_sc = p.scale * INV_DS_SCALE;\n"
    "#define STORE_DQ2(i) \\\n"
    "    store_sg_tile(dqa_##i, my_s, dq_base, sg_q0, (i) * 8u, p.nq, dq_sc, lid); \\\n"
    "    store_sg_tile(dqb_##i, my_s, dq_base, sg_q0 + 8u, (i) * 8u, p.nq, dq_sc, lid);\n"
    "    FOR_D(STORE_DQ2)\n"
    "#undef STORE_DQ2\n"
    "}\n"
    "#else\n"
    "kernel void sdpa_bwd_dq(\n"
    "    device const elem_t *Q [[buffer(0)]],\n"
    "    device const elem_t *K [[buffer(1)]],\n"
    "    device const elem_t *V [[buffer(2)]],\n"
    "    device const elem_t *dO [[buffer(3)]],\n"
    "    device const float *LSE [[buffer(4)]],\n"
    "    device const float *D_vec [[buffer(5)]],\n"
    "    device elem_t *dQ [[buffer(6)]],\n"
    "    constant SdpaP &p [[buffer(7)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint total_h = p.g_count * p.gqa;\n"
    "    uint raw_qb = tgid / total_h;\n"
    "    uint h_rel = tgid - raw_qb * total_h;\n"
    "    if (raw_qb >= p.q_blocks) return;\n"
    "    uint qb = p.causal ? (p.q_blocks - 1u - raw_qb) : raw_qb;\n"
    "    uint q0 = qb * 32u;\n"
    "    if (q0 >= p.nq) return;\n"
    "    uint g = p.g_start + (h_rel / p.gqa);\n"
    "    uint g_sub = h_rel % p.gqa;\n"
    "    uint b = g / p.hkv;\n"
    "    uint hkv = g % p.hkv;\n"
    "    uint hq = hkv * p.gqa + g_sub;\n"
    "    uint sg_q0 = q0 + uint(sg) * 8u;\n"
    "    device const elem_t *q_base = Q + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "    device const elem_t *k_base = K + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device const elem_t *v_base = V + ((ulong(b) * p.hkv + hkv) * p.nkv) * FA_D;\n"
    "    device const elem_t *do_base = dO + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "    device const float *lse_base = LSE + (ulong(b) * p.hq + hq) * p.nq;\n"
    "    device const float *d_base = D_vec + ulong(h_rel) * p.nq;\n"
    "    device elem_t *dq_base = dQ + ((ulong(b) * p.hq + hq) * p.nq) * FA_D;\n"
    "\n"
    "    threadgroup float smem_kf[16u * LDF];\n"
    "    threadgroup float smem_vf[16u * LDF];\n"
    "    threadgroup float smem_sg[4u * 2u * SG_SCRATCH];\n"
    "    threadgroup float *my_s = smem_sg + uint(sg) * (2u * SG_SCRATCH);\n"
    "    threadgroup float *my_dp = my_s + SG_SCRATCH;\n"
    "\n"
    "#define DECL_QT_DQ(i) simdgroup_matrix<float, 8, 8> qt_##i;\n"
    "    FOR_D(DECL_QT_DQ)\n"
    "#undef DECL_QT_DQ\n"
    "#define DECL_DOT(i) simdgroup_matrix<float, 8, 8> dot_##i;\n"
    "    FOR_D(DECL_DOT)\n"
    "#undef DECL_DOT\n"
    "\n"
    "    load_tile_f32(q_base, smem_kf, q0, 16u, p.nq, tid, 128u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg < 2u) {\n"
    "        threadgroup float *qs = smem_kf + uint(sg) * 8u * LDF;\n"
    "#define LD_Q0(i) simdgroup_load(qt_##i, qs + (i) * 8u, LDF, ulong2(0, 0), true);\n"
    "        FOR_D(LD_Q0)\n"
    "#undef LD_Q0\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    load_tile_f32(q_base, smem_kf, q0 + 16u, 16u, p.nq, tid, 128u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg >= 2u) {\n"
    "        threadgroup float *qs = smem_kf + uint(sg - 2u) * 8u * LDF;\n"
    "#define LD_Q1(i) simdgroup_load(qt_##i, qs + (i) * 8u, LDF, ulong2(0, 0), true);\n"
    "        FOR_D(LD_Q1)\n"
    "#undef LD_Q1\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    load_tile_f32(do_base, smem_vf, q0, 16u, p.nq, tid, 128u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg < 2u) {\n"
    "        threadgroup float *ds = smem_vf + uint(sg) * 8u * LDF;\n"
    "#define LD_DO0F(i) simdgroup_load(dot_##i, ds + (i) * 8u, LDF, ulong2(0, 0), true);\n"
    "        FOR_D(LD_DO0F)\n"
    "#undef LD_DO0F\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    load_tile_f32(do_base, smem_vf, q0 + 16u, 16u, p.nq, tid, 128u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg >= 2u) {\n"
    "        threadgroup float *ds = smem_vf + uint(sg - 2u) * 8u * LDF;\n"
    "#define LD_DO1F(i) simdgroup_load(dot_##i, ds + (i) * 8u, LDF, ulong2(0, 0), true);\n"
    "        FOR_D(LD_DO1F)\n"
    "#undef LD_DO1F\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "#define INIT_DQ(i) simdgroup_matrix<float, 8, 8> dq_##i = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    FOR_D(INIT_DQ)\n"
    "#undef INIT_DQ\n"
    "\n"
    "    uint q_c = lid & 7u;\n"
    "    uint grp = lid >> 3;\n"
    "    uint r0_k = grp * 4u;\n"
    "    uint q_idx = sg_q0 + q_c;\n"
    "    float lse2_c = (q_idx < p.nq) ? (lse_base[q_idx] * LOG2E_F) : 0.0f;\n"
    "    float d_c = (q_idx < p.nq) ? d_base[q_idx] : 0.0f;\n"
    "    int causal_shift = int(p.nkv) - int(p.nq);\n"
    "    uint q_end = min(q0 + 32u, p.nq);\n"
    "    uint k_limit = p.nkv;\n"
    "    if (p.causal) {\n"
    "        int last_v = int(q_end - 1u) + causal_shift + 1;\n"
    "        k_limit = (last_v <= 0) ? 0u : min(p.nkv, uint(last_v));\n"
    "    }\n"
    "\n"
    "    for (uint k0 = 0u; k0 < k_limit; k0 += 16u) {\n"
    "        load_tile_f32(k_base, smem_kf, k0, 16u, p.nkv, tid, 128u);\n"
    "        load_tile_f32(v_base, smem_vf, k0, 16u, p.nkv, tid, 128u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> dp0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> dp1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> km0, km1, vm0, vm1;\n"
    "#define ACC_DQ_SDP(i) \\\n"
    "        simdgroup_load(km0, smem_kf + (i) * 8u, LDF); \\\n"
    "        simdgroup_load(km1, smem_kf + 8u * LDF + (i) * 8u, LDF); \\\n"
    "        simdgroup_multiply_accumulate(s0, km0, qt_##i, s0); \\\n"
    "        simdgroup_multiply_accumulate(s1, km1, qt_##i, s1); \\\n"
    "        simdgroup_load(vm0, smem_vf + (i) * 8u, LDF); \\\n"
    "        simdgroup_load(vm1, smem_vf + 8u * LDF + (i) * 8u, LDF); \\\n"
    "        simdgroup_multiply_accumulate(dp0, vm0, dot_##i, dp0); \\\n"
    "        simdgroup_multiply_accumulate(dp1, vm1, dot_##i, dp1);\n"
    "        FOR_D(ACC_DQ_SDP)\n"
    "#undef ACC_DQ_SDP\n"
    "        simdgroup_store(s0, my_s, LDS);\n"
    "        simdgroup_store(s1, my_s + 8u * LDS, LDS);\n"
    "        simdgroup_store(dp0, my_dp, LDS);\n"
    "        simdgroup_store(dp1, my_dp + 8u * LDS, LDS);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        float ds0_v = 0.0f, ds1_v = 0.0f, ds2_v = 0.0f, ds3_v = 0.0f;\n"
    "        if (q_idx < p.nq) {\n"
    "            uint kj0 = k0 + r0_k;\n"
    "            if (kj0 < p.nkv && (!p.causal || int(kj0) <= int(q_idx) + causal_shift)) {\n"
    "                float pv = exp2(my_s[(r0_k + 0u) * LDS + q_c] * p.scale_log2 - lse2_c);\n"
    "                ds0_v = pv * (my_dp[(r0_k + 0u) * LDS + q_c] - d_c);\n"
    "            }\n"
    "            uint kj1 = kj0 + 1u;\n"
    "            if (kj1 < p.nkv && (!p.causal || int(kj1) <= int(q_idx) + causal_shift)) {\n"
    "                float pv = exp2(my_s[(r0_k + 1u) * LDS + q_c] * p.scale_log2 - lse2_c);\n"
    "                ds1_v = pv * (my_dp[(r0_k + 1u) * LDS + q_c] - d_c);\n"
    "            }\n"
    "            uint kj2 = kj0 + 2u;\n"
    "            if (kj2 < p.nkv && (!p.causal || int(kj2) <= int(q_idx) + causal_shift)) {\n"
    "                float pv = exp2(my_s[(r0_k + 2u) * LDS + q_c] * p.scale_log2 - lse2_c);\n"
    "                ds2_v = pv * (my_dp[(r0_k + 2u) * LDS + q_c] - d_c);\n"
    "            }\n"
    "            uint kj3 = kj0 + 3u;\n"
    "            if (kj3 < p.nkv && (!p.causal || int(kj3) <= int(q_idx) + causal_shift)) {\n"
    "                float pv = exp2(my_s[(r0_k + 3u) * LDS + q_c] * p.scale_log2 - lse2_c);\n"
    "                ds3_v = pv * (my_dp[(r0_k + 3u) * LDS + q_c] - d_c);\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        my_s[q_c * LDP + r0_k + 0u] = ds0_v;\n"
    "        my_s[q_c * LDP + r0_k + 1u] = ds1_v;\n"
    "        my_s[q_c * LDP + r0_k + 2u] = ds2_v;\n"
    "        my_s[q_c * LDP + r0_k + 3u] = ds3_v;\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_matrix<float, 8, 8> ds0, ds1;\n"
    "        simdgroup_load(ds0, my_s, LDP);\n"
    "        simdgroup_load(ds1, my_s + 8u, LDP);\n"
    "#define ACC_DQ(i) \\\n"
    "        simdgroup_load(km0, smem_kf + (i) * 8u, LDF); \\\n"
    "        simdgroup_load(km1, smem_kf + 8u * LDF + (i) * 8u, LDF); \\\n"
    "        simdgroup_multiply_accumulate(dq_##i, ds0, km0, dq_##i); \\\n"
    "        simdgroup_multiply_accumulate(dq_##i, ds1, km1, dq_##i);\n"
    "        FOR_D(ACC_DQ)\n"
    "#undef ACC_DQ\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "#define STORE_DQ(i) \\\n"
    "    store_sg_tile(dq_##i, my_s, dq_base, sg_q0, (i) * 8u, p.nq, p.scale, lid);\n"
    "    FOR_D(STORE_DQ)\n"
    "#undef STORE_DQ\n"
    "}\n"
    "#endif\n";
    return [hdr stringByAppendingString:body];
}

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Pipeline Table (Full Cleanup on Partial-Init Error)
// ---------------------------------------------------------------------------

typedef struct train_sdpa_pso_set {
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> fwd_lse;
    id<MTLComputePipelineState> bwd_dkdv;
    id<MTLComputePipelineState> bwd_dq;
} train_sdpa_pso_set;

typedef struct train_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> common_lib;
    id<MTLComputePipelineState> xent_f16_vec8;
    id<MTLComputePipelineState> xent_f32_vec4;
    id<MTLComputePipelineState> xent_gen;
    id<MTLComputePipelineState> xent_summary;
    id<MTLComputePipelineState> gnorm_part_multi;
    id<MTLComputePipelineState> gnorm_finalize;
    id<MTLComputePipelineState> adamw_f32;
    id<MTLComputePipelineState> adamw_f16;
    id<MTLComputePipelineState> adamw_multi_f32;
    id<MTLComputePipelineState> adamw_multi_f16;
    id<MTLComputePipelineState> rms_bwd_1vec_f16;
    id<MTLComputePipelineState> rms_bwd_4vec_f16;
    id<MTLComputePipelineState> rms_bwd_1vec_f32;
    id<MTLComputePipelineState> rms_bwd_gen;
    id<MTLComputePipelineState> rms_bwd_dw_reduce;
    id<MTLComputePipelineState> rms_bwd_dw_reduce_f4;
    id<MTLComputePipelineState> swiglu_bwd_f16_vec8;
    id<MTLComputePipelineState> swiglu_bwd_f16_vec4;
    id<MTLComputePipelineState> swiglu_bwd_f32;
    id<MTLComputePipelineState> swiglu_bwd_gen;
    id<MTLComputePipelineState> sdpa_bwd_dvec_f16;
    id<MTLComputePipelineState> sdpa_bwd_dvec_f32;
    // Indexed by [d == 128 ? 1 : 0][dtype == F16 ? 1 : 0]
    train_sdpa_pso_set sdpa[2][2];
    struct train_gpu_cache *next;
} train_gpu_cache;

static pthread_mutex_t g_train_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static train_gpu_cache *g_train_cache_head = NULL;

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
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "Metal pipeline %s failed: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static void clear_gpu_cache_node(train_gpu_cache *node)
{
    node->dev = nil;
    node->common_lib = nil;
    node->xent_f16_vec8 = nil;
    node->xent_f32_vec4 = nil;
    node->xent_gen = nil;
    node->xent_summary = nil;
    node->gnorm_part_multi = nil;
    node->gnorm_finalize = nil;
    node->adamw_f32 = nil;
    node->adamw_f16 = nil;
    node->adamw_multi_f32 = nil;
    node->adamw_multi_f16 = nil;
    node->rms_bwd_1vec_f16 = nil;
    node->rms_bwd_4vec_f16 = nil;
    node->rms_bwd_1vec_f32 = nil;
    node->rms_bwd_gen = nil;
    node->rms_bwd_dw_reduce = nil;
    node->rms_bwd_dw_reduce_f4 = nil;
    node->swiglu_bwd_f16_vec8 = nil;
    node->swiglu_bwd_f16_vec4 = nil;
    node->swiglu_bwd_f32 = nil;
    node->swiglu_bwd_gen = nil;
    node->sdpa_bwd_dvec_f16 = nil;
    node->sdpa_bwd_dvec_f32 = nil;
    for (int di = 0; di < 2; di++) {
        for (int ti = 0; ti < 2; ti++) {
            node->sdpa[di][ti].lib = nil;
            node->sdpa[di][ti].fwd_lse = nil;
            node->sdpa[di][ti].bwd_dkdv = nil;
            node->sdpa[di][ti].bwd_dq = nil;
        }
    }
}

static train_gpu_cache *get_gpu_cache(id<MTLDevice> dev, char *msg,
                                      size_t msg_sz)
{
    pthread_mutex_lock(&g_train_cache_lock);
    for (train_gpu_cache *c = g_train_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_train_cache_lock);
            return c;
        }
    }

    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:train_common_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal training shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_train_cache_lock);
        return NULL;
    }

    train_gpu_cache *node = calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory for GPU training cache");
        pthread_mutex_unlock(&g_train_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->common_lib = lib;

    int ok = 1;
#define LOAD_PSO(field, fn_name)                                               \
    do {                                                                       \
        if (ok) {                                                              \
            node->field = make_pso(dev, lib, @(fn_name), msg, msg_sz);         \
            if (node->field == nil) {                                          \
                ok = 0;                                                        \
            }                                                                  \
        }                                                                      \
    } while (0)

    LOAD_PSO(xent_f16_vec8, "xent_f16_vec8");
    LOAD_PSO(xent_f32_vec4, "xent_f32_vec4");
    LOAD_PSO(xent_gen, "xent_gen");
    LOAD_PSO(xent_summary, "xent_summary");
    LOAD_PSO(gnorm_part_multi, "gnorm_part_multi");
    LOAD_PSO(gnorm_finalize, "gnorm_finalize");
    LOAD_PSO(adamw_f32, "adamw_f32");
    LOAD_PSO(adamw_f16, "adamw_f16");
    LOAD_PSO(adamw_multi_f32, "adamw_multi_f32");
    LOAD_PSO(adamw_multi_f16, "adamw_multi_f16");
    LOAD_PSO(rms_bwd_1vec_f16, "rmsnorm_bwd_1vec_f16");
    LOAD_PSO(rms_bwd_4vec_f16, "rmsnorm_bwd_4vec_f16");
    LOAD_PSO(rms_bwd_1vec_f32, "rmsnorm_bwd_1vec_f32");
    LOAD_PSO(rms_bwd_gen, "rmsnorm_bwd_gen");
    LOAD_PSO(rms_bwd_dw_reduce, "rmsnorm_bwd_dw_reduce");
    LOAD_PSO(rms_bwd_dw_reduce_f4, "rmsnorm_bwd_dw_reduce_f4");
    LOAD_PSO(swiglu_bwd_f16_vec8, "swiglu_bwd_f16_vec8");
    LOAD_PSO(swiglu_bwd_f16_vec4, "swiglu_bwd_f16_vec4");
    LOAD_PSO(swiglu_bwd_f32, "swiglu_bwd_f32");
    LOAD_PSO(swiglu_bwd_gen, "swiglu_bwd_gen");
    LOAD_PSO(sdpa_bwd_dvec_f16, "sdpa_bwd_dvec_f16");
    LOAD_PSO(sdpa_bwd_dvec_f32, "sdpa_bwd_dvec_f32");
#undef LOAD_PSO

    const uint32_t dims[2] = {64u, 128u};
    for (int di = 0; di < 2 && ok; di++) {
        for (int ti = 0; ti < 2 && ok; ti++) {
            NSError *serr = nil;
            id<MTLLibrary> slib = [dev
                newLibraryWithSource:train_sdpa_metal_source(dims[di], ti)
                             options:opts
                               error:&serr];
            if (slib == nil) {
                if (msg != NULL && msg_sz > 0u) {
                    snprintf(msg, msg_sz,
                             "Metal SDPA training shader compile failed: %s",
                             serr != nil ? serr.localizedDescription.UTF8String
                                         : "unknown");
                }
                ok = 0;
                break;
            }
            node->sdpa[di][ti].lib = slib;
            node->sdpa[di][ti].fwd_lse =
                make_pso(dev, slib, @"sdpa_fwd_lse", msg, msg_sz);
            node->sdpa[di][ti].bwd_dkdv =
                make_pso(dev, slib, @"sdpa_bwd_dkdv", msg, msg_sz);
            node->sdpa[di][ti].bwd_dq =
                make_pso(dev, slib, @"sdpa_bwd_dq", msg, msg_sz);
            if (node->sdpa[di][ti].fwd_lse == nil ||
                node->sdpa[di][ti].bwd_dkdv == nil ||
                node->sdpa[di][ti].bwd_dq == nil) {
                ok = 0;
            }
        }
    }

    if (!ok) {
        clear_gpu_cache_node(node);
        free(node);
        pthread_mutex_unlock(&g_train_cache_lock);
        return NULL;
    }

    node->next = g_train_cache_head;
    g_train_cache_head = node;
    pthread_mutex_unlock(&g_train_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler, Zero Races)
// ---------------------------------------------------------------------------

@interface BmTrainScratch : NSObject
@property(nonatomic, strong) id<MTLBuffer> privBuf;
@property(nonatomic, strong) id<MTLBuffer> sharedMetaBuf;
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmTrainScratch
@end

@interface BmTrainScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmTrainScratch *> *_slots;
}
- (instancetype)init;
- (BmTrainScratch *)borrowForDevice:(id<MTLDevice>)dev
                          privBytes:(size_t)privBytes
                          metaBytes:(size_t)metaBytes;
- (void)recycle:(BmTrainScratch *)sc;
@end

@implementation BmTrainScratchPool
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

- (BmTrainScratch *)borrowForDevice:(id<MTLDevice>)dev
                          privBytes:(size_t)privBytes
                          metaBytes:(size_t)metaBytes
{
    BmTrainScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmTrainScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmTrainScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    if (privBytes > 0u &&
        (sc.privBuf == nil || sc.privBuf.length < privBytes)) {
        sc.privBuf = [dev newBufferWithLength:privBytes
                                      options:MTLResourceStorageModePrivate];
        if (sc.privBuf == nil) {
            return nil;
        }
    }
    if (metaBytes > 0u &&
        (sc.sharedMetaBuf == nil || sc.sharedMetaBuf.length < metaBytes)) {
        sc.sharedMetaBuf =
            [dev newBufferWithLength:metaBytes
                             options:MTLResourceStorageModeShared];
        if (sc.sharedMetaBuf == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmTrainScratch *)sc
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
// bm_gpu_train Handle & Adaptive Whole-Machine Split State
// ---------------------------------------------------------------------------

typedef struct train_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
} train_hetero_track;

struct bm_gpu_train {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    bm_train_mode mode;
    float pinned_split;

    train_gpu_cache *cache;
    BmTrainScratch *exec_scratch;
    BmTrainScratchPool *encode_pool;

    id<MTLBuffer> dummy_buf;       // 64B private/shared placeholder
    id<MTLBuffer> scalar_out_buf;  // 64B shared summary/norm output
    id<MTLBuffer> hetero_dw_gpu;   // float[dim] shared partial dw for hetero

    // 0=xent, 1=adamw, 2=gnorm, 3=sdpa_fwd, 4=sdpa_bwd, 5=rmsnorm, 6=swiglu
    train_hetero_track track[7];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_train_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static train_gpu_cache *lazy_cache_build(bm_gpu_train *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    train_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_train_build_lock);
    if (c->cache == NULL) {
        train_gpu_cache *built = get_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    train_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_train_build_lock);
    return out;
}

static train_gpu_cache *lazy_cache_get(const bm_gpu_train *ctx_in)
{
    return lazy_cache_build((bm_gpu_train *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_train *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + TRAIN_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status ensure_exec_scratch_locked(bm_gpu_train *eng, size_t priv_b,
                                            size_t meta_b)
{
    if (eng->exec_scratch == nil) {
        eng->exec_scratch = [[BmTrainScratch alloc] init];
    }
    BmTrainScratch *sc = eng->exec_scratch;
    if (priv_b > 0u && (sc.privBuf == nil || sc.privBuf.length < priv_b)) {
        sc.privBuf = [eng->dev newBufferWithLength:priv_b
                                           options:MTLResourceStorageModePrivate];
        if (sc.privBuf == nil) {
            return BM_ERR_METAL;
        }
    }
    if (meta_b > 0u &&
        (sc.sharedMetaBuf == nil || sc.sharedMetaBuf.length < meta_b)) {
        sc.sharedMetaBuf =
            [eng->dev newBufferWithLength:meta_b
                                  options:MTLResourceStorageModeShared];
        if (sc.sharedMetaBuf == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static bm_status ensure_hetero_dw_locked(bm_gpu_train *eng, size_t bytes)
{
    if (eng->hetero_dw_gpu == nil || eng->hetero_dw_gpu.length < bytes) {
        eng->hetero_dw_gpu =
            [eng->dev newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
        if (eng->hetero_dw_gpu == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_train *eng,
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
    return wait_event_spin(eng, sig);
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * TRAIN_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = TRAIN_HETERO_RATE_WEIGHT * cur +
                (1.0 - TRAIN_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > TRAIN_HETERO_OH_CAP_NS) {
        return;
    }
    double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / TRAIN_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = TRAIN_HETERO_RATE_WEIGHT * cur +
                (1.0 - TRAIN_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static double default_hetero_frac(int kind, uint64_t total)
{
    switch (kind) {
    case 0:
        return 0.78; // xent
    case 1: {
        // Unified-memory L2/SLC CPU budget (~2.2M params ~= 62 MB total R/W
        // traffic stays L2+SLC resident so CPU adds net bandwidth without
        // contending for GPU LPDDR5X channels).
        if (total > 8388608u) {
            double f = 1.0 - 2200000.0 / (double)total;
            if (f < 0.75) {
                f = 0.75;
            }
            if (f > 0.95) {
                f = 0.95;
            }
            return f;
        }
        return 0.75;
    }
    case 2:
        return 0.70; // grad_norm
    case 3:
    case 4:
        return 0.85; // sdpa fwd/bwd
    case 5:
        return 0.78; // rmsnorm bwd
    default:
        return 0.80; // swiglu bwd
    }
}

static uint64_t choose_split_count(const bm_gpu_train *eng, int kind,
                                   uint64_t key, uint64_t total,
                                   uint64_t align_step)
{
    double frac = (eng->pinned_split > 0.0f)
                      ? (double)eng->pinned_split
                      : ((eng->track[kind].key == key &&
                          eng->track[kind].gpu_frac > 0.0)
                             ? eng->track[kind].gpu_frac
                             : default_hetero_frac(kind, total));
    uint64_t g = (uint64_t)llround(frac * (double)total);
    if (align_step > 1u && total >= 2u * align_step) {
        g = ((g + align_step / 2u) / align_step) * align_step;
    }
    if (g < 1u) {
        g = 1u;
    }
    if (g >= total) {
        g = total - 1u;
    }
    return g;
}

static void record_hetero_timing(bm_gpu_train *eng, int kind, uint64_t key,
                                 uint64_t total, uint64_t gpu_n, uint64_t cpu_n,
                                 int had_ts, id<MTLCommandBuffer> cb,
                                 uint64_t t_commit, uint64_t t_cpu0,
                                 uint64_t t_cpu1, uint64_t t_wake,
                                 double *gpu_ns_out)
{
    train_hetero_track *tr = &eng->track[kind];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_frac = default_hetero_frac(kind, total);
    }
    if (had_ts) {
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        if (ge > gs && gs > 0.0) {
            uint64_t gs_ns = host_sec_ns(gs);
            uint64_t ge_ns = host_sec_ns(ge);
            uint64_t g_dur = ge_ns > gs_ns ? (ge_ns - gs_ns) : 0ull;
            if (gpu_ns_out != NULL) {
                *gpu_ns_out = (double)g_dur;
            }
            if (tr->calls >= 1u && g_dur > 0ull) {
                update_rate(&tr->gpu_rate, (double)gpu_n, g_dur);
                if (gs_ns > t_commit) {
                    update_latency(&tr->gpu_launch_ns, gs_ns - t_commit);
                }
                if (t_wake > ge_ns && t_wake > t_cpu1 + 5000ull) {
                    update_latency(&tr->gpu_wake_ns, t_wake - ge_ns);
                }
            }
        }
    } else if (tr->calls >= 1u && t_wake > t_cpu1 + 5000ull &&
               t_wake > t_commit) {
        uint64_t wall_g = t_wake - t_commit;
        double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
        uint64_t est = (double)wall_g > oh ? (wall_g - (uint64_t)oh) : wall_g;
        if (est > 0ull) {
            update_rate(&tr->gpu_rate, (double)gpu_n, est);
        }
    }
    if (tr->calls >= 1u && t_cpu1 > t_cpu0) {
        update_rate(&tr->cpu_rate, (double)cpu_n, t_cpu1 - t_cpu0);
    }
    tr->calls++;
    if (eng->pinned_split == 0.0f && tr->calls >= 2u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0) {
        double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
        if (oh < 20000.0) {
            oh = 45000.0;
        }
        if (oh > 65000.0) {
            oh = 65000.0;
        }
        double t_cpu_all = (double)total / tr->cpu_rate;
        double t_gpu_all = (double)total / tr->gpu_rate;
        if (oh > 0.25 * t_cpu_all) {
            oh = 0.25 * t_cpu_all;
        }
        double f = (t_cpu_all - oh) / (t_gpu_all + t_cpu_all);
        if (kind == 1 && total > 8388608u) {
            double slc_floor = 1.0 - 2400000.0 / (double)total;
            if (slc_floor > 0.95) {
                slc_floor = 0.95;
            }
            if (f < slc_floor) {
                f = slc_floor;
            }
        }
        if (f < TRAIN_HETERO_MIN_FRAC) {
            f = TRAIN_HETERO_MIN_FRAC;
        }
        if (f > TRAIN_HETERO_MAX_FRAC) {
            f = TRAIN_HETERO_MAX_FRAC;
        }
        if (fabs(f - tr->gpu_frac) >= TRAIN_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
}

// ---------------------------------------------------------------------------
// Public Lifecycle API
// ---------------------------------------------------------------------------

bm_status bm_gpu_train_create(void *device, void *queue, bm_train_mode mode,
                              bm_gpu_train **out, char *message,
                              size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid argument to bm_gpu_train_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) {
            dev = q.device;
        }
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
        }
        if (q == nil) {
            set_msg(message, message_size,
                    "failed to create Metal command queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size,
                    "Metal queue does not belong to device");
            return BM_ERR_ARG;
        }


        bm_gpu_train *eng = calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
        eng->dev = dev;
        eng->queue = q;
        eng->event = [dev newSharedEvent];
        eng->mode = mode;
        eng->encode_pool = [[BmTrainScratchPool alloc] init];
        eng->dummy_buf =
            [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];
        eng->scalar_out_buf =
            [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        if (eng->event == nil || eng->encode_pool == nil ||
            eng->dummy_buf == nil || eng->scalar_out_buf == nil) {
            bm_gpu_train_free(eng);
            set_msg(message, message_size,
                    "Metal refused training engine state");
            return BM_ERR_METAL;
        }
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_TRAIN_CPU && mode != BM_TRAIN_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_train_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_train_free(bm_gpu_train *eng)
{
    if (eng == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&eng->lock);
        eng->dev = nil;
        eng->queue = nil;
        eng->event = nil;
        eng->exec_scratch = nil;
        eng->encode_pool = nil;
        eng->dummy_buf = nil;
        eng->scalar_out_buf = nil;
        eng->hetero_dw_gpu = nil;
        free(eng);
    }
}

bm_status bm_gpu_train_set_split(bm_gpu_train *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->pinned_split = gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal GPU Encode Helpers (support arbitrary row/element/group ranges)
// ---------------------------------------------------------------------------

static uint32_t choose_xent_tg_size(uint32_t n_items)
{
    if (n_items >= 4096u) {
        return 512u;
    }
    if (n_items >= 512u) {
        return 256u;
    }
    if (n_items >= 128u) {
        return 128u;
    }
    return 64u;
}

static bm_status encode_xent_range(const bm_gpu_train *eng,
                                   id<MTLCommandBuffer> cb,
                                   const bm_train_xent_desc *desc,
                                   id<MTLBuffer> lb, size_t loff,
                                   id<MTLBuffer> tb, size_t toff,
                                   id<MTLBuffer> loss_b, size_t loss_off,
                                   id<MTLBuffer> dlb, size_t dloff,
                                   id<MTLBuffer> sum_b, size_t sum_off,
                                   uint32_t row_start, uint32_t row_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (row_start >= row_end && sum_b == nil) {
        return BM_OK;
    }
    const train_gpu_cache *c = lazy_cache_get(eng);
    int vec_f16 = (desc->dtype == BM_TRAIN_F16) && ((desc->vocab & 7u) == 0u) &&
                  ((loff & 15u) == 0u) && ((dloff & 15u) == 0u);
    int vec_f32 = (desc->dtype == BM_TRAIN_F32) && ((desc->vocab & 3u) == 0u) &&
                  ((loff & 15u) == 0u) && ((dloff & 15u) == 0u);
    uint32_t nvec = vec_f16 ? (desc->vocab >> 3)
                            : (vec_f32 ? (desc->vocab >> 2) : desc->vocab);
    gpu_xent_params p = {
        .row_start = row_start,
        .row_end = row_end,
        .vocab = desc->vocab,
        .nvec = nvec,
        .ignore_index = desc->ignore_index,
        .dtype = (uint32_t)desc->dtype,
        .label_smoothing = desc->label_smoothing,
        .one_m_ls = (float)(1.0 - (double)desc->label_smoothing),
        .ls_div_v = (float)((double)desc->label_smoothing / (double)desc->vocab),
        .grad_scale = desc->grad_scale,
        .total_rows = desc->rows,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    if (row_start < row_end) {
        uint32_t nrows = row_end - row_start;
        id<MTLComputePipelineState> pso =
            vec_f16 ? c->xent_f16_vec8
                    : (vec_f32 ? c->xent_f32_vec4 : c->xent_gen);
        uint32_t tg_sz = choose_xent_tg_size(nvec);
        uint32_t max_tg = (uint32_t)(pso.maxTotalThreadsPerThreadgroup & ~31u);
        if (max_tg < 32u) {
            max_tg = 32u;
        }
        if (tg_sz > max_tg) {
            tg_sz = max_tg;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:lb offset:loff atIndex:0];
        [enc setBuffer:tb offset:toff atIndex:1];
        [enc setBuffer:loss_b offset:loss_off atIndex:2];
        [enc setBuffer:dlb offset:dloff atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(nrows, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
    }
    if (sum_b != nil) {
        [enc setComputePipelineState:c->xent_summary];
        [enc setBuffer:loss_b offset:loss_off atIndex:0];
        [enc setBuffer:tb offset:toff atIndex:1];
        [enc setBuffer:sum_b offset:sum_off atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_gnorm_internal(
    const bm_gpu_train *eng, id<MTLCommandBuffer> cb, BmTrainScratch *sc,
    const bm_train_grad_gpu_tensor *tensors, uint32_t num_tensors,
    bm_train_dtype dtype, float max_norm, float eps, id<MTLBuffer> out_b,
    size_t out_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    gpu_gnorm_entry *ents = (gpu_gnorm_entry *)sc.sharedMetaBuf.contents;
    uint64_t total_tiles = 0u;
    uint64_t total_elems = 0u;
    for (uint32_t t = 0u; t < num_tensors; t++) {
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)tensors[t].grad;
        uint64_t tiles = (tensors[t].count + 1023u) / 1024u;
        if (total_tiles > UINT32_MAX - tiles) {
            return BM_ERR_RANGE;
        }
        ents[t].grad_addr = gb.gpuAddress + (uint64_t)tensors[t].grad_off;
        ents[t].count = tensors[t].count;
        ents[t].tile_start = total_tiles;
        ents[t].pad0 = 0u;
        total_tiles += tiles;
        total_elems += tensors[t].count;
    }
    uint32_t ntg = total_tiles < 256u ? (uint32_t)total_tiles : 256u;
    if (ntg == 0u) {
        ntg = 1u;
    }
    gpu_gnorm_params p = {
        .count = total_elems,
        .ntg = ntg,
        .num_tensors = num_tensors,
        .dtype = (uint32_t)dtype,
        .max_norm = max_norm,
        .eps = eps,
        .total_tiles = (uint32_t)total_tiles,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    for (uint32_t t = 0u; t < num_tensors; t++) {
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)tensors[t].grad;
        [enc useResource:gb usage:MTLResourceUsageRead];
    }
    [enc setComputePipelineState:lazy_cache_get(eng)->gnorm_part_multi];
    [enc setBuffer:sc.sharedMetaBuf offset:0 atIndex:0];
    [enc setBuffer:sc.privBuf offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:lazy_cache_get(eng)->gnorm_finalize];
    [enc setBuffer:sc.privBuf offset:0 atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static gpu_adamw_params make_adamw_params(const bm_train_adamw_desc *desc,
                                          double bc1, double bc2,
                                          uint64_t count, int has_model_f16,
                                          int has_clip)
{
    gpu_adamw_params p;
    memset(&p, 0, sizeof p);
    p.count = count;
    p.has_model_f16 = has_model_f16 ? 1u : 0u;
    p.has_clip = has_clip ? 1u : 0u;
    p.gscale = desc->grad_scale;
    p.decay_factor =
        (float)(1.0 - (double)desc->lr * (double)desc->weight_decay);
    p.beta1 = desc->beta1;
    p.one_m_b1 = (float)(1.0 - (double)desc->beta1);
    p.beta2 = desc->beta2;
    p.one_m_b2 = (float)(1.0 - (double)desc->beta2);
    p.step_size = (float)((double)desc->lr / bc1);
    p.inv_bc2 = (float)(1.0 / bc2);
    p.eps = desc->eps;
    return p;
}

static bm_status encode_adamw_range(const bm_gpu_train *eng,
                                    id<MTLCommandBuffer> cb,
                                    const bm_train_adamw_desc *desc, double bc1,
                                    double bc2, id<MTLBuffer> pb, size_t poff,
                                    id<MTLBuffer> gb, size_t goff,
                                    id<MTLBuffer> mb, size_t moff,
                                    id<MTLBuffer> vb, size_t voff,
                                    id<MTLBuffer> mfb, size_t mfoff,
                                    id<MTLBuffer> clipb, size_t clipoff,
                                    uint64_t count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (count == 0u) {
        return BM_OK;
    }
    gpu_adamw_params p = make_adamw_params(desc, bc1, bc2, count, mfb != nil,
                                           clipb != nil);
    id<MTLBuffer> cb_bind = clipb != nil ? clipb : eng->dummy_buf;
    size_t cb_off = clipb != nil ? clipoff : 0u;
    uint32_t tg_sz = 256u;
    uint64_t ntg = (count + tg_sz - 1u) / tg_sz;
    if (ntg > UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    if (desc->grad_dtype == BM_TRAIN_F32) {
        [enc setComputePipelineState:lazy_cache_get(eng)->adamw_f32];
        [enc setBuffer:pb offset:poff atIndex:0];
        [enc setBuffer:gb offset:goff atIndex:1];
        [enc setBuffer:mb offset:moff atIndex:2];
        [enc setBuffer:vb offset:voff atIndex:3];
        [enc setBuffer:cb_bind offset:cb_off atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
    } else {
        id<MTLBuffer> mf_bind = mfb != nil ? mfb : eng->dummy_buf;
        size_t mf_off = mfb != nil ? mfoff : 0u;
        [enc setComputePipelineState:lazy_cache_get(eng)->adamw_f16];
        [enc setBuffer:pb offset:poff atIndex:0];
        [enc setBuffer:gb offset:goff atIndex:1];
        [enc setBuffer:mb offset:moff atIndex:2];
        [enc setBuffer:vb offset:voff atIndex:3];
        [enc setBuffer:mf_bind offset:mf_off atIndex:4];
        [enc setBuffer:cb_bind offset:cb_off atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
    }
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_adamw_multi_internal(
    const bm_gpu_train *eng, id<MTLCommandBuffer> cb, BmTrainScratch *sc,
    const bm_train_adamw_desc *desc, double bc1, double bc2,
    const bm_train_adamw_gpu_tensor *tensors, uint32_t num_tensors,
    id<MTLBuffer> clipb, size_t clipoff)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    gpu_adamw_entry *ents = (gpu_adamw_entry *)sc.sharedMetaBuf.contents;
    uint64_t total_tiles = 0u;
    for (uint32_t t = 0u; t < num_tensors; t++) {
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)tensors[t].param;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)tensors[t].grad;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)tensors[t].m;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)tensors[t].v;
        id<MTLBuffer> mfb = (__bridge id<MTLBuffer>)tensors[t].model_param_f16;
        uint64_t tiles = (tensors[t].count + 255u) / 256u;
        if (total_tiles > UINT32_MAX - tiles) {
            return BM_ERR_RANGE;
        }
        ents[t].param_addr = pb.gpuAddress + (uint64_t)tensors[t].param_off;
        ents[t].grad_addr = gb.gpuAddress + (uint64_t)tensors[t].grad_off;
        ents[t].m_addr = mb.gpuAddress + (uint64_t)tensors[t].m_off;
        ents[t].v_addr = vb.gpuAddress + (uint64_t)tensors[t].v_off;
        ents[t].model_f16_addr =
            mfb != nil ? (mfb.gpuAddress +
                          (uint64_t)tensors[t].model_param_f16_off)
                       : 0ull;
        ents[t].count = tensors[t].count;
        ents[t].tile_start = total_tiles;
        ents[t].has_model_f16 = mfb != nil ? 1u : 0u;
        ents[t].pad0 = 0u;
        total_tiles += tiles;
    }

    gpu_adamw_params p =
        make_adamw_params(desc, bc1, bc2, 0u, 0, clipb != nil);
    p.num_tensors = num_tensors;
    p.total_tiles = (uint32_t)total_tiles;
    id<MTLBuffer> cb_bind = clipb != nil ? clipb : eng->dummy_buf;
    size_t cb_off = clipb != nil ? clipoff : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    for (uint32_t t = 0u; t < num_tensors; t++) {
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)tensors[t].param;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)tensors[t].grad;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)tensors[t].m;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)tensors[t].v;
        id<MTLBuffer> mfb = (__bridge id<MTLBuffer>)tensors[t].model_param_f16;
        [enc useResource:pb
                   usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:gb usage:MTLResourceUsageRead];
        [enc useResource:mb
                   usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [enc useResource:vb
                   usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        if (mfb != nil) {
            [enc useResource:mfb usage:MTLResourceUsageWrite];
        }
    }
    [enc setComputePipelineState:desc->grad_dtype == BM_TRAIN_F32
                                     ? lazy_cache_get(eng)->adamw_multi_f32
                                     : lazy_cache_get(eng)->adamw_multi_f16];
    [enc setBuffer:sc.sharedMetaBuf offset:0 atIndex:0];
    [enc setBuffer:cb_bind offset:cb_off atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)total_tiles, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sdpa_fwd_groups(
    const bm_gpu_train *eng, id<MTLCommandBuffer> cb,
    const bm_train_sdpa_desc *desc, id<MTLBuffer> qb, size_t qoff,
    id<MTLBuffer> kb, size_t koff, id<MTLBuffer> vb, size_t voff,
    id<MTLBuffer> ob, size_t ooff, id<MTLBuffer> lseb, size_t lseoff,
    uint32_t g_start, uint32_t g_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (g_count == 0u) {
        return BM_OK;
    }
    int di = (desc->head_dim == 128u) ? 1 : 0;
    int ti = (desc->dtype == BM_TRAIN_F16) ? 1 : 0;
    uint32_t gqa = desc->heads_q / desc->heads_kv;
    uint32_t q_blocks = (desc->seq_q + 31u) / 32u;
    gpu_sdpa_params p = {
        .batch = desc->batch,
        .hq = desc->heads_q,
        .hkv = desc->heads_kv,
        .gqa = gqa,
        .nq = desc->seq_q,
        .nkv = desc->seq_kv,
        .causal = desc->causal ? 1u : 0u,
        .g_start = g_start,
        .g_count = g_count,
        .q_blocks = q_blocks,
        .kv_blocks = 0u,
        .scale = desc->scale,
        .scale_log2 = (float)((double)desc->scale * 1.44269504088896340736),
    };
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:lazy_cache_get(eng)->sdpa[di][ti].fwd_lse];
    [enc setBuffer:qb offset:qoff atIndex:0];
    [enc setBuffer:kb offset:koff atIndex:1];
    [enc setBuffer:vb offset:voff atIndex:2];
    [enc setBuffer:ob offset:ooff atIndex:3];
    [enc setBuffer:lseb offset:lseoff atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)g_count * gqa * q_blocks,
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sdpa_bwd_groups(
    const bm_gpu_train *eng, id<MTLCommandBuffer> cb, id<MTLBuffer> dvec_buf,
    const bm_train_sdpa_desc *desc, const bm_train_sdpa_bwd_gpu_bufs *bufs,
    uint32_t g_start, uint32_t g_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (g_count == 0u) {
        return BM_OK;
    }
    int di = (desc->head_dim == 128u) ? 1 : 0;
    int ti = (desc->dtype == BM_TRAIN_F16) ? 1 : 0;
    uint32_t gqa = desc->heads_q / desc->heads_kv;
    uint32_t dk_bc = (!ti && di == 1) ? 16u : 32u;
    uint32_t dk_nthr = (ti && di == 0) ? 64u : ((!ti && di == 1) ? 64u : 128u);
    uint32_t dq_br = (ti && di == 1) ? 64u : 32u;
    uint32_t dq_nthr = (ti && di == 0) ? 64u : 128u;
    uint32_t q_blocks = (desc->seq_q + dq_br - 1u) / dq_br;
    uint32_t kv_blocks = (desc->seq_kv + dk_bc - 1u) / dk_bc;
    uint32_t aligned16 =
        (((bufs->q_off | bufs->k_off | bufs->v_off | bufs->do_off |
           bufs->dq_off | bufs->dk_off | bufs->dv_off) &
          15u) == 0u)
            ? 1u
            : 0u;
    gpu_sdpa_params p = {
        .batch = desc->batch,
        .hq = desc->heads_q,
        .hkv = desc->heads_kv,
        .gqa = gqa,
        .nq = desc->seq_q,
        .nkv = desc->seq_kv,
        .causal = desc->causal ? 1u : 0u,
        .g_start = g_start,
        .g_count = g_count,
        .q_blocks = q_blocks,
        .kv_blocks = kv_blocks,
        .scale = desc->scale,
        .scale_log2 = (float)((double)desc->scale * 1.44269504088896340736),
        .aligned16 = aligned16,
    };
    uint32_t hd = desc->head_dim;

    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)bufs->q;
    id<MTLBuffer> kb = (__bridge id<MTLBuffer>)bufs->k;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)bufs->v;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)bufs->o;
    id<MTLBuffer> dob = (__bridge id<MTLBuffer>)bufs->do_buf;
    id<MTLBuffer> lseb = (__bridge id<MTLBuffer>)bufs->lse;
    id<MTLBuffer> dqb = (__bridge id<MTLBuffer>)bufs->dq;
    id<MTLBuffer> dkb = (__bridge id<MTLBuffer>)bufs->dk;
    id<MTLBuffer> dvb = (__bridge id<MTLBuffer>)bufs->dv;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    // Pass 1: D_vec
    uint32_t total_q_rows = g_count * gqa * desc->seq_q;
    [enc setComputePipelineState:ti ? lazy_cache_get(eng)->sdpa_bwd_dvec_f16
                                    : lazy_cache_get(eng)->sdpa_bwd_dvec_f32];
    [enc setBuffer:ob offset:bufs->o_off atIndex:0];
    [enc setBuffer:dob offset:bufs->do_off atIndex:1];
    [enc setBuffer:dvec_buf offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc setBytes:&hd length:sizeof hd atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((total_q_rows + 7u) / 8u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // Pass 2: KV-outer dK, dV
    [enc setComputePipelineState:lazy_cache_get(eng)->sdpa[di][ti].bwd_dkdv];
    [enc setBuffer:qb offset:bufs->q_off atIndex:0];
    [enc setBuffer:kb offset:bufs->k_off atIndex:1];
    [enc setBuffer:vb offset:bufs->v_off atIndex:2];
    [enc setBuffer:dob offset:bufs->do_off atIndex:3];
    [enc setBuffer:lseb offset:bufs->lse_off atIndex:4];
    [enc setBuffer:dvec_buf offset:0 atIndex:5];
    [enc setBuffer:dkb offset:bufs->dk_off atIndex:6];
    [enc setBuffer:dvb offset:bufs->dv_off atIndex:7];
    [enc setBytes:&p length:sizeof p atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)g_count * kv_blocks, 1u,
                                          1u)
        threadsPerThreadgroup:MTLSizeMake(dk_nthr, 1u, 1u)];

    // Pass 3: Q-outer dQ
    [enc setComputePipelineState:lazy_cache_get(eng)->sdpa[di][ti].bwd_dq];
    [enc setBuffer:qb offset:bufs->q_off atIndex:0];
    [enc setBuffer:kb offset:bufs->k_off atIndex:1];
    [enc setBuffer:vb offset:bufs->v_off atIndex:2];
    [enc setBuffer:dob offset:bufs->do_off atIndex:3];
    [enc setBuffer:lseb offset:bufs->lse_off atIndex:4];
    [enc setBuffer:dvec_buf offset:0 atIndex:5];
    [enc setBuffer:dqb offset:bufs->dq_off atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)g_count * gqa * q_blocks,
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(dq_nthr, 1u, 1u)];

    [enc endEncoding];
    return BM_OK;
}

static uint32_t choose_rms_parts(uint32_t nrows, uint32_t dim)
{
    (void)dim;
    uint32_t target = 80u;
    if (nrows < target) {
        return nrows > 0u ? nrows : 1u;
    }
    return target;
}

static uint32_t rms_part_stride(uint32_t dim)
{
    return ((dim + 15u) & ~15u) + 16u;
}

static bm_status encode_rmsnorm_bwd_range(
    const bm_gpu_train *eng, id<MTLCommandBuffer> cb, id<MTLBuffer> part_dw_buf,
    const bm_train_rmsnorm_desc *desc, id<MTLBuffer> xb, size_t xoff,
    id<MTLBuffer> wb, size_t woff, id<MTLBuffer> dyb, size_t dyoff,
    id<MTLBuffer> dxb, size_t dxoff, id<MTLBuffer> dwb, size_t dwoff,
    uint32_t dw_out_dtype, uint32_t row_start, uint32_t row_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (row_start >= row_end) {
        return BM_OK;
    }
    uint32_t nrows = row_end - row_start;
    uint32_t n_parts = choose_rms_parts(nrows, desc->dim);
    uint32_t stride = rms_part_stride(desc->dim);
    const train_gpu_cache *c = lazy_cache_get(eng);
    int aligned16 = ((xoff & 15u) == 0u) && ((woff & 15u) == 0u) &&
                    ((dyoff & 15u) == 0u) && ((dxoff & 15u) == 0u);
    int use_4vec_f16 = (desc->dtype == BM_TRAIN_F16) && aligned16 &&
                       ((desc->dim & 7u) == 0u) && (desc->dim >= 1024u) &&
                       (desc->dim <= 32768u);
    if (use_4vec_f16) {
        uint32_t nv = desc->dim >> 3;
        uint32_t need = (nv + 3u) >> 2;
        uint32_t tg = (need + 31u) & ~31u;
        if (tg < 32u) {
            tg = 32u;
        }
        if ((NSUInteger)tg > c->rms_bwd_4vec_f16.maxTotalThreadsPerThreadgroup) {
            use_4vec_f16 = 0;
        }
    }
    int use_1vec_f16 = !use_4vec_f16 && (desc->dtype == BM_TRAIN_F16) &&
                       aligned16 && ((desc->dim & 7u) == 0u) &&
                       (desc->dim <= 8192u);
    if (use_1vec_f16) {
        uint32_t nv = desc->dim >> 3;
        uint32_t tg = (nv + 31u) & ~31u;
        if (tg < 32u) {
            tg = 32u;
        }
        if ((NSUInteger)tg > c->rms_bwd_1vec_f16.maxTotalThreadsPerThreadgroup) {
            use_1vec_f16 = 0;
        }
    }
    int use_1vec_f32 = (desc->dtype == BM_TRAIN_F32) && aligned16 &&
                       ((desc->dim & 3u) == 0u) && (desc->dim <= 4096u);
    if (use_1vec_f32) {
        uint32_t nv = desc->dim >> 2;
        uint32_t tg = (nv + 31u) & ~31u;
        if (tg < 32u) {
            tg = 32u;
        }
        if ((NSUInteger)tg > c->rms_bwd_1vec_f32.maxTotalThreadsPerThreadgroup) {
            use_1vec_f32 = 0;
        }
    }
    uint32_t nvec = (use_4vec_f16 || use_1vec_f16)
                        ? (desc->dim >> 3)
                        : (use_1vec_f32 ? (desc->dim >> 2) : desc->dim);
    uint32_t tg_sz = 256u;
    if (use_4vec_f16) {
        uint32_t need = (nvec + 3u) >> 2;
        tg_sz = (need + 31u) & ~31u;
        if (tg_sz < 32u) {
            tg_sz = 32u;
        }
    } else if (use_1vec_f16 || use_1vec_f32) {
        tg_sz = (nvec + 31u) & ~31u;
        if (tg_sz < 32u) {
            tg_sz = 32u;
        }
    } else {
        uint32_t max_tg =
            (uint32_t)(c->rms_bwd_gen.maxTotalThreadsPerThreadgroup & ~31u);
        if (max_tg < 32u) {
            max_tg = 32u;
        }
        if (tg_sz > max_tg) {
            tg_sz = max_tg;
        }
    }

    gpu_rms_bwd_params p = {
        .row_start = row_start,
        .row_end = row_end,
        .dim = desc->dim,
        .nvec = nvec,
        .dtype = (uint32_t)desc->dtype,
        .n_parts = n_parts,
        .eps = desc->eps,
        .inv_dim = (float)(1.0 / (double)desc->dim),
        .stride = stride,
        .pad0 = 0u,
    };
    gpu_rms_bwd_params p_red = p;
    p_red.dtype = dw_out_dtype;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputePipelineState> pso =
        use_4vec_f16
            ? c->rms_bwd_4vec_f16
            : (use_1vec_f16
                   ? c->rms_bwd_1vec_f16
                   : (use_1vec_f32 ? c->rms_bwd_1vec_f32 : c->rms_bwd_gen));
    [enc setComputePipelineState:pso];
    [enc setBuffer:xb offset:xoff atIndex:0];
    [enc setBuffer:wb offset:woff atIndex:1];
    [enc setBuffer:dyb offset:dyoff atIndex:2];
    [enc setBuffer:dxb offset:dxoff atIndex:3];
    [enc setBuffer:part_dw_buf offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];

    int red_f4 = ((desc->dim & 3u) == 0u) &&
                 ((dwoff & ((dw_out_dtype == 0u) ? 15u : 7u)) == 0u);
    if (red_f4) {
        uint32_t nvec4 = desc->dim >> 2;
        [enc setComputePipelineState:c->rms_bwd_dw_reduce_f4];
        [enc setBuffer:part_dw_buf offset:0 atIndex:0];
        [enc setBuffer:dwb offset:dwoff atIndex:1];
        [enc setBytes:&p_red length:sizeof p_red atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((nvec4 + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->rms_bwd_dw_reduce];
        [enc setBuffer:part_dw_buf offset:0 atIndex:0];
        [enc setBuffer:dwb offset:dwoff atIndex:1];
        [enc setBytes:&p_red length:sizeof p_red atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((desc->dim + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_swiglu_bwd_range(
    const bm_gpu_train *eng, id<MTLCommandBuffer> cb,
    const bm_train_swiglu_desc *desc, id<MTLBuffer> gb, size_t goff,
    id<MTLBuffer> ub, size_t uoff, id<MTLBuffer> dyb, size_t dyoff,
    id<MTLBuffer> dgb, size_t dgoff, id<MTLBuffer> dub, size_t duoff,
    uint64_t start, uint64_t count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (count == 0u) {
        return BM_OK;
    }
    int vec8_f16 = (desc->dtype == BM_TRAIN_F16) && ((start & 7u) == 0u) &&
                   ((count & 7u) == 0u) && ((goff & 15u) == 0u) &&
                   ((uoff & 15u) == 0u) && ((dyoff & 15u) == 0u) &&
                   ((dgoff & 15u) == 0u) && ((duoff & 15u) == 0u);
    int vec4_f16 = !vec8_f16 && (desc->dtype == BM_TRAIN_F16) &&
                   ((start & 3u) == 0u) && ((count & 3u) == 0u) &&
                   ((goff & 7u) == 0u) && ((uoff & 7u) == 0u) &&
                   ((dyoff & 7u) == 0u) && ((dgoff & 7u) == 0u) &&
                   ((duoff & 7u) == 0u);
    uint64_t work = vec8_f16 ? (count >> 3) : (vec4_f16 ? (count >> 2) : count);
    uint32_t tg_sz = 256u;
    uint64_t ntg = (work + tg_sz - 1u) / tg_sz;
    if (ntg > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    gpu_swiglu_bwd_params p = {
        .start = start,
        .count = count,
        .nvec = work,
        .dtype = (uint32_t)desc->dtype,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    const train_gpu_cache *c = lazy_cache_get(eng);
    id<MTLComputePipelineState> pso =
        vec8_f16
            ? c->swiglu_bwd_f16_vec8
            : (vec4_f16
                   ? c->swiglu_bwd_f16_vec4
                   : (desc->dtype == BM_TRAIN_F32 ? c->swiglu_bwd_f32
                                                  : c->swiglu_bwd_gen));
    [enc setComputePipelineState:pso];
    [enc setBuffer:gb offset:goff atIndex:0];
    [enc setBuffer:ub offset:uoff atIndex:1];
    [enc setBuffer:dyb offset:dyoff atIndex:2];
    [enc setBuffer:dgb offset:dgoff atIndex:3];
    [enc setBuffer:dub offset:duoff atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable _encode APIs (Per-Slot MTLSharedEvent Scratch Pool)
// ---------------------------------------------------------------------------

static bm_status validate_xent_bufs(const bm_gpu_train *eng,
                                    const bm_train_xent_desc *desc,
                                    void *logits_buf, size_t logits_off,
                                    void *targets_buf, size_t targets_off,
                                    void *loss_buf, size_t loss_off,
                                    void *dlogits_buf, size_t dlogits_off,
                                    void *summary_buf, size_t summary_off,
                                    int *any_priv_out)
{
    if (eng == NULL || logits_buf == NULL || targets_buf == NULL ||
        loss_buf == NULL || dlogits_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_train_xent_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> lb = (__bridge id<MTLBuffer>)logits_buf;
    id<MTLBuffer> tb = (__bridge id<MTLBuffer>)targets_buf;
    id<MTLBuffer> loss_b = (__bridge id<MTLBuffer>)loss_buf;
    id<MTLBuffer> dlb = (__bridge id<MTLBuffer>)dlogits_buf;
    id<MTLBuffer> sumb = (__bridge id<MTLBuffer>)summary_buf;
    if (lb.device != eng->dev || tb.device != eng->dev ||
        loss_b.device != eng->dev || dlb.device != eng->dev ||
        (sumb != nil && sumb.device != eng->dev)) {
        return BM_ERR_ARG;
    }
    size_t l_bytes =
        (size_t)desc->rows * desc->vocab * bm_train_dtype_bytes(desc->dtype);
    size_t t_bytes = (size_t)desc->rows * sizeof(int32_t);
    size_t loss_bytes = (size_t)desc->rows * sizeof(float);
    size_t sum_bytes = sizeof(bm_train_xent_summary);
    if (!check_range(lb, logits_off, l_bytes, 4u) ||
        !check_range(tb, targets_off, t_bytes, 4u) ||
        !check_range(loss_b, loss_off, loss_bytes, 4u) ||
        !check_range(dlb, dlogits_off, l_bytes, 4u) ||
        (sumb != nil && !check_range(sumb, summary_off, sum_bytes, 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_partial_overlap(lb, logits_off, l_bytes, dlb, dlogits_off,
                             l_bytes) ||
        bufs_overlap(tb, targets_off, t_bytes, dlb, dlogits_off, l_bytes) ||
        bufs_overlap(loss_b, loss_off, loss_bytes, lb, logits_off, l_bytes) ||
        bufs_overlap(loss_b, loss_off, loss_bytes, dlb, dlogits_off, l_bytes) ||
        bufs_overlap(loss_b, loss_off, loss_bytes, tb, targets_off, t_bytes)) {
        return BM_ERR_ARG;
    }
    if (sumb != nil &&
        (bufs_overlap(sumb, summary_off, sum_bytes, lb, logits_off, l_bytes) ||
         bufs_overlap(sumb, summary_off, sum_bytes, dlb, dlogits_off,
                      l_bytes) ||
         bufs_overlap(sumb, summary_off, sum_bytes, tb, targets_off, t_bytes) ||
         bufs_overlap(sumb, summary_off, sum_bytes, loss_b, loss_off,
                      loss_bytes))) {
        return BM_ERR_ARG;
    }
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(lb) || is_private_buf(tb) ||
                        is_private_buf(loss_b) || is_private_buf(dlb) ||
                        (sumb != nil && is_private_buf(sumb));
    }
    return BM_OK;
}

bm_status bm_gpu_train_xent_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_xent_desc *desc,
    void *logits_buf, size_t logits_off, void *targets_buf, size_t targets_off,
    void *loss_buf, size_t loss_off, void *dlogits_buf, size_t dlogits_off,
    void *summary_buf, size_t summary_off)
{
    @autoreleasepool {
        if (command_buffer == NULL) {
            return BM_ERR_ARG;
        }
        bm_status st = validate_xent_bufs(
            eng, desc, logits_buf, logits_off, targets_buf, targets_off,
            loss_buf, loss_off, dlogits_buf, dlogits_off, summary_buf,
            summary_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        return encode_xent_range(
            eng, cb, desc, (__bridge id<MTLBuffer>)logits_buf, logits_off,
            (__bridge id<MTLBuffer>)targets_buf, targets_off,
            (__bridge id<MTLBuffer>)loss_buf, loss_off,
            (__bridge id<MTLBuffer>)dlogits_buf, dlogits_off,
            (__bridge id<MTLBuffer>)summary_buf, summary_off, 0u, desc->rows);
    }
}

static bm_status validate_gnorm_tensors(const bm_gpu_train *eng,
                                        const bm_train_grad_gpu_tensor *tensors,
                                        uint32_t num_tensors,
                                        bm_train_dtype dtype, float max_norm,
                                        float eps, id<MTLBuffer> out_b,
                                        size_t out_off, int *any_priv_out)
{
    if (eng == NULL || tensors == NULL || num_tensors == 0u ||
        num_tensors > BM_TRAIN_MAX_MULTI_TENSORS ||
        (dtype != BM_TRAIN_F32 && dtype != BM_TRAIN_F16)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(max_norm) || !isfinite(eps) || eps <= 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t eb = bm_train_dtype_bytes(dtype);
    int priv = 0;
    if (out_b != nil) {
        if (out_b.device != eng->dev ||
            !check_range(out_b, out_off, sizeof(bm_train_grad_norm_out), 4u)) {
            return BM_ERR_ARG;
        }
        priv |= is_private_buf(out_b);
    }
    for (uint32_t t = 0u; t < num_tensors; t++) {
        if (tensors[t].grad == NULL || tensors[t].count == 0u ||
            tensors[t].count > (uint64_t)(SIZE_MAX / eb)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)tensors[t].grad;
        size_t bytes = (size_t)tensors[t].count * eb;
        if (gb.device != eng->dev ||
            !check_range(gb, tensors[t].grad_off, bytes, 4u)) {
            return BM_ERR_ARG;
        }
        if (out_b != nil &&
            bufs_overlap(out_b, out_off, sizeof(bm_train_grad_norm_out), gb,
                         tensors[t].grad_off, bytes)) {
            return BM_ERR_ARG;
        }
        priv |= is_private_buf(gb);
    }
    if (any_priv_out != NULL) {
        *any_priv_out = priv;
    }
    return BM_OK;
}

bm_status bm_gpu_train_grad_norm_encode(
    bm_gpu_train *eng, void *command_buffer,
    const bm_train_grad_gpu_tensor *tensors, uint32_t num_tensors,
    bm_train_dtype dtype, float max_norm, float eps, void *out_buf,
    size_t out_off)
{
    @autoreleasepool {
        if (command_buffer == NULL || out_buf == NULL) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)out_buf;
        bm_status st = validate_gnorm_tensors(
            eng, tensors, num_tensors, dtype, max_norm, eps, out_b, out_off,
            NULL);
        if (st != BM_OK) {
            return st;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        size_t priv_b = 256u * sizeof(float);
        size_t meta_b = (size_t)num_tensors * sizeof(gpu_gnorm_entry);
        BmTrainScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                     privBytes:priv_b
                                                     metaBytes:meta_b];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        st = encode_gnorm_internal(eng, cb, sc, tensors, num_tensors, dtype,
                                   max_norm, eps, out_b, out_off);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

static bm_status validate_adamw_one(
    const bm_gpu_train *eng, const bm_train_adamw_desc *desc, uint64_t count,
    void *param_buf, size_t param_off, void *grad_buf, size_t grad_off,
    void *m_buf, size_t m_off, void *v_buf, size_t v_off, void *model_f16_buf,
    size_t model_f16_off, void *clip_scale_buf, size_t clip_scale_off,
    int *any_priv_out)
{
    if (eng == NULL || count == 0u || param_buf == NULL || grad_buf == NULL ||
        m_buf == NULL || v_buf == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->grad_dtype == BM_TRAIN_F32 && model_f16_buf != NULL) {
        return BM_ERR_ARG;
    }
    if (count > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)param_buf;
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)grad_buf;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)m_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_buf;
    id<MTLBuffer> mfb = (__bridge id<MTLBuffer>)model_f16_buf;
    id<MTLBuffer> cb_s = (__bridge id<MTLBuffer>)clip_scale_buf;
    if (pb.device != eng->dev || gb.device != eng->dev ||
        mb.device != eng->dev || vb.device != eng->dev ||
        (mfb != nil && mfb.device != eng->dev) ||
        (cb_s != nil && cb_s.device != eng->dev)) {
        return BM_ERR_ARG;
    }
    size_t f_bytes = (size_t)count * sizeof(float);
    size_t g_bytes = (size_t)count * bm_train_dtype_bytes(desc->grad_dtype);
    size_t mf_bytes = (size_t)count * sizeof(uint16_t);
    if (!check_range(pb, param_off, f_bytes, 4u) ||
        !check_range(gb, grad_off, g_bytes, 4u) ||
        !check_range(mb, m_off, f_bytes, 4u) ||
        !check_range(vb, v_off, f_bytes, 4u) ||
        (mfb != nil && !check_range(mfb, model_f16_off, mf_bytes, 4u)) ||
        (cb_s != nil && !check_range(cb_s, clip_scale_off, sizeof(float), 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(pb, param_off, f_bytes, gb, grad_off, g_bytes) ||
        bufs_overlap(pb, param_off, f_bytes, mb, m_off, f_bytes) ||
        bufs_overlap(pb, param_off, f_bytes, vb, v_off, f_bytes) ||
        bufs_overlap(mb, m_off, f_bytes, gb, grad_off, g_bytes) ||
        bufs_overlap(mb, m_off, f_bytes, vb, v_off, f_bytes) ||
        bufs_overlap(vb, v_off, f_bytes, gb, grad_off, g_bytes)) {
        return BM_ERR_ARG;
    }
    if (mfb != nil &&
        (bufs_overlap(mfb, model_f16_off, mf_bytes, pb, param_off, f_bytes) ||
         bufs_overlap(mfb, model_f16_off, mf_bytes, gb, grad_off, g_bytes) ||
         bufs_overlap(mfb, model_f16_off, mf_bytes, mb, m_off, f_bytes) ||
         bufs_overlap(mfb, model_f16_off, mf_bytes, vb, v_off, f_bytes))) {
        return BM_ERR_ARG;
    }
    if (cb_s != nil &&
        (bufs_overlap(cb_s, clip_scale_off, 4u, pb, param_off, f_bytes) ||
         bufs_overlap(cb_s, clip_scale_off, 4u, mb, m_off, f_bytes) ||
         bufs_overlap(cb_s, clip_scale_off, 4u, vb, v_off, f_bytes) ||
         (mfb != nil &&
          bufs_overlap(cb_s, clip_scale_off, 4u, mfb, model_f16_off,
                       mf_bytes)))) {
        return BM_ERR_ARG;
    }
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(pb) || is_private_buf(gb) ||
                        is_private_buf(mb) || is_private_buf(vb) ||
                        (mfb != nil && is_private_buf(mfb)) ||
                        (cb_s != nil && is_private_buf(cb_s));
    }
    return BM_OK;
}

bm_status bm_gpu_train_adamw_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_adamw_desc *desc,
    void *param_buf, size_t param_off, void *grad_buf, size_t grad_off,
    void *m_buf, size_t m_off, void *v_buf, size_t v_off, void *model_f16_buf,
    size_t model_f16_off, void *clip_scale_buf, size_t clip_scale_off)
{
    @autoreleasepool {
        if (command_buffer == NULL || desc == NULL) {
            return BM_ERR_ARG;
        }
        double bc1 = 0.0, bc2 = 0.0;
        bm_status st = check_adamw_hyper(desc, &bc1, &bc2);
        if (st != BM_OK) {
            return st;
        }
        if (desc->count == 0u) {
            return BM_ERR_RANGE;
        }
        st = validate_adamw_one(eng, desc, desc->count, param_buf, param_off,
                                grad_buf, grad_off, m_buf, m_off, v_buf, v_off,
                                model_f16_buf, model_f16_off, clip_scale_buf,
                                clip_scale_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        return encode_adamw_range(
            eng, cb, desc, bc1, bc2, (__bridge id<MTLBuffer>)param_buf,
            param_off, (__bridge id<MTLBuffer>)grad_buf, grad_off,
            (__bridge id<MTLBuffer>)m_buf, m_off, (__bridge id<MTLBuffer>)v_buf,
            v_off, (__bridge id<MTLBuffer>)model_f16_buf, model_f16_off,
            (__bridge id<MTLBuffer>)clip_scale_buf, clip_scale_off,
            desc->count);
    }
}

bm_status bm_gpu_train_adamw_multi_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_adamw_desc *desc,
    const bm_train_adamw_gpu_tensor *tensors, uint32_t num_tensors,
    void *clip_scale_buf, size_t clip_scale_off)
{
    @autoreleasepool {
        if (eng == NULL || command_buffer == NULL || tensors == NULL ||
            num_tensors == 0u || num_tensors > BM_TRAIN_MAX_MULTI_TENSORS) {
            return BM_ERR_ARG;
        }
        double bc1 = 0.0, bc2 = 0.0;
        bm_status st = check_adamw_hyper(desc, &bc1, &bc2);
        if (st != BM_OK) {
            return st;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        for (uint32_t t = 0u; t < num_tensors; t++) {
            st = validate_adamw_one(
                eng, desc, tensors[t].count, tensors[t].param,
                tensors[t].param_off, tensors[t].grad, tensors[t].grad_off,
                tensors[t].m, tensors[t].m_off, tensors[t].v, tensors[t].v_off,
                tensors[t].model_param_f16, tensors[t].model_param_f16_off,
                clip_scale_buf, clip_scale_off, NULL);
            if (st != BM_OK) {
                return st;
            }
        }
        size_t meta_b = (size_t)num_tensors * sizeof(gpu_adamw_entry);
        BmTrainScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                     privBytes:0u
                                                     metaBytes:meta_b];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        st = encode_adamw_multi_internal(
            eng, cb, sc, desc, bc1, bc2, tensors, num_tensors,
            (__bridge id<MTLBuffer>)clip_scale_buf, clip_scale_off);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

static bm_status validate_sdpa_fwd_bufs(
    const bm_gpu_train *eng, const bm_train_sdpa_desc *desc, void *q_buf,
    size_t q_off, void *k_buf, size_t k_off, void *v_buf, size_t v_off,
    void *o_buf, size_t o_off, void *lse_buf, size_t lse_off, int *any_priv_out)
{
    if (eng == NULL || q_buf == NULL || k_buf == NULL || v_buf == NULL ||
        o_buf == NULL || lse_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_train_sdpa_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)q_buf;
    id<MTLBuffer> kb = (__bridge id<MTLBuffer>)k_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)o_buf;
    id<MTLBuffer> lseb = (__bridge id<MTLBuffer>)lse_buf;
    if (qb.device != eng->dev || kb.device != eng->dev ||
        vb.device != eng->dev || ob.device != eng->dev ||
        lseb.device != eng->dev) {
        return BM_ERR_ARG;
    }
    size_t eb = bm_train_dtype_bytes(desc->dtype);
    size_t q_b =
        (size_t)desc->batch * desc->heads_q * desc->seq_q * desc->head_dim * eb;
    size_t kv_b = (size_t)desc->batch * desc->heads_kv * desc->seq_kv *
                  desc->head_dim * eb;
    size_t lse_b =
        (size_t)desc->batch * desc->heads_q * desc->seq_q * sizeof(float);
    if (!check_range(qb, q_off, q_b, 4u) ||
        !check_range(kb, k_off, kv_b, 4u) ||
        !check_range(vb, v_off, kv_b, 4u) ||
        !check_range(ob, o_off, q_b, 4u) ||
        !check_range(lseb, lse_off, lse_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ob, o_off, q_b, qb, q_off, q_b) ||
        bufs_overlap(ob, o_off, q_b, kb, k_off, kv_b) ||
        bufs_overlap(ob, o_off, q_b, vb, v_off, kv_b) ||
        bufs_overlap(ob, o_off, q_b, lseb, lse_off, lse_b) ||
        bufs_overlap(lseb, lse_off, lse_b, qb, q_off, q_b) ||
        bufs_overlap(lseb, lse_off, lse_b, kb, k_off, kv_b) ||
        bufs_overlap(lseb, lse_off, lse_b, vb, v_off, kv_b)) {
        return BM_ERR_ARG;
    }
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(qb) || is_private_buf(kb) ||
                        is_private_buf(vb) || is_private_buf(ob) ||
                        is_private_buf(lseb);
    }
    return BM_OK;
}

bm_status bm_gpu_train_sdpa_fwd_lse_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_sdpa_desc *desc,
    void *q_buf, size_t q_off, void *k_buf, size_t k_off, void *v_buf,
    size_t v_off, void *o_buf, size_t o_off, void *lse_buf, size_t lse_off)
{
    @autoreleasepool {
        if (command_buffer == NULL) {
            return BM_ERR_ARG;
        }
        bm_status st = validate_sdpa_fwd_bufs(
            eng, desc, q_buf, q_off, k_buf, k_off, v_buf, v_off, o_buf, o_off,
            lse_buf, lse_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        return encode_sdpa_fwd_groups(
            eng, cb, desc, (__bridge id<MTLBuffer>)q_buf, q_off,
            (__bridge id<MTLBuffer>)k_buf, k_off, (__bridge id<MTLBuffer>)v_buf,
            v_off, (__bridge id<MTLBuffer>)o_buf, o_off,
            (__bridge id<MTLBuffer>)lse_buf, lse_off, 0u,
            desc->batch * desc->heads_kv);
    }
}

static bm_status validate_sdpa_bwd_bufs(const bm_gpu_train *eng,
                                        const bm_train_sdpa_desc *desc,
                                        const bm_train_sdpa_bwd_gpu_bufs *bufs,
                                        int *any_priv_out)
{
    if (eng == NULL || bufs == NULL || bufs->q == NULL || bufs->k == NULL ||
        bufs->v == NULL || bufs->o == NULL || bufs->do_buf == NULL ||
        bufs->lse == NULL || bufs->dq == NULL || bufs->dk == NULL ||
        bufs->dv == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_train_sdpa_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> ins[6] = {
        (__bridge id<MTLBuffer>)bufs->q,
        (__bridge id<MTLBuffer>)bufs->k,
        (__bridge id<MTLBuffer>)bufs->v,
        (__bridge id<MTLBuffer>)bufs->o,
        (__bridge id<MTLBuffer>)bufs->do_buf,
        (__bridge id<MTLBuffer>)bufs->lse,
    };
    size_t in_off[6] = {bufs->q_off, bufs->k_off,  bufs->v_off,
                        bufs->o_off, bufs->do_off, bufs->lse_off};
    size_t eb = bm_train_dtype_bytes(desc->dtype);
    size_t q_b =
        (size_t)desc->batch * desc->heads_q * desc->seq_q * desc->head_dim * eb;
    size_t kv_b = (size_t)desc->batch * desc->heads_kv * desc->seq_kv *
                  desc->head_dim * eb;
    size_t lse_b =
        (size_t)desc->batch * desc->heads_q * desc->seq_q * sizeof(float);
    size_t in_b[6] = {q_b, kv_b, kv_b, q_b, q_b, lse_b};

    id<MTLBuffer> outs[3] = {
        (__bridge id<MTLBuffer>)bufs->dq,
        (__bridge id<MTLBuffer>)bufs->dk,
        (__bridge id<MTLBuffer>)bufs->dv,
    };
    size_t out_off[3] = {bufs->dq_off, bufs->dk_off, bufs->dv_off};
    size_t out_b[3] = {q_b, kv_b, kv_b};

    int priv = 0;
    for (int i = 0; i < 6; i++) {
        if (ins[i].device != eng->dev ||
            !check_range(ins[i], in_off[i], in_b[i], 4u)) {
            return BM_ERR_ARG;
        }
        priv |= is_private_buf(ins[i]);
    }
    for (int i = 0; i < 3; i++) {
        if (outs[i].device != eng->dev ||
            !check_range(outs[i], out_off[i], out_b[i], 4u)) {
            return BM_ERR_ARG;
        }
        priv |= is_private_buf(outs[i]);
        for (int j = i + 1; j < 3; j++) {
            if (bufs_overlap(outs[i], out_off[i], out_b[i], outs[j], out_off[j],
                             out_b[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int j = 0; j < 6; j++) {
            if (bufs_overlap(outs[i], out_off[i], out_b[i], ins[j], in_off[j],
                             in_b[j])) {
                return BM_ERR_ARG;
            }
        }
    }
    if (any_priv_out != NULL) {
        *any_priv_out = priv;
    }
    return BM_OK;
}

bm_status bm_gpu_train_sdpa_bwd_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_sdpa_desc *desc,
    const bm_train_sdpa_bwd_gpu_bufs *bufs)
{
    @autoreleasepool {
        if (command_buffer == NULL) {
            return BM_ERR_ARG;
        }
        bm_status st = validate_sdpa_bwd_bufs(eng, desc, bufs, NULL);
        if (st != BM_OK) {
            return st;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        size_t dvec_b =
            (size_t)desc->batch * desc->heads_q * desc->seq_q * sizeof(float);
        BmTrainScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                     privBytes:dvec_b
                                                     metaBytes:0u];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        st = encode_sdpa_bwd_groups(eng, cb, sc.privBuf, desc, bufs, 0u,
                                    desc->batch * desc->heads_kv);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

static bm_status validate_rmsnorm_bwd_bufs(
    const bm_gpu_train *eng, const bm_train_rmsnorm_desc *desc, void *x_buf,
    size_t x_off, void *weight_buf, size_t weight_off, void *dy_buf,
    size_t dy_off, void *dx_buf, size_t dx_off, void *dweight_buf,
    size_t dweight_off, int *any_priv_out)
{
    if (eng == NULL || x_buf == NULL || weight_buf == NULL || dy_buf == NULL ||
        dx_buf == NULL || dweight_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_train_rmsnorm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
    id<MTLBuffer> wb = (__bridge id<MTLBuffer>)weight_buf;
    id<MTLBuffer> dyb = (__bridge id<MTLBuffer>)dy_buf;
    id<MTLBuffer> dxb = (__bridge id<MTLBuffer>)dx_buf;
    id<MTLBuffer> dwb = (__bridge id<MTLBuffer>)dweight_buf;
    if (xb.device != eng->dev || wb.device != eng->dev ||
        dyb.device != eng->dev || dxb.device != eng->dev ||
        dwb.device != eng->dev) {
        return BM_ERR_ARG;
    }
    size_t eb = bm_train_dtype_bytes(desc->dtype);
    size_t mat_b = (size_t)desc->rows * desc->dim * eb;
    size_t w_b = (size_t)desc->dim * eb;
    if (!check_range(xb, x_off, mat_b, 4u) ||
        !check_range(wb, weight_off, w_b, 4u) ||
        !check_range(dyb, dy_off, mat_b, 4u) ||
        !check_range(dxb, dx_off, mat_b, 4u) ||
        !check_range(dwb, dweight_off, w_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_partial_overlap(dxb, dx_off, mat_b, xb, x_off, mat_b) ||
        bufs_partial_overlap(dxb, dx_off, mat_b, dyb, dy_off, mat_b) ||
        bufs_overlap(dxb, dx_off, mat_b, wb, weight_off, w_b) ||
        bufs_overlap(dxb, dx_off, mat_b, dwb, dweight_off, w_b) ||
        bufs_overlap(dwb, dweight_off, w_b, xb, x_off, mat_b) ||
        bufs_overlap(dwb, dweight_off, w_b, wb, weight_off, w_b) ||
        bufs_overlap(dwb, dweight_off, w_b, dyb, dy_off, mat_b)) {
        return BM_ERR_ARG;
    }
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(xb) || is_private_buf(wb) ||
                        is_private_buf(dyb) || is_private_buf(dxb) ||
                        is_private_buf(dwb);
    }
    return BM_OK;
}

bm_status bm_gpu_train_rmsnorm_bwd_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_rmsnorm_desc *desc,
    void *x_buf, size_t x_off, void *weight_buf, size_t weight_off,
    void *dy_buf, size_t dy_off, void *dx_buf, size_t dx_off,
    void *dweight_buf, size_t dweight_off)
{
    @autoreleasepool {
        if (command_buffer == NULL) {
            return BM_ERR_ARG;
        }
        bm_status st = validate_rmsnorm_bwd_bufs(
            eng, desc, x_buf, x_off, weight_buf, weight_off, dy_buf, dy_off,
            dx_buf, dx_off, dweight_buf, dweight_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        uint32_t n_parts = choose_rms_parts(desc->rows, desc->dim);
        size_t part_b =
            (size_t)n_parts * rms_part_stride(desc->dim) * sizeof(float);
        BmTrainScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                     privBytes:part_b
                                                     metaBytes:0u];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        st = encode_rmsnorm_bwd_range(
            eng, cb, sc.privBuf, desc, (__bridge id<MTLBuffer>)x_buf, x_off,
            (__bridge id<MTLBuffer>)weight_buf, weight_off,
            (__bridge id<MTLBuffer>)dy_buf, dy_off,
            (__bridge id<MTLBuffer>)dx_buf, dx_off,
            (__bridge id<MTLBuffer>)dweight_buf, dweight_off,
            (uint32_t)desc->dtype, 0u, desc->rows);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

static bm_status validate_swiglu_bwd_bufs(
    const bm_gpu_train *eng, const bm_train_swiglu_desc *desc, void *gate_buf,
    size_t gate_off, void *up_buf, size_t up_off, void *dy_buf, size_t dy_off,
    void *dgate_buf, size_t dgate_off, void *dup_buf, size_t dup_off,
    int *any_priv_out)
{
    if (eng == NULL || gate_buf == NULL || up_buf == NULL || dy_buf == NULL ||
        dgate_buf == NULL || dup_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_train_swiglu_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)gate_buf;
    id<MTLBuffer> ub = (__bridge id<MTLBuffer>)up_buf;
    id<MTLBuffer> dyb = (__bridge id<MTLBuffer>)dy_buf;
    id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)dgate_buf;
    id<MTLBuffer> dub = (__bridge id<MTLBuffer>)dup_buf;
    if (gb.device != eng->dev || ub.device != eng->dev ||
        dyb.device != eng->dev || dgb.device != eng->dev ||
        dub.device != eng->dev) {
        return BM_ERR_ARG;
    }
    size_t bytes = (size_t)desc->count * bm_train_dtype_bytes(desc->dtype);
    if (!check_range(gb, gate_off, bytes, 4u) ||
        !check_range(ub, up_off, bytes, 4u) ||
        !check_range(dyb, dy_off, bytes, 4u) ||
        !check_range(dgb, dgate_off, bytes, 4u) ||
        !check_range(dub, dup_off, bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(dgb, dgate_off, bytes, dub, dup_off, bytes) ||
        bufs_partial_overlap(dgb, dgate_off, bytes, gb, gate_off, bytes) ||
        bufs_partial_overlap(dgb, dgate_off, bytes, ub, up_off, bytes) ||
        bufs_partial_overlap(dgb, dgate_off, bytes, dyb, dy_off, bytes) ||
        bufs_partial_overlap(dub, dup_off, bytes, gb, gate_off, bytes) ||
        bufs_partial_overlap(dub, dup_off, bytes, ub, up_off, bytes) ||
        bufs_partial_overlap(dub, dup_off, bytes, dyb, dy_off, bytes)) {
        return BM_ERR_ARG;
    }
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(gb) || is_private_buf(ub) ||
                        is_private_buf(dyb) || is_private_buf(dgb) ||
                        is_private_buf(dub);
    }
    return BM_OK;
}

bm_status bm_gpu_train_swiglu_bwd_encode(
    bm_gpu_train *eng, void *command_buffer, const bm_train_swiglu_desc *desc,
    void *gate_buf, size_t gate_off, void *up_buf, size_t up_off, void *dy_buf,
    size_t dy_off, void *dgate_buf, size_t dgate_off, void *dup_buf,
    size_t dup_off)
{
    @autoreleasepool {
        if (command_buffer == NULL) {
            return BM_ERR_ARG;
        }
        bm_status st = validate_swiglu_bwd_bufs(
            eng, desc, gate_buf, gate_off, up_buf, up_off, dy_buf, dy_off,
            dgate_buf, dgate_off, dup_buf, dup_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        return encode_swiglu_bwd_range(
            eng, cb, desc, (__bridge id<MTLBuffer>)gate_buf, gate_off,
            (__bridge id<MTLBuffer>)up_buf, up_off,
            (__bridge id<MTLBuffer>)dy_buf, dy_off,
            (__bridge id<MTLBuffer>)dgate_buf, dgate_off,
            (__bridge id<MTLBuffer>)dup_buf, dup_off, 0u, desc->count);
    }
}

// ---------------------------------------------------------------------------
// Public Blocking Execution APIs (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

static inline uint16_t host_f32_to_f16(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, sizeof b);
    return b;
}

static bm_train_mode resolve_mode(bm_train_mode mode, int any_priv,
                                  int can_hetero, int auto_prefers_cpu)
{
    if (mode == BM_TRAIN_GPU) {
        return BM_TRAIN_GPU;
    }
    if (mode == BM_TRAIN_CPU) {
        return BM_TRAIN_CPU;
    }
    if (mode == BM_TRAIN_HETERO) {
        return can_hetero ? BM_TRAIN_HETERO : BM_TRAIN_GPU;
    }
    // BM_TRAIN_AUTO
    if (any_priv) {
        return BM_TRAIN_GPU;
    }
    if (auto_prefers_cpu) {
        return BM_TRAIN_CPU;
    }
    return BM_TRAIN_GPU;
}

bm_status bm_gpu_train_xent(bm_gpu_train *eng, const bm_train_xent_desc *desc,
                            void *logits_buf, void *targets_buf, void *loss_buf,
                            void *dlogits_buf,
                            bm_train_xent_summary *summary_out,
                            double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_xent_bufs(eng, desc, logits_buf, 0u,
                                          targets_buf, 0u, loss_buf, 0u,
                                          dlogits_buf, 0u, NULL, 0u, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if ((eng->mode == BM_TRAIN_CPU || eng->mode == BM_TRAIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)logits_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)targets_buf;
        id<MTLBuffer> loss_b = (__bridge id<MTLBuffer>)loss_buf;
        id<MTLBuffer> dlb = (__bridge id<MTLBuffer>)dlogits_buf;

        uint64_t total_elems = (uint64_t)desc->rows * desc->vocab;
        bm_train_mode eff = resolve_mode(
            eng->mode, any_priv, desc->rows >= 2u, total_elems < 65536u);
        if (eff == BM_TRAIN_CPU) {
            return bm_cpu_train_xent(desc, lb.contents,
                                     (const int32_t *)tb.contents,
                                     (float *)loss_b.contents, dlb.contents,
                                     summary_out, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        if (eff == BM_TRAIN_GPU) {
            id<MTLBuffer> sum_b =
                summary_out != NULL ? eng->scalar_out_buf : nil;
            st = encode_xent_range(eng, cb, desc, lb, 0u, tb, 0u, loss_b, 0u,
                                   dlb, 0u, sum_b, 0u, 0u, desc->rows);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            if (st == BM_OK && summary_out != NULL) {
                memcpy(summary_out, eng->scalar_out_buf.contents,
                       sizeof *summary_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_TRAIN_HETERO: zero-merge row-band split [0, gpu_r) / [gpu_r, rows)
        uint64_t key = ((uint64_t)desc->rows << 32) ^ (uint64_t)desc->vocab ^
                       ((uint64_t)desc->dtype << 60);
        uint32_t gpu_r =
            (uint32_t)choose_split_count(eng, 0, key, desc->rows, 1u);
        st = encode_xent_range(eng, cb, desc, lb, 0u, tb, 0u, loss_b, 0u, dlb,
                               0u, nil, 0u, 0u, gpu_r);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        int want_ts =
            (gpu_ns_out != NULL) || ((eng->track[0].calls & 63u) < 4u);
        uint64_t sig = 0u;
        uint64_t t_commit = bm_cpu_now_ns();
        if (want_ts) {
            [cb commit];
        } else {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
            [cb commit];
        }
        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_train_xent_summary cpu_sum;
        memset(&cpu_sum, 0, sizeof cpu_sum);
        bm_status cst = bm_cpu_train_xent_rows(
            desc, lb.contents, (const int32_t *)tb.contents,
            (float *)loss_b.contents, dlb.contents, &cpu_sum, 0u, gpu_r,
            desc->rows);
        uint64_t t_cpu1 = bm_cpu_now_ns();
        bm_status gst = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            }
        } else {
            gst = wait_event_spin(eng, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 0, key, desc->rows, gpu_r,
                                 desc->rows - gpu_r, want_ts, cb, t_commit,
                                 t_cpu0, t_cpu1, t_wake, gpu_ns_out);
            if (summary_out != NULL) {
                const int32_t *tg = (const int32_t *)tb.contents;
                const float *lp = (const float *)loss_b.contents;
                double s = (double)cpu_sum.sum_loss;
                uint32_t act = cpu_sum.active_tokens;
                for (uint32_t r = 0u; r < gpu_r; r++) {
                    int32_t y = tg[r];
                    if (y != desc->ignore_index && y >= 0 &&
                        (uint32_t)y < desc->vocab) {
                        s += (double)lp[r];
                        act++;
                    }
                }
                summary_out->sum_loss = (float)s;
                summary_out->mean_loss =
                    act > 0u ? (float)(s / (double)act) : 0.0f;
                summary_out->active_tokens = act;
                summary_out->reserved = 0u;
            }
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}

bm_status bm_gpu_train_grad_norm(bm_gpu_train *eng,
                                 const bm_train_grad_gpu_tensor *tensors,
                                 uint32_t num_tensors, bm_train_dtype dtype,
                                 float max_norm, float eps,
                                 bm_train_grad_norm_out *out,
                                 double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_gnorm_tensors(
            eng, tensors, num_tensors, dtype, max_norm, eps, nil, 0u,
            &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if ((eng->mode == BM_TRAIN_CPU || eng->mode == BM_TRAIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        uint64_t total_elems = 0u;
        for (uint32_t t = 0u; t < num_tensors; t++) {
            total_elems += tensors[t].count;
        }
        int can_hetero = (num_tensors == 1u && tensors[0].count >= 64u) ||
                         (num_tensors >= 2u);
        bm_train_mode eff = resolve_mode(eng->mode, any_priv, can_hetero,
                                         total_elems < 131072u);
        if (eff == BM_TRAIN_CPU) {
            bm_train_grad_cpu_tensor *ct =
                (bm_train_grad_cpu_tensor *)malloc(num_tensors * sizeof *ct);
            if (ct == NULL) {
                return BM_ERR_MEMORY;
            }
            for (uint32_t t = 0u; t < num_tensors; t++) {
                id<MTLBuffer> gb = (__bridge id<MTLBuffer>)tensors[t].grad;
                ct[t].grad = (const uint8_t *)gb.contents + tensors[t].grad_off;
                ct[t].count = tensors[t].count;
            }
            st = bm_cpu_train_grad_norm(ct, num_tensors, dtype, max_norm, eps,
                                        out, 0u);
            free(ct);
            return st;
        }

        pthread_mutex_lock(&eng->lock);
        size_t priv_b = 256u * sizeof(float);
        size_t meta_b = (size_t)num_tensors * sizeof(gpu_gnorm_entry);
        st = ensure_exec_scratch_locked(eng, priv_b, meta_b);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        if (eff == BM_TRAIN_GPU) {
            st = encode_gnorm_internal(eng, cb, eng->exec_scratch, tensors,
                                       num_tensors, dtype, max_norm, eps,
                                       eng->scalar_out_buf, 0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            if (st == BM_OK) {
                memcpy(out, eng->scalar_out_buf.contents, sizeof *out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_TRAIN_HETERO
        uint64_t key = total_elems ^ ((uint64_t)num_tensors << 40) ^
                       ((uint64_t)dtype << 60);
        uint64_t gpu_n = 0u, cpu_n = 0u;
        bm_train_grad_gpu_tensor one_gpu;
        const bm_train_grad_gpu_tensor *gpu_list = tensors;
        uint32_t gpu_nt = num_tensors;
        uint32_t cpu_t0 = num_tensors;
        if (num_tensors == 1u) {
            gpu_n = choose_split_count(eng, 2, key, tensors[0].count, 32u);
            cpu_n = tensors[0].count - gpu_n;
            one_gpu = tensors[0];
            one_gpu.count = gpu_n;
            gpu_list = &one_gpu;
            gpu_nt = 1u;
        } else {
            gpu_nt =
                (uint32_t)choose_split_count(eng, 2, key, num_tensors, 1u);
            cpu_t0 = gpu_nt;
            for (uint32_t t = 0u; t < gpu_nt; t++) {
                gpu_n += tensors[t].count;
            }
            cpu_n = total_elems - gpu_n;
        }

        st = encode_gnorm_internal(eng, cb, eng->exec_scratch, gpu_list, gpu_nt,
                                   dtype, 0.0f, eps, eng->scalar_out_buf, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        int want_ts =
            (gpu_ns_out != NULL) || ((eng->track[2].calls & 63u) < 4u);
        uint64_t sig = 0u;
        uint64_t t_commit = bm_cpu_now_ns();
        if (want_ts) {
            [cb commit];
        } else {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
            [cb commit];
        }
        uint64_t t_cpu0 = bm_cpu_now_ns();
        double cpu_ss = 0.0;
        bm_status cst = BM_OK;
        if (num_tensors == 1u) {
            id<MTLBuffer> gb = (__bridge id<MTLBuffer>)tensors[0].grad;
            const void *ptr = (const uint8_t *)gb.contents + tensors[0].grad_off;
            cst = bm_cpu_train_grad_norm_range(ptr, gpu_n, tensors[0].count,
                                               dtype, 0u, &cpu_ss);
        } else {
            for (uint32_t t = cpu_t0; t < num_tensors && cst == BM_OK; t++) {
                id<MTLBuffer> gb = (__bridge id<MTLBuffer>)tensors[t].grad;
                const void *ptr =
                    (const uint8_t *)gb.contents + tensors[t].grad_off;
                double part = 0.0;
                cst = bm_cpu_train_grad_norm_range(ptr, 0u, tensors[t].count,
                                                   dtype, 0u, &part);
                cpu_ss += part;
            }
        }
        uint64_t t_cpu1 = bm_cpu_now_ns();
        bm_status gst = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            }
        } else {
            gst = wait_event_spin(eng, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 2, key, total_elems, gpu_n, cpu_n,
                                 want_ts, cb, t_commit, t_cpu0, t_cpu1, t_wake,
                                 gpu_ns_out);
            bm_train_grad_norm_out gout;
            memcpy(&gout, eng->scalar_out_buf.contents, sizeof gout);
            double tot_ss = (double)gout.norm * (double)gout.norm + cpu_ss;
            double norm = sqrt(tot_ss);
            double clip = 1.0;
            if (max_norm > 0.0f) {
                double ratio = (double)max_norm / (norm + (double)eps);
                clip = ratio < 1.0 ? ratio : 1.0;
            }
            out->norm = (float)norm;
            out->clip_scale = (float)clip;
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}

bm_status bm_gpu_train_adamw(bm_gpu_train *eng, const bm_train_adamw_desc *desc,
                             void *param_buf, void *grad_buf, void *m_buf,
                             void *v_buf, void *model_f16_buf,
                             void *clip_scale_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        if (desc == NULL) {
            return BM_ERR_ARG;
        }
        double bc1 = 0.0, bc2 = 0.0;
        bm_status st = check_adamw_hyper(desc, &bc1, &bc2);
        if (st != BM_OK) {
            return st;
        }
        if (desc->count == 0u) {
            return BM_ERR_RANGE;
        }
        int any_priv = 0;
        st = validate_adamw_one(eng, desc, desc->count, param_buf, 0u, grad_buf,
                                0u, m_buf, 0u, v_buf, 0u, model_f16_buf, 0u,
                                clip_scale_buf, 0u, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if ((eng->mode == BM_TRAIN_CPU || eng->mode == BM_TRAIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)param_buf;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)grad_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)m_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_buf;
        id<MTLBuffer> mfb = (__bridge id<MTLBuffer>)model_f16_buf;
        id<MTLBuffer> clipb = (__bridge id<MTLBuffer>)clip_scale_buf;

        bm_train_mode eff = resolve_mode(
            eng->mode, any_priv, desc->count >= 64u, desc->count < 65536u);
        if (eff == BM_TRAIN_CPU) {
            float extra = clipb != nil ? *(const float *)clipb.contents : 1.0f;
            return bm_cpu_train_adamw_range(
                desc, (float *)pb.contents, gb.contents, (float *)mb.contents,
                (float *)vb.contents,
                mfb != nil ? (uint16_t *)mfb.contents : NULL, extra, 0u,
                desc->count, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (eff == BM_TRAIN_GPU) {
            st = encode_adamw_range(eng, cb, desc, bc1, bc2, pb, 0u, gb, 0u, mb,
                                    0u, vb, 0u, mfb, 0u, clipb, 0u,
                                    desc->count);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_TRAIN_HETERO: 128B cache-line aligned disjoint split
        uint64_t key = desc->count ^ ((uint64_t)desc->grad_dtype << 60);
        uint64_t gpu_n = choose_split_count(eng, 1, key, desc->count, 32u);
        st = encode_adamw_range(eng, cb, desc, bc1, bc2, pb, 0u, gb, 0u, mb, 0u,
                                vb, 0u, mfb, 0u, clipb, 0u, gpu_n);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        int want_ts =
            (gpu_ns_out != NULL) || ((eng->track[1].calls & 63u) < 4u);
        uint64_t sig = 0u;
        uint64_t t_commit = bm_cpu_now_ns();
        if (want_ts) {
            [cb commit];
        } else {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
            [cb commit];
        }
        uint64_t t_cpu0 = bm_cpu_now_ns();
        float extra = clipb != nil ? *(const float *)clipb.contents : 1.0f;
        bm_status cst = bm_cpu_train_adamw_range(
            desc, (float *)pb.contents, gb.contents, (float *)mb.contents,
            (float *)vb.contents, mfb != nil ? (uint16_t *)mfb.contents : NULL,
            extra, gpu_n, desc->count, 0u);
        uint64_t t_cpu1 = bm_cpu_now_ns();
        bm_status gst = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            }
        } else {
            gst = wait_event_spin(eng, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 1, key, desc->count, gpu_n,
                                 desc->count - gpu_n, want_ts, cb, t_commit,
                                 t_cpu0, t_cpu1, t_wake, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}

bm_status bm_gpu_train_adamw_multi(bm_gpu_train *eng,
                                   const bm_train_adamw_desc *desc,
                                   const bm_train_adamw_gpu_tensor *tensors,
                                   uint32_t num_tensors, void *clip_scale_buf,
                                   double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        if (eng == NULL || tensors == NULL || num_tensors == 0u ||
            num_tensors > BM_TRAIN_MAX_MULTI_TENSORS) {
            return BM_ERR_ARG;
        }
        double bc1 = 0.0, bc2 = 0.0;
        bm_status st = check_adamw_hyper(desc, &bc1, &bc2);
        if (st != BM_OK) {
            return st;
        }
        int any_priv = 0;
        uint64_t total_elems = 0u;
        for (uint32_t t = 0u; t < num_tensors; t++) {
            int tp = 0;
            st = validate_adamw_one(
                eng, desc, tensors[t].count, tensors[t].param,
                tensors[t].param_off, tensors[t].grad, tensors[t].grad_off,
                tensors[t].m, tensors[t].m_off, tensors[t].v, tensors[t].v_off,
                tensors[t].model_param_f16, tensors[t].model_param_f16_off,
                clip_scale_buf, 0u, &tp);
            if (st != BM_OK) {
                return st;
            }
            any_priv |= tp;
            total_elems += tensors[t].count;
        }
        if ((eng->mode == BM_TRAIN_CPU || eng->mode == BM_TRAIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> clipb = (__bridge id<MTLBuffer>)clip_scale_buf;
        bm_train_mode eff = resolve_mode(
            eng->mode, any_priv, num_tensors >= 2u, total_elems < 65536u);
        if (eff == BM_TRAIN_CPU) {
            float extra = clipb != nil ? *(const float *)clipb.contents : 1.0f;
            for (uint32_t t = 0u; t < num_tensors; t++) {
                id<MTLBuffer> pb = (__bridge id<MTLBuffer>)tensors[t].param;
                id<MTLBuffer> gb = (__bridge id<MTLBuffer>)tensors[t].grad;
                id<MTLBuffer> mb = (__bridge id<MTLBuffer>)tensors[t].m;
                id<MTLBuffer> vb = (__bridge id<MTLBuffer>)tensors[t].v;
                id<MTLBuffer> mfb =
                    (__bridge id<MTLBuffer>)tensors[t].model_param_f16;
                st = bm_cpu_train_adamw_range(
                    desc,
                    (float *)((uint8_t *)pb.contents + tensors[t].param_off),
                    (const uint8_t *)gb.contents + tensors[t].grad_off,
                    (float *)((uint8_t *)mb.contents + tensors[t].m_off),
                    (float *)((uint8_t *)vb.contents + tensors[t].v_off),
                    mfb != nil ? (uint16_t *)((uint8_t *)mfb.contents +
                                              tensors[t].model_param_f16_off)
                               : NULL,
                    extra, 0u, tensors[t].count, 0u);
                if (st != BM_OK) {
                    return st;
                }
            }
            return BM_OK;
        }

        pthread_mutex_lock(&eng->lock);
        size_t meta_b = (size_t)num_tensors * sizeof(gpu_adamw_entry);
        st = ensure_exec_scratch_locked(eng, 0u, meta_b);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (eff == BM_TRAIN_GPU) {
            st = encode_adamw_multi_internal(eng, cb, eng->exec_scratch, desc,
                                             bc1, bc2, tensors, num_tensors,
                                             clipb, 0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_TRAIN_HETERO across tensor list
        uint64_t key = total_elems ^ ((uint64_t)num_tensors << 40);
        uint32_t gpu_nt =
            (uint32_t)choose_split_count(eng, 1, key, num_tensors, 1u);
        st = encode_adamw_multi_internal(eng, cb, eng->exec_scratch, desc, bc1,
                                         bc2, tensors, gpu_nt, clipb, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        uint64_t sig = 0u;
        int want_ts = gpu_ns_out != NULL;
        if (want_ts) {
            [cb commit];
        } else {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
            [cb commit];
        }
        float extra = clipb != nil ? *(const float *)clipb.contents : 1.0f;
        bm_status cst = BM_OK;
        for (uint32_t t = gpu_nt; t < num_tensors && cst == BM_OK; t++) {
            id<MTLBuffer> pb = (__bridge id<MTLBuffer>)tensors[t].param;
            id<MTLBuffer> gb = (__bridge id<MTLBuffer>)tensors[t].grad;
            id<MTLBuffer> mb = (__bridge id<MTLBuffer>)tensors[t].m;
            id<MTLBuffer> vb = (__bridge id<MTLBuffer>)tensors[t].v;
            id<MTLBuffer> mfb =
                (__bridge id<MTLBuffer>)tensors[t].model_param_f16;
            cst = bm_cpu_train_adamw_range(
                desc, (float *)((uint8_t *)pb.contents + tensors[t].param_off),
                (const uint8_t *)gb.contents + tensors[t].grad_off,
                (float *)((uint8_t *)mb.contents + tensors[t].m_off),
                (float *)((uint8_t *)vb.contents + tensors[t].v_off),
                mfb != nil ? (uint16_t *)((uint8_t *)mfb.contents +
                                          tensors[t].model_param_f16_off)
                           : NULL,
                extra, 0u, tensors[t].count, 0u);
        }
        bm_status gst = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else {
                CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gst = wait_event_spin(eng, sig);
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}

bm_status bm_gpu_train_sdpa_fwd_lse(bm_gpu_train *eng,
                                    const bm_train_sdpa_desc *desc, void *q_buf,
                                    void *k_buf, void *v_buf, void *o_buf,
                                    void *lse_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_sdpa_fwd_bufs(eng, desc, q_buf, 0u, k_buf, 0u,
                                              v_buf, 0u, o_buf, 0u, lse_buf, 0u,
                                              &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if ((eng->mode == BM_TRAIN_CPU || eng->mode == BM_TRAIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> qb = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> kb = (__bridge id<MTLBuffer>)k_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)o_buf;
        id<MTLBuffer> lseb = (__bridge id<MTLBuffer>)lse_buf;

        uint32_t total_g = desc->batch * desc->heads_kv;
        bm_train_mode eff = resolve_mode(eng->mode, any_priv, total_g >= 2u, 0);
        if (eff == BM_TRAIN_CPU) {
            return bm_cpu_train_sdpa_fwd_lse(desc, qb.contents, kb.contents,
                                             vb.contents, ob.contents,
                                             (float *)lseb.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (eff == BM_TRAIN_GPU) {
            st = encode_sdpa_fwd_groups(eng, cb, desc, qb, 0u, kb, 0u, vb, 0u,
                                        ob, 0u, lseb, 0u, 0u, total_g);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = ((uint64_t)total_g << 32) ^ ((uint64_t)desc->seq_q << 16) ^
                       (uint64_t)desc->seq_kv;
        uint32_t gpu_g =
            (uint32_t)choose_split_count(eng, 3, key, total_g, 1u);
        st = encode_sdpa_fwd_groups(eng, cb, desc, qb, 0u, kb, 0u, vb, 0u, ob,
                                    0u, lseb, 0u, 0u, gpu_g);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        int want_ts =
            (gpu_ns_out != NULL) || ((eng->track[3].calls & 63u) < 4u);
        uint64_t sig = 0u;
        uint64_t t_commit = bm_cpu_now_ns();
        if (want_ts) {
            [cb commit];
        } else {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
            [cb commit];
        }
        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_train_sdpa_fwd_lse_groups(
            desc, qb.contents, kb.contents, vb.contents, ob.contents,
            (float *)lseb.contents, 0u, gpu_g, total_g);
        uint64_t t_cpu1 = bm_cpu_now_ns();
        bm_status gst = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            }
        } else {
            gst = wait_event_spin(eng, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 3, key, total_g, gpu_g, total_g - gpu_g,
                                 want_ts, cb, t_commit, t_cpu0, t_cpu1, t_wake,
                                 gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}

bm_status bm_gpu_train_sdpa_bwd(bm_gpu_train *eng,
                                const bm_train_sdpa_desc *desc,
                                const bm_train_sdpa_bwd_gpu_bufs *bufs,
                                double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_sdpa_bwd_bufs(eng, desc, bufs, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if ((eng->mode == BM_TRAIN_CPU || eng->mode == BM_TRAIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> qb = (__bridge id<MTLBuffer>)bufs->q;
        id<MTLBuffer> kb = (__bridge id<MTLBuffer>)bufs->k;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)bufs->v;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)bufs->o;
        id<MTLBuffer> dob = (__bridge id<MTLBuffer>)bufs->do_buf;
        id<MTLBuffer> lseb = (__bridge id<MTLBuffer>)bufs->lse;
        id<MTLBuffer> dqb = (__bridge id<MTLBuffer>)bufs->dq;
        id<MTLBuffer> dkb = (__bridge id<MTLBuffer>)bufs->dk;
        id<MTLBuffer> dvb = (__bridge id<MTLBuffer>)bufs->dv;

        uint32_t total_g = desc->batch * desc->heads_kv;
        bm_train_mode eff = resolve_mode(eng->mode, any_priv, total_g >= 2u, 0);
        if (eff == BM_TRAIN_CPU) {
            return bm_cpu_train_sdpa_bwd(
                desc, (const uint8_t *)qb.contents + bufs->q_off,
                (const uint8_t *)kb.contents + bufs->k_off,
                (const uint8_t *)vb.contents + bufs->v_off,
                (const uint8_t *)ob.contents + bufs->o_off,
                (const uint8_t *)dob.contents + bufs->do_off,
                (const float *)((const uint8_t *)lseb.contents + bufs->lse_off),
                (uint8_t *)dqb.contents + bufs->dq_off,
                (uint8_t *)dkb.contents + bufs->dk_off,
                (uint8_t *)dvb.contents + bufs->dv_off, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        size_t dvec_b =
            (size_t)desc->batch * desc->heads_q * desc->seq_q * sizeof(float);
        st = ensure_exec_scratch_locked(eng, dvec_b, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (eff == BM_TRAIN_GPU) {
            st = encode_sdpa_bwd_groups(eng, cb, eng->exec_scratch.privBuf,
                                        desc, bufs, 0u, total_g);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = ((uint64_t)total_g << 32) ^ ((uint64_t)desc->seq_q << 16) ^
                       (uint64_t)desc->seq_kv;
        uint32_t gpu_g =
            (uint32_t)choose_split_count(eng, 4, key, total_g, 1u);
        st = encode_sdpa_bwd_groups(eng, cb, eng->exec_scratch.privBuf, desc,
                                    bufs, 0u, gpu_g);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        int want_ts =
            (gpu_ns_out != NULL) || ((eng->track[4].calls & 63u) < 4u);
        uint64_t sig = 0u;
        uint64_t t_commit = bm_cpu_now_ns();
        if (want_ts) {
            [cb commit];
        } else {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
            [cb commit];
        }
        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_train_sdpa_bwd_groups(
            desc, (const uint8_t *)qb.contents + bufs->q_off,
            (const uint8_t *)kb.contents + bufs->k_off,
            (const uint8_t *)vb.contents + bufs->v_off,
            (const uint8_t *)ob.contents + bufs->o_off,
            (const uint8_t *)dob.contents + bufs->do_off,
            (const float *)((const uint8_t *)lseb.contents + bufs->lse_off),
            (uint8_t *)dqb.contents + bufs->dq_off,
            (uint8_t *)dkb.contents + bufs->dk_off,
            (uint8_t *)dvb.contents + bufs->dv_off, 0u, gpu_g, total_g);
        uint64_t t_cpu1 = bm_cpu_now_ns();
        bm_status gst = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            }
        } else {
            gst = wait_event_spin(eng, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 4, key, total_g, gpu_g, total_g - gpu_g,
                                 want_ts, cb, t_commit, t_cpu0, t_cpu1, t_wake,
                                 gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}

bm_status bm_gpu_train_rmsnorm_bwd(bm_gpu_train *eng,
                                   const bm_train_rmsnorm_desc *desc,
                                   void *x_buf, void *weight_buf, void *dy_buf,
                                   void *dx_buf, void *dweight_buf,
                                   double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_rmsnorm_bwd_bufs(
            eng, desc, x_buf, 0u, weight_buf, 0u, dy_buf, 0u, dx_buf, 0u,
            dweight_buf, 0u, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if ((eng->mode == BM_TRAIN_CPU || eng->mode == BM_TRAIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)weight_buf;
        id<MTLBuffer> dyb = (__bridge id<MTLBuffer>)dy_buf;
        id<MTLBuffer> dxb = (__bridge id<MTLBuffer>)dx_buf;
        id<MTLBuffer> dwb = (__bridge id<MTLBuffer>)dweight_buf;

        uint64_t total_elems = (uint64_t)desc->rows * desc->dim;
        bm_train_mode eff = resolve_mode(
            eng->mode, any_priv, desc->rows >= 2u, total_elems < 65536u);
        if (eff == BM_TRAIN_CPU) {
            return bm_cpu_train_rmsnorm_bwd(desc, xb.contents, wb.contents,
                                            dyb.contents, dxb.contents,
                                            dwb.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        uint32_t n_parts = choose_rms_parts(desc->rows, desc->dim);
        size_t part_b =
            (size_t)n_parts * rms_part_stride(desc->dim) * sizeof(float);
        st = ensure_exec_scratch_locked(eng, part_b, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (eff == BM_TRAIN_GPU) {
            st = encode_rmsnorm_bwd_range(
                eng, cb, eng->exec_scratch.privBuf, desc, xb, 0u, wb, 0u, dyb,
                0u, dxb, 0u, dwb, 0u, (uint32_t)desc->dtype, 0u, desc->rows);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_TRAIN_HETERO
        size_t dw_f32_b = (size_t)desc->dim * sizeof(float);
        st = ensure_hetero_dw_locked(eng, dw_f32_b);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        float *cpu_dw = (float *)malloc(dw_f32_b);
        if (cpu_dw == NULL) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_MEMORY;
        }
        uint64_t key = ((uint64_t)desc->rows << 32) ^ (uint64_t)desc->dim ^
                       ((uint64_t)desc->dtype << 60);
        uint32_t gpu_r =
            (uint32_t)choose_split_count(eng, 5, key, desc->rows, 1u);
        st = encode_rmsnorm_bwd_range(eng, cb, eng->exec_scratch.privBuf, desc,
                                      xb, 0u, wb, 0u, dyb, 0u, dxb, 0u,
                                      eng->hetero_dw_gpu, 0u, 0u, 0u, gpu_r);
        if (st != BM_OK) {
            free(cpu_dw);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        int want_ts =
            (gpu_ns_out != NULL) || ((eng->track[5].calls & 63u) < 4u);
        uint64_t sig = 0u;
        uint64_t t_commit = bm_cpu_now_ns();
        if (want_ts) {
            [cb commit];
        } else {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
            [cb commit];
        }
        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_train_rmsnorm_bwd_rows(
            desc, xb.contents, wb.contents, dyb.contents, dxb.contents, cpu_dw,
            0u, gpu_r, desc->rows);
        uint64_t t_cpu1 = bm_cpu_now_ns();
        bm_status gst = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            }
        } else {
            gst = wait_event_spin(eng, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 5, key, desc->rows, gpu_r,
                                 desc->rows - gpu_r, want_ts, cb, t_commit,
                                 t_cpu0, t_cpu1, t_wake, gpu_ns_out);
            const float *gdw = (const float *)eng->hetero_dw_gpu.contents;
            if (desc->dtype == BM_TRAIN_F32) {
                float *dst = (float *)dwb.contents;
                for (uint32_t j = 0u; j < desc->dim; j++) {
                    dst[j] = gdw[j] + cpu_dw[j];
                }
            } else {
                uint16_t *dst = (uint16_t *)dwb.contents;
                for (uint32_t j = 0u; j < desc->dim; j++) {
                    dst[j] = host_f32_to_f16(gdw[j] + cpu_dw[j]);
                }
            }
        }
        free(cpu_dw);
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}

bm_status bm_gpu_train_swiglu_bwd(bm_gpu_train *eng,
                                  const bm_train_swiglu_desc *desc,
                                  void *gate_buf, void *up_buf, void *dy_buf,
                                  void *dgate_buf, void *dup_buf,
                                  double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    @autoreleasepool {
        int any_priv = 0;
        bm_status st = validate_swiglu_bwd_bufs(
            eng, desc, gate_buf, 0u, up_buf, 0u, dy_buf, 0u, dgate_buf, 0u,
            dup_buf, 0u, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if ((eng->mode == BM_TRAIN_CPU || eng->mode == BM_TRAIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)gate_buf;
        id<MTLBuffer> ub = (__bridge id<MTLBuffer>)up_buf;
        id<MTLBuffer> dyb = (__bridge id<MTLBuffer>)dy_buf;
        id<MTLBuffer> dgb = (__bridge id<MTLBuffer>)dgate_buf;
        id<MTLBuffer> dub = (__bridge id<MTLBuffer>)dup_buf;

        bm_train_mode eff = resolve_mode(
            eng->mode, any_priv, desc->count >= 128u, desc->count < 65536u);
        if (eff == BM_TRAIN_CPU) {
            return bm_cpu_train_swiglu_bwd(desc, gb.contents, ub.contents,
                                           dyb.contents, dgb.contents,
                                           dub.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (eff == BM_TRAIN_GPU) {
            st = encode_swiglu_bwd_range(eng, cb, desc, gb, 0u, ub, 0u, dyb, 0u,
                                         dgb, 0u, dub, 0u, 0u, desc->count);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_TRAIN_HETERO: 128B cache-line aligned split
        uint64_t key = desc->count ^ ((uint64_t)desc->dtype << 60);
        uint64_t step = (desc->dtype == BM_TRAIN_F16) ? 64u : 32u;
        uint64_t gpu_n = choose_split_count(eng, 6, key, desc->count, step);
        st = encode_swiglu_bwd_range(eng, cb, desc, gb, 0u, ub, 0u, dyb, 0u,
                                     dgb, 0u, dub, 0u, 0u, gpu_n);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        int want_ts =
            (gpu_ns_out != NULL) || ((eng->track[6].calls & 63u) < 4u);
        uint64_t sig = 0u;
        uint64_t t_commit = bm_cpu_now_ns();
        if (want_ts) {
            [cb commit];
        } else {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
            [cb commit];
        }
        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_train_swiglu_bwd_range(
            desc, gb.contents, ub.contents, dyb.contents, dgb.contents,
            dub.contents, gpu_n, desc->count, 0u);
        uint64_t t_cpu1 = bm_cpu_now_ns();
        bm_status gst = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            }
        } else {
            gst = wait_event_spin(eng, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 6, key, desc->count, gpu_n,
                                 desc->count - gpu_n, want_ts, cb, t_commit,
                                 t_cpu0, t_cpu1, t_wake, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}
