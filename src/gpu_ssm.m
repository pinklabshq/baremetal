// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/ssm.h>
#include <baremetal/timing.h>

// Hidden CPU slice entry points defined in src/cpu_ssm.c.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_ssm_ssd_slice(const bm_ssm_ssd_desc *desc, const void *x,
                     const float *dt, const float *a, const void *b,
                     const void *c, const float *d, const float *dt_bias,
                     const void *z, const float *state_in, void *y,
                     float *state_out, uint32_t bh_begin, uint32_t bh_end,
                     uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_ssm_step_slice(const bm_ssm_ssd_desc *desc, const void *x,
                      const float *dt, const float *a, const void *b,
                      const void *c, const float *d, const float *dt_bias,
                      const void *z, const float *state_in, void *y,
                      float *state_out, uint32_t bh_begin, uint32_t bh_end,
                      uint32_t threads);

#define SSM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define SSM_HETERO_RATE_WEIGHT 0.5
#define SSM_HETERO_SNAP_RATIO 1.35
#define SSM_HETERO_OVERHEAD_CAP_NS 2000000ull
#define SSM_HETERO_HYSTERESIS 0.02
#define SSM_HETERO_MIN_FRAC 0.45
#define SSM_HETERO_MAX_FRAC 0.90

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline size_t ssm_elem_bytes(bm_ssm_dtype dt)
{
    return dt == BM_SSM_F16 ? sizeof(uint16_t) : sizeof(float);
}

static inline int is_buf_private(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_buf_range(id<MTLBuffer> buf, size_t off, size_t need,
                                  size_t align)
{
    if (buf == nil) {
        return 0;
    }
    if ((off % align) != 0u) {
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

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

// ---------------------------------------------------------------------------
// Shared MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_ssd_params {
    uint32_t B;
    uint32_t L;
    uint32_t H;
    uint32_t P;
    uint32_t N;
    uint32_t G;
    uint32_t Q;
    uint32_t K;
    uint32_t bh_start;
    uint32_t bh_count;
    uint32_t bg_start;
    uint32_t bg_count;
    uint32_t flags;
    uint32_t opt_mask; // bit0:d, bit1:dt_bias, bit2:z, bit3:state_in, bit4:state_out
    float dt_min;
    float dt_max;
} gpu_ssd_params;

typedef struct gpu_conv1d_params {
    uint32_t B;
    uint32_t L;
    uint32_t C;
    uint32_t W;
    uint32_t flags;
    uint32_t opt_mask; // bit0:bias, bit1:state_in, bit2:state_out
    uint32_t pad0;
    uint32_t pad1;
} gpu_conv1d_params;

enum {
    SSM_OPT_D = 1u << 0,
    SSM_OPT_DT_BIAS = 1u << 1,
    SSM_OPT_Z = 1u << 2,
    SSM_OPT_STATE_IN = 1u << 3,
    SSM_OPT_STATE_OUT = 1u << 4,
    SSM_CONV_OPT_BIAS = 1u << 0,
    SSM_CONV_OPT_STATE_IN = 1u << 1,
    SSM_CONV_OPT_STATE_OUT = 1u << 2,
};

// ---------------------------------------------------------------------------
// Unified MSL Source (compiled under MTLMathModeSafe for SSM_IS_F16=1 and 0)
// Explicit named-scalar simdgroup_matrix accumulators c00..c13 (never arrays!)
// ---------------------------------------------------------------------------

static NSString *ssm_metal_source(void)
{
    return @
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "\n"
    "#if SSM_IS_F16\n"
    "typedef half SsmT;\n"
    "typedef half2 SsmT2;\n"
    "typedef half4 SsmT4;\n"
    "typedef vec<half, 8> SsmT8;\n"
    "typedef half MmaCB;\n"
    "static inline float4 load_lo4(const device half *p) {\n"
    "    return float4(*reinterpret_cast<const device half4 *>(p));\n"
    "}\n"
    "static inline void load8_f32(const device half *p, thread float4 &lo, thread float4 &hi) {\n"
    "    vec<half, 8> v = *reinterpret_cast<const device vec<half, 8> *>(p);\n"
    "    lo = float4(v.lo); hi = float4(v.hi);\n"
    "}\n"
    "static inline void store8_f32(device half *p, float4 lo, float4 hi) {\n"
    "    *reinterpret_cast<device vec<half, 8> *>(p) = vec<half, 8>(half4(lo), half4(hi));\n"
    "}\n"
    "#else\n"
    "typedef float SsmT;\n"
    "typedef float2 SsmT2;\n"
    "typedef float4 SsmT4;\n"
    "typedef float MmaCB;\n"
    "static inline float4 load_lo4(const device float *p) {\n"
    "    return *reinterpret_cast<const device float4 *>(p);\n"
    "}\n"
    "static inline void load8_f32(const device float *p, thread float4 &lo, thread float4 &hi) {\n"
    "    lo = *reinterpret_cast<const device float4 *>(p);\n"
    "    hi = *reinterpret_cast<const device float4 *>(p + 4u);\n"
    "}\n"
    "static inline void store8_f32(device float *p, float4 lo, float4 hi) {\n"
    "    *reinterpret_cast<device float4 *>(p) = lo;\n"
    "    *reinterpret_cast<device float4 *>(p + 4u) = hi;\n"
    "}\n"
    "#endif\n"
    "\n"
    "struct SsdParams {\n"
    "    uint B, L, H, P, N, G, Q, K;\n"
    "    uint bh_start, bh_count, bg_start, bg_count;\n"
    "    uint flags, opt_mask;\n"
    "    float dt_min, dt_max;\n"
    "};\n"
    "\n"
    "struct Conv1dParams {\n"
    "    uint B, L, C, W, flags, opt_mask, pad0, pad1;\n"
    "};\n"
    "\n"
    "static inline float silu_safe(float z) {\n"
    "    float e = exp(-fabs(z));\n"
    "    return z >= 0.0f ? (z / (1.0f + e)) : ((z * e) / (1.0f + e));\n"
    "}\n"
    "\n"
    "static inline float dt_proc(float dtv, float bias, uint flags, float dmin, float dmax) {\n"
    "    float v = dtv + bias;\n"
    "    if ((flags & 1u) != 0u) {\n"
    "        v = (v > 20.0f) ? v : log(1.0f + exp(v));\n"
    "    }\n"
    "    if (dmax > dmin) {\n"
    "        v = clamp(v, dmin, dmax);\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "\n"
    "// ================= SSD STAGE 0: CUMSUM & SCALES =================\n"
    "// Grid: (bh_count, K), 32 threads (1 simdgroup)\n"
    "kernel void ssd_stage0(\n"
    "    const device float *dt [[buffer(0)]], const device float *A [[buffer(1)]],\n"
    "    const device float *dt_bias [[buffer(2)]],\n"
    "    device float *dA_cs [[buffer(3)]], device float *dA_raw [[buffer(4)]],\n"
    "    device float *dt_sc [[buffer(5)]], device float *tail_scale [[buffer(6)]],\n"
    "    device float *eneg_dt [[buffer(7)]], device uint *chunk_fact [[buffer(8)]],\n"
    "    constant SsdParams &pr [[buffer(9)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint bhl = tgid.x, c = tgid.y;\n"
    "    uint bh = pr.bh_start + bhl;\n"
    "    uint b = bh / pr.H, h = bh - b * pr.H;\n"
    "    uint Q = pr.Q, t0 = c * Q, Qc = min(Q, pr.L - t0);\n"
    "    float ah = A[h];\n"
    "    float bhb = ((pr.opt_mask & 2u) != 0u) ? dt_bias[h] : 0.0f;\n"
    "    ulong ob = ((ulong)bhl * pr.K + c) * Q;\n"
    "\n"
    "    threadgroup float s_da[256];\n"
    "    threadgroup float s_dt[256];\n"
    "    float local_min_da = 0.0f;\n"
    "    for (uint i = sgl; i < Q; i += 32u) {\n"
    "        float dv = 0.0f;\n"
    "        if (i < Qc) {\n"
    "            dv = dt_proc(dt[((ulong)b * pr.L + (t0 + i)) * pr.H + h],\n"
    "                         bhb, pr.flags, pr.dt_min, pr.dt_max);\n"
    "        }\n"
    "        float dav = dv * ah;\n"
    "        s_dt[i] = dv;\n"
    "        s_da[i] = dav;\n"
    "        dA_raw[ob + i] = dav;\n"
    "        dt_sc[ob + i] = dv;\n"
    "        if (dav < local_min_da) local_min_da = dav;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float carry = 0.0f;\n"
    "    float lmin_cs = 0.0f, lmax_cs = 0.0f;\n"
    "    uint Q32 = (Q + 31u) & ~31u;\n"
    "    for (uint blk = 0u; blk < Q32; blk += 32u) {\n"
    "        uint idx = blk + sgl;\n"
    "        float v = (idx < Qc) ? s_da[idx] : 0.0f;\n"
    "        float p = simd_prefix_inclusive_sum(v) + carry;\n"
    "        if (idx < Q) {\n"
    "            dA_cs[ob + idx] = p;\n"
    "            if (idx < Qc) {\n"
    "                if (p < lmin_cs) lmin_cs = p;\n"
    "                if (p > lmax_cs) lmax_cs = p;\n"
    "            }\n"
    "        }\n"
    "        carry = simd_broadcast(p, 31u);\n"
    "    }\n"
    "    float min_da = simd_min(local_min_da);\n"
    "    float min_cs = simd_min(lmin_cs);\n"
    "    float max_cs = simd_max(lmax_cs);\n"
    "#if SSM_IS_F16\n"
    "    const float cs_lim = 20.0f;\n"
    "#else\n"
    "    const float cs_lim = 16.0f;\n"
    "#endif\n"
    "    uint fact = (min_cs >= -cs_lim && max_cs <= cs_lim && min_da >= -16.0f) ? 1u : 0u;\n"
    "    if (sgl == 0u) {\n"
    "        chunk_fact[(ulong)bhl * pr.K + c] = fact;\n"
    "    }\n"
    "\n"
    "    // Exact backwards tail sum for Stage 1\n"
    "    float bcarry = 0.0f;\n"
    "    for (int blk = (int)Q32 - 32; blk >= 0; blk -= 32) {\n"
    "        uint idx = (uint)blk + (31u - sgl);\n"
    "        float v = (idx + 1u < Qc) ? s_da[idx + 1u] : 0.0f;\n"
    "        float p = simd_prefix_inclusive_sum(v) + bcarry;\n"
    "        if (idx < Q) {\n"
    "            float pe = max(p, -104.0f);\n"
    "            tail_scale[ob + idx] = (idx < Qc) ? (exp(pe) * s_dt[idx]) : 0.0f;\n"
    "            eneg_dt[ob + idx] = (idx < Qc && fact != 0u) ? (s_dt[idx] * exp(-dA_cs[ob + idx])) : 0.0f;\n"
    "        }\n"
    "        bcarry = max(simd_broadcast(p, 31u), -104.0f);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ================= SSD STAGE 1: dH = X_scaled^T @ B =================\n"
    "// Fast 64x64 tile (P%8==0 && N%8==0), 8 simdgroups (256 thr), 8 named acc\n"
    "kernel void ssd_stage1_fast(\n"
    "    const device SsmT *X [[buffer(0)]], const device SsmT *B [[buffer(1)]],\n"
    "    const device float *tail_scale [[buffer(2)]], device float *H_st [[buffer(3)]],\n"
    "    constant SsdParams &pr [[buffer(4)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint bhc = tgid.z, bhl = bhc / pr.K, c = bhc - bhl * pr.K;\n"
    "    uint bh = pr.bh_start + bhl;\n"
    "    uint b = bh / pr.H, h = bh - b * pr.H, g = h / (pr.H / pr.G);\n"
    "    uint p0 = tgid.y * 64u, n0 = tgid.x * 64u;\n"
    "    uint Q = pr.Q, t0 = c * Q, Qc = min(Q, pr.L - t0);\n"
    "    ulong ts_off = ((ulong)bhl * pr.K + c) * Q;\n"
    "\n"
    "    threadgroup float4 smem_v[600];\n"
    "    threadgroup float *As = reinterpret_cast<threadgroup float *>(smem_v);\n"
    "    threadgroup float *Bs = As + 1280u;\n"
    "    threadgroup float s_ts[256];\n"
    "    if (lid < Q) s_ts[lid] = tail_scale[ts_off + lid];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    simdgroup_matrix<float, 8, 8> c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
    "    uint sgr = (sg >> 1) * 16u, sgc = (sg & 1u) * 32u;\n"
    "\n"
    "    const ulong x_stride = (ulong)pr.H * pr.P;\n"
    "    const ulong b_stride = (ulong)pr.G * pr.N;\n"
    "    const device SsmT *x_base = X + (((ulong)b * pr.L + t0) * pr.H + h) * pr.P + p0;\n"
    "    const device SsmT *b_base = B + (((ulong)b * pr.L + t0) * pr.G + g) * pr.N + n0;\n"
    "    uint role = lid >> 7, id = lid & 127u, lk = id >> 3, lcol = (id & 7u) * 8u;\n"
    "\n"
    "    for (uint q0 = 0u; q0 < Qc; q0 += 16u) {\n"
    "        uint q = q0 + lk;\n"
    "        if (role == 0u) {\n"
    "            float4 lo = float4(0.0f), hi = float4(0.0f);\n"
    "            if (q < Qc && p0 + lcol < pr.P) {\n"
    "                float ts = s_ts[q];\n"
    "                load8_f32(x_base + (ulong)q * x_stride + lcol, lo, hi);\n"
    "                lo *= ts; hi *= ts;\n"
    "            }\n"
    "            As[(lcol + 0u) * 20u + lk] = lo.x; As[(lcol + 1u) * 20u + lk] = lo.y;\n"
    "            As[(lcol + 2u) * 20u + lk] = lo.z; As[(lcol + 3u) * 20u + lk] = lo.w;\n"
    "            As[(lcol + 4u) * 20u + lk] = hi.x; As[(lcol + 5u) * 20u + lk] = hi.y;\n"
    "            As[(lcol + 6u) * 20u + lk] = hi.z; As[(lcol + 7u) * 20u + lk] = hi.w;\n"
    "        } else {\n"
    "            float4 lo = float4(0.0f), hi = float4(0.0f);\n"
    "            if (q < Qc && n0 + lcol < pr.N) {\n"
    "                load8_f32(b_base + (ulong)q * b_stride + lcol, lo, hi);\n"
    "            }\n"
    "            *reinterpret_cast<threadgroup float4 *>(Bs + lk * 68u + lcol) = lo;\n"
    "            *reinterpret_cast<threadgroup float4 *>(Bs + lk * 68u + lcol + 4u) = hi;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_matrix<float, 8, 8> a0, a1, b0, b1;\n"
    "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "            simdgroup_load(a0, As + (sgr + 0u) * 20u + kk, 20u);\n"
    "            simdgroup_load(a1, As + (sgr + 8u) * 20u + kk, 20u);\n"
    "            simdgroup_load(b0, Bs + kk * 68u + sgc + 0u, 68u);\n"
    "            simdgroup_load(b1, Bs + kk * 68u + sgc + 8u, 68u);\n"
    "            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "            simdgroup_load(b0, Bs + kk * 68u + sgc + 16u, 68u);\n"
    "            simdgroup_multiply_accumulate(c01, a0, b1, c01); simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "            simdgroup_load(b1, Bs + kk * 68u + sgc + 24u, 68u);\n"
    "            simdgroup_multiply_accumulate(c02, a0, b0, c02); simdgroup_multiply_accumulate(c12, a1, b0, c12);\n"
    "            simdgroup_multiply_accumulate(c03, a0, b1, c03); simdgroup_multiply_accumulate(c13, a1, b1, c13);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    device float *dst = H_st + ((ulong)bhl * pr.K + c) * pr.P * pr.N;\n"
    "    if (p0 + 64u <= pr.P && n0 + 64u <= pr.N) {\n"
    "        simdgroup_store(c00, dst + (p0 + sgr + 0u) * pr.N + (n0 + sgc + 0u), pr.N);\n"
    "        simdgroup_store(c01, dst + (p0 + sgr + 0u) * pr.N + (n0 + sgc + 8u), pr.N);\n"
    "        simdgroup_store(c02, dst + (p0 + sgr + 0u) * pr.N + (n0 + sgc + 16u), pr.N);\n"
    "        simdgroup_store(c03, dst + (p0 + sgr + 0u) * pr.N + (n0 + sgc + 24u), pr.N);\n"
    "        simdgroup_store(c10, dst + (p0 + sgr + 8u) * pr.N + (n0 + sgc + 0u), pr.N);\n"
    "        simdgroup_store(c11, dst + (p0 + sgr + 8u) * pr.N + (n0 + sgc + 8u), pr.N);\n"
    "        simdgroup_store(c12, dst + (p0 + sgr + 8u) * pr.N + (n0 + sgc + 16u), pr.N);\n"
    "        simdgroup_store(c13, dst + (p0 + sgr + 8u) * pr.N + (n0 + sgc + 24u), pr.N);\n"
    "    } else {\n"
    "        // Edge tile bounds-checked store via 2 bands in As+Bs\n"
    "        for (uint band = 0u; band < 2u; band++) {\n"
    "            if ((sg >> 2) == band) {\n"
    "                uint lr = ((sg >> 1) & 1u) * 16u;\n"
    "                simdgroup_store(c00, As + (lr + 0u) * 68u + sgc + 0u, 68u);\n"
    "                simdgroup_store(c01, As + (lr + 0u) * 68u + sgc + 8u, 68u);\n"
    "                simdgroup_store(c02, As + (lr + 0u) * 68u + sgc + 16u, 68u);\n"
    "                simdgroup_store(c03, As + (lr + 0u) * 68u + sgc + 24u, 68u);\n"
    "                simdgroup_store(c10, As + (lr + 8u) * 68u + sgc + 0u, 68u);\n"
    "                simdgroup_store(c11, As + (lr + 8u) * 68u + sgc + 8u, 68u);\n"
    "                simdgroup_store(c12, As + (lr + 8u) * 68u + sgc + 16u, 68u);\n"
    "                simdgroup_store(c13, As + (lr + 8u) * 68u + sgc + 24u, 68u);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint u = lid; u < 2048u; u += 256u) {\n"
    "                uint er = u >> 6, ec = u & 63u;\n"
    "                uint gp = p0 + band * 32u + er, gn = n0 + ec;\n"
    "                if (gp < pr.P && gn < pr.N) dst[(ulong)gp * pr.N + gn] = As[er * 68u + ec];\n"
    "            }\n"
    "            if (band == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// General Stage 1 fallback for any P, N in 1..256\n"
    "kernel void ssd_stage1_gen(\n"
    "    const device SsmT *X [[buffer(0)]], const device SsmT *B [[buffer(1)]],\n"
    "    const device float *tail_scale [[buffer(2)]], device float *H_st [[buffer(3)]],\n"
    "    constant SsdParams &pr [[buffer(4)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    uint bhc = tgid.z, bhl = bhc / pr.K, c = bhc - bhl * pr.K;\n"
    "    uint bh = pr.bh_start + bhl;\n"
    "    uint b = bh / pr.H, h = bh - b * pr.H, g = h / (pr.H / pr.G);\n"
    "    uint idx = tgid.x * 128u + lid;\n"
    "    uint pn = pr.P * pr.N;\n"
    "    if (idx >= pn) return;\n"
    "    uint p = idx / pr.N, n = idx - p * pr.N;\n"
    "    uint Q = pr.Q, t0 = c * Q, Qc = min(Q, pr.L - t0);\n"
    "    ulong ts_off = ((ulong)bhl * pr.K + c) * Q;\n"
    "    float acc = 0.0f;\n"
    "    for (uint q = 0u; q < Qc; q++) {\n"
    "        ulong xi = (((ulong)b * pr.L + (t0 + q)) * pr.H + h) * pr.P + p;\n"
    "        ulong bi = (((ulong)b * pr.L + (t0 + q)) * pr.G + g) * pr.N + n;\n"
    "        acc = fma(float(X[xi]) * tail_scale[ts_off + q], float(B[bi]), acc);\n"
    "    }\n"
    "    H_st[((ulong)bhl * pr.K + c) * pn + idx] = acc;\n"
    "}\n"
    "\n"
    "// ================= SSD STAGE 2: IN-PLACE STATE SCAN =================\n"
    "kernel void ssd_stage2_f4(\n"
    "    device float *H_st [[buffer(0)]], const device float *dA_cs [[buffer(1)]],\n"
    "    const device float *state_in [[buffer(2)]], device float *state_out [[buffer(3)]],\n"
    "    constant SsdParams &pr [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    uint bhl = tgid.y, bh = pr.bh_start + bhl;\n"
    "    uint pn4 = (pr.P * pr.N) >> 2;\n"
    "    uint idx = tgid.x * 128u + lid;\n"
    "    if (idx >= pn4) return;\n"
    "    device float4 *h4 = reinterpret_cast<device float4 *>(H_st) + (ulong)bhl * pr.K * pn4;\n"
    "    const device float *cs = dA_cs + (ulong)bhl * pr.K * pr.Q;\n"
    "    float4 cur = ((pr.opt_mask & 8u) != 0u)\n"
    "                     ? reinterpret_cast<const device float4 *>(state_in)[(ulong)bh * pn4 + idx]\n"
    "                     : float4(0.0f);\n"
    "    for (uint c = 0u; c < pr.K; c++) {\n"
    "        float4 dh = h4[(ulong)c * pn4 + idx];\n"
    "        h4[(ulong)c * pn4 + idx] = cur;\n"
    "        uint Qc = min(pr.Q, pr.L - c * pr.Q);\n"
    "        float dec = exp(max(cs[(ulong)c * pr.Q + (Qc - 1u)], -104.0f));\n"
    "        cur = fma(float4(dec), cur, dh);\n"
    "    }\n"
    "    if ((pr.opt_mask & 16u) != 0u) {\n"
    "        reinterpret_cast<device float4 *>(state_out)[(ulong)bh * pn4 + idx] = cur;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void ssd_stage2_gen(\n"
    "    device float *H_st [[buffer(0)]], const device float *dA_cs [[buffer(1)]],\n"
    "    const device float *state_in [[buffer(2)]], device float *state_out [[buffer(3)]],\n"
    "    constant SsdParams &pr [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    uint bhl = tgid.y, bh = pr.bh_start + bhl;\n"
    "    uint pn = pr.P * pr.N;\n"
    "    uint idx = tgid.x * 128u + lid;\n"
    "    if (idx >= pn) return;\n"
    "    device float *hp = H_st + (ulong)bhl * pr.K * pn;\n"
    "    const device float *cs = dA_cs + (ulong)bhl * pr.K * pr.Q;\n"
    "    float cur = ((pr.opt_mask & 8u) != 0u) ? state_in[(ulong)bh * pn + idx] : 0.0f;\n"
    "    for (uint c = 0u; c < pr.K; c++) {\n"
    "        float dh = hp[(ulong)c * pn + idx];\n"
    "        hp[(ulong)c * pn + idx] = cur;\n"
    "        uint Qc = min(pr.Q, pr.L - c * pr.Q);\n"
    "        float dec = exp(max(cs[(ulong)c * pr.Q + (Qc - 1u)], -104.0f));\n"
    "        cur = fma(dec, cur, dh);\n"
    "    }\n"
    "    if ((pr.opt_mask & 16u) != 0u) {\n"
    "        state_out[(ulong)bh * pn + idx] = cur;\n"
    "    }\n"
    "}\n"
    "\n"
    "// ================= SSD STAGE 3a: G-SHARED LOWER-TRI CB =================\n"
    "kernel void ssd_stage3a_cb_fast(\n"
    "    const device SsmT *C [[buffer(0)]], const device SsmT *B [[buffer(1)]],\n"
    "    device float *CB [[buffer(2)]], constant SsdParams &pr [[buffer(3)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint i0 = tgid.y * 64u, j0 = tgid.x * 64u;\n"
    "    if (i0 < j0) return;\n"
    "    uint bgc = tgid.z, bgl = bgc / pr.K, c = bgc - bgl * pr.K;\n"
    "    uint bg = pr.bg_start + bgl;\n"
    "    uint b = bg / pr.G, g = bg - b * pr.G;\n"
    "    uint Q = pr.Q, t0 = c * Q, Qc = min(Q, pr.L - t0);\n"
    "\n"
    "#if SSM_IS_F16\n"
    "    threadgroup half Cs[64 * 24];\n"
    "    threadgroup half Bs[16 * 72];\n"
    "    const uint cs_ld = 24u, bs_ld = 72u;\n"
    "#else\n"
    "    threadgroup float Cs[64 * 20];\n"
    "    threadgroup float Bs[16 * 68];\n"
    "    const uint cs_ld = 20u, bs_ld = 68u;\n"
    "#endif\n"
    "    simdgroup_matrix<float, 8, 8> c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
    "    uint sgr = (sg >> 1) * 16u, sgc = (sg & 1u) * 32u;\n"
    "    const ulong stride = (ulong)pr.G * pr.N;\n"
    "    const device SsmT *c_base = C + (((ulong)b * pr.L + t0) * pr.G + g) * pr.N;\n"
    "    const device SsmT *b_base = B + (((ulong)b * pr.L + t0) * pr.G + g) * pr.N;\n"
    "    uint role = lid >> 7, id = lid & 127u, r = id >> 1, col8 = (id & 1u) * 8u;\n"
    "\n"
    "    for (uint n0 = 0u; n0 < pr.N; n0 += 16u) {\n"
    "#if SSM_IS_F16\n"
    "        if (role == 0u) {\n"
    "            vec<half, 8> cv = (i0 + r < Qc && n0 + col8 < pr.N)\n"
    "                                  ? *reinterpret_cast<const device vec<half, 8> *>(c_base + (ulong)(i0 + r) * stride + n0 + col8)\n"
    "                                  : vec<half, 8>(0.0h);\n"
    "            *reinterpret_cast<threadgroup vec<half, 8> *>(Cs + r * cs_ld + col8) = cv;\n"
    "        } else {\n"
    "            vec<half, 8> bv = (j0 + r < Qc && n0 + col8 < pr.N)\n"
    "                                  ? *reinterpret_cast<const device vec<half, 8> *>(b_base + (ulong)(j0 + r) * stride + n0 + col8)\n"
    "                                  : vec<half, 8>(0.0h);\n"
    "            Bs[(col8 + 0u) * bs_ld + r] = bv[0]; Bs[(col8 + 1u) * bs_ld + r] = bv[1];\n"
    "            Bs[(col8 + 2u) * bs_ld + r] = bv[2]; Bs[(col8 + 3u) * bs_ld + r] = bv[3];\n"
    "            Bs[(col8 + 4u) * bs_ld + r] = bv[4]; Bs[(col8 + 5u) * bs_ld + r] = bv[5];\n"
    "            Bs[(col8 + 6u) * bs_ld + r] = bv[6]; Bs[(col8 + 7u) * bs_ld + r] = bv[7];\n"
    "        }\n"
    "#else\n"
    "        if (role == 0u) {\n"
    "            float4 lo = float4(0.0f), hi = float4(0.0f);\n"
    "            if (i0 + r < Qc && n0 + col8 < pr.N) load8_f32(c_base + (ulong)(i0 + r) * stride + n0 + col8, lo, hi);\n"
    "            *reinterpret_cast<threadgroup float4 *>(Cs + r * cs_ld + col8) = lo;\n"
    "            *reinterpret_cast<threadgroup float4 *>(Cs + r * cs_ld + col8 + 4u) = hi;\n"
    "        } else {\n"
    "            float4 lo = float4(0.0f), hi = float4(0.0f);\n"
    "            if (j0 + r < Qc && n0 + col8 < pr.N) load8_f32(b_base + (ulong)(j0 + r) * stride + n0 + col8, lo, hi);\n"
    "            Bs[(col8 + 0u) * bs_ld + r] = lo.x; Bs[(col8 + 1u) * bs_ld + r] = lo.y;\n"
    "            Bs[(col8 + 2u) * bs_ld + r] = lo.z; Bs[(col8 + 3u) * bs_ld + r] = lo.w;\n"
    "            Bs[(col8 + 4u) * bs_ld + r] = hi.x; Bs[(col8 + 5u) * bs_ld + r] = hi.y;\n"
    "            Bs[(col8 + 6u) * bs_ld + r] = hi.z; Bs[(col8 + 7u) * bs_ld + r] = hi.w;\n"
    "        }\n"
    "#endif\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        simdgroup_matrix<MmaCB, 8, 8> a0, a1, b0, b1;\n"
    "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "            simdgroup_load(a0, Cs + (sgr + 0u) * cs_ld + kk, cs_ld);\n"
    "            simdgroup_load(a1, Cs + (sgr + 8u) * cs_ld + kk, cs_ld);\n"
    "            simdgroup_load(b0, Bs + kk * bs_ld + sgc + 0u, bs_ld);\n"
    "            simdgroup_load(b1, Bs + kk * bs_ld + sgc + 8u, bs_ld);\n"
    "            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "            simdgroup_load(b0, Bs + kk * bs_ld + sgc + 16u, bs_ld);\n"
    "            simdgroup_multiply_accumulate(c01, a0, b1, c01); simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "            simdgroup_load(b1, Bs + kk * bs_ld + sgc + 24u, bs_ld);\n"
    "            simdgroup_multiply_accumulate(c02, a0, b0, c02); simdgroup_multiply_accumulate(c12, a1, b0, c12);\n"
    "            simdgroup_multiply_accumulate(c03, a0, b1, c03); simdgroup_multiply_accumulate(c13, a1, b1, c13);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    device float *dst = CB + ((ulong)bgl * pr.K + c) * Q * Q;\n"
    "    simdgroup_store(c00, dst + (i0 + sgr + 0u) * Q + (j0 + sgc + 0u), Q);\n"
    "    simdgroup_store(c01, dst + (i0 + sgr + 0u) * Q + (j0 + sgc + 8u), Q);\n"
    "    simdgroup_store(c02, dst + (i0 + sgr + 0u) * Q + (j0 + sgc + 16u), Q);\n"
    "    simdgroup_store(c03, dst + (i0 + sgr + 0u) * Q + (j0 + sgc + 24u), Q);\n"
    "    simdgroup_store(c10, dst + (i0 + sgr + 8u) * Q + (j0 + sgc + 0u), Q);\n"
    "    simdgroup_store(c11, dst + (i0 + sgr + 8u) * Q + (j0 + sgc + 8u), Q);\n"
    "    simdgroup_store(c12, dst + (i0 + sgr + 8u) * Q + (j0 + sgc + 16u), Q);\n"
    "    simdgroup_store(c13, dst + (i0 + sgr + 8u) * Q + (j0 + sgc + 24u), Q);\n"
    "}\n"
    "\n"
    "kernel void ssd_stage3a_cb_gen(\n"
    "    const device SsmT *C [[buffer(0)]], const device SsmT *B [[buffer(1)]],\n"
    "    device float *CB [[buffer(2)]], constant SsdParams &pr [[buffer(3)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    uint bgc = tgid.z, bgl = bgc / pr.K, c = bgc - bgl * pr.K;\n"
    "    uint bg = pr.bg_start + bgl, b = bg / pr.G, g = bg - b * pr.G;\n"
    "    uint Q = pr.Q, t0 = c * Q, Qc = min(Q, pr.L - t0);\n"
    "    uint idx = tgid.x * 128u + lid;\n"
    "    if (idx >= Q * Q) return;\n"
    "    uint i = idx / Q, j = idx - i * Q;\n"
    "    float acc = 0.0f;\n"
    "    if (i < Qc && j <= i) {\n"
    "        ulong ci = (((ulong)b * pr.L + (t0 + i)) * pr.G + g) * pr.N;\n"
    "        ulong bi = (((ulong)b * pr.L + (t0 + j)) * pr.G + g) * pr.N;\n"
    "        for (uint n = 0u; n < pr.N; n++) acc = fma(float(C[ci + n]), float(B[bi + n]), acc);\n"
    "    }\n"
    "    CB[((ulong)bgl * pr.K + c) * Q * Q + idx] = acc;\n"
    "}\n"
    "\n"
    "// ================= SSD STAGE 3: FUSED OFF + DIAG + D + SILU =================\n"
    "kernel void ssd_stage3_fast(\n"
    "    const device SsmT *X [[buffer(0)]], const device SsmT *C [[buffer(1)]],\n"
    "    const device float *H_prev [[buffer(2)]], const device float *CB [[buffer(3)]],\n"
    "    const device float *dA_cs [[buffer(4)]], const device float *dA_raw [[buffer(5)]],\n"
    "    const device float *dt_sc [[buffer(6)]], const device float *eneg_dt [[buffer(7)]],\n"
    "    const device uint *chunk_fact [[buffer(8)]], const device float *D [[buffer(9)]],\n"
    "    const device SsmT *Z [[buffer(10)]], device SsmT *Y [[buffer(11)]],\n"
    "    constant SsdParams &pr [[buffer(12)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint bhc = tgid.z, bhl = bhc / pr.K, c = bhc - bhl * pr.K;\n"
    "    uint bh = pr.bh_start + bhl;\n"
    "    uint b = bh / pr.H, h = bh - b * pr.H, g = h / (pr.H / pr.G);\n"
    "    uint bg = b * pr.G + g, bgl = bg - pr.bg_start;\n"
    "    uint p0 = tgid.x * 64u, i0 = tgid.y * 64u;\n"
    "    uint Q = pr.Q, t0 = c * Q, Qc = min(Q, pr.L - t0);\n"
    "    ulong qoff = ((ulong)bhl * pr.K + c) * Q;\n"
    "    uint fact = chunk_fact[(ulong)bhl * pr.K + c];\n"
    "\n"
    "    // Unified 9.6 KB smem (As 1280 + Bs 1088 = 2368 floats; reused for 32x68 epilogue!)\n"
    "    threadgroup float4 smem_v[600];\n"
    "    threadgroup float *As = reinterpret_cast<threadgroup float *>(smem_v);\n"
    "    threadgroup float *Bs = As + 1280u;\n"
    "    threadgroup float s_aux[256]; // eneg_dt (fact) OR dA_raw (segsum)\n"
    "    threadgroup float s_dt[256];\n"
    "    threadgroup float s_expa[64];\n"
    "    threadgroup float s_run[64];\n"
    "\n"
    "    if (lid < Q) {\n"
    "        s_aux[lid] = fact != 0u ? eneg_dt[qoff + lid] : dA_raw[qoff + lid];\n"
    "        s_dt[lid] = dt_sc[qoff + lid];\n"
    "    }\n"
    "    if (lid < 64u) {\n"
    "        s_expa[lid] = (i0 + lid < Qc) ? exp(max(dA_cs[qoff + i0 + lid], -104.0f)) : 0.0f;\n"
    "        s_run[lid] = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    simdgroup_matrix<float, 8, 8> c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
    "    simdgroup_matrix<float, 8, 8> c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
    "    uint sgr = (sg >> 1) * 16u, sgc = (sg & 1u) * 32u;\n"
    "\n"
    "    const ulong c_stride = (ulong)pr.G * pr.N;\n"
    "    const ulong x_stride = (ulong)pr.H * pr.P;\n"
    "    const device SsmT *c_base = C + (((ulong)b * pr.L + t0 + i0) * pr.G + g) * pr.N;\n"
    "    const device float *hp_base = H_prev + ((ulong)bhl * pr.K + c) * pr.P * pr.N + (ulong)p0 * pr.N;\n"
    "    uint role = lid >> 7, id = lid & 127u;\n"
    "    uint cr = id >> 1, ck = (id & 1u) * 8u;\n"
    "\n"
    "    // Pass 1: Off-diagonal C @ H_prev^T (scaled by exp(a_i) in Pass 1 only if !fact)\n"
    "    for (uint n0 = 0u; n0 < pr.N; n0 += 16u) {\n"
    "        if (role == 0u) {\n"
    "            float4 lo = float4(0.0f), hi = float4(0.0f);\n"
    "            if (i0 + cr < Qc && n0 + ck < pr.N) {\n"
    "                load8_f32(c_base + (ulong)cr * c_stride + n0 + ck, lo, hi);\n"
    "                if (fact == 0u) { float ea = s_expa[cr]; lo *= ea; hi *= ea; }\n"
    "            }\n"
    "            *reinterpret_cast<threadgroup float4 *>(As + cr * 20u + ck) = lo;\n"
    "            *reinterpret_cast<threadgroup float4 *>(As + cr * 20u + ck + 4u) = hi;\n"
    "        } else {\n"
    "            float4 hlo = float4(0.0f), hhi = float4(0.0f);\n"
    "            if (p0 + cr < pr.P && n0 + ck < pr.N) {\n"
    "                hlo = *reinterpret_cast<const device float4 *>(hp_base + (ulong)cr * pr.N + n0 + ck);\n"
    "                hhi = *reinterpret_cast<const device float4 *>(hp_base + (ulong)cr * pr.N + n0 + ck + 4u);\n"
    "            }\n"
    "            Bs[(ck + 0u) * 68u + cr] = hlo.x; Bs[(ck + 1u) * 68u + cr] = hlo.y;\n"
    "            Bs[(ck + 2u) * 68u + cr] = hlo.z; Bs[(ck + 3u) * 68u + cr] = hlo.w;\n"
    "            Bs[(ck + 4u) * 68u + cr] = hhi.x; Bs[(ck + 5u) * 68u + cr] = hhi.y;\n"
    "            Bs[(ck + 6u) * 68u + cr] = hhi.z; Bs[(ck + 7u) * 68u + cr] = hhi.w;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        simdgroup_matrix<float, 8, 8> a0, a1, b0, b1;\n"
    "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "            simdgroup_load(a0, As + (sgr + 0u) * 20u + kk, 20u);\n"
    "            simdgroup_load(a1, As + (sgr + 8u) * 20u + kk, 20u);\n"
    "            simdgroup_load(b0, Bs + kk * 68u + sgc + 0u, 68u);\n"
    "            simdgroup_load(b1, Bs + kk * 68u + sgc + 8u, 68u);\n"
    "            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "            simdgroup_load(b0, Bs + kk * 68u + sgc + 16u, 68u);\n"
    "            simdgroup_multiply_accumulate(c01, a0, b1, c01); simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "            simdgroup_load(b1, Bs + kk * 68u + sgc + 24u, 68u);\n"
    "            simdgroup_multiply_accumulate(c02, a0, b0, c02); simdgroup_multiply_accumulate(c12, a1, b0, c12);\n"
    "            simdgroup_multiply_accumulate(c03, a0, b1, c03); simdgroup_multiply_accumulate(c13, a1, b1, c13);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    // Pass 2: Intra-chunk causal (CB * L) @ (dt * X)\n"
    "    const device float *cb_p = CB + ((ulong)bgl * pr.K + c) * Q * Q;\n"
    "    const device SsmT *x_base = X + (((ulong)b * pr.L + t0) * pr.H + h) * pr.P + p0;\n"
    "    uint j_end = min(i0 + 64u, Qc);\n"
    "    uint xk = id >> 3, xcol = (id & 7u) * 8u;\n"
    "\n"
    "    if (fact != 0u) {\n"
    "        // FAST FACTORIZED ZERO-EXP PATH: zero exp() inside inner loop!\n"
    "        for (uint j0 = 0u; j0 < j_end; j0 += 16u) {\n"
    "            if (role == 0u) {\n"
    "                uint mr = id >> 1, mk = (id & 1u) * 8u;\n"
    "                uint ii = i0 + mr;\n"
    "                float4 mlo = float4(0.0f), mhi = float4(0.0f);\n"
    "                if (ii < Qc && j0 + mk <= ii) {\n"
    "                    float4 cb0 = *reinterpret_cast<const device float4 *>(cb_p + ii * Q + j0 + mk);\n"
    "                    mlo = float4((j0+mk+0u<=ii)?cb0.x:0.0f, (j0+mk+1u<=ii)?cb0.y:0.0f,\n"
    "                                 (j0+mk+2u<=ii)?cb0.z:0.0f, (j0+mk+3u<=ii)?cb0.w:0.0f);\n"
    "                    if (j0 + mk + 4u <= ii) {\n"
    "                        float4 cb1 = *reinterpret_cast<const device float4 *>(cb_p + ii * Q + j0 + mk + 4u);\n"
    "                        mhi = float4((j0+mk+4u<=ii)?cb1.x:0.0f, (j0+mk+5u<=ii)?cb1.y:0.0f,\n"
    "                                     (j0+mk+6u<=ii)?cb1.z:0.0f, (j0+mk+7u<=ii)?cb1.w:0.0f);\n"
    "                    }\n"
    "                }\n"
    "                *reinterpret_cast<threadgroup float4 *>(As + mr * 20u + mk) = mlo;\n"
    "                *reinterpret_cast<threadgroup float4 *>(As + mr * 20u + mk + 4u) = mhi;\n"
    "            } else {\n"
    "                uint jj = j0 + xk;\n"
    "                float4 lo = float4(0.0f), hi = float4(0.0f);\n"
    "                if (jj < Qc && p0 + xcol < pr.P) {\n"
    "                    float sc = s_aux[jj];\n"
    "                    load8_f32(x_base + (ulong)jj * x_stride + xcol, lo, hi);\n"
    "                    lo *= sc; hi *= sc;\n"
    "                }\n"
    "                *reinterpret_cast<threadgroup float4 *>(Bs + xk * 68u + xcol) = lo;\n"
    "                *reinterpret_cast<threadgroup float4 *>(Bs + xk * 68u + xcol + 4u) = hi;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            simdgroup_matrix<float, 8, 8> a0, a1, b0, b1;\n"
    "            for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "                simdgroup_load(a0, As + (sgr + 0u) * 20u + kk, 20u);\n"
    "                simdgroup_load(a1, As + (sgr + 8u) * 20u + kk, 20u);\n"
    "                simdgroup_load(b0, Bs + kk * 68u + sgc + 0u, 68u);\n"
    "                simdgroup_load(b1, Bs + kk * 68u + sgc + 8u, 68u);\n"
    "                simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "                simdgroup_load(b0, Bs + kk * 68u + sgc + 16u, 68u);\n"
    "                simdgroup_multiply_accumulate(c01, a0, b1, c01); simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "                simdgroup_load(b1, Bs + kk * 68u + sgc + 24u, 68u);\n"
    "                simdgroup_multiply_accumulate(c02, a0, b0, c02); simdgroup_multiply_accumulate(c12, a1, b0, c12);\n"
    "                simdgroup_multiply_accumulate(c03, a0, b1, c03); simdgroup_multiply_accumulate(c13, a1, b1, c13);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    } else if (j_end > 0u) {\n"
    "        // OVERFLOW-SAFE EXACT BACKWARDS SEGSUM PATH (handles dA = -20, -100, etc.)\n"
    "        int j_last = (int)(((j_end - 1u) / 16u) * 16u);\n"
    "        for (int j0s = j_last; j0s >= 0; j0s -= 16) {\n"
    "            uint j0 = (uint)j0s;\n"
    "            if (lid < 64u) {\n"
    "                uint r = lid, ii = i0 + r;\n"
    "                float sr = s_run[r];\n"
    "                for (int ks = 15; ks >= 0; ks--) {\n"
    "                    uint k = (uint)ks, jj = j0 + k;\n"
    "                    float v = 0.0f;\n"
    "                    if (ii < Qc && jj <= ii) {\n"
    "                        if (jj < ii) sr = max(sr + s_aux[jj + 1u], -104.0f);\n"
    "                        v = (sr > -104.0f) ? (cb_p[ii * Q + jj] * exp(sr)) : 0.0f;\n"
    "                    }\n"
    "                    As[r * 20u + k] = v;\n"
    "                }\n"
    "                s_run[r] = sr;\n"
    "            } else if (role == 1u) {\n"
    "                uint jj = j0 + xk;\n"
    "                float4 lo = float4(0.0f), hi = float4(0.0f);\n"
    "                if (jj < Qc && p0 + xcol < pr.P) {\n"
    "                    float dtv = s_dt[jj];\n"
    "                    load8_f32(x_base + (ulong)jj * x_stride + xcol, lo, hi);\n"
    "                    lo *= dtv; hi *= dtv;\n"
    "                }\n"
    "                *reinterpret_cast<threadgroup float4 *>(Bs + xk * 68u + xcol) = lo;\n"
    "                *reinterpret_cast<threadgroup float4 *>(Bs + xk * 68u + xcol + 4u) = hi;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            simdgroup_matrix<float, 8, 8> a0, a1, b0, b1;\n"
    "            for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "                simdgroup_load(a0, As + (sgr + 0u) * 20u + kk, 20u);\n"
    "                simdgroup_load(a1, As + (sgr + 8u) * 20u + kk, 20u);\n"
    "                simdgroup_load(b0, Bs + kk * 68u + sgc + 0u, 68u);\n"
    "                simdgroup_load(b1, Bs + kk * 68u + sgc + 8u, 68u);\n"
    "                simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "                simdgroup_load(b0, Bs + kk * 68u + sgc + 16u, 68u);\n"
    "                simdgroup_multiply_accumulate(c01, a0, b1, c01); simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "                simdgroup_load(b1, Bs + kk * 68u + sgc + 24u, 68u);\n"
    "                simdgroup_multiply_accumulate(c02, a0, b0, c02); simdgroup_multiply_accumulate(c12, a1, b0, c12);\n"
    "                simdgroup_multiply_accumulate(c03, a0, b1, c03); simdgroup_multiply_accumulate(c13, a1, b1, c13);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // 2-band coalesced epilogue reusing smem_v\n"
    "    bool has_d = (pr.opt_mask & 1u) != 0u;\n"
    "    bool has_z = (pr.opt_mask & 4u) != 0u;\n"
    "    float dh = has_d ? D[h] : 0.0f;\n"
    "    const device SsmT *x_ep = X + (((ulong)b * pr.L + t0 + i0) * pr.H + h) * pr.P + p0;\n"
    "    const device SsmT *z_ep = Z + (((ulong)b * pr.L + t0 + i0) * pr.H + h) * pr.P + p0;\n"
    "    device SsmT *y_ep = Y + (((ulong)b * pr.L + t0 + i0) * pr.H + h) * pr.P + p0;\n"
    "    for (uint band = 0u; band < 2u; band++) {\n"
    "        if ((sg >> 2) == band) {\n"
    "            uint lr = ((sg >> 1) & 1u) * 16u;\n"
    "            simdgroup_store(c00, As + (lr + 0u) * 68u + sgc + 0u, 68u);\n"
    "            simdgroup_store(c01, As + (lr + 0u) * 68u + sgc + 8u, 68u);\n"
    "            simdgroup_store(c02, As + (lr + 0u) * 68u + sgc + 16u, 68u);\n"
    "            simdgroup_store(c03, As + (lr + 0u) * 68u + sgc + 24u, 68u);\n"
    "            simdgroup_store(c10, As + (lr + 8u) * 68u + sgc + 0u, 68u);\n"
    "            simdgroup_store(c11, As + (lr + 8u) * 68u + sgc + 8u, 68u);\n"
    "            simdgroup_store(c12, As + (lr + 8u) * 68u + sgc + 16u, 68u);\n"
    "            simdgroup_store(c13, As + (lr + 8u) * 68u + sgc + 24u, 68u);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint er = lid >> 3, ec = (lid & 7u) * 8u;\n"
    "        uint gr = band * 32u + er;\n"
    "        if (i0 + gr < Qc && p0 + ec < pr.P) {\n"
    "            float4 v0 = *reinterpret_cast<threadgroup float4 *>(As + er * 68u + ec);\n"
    "            float4 v1 = *reinterpret_cast<threadgroup float4 *>(As + er * 68u + ec + 4u);\n"
    "            if (fact != 0u) { float ea = s_expa[gr]; v0 *= ea; v1 *= ea; }\n"
    "            ulong roff = (ulong)gr * x_stride + ec;\n"
    "            if (has_d) {\n"
    "                float4 xl, xh; load8_f32(x_ep + roff, xl, xh);\n"
    "                v0 = fma(float4(dh), xl, v0); v1 = fma(float4(dh), xh, v1);\n"
    "            }\n"
    "            if (has_z) {\n"
    "                float4 zl, zh; load8_f32(z_ep + roff, zl, zh);\n"
    "                v0 *= float4(silu_safe(zl.x), silu_safe(zl.y), silu_safe(zl.z), silu_safe(zl.w));\n"
    "                v1 *= float4(silu_safe(zh.x), silu_safe(zh.y), silu_safe(zh.z), silu_safe(zh.w));\n"
    "            }\n"
    "            store8_f32(y_ep + roff, v0, v1);\n"
    "        }\n"
    "        if (band == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "// General Stage 3 fallback for any P, N, Q in 1..256\n"
    "kernel void ssd_stage3_gen(\n"
    "    const device SsmT *X [[buffer(0)]], const device SsmT *C [[buffer(1)]],\n"
    "    const device float *H_prev [[buffer(2)]], const device float *CB [[buffer(3)]],\n"
    "    const device float *dA_cs [[buffer(4)]], const device float *dA_raw [[buffer(5)]],\n"
    "    const device float *dt_sc [[buffer(6)]], const device float *eneg_dt [[buffer(7)]],\n"
    "    const device uint *chunk_fact [[buffer(8)]], const device float *D [[buffer(9)]],\n"
    "    const device SsmT *Z [[buffer(10)]], device SsmT *Y [[buffer(11)]],\n"
    "    constant SsdParams &pr [[buffer(12)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    (void)eneg_dt; (void)chunk_fact;\n"
    "    uint bhc = tgid.z, bhl = bhc / pr.K, c = bhc - bhl * pr.K;\n"
    "    uint bh = pr.bh_start + bhl;\n"
    "    uint b = bh / pr.H, h = bh - b * pr.H, g = h / (pr.H / pr.G);\n"
    "    uint bg = b * pr.G + g, bgl = bg - pr.bg_start;\n"
    "    uint Q = pr.Q, t0 = c * Q, Qc = min(Q, pr.L - t0);\n"
    "    uint idx = tgid.x * 128u + lid;\n"
    "    if (idx >= Qc * pr.P) return;\n"
    "    uint i = idx / pr.P, p = idx - i * pr.P;\n"
    "    ulong qoff = ((ulong)bhl * pr.K + c) * Q;\n"
    "    ulong hp_off = (((ulong)bhl * pr.K + c) * pr.P + p) * pr.N;\n"
    "    ulong ci = (((ulong)b * pr.L + (t0 + i)) * pr.G + g) * pr.N;\n"
    "    float yoff = 0.0f;\n"
    "    for (uint n = 0u; n < pr.N; n++) yoff = fma(float(C[ci + n]), H_prev[hp_off + n], yoff);\n"
    "    float acc = yoff * exp(max(dA_cs[qoff + i], -104.0f));\n"
    "    const device float *cb_row = CB + (((ulong)bgl * pr.K + c) * Q + i) * Q;\n"
    "    float sr = 0.0f;\n"
    "    for (int js = (int)i; js >= 0; js--) {\n"
    "        uint j = (uint)js;\n"
    "        if (j < i) sr = max(sr + dA_raw[qoff + j + 1u], -104.0f);\n"
    "        if (sr > -104.0f) {\n"
    "            ulong xj = (((ulong)b * pr.L + (t0 + j)) * pr.H + h) * pr.P + p;\n"
    "            acc = fma(cb_row[j] * exp(sr), dt_sc[qoff + j] * float(X[xj]), acc);\n"
    "        }\n"
    "    }\n"
    "    ulong yi = (((ulong)b * pr.L + (t0 + i)) * pr.H + h) * pr.P + p;\n"
    "    if ((pr.opt_mask & 1u) != 0u) acc = fma(D[h], float(X[yi]), acc);\n"
    "    if ((pr.opt_mask & 4u) != 0u) acc *= silu_safe(float(Z[yi]));\n"
    "    Y[yi] = SsmT(acc);\n"
    "}\n"
    "\n"
    "// ================= RECURRENT STEP KERNELS (seq_len == 1) =================\n"
    "// Fast N == 128: 4 simdgroups (128 thr), 2 TGs per (b,h) for P>=64, float4/tid\n"
    "kernel void step_fast_n128(\n"
    "    const device SsmT *X [[buffer(0)]], const device float *dt [[buffer(1)]],\n"
    "    const device float *A [[buffer(2)]], const device SsmT *B [[buffer(3)]],\n"
    "    const device SsmT *C [[buffer(4)]], const device float *D [[buffer(5)]],\n"
    "    const device float *dt_bias [[buffer(6)]], const device SsmT *Z [[buffer(7)]],\n"
    "    const device float *s_in [[buffer(8)]], device SsmT *Y [[buffer(9)]],\n"
    "    device float *s_out [[buffer(10)]], constant SsdParams &pr [[buffer(11)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint bh = pr.bh_start + tgid.x;\n"
    "    uint b = bh / pr.H, h = bh - b * pr.H, g = h / (pr.H / pr.G);\n"
    "    float bhb = ((pr.opt_mask & 2u) != 0u) ? dt_bias[h] : 0.0f;\n"
    "    float delta = dt_proc(dt[bh], bhb, pr.flags, pr.dt_min, pr.dt_max);\n"
    "    float decay = exp(max(delta * A[h], -104.0f));\n"
    "    bool has_d = (pr.opt_mask & 1u) != 0u;\n"
    "    bool has_z = (pr.opt_mask & 4u) != 0u;\n"
    "    bool has_si = (pr.opt_mask & 8u) != 0u;\n"
    "    bool has_so = (pr.opt_mask & 16u) != 0u;\n"
    "    float dh = has_d ? D[h] : 0.0f;\n"
    "    ulong bc_off = ((ulong)b * pr.G + g) * 128u + sgl * 4u;\n"
    "    float4 b4 = load_lo4(B + bc_off);\n"
    "    float4 c4 = load_lo4(C + bc_off);\n"
    "    ulong s_base = (ulong)bh * pr.P * 32u;\n"
    "    const device float4 *si4 = reinterpret_cast<const device float4 *>(s_in) + s_base;\n"
    "    device float4 *so4 = reinterpret_cast<device float4 *>(s_out) + s_base;\n"
    "    ulong x_base = (ulong)bh * pr.P;\n"
    "    uint p0 = tgid.y * 32u, p1 = min(p0 + 32u, pr.P);\n"
    "    for (uint p = p0 + sg; p < p1; p += 4u) {\n"
    "        float xp = float(X[x_base + p]);\n"
    "        float4 sv = has_si ? si4[p * 32u + sgl] : float4(0.0f);\n"
    "        sv = fma(float4(decay), sv, (delta * xp) * b4);\n"
    "        if (has_so) so4[p * 32u + sgl] = sv;\n"
    "        float4 prd = sv * c4;\n"
    "        float acc = simd_sum((prd.x + prd.y) + (prd.z + prd.w));\n"
    "        if (sgl == 0u) {\n"
    "            if (has_d) acc = fma(dh, xp, acc);\n"
    "            if (has_z) acc *= silu_safe(float(Z[x_base + p]));\n"
    "            Y[x_base + p] = SsmT(acc);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Fast N == 64: 4 simdgroups, float2 per simd-id\n"
    "kernel void step_fast_n64(\n"
    "    const device SsmT *X [[buffer(0)]], const device float *dt [[buffer(1)]],\n"
    "    const device float *A [[buffer(2)]], const device SsmT *B [[buffer(3)]],\n"
    "    const device SsmT *C [[buffer(4)]], const device float *D [[buffer(5)]],\n"
    "    const device float *dt_bias [[buffer(6)]], const device SsmT *Z [[buffer(7)]],\n"
    "    const device float *s_in [[buffer(8)]], device SsmT *Y [[buffer(9)]],\n"
    "    device float *s_out [[buffer(10)]], constant SsdParams &pr [[buffer(11)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint bh = pr.bh_start + tgid.x;\n"
    "    uint b = bh / pr.H, h = bh - b * pr.H, g = h / (pr.H / pr.G);\n"
    "    float bhb = ((pr.opt_mask & 2u) != 0u) ? dt_bias[h] : 0.0f;\n"
    "    float delta = dt_proc(dt[bh], bhb, pr.flags, pr.dt_min, pr.dt_max);\n"
    "    float decay = exp(max(delta * A[h], -104.0f));\n"
    "    bool has_d = (pr.opt_mask & 1u) != 0u, has_z = (pr.opt_mask & 4u) != 0u;\n"
    "    bool has_si = (pr.opt_mask & 8u) != 0u, has_so = (pr.opt_mask & 16u) != 0u;\n"
    "    float dh = has_d ? D[h] : 0.0f;\n"
    "    ulong bc_off = ((ulong)b * pr.G + g) * 64u + sgl * 2u;\n"
    "    float2 b2 = float2(float(B[bc_off]), float(B[bc_off + 1u]));\n"
    "    float2 c2 = float2(float(C[bc_off]), float(C[bc_off + 1u]));\n"
    "    ulong s_base = (ulong)bh * pr.P * 32u;\n"
    "    const device float2 *si2 = reinterpret_cast<const device float2 *>(s_in) + s_base;\n"
    "    device float2 *so2 = reinterpret_cast<device float2 *>(s_out) + s_base;\n"
    "    ulong x_base = (ulong)bh * pr.P;\n"
    "    uint p0 = tgid.y * 32u, p1 = min(p0 + 32u, pr.P);\n"
    "    for (uint p = p0 + sg; p < p1; p += 4u) {\n"
    "        float xp = float(X[x_base + p]);\n"
    "        float2 sv = has_si ? si2[p * 32u + sgl] : float2(0.0f);\n"
    "        sv = fma(float2(decay), sv, (delta * xp) * b2);\n"
    "        if (has_so) so2[p * 32u + sgl] = sv;\n"
    "        float acc = simd_sum(sv.x * c2.x + sv.y * c2.y);\n"
    "        if (sgl == 0u) {\n"
    "            if (has_d) acc = fma(dh, xp, acc);\n"
    "            if (has_z) acc *= silu_safe(float(Z[x_base + p]));\n"
    "            Y[x_base + p] = SsmT(acc);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// General step for any P, N in 1..256\n"
    "kernel void step_gen(\n"
    "    const device SsmT *X [[buffer(0)]], const device float *dt [[buffer(1)]],\n"
    "    const device float *A [[buffer(2)]], const device SsmT *B [[buffer(3)]],\n"
    "    const device SsmT *C [[buffer(4)]], const device float *D [[buffer(5)]],\n"
    "    const device float *dt_bias [[buffer(6)]], const device SsmT *Z [[buffer(7)]],\n"
    "    const device float *s_in [[buffer(8)]], device SsmT *Y [[buffer(9)]],\n"
    "    device float *s_out [[buffer(10)]], constant SsdParams &pr [[buffer(11)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint bh = pr.bh_start + tgid.x;\n"
    "    uint b = bh / pr.H, h = bh - b * pr.H, g = h / (pr.H / pr.G);\n"
    "    float bhb = ((pr.opt_mask & 2u) != 0u) ? dt_bias[h] : 0.0f;\n"
    "    float delta = dt_proc(dt[bh], bhb, pr.flags, pr.dt_min, pr.dt_max);\n"
    "    float decay = exp(max(delta * A[h], -104.0f));\n"
    "    bool has_d = (pr.opt_mask & 1u) != 0u, has_z = (pr.opt_mask & 4u) != 0u;\n"
    "    bool has_si = (pr.opt_mask & 8u) != 0u, has_so = (pr.opt_mask & 16u) != 0u;\n"
    "    float dh = has_d ? D[h] : 0.0f;\n"
    "    ulong bc_base = ((ulong)b * pr.G + g) * pr.N;\n"
    "    ulong s_base = (ulong)bh * pr.P * pr.N;\n"
    "    ulong x_base = (ulong)bh * pr.P;\n"
    "    for (uint p = sg; p < pr.P; p += 4u) {\n"
    "        float xp = float(X[x_base + p]);\n"
    "        float dxp = delta * xp;\n"
    "        float acc = 0.0f;\n"
    "        for (uint n = sgl; n < pr.N; n += 32u) {\n"
    "            float sv = has_si ? s_in[s_base + (ulong)p * pr.N + n] : 0.0f;\n"
    "            sv = fma(decay, sv, dxp * float(B[bc_base + n]));\n"
    "            if (has_so) s_out[s_base + (ulong)p * pr.N + n] = sv;\n"
    "            acc = fma(sv, float(C[bc_base + n]), acc);\n"
    "        }\n"
    "        acc = simd_sum(acc);\n"
    "        if (sgl == 0u) {\n"
    "            if (has_d) acc = fma(dh, xp, acc);\n"
    "            if (has_z) acc *= silu_safe(float(Z[x_base + p]));\n"
    "            Y[x_base + p] = SsmT(acc);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ================= CAUSAL CONV1D + SILU KERNELS =================\n"
    "kernel void conv1d_w4_fast(\n"
    "    const device SsmT *X [[buffer(0)]], const device SsmT *Wt [[buffer(1)]],\n"
    "    const device SsmT *bias [[buffer(2)]], const device SsmT *st_in [[buffer(3)]],\n"
    "    device SsmT *Y [[buffer(4)]], device SsmT *st_out [[buffer(5)]],\n"
    "    constant Conv1dParams &pr [[buffer(6)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    uint b = tgid.z;\n"
    "    uint c0 = (tgid.x * 128u + lid) * 2u;\n"
    "    if (c0 + 1u >= pr.C) return;\n"
    "    uint t0 = tgid.y * 64u, t1 = min(t0 + 64u, pr.L);\n"
    "    float4 wa = load_lo4(Wt + (ulong)c0 * 4u);\n"
    "    float4 wb = load_lo4(Wt + (ulong)(c0 + 1u) * 4u);\n"
    "    bool has_b = (pr.opt_mask & 1u) != 0u;\n"
    "    bool has_si = (pr.opt_mask & 2u) != 0u;\n"
    "    bool has_so = (pr.opt_mask & 4u) != 0u;\n"
    "    bool do_silu = (pr.flags & 2u) != 0u;\n"
    "    float2 bi = has_b ? float2(float(bias[c0]), float(bias[c0 + 1u])) : float2(0.0f);\n"
    "    float2 s0 = float2(0.0f), s1 = float2(0.0f), s2 = float2(0.0f);\n"
    "    ulong xb = (ulong)b * pr.L * pr.C + c0;\n"
    "    ulong sb = ((ulong)b * pr.C + c0) * 3u;\n"
    "    if (t0 >= 3u) s0 = float2(*reinterpret_cast<const device SsmT2 *>(X + xb + (ulong)(t0 - 3u) * pr.C));\n"
    "    else if (has_si) s0 = float2(float(st_in[sb + t0]), float(st_in[sb + 3u + t0]));\n"
    "    if (t0 >= 2u) s1 = float2(*reinterpret_cast<const device SsmT2 *>(X + xb + (ulong)(t0 - 2u) * pr.C));\n"
    "    else if (has_si) s1 = float2(float(st_in[sb + t0 + 1u]), float(st_in[sb + 3u + t0 + 1u]));\n"
    "    if (t0 >= 1u) s2 = float2(*reinterpret_cast<const device SsmT2 *>(X + xb + (ulong)(t0 - 1u) * pr.C));\n"
    "    else if (has_si) s2 = float2(float(st_in[sb + 2u]), float(st_in[sb + 5u]));\n"
    "    float2 w0 = float2(wa.x, wb.x), w1 = float2(wa.y, wb.y), w2 = float2(wa.z, wb.z), w3 = float2(wa.w, wb.w);\n"
    "    for (uint t = t0; t < t1; t++) {\n"
    "        float2 cur = float2(*reinterpret_cast<const device SsmT2 *>(X + xb + (ulong)t * pr.C));\n"
    "        float2 acc = fma(w3, cur, fma(w2, s2, fma(w1, s1, fma(w0, s0, bi))));\n"
    "        if (do_silu) acc = float2(silu_safe(acc.x), silu_safe(acc.y));\n"
    "        *reinterpret_cast<device SsmT2 *>(Y + xb + (ulong)t * pr.C) = SsmT2(acc);\n"
    "        s0 = s1; s1 = s2; s2 = cur;\n"
    "    }\n"
    "    if (has_so && t1 == pr.L) {\n"
    "        st_out[sb + 0u] = SsmT(s0.x); st_out[sb + 1u] = SsmT(s1.x); st_out[sb + 2u] = SsmT(s2.x);\n"
    "        st_out[sb + 3u] = SsmT(s0.y); st_out[sb + 4u] = SsmT(s1.y); st_out[sb + 5u] = SsmT(s2.y);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void conv1d_gen(\n"
    "    const device SsmT *X [[buffer(0)]], const device SsmT *Wt [[buffer(1)]],\n"
    "    const device SsmT *bias [[buffer(2)]], const device SsmT *st_in [[buffer(3)]],\n"
    "    device SsmT *Y [[buffer(4)]], device SsmT *st_out [[buffer(5)]],\n"
    "    constant Conv1dParams &pr [[buffer(6)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    uint b = tgid.z, ch = tgid.x * 128u + lid;\n"
    "    if (ch >= pr.C) return;\n"
    "    uint W = pr.W, Wm1 = W - 1u;\n"
    "    uint t0 = tgid.y * 64u, t1 = min(t0 + 64u, pr.L);\n"
    "    bool has_b = (pr.opt_mask & 1u) != 0u, has_si = (pr.opt_mask & 2u) != 0u;\n"
    "    bool has_so = (pr.opt_mask & 4u) != 0u, do_silu = (pr.flags & 2u) != 0u;\n"
    "    float w[8], sr[7];\n"
    "    for (uint k = 0u; k < W; k++) w[k] = float(Wt[(ulong)ch * W + k]);\n"
    "    float bi = has_b ? float(bias[ch]) : 0.0f;\n"
    "    ulong xb = (ulong)b * pr.L * pr.C + ch;\n"
    "    ulong sb = ((ulong)b * pr.C + ch) * Wm1;\n"
    "    for (uint k = 0u; k < Wm1; k++) {\n"
    "        int s = (int)t0 - (int)Wm1 + (int)k;\n"
    "        if (s >= 0) sr[k] = float(X[xb + (ulong)s * pr.C]);\n"
    "        else sr[k] = has_si ? float(st_in[sb + (uint)(s + (int)Wm1)]) : 0.0f;\n"
    "    }\n"
    "    for (uint t = t0; t < t1; t++) {\n"
    "        float cur = float(X[xb + (ulong)t * pr.C]);\n"
    "        float acc = bi;\n"
    "        for (uint k = 0u; k < Wm1; k++) acc = fma(w[k], sr[k], acc);\n"
    "        acc = fma(w[Wm1], cur, acc);\n"
    "        if (do_silu) acc = silu_safe(acc);\n"
    "        Y[xb + (ulong)t * pr.C] = SsmT(acc);\n"
    "        for (uint k = 0u; k + 1u < Wm1; k++) sr[k] = sr[k + 1u];\n"
    "        sr[Wm1 - 1u] = cur;\n"
    "    }\n"
    "    if (has_so && t1 == pr.L) {\n"
    "        for (uint k = 0u; k < Wm1; k++) st_out[sb + k] = SsmT(sr[k]);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Separate state_out update when state_out == state_in and L > 64 (race-free!)\n"
    "kernel void conv1d_copy_state(\n"
    "    const device SsmT *X [[buffer(0)]], device SsmT *st_out [[buffer(1)]],\n"
    "    constant Conv1dParams &pr [[buffer(2)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    uint b = tgid.y, ch = tgid.x * 128u + lid;\n"
    "    if (ch >= pr.C) return;\n"
    "    uint Wm1 = pr.W - 1u;\n"
    "    ulong xb = (ulong)b * pr.L * pr.C + ch;\n"
    "    ulong sb = ((ulong)b * pr.C + ch) * Wm1;\n"
    "    for (uint r = 0u; r < Wm1; r++) {\n"
    "        uint s = pr.L - Wm1 + r;\n"
    "        st_out[sb + r] = X[xb + (ulong)s * pr.C];\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void conv1d_step_k(\n"
    "    const device SsmT *X [[buffer(0)]], const device SsmT *Wt [[buffer(1)]],\n"
    "    const device SsmT *bias [[buffer(2)]], const device SsmT *st_in [[buffer(3)]],\n"
    "    device SsmT *Y [[buffer(4)]], device SsmT *st_out [[buffer(5)]],\n"
    "    constant Conv1dParams &pr [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    uint b = tgid.y, ch = tgid.x * 128u + lid;\n"
    "    if (ch >= pr.C) return;\n"
    "    uint W = pr.W, Wm1 = W - 1u;\n"
    "    bool has_b = (pr.opt_mask & 1u) != 0u, has_si = (pr.opt_mask & 2u) != 0u;\n"
    "    bool has_so = (pr.opt_mask & 4u) != 0u, do_silu = (pr.flags & 2u) != 0u;\n"
    "    ulong sb = ((ulong)b * pr.C + ch) * Wm1;\n"
    "    ulong wb = (ulong)ch * W;\n"
    "    float old_st[7];\n"
    "    for (uint k = 0u; k < Wm1; k++) old_st[k] = has_si ? float(st_in[sb + k]) : 0.0f;\n"
    "    float xt = float(X[(ulong)b * pr.C + ch]);\n"
    "    float acc = has_b ? float(bias[ch]) : 0.0f;\n"
    "    for (uint k = 0u; k < Wm1; k++) acc = fma(float(Wt[wb + k]), old_st[k], acc);\n"
    "    acc = fma(float(Wt[wb + Wm1]), xt, acc);\n"
    "    if (do_silu) acc = silu_safe(acc);\n"
    "    Y[(ulong)b * pr.C + ch] = SsmT(acc);\n"
    "    if (has_so) {\n"
    "        for (uint k = 0u; k + 1u < Wm1; k++) st_out[sb + k] = SsmT(old_st[k + 1u]);\n"
    "        st_out[sb + Wm1 - 1u] = SsmT(xt);\n"
    "    }\n"
    "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Pipelines (MTLMathModeSafe)
// ---------------------------------------------------------------------------

typedef struct ssm_dtype_psos {
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> ssd_stage0;
    id<MTLComputePipelineState> ssd_stage1_fast;
    id<MTLComputePipelineState> ssd_stage1_gen;
    id<MTLComputePipelineState> ssd_stage2_f4;
    id<MTLComputePipelineState> ssd_stage2_gen;
    id<MTLComputePipelineState> ssd_stage3a_fast;
    id<MTLComputePipelineState> ssd_stage3a_gen;
    id<MTLComputePipelineState> ssd_stage3_fast;
    id<MTLComputePipelineState> ssd_stage3_gen;
    id<MTLComputePipelineState> step_n128;
    id<MTLComputePipelineState> step_n64;
    id<MTLComputePipelineState> step_gen;
    id<MTLComputePipelineState> conv1d_w4;
    id<MTLComputePipelineState> conv1d_gen;
    id<MTLComputePipelineState> conv1d_copy_state;
    id<MTLComputePipelineState> conv1d_step;
} ssm_dtype_psos;

typedef struct ssm_gpu_cache {
    uint64_t registry_id;
    ssm_dtype_psos pso[2]; // 0 = F32, 1 = F16
    struct ssm_gpu_cache *next;
} ssm_gpu_cache;

static pthread_mutex_t g_ssm_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static ssm_gpu_cache *g_ssm_cache_head = NULL;

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "Metal SSM function missing from library");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "Metal SSM pipeline creation failed");
    }
    return pso;
}

static int build_dtype_psos(id<MTLDevice> dev, int is_f16, ssm_dtype_psos *out,
                            char *msg, size_t msg_sz)
{
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    opts.preprocessorMacros = @{@"SSM_IS_F16" : is_f16 ? @1 : @0};

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:ssm_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "Metal SSM library compilation failed");
        return 0;
    }
    out->lib = lib;
    out->ssd_stage0 = make_pso(dev, lib, @"ssd_stage0", msg, msg_sz);
    out->ssd_stage1_fast = make_pso(dev, lib, @"ssd_stage1_fast", msg, msg_sz);
    out->ssd_stage1_gen = make_pso(dev, lib, @"ssd_stage1_gen", msg, msg_sz);
    out->ssd_stage2_f4 = make_pso(dev, lib, @"ssd_stage2_f4", msg, msg_sz);
    out->ssd_stage2_gen = make_pso(dev, lib, @"ssd_stage2_gen", msg, msg_sz);
    out->ssd_stage3a_fast =
        make_pso(dev, lib, @"ssd_stage3a_cb_fast", msg, msg_sz);
    out->ssd_stage3a_gen =
        make_pso(dev, lib, @"ssd_stage3a_cb_gen", msg, msg_sz);
    out->ssd_stage3_fast = make_pso(dev, lib, @"ssd_stage3_fast", msg, msg_sz);
    out->ssd_stage3_gen = make_pso(dev, lib, @"ssd_stage3_gen", msg, msg_sz);
    out->step_n128 = make_pso(dev, lib, @"step_fast_n128", msg, msg_sz);
    out->step_n64 = make_pso(dev, lib, @"step_fast_n64", msg, msg_sz);
    out->step_gen = make_pso(dev, lib, @"step_gen", msg, msg_sz);
    out->conv1d_w4 = make_pso(dev, lib, @"conv1d_w4_fast", msg, msg_sz);
    out->conv1d_gen = make_pso(dev, lib, @"conv1d_gen", msg, msg_sz);
    out->conv1d_copy_state =
        make_pso(dev, lib, @"conv1d_copy_state", msg, msg_sz);
    out->conv1d_step = make_pso(dev, lib, @"conv1d_step_k", msg, msg_sz);

    return (out->ssd_stage0 != nil && out->ssd_stage1_fast != nil &&
            out->ssd_stage1_gen != nil && out->ssd_stage2_f4 != nil &&
            out->ssd_stage2_gen != nil && out->ssd_stage3a_fast != nil &&
            out->ssd_stage3a_gen != nil && out->ssd_stage3_fast != nil &&
            out->ssd_stage3_gen != nil && out->step_n128 != nil &&
            out->step_n64 != nil && out->step_gen != nil &&
            out->conv1d_w4 != nil && out->conv1d_gen != nil &&
            out->conv1d_copy_state != nil && out->conv1d_step != nil);
}

static void clear_dtype_psos(ssm_dtype_psos *p)
{
    p->lib = nil;
    p->ssd_stage0 = nil;
    p->ssd_stage1_fast = nil;
    p->ssd_stage1_gen = nil;
    p->ssd_stage2_f4 = nil;
    p->ssd_stage2_gen = nil;
    p->ssd_stage3a_fast = nil;
    p->ssd_stage3a_gen = nil;
    p->ssd_stage3_fast = nil;
    p->ssd_stage3_gen = nil;
    p->step_n128 = nil;
    p->step_n64 = nil;
    p->step_gen = nil;
    p->conv1d_w4 = nil;
    p->conv1d_gen = nil;
    p->conv1d_copy_state = nil;
    p->conv1d_step = nil;
}

static ssm_gpu_cache *get_gpu_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    const uint64_t reg_id = dev.registryID;
    pthread_mutex_lock(&g_ssm_cache_lock);
    for (ssm_gpu_cache *c = g_ssm_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == reg_id) {
            pthread_mutex_unlock(&g_ssm_cache_lock);
            return c;
        }
    }
    ssm_gpu_cache *node = calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory caching Metal SSM pipelines");
        pthread_mutex_unlock(&g_ssm_cache_lock);
        return NULL;
    }
    node->registry_id = reg_id;
    int ok = build_dtype_psos(dev, 0, &node->pso[0], msg, msg_sz) &&
             build_dtype_psos(dev, 1, &node->pso[1], msg, msg_sz);
    if (!ok) {
        clear_dtype_psos(&node->pso[0]);
        clear_dtype_psos(&node->pso[1]);
        free(node);
        pthread_mutex_unlock(&g_ssm_cache_lock);
        return NULL;
    }
    node->next = g_ssm_cache_head;
    g_ssm_cache_head = node;
    pthread_mutex_unlock(&g_ssm_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (ZERO addCompletedHandler, 0 TSan races)
// ---------------------------------------------------------------------------

@interface BmSsmScratch : NSObject
@property(nonatomic, strong) id<MTLBuffer> csBuf;
@property(nonatomic, strong) id<MTLBuffer> rawBuf;
@property(nonatomic, strong) id<MTLBuffer> dtBuf;
@property(nonatomic, strong) id<MTLBuffer> tsBuf;
@property(nonatomic, strong) id<MTLBuffer> enegBuf;
@property(nonatomic, strong) id<MTLBuffer> factBuf;
@property(nonatomic, strong) id<MTLBuffer> hstBuf;
@property(nonatomic, strong) id<MTLBuffer> cbBuf;
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmSsmScratch
@end

static int ensure_scratch_sizes(BmSsmScratch *sc, id<MTLDevice> dev,
                                size_t q_bytes, size_t fact_bytes,
                                size_t hst_bytes, size_t cb_bytes)
{
    const size_t mq = q_bytes > 16u ? q_bytes : 16u;
    const size_t mf = fact_bytes > 16u ? fact_bytes : 16u;
    const size_t mh = hst_bytes > 16u ? hst_bytes : 16u;
    const size_t mc = cb_bytes > 16u ? cb_bytes : 16u;

    if (sc.csBuf == nil || sc.csBuf.length < mq) {
        sc.csBuf = [dev newBufferWithLength:mq options:MTLResourceStorageModePrivate];
    }
    if (sc.rawBuf == nil || sc.rawBuf.length < mq) {
        sc.rawBuf = [dev newBufferWithLength:mq options:MTLResourceStorageModePrivate];
    }
    if (sc.dtBuf == nil || sc.dtBuf.length < mq) {
        sc.dtBuf = [dev newBufferWithLength:mq options:MTLResourceStorageModePrivate];
    }
    if (sc.tsBuf == nil || sc.tsBuf.length < mq) {
        sc.tsBuf = [dev newBufferWithLength:mq options:MTLResourceStorageModePrivate];
    }
    if (sc.enegBuf == nil || sc.enegBuf.length < mq) {
        sc.enegBuf = [dev newBufferWithLength:mq options:MTLResourceStorageModePrivate];
    }
    if (sc.factBuf == nil || sc.factBuf.length < mf) {
        sc.factBuf = [dev newBufferWithLength:mf options:MTLResourceStorageModePrivate];
    }
    if (sc.hstBuf == nil || sc.hstBuf.length < mh) {
        sc.hstBuf = [dev newBufferWithLength:mh options:MTLResourceStorageModePrivate];
    }
    if (sc.cbBuf == nil || sc.cbBuf.length < mc) {
        sc.cbBuf = [dev newBufferWithLength:mc options:MTLResourceStorageModePrivate];
    }
    return (sc.csBuf != nil && sc.rawBuf != nil && sc.dtBuf != nil &&
            sc.tsBuf != nil && sc.enegBuf != nil && sc.factBuf != nil &&
            sc.hstBuf != nil && sc.cbBuf != nil);
}

@interface BmSsmScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmSsmScratch *> *_slots;
}
- (instancetype)init;
- (BmSsmScratch *)borrowForDevice:(id<MTLDevice>)dev
                           qBytes:(size_t)qBytes
                        factBytes:(size_t)factBytes
                         hstBytes:(size_t)hstBytes
                          cbBytes:(size_t)cbBytes;
- (void)recycle:(BmSsmScratch *)sc;
@end

@implementation BmSsmScratchPool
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

- (BmSsmScratch *)borrowForDevice:(id<MTLDevice>)dev
                           qBytes:(size_t)qBytes
                        factBytes:(size_t)factBytes
                         hstBytes:(size_t)hstBytes
                          cbBytes:(size_t)cbBytes
{
    BmSsmScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmSsmScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmSsmScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    if (!ensure_scratch_sizes(sc, dev, qBytes, factBytes, hstBytes, cbBytes)) {
        return nil;
    }
    return sc;
}

- (void)recycle:(BmSsmScratch *)sc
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
// Engine Handle & Adaptive Whole-Machine Split Calibration
// ---------------------------------------------------------------------------

struct bm_gpu_ssm {
    bm_ssm_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    id<MTLBuffer> dummy_buf;
    ssm_gpu_cache *cache;

    BmSsmScratch *sync_scratch;
    BmSsmScratchPool *encode_pool;

    // Whole-machine adaptive split state
    float user_split_frac; // <= 0 means adaptive
    double hetero_gpu_frac;
    uint64_t hetero_shape_key;
    uint32_t hetero_calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;

    pthread_mutex_t lock;
};

static pthread_mutex_t g_ssm_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static ssm_gpu_cache *lazy_cache_build(bm_gpu_ssm *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    ssm_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_ssm_build_lock);
    if (c->cache == NULL) {
        ssm_gpu_cache *built = get_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    ssm_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_ssm_build_lock);
    return out;
}

static ssm_gpu_cache *lazy_cache_get(const bm_gpu_ssm *ctx_in)
{
    return lazy_cache_build((bm_gpu_ssm *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_ssm *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + SSM_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * SSM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = SSM_HETERO_RATE_WEIGHT * cur +
                (1.0 - SSM_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > SSM_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    const double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / SSM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = SSM_HETERO_RATE_WEIGHT * cur +
                (1.0 - SSM_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static uint64_t ssd_shape_key(const bm_ssm_ssd_desc *d)
{
    uint64_t h = (uint64_t)d->dtype;
    h = (h * 1315423911ull) ^ d->batch;
    h = (h * 1315423911ull) ^ d->seq_len;
    h = (h * 1315423911ull) ^ d->nheads;
    h = (h * 1315423911ull) ^ d->headdim;
    h = (h * 1315423911ull) ^ d->dstate;
    h = (h * 1315423911ull) ^ d->ngroups;
    return h;
}

static void hetero_rebalance_locked(bm_gpu_ssm *eng, uint32_t bh_total,
                                    double work_per_head)
{
    if (eng->user_split_frac > 0.0f || eng->gpu_rate <= 0.0 ||
        eng->cpu_rate <= 0.0) {
        return;
    }
    const double total_work = (double)bh_total * work_per_head;
    const double oh = eng->gpu_launch_ns + eng->gpu_wake_ns;
    const double t_cpu_all = total_work / eng->cpu_rate;
    const double t_gpu_all = total_work / eng->gpu_rate;
    double f = (t_cpu_all - oh) / (t_gpu_all + t_cpu_all);
    if (f < SSM_HETERO_MIN_FRAC) {
        f = SSM_HETERO_MIN_FRAC;
    }
    if (f > SSM_HETERO_MAX_FRAC) {
        f = SSM_HETERO_MAX_FRAC;
    }
    if (fabs(f - eng->hetero_gpu_frac) >= SSM_HETERO_HYSTERESIS) {
        eng->hetero_gpu_frac = f;
    }
}

static uint32_t choose_gpu_chunk_size(const bm_ssm_ssd_desc *desc)
{
    if (desc->chunk_size != 0u) {
        return desc->chunk_size;
    }
    return desc->seq_len <= 64u ? 64u : 128u;
}

// ---------------------------------------------------------------------------
// Buffer & Aliasing Validation Helpers
// ---------------------------------------------------------------------------

static bm_status validate_ssd_metal_bufs(
    id<MTLDevice> dev, const bm_ssm_ssd_desc *desc, size_t align,
    id<MTLBuffer> xb, size_t x_off, id<MTLBuffer> dtb, size_t dt_off,
    id<MTLBuffer> ab, size_t a_off, id<MTLBuffer> bb, size_t b_off,
    id<MTLBuffer> cb, size_t c_off, id<MTLBuffer> db, size_t d_off,
    id<MTLBuffer> dtbb, size_t dtb_off, id<MTLBuffer> zb, size_t z_off,
    id<MTLBuffer> sib, size_t si_off, id<MTLBuffer> yb, size_t y_off,
    id<MTLBuffer> sob, size_t so_off, int *any_private_out)
{
    bm_status st = bm_ssm_ssd_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (xb == nil || dtb == nil || ab == nil || bb == nil || cb == nil ||
        yb == nil) {
        return BM_ERR_ARG;
    }
    if (xb.device != dev || dtb.device != dev || ab.device != dev ||
        bb.device != dev || cb.device != dev || yb.device != dev ||
        (db != nil && db.device != dev) ||
        (dtbb != nil && dtbb.device != dev) ||
        (zb != nil && zb.device != dev) ||
        (sib != nil && sib.device != dev) ||
        (sob != nil && sob.device != dev)) {
        return BM_ERR_ARG;
    }

    const size_t eb = ssm_elem_bytes(desc->dtype);
    const size_t xy_bytes = (size_t)desc->batch * desc->seq_len * desc->nheads *
                            desc->headdim * eb;
    const size_t dt_bytes =
        (size_t)desc->batch * desc->seq_len * desc->nheads * sizeof(float);
    const size_t h_bytes = (size_t)desc->nheads * sizeof(float);
    const size_t bc_bytes = (size_t)desc->batch * desc->seq_len *
                            desc->ngroups * desc->dstate * eb;
    const size_t st_bytes = (size_t)desc->batch * desc->nheads * desc->headdim *
                            desc->dstate * sizeof(float);

    if (!check_buf_range(xb, x_off, xy_bytes, align) ||
        !check_buf_range(dtb, dt_off, dt_bytes, align) ||
        !check_buf_range(ab, a_off, h_bytes, align) ||
        !check_buf_range(bb, b_off, bc_bytes, align) ||
        !check_buf_range(cb, c_off, bc_bytes, align) ||
        !check_buf_range(yb, y_off, xy_bytes, align) ||
        (db != nil && !check_buf_range(db, d_off, h_bytes, align)) ||
        (dtbb != nil && !check_buf_range(dtbb, dtb_off, h_bytes, align)) ||
        (zb != nil && !check_buf_range(zb, z_off, xy_bytes, align)) ||
        (sib != nil && !check_buf_range(sib, si_off, st_bytes, align)) ||
        (sob != nil && !check_buf_range(sob, so_off, st_bytes, align))) {
        return BM_ERR_ARG;
    }

    // Aliasing: y must not overlap any input or state_out; state_out may alias
    // state_in identically (same buffer + same offset), never partially.
    if (bufs_overlap(yb, y_off, xy_bytes, xb, x_off, xy_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, dtb, dt_off, dt_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, ab, a_off, h_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, bb, b_off, bc_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, cb, c_off, bc_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, db, d_off, h_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, dtbb, dtb_off, h_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, zb, z_off, xy_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, sib, si_off, st_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, sob, so_off, st_bytes)) {
        return BM_ERR_ARG;
    }
    if (sob != nil) {
        if (bufs_overlap(sob, so_off, st_bytes, xb, x_off, xy_bytes) ||
            bufs_overlap(sob, so_off, st_bytes, dtb, dt_off, dt_bytes) ||
            bufs_overlap(sob, so_off, st_bytes, ab, a_off, h_bytes) ||
            bufs_overlap(sob, so_off, st_bytes, bb, b_off, bc_bytes) ||
            bufs_overlap(sob, so_off, st_bytes, cb, c_off, bc_bytes) ||
            bufs_overlap(sob, so_off, st_bytes, db, d_off, h_bytes) ||
            bufs_overlap(sob, so_off, st_bytes, dtbb, dtb_off, h_bytes) ||
            bufs_overlap(sob, so_off, st_bytes, zb, z_off, xy_bytes)) {
            return BM_ERR_ARG;
        }
        if (sib != nil && !(sob == sib && so_off == si_off) &&
            bufs_overlap(sob, so_off, st_bytes, sib, si_off, st_bytes)) {
            return BM_ERR_ARG;
        }
    }

    if (any_private_out != NULL) {
        *any_private_out =
            is_buf_private(xb) || is_buf_private(dtb) || is_buf_private(ab) ||
            is_buf_private(bb) || is_buf_private(cb) || is_buf_private(db) ||
            is_buf_private(dtbb) || is_buf_private(zb) || is_buf_private(sib) ||
            is_buf_private(yb) || is_buf_private(sob);
    }
    return BM_OK;
}

static bm_status validate_conv1d_metal_bufs(
    id<MTLDevice> dev, const bm_ssm_conv1d_desc *desc, size_t align,
    id<MTLBuffer> xb, size_t x_off, id<MTLBuffer> wb, size_t w_off,
    id<MTLBuffer> bb, size_t b_off, id<MTLBuffer> sib, size_t si_off,
    id<MTLBuffer> yb, size_t y_off, id<MTLBuffer> sob, size_t so_off,
    int *any_private_out)
{
    bm_status st = bm_ssm_conv1d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (xb == nil || wb == nil || yb == nil) {
        return BM_ERR_ARG;
    }
    if (xb.device != dev || wb.device != dev || yb.device != dev ||
        (bb != nil && bb.device != dev) ||
        (sib != nil && sib.device != dev) ||
        (sob != nil && sob.device != dev)) {
        return BM_ERR_ARG;
    }
    const size_t eb = ssm_elem_bytes(desc->dtype);
    const size_t xy_bytes =
        (size_t)desc->batch * desc->seq_len * desc->channels * eb;
    const size_t w_bytes = (size_t)desc->channels * desc->d_conv * eb;
    const size_t b_bytes = (size_t)desc->channels * eb;
    const size_t st_bytes =
        (size_t)desc->batch * desc->channels * (desc->d_conv - 1u) * eb;

    if (!check_buf_range(xb, x_off, xy_bytes, align) ||
        !check_buf_range(wb, w_off, w_bytes, align) ||
        !check_buf_range(yb, y_off, xy_bytes, align) ||
        (bb != nil && !check_buf_range(bb, b_off, b_bytes, align)) ||
        (sib != nil && !check_buf_range(sib, si_off, st_bytes, align)) ||
        (sob != nil && !check_buf_range(sob, so_off, st_bytes, align))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(yb, y_off, xy_bytes, xb, x_off, xy_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, wb, w_off, w_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, bb, b_off, b_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, sib, si_off, st_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, sob, so_off, st_bytes)) {
        return BM_ERR_ARG;
    }
    if (sob != nil) {
        if (bufs_overlap(sob, so_off, st_bytes, xb, x_off, xy_bytes) ||
            bufs_overlap(sob, so_off, st_bytes, wb, w_off, w_bytes) ||
            bufs_overlap(sob, so_off, st_bytes, bb, b_off, b_bytes)) {
            return BM_ERR_ARG;
        }
        if (sib != nil && !(sob == sib && so_off == si_off) &&
            bufs_overlap(sob, so_off, st_bytes, sib, si_off, st_bytes)) {
            return BM_ERR_ARG;
        }
    }
    if (any_private_out != NULL) {
        *any_private_out = is_buf_private(xb) || is_buf_private(wb) ||
                           is_buf_private(bb) || is_buf_private(sib) ||
                           is_buf_private(yb) || is_buf_private(sob);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Metal Encoders (Zero Host Waits)
// ---------------------------------------------------------------------------

static bm_status encode_ssd_range(
    const bm_gpu_ssm *eng, id<MTLCommandBuffer> cb, BmSsmScratch *sc,
    const bm_ssm_ssd_desc *desc, uint32_t bh_start, uint32_t bh_count,
    id<MTLBuffer> xb, size_t x_off, id<MTLBuffer> dtb, size_t dt_off,
    id<MTLBuffer> ab, size_t a_off, id<MTLBuffer> bb, size_t b_off,
    id<MTLBuffer> cb_in, size_t c_off, id<MTLBuffer> db, size_t d_off,
    id<MTLBuffer> dtbb, size_t dtb_off, id<MTLBuffer> zb, size_t z_off,
    id<MTLBuffer> sib, size_t si_off, id<MTLBuffer> yb, size_t y_off,
    id<MTLBuffer> sob, size_t so_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const ssm_dtype_psos *ps =
        &lazy_cache_get(eng)->pso[desc->dtype == BM_SSM_F16 ? 1 : 0];
    const uint32_t Q = choose_gpu_chunk_size(desc);
    const uint32_t K = (desc->seq_len + Q - 1u) / Q;
    const uint32_t Hg = desc->nheads / desc->ngroups;
    const uint32_t bg_start = bh_start / Hg;
    const uint32_t bg_end = (bh_start + bh_count - 1u) / Hg;
    const uint32_t bg_count = bg_end - bg_start + 1u;

    uint32_t opt_mask = 0u;
    if (db != nil) {
        opt_mask |= SSM_OPT_D;
    }
    if (dtbb != nil) {
        opt_mask |= SSM_OPT_DT_BIAS;
    }
    if (zb != nil) {
        opt_mask |= SSM_OPT_Z;
    }
    if (sib != nil) {
        opt_mask |= SSM_OPT_STATE_IN;
    }
    if (sob != nil) {
        opt_mask |= SSM_OPT_STATE_OUT;
    }

    gpu_ssd_params pr = {
        .B = desc->batch,
        .L = desc->seq_len,
        .H = desc->nheads,
        .P = desc->headdim,
        .N = desc->dstate,
        .G = desc->ngroups,
        .Q = Q,
        .K = K,
        .bh_start = bh_start,
        .bh_count = bh_count,
        .bg_start = bg_start,
        .bg_count = bg_count,
        .flags = desc->flags,
        .opt_mask = opt_mask,
        .dt_min = desc->dt_min,
        .dt_max = desc->dt_max,
    };

    id<MTLBuffer> dummy = eng->dummy_buf;
    id<MTLBuffer> b_d = db != nil ? db : dummy;
    size_t o_d = db != nil ? d_off : 0u;
    id<MTLBuffer> b_dtb = dtbb != nil ? dtbb : dummy;
    size_t o_dtb = dtbb != nil ? dtb_off : 0u;
    id<MTLBuffer> b_z = zb != nil ? zb : dummy;
    size_t o_z = zb != nil ? z_off : 0u;
    id<MTLBuffer> b_si = sib != nil ? sib : dummy;
    size_t o_si = sib != nil ? si_off : 0u;
    id<MTLBuffer> b_so = sob != nil ? sob : dummy;
    size_t o_so = sob != nil ? so_off : 0u;

    const int aligned16 =
        ((x_off | b_off | c_off | y_off | o_z | o_si | o_so) & 15u) == 0u;
    const int fast_pn =
        aligned16 && ((desc->headdim & 7u) == 0u) && ((desc->dstate & 7u) == 0u);
    const int fast_cb =
        aligned16 && ((desc->dstate & 7u) == 0u) && ((Q & 63u) == 0u);
    const int fast_s3 = fast_pn && ((Q & 63u) == 0u);
    const int fast_s2 = aligned16 && (((desc->headdim * desc->dstate) & 3u) == 0u);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    // Stage 0
    [enc setComputePipelineState:ps->ssd_stage0];
    [enc setBuffer:dtb offset:dt_off atIndex:0];
    [enc setBuffer:ab offset:a_off atIndex:1];
    [enc setBuffer:b_dtb offset:o_dtb atIndex:2];
    [enc setBuffer:sc.csBuf offset:0 atIndex:3];
    [enc setBuffer:sc.rawBuf offset:0 atIndex:4];
    [enc setBuffer:sc.dtBuf offset:0 atIndex:5];
    [enc setBuffer:sc.tsBuf offset:0 atIndex:6];
    [enc setBuffer:sc.enegBuf offset:0 atIndex:7];
    [enc setBuffer:sc.factBuf offset:0 atIndex:8];
    [enc setBytes:&pr length:sizeof pr atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(bh_count, K, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    // Stage 1
    if (fast_pn) {
        [enc setComputePipelineState:ps->ssd_stage1_fast];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:bb offset:b_off atIndex:1];
        [enc setBuffer:sc.tsBuf offset:0 atIndex:2];
        [enc setBuffer:sc.hstBuf offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((desc->dstate + 63u) / 64u,
                                              (desc->headdim + 63u) / 64u,
                                              (NSUInteger)bh_count * K)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        const uint32_t pn = desc->headdim * desc->dstate;
        [enc setComputePipelineState:ps->ssd_stage1_gen];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:bb offset:b_off atIndex:1];
        [enc setBuffer:sc.tsBuf offset:0 atIndex:2];
        [enc setBuffer:sc.hstBuf offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((pn + 127u) / 128u, 1,
                                              (NSUInteger)bh_count * K)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Stage 2
    if (fast_s2) {
        const uint32_t pn4 = (desc->headdim * desc->dstate) >> 2;
        [enc setComputePipelineState:ps->ssd_stage2_f4];
        [enc setBuffer:sc.hstBuf offset:0 atIndex:0];
        [enc setBuffer:sc.csBuf offset:0 atIndex:1];
        [enc setBuffer:b_si offset:o_si atIndex:2];
        [enc setBuffer:b_so offset:o_so atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((pn4 + 127u) / 128u, bh_count, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const uint32_t pn = desc->headdim * desc->dstate;
        [enc setComputePipelineState:ps->ssd_stage2_gen];
        [enc setBuffer:sc.hstBuf offset:0 atIndex:0];
        [enc setBuffer:sc.csBuf offset:0 atIndex:1];
        [enc setBuffer:b_si offset:o_si atIndex:2];
        [enc setBuffer:b_so offset:o_so atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((pn + 127u) / 128u, bh_count, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Stage 3a (G-shared CB)
    if (fast_cb) {
        [enc setComputePipelineState:ps->ssd_stage3a_fast];
        [enc setBuffer:cb_in offset:c_off atIndex:0];
        [enc setBuffer:bb offset:b_off atIndex:1];
        [enc setBuffer:sc.cbBuf offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof pr atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(Q / 64u, Q / 64u,
                                              (NSUInteger)bg_count * K)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        const uint32_t qq = Q * Q;
        [enc setComputePipelineState:ps->ssd_stage3a_gen];
        [enc setBuffer:cb_in offset:c_off atIndex:0];
        [enc setBuffer:bb offset:b_off atIndex:1];
        [enc setBuffer:sc.cbBuf offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof pr atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((qq + 127u) / 128u, 1,
                                              (NSUInteger)bg_count * K)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Stage 3 fused
    if (fast_s3) {
        [enc setComputePipelineState:ps->ssd_stage3_fast];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:cb_in offset:c_off atIndex:1];
        [enc setBuffer:sc.hstBuf offset:0 atIndex:2];
        [enc setBuffer:sc.cbBuf offset:0 atIndex:3];
        [enc setBuffer:sc.csBuf offset:0 atIndex:4];
        [enc setBuffer:sc.rawBuf offset:0 atIndex:5];
        [enc setBuffer:sc.dtBuf offset:0 atIndex:6];
        [enc setBuffer:sc.enegBuf offset:0 atIndex:7];
        [enc setBuffer:sc.factBuf offset:0 atIndex:8];
        [enc setBuffer:b_d offset:o_d atIndex:9];
        [enc setBuffer:b_z offset:o_z atIndex:10];
        [enc setBuffer:yb offset:y_off atIndex:11];
        [enc setBytes:&pr length:sizeof pr atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake((desc->headdim + 63u) / 64u,
                                              Q / 64u,
                                              (NSUInteger)bh_count * K)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        const uint32_t qp = Q * desc->headdim;
        [enc setComputePipelineState:ps->ssd_stage3_gen];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:cb_in offset:c_off atIndex:1];
        [enc setBuffer:sc.hstBuf offset:0 atIndex:2];
        [enc setBuffer:sc.cbBuf offset:0 atIndex:3];
        [enc setBuffer:sc.csBuf offset:0 atIndex:4];
        [enc setBuffer:sc.rawBuf offset:0 atIndex:5];
        [enc setBuffer:sc.dtBuf offset:0 atIndex:6];
        [enc setBuffer:sc.enegBuf offset:0 atIndex:7];
        [enc setBuffer:sc.factBuf offset:0 atIndex:8];
        [enc setBuffer:b_d offset:o_d atIndex:9];
        [enc setBuffer:b_z offset:o_z atIndex:10];
        [enc setBuffer:yb offset:y_off atIndex:11];
        [enc setBytes:&pr length:sizeof pr atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake((qp + 127u) / 128u, 1,
                                              (NSUInteger)bh_count * K)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_step_range(
    const bm_gpu_ssm *eng, id<MTLCommandBuffer> cb, const bm_ssm_ssd_desc *desc,
    uint32_t bh_start, uint32_t bh_count, id<MTLBuffer> xb, size_t x_off,
    id<MTLBuffer> dtb, size_t dt_off, id<MTLBuffer> ab, size_t a_off,
    id<MTLBuffer> bb, size_t b_off, id<MTLBuffer> cb_in, size_t c_off,
    id<MTLBuffer> db, size_t d_off, id<MTLBuffer> dtbb, size_t dtb_off,
    id<MTLBuffer> zb, size_t z_off, id<MTLBuffer> sib, size_t si_off,
    id<MTLBuffer> yb, size_t y_off, id<MTLBuffer> sob, size_t so_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const ssm_dtype_psos *ps =
        &lazy_cache_get(eng)->pso[desc->dtype == BM_SSM_F16 ? 1 : 0];
    uint32_t opt_mask = 0u;
    if (db != nil) opt_mask |= SSM_OPT_D;
    if (dtbb != nil) opt_mask |= SSM_OPT_DT_BIAS;
    if (zb != nil) opt_mask |= SSM_OPT_Z;
    if (sib != nil) opt_mask |= SSM_OPT_STATE_IN;
    if (sob != nil) opt_mask |= SSM_OPT_STATE_OUT;

    gpu_ssd_params pr = {
        .B = desc->batch,
        .L = 1u,
        .H = desc->nheads,
        .P = desc->headdim,
        .N = desc->dstate,
        .G = desc->ngroups,
        .Q = 1u,
        .K = 1u,
        .bh_start = bh_start,
        .bh_count = bh_count,
        .bg_start = 0u,
        .bg_count = 0u,
        .flags = desc->flags,
        .opt_mask = opt_mask,
        .dt_min = desc->dt_min,
        .dt_max = desc->dt_max,
    };

    id<MTLBuffer> dummy = eng->dummy_buf;
    id<MTLBuffer> b_d = db != nil ? db : dummy;
    size_t o_d = db != nil ? d_off : 0u;
    id<MTLBuffer> b_dtb = dtbb != nil ? dtbb : dummy;
    size_t o_dtb = dtbb != nil ? dtb_off : 0u;
    id<MTLBuffer> b_z = zb != nil ? zb : dummy;
    size_t o_z = zb != nil ? z_off : 0u;
    id<MTLBuffer> b_si = sib != nil ? sib : dummy;
    size_t o_si = sib != nil ? si_off : 0u;
    id<MTLBuffer> b_so = sob != nil ? sob : dummy;
    size_t o_so = sob != nil ? so_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    const int aligned16 = ((b_off | c_off | o_si | o_so) & 15u) == 0u;
    const int aligned8 = ((b_off | c_off | o_si | o_so) & 7u) == 0u;

    if (desc->dstate == 128u && aligned16) {
        const uint32_t p_tgs = (desc->headdim + 31u) / 32u;
        [enc setComputePipelineState:ps->step_n128];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:dtb offset:dt_off atIndex:1];
        [enc setBuffer:ab offset:a_off atIndex:2];
        [enc setBuffer:bb offset:b_off atIndex:3];
        [enc setBuffer:cb_in offset:c_off atIndex:4];
        [enc setBuffer:b_d offset:o_d atIndex:5];
        [enc setBuffer:b_dtb offset:o_dtb atIndex:6];
        [enc setBuffer:b_z offset:o_z atIndex:7];
        [enc setBuffer:b_si offset:o_si atIndex:8];
        [enc setBuffer:yb offset:y_off atIndex:9];
        [enc setBuffer:b_so offset:o_so atIndex:10];
        [enc setBytes:&pr length:sizeof pr atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(bh_count, p_tgs, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (desc->dstate == 64u && aligned8) {
        const uint32_t p_tgs = (desc->headdim + 31u) / 32u;
        [enc setComputePipelineState:ps->step_n64];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:dtb offset:dt_off atIndex:1];
        [enc setBuffer:ab offset:a_off atIndex:2];
        [enc setBuffer:bb offset:b_off atIndex:3];
        [enc setBuffer:cb_in offset:c_off atIndex:4];
        [enc setBuffer:b_d offset:o_d atIndex:5];
        [enc setBuffer:b_dtb offset:o_dtb atIndex:6];
        [enc setBuffer:b_z offset:o_z atIndex:7];
        [enc setBuffer:b_si offset:o_si atIndex:8];
        [enc setBuffer:yb offset:y_off atIndex:9];
        [enc setBuffer:b_so offset:o_so atIndex:10];
        [enc setBytes:&pr length:sizeof pr atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(bh_count, p_tgs, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ps->step_gen];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:dtb offset:dt_off atIndex:1];
        [enc setBuffer:ab offset:a_off atIndex:2];
        [enc setBuffer:bb offset:b_off atIndex:3];
        [enc setBuffer:cb_in offset:c_off atIndex:4];
        [enc setBuffer:b_d offset:o_d atIndex:5];
        [enc setBuffer:b_dtb offset:o_dtb atIndex:6];
        [enc setBuffer:b_z offset:o_z atIndex:7];
        [enc setBuffer:b_si offset:o_si atIndex:8];
        [enc setBuffer:yb offset:y_off atIndex:9];
        [enc setBuffer:b_so offset:o_so atIndex:10];
        [enc setBytes:&pr length:sizeof pr atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(bh_count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_conv1d_impl(
    const bm_gpu_ssm *eng, id<MTLCommandBuffer> cb,
    const bm_ssm_conv1d_desc *desc, id<MTLBuffer> xb, size_t x_off,
    id<MTLBuffer> wb, size_t w_off, id<MTLBuffer> bb, size_t b_off,
    id<MTLBuffer> sib, size_t si_off, id<MTLBuffer> yb, size_t y_off,
    id<MTLBuffer> sob, size_t so_off, int is_step)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const ssm_dtype_psos *ps =
        &lazy_cache_get(eng)->pso[desc->dtype == BM_SSM_F16 ? 1 : 0];
    uint32_t opt_mask = 0u;
    if (bb != nil) opt_mask |= SSM_CONV_OPT_BIAS;
    if (sib != nil) opt_mask |= SSM_CONV_OPT_STATE_IN;
    if (sob != nil) opt_mask |= SSM_CONV_OPT_STATE_OUT;

    const int inplace_multi_tile =
        !is_step && (sob != nil && sib != nil && sob == sib && so_off == si_off &&
                     desc->seq_len > 64u);
    gpu_conv1d_params pr = {
        .B = desc->batch,
        .L = desc->seq_len,
        .C = desc->channels,
        .W = desc->d_conv,
        .flags = desc->flags,
        .opt_mask = inplace_multi_tile ? (opt_mask & ~(uint32_t)SSM_CONV_OPT_STATE_OUT)
                                       : opt_mask,
        .pad0 = 0u,
        .pad1 = 0u,
    };

    id<MTLBuffer> dummy = eng->dummy_buf;
    id<MTLBuffer> b_b = bb != nil ? bb : dummy;
    size_t o_b = bb != nil ? b_off : 0u;
    id<MTLBuffer> b_si = sib != nil ? sib : dummy;
    size_t o_si = sib != nil ? si_off : 0u;
    id<MTLBuffer> b_so = sob != nil ? sob : dummy;
    size_t o_so = sob != nil ? so_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    if (is_step) {
        [enc setComputePipelineState:ps->conv1d_step];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:wb offset:w_off atIndex:1];
        [enc setBuffer:b_b offset:o_b atIndex:2];
        [enc setBuffer:b_si offset:o_si atIndex:3];
        [enc setBuffer:yb offset:y_off atIndex:4];
        [enc setBuffer:b_so offset:o_so atIndex:5];
        [enc setBytes:&pr length:sizeof pr atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((desc->channels + 127u) / 128u,
                                              desc->batch, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return BM_OK;
    }

    const size_t vec2_align = desc->dtype == BM_SSM_F16 ? 4u : 8u;
    const size_t w4_align = desc->dtype == BM_SSM_F16 ? 8u : 16u;
    const int use_w4_fast =
        (desc->d_conv == 4u) && ((desc->channels & 1u) == 0u) &&
        (x_off % vec2_align == 0u) && (y_off % vec2_align == 0u) &&
        (w_off % w4_align == 0u);
    const uint32_t t_tiles = (desc->seq_len + 63u) / 64u;

    if (use_w4_fast) {
        [enc setComputePipelineState:ps->conv1d_w4];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:wb offset:w_off atIndex:1];
        [enc setBuffer:b_b offset:o_b atIndex:2];
        [enc setBuffer:b_si offset:o_si atIndex:3];
        [enc setBuffer:yb offset:y_off atIndex:4];
        [enc setBuffer:b_so offset:o_so atIndex:5];
        [enc setBytes:&pr length:sizeof pr atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(((desc->channels >> 1) + 127u) / 128u,
                                              t_tiles, desc->batch)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ps->conv1d_gen];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:wb offset:w_off atIndex:1];
        [enc setBuffer:b_b offset:o_b atIndex:2];
        [enc setBuffer:b_si offset:o_si atIndex:3];
        [enc setBuffer:yb offset:y_off atIndex:4];
        [enc setBuffer:b_so offset:o_so atIndex:5];
        [enc setBytes:&pr length:sizeof pr atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((desc->channels + 127u) / 128u,
                                              t_tiles, desc->batch)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (inplace_multi_tile) {
        // Implicit Metal encoder barrier guarantees all reads of state_in
        // finished before updating state_out in place.
        [enc setComputePipelineState:ps->conv1d_copy_state];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:sob offset:so_off atIndex:1];
        [enc setBytes:&pr length:sizeof pr atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((desc->channels + 127u) / 128u,
                                              desc->batch, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_ssm *eng,
                                        id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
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

// ---------------------------------------------------------------------------
// Public API: Lifecycle & Split Configuration
// ---------------------------------------------------------------------------

bm_status bm_gpu_ssm_create(void *device, void *queue, bm_ssm_mode mode,
                            bm_gpu_ssm **out, char *message,
                            size_t message_size)
{
    if (out == NULL || mode < BM_SSM_AUTO || mode > BM_SSM_HETERO) {
        set_msg(message, message_size, "invalid argument to bm_gpu_ssm_create");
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
            set_msg(message, message_size, "failed to create Metal queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size,
                    "Metal queue does not belong to device");
            return BM_ERR_ARG;
        }


        bm_gpu_ssm *eng = calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = [dev newSharedEvent];
        eng->dummy_buf = [dev newBufferWithLength:64u
                                          options:MTLResourceStorageModePrivate];
        eng->sync_scratch = [[BmSsmScratch alloc] init];
        eng->encode_pool = [[BmSsmScratchPool alloc] init];
        eng->hetero_gpu_frac = 0.66;

        if (eng->event == nil || eng->dummy_buf == nil ||
            eng->sync_scratch == nil || eng->encode_pool == nil) {
            bm_gpu_ssm_free(eng);
            set_msg(message, message_size, "Metal refused SSM resources");
            return BM_ERR_METAL;
        }

    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_SSM_CPU && mode != BM_SSM_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_ssm_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_ssm_free(bm_gpu_ssm *eng)
{
    if (eng == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&eng->lock);
        eng->dev = nil;
        eng->queue = nil;
        eng->event = nil;
        eng->dummy_buf = nil;
        eng->sync_scratch = nil;
        eng->encode_pool = nil;
        free(eng);
    }
}

bm_status bm_gpu_ssm_set_split(bm_gpu_ssm *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->user_split_frac = gpu_frac;
    if (gpu_frac <= 0.0f) {
        eng->hetero_calls = 0u;
        eng->gpu_rate = 0.0;
        eng->cpu_rate = 0.0;
        eng->hetero_gpu_frac = 0.66;
    }
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public API: Composable Zero-Wait Encoders (Per-Slot MTLSharedEvent Pool!)
// ---------------------------------------------------------------------------

bm_status bm_gpu_ssm_ssd_encode(
    bm_gpu_ssm *eng, void *cb_ptr, const bm_ssm_ssd_desc *desc, void *x_buf,
    size_t x_off, void *dt_buf, size_t dt_off, void *a_buf, size_t a_off,
    void *b_buf, size_t b_off, void *c_buf, size_t c_off, void *d_buf,
    size_t d_off, void *dt_bias_buf, size_t dt_bias_off, void *z_buf,
    size_t z_off, void *state_in_buf, size_t state_in_off, void *y_buf,
    size_t y_off, void *state_out_buf, size_t state_out_off)
{
    if (eng == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> dtb = (__bridge id<MTLBuffer>)dt_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        id<MTLBuffer> cb_in = (__bridge id<MTLBuffer>)c_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)d_buf;
        id<MTLBuffer> dtbb = (__bridge id<MTLBuffer>)dt_bias_buf;
        id<MTLBuffer> zb = (__bridge id<MTLBuffer>)z_buf;
        id<MTLBuffer> sib = (__bridge id<MTLBuffer>)state_in_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> sob = (__bridge id<MTLBuffer>)state_out_buf;

        bm_status st = validate_ssd_metal_bufs(
            eng->dev, desc, 4u, xb, x_off, dtb, dt_off, ab, a_off, bb, b_off,
            cb_in, c_off, db, d_off, dtbb, dt_bias_off, zb, z_off, sib,
            state_in_off, yb, y_off, sob, state_out_off, NULL);
        if (st != BM_OK) {
            return st;
        }

        const uint32_t bh_total = desc->batch * desc->nheads;
        if (desc->seq_len == 1u) {
            return encode_step_range(eng, cb, desc, 0u, bh_total, xb, x_off,
                                     dtb, dt_off, ab, a_off, bb, b_off, cb_in,
                                     c_off, db, d_off, dtbb, dt_bias_off, zb,
                                     z_off, sib, state_in_off, yb, y_off, sob,
                                     state_out_off);
        }

        const uint32_t Q = choose_gpu_chunk_size(desc);
        const uint32_t K = (desc->seq_len + Q - 1u) / Q;
        const uint32_t bg_total = desc->batch * desc->ngroups;
        const size_t q_bytes = (size_t)bh_total * K * Q * sizeof(float);
        const size_t fact_bytes = (size_t)bh_total * K * sizeof(uint32_t);
        const size_t hst_bytes =
            (size_t)bh_total * K * desc->headdim * desc->dstate * sizeof(float);
        const size_t cb_bytes = (size_t)bg_total * K * Q * Q * sizeof(float);

        BmSsmScratch *sc = [eng->encode_pool borrowForDevice:eng->dev
                                                      qBytes:q_bytes
                                                   factBytes:fact_bytes
                                                    hstBytes:hst_bytes
                                                     cbBytes:cb_bytes];
        if (sc == nil) {
            return BM_ERR_METAL;
        }

        st = encode_ssd_range(eng, cb, sc, desc, 0u, bh_total, xb, x_off, dtb,
                              dt_off, ab, a_off, bb, b_off, cb_in, c_off, db,
                              d_off, dtbb, dt_bias_off, zb, z_off, sib,
                              state_in_off, yb, y_off, sob, state_out_off);
        if (st != BM_OK) {
            [eng->encode_pool recycle:sc];
            return st;
        }
        const uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [eng->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_ssm_step_encode(
    bm_gpu_ssm *eng, void *cb_ptr, const bm_ssm_ssd_desc *desc, void *x_buf,
    size_t x_off, void *dt_buf, size_t dt_off, void *a_buf, size_t a_off,
    void *b_buf, size_t b_off, void *c_buf, size_t c_off, void *d_buf,
    size_t d_off, void *dt_bias_buf, size_t dt_bias_off, void *z_buf,
    size_t z_off, void *state_in_buf, size_t state_in_off, void *y_buf,
    size_t y_off, void *state_out_buf, size_t state_out_off)
{
    if (eng == NULL || cb_ptr == NULL || desc == NULL || desc->seq_len != 1u) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> dtb = (__bridge id<MTLBuffer>)dt_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        id<MTLBuffer> cb_in = (__bridge id<MTLBuffer>)c_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)d_buf;
        id<MTLBuffer> dtbb = (__bridge id<MTLBuffer>)dt_bias_buf;
        id<MTLBuffer> zb = (__bridge id<MTLBuffer>)z_buf;
        id<MTLBuffer> sib = (__bridge id<MTLBuffer>)state_in_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> sob = (__bridge id<MTLBuffer>)state_out_buf;

        bm_status st = validate_ssd_metal_bufs(
            eng->dev, desc, 4u, xb, x_off, dtb, dt_off, ab, a_off, bb, b_off,
            cb_in, c_off, db, d_off, dtbb, dt_bias_off, zb, z_off, sib,
            state_in_off, yb, y_off, sob, state_out_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        return encode_step_range(eng, cb, desc, 0u, desc->batch * desc->nheads,
                                 xb, x_off, dtb, dt_off, ab, a_off, bb, b_off,
                                 cb_in, c_off, db, d_off, dtbb, dt_bias_off, zb,
                                 z_off, sib, state_in_off, yb, y_off, sob,
                                 state_out_off);
    }
}

bm_status bm_gpu_ssm_conv1d_encode(
    bm_gpu_ssm *eng, void *cb_ptr, const bm_ssm_conv1d_desc *desc, void *x_buf,
    size_t x_off, void *weight_buf, size_t weight_off, void *bias_buf,
    size_t bias_off, void *state_in_buf, size_t state_in_off, void *y_buf,
    size_t y_off, void *state_out_buf, size_t state_out_off)
{
    if (eng == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)weight_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bias_buf;
        id<MTLBuffer> sib = (__bridge id<MTLBuffer>)state_in_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> sob = (__bridge id<MTLBuffer>)state_out_buf;

        bm_status st = validate_conv1d_metal_bufs(
            eng->dev, desc, 4u, xb, x_off, wb, weight_off, bb, bias_off, sib,
            state_in_off, yb, y_off, sob, state_out_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        return encode_conv1d_impl(eng, cb, desc, xb, x_off, wb, weight_off, bb,
                                  bias_off, sib, state_in_off, yb, y_off, sob,
                                  state_out_off, 0);
    }
}

bm_status bm_gpu_ssm_conv1d_step_encode(
    bm_gpu_ssm *eng, void *cb_ptr, const bm_ssm_conv1d_desc *desc, void *x_buf,
    size_t x_off, void *weight_buf, size_t weight_off, void *bias_buf,
    size_t bias_off, void *state_in_buf, size_t state_in_off, void *y_buf,
    size_t y_off, void *state_out_buf, size_t state_out_off)
{
    if (eng == NULL || cb_ptr == NULL || desc == NULL || desc->seq_len != 1u) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)weight_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bias_buf;
        id<MTLBuffer> sib = (__bridge id<MTLBuffer>)state_in_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> sob = (__bridge id<MTLBuffer>)state_out_buf;

        bm_status st = validate_conv1d_metal_bufs(
            eng->dev, desc, 4u, xb, x_off, wb, weight_off, bb, bias_off, sib,
            state_in_off, yb, y_off, sob, state_out_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        return encode_conv1d_impl(eng, cb, desc, xb, x_off, wb, weight_off, bb,
                                  bias_off, sib, state_in_off, yb, y_off, sob,
                                  state_out_off, 1);
    }
}

// ---------------------------------------------------------------------------
// Public API: Synchronous Execution (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

bm_status bm_gpu_ssm_ssd(bm_gpu_ssm *eng, const bm_ssm_ssd_desc *desc,
                         void *x_buf, void *dt_buf, void *a_buf, void *b_buf,
                         void *c_buf, void *d_buf, void *dt_bias_buf,
                         void *z_buf, void *state_in_buf, void *y_buf,
                         void *state_out_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> dtb = (__bridge id<MTLBuffer>)dt_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        id<MTLBuffer> cb_in = (__bridge id<MTLBuffer>)c_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)d_buf;
        id<MTLBuffer> dtbb = (__bridge id<MTLBuffer>)dt_bias_buf;
        id<MTLBuffer> zb = (__bridge id<MTLBuffer>)z_buf;
        id<MTLBuffer> sib = (__bridge id<MTLBuffer>)state_in_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> sob = (__bridge id<MTLBuffer>)state_out_buf;

        int any_private = 0;
        bm_status st = validate_ssd_metal_bufs(
            eng->dev, desc, 1u, xb, 0u, dtb, 0u, ab, 0u, bb, 0u, cb_in, 0u, db,
            0u, dtbb, 0u, zb, 0u, sib, 0u, yb, 0u, sob, 0u, &any_private);
        if (st != BM_OK) {
            return st;
        }
        if ((eng->mode == BM_SSM_CPU || eng->mode == BM_SSM_HETERO) &&
            any_private) {
            return BM_ERR_ARG;
        }

        const uint32_t bh_total = desc->batch * desc->nheads;
        const uint32_t Q = choose_gpu_chunk_size(desc);
        const double work_per_head =
            2.0 * (double)desc->seq_len *
            (2.0 * (double)desc->headdim * (double)desc->dstate +
             (double)Q * (double)desc->headdim);
        const double total_work = (double)bh_total * work_per_head;

        bm_ssm_mode eff = eng->mode;
        if (eff == BM_SSM_AUTO) {
            if (any_private) {
                eff = BM_SSM_GPU;
            } else if (desc->seq_len >= 512u && bh_total >= 16u &&
                       total_work >= 4.0e9) {
                eff = BM_SSM_HETERO;
            } else if (total_work < 8.0e6 && desc->seq_len <= 128u) {
                eff = BM_SSM_CPU;
            } else {
                eff = BM_SSM_GPU;
            }
        }

        if (eff == BM_SSM_CPU) {
            return bm_cpu_ssm_ssd(
                desc, xb.contents, (const float *)dtb.contents,
                (const float *)ab.contents, bb.contents, cb_in.contents,
                db != nil ? (const float *)db.contents : NULL,
                dtbb != nil ? (const float *)dtbb.contents : NULL,
                zb != nil ? zb.contents : NULL,
                sib != nil ? (const float *)sib.contents : NULL, yb.contents,
                sob != nil ? (float *)sob.contents : NULL, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_SSM_GPU || bh_total < 2u || desc->seq_len == 1u) {
            id<MTLCommandBuffer> cb =
                [eng->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            if (desc->seq_len == 1u) {
                st = encode_step_range(eng, cb, desc, 0u, bh_total, xb, 0u, dtb,
                                       0u, ab, 0u, bb, 0u, cb_in, 0u, db, 0u,
                                       dtbb, 0u, zb, 0u, sib, 0u, yb, 0u, sob,
                                       0u);
            } else {
                const uint32_t K = (desc->seq_len + Q - 1u) / Q;
                const uint32_t bg_total = desc->batch * desc->ngroups;
                const size_t q_bytes = (size_t)bh_total * K * Q * sizeof(float);
                const size_t fact_bytes =
                    (size_t)bh_total * K * sizeof(uint32_t);
                const size_t hst_bytes = (size_t)bh_total * K * desc->headdim *
                                         desc->dstate * sizeof(float);
                const size_t cb_bytes =
                    (size_t)bg_total * K * Q * Q * sizeof(float);
                if (!ensure_scratch_sizes(eng->sync_scratch, eng->dev, q_bytes,
                                          fact_bytes, hst_bytes, cb_bytes)) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_ssd_range(eng, cb, eng->sync_scratch, desc, 0u,
                                      bh_total, xb, 0u, dtb, 0u, ab, 0u, bb, 0u,
                                      cb_in, 0u, db, 0u, dtbb, 0u, zb, 0u, sib,
                                      0u, yb, 0u, sob, 0u);
            }
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // Whole-machine BM_SSM_HETERO: split (B * H) slices cleanly across
        // Metal GPU [0, split_h) and Dual-SME2 CPU [split_h, bh_total)!
        const uint64_t key = ssd_shape_key(desc);
        if (eng->hetero_shape_key != key) {
            eng->hetero_shape_key = key;
            eng->hetero_calls = 0u;
            eng->gpu_rate = 0.0;
            eng->cpu_rate = 0.0;
            if (eng->user_split_frac <= 0.0f) {
                eng->hetero_gpu_frac = 0.66;
            }
        }
        const double frac = eng->user_split_frac > 0.0f
                                ? (double)eng->user_split_frac
                                : eng->hetero_gpu_frac;
        uint32_t split_h = (uint32_t)llround(frac * (double)bh_total);
        if (split_h < 1u) {
            split_h = 1u;
        }
        if (split_h >= bh_total) {
            split_h = bh_total - 1u;
        }

        const size_t eb = ssm_elem_bytes(desc->dtype);
        const int direct_y_ok =
            (((size_t)desc->headdim * eb) % 128u == 0u) &&
            (((size_t)desc->headdim * desc->dstate * sizeof(float)) % 128u == 0u);

        void *cpu_y_ptr = yb.contents;
        const float *cpu_si_ptr =
            sib != nil ? (const float *)sib.contents : NULL;
        float *cpu_so_ptr = sob != nil ? (float *)sob.contents : NULL;
        void *stage_y = NULL;
        float *stage_si = NULL;
        float *stage_so = NULL;
        if (!direct_y_ok) {
            const size_t xy_bytes = (size_t)desc->batch * desc->seq_len *
                                    desc->nheads * desc->headdim * eb;
            stage_y = malloc(xy_bytes);
            if (stage_y == NULL) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_MEMORY;
            }
            cpu_y_ptr = stage_y;
            const size_t st_bytes = (size_t)bh_total * desc->headdim *
                                    desc->dstate * sizeof(float);
            if (sob != nil) {
                stage_so = malloc(st_bytes);
                if (stage_so == NULL) {
                    free(stage_y);
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_MEMORY;
                }
                cpu_so_ptr = stage_so;
            }
            if (sib != nil && sob == sib) {
                stage_si = malloc(st_bytes);
                if (stage_si == NULL) {
                    free(stage_y);
                    free(stage_so);
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_MEMORY;
                }
                memcpy(stage_si, sib.contents, st_bytes);
                cpu_si_ptr = stage_si;
            }
        }

        const uint32_t K = (desc->seq_len + Q - 1u) / Q;
        const uint32_t Hg = desc->nheads / desc->ngroups;
        const uint32_t gpu_bg_count = ((split_h - 1u) / Hg) + 1u;
        const size_t q_bytes = (size_t)split_h * K * Q * sizeof(float);
        const size_t fact_bytes = (size_t)split_h * K * sizeof(uint32_t);
        const size_t hst_bytes =
            (size_t)split_h * K * desc->headdim * desc->dstate * sizeof(float);
        const size_t cb_bytes = (size_t)gpu_bg_count * K * Q * Q * sizeof(float);

        if (!ensure_scratch_sizes(eng->sync_scratch, eng->dev, q_bytes,
                                  fact_bytes, hst_bytes, cb_bytes)) {
            free(stage_y);
            free(stage_si);
            free(stage_so);
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        id<MTLCommandBuffer> cb =
            [eng->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            free(stage_y);
            free(stage_si);
            free(stage_so);
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_ssd_range(eng, cb, eng->sync_scratch, desc, 0u, split_h, xb,
                              0u, dtb, 0u, ab, 0u, bb, 0u, cb_in, 0u, db, 0u,
                              dtbb, 0u, zb, 0u, sib, 0u, yb, 0u, sob, 0u);
        if (st != BM_OK) {
            free(stage_y);
            free(stage_si);
            free(stage_so);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const int need_ts =
            (gpu_ns_out != NULL) ||
            (eng->hetero_calls >= 1u && eng->hetero_calls < 5u) ||
            (eng->hetero_calls >= 5u && (eng->hetero_calls & 63u) == 0u);
        uint64_t sig = 0ull;
        const uint64_t t_commit = bm_cpu_now_ns();
        if (!need_ts) {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
        }
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_ssm_ssd_slice(
            desc, xb.contents, (const float *)dtb.contents,
            (const float *)ab.contents, bb.contents, cb_in.contents,
            db != nil ? (const float *)db.contents : NULL,
            dtbb != nil ? (const float *)dtbb.contents : NULL,
            zb != nil ? zb.contents : NULL, cpu_si_ptr, cpu_y_ptr, cpu_so_ptr,
            split_h, bh_total, 0u);
        const uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gpu_st = BM_OK;
        uint64_t t_wake = 0ull;
        if (need_ts) {
            [cb waitUntilCompleted];
            t_wake = bm_cpu_now_ns();
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig);
            t_wake = bm_cpu_now_ns();
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }

        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            if (!direct_y_ok) {
                const uint32_t L = desc->seq_len;
                const uint32_t H = desc->nheads;
                const uint32_t P = desc->headdim;
                const uint32_t N = desc->dstate;
                const size_t head_bytes = (size_t)P * eb;
                uint8_t *ydst = (uint8_t *)yb.contents;
                const uint8_t *ysrc = (const uint8_t *)stage_y;
                for (uint32_t bh = split_h; bh < bh_total; bh++) {
                    const uint32_t bi = bh / H;
                    const uint32_t hi = bh - bi * H;
                    for (uint32_t t = 0u; t < L; t++) {
                        const size_t off =
                            (((size_t)bi * L + t) * H + hi) * head_bytes;
                        memcpy(ydst + off, ysrc + off, head_bytes);
                    }
                    if (sob != nil) {
                        const size_t soff = (size_t)bh * P * N;
                        memcpy((float *)sob.contents + soff, stage_so + soff,
                               (size_t)P * N * sizeof(float));
                    }
                }
            }

            const double gpu_work = (double)split_h * work_per_head;
            const double cpu_work = (double)(bh_total - split_h) * work_per_head;
            if (need_ts) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                if (ge > gs && gs > 0.0) {
                    const uint64_t gs_ns = host_sec_ns(gs);
                    const uint64_t ge_ns = host_sec_ns(ge);
                    const uint64_t g_dur =
                        ge_ns > gs_ns ? (ge_ns - gs_ns) : 0ull;
                    if (gpu_ns_out != NULL) {
                        *gpu_ns_out = (double)g_dur;
                    }
                    if (eng->hetero_calls >= 1u && g_dur > 0ull) {
                        update_rate(&eng->gpu_rate, gpu_work, g_dur);
                        if (gs_ns > t_commit) {
                            update_latency(&eng->gpu_launch_ns,
                                           gs_ns - t_commit);
                        }
                        if (t_wake > ge_ns && t_wake > t_cpu1 + 5000ull) {
                            update_latency(&eng->gpu_wake_ns, t_wake - ge_ns);
                        }
                    }
                }
            } else if (eng->hetero_calls >= 1u && t_wake > t_cpu1 + 5000ull &&
                       t_wake > t_commit) {
                const uint64_t wall_g = t_wake - t_commit;
                const double oh = eng->gpu_launch_ns + eng->gpu_wake_ns;
                const uint64_t est_k =
                    (double)wall_g > oh ? (wall_g - (uint64_t)oh) : wall_g;
                if (est_k > 0ull) {
                    update_rate(&eng->gpu_rate, gpu_work, est_k);
                }
            }
            if (eng->hetero_calls >= 1u && t_cpu1 > t_cpu0) {
                update_rate(&eng->cpu_rate, cpu_work, t_cpu1 - t_cpu0);
            }
            eng->hetero_calls++;
            if (eng->hetero_calls >= 2u) {
                hetero_rebalance_locked(eng, bh_total, work_per_head);
            }
        }

        free(stage_y);
        free(stage_si);
        free(stage_so);
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_ssm_step(bm_gpu_ssm *eng, const bm_ssm_ssd_desc *desc,
                          void *x_buf, void *dt_buf, void *a_buf, void *b_buf,
                          void *c_buf, void *d_buf, void *dt_bias_buf,
                          void *z_buf, void *state_in_buf, void *y_buf,
                          void *state_out_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || desc == NULL || desc->seq_len != 1u) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> dtb = (__bridge id<MTLBuffer>)dt_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
        id<MTLBuffer> cb_in = (__bridge id<MTLBuffer>)c_buf;
        id<MTLBuffer> db = (__bridge id<MTLBuffer>)d_buf;
        id<MTLBuffer> dtbb = (__bridge id<MTLBuffer>)dt_bias_buf;
        id<MTLBuffer> zb = (__bridge id<MTLBuffer>)z_buf;
        id<MTLBuffer> sib = (__bridge id<MTLBuffer>)state_in_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> sob = (__bridge id<MTLBuffer>)state_out_buf;

        int any_private = 0;
        bm_status st = validate_ssd_metal_bufs(
            eng->dev, desc, 1u, xb, 0u, dtb, 0u, ab, 0u, bb, 0u, cb_in, 0u, db,
            0u, dtbb, 0u, zb, 0u, sib, 0u, yb, 0u, sob, 0u, &any_private);
        if (st != BM_OK) {
            return st;
        }
        if ((eng->mode == BM_SSM_CPU || eng->mode == BM_SSM_HETERO) &&
            any_private) {
            return BM_ERR_ARG;
        }
        bm_ssm_mode eff = eng->mode;
        if (eff == BM_SSM_AUTO) {
            const size_t st_bytes = (size_t)desc->batch * desc->nheads *
                                    desc->headdim * desc->dstate *
                                    sizeof(float);
            eff = (!any_private && st_bytes <= 256u * 1024u) ? BM_SSM_CPU
                                                             : BM_SSM_GPU;
        }
        if (eff == BM_SSM_CPU) {
            return bm_cpu_ssm_step(
                desc, xb.contents, (const float *)dtb.contents,
                (const float *)ab.contents, bb.contents, cb_in.contents,
                db != nil ? (const float *)db.contents : NULL,
                dtbb != nil ? (const float *)dtbb.contents : NULL,
                zb != nil ? zb.contents : NULL,
                sib != nil ? (const float *)sib.contents : NULL, yb.contents,
                sob != nil ? (float *)sob.contents : NULL, 0u);
        }

        // Recurrent decode step is 100% DRAM-bandwidth bound, so running on GPU
        // saturates the full unified memory bus without CPU/GPU bus contention.
        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb =
            [eng->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_step_range(eng, cb, desc, 0u, desc->batch * desc->nheads,
                               xb, 0u, dtb, 0u, ab, 0u, bb, 0u, cb_in, 0u, db,
                               0u, dtbb, 0u, zb, 0u, sib, 0u, yb, 0u, sob, 0u);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_ssm_conv1d(bm_gpu_ssm *eng, const bm_ssm_conv1d_desc *desc,
                            void *x_buf, void *weight_buf, void *bias_buf,
                            void *state_in_buf, void *y_buf,
                            void *state_out_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)weight_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bias_buf;
        id<MTLBuffer> sib = (__bridge id<MTLBuffer>)state_in_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> sob = (__bridge id<MTLBuffer>)state_out_buf;

        int any_private = 0;
        bm_status st = validate_conv1d_metal_bufs(
            eng->dev, desc, 1u, xb, 0u, wb, 0u, bb, 0u, sib, 0u, yb, 0u, sob,
            0u, &any_private);
        if (st != BM_OK) {
            return st;
        }
        if ((eng->mode == BM_SSM_CPU || eng->mode == BM_SSM_HETERO) &&
            any_private) {
            return BM_ERR_ARG;
        }
        bm_ssm_mode eff = eng->mode;
        if (eff == BM_SSM_AUTO) {
            const size_t elems =
                (size_t)desc->batch * desc->seq_len * desc->channels;
            eff = (!any_private && elems <= 65536u) ? BM_SSM_CPU : BM_SSM_GPU;
        }
        if (eff == BM_SSM_CPU) {
            return bm_cpu_ssm_conv1d(desc, xb.contents, wb.contents,
                                     bb != nil ? bb.contents : NULL,
                                     sib != nil ? sib.contents : NULL,
                                     yb.contents,
                                     sob != nil ? sob.contents : NULL, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb =
            [eng->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_conv1d_impl(eng, cb, desc, xb, 0u, wb, 0u, bb, 0u, sib, 0u,
                                yb, 0u, sob, 0u, 0);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_ssm_conv1d_step(bm_gpu_ssm *eng,
                                 const bm_ssm_conv1d_desc *desc, void *x_buf,
                                 void *weight_buf, void *bias_buf,
                                 void *state_in_buf, void *y_buf,
                                 void *state_out_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || desc == NULL || desc->seq_len != 1u) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)weight_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bias_buf;
        id<MTLBuffer> sib = (__bridge id<MTLBuffer>)state_in_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> sob = (__bridge id<MTLBuffer>)state_out_buf;

        int any_private = 0;
        bm_status st = validate_conv1d_metal_bufs(
            eng->dev, desc, 1u, xb, 0u, wb, 0u, bb, 0u, sib, 0u, yb, 0u, sob,
            0u, &any_private);
        if (st != BM_OK) {
            return st;
        }
        if ((eng->mode == BM_SSM_CPU || eng->mode == BM_SSM_HETERO) &&
            any_private) {
            return BM_ERR_ARG;
        }
        bm_ssm_mode eff = eng->mode;
        if (eff == BM_SSM_AUTO) {
            const size_t elems = (size_t)desc->batch * desc->channels;
            eff = (!any_private && elems <= 65536u) ? BM_SSM_CPU : BM_SSM_GPU;
        }
        if (eff == BM_SSM_CPU) {
            return bm_cpu_ssm_conv1d_step(desc, xb.contents, wb.contents,
                                          bb != nil ? bb.contents : NULL,
                                          sib != nil ? sib.contents : NULL,
                                          yb.contents,
                                          sob != nil ? sob.contents : NULL, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb =
            [eng->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_conv1d_impl(eng, cb, desc, xb, 0u, wb, 0u, bb, 0u, sib, 0u,
                                yb, 0u, sob, 0u, 1);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}
