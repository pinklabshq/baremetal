// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

#include <baremetal/rand.h>
#include <baremetal/timing.h>

// Hidden CPU helpers and slice entry points defined in src/cpu_rand.c.
__attribute__((visibility("hidden"))) const uint32_t (*bm_rand_sobol_table(
    void))[32];

__attribute__((visibility("hidden"))) void
bm_rand_uniform_bounds_f32(double low, double high, uint32_t flags,
                           float *lo_out, float *span_out, float *lo_clamp_out,
                           float *hi_clamp_out);

__attribute__((visibility("hidden"))) void
bm_rand_uniform_bounds_f16(double low, double high, uint32_t flags,
                           uint16_t *lo_clamp_out, uint16_t *hi_clamp_out);

__attribute__((visibility("hidden"))) void
bm_rand_trunc_params(double mean, double stddev, double trunc_lo,
                     double trunc_hi, float *pa_out, float *span_out,
                     float *sign_out, float *lo_out, float *hi_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_rand_uniform_slice(const bm_rand_uniform_desc *desc, void *out,
                          uint64_t start, uint64_t count, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_rand_normal_slice(const bm_rand_normal_desc *desc, void *out,
                         uint64_t start, uint64_t count, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_rand_sobol_slice(const bm_rand_sobol_desc *desc, void *out,
                        uint64_t pt_start, uint64_t pt_count, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_rand_categorical_slice(const bm_rand_categorical_desc *desc,
                              const void *logits, uint32_t *out,
                              uint32_t b_start, uint32_t b_count,
                              uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_rand_mc_gbm_paths(const bm_rand_mc_gbm_desc *desc,
                         const bm_rand_gbm_option *options, uint32_t pair_start,
                         uint32_t pair_count, double *mean_out, double *m2_out,
                         uint64_t *cnt_out, uint32_t threads);

#define RAND_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define RAND_HETERO_RATE_WEIGHT 0.5
#define RAND_HETERO_SNAP_RATIO 1.35
#define RAND_HETERO_OVERHEAD_CAP_NS 2000000ull
#define RAND_HETERO_HYSTERESIS 0.02
#define RAND_HETERO_MIN_FRAC 0.35
#define RAND_HETERO_MAX_FRAC 0.96

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static size_t rand_dtype_bytes(bm_rand_dtype dt)
{
    switch (dt) {
    case BM_RAND_U32:
    case BM_RAND_F32:
        return 4u;
    case BM_RAND_F16:
        return 2u;
    case BM_RAND_F64:
        return 8u;
    }
    return 0u;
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

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static inline uint64_t host_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline uint32_t clamp_tg(id<MTLComputePipelineState> pso, uint32_t want)
{
    const uint32_t lim = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    uint32_t tg = want < lim ? want : lim;
    return tg < 1u ? 1u : tg;
}

static uint64_t hash_u64(uint64_t h, uint64_t v)
{
    return (h * 1315423911ull) ^ v;
}

// ---------------------------------------------------------------------------
// Shared Host / Metal MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_uniform_p {
    uint64_t count;
    uint64_t off_base; // desc->offset + start
    uint32_t k0;
    uint32_t k1;
    uint32_t dtype; // 0=U32, 1=F32, 2=F16
    uint32_t flags; // 0 or BM_RAND_UNIFORM_OPEN
    uint32_t is_std_01;
    uint32_t lo_cl_h;
    uint32_t hi_cl_h;
    uint32_t pad0;
    float lo_f;
    float span_f;
    float lo_cl_f;
    float hi_cl_f;
} gpu_uniform_p;

typedef struct gpu_normal_p {
    uint64_t count;
    uint64_t off_base; // desc->offset + start
    uint32_t k0;
    uint32_t k1;
    uint32_t dtype;  // 1=F32, 2=F16
    uint32_t std_01; // 1 when mean==0 && stddev==1
    float mean_f;
    float std_f;
    float pa_f;
    float pspan_f;
    float tsgn_f;
    float tlo_f;
    float thi_f;
    float pad0;
} gpu_normal_p;

typedef struct gpu_sobol_p {
    uint64_t pt_count;
    uint32_t pt_off; // (uint32_t)(desc->offset + pt_start)
    uint32_t dim;
    uint32_t dtype; // 0=U32, 1=F32, 2=F16
    uint32_t flags;
    uint32_t k0;
    uint32_t k1;
} gpu_sobol_p;

typedef struct gpu_cat_p {
    uint64_t offset;
    uint32_t batch;
    uint32_t vocab;
    uint32_t num_samples;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t is_f16;
    uint32_t k0;
    uint32_t k1;
    uint32_t splits;
    uint32_t is_temp_one;
    float inv_temp;
    uint32_t aligned_f4;
} gpu_cat_p;

typedef struct gpu_mc_p {
    uint64_t offset;
    uint32_t n_options;
    uint32_t n_steps;
    uint32_t pair_start;
    uint32_t pair_end;
    uint32_t n_tg;
    uint32_t is_anti;
    uint32_t is_sobol;
    uint32_t has_stderr;
    uint32_t k0;
    uint32_t k1;
} gpu_mc_p;

typedef struct gpu_mc_partial {
    uint32_t cnt;
    uint32_t pad0;
    float mean_hi;
    float mean_lo;
    float m2_hi;
    float m2_lo;
} gpu_mc_partial;

// ---------------------------------------------------------------------------
// Metal Shading Language Source (Compiled at Runtime under MTLMathModeSafe)
// ---------------------------------------------------------------------------

static const char rand_msl_part1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant uint kM0 = 0xD2511F53u;\n"
    "constant uint kM1 = 0xCD9E8D57u;\n"
    "constant uint kW0 = 0x9E3779B9u;\n"
    "constant uint kW1 = 0xBB67AE85u;\n"
    "constant uint kTagSobol  = 0x534F424Cu;\n"
    "constant uint kTagGumbel = 0x474D424Cu;\n"
    "constant uint kTagGbm    = 0x47424D30u;\n"
    "\n"
    "struct UniformP {\n"
    "    ulong count, off_base;\n"
    "    uint k0, k1, dtype, flags, is_std_01, lo_cl_h, hi_cl_h, pad0;\n"
    "    float lo_f, span_f, lo_cl_f, hi_cl_f;\n"
    "};\n"
    "struct NormalP {\n"
    "    ulong count, off_base;\n"
    "    uint k0, k1, dtype, std_01;\n"
    "    float mean_f, std_f, pa_f, pspan_f, tsgn_f, tlo_f, thi_f, pad0;\n"
    "};\n"
    "struct SobolP {\n"
    "    ulong pt_count;\n"
    "    uint pt_off, dim, dtype, flags, k0, k1;\n"
    "};\n"
    "struct CatP {\n"
    "    ulong offset;\n"
    "    uint batch, vocab, num_samples, b_start, b_count, is_f16;\n"
    "    uint k0, k1, splits, is_temp_one;\n"
    "    float inv_temp;\n"
    "    uint aligned_f4;\n"
    "};\n"
    "struct GbmOpt {\n"
    "    float s0, strike, rate, sigma, maturity;\n"
    "    uint is_put, is_asian, pad0;\n"
    "};\n"
    "struct McP {\n"
    "    ulong offset;\n"
    "    uint n_options, n_steps, pair_start, pair_end, n_tg;\n"
    "    uint is_anti, is_sobol, has_stderr, k0, k1;\n"
    "};\n"
    "struct McPartial {\n"
    "    uint cnt, pad0;\n"
    "    float2 mean;\n"
    "    float2 m2;\n"
    "};\n"
    "struct CatPartial {\n"
    "    float score;\n"
    "    uint idx;\n"
    "};\n"
    "\n"
    "static inline uint4 philox4x32_10(uint4 c, uint2 k) {\n"
    "    #pragma unroll\n"
    "    for (int s = 0; s < 10; s++) {\n"
    "        uint hi0 = mulhi(kM0, c.x);\n"
    "        uint lo0 = kM0 * c.x;\n"
    "        uint hi1 = mulhi(kM1, c.z);\n"
    "        uint lo1 = kM1 * c.z;\n"
    "        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);\n"
    "        k.x += kW0;\n"
    "        k.y += kW1;\n"
    "    }\n"
    "    return c;\n"
    "}\n"
    "\n"
    "static inline float rand_u_open(uint u) {\n"
    "    return fma(float(u >> 9u), 0x1.0p-23f, 0x1.0p-24f);\n"
    "}\n"
    "\n"
    "static inline float rand_log_f32(float x) {\n"
    "    uint xi = as_type<uint>(x);\n"
    "    uint tmp = xi - 0x3f3504f3u;\n"
    "    int e = as_type<int>(tmp) >> 23;\n"
    "    float m = as_type<float>((tmp & 0x007fffffu) + 0x3f3504f3u);\n"
    "    float r = m - 1.0f;\n"
    "    float r2 = r * r;\n"
    "    float r4 = r2 * r2;\n"
    "    float r8 = r4 * r4;\n"
    "    float p0 = fma(0x1.555548p-2f, r, -0x1.fffffep-2f);\n"
    "    float p1 = fma(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);\n"
    "    float p2 = fma(0x1.22463ep-3f, r, -0x1.548f8cp-3f);\n"
    "    float p3 = fma(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);\n"
    "    float poly = r2 * fma(r8, -0x1.4a4e3cp-4f,\n"
    "                          fma(r4, fma(r2, p3, p2), fma(r2, p1, p0)));\n"
    "    float ef = float(e);\n"
    "    float lo = fma(ef, 1.428606765330187045e-6f, poly);\n"
    "    return fma(ef, 0.693145751953125f, r + lo);\n"
    "}\n"
    "\n"
    "static inline void rand_sincospi2_f32(float u, thread float &sn, thread float &cs) {\n"
    "    float u4 = u * 4.0f;\n"
    "    float qf = rint(u4);\n"
    "    uint q = uint(int(qf));\n"
    "    float t = u4 - qf;\n"
    "    float t2 = t * t;\n"
    "    float t4 = t2 * t2;\n"
    "    float s01 = fma(t2, -0x1.4abbcep-1f, 0x1.921fb6p+0f);\n"
    "    float s23 = fma(t2, -0x1.32ca9ep-8f, 0x1.466bbap-4f);\n"
    "    float sr = t * fma(t4, fma(t4, 0x1.4bc87ap-13f, s23), s01);\n"
    "    float c01 = fma(t2, 0x1.03c1f0p-2f, -0x1.3bd3ccp+0f);\n"
    "    float c23 = fma(t2, 0x1.e1ece8p-11f, -0x1.55d3c2p-6f);\n"
    "    float cr = fma(t2, fma(t4, fma(t4, -0x1.a20280p-16f, c23), c01), 1.0f);\n"
    "    bool sw = (q & 1u) != 0u;\n"
    "    uint s_neg = (q & 2u) << 30u;\n"
    "    uint c_neg = ((q + 1u) & 2u) << 30u;\n"
    "    sn = as_type<float>(as_type<uint>(sw ? cr : sr) ^ s_neg);\n"
    "    cs = as_type<float>(as_type<uint>(sw ? sr : cr) ^ c_neg);\n"
    "}\n"
    "\n"
    "static inline float rand_norminv_f32(float p) {\n"
    "    float q = (p < 0.5f) ? p : (1.0f - p);\n"
    "    float x = fma(2.0f, p, -1.0f);\n"
    "    float w = -rand_log_f32(4.0f * (q * (1.0f - q)));\n"
    "    if (w < 5.0f) {\n"
    "        float t = w - 2.5f;\n"
    "        float acc = -0x1.a8af9ap-27f;\n"
    "        acc = fma(acc, t, 0x1.1ae062p-25f);\n"
    "        acc = fma(acc, t, 0x1.616078p-21f);\n"
    "        acc = fma(acc, t, -0x1.48b1b8p-18f);\n"
    "        acc = fma(acc, t, -0x1.d6b5f2p-18f);\n"
    "        acc = fma(acc, t, 0x1.43c9f6p-12f);\n"
    "        acc = fma(acc, t, -0x1.d06dacp-10f);\n"
    "        acc = fma(acc, t, -0x1.832b1ep-8f);\n"
    "        acc = fma(acc, t, 0x1.652c5cp-2f);\n"
    "        acc = fma(acc, t, 0x1.0fc8bcp+1f);\n"
    "        return x * acc;\n"
    "    }\n"
    "    float s = precise::sqrt(w);\n"
    "    float mag;\n"
    "    if (s < 6.0f) {\n"
    "        float t = s - 4.0f;\n"
    "        float acc = 0x1.149aa8p-22f;\n"
    "        acc = fma(acc, t, 0x1.5dc430p-22f);\n"
    "        acc = fma(acc, t, -0x1.b6d3dep-18f);\n"
    "        acc = fma(acc, t, 0x1.003b5ep-16f);\n"
    "        acc = fma(acc, t, -0x1.3cb620p-17f);\n"
    "        acc = fma(acc, t, -0x1.326e04p-14f);\n"
    "        acc = fma(acc, t, 0x1.6436aep-11f);\n"
    "        acc = fma(acc, t, -0x1.01bc12p-8f);\n"
    "        acc = fma(acc, t, 0x1.1f0704p-6f);\n"
    "        acc = fma(acc, t, 0x1.5b8998p+0f);\n"
    "        mag = s * acc;\n"
    "    } else {\n"
    "        float rq = precise::sqrt(-2.0f * rand_log_f32(q));\n"
    "        float num = -7.784894002430293e-3f;\n"
    "        num = fma(num, rq, -3.223964580411365e-1f);\n"
    "        num = fma(num, rq, -2.400758277161838e+0f);\n"
    "        num = fma(num, rq, -2.549732539343734e+0f);\n"
    "        num = fma(num, rq, 4.374664141464968e+0f);\n"
    "        num = fma(num, rq, 2.938163982698783e+0f);\n"
    "        float den = 7.784695709041462e-3f;\n"
    "        den = fma(den, rq, 3.224671290700398e-1f);\n"
    "        den = fma(den, rq, 2.445134137142996e+0f);\n"
    "        den = fma(den, rq, 3.754408661907416e+0f);\n"
    "        den = fma(den, rq, 1.0f);\n"
    "        mag = -(num / den);\n"
    "    }\n"
    "    return (p < 0.5f) ? -mag : mag;\n"
    "}\n"
    "\n"
    "static inline float uniform_map_f32(uint u, constant UniformP &p) {\n"
    "    if ((p.flags & 1u) != 0u) {\n"
    "        float uo = rand_u_open(u);\n"
    "        if (p.is_std_01 != 0u) return uo;\n"
    "        return clamp(fma(uo, p.span_f, p.lo_f), p.lo_cl_f, p.hi_cl_f);\n"
    "    }\n"
    "    float u01 = float(u >> 8u) * 0x1.0p-24f;\n"
    "    if (p.is_std_01 != 0u) return u01;\n"
    "    return min(fma(u01, p.span_f, p.lo_f), p.hi_cl_f);\n"
    "}\n"
    "\n"
    "static inline half uniform_map_f16(uint u, constant UniformP &p) {\n"
    "    half h = half(uniform_map_f32(u, p));\n"
    "    half lo = as_type<half>(ushort(p.lo_cl_h));\n"
    "    half hi = as_type<half>(ushort(p.hi_cl_h));\n"
    "    return clamp(h, lo, hi);\n"
    "}\n"
    "\n"
    "static inline float2 bm_pair(uint u0, uint u1, constant NormalP &p) {\n"
    "    float a = rand_u_open(u0);\n"
    "    float b = rand_u_open(u1);\n"
    "    float rad = precise::sqrt(-2.0f * rand_log_f32(a));\n"
    "    float sn, cs;\n"
    "    rand_sincospi2_f32(b, sn, cs);\n"
    "    float z0 = rad * cs;\n"
    "    float z1 = rad * sn;\n"
    "    if (p.std_01 == 0u) {\n"
    "        z0 = fma(z0, p.std_f, p.mean_f);\n"
    "        z1 = fma(z1, p.std_f, p.mean_f);\n"
    "    }\n"
    "    return float2(z0, z1);\n"
    "}\n"
    "\n"
    "static inline float trunc_map_f32(uint u, constant NormalP &p) {\n"
    "    float uo = rand_u_open(u);\n"
    "    float x;\n"
    "    if (p.pspan_f > 1e-35f) {\n"
    "        float pr = clamp(fma(uo, p.pspan_f, p.pa_f), 0x1.0p-120f, 0x1.fffffep-1f);\n"
    "        float z = p.tsgn_f * rand_norminv_f32(pr);\n"
    "        x = fma(z, p.std_f, p.mean_f);\n"
    "    } else {\n"
    "        x = fma(uo, p.thi_f - p.tlo_f, p.tlo_f);\n"
    "    }\n"
    "    return clamp(x, p.tlo_f, p.thi_f);\n"
    "}\n";

static const char rand_msl_part2[] =
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Kernels 1 & 2: Uniform and Box-Muller / Truncated Normal\n"
    "// -------------------------------------------------------------------\n"
    "\n"
    "kernel void rand_uniform_vec4_u32(device uint *out [[buffer(0)]],\n"
    "                                  constant UniformP &p [[buffer(1)]],\n"
    "                                  uint gid [[thread_position_in_grid]]) {\n"
    "    ulong base = ulong(gid) * 4ul;\n"
    "    if (base >= p.count) return;\n"
    "    ulong blk = (p.off_base + base) >> 2;\n"
    "    uint4 raw = philox4x32_10(uint4(uint(blk), uint(blk >> 32), 0u, 0u), uint2(p.k0, p.k1));\n"
    "    if (base + 4ul <= p.count) {\n"
    "        reinterpret_cast<device uint4 *>(out)[gid] = raw;\n"
    "    } else {\n"
    "        if (base + 0ul < p.count) out[base + 0ul] = raw.x;\n"
    "        if (base + 1ul < p.count) out[base + 1ul] = raw.y;\n"
    "        if (base + 2ul < p.count) out[base + 2ul] = raw.z;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rand_uniform_vec4_f32(device float *out [[buffer(0)]],\n"
    "                                  constant UniformP &p [[buffer(1)]],\n"
    "                                  uint gid [[thread_position_in_grid]]) {\n"
    "    ulong base = ulong(gid) * 4ul;\n"
    "    if (base >= p.count) return;\n"
    "    ulong blk = (p.off_base + base) >> 2;\n"
    "    uint4 raw = philox4x32_10(uint4(uint(blk), uint(blk >> 32), 0u, 0u), uint2(p.k0, p.k1));\n"
    "    float4 v = float4(uniform_map_f32(raw.x, p), uniform_map_f32(raw.y, p),\n"
    "                      uniform_map_f32(raw.z, p), uniform_map_f32(raw.w, p));\n"
    "    if (base + 4ul <= p.count) {\n"
    "        reinterpret_cast<device float4 *>(out)[gid] = v;\n"
    "    } else {\n"
    "        if (base + 0ul < p.count) out[base + 0ul] = v.x;\n"
    "        if (base + 1ul < p.count) out[base + 1ul] = v.y;\n"
    "        if (base + 2ul < p.count) out[base + 2ul] = v.z;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rand_uniform_vec4_f16(device half *out [[buffer(0)]],\n"
    "                                  constant UniformP &p [[buffer(1)]],\n"
    "                                  uint gid [[thread_position_in_grid]]) {\n"
    "    ulong base = ulong(gid) * 4ul;\n"
    "    if (base >= p.count) return;\n"
    "    ulong blk = (p.off_base + base) >> 2;\n"
    "    uint4 raw = philox4x32_10(uint4(uint(blk), uint(blk >> 32), 0u, 0u), uint2(p.k0, p.k1));\n"
    "    half4 v = half4(uniform_map_f16(raw.x, p), uniform_map_f16(raw.y, p),\n"
    "                    uniform_map_f16(raw.z, p), uniform_map_f16(raw.w, p));\n"
    "    if (base + 4ul <= p.count) {\n"
    "        reinterpret_cast<device half4 *>(out)[gid] = v;\n"
    "    } else {\n"
    "        if (base + 0ul < p.count) out[base + 0ul] = v.x;\n"
    "        if (base + 1ul < p.count) out[base + 1ul] = v.y;\n"
    "        if (base + 2ul < p.count) out[base + 2ul] = v.z;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rand_uniform_general(device uchar *out [[buffer(0)]],\n"
    "                                 constant UniformP &p [[buffer(1)]],\n"
    "                                 uint gid [[thread_position_in_grid]]) {\n"
    "    ulong i = ulong(gid);\n"
    "    if (i >= p.count) return;\n"
    "    ulong g = p.off_base + i;\n"
    "    ulong blk = g >> 2;\n"
    "    uint4 raw = philox4x32_10(uint4(uint(blk), uint(blk >> 32), 0u, 0u), uint2(p.k0, p.k1));\n"
    "    uint comp = uint(g & 3ul);\n"
    "    uint u = (comp == 0u) ? raw.x : ((comp == 1u) ? raw.y : ((comp == 2u) ? raw.z : raw.w));\n"
    "    if (p.dtype == 0u) {\n"
    "        reinterpret_cast<device uint *>(out)[i] = u;\n"
    "    } else if (p.dtype == 1u) {\n"
    "        reinterpret_cast<device float *>(out)[i] = uniform_map_f32(u, p);\n"
    "    } else {\n"
    "        reinterpret_cast<device half *>(out)[i] = uniform_map_f16(u, p);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rand_normal_bm_vec4_f32(device float *out [[buffer(0)]],\n"
    "                                    constant NormalP &p [[buffer(1)]],\n"
    "                                    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong base = ulong(gid) * 4ul;\n"
    "    if (base >= p.count) return;\n"
    "    ulong blk = (p.off_base + base) >> 2;\n"
    "    uint4 raw = philox4x32_10(uint4(uint(blk), uint(blk >> 32), 0u, 0u), uint2(p.k0, p.k1));\n"
    "    float2 z01 = bm_pair(raw.x, raw.y, p);\n"
    "    float2 z23 = bm_pair(raw.z, raw.w, p);\n"
    "    if (base + 4ul <= p.count) {\n"
    "        reinterpret_cast<device float4 *>(out)[gid] = float4(z01, z23);\n"
    "    } else {\n"
    "        if (base + 0ul < p.count) out[base + 0ul] = z01.x;\n"
    "        if (base + 1ul < p.count) out[base + 1ul] = z01.y;\n"
    "        if (base + 2ul < p.count) out[base + 2ul] = z23.x;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rand_normal_bm_vec4_f16(device half *out [[buffer(0)]],\n"
    "                                    constant NormalP &p [[buffer(1)]],\n"
    "                                    uint gid [[thread_position_in_grid]]) {\n"
    "    ulong base = ulong(gid) * 4ul;\n"
    "    if (base >= p.count) return;\n"
    "    ulong blk = (p.off_base + base) >> 2;\n"
    "    uint4 raw = philox4x32_10(uint4(uint(blk), uint(blk >> 32), 0u, 0u), uint2(p.k0, p.k1));\n"
    "    float2 z01 = bm_pair(raw.x, raw.y, p);\n"
    "    float2 z23 = bm_pair(raw.z, raw.w, p);\n"
    "    half4 h = half4(half(z01.x), half(z01.y), half(z23.x), half(z23.y));\n"
    "    if (base + 4ul <= p.count) {\n"
    "        reinterpret_cast<device half4 *>(out)[gid] = h;\n"
    "    } else {\n"
    "        if (base + 0ul < p.count) out[base + 0ul] = h.x;\n"
    "        if (base + 1ul < p.count) out[base + 1ul] = h.y;\n"
    "        if (base + 2ul < p.count) out[base + 2ul] = h.z;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rand_normal_bm_general(device uchar *out [[buffer(0)]],\n"
    "                                   constant NormalP &p [[buffer(1)]],\n"
    "                                   uint gid [[thread_position_in_grid]]) {\n"
    "    ulong i = ulong(gid);\n"
    "    if (i >= p.count) return;\n"
    "    ulong g = p.off_base + i;\n"
    "    ulong blk = g >> 2;\n"
    "    uint4 raw = philox4x32_10(uint4(uint(blk), uint(blk >> 32), 0u, 0u), uint2(p.k0, p.k1));\n"
    "    uint comp = uint(g & 3ul);\n"
    "    float2 zp = (comp < 2u) ? bm_pair(raw.x, raw.y, p) : bm_pair(raw.z, raw.w, p);\n"
    "    float v = ((comp & 1u) == 0u) ? zp.x : zp.y;\n"
    "    if (p.dtype == 1u) {\n"
    "        reinterpret_cast<device float *>(out)[i] = v;\n"
    "    } else {\n"
    "        reinterpret_cast<device half *>(out)[i] = half(v);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rand_normal_trunc(device uchar *out [[buffer(0)]],\n"
    "                              constant NormalP &p [[buffer(1)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    ulong i = ulong(gid);\n"
    "    if (i >= p.count) return;\n"
    "    ulong g = p.off_base + i;\n"
    "    ulong blk = g >> 2;\n"
    "    uint4 raw = philox4x32_10(uint4(uint(blk), uint(blk >> 32), 0u, 0u), uint2(p.k0, p.k1));\n"
    "    uint comp = uint(g & 3ul);\n"
    "    uint u = (comp == 0u) ? raw.x : ((comp == 1u) ? raw.y : ((comp == 2u) ? raw.z : raw.w));\n"
    "    float v = trunc_map_f32(u, p);\n"
    "    if (p.dtype == 1u) {\n"
    "        reinterpret_cast<device float *>(out)[i] = v;\n"
    "    } else {\n"
    "        reinterpret_cast<device half *>(out)[i] = half(v);\n"
    "    }\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Kernel 3: Direct O(1) Gray-Code Joe-Kuo Sobol QMC\n"
    "// -------------------------------------------------------------------\n"
    "\n"
    "kernel void rand_sobol(device const uint *V [[buffer(0)]],\n"
    "                       device uchar *out [[buffer(1)]],\n"
    "                       constant SobolP &p [[buffer(2)]],\n"
    "                       uint gid [[thread_position_in_grid]]) {\n"
    "    ulong total = p.pt_count * ulong(p.dim);\n"
    "    ulong idx = ulong(gid);\n"
    "    if (idx >= total) return;\n"
    "    uint pt = uint(idx / ulong(p.dim));\n"
    "    uint d = uint(idx - ulong(pt) * ulong(p.dim));\n"
    "    uint seq = p.pt_off + pt;\n"
    "    uint g = seq ^ (seq >> 1u);\n"
    "    uint x = 0u;\n"
    "    device const uint *vd = V + d * 32u;\n"
    "    while (g != 0u) {\n"
    "        uint b = ctz(g);\n"
    "        x ^= vd[b];\n"
    "        g &= g - 1u;\n"
    "    }\n"
    "    if ((p.flags & 1u) != 0u) {\n"
    "        uint4 sh = philox4x32_10(uint4(d >> 2u, 0u, kTagSobol, 0u), uint2(p.k0, p.k1));\n"
    "        uint c = d & 3u;\n"
    "        uint sv = (c == 0u) ? sh.x : ((c == 1u) ? sh.y : ((c == 2u) ? sh.z : sh.w));\n"
    "        x ^= sv;\n"
    "    }\n"
    "    if (p.dtype == 0u) {\n"
    "        reinterpret_cast<device uint *>(out)[idx] = x;\n"
    "    } else if ((p.flags & 2u) != 0u) {\n"
    "        float v = rand_norminv_f32(rand_u_open(x));\n"
    "        if (p.dtype == 1u) reinterpret_cast<device float *>(out)[idx] = v;\n"
    "        else reinterpret_cast<device half *>(out)[idx] = half(v);\n"
    "    } else {\n"
    "        float v = float(x >> 8u) * 0x1.0p-24f;\n"
    "        if (p.dtype == 1u) {\n"
    "            reinterpret_cast<device float *>(out)[idx] = v;\n"
    "        } else {\n"
    "            half h = half(v);\n"
    "            half hi = as_type<half>(ushort(0x3BFFu));\n"
    "            reinterpret_cast<device half *>(out)[idx] = min(h, hi);\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char rand_msl_part3[] =
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Kernel 4: Single-Pass & Split-V Gumbel-Max Categorical Sampling\n"
    "// -------------------------------------------------------------------\n"
    "\n"
    "static inline float gumbel_f32(uint u) {\n"
    "    float e = -rand_log_f32(rand_u_open(u));\n"
    "    return -rand_log_f32(e);\n"
    "}\n"
    "\n"
    "static inline void argmax_take(float s, uint i, thread float &bs, thread uint &bi) {\n"
    "    if (s > bs || (s == bs && i < bi)) {\n"
    "        bs = s;\n"
    "        bi = i;\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void simd_argmax(thread float &bs, thread uint &bi) {\n"
    "    for (ushort off = 16; off > 0; off >>= 1) {\n"
    "        float os = simd_shuffle_down(bs, off);\n"
    "        uint oi = simd_shuffle_down(bi, off);\n"
    "        argmax_take(os, oi, bs, bi);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rand_cat_1pass(device const uchar *logits [[buffer(0)]],\n"
    "                           device uint *out [[buffer(1)]],\n"
    "                           constant CatP &p [[buffer(2)]],\n"
    "                           uint tgid [[threadgroup_position_in_grid]],\n"
    "                           uint lid [[thread_position_in_threadgroup]],\n"
    "                           uint tgsz [[threads_per_threadgroup]],\n"
    "                           uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                           uint sg_idx [[thread_index_in_simdgroup]]) {\n"
    "    uint b = p.b_start + (tgid / p.num_samples);\n"
    "    uint k = tgid - (tgid / p.num_samples) * p.num_samples;\n"
    "    if (b >= p.b_start + p.b_count) return;\n"
    "    ulong row_id = p.offset + ulong(b) * ulong(p.num_samples) + ulong(k);\n"
    "    uint c1 = uint(row_id);\n"
    "    uint c2 = uint(row_id >> 32);\n"
    "    uint2 key = uint2(p.k0, p.k1);\n"
    "    uint V = p.vocab;\n"
    "    uint n4 = V >> 2u;\n"
    "    float bs = -INFINITY;\n"
    "    uint bi = 0u;\n"
    "    if (p.is_f16 == 0u) {\n"
    "        device const float *row = reinterpret_cast<device const float *>(logits) + ulong(b) * ulong(V);\n"
    "        bool aligned4 = (p.aligned_f4 != 0u) && (((ulong(b) * ulong(V)) & 3ul) == 0ul);\n"
    "        if (aligned4) {\n"
    "            device const float4 *row4 = reinterpret_cast<device const float4 *>(row);\n"
    "            uint stride = tgsz << 1u;\n"
    "            uint blk = lid;\n"
    "            for (; blk + tgsz < n4; blk += stride) {\n"
    "                float4 lv0 = row4[blk];\n"
    "                float4 lv1 = row4[blk + tgsz];\n"
    "                uint4 r0 = philox4x32_10(uint4(blk, c1, c2, kTagGumbel), key);\n"
    "                uint4 r1 = philox4x32_10(uint4(blk + tgsz, c1, c2, kTagGumbel), key);\n"
    "                float4 g0 = float4(gumbel_f32(r0.x), gumbel_f32(r0.y),\n"
    "                                   gumbel_f32(r0.z), gumbel_f32(r0.w));\n"
    "                float4 g1 = float4(gumbel_f32(r1.x), gumbel_f32(r1.y),\n"
    "                                   gumbel_f32(r1.z), gumbel_f32(r1.w));\n"
    "                float4 s0 = (p.is_temp_one != 0u) ? (lv0 + g0) : fma(lv0, p.inv_temp, g0);\n"
    "                float4 s1 = (p.is_temp_one != 0u) ? (lv1 + g1) : fma(lv1, p.inv_temp, g1);\n"
    "                uint v0 = blk << 2u, v1 = (blk + tgsz) << 2u;\n"
    "                if (s0.x > bs) { bs = s0.x; bi = v0; }\n"
    "                if (s0.y > bs) { bs = s0.y; bi = v0 + 1u; }\n"
    "                if (s0.z > bs) { bs = s0.z; bi = v0 + 2u; }\n"
    "                if (s0.w > bs) { bs = s0.w; bi = v0 + 3u; }\n"
    "                if (s1.x > bs) { bs = s1.x; bi = v1; }\n"
    "                if (s1.y > bs) { bs = s1.y; bi = v1 + 1u; }\n"
    "                if (s1.z > bs) { bs = s1.z; bi = v1 + 2u; }\n"
    "                if (s1.w > bs) { bs = s1.w; bi = v1 + 3u; }\n"
    "            }\n"
    "            if (blk < n4) {\n"
    "                float4 lv = row4[blk];\n"
    "                uint4 raw = philox4x32_10(uint4(blk, c1, c2, kTagGumbel), key);\n"
    "                float4 gv = float4(gumbel_f32(raw.x), gumbel_f32(raw.y),\n"
    "                                   gumbel_f32(raw.z), gumbel_f32(raw.w));\n"
    "                float4 sc = (p.is_temp_one != 0u) ? (lv + gv) : fma(lv, p.inv_temp, gv);\n"
    "                uint v0 = blk << 2u;\n"
    "                if (sc.x > bs) { bs = sc.x; bi = v0; }\n"
    "                if (sc.y > bs) { bs = sc.y; bi = v0 + 1u; }\n"
    "                if (sc.z > bs) { bs = sc.z; bi = v0 + 2u; }\n"
    "                if (sc.w > bs) { bs = sc.w; bi = v0 + 3u; }\n"
    "            }\n"
    "        } else {\n"
    "            for (uint blk = lid; blk < n4; blk += tgsz) {\n"
    "                uint v0 = blk << 2u;\n"
    "                float4 lv = float4(row[v0], row[v0+1u], row[v0+2u], row[v0+3u]);\n"
    "                uint4 raw = philox4x32_10(uint4(blk, c1, c2, kTagGumbel), key);\n"
    "                float4 gv = float4(gumbel_f32(raw.x), gumbel_f32(raw.y),\n"
    "                                   gumbel_f32(raw.z), gumbel_f32(raw.w));\n"
    "                float4 sc = (p.is_temp_one != 0u) ? (lv + gv) : fma(lv, p.inv_temp, gv);\n"
    "                if (sc.x > bs) { bs = sc.x; bi = v0; }\n"
    "                if (sc.y > bs) { bs = sc.y; bi = v0 + 1u; }\n"
    "                if (sc.z > bs) { bs = sc.z; bi = v0 + 2u; }\n"
    "                if (sc.w > bs) { bs = sc.w; bi = v0 + 3u; }\n"
    "            }\n"
    "        }\n"
    "        if (lid == 0u && (V & 3u) != 0u) {\n"
    "            uint4 raw = philox4x32_10(uint4(n4, c1, c2, kTagGumbel), key);\n"
    "            uint v0 = n4 << 2u;\n"
    "            uint rem = V - v0;\n"
    "            uint rv[3] = {raw.x, raw.y, raw.z};\n"
    "            for (uint m = 0u; m < rem; m++) {\n"
    "                float g = gumbel_f32(rv[m]);\n"
    "                float l = row[v0 + m];\n"
    "                float sc = (p.is_temp_one != 0u) ? (l + g) : fma(l, p.inv_temp, g);\n"
    "                argmax_take(sc, v0 + m, bs, bi);\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        device const half *row = reinterpret_cast<device const half *>(logits) + ulong(b) * ulong(V);\n"
    "        for (uint blk = lid; blk < n4; blk += tgsz) {\n"
    "            uint v0 = blk << 2u;\n"
    "            float4 lv = float4(float(row[v0]), float(row[v0+1u]), float(row[v0+2u]), float(row[v0+3u]));\n"
    "            uint4 raw = philox4x32_10(uint4(blk, c1, c2, kTagGumbel), key);\n"
    "            float4 gv = float4(gumbel_f32(raw.x), gumbel_f32(raw.y),\n"
    "                               gumbel_f32(raw.z), gumbel_f32(raw.w));\n"
    "            float4 sc = (p.is_temp_one != 0u) ? (lv + gv) : fma(lv, p.inv_temp, gv);\n"
    "            argmax_take(sc.x, v0 + 0u, bs, bi);\n"
    "            argmax_take(sc.y, v0 + 1u, bs, bi);\n"
    "            argmax_take(sc.z, v0 + 2u, bs, bi);\n"
    "            argmax_take(sc.w, v0 + 3u, bs, bi);\n"
    "        }\n"
    "        if (lid == 0u && (V & 3u) != 0u) {\n"
    "            uint4 raw = philox4x32_10(uint4(n4, c1, c2, kTagGumbel), key);\n"
    "            uint v0 = n4 << 2u;\n"
    "            uint rem = V - v0;\n"
    "            uint rv[3] = {raw.x, raw.y, raw.z};\n"
    "            for (uint m = 0u; m < rem; m++) {\n"
    "                float g = gumbel_f32(rv[m]);\n"
    "                float l = float(row[v0 + m]);\n"
    "                float sc = (p.is_temp_one != 0u) ? (l + g) : fma(l, p.inv_temp, g);\n"
    "                argmax_take(sc, v0 + m, bs, bi);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    simd_argmax(bs, bi);\n"
    "    threadgroup float sh_s[32];\n"
    "    threadgroup uint sh_i[32];\n"
    "    uint n_sg = (tgsz + 31u) >> 5u;\n"
    "    if (sg_idx == 0u) {\n"
    "        sh_s[sg_id] = bs;\n"
    "        sh_i[sg_id] = bi;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float rs = (sg_idx < n_sg) ? sh_s[sg_idx] : -INFINITY;\n"
    "        uint ri = (sg_idx < n_sg) ? sh_i[sg_idx] : 0u;\n"
    "        simd_argmax(rs, ri);\n"
    "        if (sg_idx == 0u) {\n"
    "            out[ulong(b) * ulong(p.num_samples) + ulong(k)] = ri;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rand_cat_split_part(device const uchar *logits [[buffer(0)]],\n"
    "                                device CatPartial *parts [[buffer(1)]],\n"
    "                                constant CatP &p [[buffer(2)]],\n"
    "                                uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                                uint2 lid2 [[thread_position_in_threadgroup]],\n"
    "                                uint2 tgsz2 [[threads_per_threadgroup]],\n"
    "                                uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                                uint sg_idx [[thread_index_in_simdgroup]]) {\n"
    "    uint lid = lid2.x;\n"
    "    uint tgsz = tgsz2.x;\n"
    "    uint sp = tgid.x;\n"
    "    uint bk = tgid.y;\n"
    "    uint b = p.b_start + (bk / p.num_samples);\n"
    "    uint k = bk - (bk / p.num_samples) * p.num_samples;\n"
    "    if (b >= p.b_start + p.b_count || sp >= p.splits) return;\n"
    "    ulong row_id = p.offset + ulong(b) * ulong(p.num_samples) + ulong(k);\n"
    "    uint c1 = uint(row_id);\n"
    "    uint c2 = uint(row_id >> 32);\n"
    "    uint2 key = uint2(p.k0, p.k1);\n"
    "    uint V = p.vocab;\n"
    "    uint n4 = V >> 2u;\n"
    "    uint blk0 = uint((ulong(n4) * ulong(sp)) / ulong(p.splits));\n"
    "    uint blk1 = uint((ulong(n4) * ulong(sp + 1u)) / ulong(p.splits));\n"
    "    float bs = -INFINITY;\n"
    "    uint bi = 0u;\n"
    "    if (p.is_f16 == 0u) {\n"
    "        device const float *row = reinterpret_cast<device const float *>(logits) + ulong(b) * ulong(V);\n"
    "        bool aligned4 = (p.aligned_f4 != 0u) && (((ulong(b) * ulong(V)) & 3ul) == 0ul);\n"
    "        if (aligned4) {\n"
    "            device const float4 *row4 = reinterpret_cast<device const float4 *>(row);\n"
    "            uint stride = tgsz << 1u;\n"
    "            uint blk = blk0 + lid;\n"
    "            for (; blk + tgsz < blk1; blk += stride) {\n"
    "                float4 lv0 = row4[blk];\n"
    "                float4 lv1 = row4[blk + tgsz];\n"
    "                uint4 r0 = philox4x32_10(uint4(blk, c1, c2, kTagGumbel), key);\n"
    "                uint4 r1 = philox4x32_10(uint4(blk + tgsz, c1, c2, kTagGumbel), key);\n"
    "                float4 g0 = float4(gumbel_f32(r0.x), gumbel_f32(r0.y),\n"
    "                                   gumbel_f32(r0.z), gumbel_f32(r0.w));\n"
    "                float4 g1 = float4(gumbel_f32(r1.x), gumbel_f32(r1.y),\n"
    "                                   gumbel_f32(r1.z), gumbel_f32(r1.w));\n"
    "                float4 s0 = (p.is_temp_one != 0u) ? (lv0 + g0) : fma(lv0, p.inv_temp, g0);\n"
    "                float4 s1 = (p.is_temp_one != 0u) ? (lv1 + g1) : fma(lv1, p.inv_temp, g1);\n"
    "                uint v0 = blk << 2u, v1 = (blk + tgsz) << 2u;\n"
    "                if (s0.x > bs) { bs = s0.x; bi = v0; }\n"
    "                if (s0.y > bs) { bs = s0.y; bi = v0 + 1u; }\n"
    "                if (s0.z > bs) { bs = s0.z; bi = v0 + 2u; }\n"
    "                if (s0.w > bs) { bs = s0.w; bi = v0 + 3u; }\n"
    "                if (s1.x > bs) { bs = s1.x; bi = v1; }\n"
    "                if (s1.y > bs) { bs = s1.y; bi = v1 + 1u; }\n"
    "                if (s1.z > bs) { bs = s1.z; bi = v1 + 2u; }\n"
    "                if (s1.w > bs) { bs = s1.w; bi = v1 + 3u; }\n"
    "            }\n"
    "            if (blk < blk1) {\n"
    "                float4 lv = row4[blk];\n"
    "                uint4 raw = philox4x32_10(uint4(blk, c1, c2, kTagGumbel), key);\n"
    "                float4 gv = float4(gumbel_f32(raw.x), gumbel_f32(raw.y),\n"
    "                                   gumbel_f32(raw.z), gumbel_f32(raw.w));\n"
    "                float4 sc = (p.is_temp_one != 0u) ? (lv + gv) : fma(lv, p.inv_temp, gv);\n"
    "                uint v0 = blk << 2u;\n"
    "                if (sc.x > bs) { bs = sc.x; bi = v0; }\n"
    "                if (sc.y > bs) { bs = sc.y; bi = v0 + 1u; }\n"
    "                if (sc.z > bs) { bs = sc.z; bi = v0 + 2u; }\n"
    "                if (sc.w > bs) { bs = sc.w; bi = v0 + 3u; }\n"
    "            }\n"
    "        } else {\n"
    "            for (uint blk = blk0 + lid; blk < blk1; blk += tgsz) {\n"
    "                uint v0 = blk << 2u;\n"
    "                float4 lv = float4(row[v0], row[v0+1u], row[v0+2u], row[v0+3u]);\n"
    "                uint4 raw = philox4x32_10(uint4(blk, c1, c2, kTagGumbel), key);\n"
    "                float4 gv = float4(gumbel_f32(raw.x), gumbel_f32(raw.y),\n"
    "                                   gumbel_f32(raw.z), gumbel_f32(raw.w));\n"
    "                float4 sc = (p.is_temp_one != 0u) ? (lv + gv) : fma(lv, p.inv_temp, gv);\n"
    "                if (sc.x > bs) { bs = sc.x; bi = v0; }\n"
    "                if (sc.y > bs) { bs = sc.y; bi = v0 + 1u; }\n"
    "                if (sc.z > bs) { bs = sc.z; bi = v0 + 2u; }\n"
    "                if (sc.w > bs) { bs = sc.w; bi = v0 + 3u; }\n"
    "            }\n"
    "        }\n"
    "        if (sp + 1u == p.splits && lid == 0u && (V & 3u) != 0u) {\n"
    "            uint4 raw = philox4x32_10(uint4(n4, c1, c2, kTagGumbel), key);\n"
    "            uint v0 = n4 << 2u;\n"
    "            uint rem = V - v0;\n"
    "            uint rv[3] = {raw.x, raw.y, raw.z};\n"
    "            for (uint m = 0u; m < rem; m++) {\n"
    "                float g = gumbel_f32(rv[m]);\n"
    "                float l = row[v0 + m];\n"
    "                float sc = (p.is_temp_one != 0u) ? (l + g) : fma(l, p.inv_temp, g);\n"
    "                argmax_take(sc, v0 + m, bs, bi);\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        device const half *row = reinterpret_cast<device const half *>(logits) + ulong(b) * ulong(V);\n"
    "        for (uint blk = blk0 + lid; blk < blk1; blk += tgsz) {\n"
    "            uint v0 = blk << 2u;\n"
    "            float4 lv = float4(float(row[v0]), float(row[v0+1u]), float(row[v0+2u]), float(row[v0+3u]));\n"
    "            uint4 raw = philox4x32_10(uint4(blk, c1, c2, kTagGumbel), key);\n"
    "            float4 gv = float4(gumbel_f32(raw.x), gumbel_f32(raw.y),\n"
    "                               gumbel_f32(raw.z), gumbel_f32(raw.w));\n"
    "            float4 sc = (p.is_temp_one != 0u) ? (lv + gv) : fma(lv, p.inv_temp, gv);\n"
    "            argmax_take(sc.x, v0 + 0u, bs, bi);\n"
    "            argmax_take(sc.y, v0 + 1u, bs, bi);\n"
    "            argmax_take(sc.z, v0 + 2u, bs, bi);\n"
    "            argmax_take(sc.w, v0 + 3u, bs, bi);\n"
    "        }\n"
    "        if (sp + 1u == p.splits && lid == 0u && (V & 3u) != 0u) {\n"
    "            uint4 raw = philox4x32_10(uint4(n4, c1, c2, kTagGumbel), key);\n"
    "            uint v0 = n4 << 2u;\n"
    "            uint rem = V - v0;\n"
    "            uint rv[3] = {raw.x, raw.y, raw.z};\n"
    "            for (uint m = 0u; m < rem; m++) {\n"
    "                float g = gumbel_f32(rv[m]);\n"
    "                float l = float(row[v0 + m]);\n"
    "                float sc = (p.is_temp_one != 0u) ? (l + g) : fma(l, p.inv_temp, g);\n"
    "                argmax_take(sc, v0 + m, bs, bi);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    simd_argmax(bs, bi);\n"
    "    threadgroup float sh_s[32];\n"
    "    threadgroup uint sh_i[32];\n"
    "    uint n_sg = (tgsz + 31u) >> 5u;\n"
    "    if (sg_idx == 0u) {\n"
    "        sh_s[sg_id] = bs;\n"
    "        sh_i[sg_id] = bi;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float rs = (sg_idx < n_sg) ? sh_s[sg_idx] : -INFINITY;\n"
    "        uint ri = (sg_idx < n_sg) ? sh_i[sg_idx] : 0u;\n"
    "        simd_argmax(rs, ri);\n"
    "        if (sg_idx == 0u) {\n"
    "            parts[ulong(bk) * ulong(p.splits) + ulong(sp)] = CatPartial{rs, ri};\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rand_cat_split_reduce(device const CatPartial *parts [[buffer(0)]],\n"
    "                                  device uint *out [[buffer(1)]],\n"
    "                                  constant CatP &p [[buffer(2)]],\n"
    "                                  uint bk [[thread_position_in_grid]]) {\n"
    "    uint total = p.b_count * p.num_samples;\n"
    "    if (bk >= total) return;\n"
    "    uint b = p.b_start + (bk / p.num_samples);\n"
    "    uint k = bk - (bk / p.num_samples) * p.num_samples;\n"
    "    float bs = -INFINITY;\n"
    "    uint bi = 0u;\n"
    "    ulong base = ulong(bk) * ulong(p.splits);\n"
    "    for (uint sp = 0u; sp < p.splits; sp++) {\n"
    "        CatPartial cp = parts[base + ulong(sp)];\n"
    "        argmax_take(cp.score, cp.idx, bs, bi);\n"
    "    }\n"
    "    out[ulong(b) * ulong(p.num_samples) + ulong(k)] = bi;\n"
    "}\n";

static const char rand_msl_part4[] =
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Kernel 5: Fused Zero-Materialization GBM Monte Carlo (48-bit DS Chan)\n"
    "// -------------------------------------------------------------------\n"
    "\n"
    "static inline float2 ds_qts(float a, float b) {\n"
    "    float s = a + b;\n"
    "    float e = b - (s - a);\n"
    "    return float2(s, e);\n"
    "}\n"
    "static inline float2 ds_ts(float a, float b) {\n"
    "    float s = a + b;\n"
    "    float v = s - a;\n"
    "    float e = (a - (s - v)) + (b - v);\n"
    "    return float2(s, e);\n"
    "}\n"
    "static inline float2 ds_add(float2 a, float2 b) {\n"
    "    float2 s = ds_ts(a.x, b.x);\n"
    "    s.y += a.y + b.y;\n"
    "    return ds_qts(s.x, s.y);\n"
    "}\n"
    "static inline float2 ds_sub(float2 a, float2 b) {\n"
    "    return ds_add(a, float2(-b.x, -b.y));\n"
    "}\n"
    "static inline float2 ds_mul(float2 a, float2 b) {\n"
    "    float p = a.x * b.x;\n"
    "    float e = fma(a.x, b.x, -p);\n"
    "    e = fma(a.x, b.y, fma(a.y, b.x, e));\n"
    "    return ds_qts(p, e);\n"
    "}\n"
    "static inline float2 ds_div(float2 a, float2 b) {\n"
    "    float q1 = a.x / b.x;\n"
    "    float2 r = ds_sub(a, ds_mul(float2(q1, 0.0f), b));\n"
    "    float q2 = r.x / b.x;\n"
    "    return ds_qts(q1, q2);\n"
    "}\n"
    "static inline float2 ds_from_u32(uint n) {\n"
    "    float hi = float(n);\n"
    "    uint nhi = uint(hi);\n"
    "    float lo = (n >= nhi) ? float(n - nhi) : -float(nhi - n);\n"
    "    return float2(hi, lo);\n"
    "}\n"
    "\n"
    "static inline void chan_push_ds(float x, thread uint &cnt, thread float2 &mean, thread float2 &m2) {\n"
    "    cnt += 1u;\n"
    "    float2 xf = float2(x, 0.0f);\n"
    "    float2 d1 = ds_sub(xf, mean);\n"
    "    mean = ds_add(mean, ds_div(d1, ds_from_u32(cnt)));\n"
    "    float2 d2 = ds_sub(xf, mean);\n"
    "    m2 = ds_add(m2, ds_mul(d1, d2));\n"
    "}\n"
    "\n"
    "static inline void chan_merge_ds(thread uint &na, thread float2 &ma, thread float2 &m2a,\n"
    "                                 uint nb, float2 mb, float2 m2b) {\n"
    "    if (nb == 0u) return;\n"
    "    if (na == 0u) { na = nb; ma = mb; m2a = m2b; return; }\n"
    "    float2 fna = ds_from_u32(na);\n"
    "    float2 fnb = ds_from_u32(nb);\n"
    "    float2 fnab = ds_add(fna, fnb);\n"
    "    float2 delta = ds_sub(mb, ma);\n"
    "    ma = ds_add(ma, ds_mul(delta, ds_div(fnb, fnab)));\n"
    "    float2 w = ds_div(ds_mul(fna, fnb), fnab);\n"
    "    m2a = ds_add(ds_add(m2a, m2b), ds_mul(ds_mul(delta, delta), w));\n"
    "    na += nb;\n"
    "}\n"
    "\n"
    "static inline float2 bm_pair_mc(uint u0, uint u1) {\n"
    "    const float kNeg2Ln2 = -1.3862943611198906f;\n"
    "    const float kTwoPi   =  6.2831853071795865f;\n"
    "    float rad = precise::sqrt(kNeg2Ln2 * precise::log2(rand_u_open(u0)));\n"
    "    float cs;\n"
    "    float sn = precise::sincos(kTwoPi * rand_u_open(u1), cs);\n"
    "    return float2(rad * cs, rad * sn);\n"
    "}\n"
    "\n"
    "kernel void rand_mc_gbm_stage1(device const GbmOpt *opts [[buffer(0)]],\n"
    "                               device const uint *V [[buffer(1)]],\n"
    "                               device McPartial *partials [[buffer(2)]],\n"
    "                               constant McP &p [[buffer(3)]],\n"
    "                               uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                               uint2 lid2 [[thread_position_in_threadgroup]],\n"
    "                               uint2 tgsz2 [[threads_per_threadgroup]],\n"
    "                               uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                               uint sg_idx [[thread_index_in_simdgroup]]) {\n"
    "    uint lid = lid2.x;\n"
    "    uint tgsz = tgsz2.x;\n"
    "    uint tg = tgid.x;\n"
    "    uint opt_idx = tgid.y;\n"
    "    if (tg >= p.n_tg || opt_idx >= p.n_options) return;\n"
    "\n"
    "    GbmOpt opt = opts[opt_idx];\n"
    "    uint n_steps = p.n_steps;\n"
    "    const float kLog2E = 1.4426950408889634f;\n"
    "    float dt = opt.maturity / float(n_steps);\n"
    "    float drift = (opt.rate - 0.5f * opt.sigma * opt.sigma) * dt;\n"
    "    float vol = opt.sigma * precise::sqrt(dt);\n"
    "    float disc = precise::exp(-opt.rate * opt.maturity);\n"
    "    float drift_l2 = drift * kLog2E;\n"
    "    float vol_l2 = vol * kLog2E;\n"
    "    float inv_steps = 1.0f / float(n_steps);\n"
    "    float total_drift = float(n_steps) * drift;\n"
    "    uint2 key = uint2(p.k0, p.k1);\n"
    "    uint stride = p.n_tg * tgsz;\n"
    "\n"
    "    uint cnt = 0u;\n"
    "    float2 mean = float2(0.0f);\n"
    "    float2 m2 = float2(0.0f);\n"
    "\n"
    "    for (uint pr = p.pair_start + tg * tgsz + lid; pr < p.pair_end; pr += stride) {\n"
    "        ulong gp = p.offset + ulong(pr);\n"
    "        float pay;\n"
    "        if (opt.is_asian == 0u) {\n"
    "            float sum_z = 0.0f;\n"
    "            if (p.is_sobol != 0u) {\n"
    "                uint seq = uint(gp);\n"
    "                uint g0 = seq ^ (seq >> 1u);\n"
    "                for (uint s = 0u; s < n_steps; s++) {\n"
    "                    uint g = g0, x = 0u;\n"
    "                    device const uint *vd = V + s * 32u;\n"
    "                    while (g != 0u) { uint b = ctz(g); x ^= vd[b]; g &= g - 1u; }\n"
    "                    if ((p.k0 | p.k1) != 0u) {\n"
    "                        uint4 sh = philox4x32_10(uint4(s >> 2u, opt_idx + 1u, kTagSobol, 1u), key);\n"
    "                        uint c = s & 3u;\n"
    "                        x ^= (c == 0u) ? sh.x : ((c == 1u) ? sh.y : ((c == 2u) ? sh.z : sh.w));\n"
    "                    }\n"
    "                    sum_z += rand_norminv_f32(rand_u_open(x));\n"
    "                }\n"
    "            } else {\n"
    "                uint c1 = uint(gp), c2 = uint(gp >> 32);\n"
    "                uint sb = 0u;\n"
    "                for (uint s = 0u; s < n_steps; s += 4u, sb++) {\n"
    "                    uint4 raw = philox4x32_10(uint4(sb | (opt_idx << 16u), c1, c2, kTagGbm), key);\n"
    "                    float2 z01 = bm_pair_mc(raw.x, raw.y);\n"
    "                    uint rem = n_steps - s;\n"
    "                    sum_z += z01.x;\n"
    "                    if (rem > 1u) sum_z += z01.y;\n"
    "                    if (rem > 2u) {\n"
    "                        float2 z23 = bm_pair_mc(raw.z, raw.w);\n"
    "                        sum_z += z23.x;\n"
    "                        if (rem > 3u) sum_z += z23.y;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            float vz = vol * sum_z;\n"
    "            float st_p = opt.s0 * precise::exp(clamp(total_drift + vz, -80.0f, 80.0f));\n"
    "            float pay_p = (opt.is_put != 0u) ? disc * max(opt.strike - st_p, 0.0f)\n"
    "                                             : disc * max(st_p - opt.strike, 0.0f);\n"
    "            if (p.is_anti != 0u) {\n"
    "                float st_m = opt.s0 * precise::exp(clamp(total_drift - vz, -80.0f, 80.0f));\n"
    "                float pay_m = (opt.is_put != 0u) ? disc * max(opt.strike - st_m, 0.0f)\n"
    "                                                 : disc * max(st_m - opt.strike, 0.0f);\n"
    "                pay = 0.5f * (pay_p + pay_m);\n"
    "            } else {\n"
    "                pay = pay_p;\n"
    "            }\n"
    "        } else {\n"
    "            float sp = opt.s0, sm = opt.s0, sump = 0.0f, summ = 0.0f;\n"
    "            if (p.is_sobol != 0u) {\n"
    "                uint seq = uint(gp);\n"
    "                uint g0 = seq ^ (seq >> 1u);\n"
    "                for (uint s = 0u; s < n_steps; s++) {\n"
    "                    uint g = g0, x = 0u;\n"
    "                    device const uint *vd = V + s * 32u;\n"
    "                    while (g != 0u) { uint b = ctz(g); x ^= vd[b]; g &= g - 1u; }\n"
    "                    if ((p.k0 | p.k1) != 0u) {\n"
    "                        uint4 sh = philox4x32_10(uint4(s >> 2u, opt_idx + 1u, kTagSobol, 1u), key);\n"
    "                        uint c = s & 3u;\n"
    "                        x ^= (c == 0u) ? sh.x : ((c == 1u) ? sh.y : ((c == 2u) ? sh.z : sh.w));\n"
    "                    }\n"
    "                    float z = rand_norminv_f32(rand_u_open(x));\n"
    "                    float vz = clamp(vol_l2 * z, -115.0f, 115.0f);\n"
    "                    sp *= precise::exp2(drift_l2 + vz);\n"
    "                    sump += sp;\n"
    "                    if (p.is_anti != 0u) { sm *= precise::exp2(drift_l2 - vz); summ += sm; }\n"
    "                }\n"
    "            } else {\n"
    "                uint c1 = uint(gp), c2 = uint(gp >> 32);\n"
    "                uint sb = 0u;\n"
    "                for (uint s = 0u; s < n_steps; s += 4u, sb++) {\n"
    "                    uint4 raw = philox4x32_10(uint4(sb | (opt_idx << 16u), c1, c2, kTagGbm), key);\n"
    "                    float2 z01 = bm_pair_mc(raw.x, raw.y);\n"
    "                    uint rem = n_steps - s;\n"
    "                    {\n"
    "                        float vz = clamp(vol_l2 * z01.x, -115.0f, 115.0f);\n"
    "                        sp *= precise::exp2(drift_l2 + vz); sump += sp;\n"
    "                        if (p.is_anti != 0u) { sm *= precise::exp2(drift_l2 - vz); summ += sm; }\n"
    "                    }\n"
    "                    if (rem > 1u) {\n"
    "                        float vz = clamp(vol_l2 * z01.y, -115.0f, 115.0f);\n"
    "                        sp *= precise::exp2(drift_l2 + vz); sump += sp;\n"
    "                        if (p.is_anti != 0u) { sm *= precise::exp2(drift_l2 - vz); summ += sm; }\n"
    "                    }\n"
    "                    if (rem > 2u) {\n"
    "                        float2 z23 = bm_pair_mc(raw.z, raw.w);\n"
    "                        float vz = clamp(vol_l2 * z23.x, -115.0f, 115.0f);\n"
    "                        sp *= precise::exp2(drift_l2 + vz); sump += sp;\n"
    "                        if (p.is_anti != 0u) { sm *= precise::exp2(drift_l2 - vz); summ += sm; }\n"
    "                        if (rem > 3u) {\n"
    "                            float vz3 = clamp(vol_l2 * z23.y, -115.0f, 115.0f);\n"
    "                            sp *= precise::exp2(drift_l2 + vz3); sump += sp;\n"
    "                            if (p.is_anti != 0u) { sm *= precise::exp2(drift_l2 - vz3); summ += sm; }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            float avg_p = sump * inv_steps;\n"
    "            float pay_p = (opt.is_put != 0u) ? disc * max(opt.strike - avg_p, 0.0f)\n"
    "                                             : disc * max(avg_p - opt.strike, 0.0f);\n"
    "            if (p.is_anti != 0u) {\n"
    "                float avg_m = summ * inv_steps;\n"
    "                float pay_m = (opt.is_put != 0u) ? disc * max(opt.strike - avg_m, 0.0f)\n"
    "                                                 : disc * max(avg_m - opt.strike, 0.0f);\n"
    "                pay = 0.5f * (pay_p + pay_m);\n"
    "            } else {\n"
    "                pay = pay_p;\n"
    "            }\n"
    "        }\n"
    "        chan_push_ds(pay, cnt, mean, m2);\n"
    "    }\n"
    "\n"
    "    // Intra-SIMDgroup Chan reduction\n"
    "    for (ushort off = 16; off > 0; off >>= 1) {\n"
    "        uint on = simd_shuffle_down(cnt, off);\n"
    "        float2 om = simd_shuffle_down(mean, off);\n"
    "        float2 om2 = simd_shuffle_down(m2, off);\n"
    "        chan_merge_ds(cnt, mean, m2, on, om, om2);\n"
    "    }\n"
    "    threadgroup McPartial sh[32];\n"
    "    uint n_sg = (tgsz + 31u) >> 5u;\n"
    "    if (sg_idx == 0u) {\n"
    "        sh[sg_id] = McPartial{cnt, 0u, mean, m2};\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        uint rc = 0u;\n"
    "        float2 rm = float2(0.0f), rm2 = float2(0.0f);\n"
    "        for (uint s = 0u; s < n_sg; s++) {\n"
    "            McPartial mp = sh[s];\n"
    "            chan_merge_ds(rc, rm, rm2, mp.cnt, mp.mean, mp.m2);\n"
    "        }\n"
    "        partials[ulong(opt_idx) * ulong(p.n_tg) + ulong(tg)] = McPartial{rc, 0u, rm, rm2};\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void rand_mc_gbm_reduce(device const McPartial *partials [[buffer(0)]],\n"
    "                               device float *price_out [[buffer(1)]],\n"
    "                               device float *stderr_out [[buffer(2)]],\n"
    "                               constant McP &p [[buffer(3)]],\n"
    "                               uint opt_idx [[thread_position_in_grid]]) {\n"
    "    if (opt_idx >= p.n_options) return;\n"
    "    uint cnt = 0u;\n"
    "    float2 mean = float2(0.0f), m2 = float2(0.0f);\n"
    "    ulong base = ulong(opt_idx) * ulong(p.n_tg);\n"
    "    for (uint tg = 0u; tg < p.n_tg; tg++) {\n"
    "        McPartial mp = partials[base + ulong(tg)];\n"
    "        chan_merge_ds(cnt, mean, m2, mp.cnt, mp.mean, mp.m2);\n"
    "    }\n"
    "    price_out[opt_idx] = mean.x + mean.y;\n"
    "    if (p.has_stderr != 0u) {\n"
    "        if (cnt > 1u) {\n"
    "            float2 var = ds_div(m2, ds_from_u32(cnt - 1u));\n"
    "            float2 se2 = ds_div(var, ds_from_u32(cnt));\n"
    "            stderr_out[opt_idx] = precise::sqrt(max(se2.x + se2.y, 0.0f));\n"
    "        } else {\n"
    "            stderr_out[opt_idx] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Library, PSOs, and Sobol Direction Buffer
// ---------------------------------------------------------------------------

typedef struct rand_gpu_cache {
    uint64_t registry_id;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> unif_v4_u32;
    id<MTLComputePipelineState> unif_v4_f32;
    id<MTLComputePipelineState> unif_v4_f16;
    id<MTLComputePipelineState> unif_gen;
    id<MTLComputePipelineState> norm_bm_v4_f32;
    id<MTLComputePipelineState> norm_bm_v4_f16;
    id<MTLComputePipelineState> norm_bm_gen;
    id<MTLComputePipelineState> norm_trunc;
    id<MTLComputePipelineState> sobol;
    id<MTLComputePipelineState> cat_1pass;
    id<MTLComputePipelineState> cat_split_part;
    id<MTLComputePipelineState> cat_split_reduce;
    id<MTLComputePipelineState> mc_stage1;
    id<MTLComputePipelineState> mc_reduce;
    id<MTLBuffer> sobol_v_buf;
    struct rand_gpu_cache *next;
} rand_gpu_cache;

static pthread_mutex_t g_rand_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static rand_gpu_cache *g_rand_cache_head = NULL;

static id<MTLComputePipelineState> make_rand_pso(id<MTLDevice> dev,
                                                 id<MTLLibrary> lib,
                                                 NSString *name, char *msg,
                                                 size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "missing Metal rand kernel function");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to build Metal rand pipeline");
    }
    return pso;
}

static void clear_rand_cache(rand_gpu_cache *c)
{
    c->lib = nil;
    c->unif_v4_u32 = nil;
    c->unif_v4_f32 = nil;
    c->unif_v4_f16 = nil;
    c->unif_gen = nil;
    c->norm_bm_v4_f32 = nil;
    c->norm_bm_v4_f16 = nil;
    c->norm_bm_gen = nil;
    c->norm_trunc = nil;
    c->sobol = nil;
    c->cat_1pass = nil;
    c->cat_split_part = nil;
    c->cat_split_reduce = nil;
    c->mc_stage1 = nil;
    c->mc_reduce = nil;
    c->sobol_v_buf = nil;
}

static rand_gpu_cache *get_rand_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msg_sz)
{
    const uint64_t reg_id = dev.registryID;
    pthread_mutex_lock(&g_rand_cache_lock);
    for (rand_gpu_cache *c = g_rand_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == reg_id) {
            pthread_mutex_unlock(&g_rand_cache_lock);
            return c;
        }
    }

    rand_gpu_cache *node = calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory caching Metal rand pipelines");
        pthread_mutex_unlock(&g_rand_cache_lock);
        return NULL;
    }
    node->registry_id = reg_id;

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;

    NSMutableString *src = [NSMutableString stringWithUTF8String:rand_msl_part1];
    [src appendString:[NSString stringWithUTF8String:rand_msl_part2]];
    [src appendString:[NSString stringWithUTF8String:rand_msl_part3]];
    [src appendString:[NSString stringWithUTF8String:rand_msl_part4]];

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "Metal rand library compilation failed");
        clear_rand_cache(node);
        free(node);
        pthread_mutex_unlock(&g_rand_cache_lock);
        return NULL;
    }
    node->lib = lib;

    node->unif_v4_u32 =
        make_rand_pso(dev, lib, @"rand_uniform_vec4_u32", msg, msg_sz);
    node->unif_v4_f32 =
        make_rand_pso(dev, lib, @"rand_uniform_vec4_f32", msg, msg_sz);
    node->unif_v4_f16 =
        make_rand_pso(dev, lib, @"rand_uniform_vec4_f16", msg, msg_sz);
    node->unif_gen =
        make_rand_pso(dev, lib, @"rand_uniform_general", msg, msg_sz);
    node->norm_bm_v4_f32 =
        make_rand_pso(dev, lib, @"rand_normal_bm_vec4_f32", msg, msg_sz);
    node->norm_bm_v4_f16 =
        make_rand_pso(dev, lib, @"rand_normal_bm_vec4_f16", msg, msg_sz);
    node->norm_bm_gen =
        make_rand_pso(dev, lib, @"rand_normal_bm_general", msg, msg_sz);
    node->norm_trunc =
        make_rand_pso(dev, lib, @"rand_normal_trunc", msg, msg_sz);
    node->sobol = make_rand_pso(dev, lib, @"rand_sobol", msg, msg_sz);
    node->cat_1pass = make_rand_pso(dev, lib, @"rand_cat_1pass", msg, msg_sz);
    node->cat_split_part =
        make_rand_pso(dev, lib, @"rand_cat_split_part", msg, msg_sz);
    node->cat_split_reduce =
        make_rand_pso(dev, lib, @"rand_cat_split_reduce", msg, msg_sz);
    node->mc_stage1 =
        make_rand_pso(dev, lib, @"rand_mc_gbm_stage1", msg, msg_sz);
    node->mc_reduce =
        make_rand_pso(dev, lib, @"rand_mc_gbm_reduce", msg, msg_sz);

    const size_t sobol_bytes =
        (size_t)BM_RAND_SOBOL_MAX_DIM * 32u * sizeof(uint32_t);
    node->sobol_v_buf =
        [dev newBufferWithLength:sobol_bytes
                         options:MTLResourceStorageModeShared];
    if (node->sobol_v_buf != nil) {
        memcpy(node->sobol_v_buf.contents, bm_rand_sobol_table(), sobol_bytes);
    }

    int ok = (node->unif_v4_u32 != nil && node->unif_v4_f32 != nil &&
              node->unif_v4_f16 != nil && node->unif_gen != nil &&
              node->norm_bm_v4_f32 != nil && node->norm_bm_v4_f16 != nil &&
              node->norm_bm_gen != nil && node->norm_trunc != nil &&
              node->sobol != nil && node->cat_1pass != nil &&
              node->cat_split_part != nil && node->cat_split_reduce != nil &&
              node->mc_stage1 != nil && node->mc_reduce != nil &&
              node->sobol_v_buf != nil);

    if (!ok) {
        clear_rand_cache(node);
        free(node);
        pthread_mutex_unlock(&g_rand_cache_lock);
        return NULL;
    }

    node->next = g_rand_cache_head;
    g_rand_cache_head = node;
    pthread_mutex_unlock(&g_rand_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Callback-Free, TSan-Clean)
// ---------------------------------------------------------------------------

@interface BmRandScratch : NSObject {
  @public
    id<MTLBuffer> _priv[2];
    id<MTLBuffer> _shared;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmRandScratch
- (void)dealloc
{
    _priv[0] = nil;
    _priv[1] = nil;
    _shared = nil;
}
@end

static int ensure_priv_buf(BmRandScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_shared_buf(BmRandScratch *sc, id<MTLDevice> dev, size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_shared == nil || sc->_shared.length < need) {
        sc->_shared =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_shared != nil;
}

@interface BmRandScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmRandScratch *> *_slots;
}
- (BmRandScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmRandScratch *)sc;
@end

@implementation BmRandScratchPool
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

- (BmRandScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmRandScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmRandScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmRandScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmRandScratch *)sc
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

enum {
    RAND_OP_UNIFORM = 0,
    RAND_OP_NORMAL = 1,
    RAND_OP_SOBOL = 2,
    RAND_OP_CATEGORICAL = 3,
    RAND_OP_MC_GBM = 4,
    RAND_OP_COUNT = 5
};

typedef struct rand_hetero_state {
    double gpu_frac;
    uint64_t shape_key;
    uint32_t calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} rand_hetero_state;

struct bm_gpu_rand {
    bm_rand_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    id<MTLBuffer> dummy_buf;
    rand_gpu_cache *cache;

    BmRandScratch *sync_scratch;
    BmRandScratchPool *encode_pool;

    float user_split_frac; // <= 0 means adaptive
    rand_hetero_state hetero[RAND_OP_COUNT];
    uint32_t hetero_cpu_threads;

    pthread_mutex_t lock;
};

static pthread_mutex_t g_rand_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static rand_gpu_cache *lazy_cache_build(bm_gpu_rand *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    rand_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_rand_build_lock);
    if (c->cache == NULL) {
        rand_gpu_cache *built = get_rand_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    rand_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_rand_build_lock);
    return out;
}

static rand_gpu_cache *lazy_cache_get(const bm_gpu_rand *ctx_in)
{
    return lazy_cache_build((bm_gpu_rand *)ctx_in, NULL, 0u);
}

static uint32_t detect_hetero_cpu_threads(void)
{
    uint32_t c = 0u;
    size_t sz = sizeof c;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &c, &sz, NULL, 0) != 0 ||
        c == 0u) {
        c = 4u;
    }
    if (c >= 10u) {
        return 8u;
    }
    return c > 2u ? c - 2u : 1u;
}

static bm_status wait_event_spin(bm_gpu_rand *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + RAND_GPU_SPIN_TIMEOUT_NS;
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
    if (*slot <= 0.0 || cur > (*slot) * RAND_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = RAND_HETERO_RATE_WEIGHT * cur +
                (1.0 - RAND_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > RAND_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    const double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / RAND_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = RAND_HETERO_RATE_WEIGHT * cur +
                (1.0 - RAND_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static double hetero_pick_frac_locked(bm_gpu_rand *eng, int op, uint64_t key,
                                      double default_frac)
{
    rand_hetero_state *hs = &eng->hetero[op];
    if (hs->shape_key != key) {
        hs->shape_key = key;
        hs->calls = 0u;
        hs->gpu_rate = 0.0;
        hs->cpu_rate = 0.0;
        hs->gpu_launch_ns = 0.0;
        hs->gpu_frac = default_frac;
    }
    if (eng->user_split_frac > 0.0f) {
        return (double)eng->user_split_frac;
    }
    return hs->gpu_frac;
}

static void hetero_record_locked(bm_gpu_rand *eng, int op, double total_work,
                                 double gpu_work, double cpu_work,
                                 id<MTLCommandBuffer> cb, uint64_t t_submit_ns,
                                 uint64_t cpu_dur_ns)
{
    rand_hetero_state *hs = &eng->hetero[op];
    hs->calls++;
    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
    const uint64_t gpu_start_ns = host_sec_ns(gs);
    const uint64_t gpu_end_ns = host_sec_ns(ge);
    const uint64_t gpu_dur_ns =
        (gpu_end_ns > gpu_start_ns && gs > 0.0) ? (gpu_end_ns - gpu_start_ns)
                                                : 0ull;
    if (gpu_dur_ns > 0ull) {
        update_rate(&hs->gpu_rate, gpu_work, gpu_dur_ns);
        if (gpu_start_ns > t_submit_ns) {
            update_latency(&hs->gpu_launch_ns, gpu_start_ns - t_submit_ns);
        }
    }
    if (cpu_dur_ns > 0ull) {
        update_rate(&hs->cpu_rate, cpu_work, cpu_dur_ns);
    }
    if (eng->user_split_frac > 0.0f || hs->gpu_rate <= 0.0 ||
        hs->cpu_rate <= 0.0) {
        return;
    }
    const double oh = hs->gpu_launch_ns;
    const double t_cpu_all = total_work / hs->cpu_rate;
    const double t_gpu_all = total_work / hs->gpu_rate;
    double f = (t_cpu_all - oh) / (t_gpu_all + t_cpu_all);
    if (f < RAND_HETERO_MIN_FRAC) {
        f = RAND_HETERO_MIN_FRAC;
    }
    if (f > RAND_HETERO_MAX_FRAC) {
        f = RAND_HETERO_MAX_FRAC;
    }
    if (fabs(f - hs->gpu_frac) >= RAND_HETERO_HYSTERESIS) {
        hs->gpu_frac = f;
    }
}

static bm_status commit_and_wait_locked(bm_gpu_rand *eng,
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
// Internal Zero-Wait Metal Encoders
// ---------------------------------------------------------------------------

static bm_status encode_uniform_range(const bm_gpu_rand *eng,
                                      id<MTLCommandBuffer> cb,
                                      const bm_rand_uniform_desc *desc,
                                      uint64_t start, uint64_t count,
                                      id<MTLBuffer> ob, size_t o_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const rand_gpu_cache *ca = lazy_cache_get(eng);
    const size_t eb = rand_dtype_bytes(desc->dtype);
    const size_t byte_off = o_off + (size_t)start * eb;

    gpu_uniform_p pr;
    memset(&pr, 0, sizeof pr);
    pr.count = count;
    pr.off_base = desc->offset + start;
    pr.k0 = (uint32_t)desc->seed;
    pr.k1 = (uint32_t)(desc->seed >> 32);
    pr.dtype = (uint32_t)desc->dtype;
    pr.flags = desc->flags;
    if (desc->dtype != BM_RAND_U32) {
        pr.is_std_01 = (desc->low == 0.0 && desc->high == 1.0) ? 1u : 0u;
        bm_rand_uniform_bounds_f32(desc->low, desc->high, desc->flags, &pr.lo_f,
                                   &pr.span_f, &pr.lo_cl_f, &pr.hi_cl_f);
        if (desc->dtype == BM_RAND_F16) {
            uint16_t lo_h = 0u, hi_h = 0u;
            bm_rand_uniform_bounds_f16(desc->low, desc->high, desc->flags,
                                       &lo_h, &hi_h);
            pr.lo_cl_h = lo_h;
            pr.hi_cl_h = hi_h;
        }
    }

    const size_t vec_align = (desc->dtype == BM_RAND_F16) ? 8u : 16u;
    const int fast_vec = ((pr.off_base & 3ull) == 0ull) &&
                         ((byte_off % vec_align) == 0u);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    if (fast_vec) {
        id<MTLComputePipelineState> pso =
            (desc->dtype == BM_RAND_U32)
                ? ca->unif_v4_u32
                : ((desc->dtype == BM_RAND_F32) ? ca->unif_v4_f32
                                                : ca->unif_v4_f16);
        const uint64_t n_thr = (count + 3ull) >> 2;
        const uint32_t tg = clamp_tg(pso, n_thr < 512ull ? (uint32_t)n_thr : 512u);
        [enc setComputePipelineState:pso];
        [enc setBuffer:ob offset:byte_off atIndex:0];
        [enc setBytes:&pr length:sizeof pr atIndex:1];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n_thr, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else {
        const uint32_t tg =
            clamp_tg(ca->unif_gen, count < 256ull ? (uint32_t)count : 256u);
        [enc setComputePipelineState:ca->unif_gen];
        [enc setBuffer:ob offset:byte_off atIndex:0];
        [enc setBytes:&pr length:sizeof pr atIndex:1];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_normal_range(const bm_gpu_rand *eng,
                                     id<MTLCommandBuffer> cb,
                                     const bm_rand_normal_desc *desc,
                                     uint64_t start, uint64_t count,
                                     id<MTLBuffer> ob, size_t o_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const rand_gpu_cache *ca = lazy_cache_get(eng);
    const size_t eb = rand_dtype_bytes(desc->dtype);
    const size_t byte_off = o_off + (size_t)start * eb;

    gpu_normal_p pr;
    memset(&pr, 0, sizeof pr);
    pr.count = count;
    pr.off_base = desc->offset + start;
    pr.k0 = (uint32_t)desc->seed;
    pr.k1 = (uint32_t)(desc->seed >> 32);
    pr.dtype = (uint32_t)desc->dtype;
    pr.mean_f = (float)desc->mean;
    pr.std_f = (float)desc->stddev;
    pr.std_01 = (pr.mean_f == 0.0f && pr.std_f == 1.0f) ? 1u : 0u;
    const int is_trunc = (desc->flags & BM_RAND_NORMAL_TRUNCATED) != 0u;
    if (is_trunc) {
        bm_rand_trunc_params(desc->mean, desc->stddev, desc->trunc_lo,
                             desc->trunc_hi, &pr.pa_f, &pr.pspan_f, &pr.tsgn_f,
                             &pr.tlo_f, &pr.thi_f);
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    if (is_trunc) {
        const uint32_t tg =
            clamp_tg(ca->norm_trunc, count < 256ull ? (uint32_t)count : 256u);
        [enc setComputePipelineState:ca->norm_trunc];
        [enc setBuffer:ob offset:byte_off atIndex:0];
        [enc setBytes:&pr length:sizeof pr atIndex:1];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else {
        const size_t vec_align = (desc->dtype == BM_RAND_F16) ? 8u : 16u;
        const int fast_vec = ((pr.off_base & 3ull) == 0ull) &&
                             ((byte_off % vec_align) == 0u);
        if (fast_vec) {
            id<MTLComputePipelineState> pso =
                (desc->dtype == BM_RAND_F32) ? ca->norm_bm_v4_f32
                                             : ca->norm_bm_v4_f16;
            const uint64_t n_thr = (count + 3ull) >> 2;
            const uint32_t tg =
                clamp_tg(pso, n_thr < 256ull ? (uint32_t)n_thr : 256u);
            [enc setComputePipelineState:pso];
            [enc setBuffer:ob offset:byte_off atIndex:0];
            [enc setBytes:&pr length:sizeof pr atIndex:1];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_thr, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        } else {
            const uint32_t tg = clamp_tg(
                ca->norm_bm_gen, count < 256ull ? (uint32_t)count : 256u);
            [enc setComputePipelineState:ca->norm_bm_gen];
            [enc setBuffer:ob offset:byte_off atIndex:0];
            [enc setBytes:&pr length:sizeof pr atIndex:1];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sobol_range(const bm_gpu_rand *eng,
                                    id<MTLCommandBuffer> cb,
                                    const bm_rand_sobol_desc *desc,
                                    uint64_t pt_start, uint64_t pt_count,
                                    id<MTLBuffer> ob, size_t o_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const rand_gpu_cache *ca = lazy_cache_get(eng);
    const size_t eb = rand_dtype_bytes(desc->dtype);
    const size_t byte_off = o_off + (size_t)pt_start * (size_t)desc->dim * eb;
    const uint64_t total = pt_count * (uint64_t)desc->dim;

    gpu_sobol_p pr = {
        .pt_count = pt_count,
        .pt_off = (uint32_t)(desc->offset + pt_start),
        .dim = desc->dim,
        .dtype = (uint32_t)desc->dtype,
        .flags = desc->flags,
        .k0 = (uint32_t)desc->seed,
        .k1 = (uint32_t)(desc->seed >> 32),
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    const uint32_t tg =
        clamp_tg(ca->sobol, total < 256ull ? (uint32_t)total : 256u);
    [enc setComputePipelineState:ca->sobol];
    [enc setBuffer:ca->sobol_v_buf offset:0 atIndex:0];
    [enc setBuffer:ob offset:byte_off atIndex:1];
    [enc setBytes:&pr length:sizeof pr atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)total, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_cat_range(const bm_gpu_rand *eng,
                                  id<MTLCommandBuffer> cb, BmRandScratch *sc,
                                  const bm_rand_categorical_desc *desc,
                                  uint32_t b_start, uint32_t b_count,
                                  id<MTLBuffer> lb, size_t l_off,
                                  id<MTLBuffer> ob, size_t o_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const rand_gpu_cache *ca = lazy_cache_get(eng);
    const uint32_t total_bk = b_count * desc->num_samples;
    uint32_t splits = 1u;
    if (desc->vocab >= 65536u && total_bk < 1024u) {
        splits = (1024u + total_bk - 1u) / total_bk;
        const uint32_t max_sp = desc->vocab / 16384u;
        if (splits > max_sp) {
            splits = max_sp;
        }
        if (splits > 8u) {
            splits = 8u;
        }
        if (splits < 2u) {
            splits = 1u;
        }
    } else if (total_bk < 32u && desc->vocab >= 16384u) {
        splits = (80u + total_bk - 1u) / total_bk;
        const uint32_t max_sp = desc->vocab / 4096u;
        if (splits > max_sp) {
            splits = max_sp;
        }
        if (splits > 16u) {
            splits = 16u;
        }
        if (splits < 2u) {
            splits = 1u;
        }
    }

    gpu_cat_p pr = {
        .offset = desc->offset,
        .batch = desc->batch,
        .vocab = desc->vocab,
        .num_samples = desc->num_samples,
        .b_start = b_start,
        .b_count = b_count,
        .is_f16 = (desc->logit_dtype == BM_RAND_F16) ? 1u : 0u,
        .k0 = (uint32_t)desc->seed,
        .k1 = (uint32_t)(desc->seed >> 32),
        .splits = splits,
        .is_temp_one = (desc->temperature == 1.0f) ? 1u : 0u,
        .inv_temp = (float)(1.0 / (double)desc->temperature),
        .aligned_f4 = ((l_off & 15u) == 0u) ? 1u : 0u,
    };

    if (splits == 1u) {
        const uint32_t want_tg = (desc->vocab >= 16384u) ? 512u : 256u;
        const uint32_t tg = clamp_tg(ca->cat_1pass, want_tg);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:ca->cat_1pass];
        [enc setBuffer:lb offset:l_off atIndex:0];
        [enc setBuffer:ob offset:o_off atIndex:1];
        [enc setBytes:&pr length:sizeof pr atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(total_bk, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        return BM_OK;
    }

    const size_t part_bytes = (size_t)total_bk * (size_t)splits * 8u;
    if (!ensure_priv_buf(sc, eng->dev, 0, part_bytes)) {
        return BM_ERR_MEMORY;
    }
    const uint32_t tg1 = clamp_tg(ca->cat_split_part, 256u);
    const uint32_t tg2 =
        clamp_tg(ca->cat_split_reduce, total_bk < 64u ? total_bk : 64u);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:ca->cat_split_part];
    [enc setBuffer:lb offset:l_off atIndex:0];
    [enc setBuffer:sc->_priv[0] offset:0 atIndex:1];
    [enc setBytes:&pr length:sizeof pr atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(splits, total_bk, 1)
        threadsPerThreadgroup:MTLSizeMake(tg1, 1, 1)];

    [enc setComputePipelineState:ca->cat_split_reduce];
    [enc setBuffer:sc->_priv[0] offset:0 atIndex:0];
    [enc setBuffer:ob offset:o_off atIndex:1];
    [enc setBytes:&pr length:sizeof pr atIndex:2];
    [enc dispatchThreads:MTLSizeMake(total_bk, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg2, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static uint32_t pick_mc_ntg(uint32_t n_options, uint32_t pair_count,
                            uint32_t tg)
{
    uint32_t want = (pair_count + tg - 1u) / tg;
    if (want < 1u) {
        want = 1u;
    }
    uint32_t cap = (n_options <= 16u) ? 256u : ((n_options <= 64u) ? 128u : 32u);
    if (want > cap) {
        want = cap;
    }
    return want;
}

static bm_status encode_mc_range(const bm_gpu_rand *eng,
                                 id<MTLCommandBuffer> cb, BmRandScratch *sc,
                                 const bm_rand_mc_gbm_desc *desc,
                                 uint32_t pair_start, uint32_t pair_end,
                                 id<MTLBuffer> opt_b, size_t opt_off,
                                 id<MTLBuffer> pr_b, size_t pr_off,
                                 id<MTLBuffer> se_b, size_t se_off,
                                 int run_reduce, uint32_t *n_tg_out)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const rand_gpu_cache *ca = lazy_cache_get(eng);
    const uint32_t tg = clamp_tg(ca->mc_stage1, 256u);
    const uint32_t pair_count = pair_end - pair_start;
    const uint32_t n_tg = pick_mc_ntg(desc->n_options, pair_count, tg);
    if (n_tg_out != NULL) {
        *n_tg_out = n_tg;
    }

    const size_t part_bytes =
        (size_t)desc->n_options * (size_t)n_tg * sizeof(gpu_mc_partial);
    id<MTLBuffer> part_buf = nil;
    if (run_reduce) {
        if (!ensure_priv_buf(sc, eng->dev, 0, part_bytes)) {
            return BM_ERR_MEMORY;
        }
        part_buf = sc->_priv[0];
    } else {
        if (!ensure_shared_buf(sc, eng->dev, part_bytes)) {
            return BM_ERR_MEMORY;
        }
        part_buf = sc->_shared;
    }

    gpu_mc_p pr = {
        .offset = desc->offset,
        .n_options = desc->n_options,
        .n_steps = desc->n_steps,
        .pair_start = pair_start,
        .pair_end = pair_end,
        .n_tg = n_tg,
        .is_anti = (desc->flags & BM_RAND_MC_ANTITHETIC) != 0u ? 1u : 0u,
        .is_sobol = (desc->flags & BM_RAND_MC_SOBOL) != 0u ? 1u : 0u,
        .has_stderr = (se_b != nil) ? 1u : 0u,
        .k0 = (uint32_t)desc->seed,
        .k1 = (uint32_t)(desc->seed >> 32),
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:ca->mc_stage1];
    [enc setBuffer:opt_b offset:opt_off atIndex:0];
    [enc setBuffer:ca->sobol_v_buf offset:0 atIndex:1];
    [enc setBuffer:part_buf offset:0 atIndex:2];
    [enc setBytes:&pr length:sizeof pr atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, desc->n_options, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    if (run_reduce) {
        const uint32_t tg2 =
            clamp_tg(ca->mc_reduce, desc->n_options < 64u ? desc->n_options : 64u);
        [enc setComputePipelineState:ca->mc_reduce];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:pr_b offset:pr_off atIndex:1];
        [enc setBuffer:(se_b != nil ? se_b : eng->dummy_buf)
                offset:(se_b != nil ? se_off : 0u)
               atIndex:2];
        [enc setBytes:&pr length:sizeof pr atIndex:3];
        [enc dispatchThreads:MTLSizeMake(desc->n_options, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg2, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public API: Lifecycle & Split Configuration
// ---------------------------------------------------------------------------

bm_status bm_gpu_rand_create(void *device, void *queue, bm_rand_mode mode,
                             bm_gpu_rand **out, char *message,
                             size_t message_size)
{
    if (out == NULL || mode < BM_RAND_AUTO || mode > BM_RAND_HETERO) {
        set_msg(message, message_size, "invalid argument to bm_gpu_rand_create");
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


        bm_gpu_rand *eng = calloc(1u, sizeof *eng);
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
        eng->sync_scratch = [[BmRandScratch alloc] init];
        eng->encode_pool = [[BmRandScratchPool alloc] init];
        eng->hetero_cpu_threads = detect_hetero_cpu_threads();

        if (eng->event == nil || eng->dummy_buf == nil ||
            eng->sync_scratch == nil || eng->encode_pool == nil) {
            bm_gpu_rand_free(eng);
            set_msg(message, message_size,
                    "failed to initialize Metal rand engine");
            return BM_ERR_METAL;
        }

    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_RAND_CPU && mode != BM_RAND_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_rand_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_rand_free(bm_gpu_rand *eng)
{
    if (eng == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&eng->lock);
        eng->sync_scratch = nil;
        eng->encode_pool = nil;
        eng->dummy_buf = nil;
        eng->event = nil;
        eng->queue = nil;
        eng->dev = nil;
        free(eng);
    }
}

bm_status bm_gpu_rand_set_split(bm_gpu_rand *eng, float gpu_frac)
{
    if (eng == NULL || isnan(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->user_split_frac = gpu_frac > 0.0f ? gpu_frac : 0.0f;
    if (gpu_frac > 0.0f) {
        for (int i = 0; i < RAND_OP_COUNT; i++) {
            eng->hetero[i].gpu_frac = (double)gpu_frac;
        }
    }
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public API: Composable Zero-Wait Single-CB Encoders
// ---------------------------------------------------------------------------

bm_status bm_gpu_rand_uniform_encode(bm_gpu_rand *eng, void *cb_ptr,
                                     const bm_rand_uniform_desc *desc,
                                     void *out_buf, size_t out_off)
{
    if (eng == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_rand_uniform_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (desc->dtype == BM_RAND_F64) {
        return BM_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t eb = rand_dtype_bytes(desc->dtype);
        if (cb.device != eng->dev || ob == nil || ob.device != eng->dev ||
            !check_buf_range(ob, out_off, (size_t)desc->count * eb, eb)) {
            return BM_ERR_ARG;
        }
        return encode_uniform_range(eng, cb, desc, 0ull, desc->count, ob,
                                    out_off);
    }
}

bm_status bm_gpu_rand_normal_encode(bm_gpu_rand *eng, void *cb_ptr,
                                    const bm_rand_normal_desc *desc,
                                    void *out_buf, size_t out_off)
{
    if (eng == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_rand_normal_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (desc->dtype == BM_RAND_F64) {
        return BM_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t eb = rand_dtype_bytes(desc->dtype);
        if (cb.device != eng->dev || ob == nil || ob.device != eng->dev ||
            !check_buf_range(ob, out_off, (size_t)desc->count * eb, eb)) {
            return BM_ERR_ARG;
        }
        return encode_normal_range(eng, cb, desc, 0ull, desc->count, ob,
                                   out_off);
    }
}

bm_status bm_gpu_rand_sobol_encode(bm_gpu_rand *eng, void *cb_ptr,
                                   const bm_rand_sobol_desc *desc,
                                   void *out_buf, size_t out_off)
{
    if (eng == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_rand_sobol_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (desc->dtype == BM_RAND_F64) {
        return BM_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t eb = rand_dtype_bytes(desc->dtype);
        const size_t bytes =
            (size_t)desc->n_points * (size_t)desc->dim * eb;
        if (cb.device != eng->dev || ob == nil || ob.device != eng->dev ||
            !check_buf_range(ob, out_off, bytes, eb)) {
            return BM_ERR_ARG;
        }
        return encode_sobol_range(eng, cb, desc, 0ull, desc->n_points, ob,
                                  out_off);
    }
}

bm_status bm_gpu_rand_categorical_encode(bm_gpu_rand *eng, void *cb_ptr,
                                         const bm_rand_categorical_desc *desc,
                                         void *logits_buf, size_t logits_off,
                                         void *out_buf, size_t out_off)
{
    if (eng == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_rand_categorical_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)logits_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t leb = rand_dtype_bytes(desc->logit_dtype);
        const size_t l_bytes =
            (size_t)desc->batch * (size_t)desc->vocab * leb;
        const size_t o_bytes =
            (size_t)desc->batch * (size_t)desc->num_samples * sizeof(uint32_t);
        if (cb.device != eng->dev || lb == nil || ob == nil ||
            lb.device != eng->dev || ob.device != eng->dev ||
            !check_buf_range(lb, logits_off, l_bytes, leb) ||
            !check_buf_range(ob, out_off, o_bytes, sizeof(uint32_t)) ||
            bufs_overlap(lb, logits_off, l_bytes, ob, out_off, o_bytes)) {
            return BM_ERR_ARG;
        }
        BmRandScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_cat_range(eng, cb, sc, desc, 0u, desc->batch, lb,
                              logits_off, ob, out_off);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_rand_mc_gbm_encode(bm_gpu_rand *eng, void *cb_ptr,
                                    const bm_rand_mc_gbm_desc *desc,
                                    void *options_buf, size_t options_off,
                                    void *price_buf, size_t price_off,
                                    void *stderr_buf, size_t stderr_off)
{
    if (eng == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_rand_mc_gbm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> opt_b = (__bridge id<MTLBuffer>)options_buf;
        id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)price_buf;
        id<MTLBuffer> se_b = (__bridge id<MTLBuffer>)stderr_buf;
        const size_t opt_bytes =
            (size_t)desc->n_options * sizeof(bm_rand_gbm_option);
        const size_t out_bytes = (size_t)desc->n_options * sizeof(float);
        if (cb.device != eng->dev || opt_b == nil || pr_b == nil ||
            opt_b.device != eng->dev || pr_b.device != eng->dev ||
            (se_b != nil && se_b.device != eng->dev) ||
            !check_buf_range(opt_b, options_off, opt_bytes, 4u) ||
            !check_buf_range(pr_b, price_off, out_bytes, 4u) ||
            (se_b != nil && !check_buf_range(se_b, stderr_off, out_bytes, 4u)) ||
            bufs_overlap(pr_b, price_off, out_bytes, opt_b, options_off,
                         opt_bytes) ||
            (se_b != nil &&
             (bufs_overlap(se_b, stderr_off, out_bytes, opt_b, options_off,
                           opt_bytes) ||
              bufs_overlap(se_b, stderr_off, out_bytes, pr_b, price_off,
                           out_bytes)))) {
            return BM_ERR_ARG;
        }
        if (!is_buf_private(opt_b)) {
            const bm_rand_gbm_option *opts =
                (const bm_rand_gbm_option *)((const uint8_t *)opt_b.contents +
                                             options_off);
            for (uint32_t o = 0u; o < desc->n_options; o++) {
                st = bm_rand_gbm_option_check(&opts[o]);
                if (st != BM_OK) {
                    return st;
                }
            }
        }
        BmRandScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        const uint32_t total_pairs = (desc->flags & BM_RAND_MC_ANTITHETIC) != 0u
                                         ? (desc->n_paths >> 1)
                                         : desc->n_paths;
        st = encode_mc_range(eng, cb, sc, desc, 0u, total_pairs, opt_b,
                             options_off, pr_b, price_off, se_b, stderr_off, 1,
                             NULL);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public API: Synchronous & Whole-Machine (GPU + 10-Core NEON CPU) Execution
// ---------------------------------------------------------------------------

// Minimum row/element step so GPU [0, split) and CPU [split, total) land on
// disjoint 128-byte Apple Silicon cache lines in MTLStorageModeShared.
static inline uint64_t cacheline_step_u64(uint64_t row_bytes)
{
    uint64_t r = row_bytes & 127ull;
    if (r == 0ull) {
        return 1ull;
    }
    uint64_t a = r, b = 128ull;
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return 128ull / a;
}

bm_status bm_gpu_rand_uniform(bm_gpu_rand *eng,
                              const bm_rand_uniform_desc *desc, void *out_buf,
                              double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_rand_uniform_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t eb = rand_dtype_bytes(desc->dtype);
        if (ob == nil || ob.device != eng->dev ||
            !check_buf_range(ob, 0u, (size_t)desc->count * eb, eb)) {
            return BM_ERR_ARG;
        }
        const int priv = is_buf_private(ob);
        if (priv && (eng->mode == BM_RAND_CPU || eng->mode == BM_RAND_HETERO)) {
            return BM_ERR_ARG;
        }
        if (desc->dtype == BM_RAND_F64) {
            if (eng->mode == BM_RAND_GPU || eng->mode == BM_RAND_HETERO ||
                priv) {
                return BM_ERR_UNSUPPORTED;
            }
            return bm_cpu_rand_uniform(desc, ob.contents, 0u);
        }

        bm_rand_mode run = eng->mode;
        if (run == BM_RAND_AUTO) {
            if (priv) {
                run = BM_RAND_GPU;
            } else if (desc->count < 262144ull) {
                run = BM_RAND_CPU;
            } else {
                run = BM_RAND_GPU;
            }
        }
        if (run == BM_RAND_CPU) {
            return bm_cpu_rand_uniform(desc, ob.contents, 0u);
        }

        const uint64_t align_el = (uint64_t)(128u / eb);
        if (run == BM_RAND_HETERO && desc->count < 2ull * align_el) {
            run = BM_RAND_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (run == BM_RAND_GPU) {
            st = encode_uniform_range(eng, cb, desc, 0ull, desc->count, ob, 0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = hash_u64((uint64_t)desc->dtype, desc->count);
        key = hash_u64(key, desc->flags);
        const double frac =
            hetero_pick_frac_locked(eng, RAND_OP_UNIFORM, key, 0.85);
        uint64_t gpu_n = (uint64_t)llround((double)desc->count * frac);
        gpu_n = (gpu_n / align_el) * align_el;
        if (gpu_n < align_el) {
            gpu_n = align_el;
        }
        const uint64_t max_gpu =
            ((desc->count - align_el) / align_el) * align_el;
        if (gpu_n > max_gpu) {
            gpu_n = max_gpu;
        }

        st = encode_uniform_range(eng, cb, desc, 0ull, gpu_n, ob, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const int cal_wait = (gpu_ns_out != NULL) ||
                             (eng->user_split_frac <= 0.0f &&
                              eng->hetero[RAND_OP_UNIFORM].calls < 4u);
        const uint64_t sig = ++eng->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:eng->event value:sig];
        }
        const uint64_t t_submit = host_uptime_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st =
            bm_cpu_rand_uniform_slice(desc, ob.contents, gpu_n,
                                      desc->count - gpu_n,
                                      eng->hetero_cpu_threads);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        bm_status gpu_st = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else if (gpu_ns_out != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(eng, RAND_OP_UNIFORM, (double)desc->count,
                                 (double)gpu_n, (double)(desc->count - gpu_n),
                                 cb, t_submit, cpu_dur);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_rand_normal(bm_gpu_rand *eng, const bm_rand_normal_desc *desc,
                             void *out_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_rand_normal_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t eb = rand_dtype_bytes(desc->dtype);
        if (ob == nil || ob.device != eng->dev ||
            !check_buf_range(ob, 0u, (size_t)desc->count * eb, eb)) {
            return BM_ERR_ARG;
        }
        const int priv = is_buf_private(ob);
        if (priv && (eng->mode == BM_RAND_CPU || eng->mode == BM_RAND_HETERO)) {
            return BM_ERR_ARG;
        }
        if (desc->dtype == BM_RAND_F64) {
            if (eng->mode == BM_RAND_GPU || eng->mode == BM_RAND_HETERO ||
                priv) {
                return BM_ERR_UNSUPPORTED;
            }
            return bm_cpu_rand_normal(desc, ob.contents, 0u);
        }

        bm_rand_mode run = eng->mode;
        if (run == BM_RAND_AUTO) {
            if (priv) {
                run = BM_RAND_GPU;
            } else if (desc->count < 262144ull) {
                run = BM_RAND_CPU;
            } else if (desc->count >= 16777216ull) {
                run = BM_RAND_HETERO;
            } else {
                run = BM_RAND_GPU;
            }
        }
        if (run == BM_RAND_CPU) {
            return bm_cpu_rand_normal(desc, ob.contents, 0u);
        }

        const uint64_t align_el = (uint64_t)(128u / eb);
        if (run == BM_RAND_HETERO && desc->count < 2ull * align_el) {
            run = BM_RAND_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (run == BM_RAND_GPU) {
            st = encode_normal_range(eng, cb, desc, 0ull, desc->count, ob, 0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = hash_u64((uint64_t)desc->dtype, desc->count);
        key = hash_u64(key, desc->flags);
        const double frac =
            hetero_pick_frac_locked(eng, RAND_OP_NORMAL, key, 0.86);
        uint64_t gpu_n = (uint64_t)llround((double)desc->count * frac);
        gpu_n = (gpu_n / align_el) * align_el;
        if (gpu_n < align_el) {
            gpu_n = align_el;
        }
        const uint64_t max_gpu =
            ((desc->count - align_el) / align_el) * align_el;
        if (gpu_n > max_gpu) {
            gpu_n = max_gpu;
        }

        st = encode_normal_range(eng, cb, desc, 0ull, gpu_n, ob, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const int cal_wait = (gpu_ns_out != NULL) ||
                             (eng->user_split_frac <= 0.0f &&
                              eng->hetero[RAND_OP_NORMAL].calls < 4u);
        const uint64_t sig = ++eng->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:eng->event value:sig];
        }
        const uint64_t t_submit = host_uptime_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st =
            bm_cpu_rand_normal_slice(desc, ob.contents, gpu_n,
                                     desc->count - gpu_n,
                                     eng->hetero_cpu_threads);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        bm_status gpu_st = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else if (gpu_ns_out != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(eng, RAND_OP_NORMAL, (double)desc->count,
                                 (double)gpu_n, (double)(desc->count - gpu_n),
                                 cb, t_submit, cpu_dur);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_rand_sobol(bm_gpu_rand *eng, const bm_rand_sobol_desc *desc,
                            void *out_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_rand_sobol_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t eb = rand_dtype_bytes(desc->dtype);
        const size_t bytes =
            (size_t)desc->n_points * (size_t)desc->dim * eb;
        if (ob == nil || ob.device != eng->dev ||
            !check_buf_range(ob, 0u, bytes, eb)) {
            return BM_ERR_ARG;
        }
        const int priv = is_buf_private(ob);
        if (priv && (eng->mode == BM_RAND_CPU || eng->mode == BM_RAND_HETERO)) {
            return BM_ERR_ARG;
        }
        if (desc->dtype == BM_RAND_F64) {
            if (eng->mode == BM_RAND_GPU || eng->mode == BM_RAND_HETERO ||
                priv) {
                return BM_ERR_UNSUPPORTED;
            }
            return bm_cpu_rand_sobol(desc, ob.contents, 0u);
        }

        const uint64_t total_el = desc->n_points * (uint64_t)desc->dim;
        bm_rand_mode run = eng->mode;
        if (run == BM_RAND_AUTO) {
            if (priv) {
                run = BM_RAND_GPU;
            } else if (total_el < 262144ull) {
                run = BM_RAND_CPU;
            } else {
                run = BM_RAND_GPU;
            }
        }
        if (run == BM_RAND_CPU) {
            return bm_cpu_rand_sobol(desc, ob.contents, 0u);
        }

        // Align point split so GPU and CPU write disjoint 128-byte cachelines
        const uint64_t pt_align =
            cacheline_step_u64((uint64_t)desc->dim * (uint64_t)eb);
        if (run == BM_RAND_HETERO && desc->n_points < 2ull * pt_align) {
            run = BM_RAND_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (run == BM_RAND_GPU) {
            st = encode_sobol_range(eng, cb, desc, 0ull, desc->n_points, ob, 0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = hash_u64((uint64_t)desc->dtype, desc->n_points);
        key = hash_u64(key, ((uint64_t)desc->dim << 8) | desc->flags);
        const double frac =
            hetero_pick_frac_locked(eng, RAND_OP_SOBOL, key, 0.78);
        uint64_t gpu_pts = (uint64_t)llround((double)desc->n_points * frac);
        gpu_pts = (gpu_pts / pt_align) * pt_align;
        if (gpu_pts < pt_align) {
            gpu_pts = pt_align;
        }
        const uint64_t max_gpu =
            ((desc->n_points - pt_align) / pt_align) * pt_align;
        if (gpu_pts > max_gpu) {
            gpu_pts = max_gpu;
        }

        st = encode_sobol_range(eng, cb, desc, 0ull, gpu_pts, ob, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const int cal_wait = (gpu_ns_out != NULL) ||
                             (eng->user_split_frac <= 0.0f &&
                              eng->hetero[RAND_OP_SOBOL].calls < 4u);
        const uint64_t sig = ++eng->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:eng->event value:sig];
        }
        const uint64_t t_submit = host_uptime_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st =
            bm_cpu_rand_sobol_slice(desc, ob.contents, gpu_pts,
                                    desc->n_points - gpu_pts,
                                    eng->hetero_cpu_threads);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        bm_status gpu_st = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else if (gpu_ns_out != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(eng, RAND_OP_SOBOL, (double)desc->n_points,
                                 (double)gpu_pts,
                                 (double)(desc->n_points - gpu_pts), cb,
                                 t_submit, cpu_dur);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_rand_categorical(bm_gpu_rand *eng,
                                  const bm_rand_categorical_desc *desc,
                                  void *logits_buf, void *out_buf,
                                  double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_rand_categorical_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)logits_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t leb = rand_dtype_bytes(desc->logit_dtype);
        const size_t l_bytes =
            (size_t)desc->batch * (size_t)desc->vocab * leb;
        const size_t o_bytes =
            (size_t)desc->batch * (size_t)desc->num_samples * sizeof(uint32_t);
        if (lb == nil || ob == nil || lb.device != eng->dev ||
            ob.device != eng->dev || !check_buf_range(lb, 0u, l_bytes, leb) ||
            !check_buf_range(ob, 0u, o_bytes, sizeof(uint32_t)) ||
            bufs_overlap(lb, 0u, l_bytes, ob, 0u, o_bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_buf_private(lb) || is_buf_private(ob);
        if (any_priv &&
            (eng->mode == BM_RAND_CPU || eng->mode == BM_RAND_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)desc->batch *
                              (uint64_t)desc->num_samples *
                              (uint64_t)desc->vocab;
        bm_rand_mode run = eng->mode;
        if (run == BM_RAND_AUTO) {
            if (any_priv) {
                run = BM_RAND_GPU;
            } else if (work < 262144ull) {
                run = BM_RAND_CPU;
            } else {
                run = BM_RAND_GPU;
            }
        }
        if (run == BM_RAND_CPU) {
            return bm_cpu_rand_categorical(desc, lb.contents,
                                           (uint32_t *)ob.contents, 0u);
        }

        // Disjoint 128-byte output cachelines for any K (including K >= 32
        // where 4*K is not a multiple of 128, e.g. K = 33 -> b_align = 32).
        const uint32_t b_align =
            (uint32_t)cacheline_step_u64((uint64_t)desc->num_samples * 4ull);
        if (run == BM_RAND_HETERO && desc->batch < 2u * b_align) {
            run = BM_RAND_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        if (run == BM_RAND_GPU) {
            st = encode_cat_range(eng, cb, eng->sync_scratch, desc, 0u,
                                  desc->batch, lb, 0u, ob, 0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = hash_u64((uint64_t)desc->logit_dtype, desc->batch);
        key = hash_u64(key, ((uint64_t)desc->vocab << 16) | desc->num_samples);
        const double frac =
            hetero_pick_frac_locked(eng, RAND_OP_CATEGORICAL, key, 0.85);
        uint32_t gpu_b = (uint32_t)llround((double)desc->batch * frac);
        gpu_b = (gpu_b / b_align) * b_align;
        if (gpu_b < b_align) {
            gpu_b = b_align;
        }
        const uint32_t max_gpu =
            ((desc->batch - b_align) / b_align) * b_align;
        if (gpu_b > max_gpu) {
            gpu_b = max_gpu;
        }

        st = encode_cat_range(eng, cb, eng->sync_scratch, desc, 0u, gpu_b, lb,
                              0u, ob, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const int cal_wait = (gpu_ns_out != NULL) ||
                             (eng->user_split_frac <= 0.0f &&
                              eng->hetero[RAND_OP_CATEGORICAL].calls < 4u);
        const uint64_t sig = ++eng->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:eng->event value:sig];
        }
        const uint64_t t_submit = host_uptime_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_rand_categorical_slice(
            desc, lb.contents, (uint32_t *)ob.contents, gpu_b,
            desc->batch - gpu_b, eng->hetero_cpu_threads);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        bm_status gpu_st = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else if (gpu_ns_out != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(eng, RAND_OP_CATEGORICAL, (double)desc->batch,
                                 (double)gpu_b, (double)(desc->batch - gpu_b),
                                 cb, t_submit, cpu_dur);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

static inline void host_chan_merge(uint64_t *na, double *ma, double *m2a,
                                   uint64_t nb, double mb, double m2b)
{
    if (nb == 0ull) {
        return;
    }
    if (*na == 0ull) {
        *na = nb;
        *ma = mb;
        *m2a = m2b;
        return;
    }
    const double fa = (double)(*na);
    const double fb = (double)nb;
    const double fab = fa + fb;
    const double d = mb - *ma;
    *ma += d * (fb / fab);
    *m2a += m2b + d * d * (fa * fb / fab);
    *na += nb;
}

bm_status bm_gpu_rand_mc_gbm(bm_gpu_rand *eng, const bm_rand_mc_gbm_desc *desc,
                             void *options_buf, void *price_buf,
                             void *stderr_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_rand_mc_gbm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> opt_b = (__bridge id<MTLBuffer>)options_buf;
        id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)price_buf;
        id<MTLBuffer> se_b = (__bridge id<MTLBuffer>)stderr_buf;
        const size_t opt_bytes =
            (size_t)desc->n_options * sizeof(bm_rand_gbm_option);
        const size_t out_bytes = (size_t)desc->n_options * sizeof(float);
        if (opt_b == nil || pr_b == nil || opt_b.device != eng->dev ||
            pr_b.device != eng->dev ||
            (se_b != nil && se_b.device != eng->dev) ||
            !check_buf_range(opt_b, 0u, opt_bytes, 4u) ||
            !check_buf_range(pr_b, 0u, out_bytes, 4u) ||
            (se_b != nil && !check_buf_range(se_b, 0u, out_bytes, 4u)) ||
            bufs_overlap(pr_b, 0u, out_bytes, opt_b, 0u, opt_bytes) ||
            (se_b != nil &&
             (bufs_overlap(se_b, 0u, out_bytes, opt_b, 0u, opt_bytes) ||
              bufs_overlap(se_b, 0u, out_bytes, pr_b, 0u, out_bytes)))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_buf_private(opt_b) || is_buf_private(pr_b) ||
                             is_buf_private(se_b);
        if (any_priv &&
            (eng->mode == BM_RAND_CPU || eng->mode == BM_RAND_HETERO)) {
            return BM_ERR_ARG;
        }
        if (!is_buf_private(opt_b)) {
            const bm_rand_gbm_option *opts =
                (const bm_rand_gbm_option *)opt_b.contents;
            for (uint32_t o = 0u; o < desc->n_options; o++) {
                st = bm_rand_gbm_option_check(&opts[o]);
                if (st != BM_OK) {
                    return st;
                }
            }
        }

        const uint32_t total_pairs = (desc->flags & BM_RAND_MC_ANTITHETIC) != 0u
                                         ? (desc->n_paths >> 1)
                                         : desc->n_paths;
        const uint64_t work = (uint64_t)desc->n_options *
                              (uint64_t)total_pairs * (uint64_t)desc->n_steps;

        bm_rand_mode run = eng->mode;
        if (run == BM_RAND_AUTO) {
            if (any_priv) {
                run = BM_RAND_GPU;
            } else if (work < 524288ull) {
                run = BM_RAND_CPU;
            } else {
                run = BM_RAND_GPU;
            }
        }

        if (run == BM_RAND_CPU) {
            double stack_p[64], stack_s[64];
            double *dp = stack_p, *ds = stack_s;
            if (desc->n_options > 64u) {
                dp = (double *)malloc((size_t)desc->n_options * sizeof(double));
                ds = (se_b != nil)
                         ? (double *)malloc((size_t)desc->n_options *
                                            sizeof(double))
                         : NULL;
                if (dp == NULL || (se_b != nil && ds == NULL)) {
                    free(dp);
                    free(ds);
                    return BM_ERR_MEMORY;
                }
            }
            st = bm_cpu_rand_mc_gbm(
                desc, (const bm_rand_gbm_option *)opt_b.contents, dp,
                se_b != nil ? ds : NULL, 0u);
            if (st == BM_OK) {
                float *fp = (float *)pr_b.contents;
                float *fs = se_b != nil ? (float *)se_b.contents : NULL;
                for (uint32_t o = 0u; o < desc->n_options; o++) {
                    fp[o] = (float)dp[o];
                    if (fs != NULL) {
                        fs[o] = (float)ds[o];
                    }
                }
            }
            if (dp != stack_p) {
                free(dp);
                free(ds);
            }
            return st;
        }

        if (run == BM_RAND_HETERO && total_pairs < 64u) {
            run = BM_RAND_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        if (run == BM_RAND_GPU) {
            st = encode_mc_range(eng, cb, eng->sync_scratch, desc, 0u,
                                 total_pairs, opt_b, 0u, pr_b, 0u, se_b, 0u, 1,
                                 NULL);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // Whole-Machine HETERO: GPU simulates [0, gpu_pairs) -> shared partials;
        // 8-core CPU simulates [gpu_pairs, total_pairs) in float64; host merges
        // both deterministically in float64 via Chan's exact formula.
        uint64_t key = hash_u64(desc->n_options, total_pairs);
        key = hash_u64(key, ((uint64_t)desc->n_steps << 8) | desc->flags);
        const double frac =
            hetero_pick_frac_locked(eng, RAND_OP_MC_GBM, key, 0.90);
        uint32_t gpu_pairs = (uint32_t)llround((double)total_pairs * frac);
        gpu_pairs &= ~3u;
        if (gpu_pairs < 4u) {
            gpu_pairs = 4u;
        }
        if (gpu_pairs > total_pairs - 4u) {
            gpu_pairs = total_pairs - 4u;
        }

        uint32_t n_tg = 0u;
        st = encode_mc_range(eng, cb, eng->sync_scratch, desc, 0u, gpu_pairs,
                             opt_b, 0u, pr_b, 0u, se_b, 0u, 0, &n_tg);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        double stack_cm[64], stack_cm2[64];
        uint64_t stack_cn[64];
        double *cm = stack_cm, *cm2 = stack_cm2;
        uint64_t *cn = stack_cn;
        if (desc->n_options > 64u) {
            cm = (double *)malloc((size_t)desc->n_options * sizeof(double));
            cm2 = (double *)malloc((size_t)desc->n_options * sizeof(double));
            cn = (uint64_t *)malloc((size_t)desc->n_options * sizeof(uint64_t));
            if (cm == NULL || cm2 == NULL || cn == NULL) {
                free(cm);
                free(cm2);
                free(cn);
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_MEMORY;
            }
        }

        const int cal_wait = (gpu_ns_out != NULL) ||
                             (eng->user_split_frac <= 0.0f &&
                              eng->hetero[RAND_OP_MC_GBM].calls < 4u);
        const uint64_t sig = ++eng->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:eng->event value:sig];
        }
        const uint64_t t_submit = host_uptime_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_rand_mc_gbm_paths(
            desc, (const bm_rand_gbm_option *)opt_b.contents, gpu_pairs,
            total_pairs - gpu_pairs, cm, cm2, cn, eng->hetero_cpu_threads);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        bm_status gpu_st = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else if (gpu_ns_out != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_st = wait_event_spin(eng, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }

        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            const gpu_mc_partial *gp =
                (const gpu_mc_partial *)eng->sync_scratch->_shared.contents;
            float *fp = (float *)pr_b.contents;
            float *fs = se_b != nil ? (float *)se_b.contents : NULL;
            for (uint32_t o = 0u; o < desc->n_options; o++) {
                uint64_t na = 0ull;
                double ma = 0.0, m2a = 0.0;
                const size_t base = (size_t)o * (size_t)n_tg;
                for (uint32_t tg = 0u; tg < n_tg; tg++) {
                    const gpu_mc_partial *p = &gp[base + tg];
                    host_chan_merge(&na, &ma, &m2a, p->cnt,
                                    (double)p->mean_hi + (double)p->mean_lo,
                                    (double)p->m2_hi + (double)p->m2_lo);
                }
                host_chan_merge(&na, &ma, &m2a, cn[o], cm[o], cm2[o]);
                fp[o] = (float)ma;
                if (fs != NULL) {
                    if (na > 1ull) {
                        double var = m2a / (double)(na - 1ull);
                        fs[o] = (float)sqrt(var / (double)na);
                    } else {
                        fs[o] = 0.0f;
                    }
                }
            }
            hetero_record_locked(eng, RAND_OP_MC_GBM, (double)total_pairs,
                                 (double)gpu_pairs,
                                 (double)(total_pairs - gpu_pairs), cb,
                                 t_submit, cpu_dur);
        }

        if (cm != stack_cm) {
            free(cm);
            free(cm2);
            free(cn);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}
