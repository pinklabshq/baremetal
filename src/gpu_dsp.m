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

#include <baremetal/dsp.h>
#include <baremetal/fft.h>
#include <baremetal/timing.h>

// Hidden CPU slice entry points defined in src/cpu_dsp.c.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_dsp_fir_slice(const bm_dsp_fir_desc *desc, const void *x, const void *h,
                     void *y, uint32_t b_start, uint32_t b_end,
                     uint32_t t_start, uint32_t t_end, uint32_t threads_req);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_dsp_biquad_slice(const bm_dsp_biquad_desc *desc, const void *x,
                        const float *coeffs, const float *state_in, void *y,
                        float *state_out, uint32_t b_start, uint32_t b_end,
                        uint32_t threads_req);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_dsp_stft_slice(const bm_dsp_stft_desc *desc, const float *x,
                      bm_cfloat *out, uint32_t f_start, uint32_t f_count,
                      uint32_t threads_req);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_dsp_logmel_slice(const bm_dsp_logmel_desc *desc, const float *x,
                        const float *mel, float *out, uint32_t f_start,
                        uint32_t f_count, uint32_t threads_req);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_dsp_xcorr_slice(const bm_dsp_xcorr_desc *desc, const void *x,
                       const void *y, float *r, uint32_t b_start,
                       uint32_t b_end, uint32_t threads_req);

#define DSP_GPU_PI 3.14159265358979323846264338327950288
#define DSP_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define DSP_GPU_FIR_DIRECT_MAX_K 48u
#define DSP_GPU_XCORR_DIRECT_MAX_LAG 128u
#define DSP_GPU_BIQUAD_BLK 64u
#define DSP_GPU_BIQUAD_SB 64u
#define DSP_HETERO_RATE_WEIGHT 0.5
#define DSP_HETERO_SNAP_RATIO 1.35
#define DSP_HETERO_OVERHEAD_CAP_NS 2000000ull
#define DSP_HETERO_HYSTERESIS 0.02
#define DSP_HETERO_MIN_FRAC 0.35
#define DSP_HETERO_MAX_FRAC 0.92

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static uint32_t next_pow2_u32(uint32_t v)
{
    if (v <= 1u) {
        return 1u;
    }
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static size_t dsp_elem_bytes(bm_dsp_dtype dt)
{
    return dt == BM_DSP_F16 ? sizeof(uint16_t) : sizeof(float);
}

static uint32_t fir_mode_n0(bm_dsp_conv_mode mode, uint32_t K)
{
    if (mode == BM_DSP_CONV_VALID) {
        return K - 1u;
    }
    if (mode == BM_DSP_CONV_SAME) {
        return (K - 1u) >> 1;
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

// ---------------------------------------------------------------------------
// Shared Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_fir_p {
    uint32_t B;
    uint32_t L;
    uint32_t K;
    uint32_t out_len;
    uint32_t n0;
    uint32_t per_batch;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t t_start;
    uint32_t t_end;
    uint32_t n_fft;
    uint32_t hop;
    uint32_t n_blocks;
    uint32_t pad0;
} gpu_fir_p;

typedef struct gpu_bq_p {
    uint32_t B;
    uint32_t L;
    uint32_t S;
    uint32_t s0;
    uint32_t ns;
    uint32_t per_batch;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t n_blocks;
    uint32_t n_sb;
    uint32_t last_len;
    uint32_t has_state_in;
    uint32_t has_state_out;
    uint32_t pad0;
} gpu_bq_p;

typedef struct gpu_stft_p {
    uint32_t B;
    uint32_t L;
    uint32_t n_fft;
    uint32_t hop;
    uint32_t win_len;
    uint32_t win_kind;
    uint32_t center_pad;
    uint32_t n_frames;
    uint32_t f_start;
    uint32_t f_count;
    uint32_t write_power;
    uint32_t k_pad;
    uint32_t n_mels;
    uint32_t n_pad;
    uint32_t is_log10;
    float eps;
} gpu_stft_p;

typedef struct gpu_xcorr_p {
    uint32_t B;
    uint32_t L;
    uint32_t max_lag;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t n_chunks;
    uint32_t n_fft;
    uint32_t hop;
    uint32_t n_blocks;
    uint32_t blk_idx;
    uint32_t is_auto;
    uint32_t accum;
} gpu_xcorr_p;

// ---------------------------------------------------------------------------
// MSL Source Part A: Primitives, Casts, FIR Direct/Fused-OLS/Long-OLS, Biquad
// ---------------------------------------------------------------------------

static const char dsp_msl_part1[] =
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "\n"
    "#if DSP_IS_F16\n"
    "typedef half DspT;\n"
    "static inline float ld_t(device const half *p, ulong i) { return float(p[i]); }\n"
    "static inline void st_t(device half *p, ulong i, float v) { p[i] = half(v); }\n"
    "#else\n"
    "typedef float DspT;\n"
    "static inline float ld_t(device const float *p, ulong i) { return p[i]; }\n"
    "static inline void st_t(device float *p, ulong i, float v) { p[i] = v; }\n"
    "#endif\n"
    "\n"
    "struct FirP {\n"
    "    uint B, L, K, out_len, n0, per_batch, b_start, b_count;\n"
    "    uint t_start, t_end, n_fft, hop, n_blocks, pad0;\n"
    "};\n"
    "struct BqP {\n"
    "    uint B, L, S, s0, ns, per_batch, b_start, b_count;\n"
    "    uint n_blocks, n_sb, last_len, has_state_in, has_state_out, pad0;\n"
    "};\n"
    "struct StftP {\n"
    "    uint B, L, n_fft, hop, win_len, win_kind, center_pad, n_frames;\n"
    "    uint f_start, f_count, write_power, k_pad, n_mels, n_pad, is_log10;\n"
    "    float eps;\n"
    "};\n"
    "struct XcorrP {\n"
    "    uint B, L, max_lag, b_start, b_count, n_chunks;\n"
    "    uint n_fft, hop, n_blocks, blk_idx, is_auto, accum;\n"
    "};\n"
    "\n"
    "static inline float2 cmul(float2 a, float2 b) {\n"
    "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
    "}\n"
    "static inline float2 cconj(float2 a) { return float2(a.x, -a.y); }\n"
    "static inline uint swz16(uint i) { return i ^ (((i >> 4) ^ (i >> 8)) & 15u); }\n"
    "\n"
    "static inline void r4_f(thread float2 &x0, thread float2 &x1, thread float2 &x2, thread float2 &x3) {\n"
    "    float2 a0=x0+x2, a1=x0-x2, a2=x1+x3, a3=x1-x3;\n"
    "    x0=a0+a2; x2=a0-a2;\n"
    "    x1=float2(a1.x+a3.y, a1.y-a3.x); x3=float2(a1.x-a3.y, a1.y+a3.x);\n"
    "}\n"
    "static inline void r4_i(thread float2 &x0, thread float2 &x1, thread float2 &x2, thread float2 &x3) {\n"
    "    float2 a0=x0+x2, a1=x0-x2, a2=x1+x3, a3=x1-x3;\n"
    "    x0=a0+a2; x2=a0-a2;\n"
    "    x1=float2(a1.x-a3.y, a1.y+a3.x); x3=float2(a1.x+a3.y, a1.y-a3.x);\n"
    "}\n"
    "static inline void r8_f(thread float2 &x0, thread float2 &x1, thread float2 &x2, thread float2 &x3,\n"
    "                        thread float2 &x4, thread float2 &x5, thread float2 &x6, thread float2 &x7) {\n"
    "    const float c8 = 0.7071067811865475244f;\n"
    "    float2 a0=x0,a1=x2,a2=x4,a3=x6; r4_f(a0,a1,a2,a3);\n"
    "    float2 b0=x1,b1=x3,b2=x5,b3=x7; r4_f(b0,b1,b2,b3);\n"
    "    x0=a0+b0; x4=a0-b0;\n"
    "    float2 t1=float2((b1.x+b1.y)*c8, (b1.y-b1.x)*c8);\n"
    "    float2 t2=float2(b2.y, -b2.x);\n"
    "    float2 t3=float2((b3.y-b3.x)*c8, -(b3.x+b3.y)*c8);\n"
    "    x1=a1+t1; x5=a1-t1; x2=a2+t2; x6=a2-t2; x3=a3+t3; x7=a3-t3;\n"
    "}\n"
    "static inline void r8_i(thread float2 &x0, thread float2 &x1, thread float2 &x2, thread float2 &x3,\n"
    "                        thread float2 &x4, thread float2 &x5, thread float2 &x6, thread float2 &x7) {\n"
    "    const float c8 = 0.7071067811865475244f;\n"
    "    float2 a0=x0,a1=x2,a2=x4,a3=x6; r4_i(a0,a1,a2,a3);\n"
    "    float2 b0=x1,b1=x3,b2=x5,b3=x7; r4_i(b0,b1,b2,b3);\n"
    "    x0=a0+b0; x4=a0-b0;\n"
    "    float2 t1=float2((b1.x-b1.y)*c8, (b1.x+b1.y)*c8);\n"
    "    float2 t2=float2(-b2.y, b2.x);\n"
    "    float2 t3=float2(-(b3.x+b3.y)*c8, (b3.x-b3.y)*c8);\n"
    "    x1=a1+t1; x5=a1-t1; x2=a2+t2; x6=a2-t2; x3=a3+t3; x7=a3-t3;\n"
    "}\n"
    "static inline void r16_f(thread float2 &x0,thread float2 &x1,thread float2 &x2,thread float2 &x3,\n"
    "    thread float2 &x4,thread float2 &x5,thread float2 &x6,thread float2 &x7,\n"
    "    thread float2 &x8,thread float2 &x9,thread float2 &x10,thread float2 &x11,\n"
    "    thread float2 &x12,thread float2 &x13,thread float2 &x14,thread float2 &x15) {\n"
    "    r4_f(x0,x4,x8,x12); r4_f(x1,x5,x9,x13); r4_f(x2,x6,x10,x14); r4_f(x3,x7,x11,x15);\n"
    "    const float c1=0.9238795325112867561f, c2=0.7071067811865475244f, s1=-0.3826834323650897717f;\n"
    "    x5=cmul(x5,float2(c1,s1)); x6=float2((x6.x+x6.y)*c2,(x6.y-x6.x)*c2); x7=cmul(x7,float2(-s1,-c1));\n"
    "    x9=float2((x9.x+x9.y)*c2,(x9.y-x9.x)*c2); x10=float2(x10.y,-x10.x); x11=float2((x11.y-x11.x)*c2,-(x11.x+x11.y)*c2);\n"
    "    x13=cmul(x13,float2(-s1,-c1)); x14=float2((x14.y-x14.x)*c2,-(x14.x+x14.y)*c2); x15=cmul(x15,float2(-c1,-s1));\n"
    "    r4_f(x0,x1,x2,x3); r4_f(x4,x5,x6,x7); r4_f(x8,x9,x10,x11); r4_f(x12,x13,x14,x15);\n"
    "    float2 t; t=x1;x1=x4;x4=t; t=x2;x2=x8;x8=t; t=x3;x3=x12;x12=t;\n"
    "    t=x6;x6=x9;x9=t; t=x7;x7=x13;x13=t; t=x11;x11=x14;x14=t;\n"
    "}\n"
    "static inline void r16_i(thread float2 &x0,thread float2 &x1,thread float2 &x2,thread float2 &x3,\n"
    "    thread float2 &x4,thread float2 &x5,thread float2 &x6,thread float2 &x7,\n"
    "    thread float2 &x8,thread float2 &x9,thread float2 &x10,thread float2 &x11,\n"
    "    thread float2 &x12,thread float2 &x13,thread float2 &x14,thread float2 &x15) {\n"
    "    r4_i(x0,x4,x8,x12); r4_i(x1,x5,x9,x13); r4_i(x2,x6,x10,x14); r4_i(x3,x7,x11,x15);\n"
    "    const float c1=0.9238795325112867561f, c2=0.7071067811865475244f, s1=0.3826834323650897717f;\n"
    "    x5=cmul(x5,float2(c1,s1)); x6=float2((x6.x-x6.y)*c2,(x6.x+x6.y)*c2); x7=cmul(x7,float2(s1,c1));\n"
    "    x9=float2((x9.x-x9.y)*c2,(x9.x+x9.y)*c2); x10=float2(-x10.y,x10.x); x11=float2(-(x11.x+x11.y)*c2,(x11.x-x11.y)*c2);\n"
    "    x13=cmul(x13,float2(s1,c1)); x14=float2(-(x14.x+x14.y)*c2,(x14.x-x14.y)*c2); x15=cmul(x15,float2(-c1,-s1));\n"
    "    r4_i(x0,x1,x2,x3); r4_i(x4,x5,x6,x7); r4_i(x8,x9,x10,x11); r4_i(x12,x13,x14,x15);\n"
    "    float2 t; t=x1;x1=x4;x4=t; t=x2;x2=x8;x8=t; t=x3;x3=x12;x12=t;\n"
    "    t=x6;x6=x9;x9=t; t=x7;x7=x13;x13=t; t=x11;x11=x14;x14=t;\n"
    "}\n"
    "\n"
    "// Generic Stockham stages on threadgroup float2 sm[base + swz16(...)]\n"
    "template<uint N, uint M, uint S, bool INV>\n"
    "static inline void stg_r8(threadgroup float2 *sm, uint base, uint t, device const float2 *tw) {\n"
    "    uint j = t / M, r = t & (M - 1u);\n"
    "    float2 v0 = sm[base + swz16((j + 0u * S) * M + r)];\n"
    "    float2 v1 = sm[base + swz16((j + 1u * S) * M + r)];\n"
    "    float2 v2 = sm[base + swz16((j + 2u * S) * M + r)];\n"
    "    float2 v3 = sm[base + swz16((j + 3u * S) * M + r)];\n"
    "    float2 v4 = sm[base + swz16((j + 4u * S) * M + r)];\n"
    "    float2 v5 = sm[base + swz16((j + 5u * S) * M + r)];\n"
    "    float2 v6 = sm[base + swz16((j + 6u * S) * M + r)];\n"
    "    float2 v7 = sm[base + swz16((j + 7u * S) * M + r)];\n"
    "    if (M > 1u) {\n"
    "        uint step = r * S; const uint mask = N - 1u;\n"
    "        float2 w1=tw[(1u*step)&mask], w2=tw[(2u*step)&mask], w3=tw[(3u*step)&mask], w4=tw[(4u*step)&mask];\n"
    "        float2 w5=tw[(5u*step)&mask], w6=tw[(6u*step)&mask], w7=tw[(7u*step)&mask];\n"
    "        if (INV) { w1=cconj(w1); w2=cconj(w2); w3=cconj(w3); w4=cconj(w4); w5=cconj(w5); w6=cconj(w6); w7=cconj(w7); }\n"
    "        v1=cmul(v1,w1); v2=cmul(v2,w2); v3=cmul(v3,w3); v4=cmul(v4,w4); v5=cmul(v5,w5); v6=cmul(v6,w6); v7=cmul(v7,w7);\n"
    "    }\n"
    "    if (INV) r8_i(v0,v1,v2,v3,v4,v5,v6,v7); else r8_f(v0,v1,v2,v3,v4,v5,v6,v7);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint ob = j * (8u * M) + r;\n"
    "    sm[base+swz16(ob+0u*M)]=v0; sm[base+swz16(ob+1u*M)]=v1; sm[base+swz16(ob+2u*M)]=v2; sm[base+swz16(ob+3u*M)]=v3;\n"
    "    sm[base+swz16(ob+4u*M)]=v4; sm[base+swz16(ob+5u*M)]=v5; sm[base+swz16(ob+6u*M)]=v6; sm[base+swz16(ob+7u*M)]=v7;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "template<uint N, uint M, uint S, bool INV>\n"
    "static inline void stg_r16(threadgroup float2 *sm, uint base, uint t, device const float2 *tw) {\n"
    "    uint j = t / M, r = t & (M - 1u);\n"
    "    const uint mask = N - 1u; uint step = r * S;\n"
    "    float2 v0=sm[base+swz16((j+0u*S)*M+r)],  v1=sm[base+swz16((j+1u*S)*M+r)];\n"
    "    float2 v2=sm[base+swz16((j+2u*S)*M+r)],  v3=sm[base+swz16((j+3u*S)*M+r)];\n"
    "    float2 v4=sm[base+swz16((j+4u*S)*M+r)],  v5=sm[base+swz16((j+5u*S)*M+r)];\n"
    "    float2 v6=sm[base+swz16((j+6u*S)*M+r)],  v7=sm[base+swz16((j+7u*S)*M+r)];\n"
    "    float2 v8=sm[base+swz16((j+8u*S)*M+r)],  v9=sm[base+swz16((j+9u*S)*M+r)];\n"
    "    float2 v10=sm[base+swz16((j+10u*S)*M+r)],v11=sm[base+swz16((j+11u*S)*M+r)];\n"
    "    float2 v12=sm[base+swz16((j+12u*S)*M+r)],v13=sm[base+swz16((j+13u*S)*M+r)];\n"
    "    float2 v14=sm[base+swz16((j+14u*S)*M+r)],v15=sm[base+swz16((j+15u*S)*M+r)];\n"
    "    if (M > 1u) {\n"
    "        #define TW(k) (INV ? cconj(tw[((k)*step)&mask]) : tw[((k)*step)&mask])\n"
    "        v1=cmul(v1,TW(1u)); v2=cmul(v2,TW(2u)); v3=cmul(v3,TW(3u)); v4=cmul(v4,TW(4u));\n"
    "        v5=cmul(v5,TW(5u)); v6=cmul(v6,TW(6u)); v7=cmul(v7,TW(7u)); v8=cmul(v8,TW(8u));\n"
    "        v9=cmul(v9,TW(9u)); v10=cmul(v10,TW(10u)); v11=cmul(v11,TW(11u)); v12=cmul(v12,TW(12u));\n"
    "        v13=cmul(v13,TW(13u)); v14=cmul(v14,TW(14u)); v15=cmul(v15,TW(15u));\n"
    "        #undef TW\n"
    "    }\n"
    "    if (INV) r16_i(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    else     r16_f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint ob = j * (16u * M) + r;\n"
    "    sm[base+swz16(ob+0u*M)]=v0;  sm[base+swz16(ob+1u*M)]=v1;  sm[base+swz16(ob+2u*M)]=v2;  sm[base+swz16(ob+3u*M)]=v3;\n"
    "    sm[base+swz16(ob+4u*M)]=v4;  sm[base+swz16(ob+5u*M)]=v5;  sm[base+swz16(ob+6u*M)]=v6;  sm[base+swz16(ob+7u*M)]=v7;\n"
    "    sm[base+swz16(ob+8u*M)]=v8;  sm[base+swz16(ob+9u*M)]=v9;  sm[base+swz16(ob+10u*M)]=v10;sm[base+swz16(ob+11u*M)]=v11;\n"
    "    sm[base+swz16(ob+12u*M)]=v12;sm[base+swz16(ob+13u*M)]=v13;sm[base+swz16(ob+14u*M)]=v14;sm[base+swz16(ob+15u*M)]=v15;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "template<uint N, uint M, uint S, bool INV>\n"
    "static inline void stg_r4_2x(threadgroup float2 *sm, uint base, uint t, device const float2 *tw) {\n"
    "    const uint ht = N / 8u, mask = N - 1u;\n"
    "    uint id0 = t, j0 = id0 / M, r0 = id0 & (M - 1u);\n"
    "    float2 a0=sm[base+swz16((j0+0u*S)*M+r0)], a1=sm[base+swz16((j0+1u*S)*M+r0)];\n"
    "    float2 a2=sm[base+swz16((j0+2u*S)*M+r0)], a3=sm[base+swz16((j0+3u*S)*M+r0)];\n"
    "    if (M > 1u) {\n"
    "        uint st = r0 * S;\n"
    "        float2 w1=tw[(1u*st)&mask], w2=tw[(2u*st)&mask], w3=tw[(3u*st)&mask];\n"
    "        if (INV) { w1=cconj(w1); w2=cconj(w2); w3=cconj(w3); }\n"
    "        a1=cmul(a1,w1); a2=cmul(a2,w2); a3=cmul(a3,w3);\n"
    "    }\n"
    "    if (INV) r4_i(a0,a1,a2,a3); else r4_f(a0,a1,a2,a3);\n"
    "    uint id1 = t + ht, j1 = id1 / M, r1 = id1 & (M - 1u);\n"
    "    float2 b0=sm[base+swz16((j1+0u*S)*M+r1)], b1=sm[base+swz16((j1+1u*S)*M+r1)];\n"
    "    float2 b2=sm[base+swz16((j1+2u*S)*M+r1)], b3=sm[base+swz16((j1+3u*S)*M+r1)];\n"
    "    if (M > 1u) {\n"
    "        uint st = r1 * S;\n"
    "        float2 w1=tw[(1u*st)&mask], w2=tw[(2u*st)&mask], w3=tw[(3u*st)&mask];\n"
    "        if (INV) { w1=cconj(w1); w2=cconj(w2); w3=cconj(w3); }\n"
    "        b1=cmul(b1,w1); b2=cmul(b2,w2); b3=cmul(b3,w3);\n"
    "    }\n"
    "    if (INV) r4_i(b0,b1,b2,b3); else r4_f(b0,b1,b2,b3);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint ob0 = j0*(4u*M)+r0, ob1 = j1*(4u*M)+r1;\n"
    "    sm[base+swz16(ob0+0u*M)]=a0; sm[base+swz16(ob0+1u*M)]=a1; sm[base+swz16(ob0+2u*M)]=a2; sm[base+swz16(ob0+3u*M)]=a3;\n"
    "    sm[base+swz16(ob1+0u*M)]=b0; sm[base+swz16(ob1+1u*M)]=b1; sm[base+swz16(ob1+2u*M)]=b2; sm[base+swz16(ob1+3u*M)]=b3;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "template<uint N, uint M, uint S, bool INV>\n"
    "static inline void stg_r4_4x(threadgroup float2 *sm, uint base, uint t, device const float2 *tw) {\n"
    "    // N/16 threads, 4 radix-4 butterflies per thread (for 1024-pt r16x16x4!)\n"
    "    const uint q = N / 16u, mask = N - 1u;\n"
    "    float2 a0,a1,a2,a3, b0,b1,b2,b3, c0,c1,c2,c3, d0,d1,d2,d3;\n"
    "    #define DO4(ID, X0, X1, X2, X3) { \\\n"
    "        uint j=(ID)/M, r=(ID)&(M-1u); \\\n"
    "        X0=sm[base+swz16((j+0u*S)*M+r)]; X1=sm[base+swz16((j+1u*S)*M+r)]; \\\n"
    "        X2=sm[base+swz16((j+2u*S)*M+r)]; X3=sm[base+swz16((j+3u*S)*M+r)]; \\\n"
    "        if (M > 1u) { uint st=r*S; float2 w1=tw[(1u*st)&mask], w2=tw[(2u*st)&mask], w3=tw[(3u*st)&mask]; \\\n"
    "            if (INV) { w1=cconj(w1); w2=cconj(w2); w3=cconj(w3); } \\\n"
    "            X1=cmul(X1,w1); X2=cmul(X2,w2); X3=cmul(X3,w3); } \\\n"
    "        if (INV) r4_i(X0,X1,X2,X3); else r4_f(X0,X1,X2,X3); }\n"
    "    DO4(t+0u*q, a0,a1,a2,a3); DO4(t+1u*q, b0,b1,b2,b3);\n"
    "    DO4(t+2u*q, c0,c1,c2,c3); DO4(t+3u*q, d0,d1,d2,d3);\n"
    "    #undef DO4\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    #define ST4(ID, X0, X1, X2, X3) { uint ob=((ID)/M)*(4u*M)+((ID)&(M-1u)); \\\n"
    "        sm[base+swz16(ob+0u*M)]=X0; sm[base+swz16(ob+1u*M)]=X1; sm[base+swz16(ob+2u*M)]=X2; sm[base+swz16(ob+3u*M)]=X3; }\n"
    "    ST4(t+0u*q, a0,a1,a2,a3); ST4(t+1u*q, b0,b1,b2,b3);\n"
    "    ST4(t+2u*q, c0,c1,c2,c3); ST4(t+3u*q, d0,d1,d2,d3);\n"
    "    #undef ST4\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "template<uint N, uint M, uint S, bool INV>\n"
    "static inline void stg_r8_2x(threadgroup float2 *sm, uint base, uint t, device const float2 *tw) {\n"
    "    // N/16 threads, 2 radix-8 butterflies per thread (for 2048-pt r16x16x8 and 128-pt r16x8!)\n"
    "    const uint h = N / 16u, mask = N - 1u;\n"
    "    float2 a0,a1,a2,a3,a4,a5,a6,a7, b0,b1,b2,b3,b4,b5,b6,b7;\n"
    "    #define TW8(k) (INV ? cconj(tw[((k)*st)&mask]) : tw[((k)*st)&mask])\n"
    "    #define DO8(ID, X0,X1,X2,X3,X4,X5,X6,X7) { \\\n"
    "        uint j=(ID)/M, r=(ID)&(M-1u); \\\n"
    "        X0=sm[base+swz16((j+0u*S)*M+r)]; X1=sm[base+swz16((j+1u*S)*M+r)]; \\\n"
    "        X2=sm[base+swz16((j+2u*S)*M+r)]; X3=sm[base+swz16((j+3u*S)*M+r)]; \\\n"
    "        X4=sm[base+swz16((j+4u*S)*M+r)]; X5=sm[base+swz16((j+5u*S)*M+r)]; \\\n"
    "        X6=sm[base+swz16((j+6u*S)*M+r)]; X7=sm[base+swz16((j+7u*S)*M+r)]; \\\n"
    "        if (M > 1u) { uint st=r*S; \\\n"
    "            X1=cmul(X1,TW8(1u)); X2=cmul(X2,TW8(2u)); X3=cmul(X3,TW8(3u)); X4=cmul(X4,TW8(4u)); \\\n"
    "            X5=cmul(X5,TW8(5u)); X6=cmul(X6,TW8(6u)); X7=cmul(X7,TW8(7u)); } \\\n"
    "        if (INV) r8_i(X0,X1,X2,X3,X4,X5,X6,X7); else r8_f(X0,X1,X2,X3,X4,X5,X6,X7); }\n"
    "    DO8(t, a0,a1,a2,a3,a4,a5,a6,a7); DO8(t+h, b0,b1,b2,b3,b4,b5,b6,b7);\n"
    "    #undef DO8\n"
    "    #undef TW8\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    #define ST8(ID, X0,X1,X2,X3,X4,X5,X6,X7) { uint ob=((ID)/M)*(8u*M)+((ID)&(M-1u)); \\\n"
    "        sm[base+swz16(ob+0u*M)]=X0; sm[base+swz16(ob+1u*M)]=X1; sm[base+swz16(ob+2u*M)]=X2; sm[base+swz16(ob+3u*M)]=X3; \\\n"
    "        sm[base+swz16(ob+4u*M)]=X4; sm[base+swz16(ob+5u*M)]=X5; sm[base+swz16(ob+6u*M)]=X6; sm[base+swz16(ob+7u*M)]=X7; }\n"
    "    ST8(t, a0,a1,a2,a3,a4,a5,a6,a7); ST8(t+h, b0,b1,b2,b3,b4,b5,b6,b7);\n"
    "    #undef ST8\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "// Complete in-smem Stockham FFT for M in {32,64,128,256,512,1024,2048,4096}\n"
    "// T = 4(32), 8(64), 16(128,256), 64(512,1024), 128(2048), 256(4096)\n"
    "template<uint M, bool INV>\n"
    "static inline void fft_sm(threadgroup float2 *sm, uint base, uint t, device const float2 *tw) {\n"
    "    if (M == 32u) {\n"
    "        stg_r8<32u, 1u, 4u, INV>(sm, base, t, tw);\n"
    "        stg_r4_2x<32u, 8u, 1u, INV>(sm, base, t, tw);\n"
    "    } else if (M == 64u) {\n"
    "        stg_r8<64u, 1u, 8u, INV>(sm, base, t, tw);\n"
    "        stg_r8<64u, 8u, 1u, INV>(sm, base, t, tw);\n"
    "    } else if (M == 128u) {\n"
    "        stg_r16<128u, 1u, 8u, INV>(sm, base, t, tw);\n"
    "        stg_r8_2x<128u, 16u, 1u, INV>(sm, base, t, tw);\n"
    "    } else if (M == 256u) {\n"
    "        stg_r16<256u, 1u, 16u, INV>(sm, base, t, tw);\n"
    "        stg_r16<256u, 16u, 1u, INV>(sm, base, t, tw);\n"
    "    } else if (M == 512u) {\n"
    "        stg_r8<512u, 1u, 64u, INV>(sm, base, t, tw);\n"
    "        stg_r8<512u, 8u, 8u, INV>(sm, base, t, tw);\n"
    "        stg_r8<512u, 64u, 1u, INV>(sm, base, t, tw);\n"
    "    } else if (M == 1024u) {\n"
    "        stg_r16<1024u, 1u, 64u, INV>(sm, base, t, tw);\n"
    "        stg_r16<1024u, 16u, 4u, INV>(sm, base, t, tw);\n"
    "        stg_r4_4x<1024u, 256u, 1u, INV>(sm, base, t, tw);\n"
    "    } else if (M == 2048u) {\n"
    "        stg_r16<2048u, 1u, 128u, INV>(sm, base, t, tw);\n"
    "        stg_r16<2048u, 16u, 8u, INV>(sm, base, t, tw);\n"
    "        stg_r8_2x<2048u, 256u, 1u, INV>(sm, base, t, tw);\n"
    "    } else if (M == 4096u) {\n"
    "        stg_r16<4096u, 1u, 256u, INV>(sm, base, t, tw);\n"
    "        stg_r16<4096u, 16u, 16u, INV>(sm, base, t, tw);\n"
    "        stg_r16<4096u, 256u, 1u, INV>(sm, base, t, tw);\n"
    "    }\n"
    "}\n";

static const char dsp_msl_part2[] =
    "\n"
    "// ================= FIR DIRECT & ZERO-MATERIALIZATION FUSED OLS =================\n"
    "kernel void fir_direct_tg(\n"
    "    device const DspT *x [[buffer(0)]], device const DspT *h [[buffer(1)]],\n"
    "    device DspT *y [[buffer(2)]], constant FirP &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint TILE = 1024u;\n"
    "    threadgroup float sx[1024u + 256u];\n"
    "    threadgroup float sh[256u];\n"
    "    uint lb = tgid.y;\n"
    "    if (lb >= p.b_count) return;\n"
    "    uint b = p.b_start + lb;\n"
    "    uint t_off = (p.b_count == 1u) ? p.t_start : 0u;\n"
    "    uint t_lim = (p.b_count == 1u) ? p.t_end : p.out_len;\n"
    "    uint t0 = t_off + tgid.x * TILE;\n"
    "    uint K = p.K;\n"
    "    device const DspT *xb = x + ulong(b) * p.L;\n"
    "    device const DspT *hb = h + (p.per_batch ? ulong(b) * K : 0ul);\n"
    "    for (uint i = tid; i < K; i += 256u) sh[i] = ld_t(hb, K - 1u - i);\n"
    "    int x_base = int(t0) + int(p.n0) - int(K - 1u);\n"
    "    uint load_n = TILE + K - 1u;\n"
    "    for (uint i = tid; i < load_n; i += 256u) {\n"
    "        int xi = x_base + int(i);\n"
    "        sx[i] = (xi >= 0 && xi < int(p.L)) ? ld_t(xb, uint(xi)) : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint base = uint(tid) * 4u;\n"
    "    float x0 = sx[base], x1 = sx[base + 1u], x2 = sx[base + 2u];\n"
    "    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
    "    for (uint j = 0u; j < K; j++) {\n"
    "        float x3 = sx[base + j + 3u];\n"
    "        float hj = sh[j];\n"
    "        a0 = fma(hj, x0, a0); a1 = fma(hj, x1, a1);\n"
    "        a2 = fma(hj, x2, a2); a3 = fma(hj, x3, a3);\n"
    "        x0 = x1; x1 = x2; x2 = x3;\n"
    "    }\n"
    "    device DspT *yb = y + ulong(b) * p.out_len;\n"
    "    uint o = t0 + base;\n"
    "    if (o < t_lim) st_t(yb, o, a0);\n"
    "    if (o + 1u < t_lim) st_t(yb, o + 1u, a1);\n"
    "    if (o + 2u < t_lim) st_t(yb, o + 2u, a2);\n"
    "    if (o + 3u < t_lim) st_t(yb, o + 3u, a3);\n"
    "}\n"
    "\n"
    "// GPU R2C FFT of filter h[K] (or h[B, K]) -> Hf[B_h, N_fft/2 + 1] (MTLStorageModePrivate-safe!)\n"
    "template<uint NFFT, uint T>\n"
    "static inline void fir_rfft_h_impl(\n"
    "    device const DspT *h, device float2 *Hf, device const float2 *twM,\n"
    "    device const float2 *twN, constant FirP &p, uint tgid, ushort tid,\n"
    "    threadgroup float2 *sm)\n"
    "{\n"
    "    const uint M = NFFT >> 1;\n"
    "    uint b = p.per_batch ? (p.b_start + tgid) : 0u;\n"
    "    device const DspT *hb = h + ulong(b) * p.K;\n"
    "    for (uint i = tid; i < M; i += T) {\n"
    "        uint s0 = i * 2u, s1 = s0 + 1u;\n"
    "        float r0 = (s0 < p.K) ? ld_t(hb, s0) : 0.0f;\n"
    "        float r1 = (s1 < p.K) ? ld_t(hb, s1) : 0.0f;\n"
    "        sm[swz16(i)] = float2(r0, r1);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_sm<M, false>(sm, 0u, uint(tid), twM);\n"
    "    device float2 *Ho = Hf + ulong(tgid) * (M + 1u);\n"
    "    for (uint k = tid; k < (M >> 1); k += T) {\n"
    "        if (k == 0u) {\n"
    "            float2 z0 = sm[swz16(0u)];\n"
    "            Ho[0] = float2(z0.x + z0.y, 0.0f);\n"
    "            Ho[M] = float2(z0.x - z0.y, 0.0f);\n"
    "            float2 zm = sm[swz16(M >> 1)];\n"
    "            Ho[M >> 1] = float2(zm.x, -zm.y);\n"
    "        } else {\n"
    "            uint km = M - k;\n"
    "            float2 zk = sm[swz16(k)], zm = sm[swz16(km)];\n"
    "            float2 zc = cconj(zm), fe = 0.5f * (zk + zc), d = 0.5f * (zk - zc);\n"
    "            float2 tw = cmul(twN[k], float2(d.y, -d.x));\n"
    "            Ho[k] = fe + tw;\n"
    "            Ho[km] = cconj(fe - tw);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "#define DEF_FIR_H(N, T) \\\n"
    "kernel void fir_rfft_h_##N(device const DspT *h [[buffer(0)]], device float2 *Hf [[buffer(1)]], \\\n"
    "    device const float2 *twM [[buffer(2)]], device const float2 *twN [[buffer(3)]], \\\n"
    "    constant FirP &p [[buffer(4)]], uint g [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) { \\\n"
    "    threadgroup float2 sm[(N) >> 1]; fir_rfft_h_impl<(N), (T)>(h, Hf, twM, twN, p, g, t, sm); }\n"
    "DEF_FIR_H(512, 16)\n"
    "DEF_FIR_H(1024, 64)\n"
    "DEF_FIR_H(2048, 64)\n"
    "DEF_FIR_H(4096, 128)\n"
    "DEF_FIR_H(8192, 256)\n"
    "\n"
    "// Ultra-fast 512-pt Fused OLS (16T/blk, 8 blks/TG, ONLY 4 simdgroup_barriers!)\n"
    "kernel void ols_fused_512(\n"
    "    device const DspT *x [[buffer(0)]], device const float2 *Hf [[buffer(1)]],\n"
    "    device DspT *y [[buffer(2)]], device const float2 *tw256 [[buffer(3)]],\n"
    "    device const float2 *tw512 [[buffer(4)]], constant FirP &p [[buffer(5)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float2 sm[8u * 256u];\n"
    "    uint lb = tgid.y;\n"
    "    if (lb >= p.b_count) return;\n"
    "    uint lf = uint(tid) >> 4, t = uint(tid) & 15u;\n"
    "    uint blk = tgid.x * 8u + lf;\n"
    "    uint out_off = (p.b_count == 1u) ? p.t_start : 0u;\n"
    "    uint out_lim = (p.b_count == 1u) ? p.t_end : p.out_len;\n"
    "    uint out_base = out_off + blk * p.hop;\n"
    "    bool active = (blk < p.n_blocks && out_base < out_lim);\n"
    "    uint b = p.b_start + lb;\n"
    "    device const DspT *xb = x + ulong(b) * p.L;\n"
    "    int x_base = int(out_base) + int(p.n0) - int(p.K - 1u);\n"
    "    bool fast_in = active && (x_base >= 0 && x_base + 512 <= int(p.L));\n"
    "    uint base = lf * 256u;\n"
    "    #define LD_O512(u) (!active ? float2(0.0f) : (fast_in ? float2(ld_t(xb, uint(x_base) + (t+(u)*16u)*2u), ld_t(xb, uint(x_base) + (t+(u)*16u)*2u + 1u)) \\\n"
    "        : float2((x_base+int((t+(u)*16u)*2u)>=0 && x_base+int((t+(u)*16u)*2u)<int(p.L)) ? ld_t(xb, uint(x_base+int((t+(u)*16u)*2u))) : 0.0f, \\\n"
    "                 (x_base+int((t+(u)*16u)*2u)+1>=0 && x_base+int((t+(u)*16u)*2u)+1<int(p.L)) ? ld_t(xb, uint(x_base+int((t+(u)*16u)*2u)+1)) : 0.0f)))\n"
    "    float2 v0=LD_O512(0),v1=LD_O512(1),v2=LD_O512(2),v3=LD_O512(3),v4=LD_O512(4),v5=LD_O512(5),v6=LD_O512(6),v7=LD_O512(7);\n"
    "    float2 v8=LD_O512(8),v9=LD_O512(9),v10=LD_O512(10),v11=LD_O512(11),v12=LD_O512(12),v13=LD_O512(13),v14=LD_O512(14),v15=LD_O512(15);\n"
    "    #undef LD_O512\n"
    "    r16_f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    uint o0 = t * 16u;\n"
    "    sm[base+swz16(o0+0u)]=v0;  sm[base+swz16(o0+1u)]=v1;  sm[base+swz16(o0+2u)]=v2;  sm[base+swz16(o0+3u)]=v3;\n"
    "    sm[base+swz16(o0+4u)]=v4;  sm[base+swz16(o0+5u)]=v5;  sm[base+swz16(o0+6u)]=v6;  sm[base+swz16(o0+7u)]=v7;\n"
    "    sm[base+swz16(o0+8u)]=v8;  sm[base+swz16(o0+9u)]=v9;  sm[base+swz16(o0+10u)]=v10;sm[base+swz16(o0+11u)]=v11;\n"
    "    sm[base+swz16(o0+12u)]=v12;sm[base+swz16(o0+13u)]=v13;sm[base+swz16(o0+14u)]=v14;sm[base+swz16(o0+15u)]=v15;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    v0=sm[base+swz16(t)];\n"
    "    v1=cmul(sm[base+swz16(t+16u)],tw256[(1u*t)&255u]);  v2=cmul(sm[base+swz16(t+32u)],tw256[(2u*t)&255u]);\n"
    "    v3=cmul(sm[base+swz16(t+48u)],tw256[(3u*t)&255u]);  v4=cmul(sm[base+swz16(t+64u)],tw256[(4u*t)&255u]);\n"
    "    v5=cmul(sm[base+swz16(t+80u)],tw256[(5u*t)&255u]);  v6=cmul(sm[base+swz16(t+96u)],tw256[(6u*t)&255u]);\n"
    "    v7=cmul(sm[base+swz16(t+112u)],tw256[(7u*t)&255u]); v8=cmul(sm[base+swz16(t+128u)],tw256[(8u*t)&255u]);\n"
    "    v9=cmul(sm[base+swz16(t+144u)],tw256[(9u*t)&255u]); v10=cmul(sm[base+swz16(t+160u)],tw256[(10u*t)&255u]);\n"
    "    v11=cmul(sm[base+swz16(t+176u)],tw256[(11u*t)&255u]);v12=cmul(sm[base+swz16(t+192u)],tw256[(12u*t)&255u]);\n"
    "    v13=cmul(sm[base+swz16(t+208u)],tw256[(13u*t)&255u]);v14=cmul(sm[base+swz16(t+224u)],tw256[(14u*t)&255u]);\n"
    "    v15=cmul(sm[base+swz16(t+240u)],tw256[(15u*t)&255u]);\n"
    "    r16_f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    sm[base+swz16(t+0u)]=v0;   sm[base+swz16(t+16u)]=v1;  sm[base+swz16(t+32u)]=v2;  sm[base+swz16(t+48u)]=v3;\n"
    "    sm[base+swz16(t+64u)]=v4;  sm[base+swz16(t+80u)]=v5;  sm[base+swz16(t+96u)]=v6;  sm[base+swz16(t+112u)]=v7;\n"
    "    sm[base+swz16(t+128u)]=v8; sm[base+swz16(t+144u)]=v9; sm[base+swz16(t+160u)]=v10;sm[base+swz16(t+176u)]=v11;\n"
    "    sm[base+swz16(t+192u)]=v12;sm[base+swz16(t+208u)]=v13;sm[base+swz16(t+224u)]=v14;sm[base+swz16(t+240u)]=v15;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    device const float2 *Hb = Hf + (p.per_batch ? ulong(lb) * 257u : 0ul);\n"
    "    for (uint u = 0u; u < 8u; u++) {\n"
    "        uint k = t + u * 16u;\n"
    "        if (k == 0u) {\n"
    "            float2 z0 = sm[base + swz16(0u)];\n"
    "            float x0 = (z0.x + z0.y) * Hb[0].x, xm = (z0.x - z0.y) * Hb[256].x;\n"
    "            sm[base + swz16(0u)] = float2(0.5f * (x0 + xm), 0.5f * (x0 - xm));\n"
    "            float2 zm = sm[base + swz16(128u)];\n"
    "            sm[base + swz16(128u)] = cconj(cmul(cconj(zm), Hb[128]));\n"
    "        } else {\n"
    "            uint km = 256u - k;\n"
    "            float2 zk = sm[base + swz16(k)], zm = sm[base + swz16(km)];\n"
    "            float2 zc = cconj(zm), fe = 0.5f * (zk + zc), d = 0.5f * (zk - zc);\n"
    "            float2 wf = tw512[k], tw = cmul(wf, float2(d.y, -d.x));\n"
    "            float2 Yk = cmul(fe + tw, Hb[k]), Ym = cmul(cconj(fe - tw), Hb[km]);\n"
    "            float2 Ymc = cconj(Ym), Ye = 0.5f * (Yk + Ymc), Yo = 0.5f * (Yk - Ymc);\n"
    "            float2 to = cmul(cconj(wf), Yo), ito = float2(-to.y, to.x);\n"
    "            sm[base + swz16(k)] = Ye + ito;\n"
    "            sm[base + swz16(km)] = cconj(Ye - ito);\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    v0=sm[base+swz16(t+0u)];   v1=sm[base+swz16(t+16u)];  v2=sm[base+swz16(t+32u)];  v3=sm[base+swz16(t+48u)];\n"
    "    v4=sm[base+swz16(t+64u)];  v5=sm[base+swz16(t+80u)];  v6=sm[base+swz16(t+96u)];  v7=sm[base+swz16(t+112u)];\n"
    "    v8=sm[base+swz16(t+128u)]; v9=sm[base+swz16(t+144u)]; v10=sm[base+swz16(t+160u)];v11=sm[base+swz16(t+176u)];\n"
    "    v12=sm[base+swz16(t+192u)];v13=sm[base+swz16(t+208u)];v14=sm[base+swz16(t+224u)];v15=sm[base+swz16(t+240u)];\n"
    "    r16_i(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    sm[base+swz16(o0+0u)]=v0;  sm[base+swz16(o0+1u)]=v1;  sm[base+swz16(o0+2u)]=v2;  sm[base+swz16(o0+3u)]=v3;\n"
    "    sm[base+swz16(o0+4u)]=v4;  sm[base+swz16(o0+5u)]=v5;  sm[base+swz16(o0+6u)]=v6;  sm[base+swz16(o0+7u)]=v7;\n"
    "    sm[base+swz16(o0+8u)]=v8;  sm[base+swz16(o0+9u)]=v9;  sm[base+swz16(o0+10u)]=v10;sm[base+swz16(o0+11u)]=v11;\n"
    "    sm[base+swz16(o0+12u)]=v12;sm[base+swz16(o0+13u)]=v13;sm[base+swz16(o0+14u)]=v14;sm[base+swz16(o0+15u)]=v15;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    v0=sm[base+swz16(t)];\n"
    "    v1=cmul(sm[base+swz16(t+16u)],cconj(tw256[(1u*t)&255u]));  v2=cmul(sm[base+swz16(t+32u)],cconj(tw256[(2u*t)&255u]));\n"
    "    v3=cmul(sm[base+swz16(t+48u)],cconj(tw256[(3u*t)&255u]));  v4=cmul(sm[base+swz16(t+64u)],cconj(tw256[(4u*t)&255u]));\n"
    "    v5=cmul(sm[base+swz16(t+80u)],cconj(tw256[(5u*t)&255u]));  v6=cmul(sm[base+swz16(t+96u)],cconj(tw256[(6u*t)&255u]));\n"
    "    v7=cmul(sm[base+swz16(t+112u)],cconj(tw256[(7u*t)&255u])); v8=cmul(sm[base+swz16(t+128u)],cconj(tw256[(8u*t)&255u]));\n"
    "    v9=cmul(sm[base+swz16(t+144u)],cconj(tw256[(9u*t)&255u])); v10=cmul(sm[base+swz16(t+160u)],cconj(tw256[(10u*t)&255u]));\n"
    "    v11=cmul(sm[base+swz16(t+176u)],cconj(tw256[(11u*t)&255u]));v12=cmul(sm[base+swz16(t+192u)],cconj(tw256[(12u*t)&255u]));\n"
    "    v13=cmul(sm[base+swz16(t+208u)],cconj(tw256[(13u*t)&255u]));v14=cmul(sm[base+swz16(t+224u)],cconj(tw256[(14u*t)&255u]));\n"
    "    v15=cmul(sm[base+swz16(t+240u)],cconj(tw256[(15u*t)&255u]));\n"
    "    r16_i(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    if (!active) return;\n"
    "    device DspT *yb = y + ulong(b) * p.out_len;\n"
    "    const float sc = 1.0f / 256.0f;\n"
    "    const uint k1 = p.K - 1u;\n"
    "    #define ST_O512(u, V) { uint s0 = (t + (u)*16u) * 2u; float2 sv = (V) * sc; \\\n"
    "        if (s0 >= k1) { uint oi = out_base + (s0 - k1); if (oi < out_lim) st_t(yb, oi, sv.x); } \\\n"
    "        if (s0 + 1u >= k1) { uint oi = out_base + (s0 + 1u - k1); if (oi < out_lim) st_t(yb, oi, sv.y); } }\n"
    "    ST_O512(0,v0);  ST_O512(1,v1);  ST_O512(2,v2);  ST_O512(3,v3);\n"
    "    ST_O512(4,v4);  ST_O512(5,v5);  ST_O512(6,v6);  ST_O512(7,v7);\n"
    "    ST_O512(8,v8);  ST_O512(9,v9);  ST_O512(10,v10);ST_O512(11,v11);\n"
    "    ST_O512(12,v12);ST_O512(13,v13);ST_O512(14,v14);ST_O512(15,v15);\n"
    "    #undef ST_O512\n"
    "}\n"
    "\n"
    "// Zero-Materialization Single-Kernel Fused Overlap-Save (NFFT in 1024..8192, ZERO spills!)\n"
    "template<uint NFFT, uint T>\n"
    "static inline void ols_fused_impl(\n"
    "    device const DspT *x, device const float2 *Hf, device DspT *y,\n"
    "    device const float2 *twM, device const float2 *twN, constant FirP &p,\n"
    "    uint2 tgid, ushort tid, threadgroup float2 *sm)\n"
    "{\n"
    "    const uint M = NFFT >> 1;\n"
    "    uint blk = tgid.x, lb = tgid.y;\n"
    "    if (blk >= p.n_blocks || lb >= p.b_count) return;\n"
    "    uint b = p.b_start + lb;\n"
    "    uint out_off = (p.b_count == 1u) ? p.t_start : 0u;\n"
    "    uint out_lim = (p.b_count == 1u) ? p.t_end : p.out_len;\n"
    "    uint out_base = out_off + blk * p.hop;\n"
    "    if (out_base >= out_lim) return;\n"
    "    device const DspT *xb = x + ulong(b) * p.L;\n"
    "    int x_base = int(out_base) + int(p.n0) - int(p.K - 1u);\n"
    "    if (x_base >= 0 && x_base + int(NFFT) <= int(p.L)) {\n"
    "        uint xb0 = uint(x_base);\n"
    "        for (uint i = tid; i < M; i += T) {\n"
    "            sm[swz16(i)] = float2(ld_t(xb, xb0 + i * 2u), ld_t(xb, xb0 + i * 2u + 1u));\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = tid; i < M; i += T) {\n"
    "            int i0 = x_base + int(i * 2u);\n"
    "            float r0 = (i0 >= 0 && i0 < int(p.L)) ? ld_t(xb, uint(i0)) : 0.0f;\n"
    "            float r1 = (i0 + 1 >= 0 && i0 + 1 < int(p.L)) ? ld_t(xb, uint(i0 + 1)) : 0.0f;\n"
    "            sm[swz16(i)] = float2(r0, r1);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_sm<M, false>(sm, 0u, uint(tid), twM);\n"
    "    // In-place R2C unpack -> cmul Hf -> C2R pre-pack\n"
    "    device const float2 *Hb = Hf + (p.per_batch ? ulong(lb) * (M + 1u) : 0ul);\n"
    "    for (uint k = tid; k < (M >> 1); k += T) {\n"
    "        if (k == 0u) {\n"
    "            float2 z0 = sm[swz16(0u)];\n"
    "            float x0 = (z0.x + z0.y) * Hb[0].x;\n"
    "            float xm = (z0.x - z0.y) * Hb[M].x;\n"
    "            sm[swz16(0u)] = float2(0.5f * (x0 + xm), 0.5f * (x0 - xm));\n"
    "            float2 zm = sm[swz16(M >> 1)];\n"
    "            float2 Xm = cmul(cconj(zm), Hb[M >> 1]);\n"
    "            sm[swz16(M >> 1)] = cconj(Xm);\n"
    "        } else {\n"
    "            uint km = M - k;\n"
    "            float2 zk = sm[swz16(k)], zm = sm[swz16(km)];\n"
    "            float2 zc = cconj(zm), fe = 0.5f * (zk + zc), d = 0.5f * (zk - zc);\n"
    "            float2 wf = twN[k];\n"
    "            float2 tw = cmul(wf, float2(d.y, -d.x));\n"
    "            float2 Yk = cmul(fe + tw, Hb[k]);\n"
    "            float2 Ym = cmul(cconj(fe - tw), Hb[km]);\n"
    "            float2 Ymc = cconj(Ym), Ye = 0.5f * (Yk + Ymc), Yo = 0.5f * (Yk - Ymc);\n"
    "            float2 to = cmul(cconj(wf), Yo);\n"
    "            float2 ito = float2(-to.y, to.x);\n"
    "            sm[swz16(k)]  = Ye + ito;\n"
    "            sm[swz16(km)] = cconj(Ye - ito);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_sm<M, true>(sm, 0u, uint(tid), twM);\n"
    "    device DspT *yb = y + ulong(b) * p.out_len;\n"
    "    const float sc = 1.0f / float(M);\n"
    "    const uint k1 = p.K - 1u;\n"
    "    for (uint i = tid; i < M; i += T) {\n"
    "        float2 v = sm[swz16(i)] * sc;\n"
    "        uint s0 = i * 2u, s1 = s0 + 1u;\n"
    "        if (s0 >= k1) { uint oi = out_base + (s0 - k1); if (oi < out_lim) st_t(yb, oi, v.x); }\n"
    "        if (s1 >= k1) { uint oi = out_base + (s1 - k1); if (oi < out_lim) st_t(yb, oi, v.y); }\n"
    "    }\n"
    "}\n"
    "#define DEF_OLS(N, T) \\\n"
    "kernel void ols_fused_##N(device const DspT *x [[buffer(0)]], device const float2 *Hf [[buffer(1)]], \\\n"
    "    device DspT *y [[buffer(2)]], device const float2 *twM [[buffer(3)]], \\\n"
    "    device const float2 *twN [[buffer(4)]], constant FirP &p [[buffer(5)]], \\\n"
    "    uint2 g [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) { \\\n"
    "    threadgroup float2 sm[(N) >> 1]; ols_fused_impl<(N), (T)>(x, Hf, y, twM, twN, p, g, t, sm); }\n"
    "DEF_OLS(1024, 64)\n"
    "DEF_OLS(2048, 64)\n"
    "DEF_OLS(4096, 128)\n"
    "DEF_OLS(8192, 256)\n"
    "\n"
    "// Ultra-long FIR (K > 4096) glue kernels composing bm_gpu_fft!\n"
    "kernel void ols_long_pad_h(\n"
    "    device const DspT *h [[buffer(0)]], device float *hpad [[buffer(1)]],\n"
    "    constant FirP &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint i = gid.x, lb = gid.y;\n"
    "    uint hb_cnt = p.per_batch ? p.b_count : 1u;\n"
    "    if (i >= p.n_fft || lb >= hb_cnt) return;\n"
    "    uint b = p.per_batch ? (p.b_start + lb) : 0u;\n"
    "    hpad[ulong(lb) * p.n_fft + i] = (i < p.K) ? ld_t(h, ulong(b) * p.K + i) : 0.0f;\n"
    "}\n"
    "kernel void ols_long_gather_x(\n"
    "    device const DspT *x [[buffer(0)]], device float *xblk [[buffer(1)]],\n"
    "    constant FirP &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint s = gid.x, idx = gid.y;\n"
    "    uint total_blks = p.b_count * p.n_blocks;\n"
    "    if (s >= p.n_fft || idx >= total_blks) return;\n"
    "    uint lb = idx / p.n_blocks, blk = idx - lb * p.n_blocks;\n"
    "    uint b = p.b_start + lb;\n"
    "    uint out_off = (p.b_count == 1u) ? p.t_start : 0u;\n"
    "    int xi = int(out_off + blk * p.hop) + int(p.n0) - int(p.K - 1u) + int(s);\n"
    "    xblk[ulong(idx) * p.n_fft + s] = (xi >= 0 && xi < int(p.L)) ? ld_t(x, ulong(b) * p.L + uint(xi)) : 0.0f;\n"
    "}\n"
    "kernel void ols_long_cmul(\n"
    "    device float2 *Xf [[buffer(0)]], device const float2 *Hf [[buffer(1)]],\n"
    "    constant FirP &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint k_bins = (p.n_fft >> 1) + 1u;\n"
    "    uint k = gid.x, idx = gid.y;\n"
    "    uint total_blks = p.b_count * p.n_blocks;\n"
    "    if (k >= k_bins || idx >= total_blks) return;\n"
    "    uint lb = idx / p.n_blocks;\n"
    "    ulong xi = ulong(idx) * k_bins + k;\n"
    "    ulong hi = (p.per_batch ? ulong(lb) * k_bins : 0ul) + k;\n"
    "    Xf[xi] = cmul(Xf[xi], Hf[hi]);\n"
    "}\n"
    "kernel void ols_long_scatter_y(\n"
    "    device const float *yblk [[buffer(0)]], device DspT *y [[buffer(1)]],\n"
    "    constant FirP &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint j = gid.x, idx = gid.y;\n"
    "    uint total_blks = p.b_count * p.n_blocks;\n"
    "    if (j >= p.hop || idx >= total_blks) return;\n"
    "    uint lb = idx / p.n_blocks, blk = idx - lb * p.n_blocks;\n"
    "    uint b = p.b_start + lb;\n"
    "    uint out_off = (p.b_count == 1u) ? p.t_start : 0u;\n"
    "    uint out_lim = (p.b_count == 1u) ? p.t_end : p.out_len;\n"
    "    uint oi = out_off + blk * p.hop + j;\n"
    "    if (oi < out_lim) {\n"
    "        st_t(y, ulong(b) * p.out_len + oi, yblk[ulong(idx) * p.n_fft + (p.K - 1u) + j]);\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// MSL Source Part B: FP32-only Kernels (Casts, Biquad, STFT/ISTFT/Log-Mel, XCorr)
// ---------------------------------------------------------------------------

static const char dsp_msl_part3[] =
    "\n"
    "#if !DSP_IS_F16\n"
    "kernel void dsp_cast_f16_to_f32(\n"
    "    device const half *src [[buffer(0)]], device float *dst [[buffer(1)]],\n"
    "    constant uint &n [[buffer(2)]], uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid < n) dst[gid] = float(src[gid]);\n"
    "}\n"
    "kernel void dsp_cast_f32_to_f16(\n"
    "    device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],\n"
    "    constant uint &n [[buffer(2)]], uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid < n) dst[gid] = half(src[gid]);\n"
    "}\n"
    "\n"
    "// ================= PARALLEL AFFINE PREFIX-SCAN CASCADED BIQUAD =================\n"
    "struct BqTbl {\n"
    "    float b0[4], g1[4], g2[4], na1[4], na2[4];\n"
    "    float P[64];      // M^64 (8x8 lower-triangular)\n"
    "    float Pl[64];     // M^last_len\n"
    "    float Psb[64];    // (M^64)^64 = M^4096\n"
    "    float4 Hzir[128]; // [8][16] float4s (64-sample impulse table)\n"
    "};\n"
    "\n"
    "static inline void mv8_lt_tg(threadgroup const float *M, thread const float v[8], thread float out[8], uint D) {\n"
    "    for (uint r = 0u; r < D; r++) {\n"
    "        float s = 0.0f; uint rb = r * 8u, cmax = (r | 1u) + 1u;\n"
    "        for (uint c = 0u; c < cmax; c++) s = fma(M[rb + c], v[c], s);\n"
    "        out[r] = s;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Builds exact float32 BqTbl on GPU (8 threads/TG, ZERO register spills, Private-safe!)\n"
    "kernel void bq4_build_tables(\n"
    "    device const float *coeffs [[buffer(0)]], device BqTbl *tbls [[buffer(1)]],\n"
    "    constant BqP &p [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float shCur[64], shNxt[64];\n"
    "    uint cnt = p.per_batch ? p.b_count : 1u;\n"
    "    if (tgid >= cnt) return;\n"
    "    uint b = p.per_batch ? (p.b_start + tgid) : 0u;\n"
    "    device const float *cb = coeffs + (ulong(b) * p.S + p.s0) * 5u;\n"
    "    uint ns = p.ns, D = ns * 2u, d = uint(tid);\n"
    "    float b0[4]={1,1,1,1}, g1[4]={0,0,0,0}, g2[4]={0,0,0,0}, na1[4]={0,0,0,0}, na2[4]={0,0,0,0};\n"
    "    for (uint s = 0u; s < ns; s++) {\n"
    "        b0[s] = cb[s * 5u + 0u];\n"
    "        float a1 = cb[s * 5u + 3u], a2 = cb[s * 5u + 4u];\n"
    "        g1[s] = cb[s * 5u + 1u] - a1 * b0[s];\n"
    "        g2[s] = cb[s * 5u + 2u] - a2 * b0[s];\n"
    "        na1[s] = -a1; na2[s] = -a2;\n"
    "    }\n"
    "    device BqTbl &tb = tbls[tgid];\n"
    "    if (d < 4u) {\n"
    "        tb.b0[d]=b0[d]; tb.g1[d]=g1[d]; tb.g2[d]=g2[d]; tb.na1[d]=na1[d]; tb.na2[d]=na2[d];\n"
    "    }\n"
    "    for (uint r = 0u; r < 8u; r++) { shCur[r * 8u + d] = 0.0f; tb.Pl[r * 8u + d] = 0.0f; }\n"
    "    if (d < D) {\n"
    "        float w1[4]={0,0,0,0}, w2[4]={0,0,0,0};\n"
    "        if ((d & 1u) == 0u) w1[d >> 1] = 1.0f; else w2[d >> 1] = 1.0f;\n"
    "        for (uint t = 0u; t < 64u; t += 4u) {\n"
    "            float h4[4];\n"
    "            for (uint u = 0u; u < 4u; u++) {\n"
    "                float v = 0.0f;\n"
    "                for (uint s = 0u; s < ns; s++) {\n"
    "                    float yv = fma(b0[s], v, w1[s]);\n"
    "                    float nw1 = fma(na1[s], w1[s], fma(g1[s], v, w2[s]));\n"
    "                    w2[s] = fma(na2[s], w1[s], g2[s] * v);\n"
    "                    w1[s] = nw1; v = yv;\n"
    "                }\n"
    "                h4[u] = v;\n"
    "                if (t + u + 1u == p.last_len) {\n"
    "                    for (uint s = 0u; s < ns; s++) {\n"
    "                        tb.Pl[(2u * s + 0u) * 8u + d] = w1[s];\n"
    "                        tb.Pl[(2u * s + 1u) * 8u + d] = w2[s];\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            tb.Hzir[d * 16u + (t >> 2)] = float4(h4[0], h4[1], h4[2], h4[3]);\n"
    "        }\n"
    "        for (uint s = 0u; s < ns; s++) {\n"
    "            shCur[(2u * s + 0u) * 8u + d] = w1[s];\n"
    "            shCur[(2u * s + 1u) * 8u + d] = w2[s];\n"
    "        }\n"
    "    } else {\n"
    "        for (uint q = 0u; q < 16u; q++) tb.Hzir[d * 16u + q] = float4(0.0f);\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint c = 0u; c < 8u; c++) tb.P[d * 8u + c] = shCur[d * 8u + c];\n"
    "    // Parallel Psb = P^64 via 6 squarings (thread d owns row d!)\n"
    "    for (uint sq = 0u; sq < 6u; sq++) {\n"
    "        float row[8] = {0,0,0,0,0,0,0,0};\n"
    "        if (d < D) {\n"
    "            uint cmax = (d | 1u) + 1u;\n"
    "            for (uint k = 0u; k < cmax; k++) {\n"
    "                float aik = shCur[d * 8u + k];\n"
    "                if (aik == 0.0f) continue;\n"
    "                uint kmax = (k | 1u) + 1u;\n"
    "                for (uint j = 0u; j < kmax; j++) row[j] = fma(aik, shCur[k * 8u + j], row[j]);\n"
    "            }\n"
    "        }\n"
    "        for (uint j = 0u; j < 8u; j++) shNxt[d * 8u + j] = row[j];\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint j = 0u; j < 8u; j++) shCur[d * 8u + j] = shNxt[d * 8u + j];\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint j = 0u; j < 8u; j++) tb.Psb[d * 8u + j] = shCur[d * 8u + j];\n"
    "}\n"
    "\n"
    "// Pass 1: 128T (4 simdgroups, 8 KiB smem via 4x16 sub-chunk transpose -> 4x occupancy!)\n"
    "kernel void bq4_pass1_64(\n"
    "    device const float *x [[buffer(0)]], device float *y0 [[buffer(1)]],\n"
    "    device float *z_blk [[buffer(2)]], device const BqTbl *tbls [[buffer(3)]],\n"
    "    constant BqP &p [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float sm[4u * 32u * 16u];\n"
    "    uint lb = tgid.y;\n"
    "    if (lb >= p.b_count) return;\n"
    "    uint sg = uint(tid) >> 5, ln = uint(tid) & 31u;\n"
    "    uint blk0 = (tgid.x * 4u + sg) * 32u;\n"
    "    if (blk0 >= p.n_blocks) return;\n"
    "    uint base = blk0 * 64u;\n"
    "    uint b = p.b_start + lb;\n"
    "    device const float *xb = x + ulong(b) * p.L;\n"
    "    device float *yb = y0 + ulong(b) * p.L;\n"
    "    threadgroup float *sms = sm + sg * 512u;\n"
    "    uint blk = blk0 + ln;\n"
    "    uint len = (blk < p.n_blocks) ? min(64u, p.L - blk * 64u) : 0u;\n"
    "    device const BqTbl &tb = tbls[p.per_batch ? lb : 0u];\n"
    "    float w1_0=0,w2_0=0, w1_1=0,w2_1=0, w1_2=0,w2_2=0, w1_3=0,w2_3=0;\n"
    "    float b00=tb.b0[0],g10=tb.g1[0],g20=tb.g2[0],a10=tb.na1[0],a20=tb.na2[0];\n"
    "    float b01=tb.b0[1],g11=tb.g1[1],g21=tb.g2[1],a11=tb.na1[1],a21=tb.na2[1];\n"
    "    float b02=tb.b0[2],g12=tb.g1[2],g22=tb.g2[2],a12=tb.na1[2],a22=tb.na2[2];\n"
    "    float b03=tb.b0[3],g13=tb.g1[3],g23=tb.g2[3],a13=tb.na1[3],a23=tb.na2[3];\n"
    "    uint ns = p.ns;\n"
    "    bool fast_x = (base + 2048u <= p.L && ((ulong(xb + base) & 15ul) == 0ul));\n"
    "    bool fast_y = (base + 2048u <= p.L && ((ulong(yb + base) & 15ul) == 0ul));\n"
    "    uint l_row = ln * 16u, l_xo = ln & 15u;\n"
    "    for (uint sub = 0u; sub < 4u; sub++) {\n"
    "        uint sub_off = sub * 16u;\n"
    "        if (fast_x) {\n"
    "            uint c4 = ln & 3u, pos = c4 * 4u;\n"
    "            for (uint u = 0u; u < 4u; u++) {\n"
    "                uint bl = u * 8u + (ln >> 2);\n"
    "                float4 v = *reinterpret_cast<device const float4 *>(xb + base + bl * 64u + sub_off + pos);\n"
    "                uint xo = bl & 15u, row = bl * 16u;\n"
    "                sms[row + ((pos + 0u) ^ xo)] = v.x; sms[row + ((pos + 1u) ^ xo)] = v.y;\n"
    "                sms[row + ((pos + 2u) ^ xo)] = v.z; sms[row + ((pos + 3u) ^ xo)] = v.w;\n"
    "            }\n"
    "        } else {\n"
    "            for (uint i = ln; i < 512u; i += 32u) {\n"
    "                uint bl = i >> 4, pos = i & 15u, gi = base + bl * 64u + sub_off + pos;\n"
    "                sms[bl * 16u + (pos ^ (bl & 15u))] = (gi < p.L) ? xb[gi] : 0.0f;\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sub_off < len) {\n"
    "            uint slen = min(16u, len - sub_off);\n"
    "            for (uint i = 0u; i < slen; i++) {\n"
    "                uint si = l_row + (i ^ l_xo);\n"
    "                float v = sms[si];\n"
    "                { float y=fma(b00,v,w1_0); float t=fma(a10,w1_0,fma(g10,v,w2_0)); w2_0=fma(a20,w1_0,g20*v); w1_0=t; v=y; }\n"
    "                if (ns > 1u) { float y=fma(b01,v,w1_1); float t=fma(a11,w1_1,fma(g11,v,w2_1)); w2_1=fma(a21,w1_1,g21*v); w1_1=t; v=y; }\n"
    "                if (ns > 2u) { float y=fma(b02,v,w1_2); float t=fma(a12,w1_2,fma(g12,v,w2_2)); w2_2=fma(a22,w1_2,g22*v); w1_2=t; v=y; }\n"
    "                if (ns > 3u) { float y=fma(b03,v,w1_3); float t=fma(a13,w1_3,fma(g13,v,w2_3)); w2_3=fma(a23,w1_3,g23*v); w1_3=t; v=y; }\n"
    "                sms[si] = v;\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (fast_y) {\n"
    "            uint c4 = ln & 3u, pos = c4 * 4u;\n"
    "            for (uint u = 0u; u < 4u; u++) {\n"
    "                uint bl = u * 8u + (ln >> 2), xo = bl & 15u, row = bl * 16u;\n"
    "                *reinterpret_cast<device float4 *>(yb + base + bl * 64u + sub_off + pos) =\n"
    "                    float4(sms[row+((pos+0u)^xo)], sms[row+((pos+1u)^xo)], sms[row+((pos+2u)^xo)], sms[row+((pos+3u)^xo)]);\n"
    "            }\n"
    "        } else {\n"
    "            for (uint i = ln; i < 512u; i += 32u) {\n"
    "                uint bl = i >> 4, pos = i & 15u, gi = base + bl * 64u + sub_off + pos;\n"
    "                if (gi < p.L) yb[gi] = sms[bl * 16u + (pos ^ (bl & 15u))];\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (blk < p.n_blocks) {\n"
    "        device float *zo = z_blk + (ulong(lb) * p.n_blocks + blk) * 8u;\n"
    "        zo[0]=w1_0; zo[1]=w2_0; zo[2]=w1_1; zo[3]=w2_1; zo[4]=w1_2; zo[5]=w2_2; zo[6]=w1_3; zo[7]=w2_3;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Pass 2 L1: 64T/TG with shP[64] cached in threadgroup RAM (0 repeated device reads!)\n"
    "kernel void bq4_scan_l1(\n"
    "    device const float *z_blk [[buffer(0)]], device float *sb_z [[buffer(1)]],\n"
    "    device const BqTbl *tbls [[buffer(2)]], constant BqP &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float shP[64];\n"
    "    uint lb = tgid.y;\n"
    "    if (lb >= p.b_count) return;\n"
    "    device const BqTbl &tb = tbls[p.per_batch ? lb : 0u];\n"
    "    shP[tid] = tb.P[tid];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint sb = tgid.x * 64u + uint(tid);\n"
    "    if (sb >= p.n_sb) return;\n"
    "    uint k0 = sb * 64u, k1 = min(k0 + 64u, p.n_blocks), D = p.ns * 2u;\n"
    "    float st[8] = {0,0,0,0,0,0,0,0}, nxt[8];\n"
    "    device const float *zb = z_blk + ulong(lb) * p.n_blocks * 8u;\n"
    "    for (uint k = k0; k < k1; k++) {\n"
    "        mv8_lt_tg(shP, st, nxt, D);\n"
    "        device const float *zk = zb + ulong(k) * 8u;\n"
    "        for (uint i = 0u; i < D; i++) st[i] = nxt[i] + zk[i];\n"
    "    }\n"
    "    device float *so = sb_z + (ulong(lb) * p.n_sb + sb) * 8u;\n"
    "    for (uint i = 0u; i < 8u; i++) so[i] = st[i];\n"
    "}\n"
    "\n"
    "// Pass 2 L2: 8-thread simd_shuffle row-parallel scan (16 regs/T, ZERO spills, ZERO smem!)\n"
    "kernel void bq4_scan_l2_par(\n"
    "    device const float *sb_z [[buffer(0)]], device const float *state_in [[buffer(1)]],\n"
    "    device float *sb_in [[buffer(2)]], device const BqTbl *tbls [[buffer(3)]],\n"
    "    constant BqP &p [[buffer(4)]],\n"
    "    uint lb [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (lb >= p.b_count) return;\n"
    "    uint b = p.b_start + lb, r = uint(tid), D = p.ns * 2u;\n"
    "    device const BqTbl &tb = tbls[p.per_batch ? lb : 0u];\n"
    "    device const float *pr = tb.Psb + r * 8u;\n"
    "    float p0=pr[0], p1=pr[1], p2=pr[2], p3=pr[3], p4=pr[4], p5=pr[5], p6=pr[6], p7=pr[7];\n"
    "    float sr = 0.0f;\n"
    "    if (p.has_state_in != 0u && r < D) {\n"
    "        sr = state_in[(ulong(b) * p.S + p.s0) * 2u + r];\n"
    "    }\n"
    "    device const float *zb = sb_z + ulong(lb) * p.n_sb * 8u;\n"
    "    device float *ob = sb_in + ulong(lb) * p.n_sb * 8u;\n"
    "    for (uint sb = 0u; sb < p.n_sb; sb++) {\n"
    "        ob[ulong(sb) * 8u + r] = sr;\n"
    "        float s0 = simd_shuffle(sr, 0), s1 = simd_shuffle(sr, 1);\n"
    "        float s2 = simd_shuffle(sr, 2), s3 = simd_shuffle(sr, 3);\n"
    "        float s4 = simd_shuffle(sr, 4), s5 = simd_shuffle(sr, 5);\n"
    "        float s6 = simd_shuffle(sr, 6), s7 = simd_shuffle(sr, 7);\n"
    "        float acc = zb[ulong(sb) * 8u + r];\n"
    "        acc = fma(p0, s0, fma(p1, s1, fma(p2, s2, fma(p3, s3, fma(p4, s4, fma(p5, s5, fma(p6, s6, fma(p7, s7, acc))))))));\n"
    "        sr = (r < D) ? acc : 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Pass 2 L3: 64T/TG with shP & shPl in threadgroup RAM + exact state_out!\n"
    "kernel void bq4_scan_l3(\n"
    "    device const float *z_blk [[buffer(0)]], device const float *sb_in [[buffer(1)]],\n"
    "    device float *s_in [[buffer(2)]], device float *state_out [[buffer(3)]],\n"
    "    device const BqTbl *tbls [[buffer(4)]], constant BqP &p [[buffer(5)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float shP[64], shPl[64];\n"
    "    uint lb = tgid.y;\n"
    "    if (lb >= p.b_count) return;\n"
    "    device const BqTbl &tb = tbls[p.per_batch ? lb : 0u];\n"
    "    shP[tid] = tb.P[tid];\n"
    "    shPl[tid] = tb.Pl[tid];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint sb = tgid.x * 64u + uint(tid);\n"
    "    if (sb >= p.n_sb) return;\n"
    "    uint b = p.b_start + lb;\n"
    "    uint k0 = sb * 64u, k1 = min(k0 + 64u, p.n_blocks), D = p.ns * 2u;\n"
    "    float st[8], nxt[8];\n"
    "    device const float *si = sb_in + (ulong(lb) * p.n_sb + sb) * 8u;\n"
    "    for (uint i = 0u; i < 8u; i++) st[i] = si[i];\n"
    "    device const float *zb = z_blk + ulong(lb) * p.n_blocks * 8u;\n"
    "    device float *ob = s_in + ulong(lb) * p.n_blocks * 8u;\n"
    "    for (uint k = k0; k < k1; k++) {\n"
    "        device float *o = ob + ulong(k) * 8u;\n"
    "        for (uint i = 0u; i < 8u; i++) o[i] = st[i];\n"
    "        threadgroup const float *M = (k + 1u == p.n_blocks) ? shPl : shP;\n"
    "        mv8_lt_tg(M, st, nxt, D);\n"
    "        device const float *zk = zb + ulong(k) * 8u;\n"
    "        for (uint i = 0u; i < D; i++) st[i] = nxt[i] + zk[i];\n"
    "    }\n"
    "    if (p.has_state_out != 0u && k1 == p.n_blocks) {\n"
    "        for (uint s = 0u; s < p.ns; s++) {\n"
    "            ulong so_idx = (ulong(b) * p.S + (p.s0 + s)) * 2u;\n"
    "            state_out[so_idx + 0u] = st[2u * s + 0u];\n"
    "            state_out[so_idx + 1u] = st[2u * s + 1u];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Pass 3: Zero-Recurrence 100% Coalesced float4 ZIR Correction\n"
    "kernel void bq4_pass3_zir64(\n"
    "    device float *y [[buffer(0)]], device const float *s_in [[buffer(1)]],\n"
    "    device const BqTbl *tbls [[buffer(2)]], constant BqP &p [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint i4_g = gid.x, lb = gid.y;\n"
    "    uint pos4 = i4_g & 15u, blk = i4_g >> 4;\n"
    "    if (blk >= p.n_blocks || lb >= p.b_count) return;\n"
    "    uint b = p.b_start + lb;\n"
    "    device const BqTbl &tb = tbls[p.per_batch ? lb : 0u];\n"
    "    device const float *s = s_in + (ulong(lb) * p.n_blocks + blk) * 8u;\n"
    "    float4 s0 = *reinterpret_cast<device const float4 *>(s);\n"
    "    float4 s1 = *reinterpret_cast<device const float4 *>(s + 4u);\n"
    "    float4 dy = s0.x * tb.Hzir[0u * 16u + pos4];\n"
    "    dy = fma(s0.y, tb.Hzir[1u * 16u + pos4], dy);\n"
    "    if (p.ns > 1u) { dy = fma(s0.z, tb.Hzir[2u * 16u + pos4], dy); dy = fma(s0.w, tb.Hzir[3u * 16u + pos4], dy); }\n"
    "    if (p.ns > 2u) { dy = fma(s1.x, tb.Hzir[4u * 16u + pos4], dy); dy = fma(s1.y, tb.Hzir[5u * 16u + pos4], dy); }\n"
    "    if (p.ns > 3u) { dy = fma(s1.z, tb.Hzir[6u * 16u + pos4], dy); dy = fma(s1.w, tb.Hzir[7u * 16u + pos4], dy); }\n"
    "    uint gi = i4_g * 4u;\n"
    "    device float *yb = y + ulong(b) * p.L;\n"
    "    if (gi + 3u < p.L && ((ulong(yb + gi) & 15ul) == 0ul)) {\n"
    "        device float4 *y4 = reinterpret_cast<device float4 *>(yb + gi);\n"
    "        *y4 = *y4 + dy;\n"
    "    } else {\n"
    "        if (gi < p.L) yb[gi] += dy.x;\n"
    "        if (gi + 1u < p.L) yb[gi + 1u] += dy.y;\n"
    "        if (gi + 2u < p.L) yb[gi + 2u] += dy.z;\n"
    "        if (gi + 3u < p.L) yb[gi + 3u] += dy.w;\n"
    "    }\n"
    "}\n";

static const char dsp_msl_part4[] =
    "\n"
    "// ================= DAZ-PROOF <= 1 ULP LOG / LOG10 =================\n"
    "static inline void dsp_log_parts(float x, thread float &s_out, thread float &lo_out) {\n"
    "    uint xi = as_type<uint>(x);\n"
    "    int e_bias = 0;\n"
    "    if (xi < 0x00800000u) {\n"
    "        uint shift = clz(xi) - 8u;\n"
    "        xi = ((xi << shift) & 0x007fffffu) | 0x3f800000u;\n"
    "        e_bias = -126 - int(shift);\n"
    "    }\n"
    "    uint tmp = xi - 0x3f3504f3u;\n"
    "    int e = (as_type<int>(tmp) >> 23) + e_bias;\n"
    "    float m = as_type<float>((tmp & 0x007fffffu) + 0x3f3504f3u);\n"
    "    float r = m - 1.0f, r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;\n"
    "    float p0 = fma(0x1.555548p-2f, r, -0x1.fffffep-2f);\n"
    "    float p1 = fma(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);\n"
    "    float p2 = fma(0x1.22463ep-3f, r, -0x1.548f8cp-3f);\n"
    "    float p3 = fma(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);\n"
    "    float poly = r2 * fma(r8, -0x1.4a4e3cp-4f, fma(r4, fma(r2, p3, p2), fma(r2, p1, p0)));\n"
    "    float ef = float(e);\n"
    "    float lo = fma(ef, 1.428606765330187045e-6f, poly);\n"
    "    float a = ef * 0.693145751953125f;\n"
    "    float s = a + r, v = s - a;\n"
    "    s_out = s;\n"
    "    lo_out = ((a - (s - v)) + (r - v)) + lo;\n"
    "}\n"
    "static inline float dsp_log_safe(float x, uint is_log10) {\n"
    "    uint xi = as_type<uint>(x);\n"
    "    if (xi == 0u) return -INFINITY;\n"
    "    if ((xi & 0x7fffffffu) > 0x7f800000u) return x;\n"
    "    if (xi == 0x7f800000u) return INFINITY;\n"
    "    float s, lo;\n"
    "    dsp_log_parts(x, s, lo);\n"
    "    if (is_log10 == 0u) return s + lo;\n"
    "    const float k_hi = 0x1.bcb7b2p-2f, k_lo = -0x1.5b235ep-27f;\n"
    "    float ph = s * k_hi;\n"
    "    float pe = fma(s, k_hi, -ph);\n"
    "    float pl = fma(lo, k_hi, fma(s, k_lo, pe));\n"
    "    return ph + pl;\n"
    "}\n"
    "\n"
    "// ================= FUSED STFT, ISTFT, & WHISPER LOG-MEL =================\n"
    "kernel void dsp_build_win(\n"
    "    device float *win [[buffer(0)]], constant StftP &p [[buffer(1)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid >= p.n_fft) return;\n"
    "    uint pad = (p.n_fft - p.win_len) >> 1;\n"
    "    if (gid < pad || gid >= pad + p.win_len) { win[gid] = 0.0f; return; }\n"
    "    uint i = gid - pad;\n"
    "    float v = 1.0f;\n"
    "    if (p.win_kind == 1u) v = 0.5f - 0.5f * cos(6.2831853071795864769f * float(i) / float(p.win_len));\n"
    "    else if (p.win_kind == 2u) v = 0.54f - 0.46f * cos(6.2831853071795864769f * float(i) / float(p.win_len));\n"
    "    win[gid] = v;\n"
    "}\n"
    "\n"
    "static inline int dsp_reflect(int idx, int L) {\n"
    "    if (L <= 1) return 0;\n"
    "    while (idx < 0 || idx >= L) {\n"
    "        if (idx < 0) idx = -idx;\n"
    "        if (idx >= L) idx = 2 * (L - 1) - idx;\n"
    "    }\n"
    "    return idx;\n"
    "}\n"
    "static inline float stft_sample(device const float *xb, int L, int base, uint n, uint cpad) {\n"
    "    int i = base + int(n);\n"
    "    if (i >= 0 && i < L) return xb[uint(i)];\n"
    "    if (cpad == 2u) return xb[uint(dsp_reflect(i, L))];\n"
    "    return 0.0f;\n"
    "}\n"
    "\n"
    "// Generic fused STFT -> complex [B*F, N/2+1] OR padded power [f_count, k_pad]\n"
    "template<uint NFFT, uint T, uint KFR>\n"
    "static inline void stft_fused_impl(\n"
    "    device const float *x, device const float *win, device float2 *spec_out,\n"
    "    device float *pwr_out, device const float2 *twM, device const float2 *twN,\n"
    "    constant StftP &p, uint tgid, ushort tid, threadgroup float2 *sm)\n"
    "{\n"
    "    const uint M = NFFT >> 1;\n"
    "    uint lf = uint(tid) / T, t = uint(tid) - lf * T;\n"
    "    uint loc_f = tgid * KFR + lf;\n"
    "    bool active = (loc_f < p.f_count);\n"
    "    uint base = lf * M;\n"
    "    if (active) {\n"
    "        uint gf = p.f_start + loc_f;\n"
    "        uint b = gf / p.n_frames, f = gf - b * p.n_frames;\n"
    "        device const float *xb = x + ulong(b) * p.L;\n"
    "        int pad = (p.center_pad == 0u) ? 0 : int(M);\n"
    "        int xbase = int(f * p.hop) - pad;\n"
    "        bool fast_in = (xbase >= 0 && xbase + int(NFFT) <= int(p.L));\n"
    "        for (uint i = t; i < M; i += T) {\n"
    "            uint n0 = i * 2u, n1 = n0 + 1u;\n"
    "            float s0 = fast_in ? xb[uint(xbase) + n0] : stft_sample(xb, int(p.L), xbase, n0, p.center_pad);\n"
    "            float s1 = fast_in ? xb[uint(xbase) + n1] : stft_sample(xb, int(p.L), xbase, n1, p.center_pad);\n"
    "            sm[base + swz16(i)] = float2(s0 * win[n0], s1 * win[n1]);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = t; i < M; i += T) sm[base + swz16(i)] = float2(0.0f);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_sm<M, false>(sm, base, t, twM);\n"
    "    if (!active) return;\n"
    "    if (p.write_power == 0u) {\n"
    "        uint gf = p.f_start + loc_f;\n"
    "        device float2 *so = spec_out + ulong(gf) * (M + 1u);\n"
    "        for (uint k = t; k < (M >> 1); k += T) {\n"
    "            if (k == 0u) {\n"
    "                float2 z0 = sm[base + swz16(0u)];\n"
    "                so[0] = float2(z0.x + z0.y, 0.0f);\n"
    "                so[M] = float2(z0.x - z0.y, 0.0f);\n"
    "                float2 zm = sm[base + swz16(M >> 1)];\n"
    "                so[M >> 1] = float2(zm.x, -zm.y);\n"
    "            } else {\n"
    "                uint km = M - k;\n"
    "                float2 zk = sm[base + swz16(k)], zm = sm[base + swz16(km)];\n"
    "                float2 zc = cconj(zm), fe = 0.5f * (zk + zc), d = 0.5f * (zk - zc);\n"
    "                float2 tw = cmul(twN[k], float2(d.y, -d.x));\n"
    "                so[k] = fe + tw;\n"
    "                so[km] = cconj(fe - tw);\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        device float *po = pwr_out + ulong(loc_f) * p.k_pad;\n"
    "        for (uint k = t; k < (M >> 1); k += T) {\n"
    "            if (k == 0u) {\n"
    "                float2 z0 = sm[base + swz16(0u)];\n"
    "                float x0 = z0.x + z0.y, xm = z0.x - z0.y;\n"
    "                po[0] = x0 * x0; po[M] = xm * xm;\n"
    "                float2 zm = sm[base + swz16(M >> 1)];\n"
    "                po[M >> 1] = dot(zm, zm);\n"
    "                for (uint z = M + 1u; z < p.k_pad; z++) po[z] = 0.0f;\n"
    "            } else {\n"
    "                uint km = M - k;\n"
    "                float2 zk = sm[base + swz16(k)], zm = sm[base + swz16(km)];\n"
    "                float2 zc = cconj(zm), fe = 0.5f * (zk + zc), d = 0.5f * (zk - zc);\n"
    "                float2 tw = cmul(twN[k], float2(d.y, -d.x));\n"
    "                float2 Xk = fe + tw, Xm = fe - tw;\n"
    "                po[k] = dot(Xk, Xk);\n"
    "                po[km] = dot(Xm, Xm);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "#define DEF_STFT(N, T, KFR) \\\n"
    "kernel void stft_##N(device const float *x [[buffer(0)]], device const float *win [[buffer(1)]], \\\n"
    "    device float2 *spec [[buffer(2)]], device float *pwr [[buffer(3)]], \\\n"
    "    device const float2 *twM [[buffer(4)]], device const float2 *twN [[buffer(5)]], \\\n"
    "    constant StftP &p [[buffer(6)]], uint g [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) { \\\n"
    "    threadgroup float2 sm[((N) >> 1) * (KFR)]; stft_fused_impl<(N), (T), (KFR)>(x, win, spec, pwr, twM, twN, p, g, t, sm); }\n"
    "DEF_STFT(64, 4, 16)\n"
    "DEF_STFT(128, 8, 16)\n"
    "DEF_STFT(256, 8, 16)\n"
    "DEF_STFT(1024, 64, 4)\n"
    "DEF_STFT(2048, 64, 2)\n"
    "DEF_STFT(4096, 128, 1)\n"
    "\n"
    "// Ultra-fast Whisper 512-pt STFT (16T/frame, 8 frames/TG, ONLY simdgroup_barriers!)\n"
    "kernel void stft_512(\n"
    "    device const float *x [[buffer(0)]], device const float *win [[buffer(1)]],\n"
    "    device float2 *spec [[buffer(2)]], device float *pwr [[buffer(3)]],\n"
    "    device const float2 *tw256 [[buffer(4)]], device const float2 *tw512 [[buffer(5)]],\n"
    "    constant StftP &p [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float2 sm[8u * 256u];\n"
    "    uint lf = uint(tid) >> 4, t = uint(tid) & 15u;\n"
    "    uint loc_f = tgid * 8u + lf;\n"
    "    bool active = (loc_f < p.f_count);\n"
    "    uint gf = active ? (p.f_start + loc_f) : 0u;\n"
    "    uint b = gf / p.n_frames, f = gf - b * p.n_frames;\n"
    "    device const float *xb = x + ulong(b) * p.L;\n"
    "    int pad = (p.center_pad == 0u) ? 0 : 256;\n"
    "    int xbase = int(f * p.hop) - pad;\n"
    "    bool fast_in = (xbase >= 0 && xbase + 512 <= int(p.L));\n"
    "    uint base = lf * 256u;\n"
    "    #define LD512(u) (!active ? float2(0.0f) : (fast_in ? float2(xb[uint(xbase)+(t+(u)*16u)*2u]*win[(t+(u)*16u)*2u], xb[uint(xbase)+(t+(u)*16u)*2u+1u]*win[(t+(u)*16u)*2u+1u]) \\\n"
    "                              : float2(stft_sample(xb,int(p.L),xbase,(t+(u)*16u)*2u,p.center_pad)*win[(t+(u)*16u)*2u], stft_sample(xb,int(p.L),xbase,(t+(u)*16u)*2u+1u,p.center_pad)*win[(t+(u)*16u)*2u+1u])))\n"
    "    float2 v0=LD512(0),v1=LD512(1),v2=LD512(2),v3=LD512(3),v4=LD512(4),v5=LD512(5),v6=LD512(6),v7=LD512(7);\n"
    "    float2 v8=LD512(8),v9=LD512(9),v10=LD512(10),v11=LD512(11),v12=LD512(12),v13=LD512(13),v14=LD512(14),v15=LD512(15);\n"
    "    #undef LD512\n"
    "    r16_f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    uint o0 = t * 16u;\n"
    "    sm[base+swz16(o0+0u)]=v0;  sm[base+swz16(o0+1u)]=v1;  sm[base+swz16(o0+2u)]=v2;  sm[base+swz16(o0+3u)]=v3;\n"
    "    sm[base+swz16(o0+4u)]=v4;  sm[base+swz16(o0+5u)]=v5;  sm[base+swz16(o0+6u)]=v6;  sm[base+swz16(o0+7u)]=v7;\n"
    "    sm[base+swz16(o0+8u)]=v8;  sm[base+swz16(o0+9u)]=v9;  sm[base+swz16(o0+10u)]=v10;sm[base+swz16(o0+11u)]=v11;\n"
    "    sm[base+swz16(o0+12u)]=v12;sm[base+swz16(o0+13u)]=v13;sm[base+swz16(o0+14u)]=v14;sm[base+swz16(o0+15u)]=v15;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    v0=sm[base+swz16(t)];\n"
    "    v1=cmul(sm[base+swz16(t+16u)],tw256[(1u*t)&255u]);  v2=cmul(sm[base+swz16(t+32u)],tw256[(2u*t)&255u]);\n"
    "    v3=cmul(sm[base+swz16(t+48u)],tw256[(3u*t)&255u]);  v4=cmul(sm[base+swz16(t+64u)],tw256[(4u*t)&255u]);\n"
    "    v5=cmul(sm[base+swz16(t+80u)],tw256[(5u*t)&255u]);  v6=cmul(sm[base+swz16(t+96u)],tw256[(6u*t)&255u]);\n"
    "    v7=cmul(sm[base+swz16(t+112u)],tw256[(7u*t)&255u]); v8=cmul(sm[base+swz16(t+128u)],tw256[(8u*t)&255u]);\n"
    "    v9=cmul(sm[base+swz16(t+144u)],tw256[(9u*t)&255u]); v10=cmul(sm[base+swz16(t+160u)],tw256[(10u*t)&255u]);\n"
    "    v11=cmul(sm[base+swz16(t+176u)],tw256[(11u*t)&255u]);v12=cmul(sm[base+swz16(t+192u)],tw256[(12u*t)&255u]);\n"
    "    v13=cmul(sm[base+swz16(t+208u)],tw256[(13u*t)&255u]);v14=cmul(sm[base+swz16(t+224u)],tw256[(14u*t)&255u]);\n"
    "    v15=cmul(sm[base+swz16(t+240u)],tw256[(15u*t)&255u]);\n"
    "    r16_f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    sm[base+swz16(t+0u)]=v0;   sm[base+swz16(t+16u)]=v1;  sm[base+swz16(t+32u)]=v2;  sm[base+swz16(t+48u)]=v3;\n"
    "    sm[base+swz16(t+64u)]=v4;  sm[base+swz16(t+80u)]=v5;  sm[base+swz16(t+96u)]=v6;  sm[base+swz16(t+112u)]=v7;\n"
    "    sm[base+swz16(t+128u)]=v8; sm[base+swz16(t+144u)]=v9; sm[base+swz16(t+160u)]=v10;sm[base+swz16(t+176u)]=v11;\n"
    "    sm[base+swz16(t+192u)]=v12;sm[base+swz16(t+208u)]=v13;sm[base+swz16(t+224u)]=v14;sm[base+swz16(t+240u)]=v15;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (!active) return;\n"
    "    if (p.write_power == 0u) {\n"
    "        device float2 *so = spec + ulong(gf) * 257u;\n"
    "        for (uint u = 0u; u < 8u; u++) {\n"
    "            uint k = t + u * 16u;\n"
    "            if (k == 0u) {\n"
    "                float2 z0 = sm[base + swz16(0u)];\n"
    "                so[0] = float2(z0.x + z0.y, 0.0f); so[256] = float2(z0.x - z0.y, 0.0f);\n"
    "                float2 zm = sm[base + swz16(128u)]; so[128] = float2(zm.x, -zm.y);\n"
    "            } else {\n"
    "                uint km = 256u - k;\n"
    "                float2 zk = sm[base+swz16(k)], zm = sm[base+swz16(km)];\n"
    "                float2 zc = cconj(zm), fe = 0.5f*(zk+zc), d = 0.5f*(zk-zc);\n"
    "                float2 tw = cmul(tw512[k], float2(d.y, -d.x));\n"
    "                so[k] = fe + tw; so[km] = cconj(fe - tw);\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        device float *po = pwr + ulong(loc_f) * p.k_pad;\n"
    "        for (uint u = 0u; u < 8u; u++) {\n"
    "            uint k = t + u * 16u;\n"
    "            if (k == 0u) {\n"
    "                float2 z0 = sm[base + swz16(0u)];\n"
    "                float x0 = z0.x + z0.y, xm = z0.x - z0.y;\n"
    "                po[0] = x0 * x0; po[256] = xm * xm;\n"
    "                float2 zm = sm[base + swz16(128u)]; po[128] = dot(zm, zm);\n"
    "                for (uint z = 257u; z < p.k_pad; z++) po[z] = 0.0f;\n"
    "            } else {\n"
    "                uint km = 256u - k;\n"
    "                float2 zk = sm[base+swz16(k)], zm = sm[base+swz16(km)];\n"
    "                float2 zc = cconj(zm), fe = 0.5f*(zk+zc), d = 0.5f*(zk-zc);\n"
    "                float2 tw = cmul(tw512[k], float2(d.y, -d.x));\n"
    "                float2 Xk = fe + tw, Xm = fe - tw;\n"
    "                po[k] = dot(Xk, Xk); po[km] = dot(Xm, Xm);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Transpose + zero-pad mel[n_mels, K] -> MelT[k_pad, n_pad] on GPU\n"
    "kernel void mel_transpose_pad(\n"
    "    device const float *mel [[buffer(0)]], device float *melT [[buffer(1)]],\n"
    "    constant StftP &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint n = gid.x, k = gid.y;\n"
    "    if (n >= p.n_pad || k >= p.k_pad) return;\n"
    "    uint K = (p.n_fft >> 1) + 1u;\n"
    "    melT[ulong(k) * p.n_pad + n] = (n < p.n_mels && k < K) ? mel[ulong(n) * K + k] : 0.0f;\n"
    "}\n"
    "\n"
    "// 2-Stage float4 Named-Scalar simdgroup_matrix 64x64 Mel GEMM + <=1 ULP Log\n"
    "kernel void mel_gemm_log_64x64(\n"
    "    device const float4 *P4 [[buffer(0)]], device const float4 *MelT4 [[buffer(1)]],\n"
    "    device float *out [[buffer(2)]], constant StftP &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]], ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float sA[2u][64u * 20u];\n"
    "    threadgroup float sB[2u][16u * 68u];\n"
    "    uint m0 = tgid.y * 64u, n0 = tgid.x * 64u;\n"
    "    uint sgr = sgid >> 1, sgc = sgid & 1u;\n"
    "    uint kp4 = p.k_pad >> 2, np4 = p.n_pad >> 2, k_steps = p.k_pad >> 4;\n"
    "    uint ar = uint(tid) >> 2, ac4 = uint(tid) & 3u;\n"
    "    uint br = uint(tid) >> 4, bc4 = uint(tid) & 15u;\n"
    "    simdgroup_matrix<float,8,8> c00(0),c01(0),c02(0),c03(0),c10(0),c11(0),c12(0),c13(0);\n"
    "    simdgroup_matrix<float,8,8> c20(0),c21(0),c22(0),c23(0),c30(0),c31(0),c32(0),c33(0);\n"
    "    #define LD_ST(ST, K0) { uint k04 = (K0) >> 2; \\\n"
    "        for (uint u = 0u; u < 2u; u++) { \\\n"
    "            uint r = ar + u * 32u; \\\n"
    "            float4 av = (m0 + r < p.f_count) ? P4[ulong(m0 + r) * kp4 + (k04 + ac4)] : float4(0.0f); \\\n"
    "            *reinterpret_cast<threadgroup float4 *>(sA[ST] + r * 20u + ac4 * 4u) = av; \\\n"
    "            uint kr = br + u * 8u; \\\n"
    "            *reinterpret_cast<threadgroup float4 *>(sB[ST] + kr * 68u + bc4 * 4u) = MelT4[ulong((K0) + kr) * np4 + ((n0 >> 2) + bc4)]; \\\n"
    "        } }\n"
    "    uint cur = 0u;\n"
    "    LD_ST(0u, 0u);\n"
    "    for (uint ks = 0u; ks < k_steps; ks++) {\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (ks + 1u < k_steps) LD_ST(cur ^ 1u, (ks + 1u) * 16u);\n"
    "        threadgroup float *pA = sA[cur] + sgr * 32u * 20u;\n"
    "        threadgroup float *pB = sB[cur] + sgc * 32u;\n"
    "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "            simdgroup_matrix<float,8,8> a0, a1, a2, a3, b0, b1;\n"
    "            simdgroup_load(a0, pA +  0u*20u + kk, 20u); simdgroup_load(a1, pA +  8u*20u + kk, 20u);\n"
    "            simdgroup_load(a2, pA + 16u*20u + kk, 20u); simdgroup_load(a3, pA + 24u*20u + kk, 20u);\n"
    "            simdgroup_load(b0, pB + kk*68u +  0u, 68u); simdgroup_load(b1, pB + kk*68u +  8u, 68u);\n"
    "            simdgroup_multiply_accumulate(c00,a0,b0,c00); simdgroup_multiply_accumulate(c10,a1,b0,c10);\n"
    "            simdgroup_multiply_accumulate(c20,a2,b0,c20); simdgroup_multiply_accumulate(c30,a3,b0,c30);\n"
    "            simdgroup_load(b0, pB + kk*68u + 16u, 68u);\n"
    "            simdgroup_multiply_accumulate(c01,a0,b1,c01); simdgroup_multiply_accumulate(c11,a1,b1,c11);\n"
    "            simdgroup_multiply_accumulate(c21,a2,b1,c21); simdgroup_multiply_accumulate(c31,a3,b1,c31);\n"
    "            simdgroup_load(b1, pB + kk*68u + 24u, 68u);\n"
    "            simdgroup_multiply_accumulate(c02,a0,b0,c02); simdgroup_multiply_accumulate(c12,a1,b0,c12);\n"
    "            simdgroup_multiply_accumulate(c22,a2,b0,c22); simdgroup_multiply_accumulate(c32,a3,b0,c32);\n"
    "            simdgroup_multiply_accumulate(c03,a0,b1,c03); simdgroup_multiply_accumulate(c13,a1,b1,c13);\n"
    "            simdgroup_multiply_accumulate(c23,a2,b1,c23); simdgroup_multiply_accumulate(c33,a3,b1,c33);\n"
    "        }\n"
    "        cur ^= 1u;\n"
    "    }\n"
    "    #undef LD_ST\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup float *sC = &sA[0][0];\n"
    "    for (uint band = 0u; band < 2u; band++) {\n"
    "        if (sgr == band) {\n"
    "            simdgroup_store(c00, sC +  0u*68u + sgc*32u +  0u, 68u); simdgroup_store(c01, sC +  0u*68u + sgc*32u +  8u, 68u);\n"
    "            simdgroup_store(c02, sC +  0u*68u + sgc*32u + 16u, 68u); simdgroup_store(c03, sC +  0u*68u + sgc*32u + 24u, 68u);\n"
    "            simdgroup_store(c10, sC +  8u*68u + sgc*32u +  0u, 68u); simdgroup_store(c11, sC +  8u*68u + sgc*32u +  8u, 68u);\n"
    "            simdgroup_store(c12, sC +  8u*68u + sgc*32u + 16u, 68u); simdgroup_store(c13, sC +  8u*68u + sgc*32u + 24u, 68u);\n"
    "            simdgroup_store(c20, sC + 16u*68u + sgc*32u +  0u, 68u); simdgroup_store(c21, sC + 16u*68u + sgc*32u +  8u, 68u);\n"
    "            simdgroup_store(c22, sC + 16u*68u + sgc*32u + 16u, 68u); simdgroup_store(c23, sC + 16u*68u + sgc*32u + 24u, 68u);\n"
    "            simdgroup_store(c30, sC + 24u*68u + sgc*32u +  0u, 68u); simdgroup_store(c31, sC + 24u*68u + sgc*32u +  8u, 68u);\n"
    "            simdgroup_store(c32, sC + 24u*68u + sgc*32u + 16u, 68u); simdgroup_store(c33, sC + 24u*68u + sgc*32u + 24u, 68u);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint i = tid; i < 32u * 64u; i += 128u) {\n"
    "            uint r = i >> 6, c = i & 63u;\n"
    "            uint lm = m0 + band * 32u + r, gn = n0 + c;\n"
    "            if (lm < p.f_count && gn < p.n_mels) {\n"
    "                float v = sC[r * 68u + c];\n"
    "                out[ulong(p.f_start + lm) * p.n_mels + gn] = dsp_log_safe(v > p.eps ? v : p.eps, p.is_log10);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "// High-occupancy 1-stage 32x64 Mel GEMM + Log (8.7 KiB smem -> 3+ TGs/core for small B!)\n"
    "kernel void mel_gemm_log_32x64(\n"
    "    device const float4 *P4 [[buffer(0)]], device const float4 *MelT4 [[buffer(1)]],\n"
    "    device float *out [[buffer(2)]], constant StftP &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]], ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float sBuf[32u * 68u]; // 8,704 B reused for sA+sB then sC!\n"
    "    threadgroup float *sA = sBuf;             // 32 * 20 = 640 floats\n"
    "    threadgroup float *sB = sBuf + 640u;      // 16 * 68 = 1088 floats -> 1728 <= 2176!\n"
    "    uint m0 = tgid.y * 32u, n0 = tgid.x * 64u;\n"
    "    uint sgr = sgid >> 1, sgc = sgid & 1u;\n"
    "    uint kp4 = p.k_pad >> 2, np4 = p.n_pad >> 2, k_steps = p.k_pad >> 4;\n"
    "    uint ar = uint(tid) >> 2, ac4 = uint(tid) & 3u;\n"
    "    uint br = uint(tid) >> 4, bc4 = uint(tid) & 15u;\n"
    "    simdgroup_matrix<float,8,8> c00(0),c01(0),c02(0),c03(0),c10(0),c11(0),c12(0),c13(0);\n"
    "    for (uint ks = 0u; ks < k_steps; ks++) {\n"
    "        uint k0 = ks * 16u, k04 = k0 >> 2;\n"
    "        float4 av = (m0 + ar < p.f_count) ? P4[ulong(m0 + ar) * kp4 + (k04 + ac4)] : float4(0.0f);\n"
    "        *reinterpret_cast<threadgroup float4 *>(sA + ar * 20u + ac4 * 4u) = av;\n"
    "        for (uint u = 0u; u < 2u; u++) {\n"
    "            uint kr = br + u * 8u;\n"
    "            *reinterpret_cast<threadgroup float4 *>(sB + kr * 68u + bc4 * 4u) = MelT4[ulong(k0 + kr) * np4 + ((n0 >> 2) + bc4)];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        threadgroup float *pA = sA + sgr * 16u * 20u;\n"
    "        threadgroup float *pB = sB + sgc * 32u;\n"
    "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "            simdgroup_matrix<float,8,8> a0, a1, b0, b1;\n"
    "            simdgroup_load(a0, pA + 0u*20u + kk, 20u); simdgroup_load(a1, pA + 8u*20u + kk, 20u);\n"
    "            simdgroup_load(b0, pB + kk*68u +  0u, 68u); simdgroup_load(b1, pB + kk*68u +  8u, 68u);\n"
    "            simdgroup_multiply_accumulate(c00,a0,b0,c00); simdgroup_multiply_accumulate(c10,a1,b0,c10);\n"
    "            simdgroup_load(b0, pB + kk*68u + 16u, 68u);\n"
    "            simdgroup_multiply_accumulate(c01,a0,b1,c01); simdgroup_multiply_accumulate(c11,a1,b1,c11);\n"
    "            simdgroup_load(b1, pB + kk*68u + 24u, 68u);\n"
    "            simdgroup_multiply_accumulate(c02,a0,b0,c02); simdgroup_multiply_accumulate(c12,a1,b0,c12);\n"
    "            simdgroup_multiply_accumulate(c03,a0,b1,c03); simdgroup_multiply_accumulate(c13,a1,b1,c13);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    simdgroup_store(c00, sBuf + (sgr*16u+0u)*68u + sgc*32u +  0u, 68u);\n"
    "    simdgroup_store(c01, sBuf + (sgr*16u+0u)*68u + sgc*32u +  8u, 68u);\n"
    "    simdgroup_store(c02, sBuf + (sgr*16u+0u)*68u + sgc*32u + 16u, 68u);\n"
    "    simdgroup_store(c03, sBuf + (sgr*16u+0u)*68u + sgc*32u + 24u, 68u);\n"
    "    simdgroup_store(c10, sBuf + (sgr*16u+8u)*68u + sgc*32u +  0u, 68u);\n"
    "    simdgroup_store(c11, sBuf + (sgr*16u+8u)*68u + sgc*32u +  8u, 68u);\n"
    "    simdgroup_store(c12, sBuf + (sgr*16u+8u)*68u + sgc*32u + 16u, 68u);\n"
    "    simdgroup_store(c13, sBuf + (sgr*16u+8u)*68u + sgc*32u + 24u, 68u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint i = tid; i < 32u * 64u; i += 128u) {\n"
    "        uint r = i >> 6, c = i & 63u, lm = m0 + r, gn = n0 + c;\n"
    "        if (lm < p.f_count && gn < p.n_mels) {\n"
    "            float v = sBuf[r * 68u + c];\n"
    "            out[ulong(p.f_start + lm) * p.n_mels + gn] = dsp_log_safe(v > p.eps ? v : p.eps, p.is_log10);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ================= FUSED ISTFT (C2R + WINDOW -> ZERO-ATOMIC GATHER OLA) =================\n"
    "template<uint NFFT, uint T, uint KFR>\n"
    "static inline void istft_c2r_impl(\n"
    "    device const float2 *spec, device const float *win, device float *frames_out,\n"
    "    device const float2 *twM, device const float2 *twN, constant StftP &p,\n"
    "    uint tgid, ushort tid, threadgroup float2 *sm)\n"
    "{\n"
    "    const uint M = NFFT >> 1;\n"
    "    uint lf = uint(tid) / T, t = uint(tid) - lf * T;\n"
    "    uint gf = tgid * KFR + lf;\n"
    "    bool active = (gf < p.f_count);\n"
    "    uint base = lf * M;\n"
    "    if (active) {\n"
    "        device const float2 *si = spec + ulong(gf) * (M + 1u);\n"
    "        for (uint k = t; k < (M >> 1); k += T) {\n"
    "            if (k == 0u) {\n"
    "                float x0 = si[0].x, xm = si[M].x;\n"
    "                sm[base + swz16(0u)] = float2(0.5f * (x0 + xm), 0.5f * (x0 - xm));\n"
    "                sm[base + swz16(M >> 1)] = cconj(si[M >> 1]);\n"
    "            } else {\n"
    "                uint km = M - k;\n"
    "                float2 Xk = si[k], Xm = si[km], Xmc = cconj(Xm);\n"
    "                float2 Xe = 0.5f * (Xk + Xmc), Xo = 0.5f * (Xk - Xmc);\n"
    "                float2 to = cmul(cconj(twN[k]), Xo);\n"
    "                float2 ito = float2(-to.y, to.x);\n"
    "                sm[base + swz16(k)]  = Xe + ito;\n"
    "                sm[base + swz16(km)] = cconj(Xe - ito);\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = t; i < M; i += T) sm[base + swz16(i)] = float2(0.0f);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    fft_sm<M, true>(sm, base, t, twM);\n"
    "    if (!active) return;\n"
    "    const float sc = 1.0f / float(M);\n"
    "    device float *fo = frames_out + ulong(gf) * NFFT;\n"
    "    for (uint i = t; i < M; i += T) {\n"
    "        float2 v = sm[base + swz16(i)] * sc;\n"
    "        uint n0 = i * 2u, n1 = n0 + 1u;\n"
    "        fo[n0] = v.x * win[n0];\n"
    "        fo[n1] = v.y * win[n1];\n"
    "    }\n"
    "}\n"
    "#define DEF_ISTFT(N, T, KFR) \\\n"
    "kernel void istft_c2r_##N(device const float2 *spec [[buffer(0)]], device const float *win [[buffer(1)]], \\\n"
    "    device float *fo [[buffer(2)]], device const float2 *twM [[buffer(3)]], device const float2 *twN [[buffer(4)]], \\\n"
    "    constant StftP &p [[buffer(5)]], uint g [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) { \\\n"
    "    threadgroup float2 sm[((N) >> 1) * (KFR)]; istft_c2r_impl<(N), (T), (KFR)>(spec, win, fo, twM, twN, p, g, t, sm); }\n"
    "DEF_ISTFT(64, 4, 16)\n"
    "DEF_ISTFT(128, 8, 16)\n"
    "DEF_ISTFT(256, 8, 16)\n"
    "DEF_ISTFT(512, 16, 8)\n"
    "DEF_ISTFT(1024, 64, 4)\n"
    "DEF_ISTFT(2048, 64, 2)\n"
    "DEF_ISTFT(4096, 128, 1)\n"
    "\n"
    "kernel void istft_ola(\n"
    "    device const float *frames [[buffer(0)]], device const float *win [[buffer(1)]],\n"
    "    device float *out [[buffer(2)]], constant StftP &p [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint t = gid.x, b = gid.y;\n"
    "    if (t >= p.L || b >= p.B) return;\n"
    "    int pad = (p.center_pad == 0u) ? 0 : int(p.n_fft >> 1);\n"
    "    int tp = int(t) + pad;\n"
    "    int f_min = (tp >= int(p.n_fft)) ? ((tp - int(p.n_fft)) / int(p.hop) + 1) : 0;\n"
    "    int f_max = tp / int(p.hop);\n"
    "    if (f_min < 0) f_min = 0;\n"
    "    if (f_max >= int(p.n_frames)) f_max = int(p.n_frames) - 1;\n"
    "    float num = 0.0f, den = 0.0f;\n"
    "    device const float *fb = frames + ulong(b) * p.n_frames * p.n_fft;\n"
    "    for (int f = f_min; f <= f_max; f++) {\n"
    "        int n = tp - f * int(p.hop);\n"
    "        if (n >= 0 && n < int(p.n_fft)) {\n"
    "            num += fb[ulong(f) * p.n_fft + uint(n)];\n"
    "            float w = win[uint(n)];\n"
    "            den = fma(w, w, den);\n"
    "        }\n"
    "    }\n"
    "    out[ulong(b) * p.L + t] = (den > 1e-12f) ? (num / den) : 0.0f;\n"
    "}\n"
    "\n"
    "// ================= CROSS-CORRELATION & AUTO-CORRELATION =================\n"
    "// Direct (max_lag <= 128): 2-stage deterministic reduction (ZERO atomics!)\n"
    "kernel void xcorr_direct_part(\n"
    "    device const float *x [[buffer(0)]], device const float *y [[buffer(1)]],\n"
    "    device float *parts [[buffer(2)]], constant XcorrP &p [[buffer(3)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    // Grid: (n_chunks, b_count, 1), 128T (one thread per lag in [0, max_lag))\n"
    "    uint c = tgid.x, lb = tgid.y;\n"
    "    if (c >= p.n_chunks || lb >= p.b_count) return;\n"
    "    uint b = p.b_start + lb;\n"
    "    uint t0 = uint((ulong(p.L) * c) / p.n_chunks);\n"
    "    uint t1 = uint((ulong(p.L) * (c + 1u)) / p.n_chunks);\n"
    "    device const float *xb = x + ulong(b) * p.L;\n"
    "    device const float *yb = y + ulong(b) * p.L;\n"
    "    for (uint lag = uint(tid); lag < p.max_lag; lag += 128u) {\n"
    "        float acc = 0.0f;\n"
    "        uint lim = min(t1, p.L - lag);\n"
    "        for (uint t = t0; t < lim; t++) acc = fma(xb[t + lag], yb[t], acc);\n"
    "        parts[(ulong(lb) * p.n_chunks + c) * p.max_lag + lag] = acc;\n"
    "    }\n"
    "}\n"
    "kernel void xcorr_direct_reduce(\n"
    "    device const float *parts [[buffer(0)]], device float *r [[buffer(1)]],\n"
    "    constant XcorrP &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint lag = gid.x, lb = gid.y;\n"
    "    if (lag >= p.max_lag || lb >= p.b_count) return;\n"
    "    uint b = p.b_start + lb;\n"
    "    float s = 0.0f;\n"
    "    device const float *pb = parts + ulong(lb) * p.n_chunks * p.max_lag;\n"
    "    for (uint c = 0u; c < p.n_chunks; c++) s += pb[ulong(c) * p.max_lag + lag];\n"
    "    r[ulong(b) * p.max_lag + lag] = s;\n"
    "}\n"
    "\n"
    "// FFT-based xcorr glue (single full-FFT or blocked overlap-save FFT)\n"
    "kernel void xcorr_pad_block(\n"
    "    device const float *x [[buffer(0)]], device const float *y [[buffer(1)]],\n"
    "    device float *ux [[buffer(2)]], device float *uy [[buffer(3)]],\n"
    "    constant XcorrP &p [[buffer(4)]], uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint s = gid.x, lb = gid.y;\n"
    "    if (s >= p.n_fft || lb >= p.b_count) return;\n"
    "    uint b = p.b_start + lb;\n"
    "    uint t0 = p.blk_idx * p.hop;\n"
    "    uint xi = t0 + s;\n"
    "    ux[ulong(lb) * p.n_fft + s] = (xi < p.L) ? x[ulong(b) * p.L + xi] : 0.0f;\n"
    "    if (!(p.is_auto != 0u && p.n_blocks == 1u)) {\n"
    "        uy[ulong(lb) * p.n_fft + s] = (s < p.hop && xi < p.L) ? y[ulong(b) * p.L + xi] : 0.0f;\n"
    "    }\n"
    "}\n"
    "kernel void xcorr_cmul_acc(\n"
    "    device const float2 *fx [[buffer(0)]], device const float2 *fy [[buffer(1)]],\n"
    "    device float2 *acc [[buffer(2)]], constant XcorrP &p [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint k_bins = (p.n_fft >> 1) + 1u;\n"
    "    uint k = gid.x, lb = gid.y;\n"
    "    if (k >= k_bins || lb >= p.b_count) return;\n"
    "    ulong idx = ulong(lb) * k_bins + k;\n"
    "    float2 xv = fx[idx];\n"
    "    float2 prod;\n"
    "    if (p.is_auto != 0u && p.n_blocks == 1u) {\n"
    "        prod = float2(dot(xv, xv), 0.0f);\n"
    "    } else {\n"
    "        float2 yv = fy[idx];\n"
    "        prod = float2(fma(xv.x, yv.x, xv.y * yv.y), fma(xv.y, yv.x, -xv.x * yv.y));\n"
    "    }\n"
    "    acc[idx] = (p.accum != 0u) ? (acc[idx] + prod) : prod;\n"
    "}\n"
    "kernel void xcorr_extract(\n"
    "    device const float *vbuf [[buffer(0)]], device float *r [[buffer(1)]],\n"
    "    constant XcorrP &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint lag = gid.x, lb = gid.y;\n"
    "    if (lag >= p.max_lag || lb >= p.b_count) return;\n"
    "    uint b = p.b_start + lb;\n"
    "    r[ulong(b) * p.max_lag + lag] = vbuf[ulong(lb) * p.n_fft + lag];\n"
    "}\n"
    "#endif\n";

// ---------------------------------------------------------------------------
// Per-Device Metal Pipeline & Twiddle Cache
// ---------------------------------------------------------------------------

typedef struct dsp_fir_psos {
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> direct;
    id<MTLComputePipelineState> rfft_h[5]; // 512, 1024, 2048, 4096, 8192
    id<MTLComputePipelineState> ols[5];    // 512, 1024, 2048, 4096, 8192
    id<MTLComputePipelineState> long_pad_h;
    id<MTLComputePipelineState> long_gather_x;
    id<MTLComputePipelineState> long_cmul;
    id<MTLComputePipelineState> long_scatter_y;
} dsp_fir_psos;

typedef struct dsp_gpu_cache {
    uint64_t registry_id;
    dsp_fir_psos fir[2]; // 0 = FP32, 1 = FP16
    id<MTLComputePipelineState> cast_f16_to_f32;
    id<MTLComputePipelineState> cast_f32_to_f16;
    id<MTLComputePipelineState> bq_build;
    id<MTLComputePipelineState> bq_pass1;
    id<MTLComputePipelineState> bq_scan_l1;
    id<MTLComputePipelineState> bq_scan_l2;
    id<MTLComputePipelineState> bq_scan_l3;
    id<MTLComputePipelineState> bq_pass3;
    id<MTLComputePipelineState> build_win;
    id<MTLComputePipelineState> stft[7];      // 64..4096
    id<MTLComputePipelineState> istft_c2r[7]; // 64..4096
    id<MTLComputePipelineState> istft_ola;
    id<MTLComputePipelineState> mel_trans;
    id<MTLComputePipelineState> mel_gemm_64;
    id<MTLComputePipelineState> mel_gemm_32;
    id<MTLComputePipelineState> xc_part;
    id<MTLComputePipelineState> xc_reduce;
    id<MTLComputePipelineState> xc_pad;
    id<MTLComputePipelineState> xc_cmul;
    id<MTLComputePipelineState> xc_extract;
    id<MTLBuffer> tw[9]; // N = 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192
    struct dsp_gpu_cache *next;
} dsp_gpu_cache;

static pthread_mutex_t g_dsp_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static dsp_gpu_cache *g_dsp_cache_head = NULL;

static inline uint32_t dsp_tw_idx(uint32_t n)
{
    uint32_t lg = 0u;
    while ((1u << lg) < n) {
        lg++;
    }
    return lg - 5u;
}

static inline uint32_t dsp_stft_idx(uint32_t n_fft)
{
    uint32_t lg = 0u;
    while ((1u << lg) < n_fft) {
        lg++;
    }
    return lg - 6u;
}

static id<MTLComputePipelineState> make_dsp_pso(id<MTLDevice> dev,
                                                id<MTLLibrary> lib,
                                                NSString *name, char *msg,
                                                size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "Metal DSP function missing from library");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "Metal DSP pipeline creation failed");
    }
    return pso;
}

static id<MTLLibrary> compile_dsp_lib(id<MTLDevice> dev, int is_f16, char *msg,
                                      size_t msg_sz)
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
    opts.preprocessorMacros = @{@"DSP_IS_F16" : is_f16 ? @1 : @0};

    NSMutableString *src = [NSMutableString stringWithUTF8String:dsp_msl_part1];
    [src appendString:[NSString stringWithUTF8String:dsp_msl_part2]];
    if (!is_f16) {
        [src appendString:[NSString stringWithUTF8String:dsp_msl_part3]];
        [src appendString:[NSString stringWithUTF8String:dsp_msl_part4]];
    }

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "Metal DSP library compilation failed");
    }
    return lib;
}

static int build_fir_psos(id<MTLDevice> dev, id<MTLLibrary> lib,
                          dsp_fir_psos *out, char *msg, size_t msg_sz)
{
    static const char *const k_ols_names[5] = {
        "ols_fused_512", "ols_fused_1024", "ols_fused_2048", "ols_fused_4096",
        "ols_fused_8192"};
    static const char *const k_h_names[5] = {
        "fir_rfft_h_512", "fir_rfft_h_1024", "fir_rfft_h_2048",
        "fir_rfft_h_4096", "fir_rfft_h_8192"};
    out->lib = lib;
    out->direct = make_dsp_pso(dev, lib, @"fir_direct_tg", msg, msg_sz);
    out->long_pad_h = make_dsp_pso(dev, lib, @"ols_long_pad_h", msg, msg_sz);
    out->long_gather_x =
        make_dsp_pso(dev, lib, @"ols_long_gather_x", msg, msg_sz);
    out->long_cmul = make_dsp_pso(dev, lib, @"ols_long_cmul", msg, msg_sz);
    out->long_scatter_y =
        make_dsp_pso(dev, lib, @"ols_long_scatter_y", msg, msg_sz);
    if (out->direct == nil || out->long_pad_h == nil ||
        out->long_gather_x == nil || out->long_cmul == nil ||
        out->long_scatter_y == nil) {
        return 0;
    }
    for (uint32_t i = 0u; i < 5u; i++) {
        out->rfft_h[i] = make_dsp_pso(
            dev, lib, [NSString stringWithUTF8String:k_h_names[i]], msg, msg_sz);
        out->ols[i] = make_dsp_pso(
            dev, lib, [NSString stringWithUTF8String:k_ols_names[i]], msg,
            msg_sz);
        if (out->rfft_h[i] == nil || out->ols[i] == nil) {
            return 0;
        }
    }
    return 1;
}

static void clear_dsp_cache(dsp_gpu_cache *c)
{
    for (uint32_t d = 0u; d < 2u; d++) {
        c->fir[d].lib = nil;
        c->fir[d].direct = nil;
        c->fir[d].long_pad_h = nil;
        c->fir[d].long_gather_x = nil;
        c->fir[d].long_cmul = nil;
        c->fir[d].long_scatter_y = nil;
        for (uint32_t i = 0u; i < 5u; i++) {
            c->fir[d].rfft_h[i] = nil;
            c->fir[d].ols[i] = nil;
        }
    }
    c->cast_f16_to_f32 = nil;
    c->cast_f32_to_f16 = nil;
    c->bq_build = nil;
    c->bq_pass1 = nil;
    c->bq_scan_l1 = nil;
    c->bq_scan_l2 = nil;
    c->bq_scan_l3 = nil;
    c->bq_pass3 = nil;
    c->build_win = nil;
    for (uint32_t i = 0u; i < 7u; i++) {
        c->stft[i] = nil;
        c->istft_c2r[i] = nil;
    }
    c->istft_ola = nil;
    c->mel_trans = nil;
    c->mel_gemm_64 = nil;
    c->mel_gemm_32 = nil;
    c->xc_part = nil;
    c->xc_reduce = nil;
    c->xc_pad = nil;
    c->xc_cmul = nil;
    c->xc_extract = nil;
    for (uint32_t i = 0u; i < 9u; i++) {
        c->tw[i] = nil;
    }
}

static dsp_gpu_cache *get_dsp_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msg_sz)
{
    static const char *const k_stft_names[7] = {
        "stft_64",   "stft_128",  "stft_256", "stft_512",
        "stft_1024", "stft_2048", "stft_4096"};
    static const char *const k_istft_names[7] = {
        "istft_c2r_64",   "istft_c2r_128",  "istft_c2r_256", "istft_c2r_512",
        "istft_c2r_1024", "istft_c2r_2048", "istft_c2r_4096"};

    const uint64_t reg_id = dev.registryID;
    pthread_mutex_lock(&g_dsp_cache_lock);
    for (dsp_gpu_cache *c = g_dsp_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == reg_id) {
            pthread_mutex_unlock(&g_dsp_cache_lock);
            return c;
        }
    }

    dsp_gpu_cache *node = calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory caching Metal DSP pipelines");
        pthread_mutex_unlock(&g_dsp_cache_lock);
        return NULL;
    }
    node->registry_id = reg_id;

    id<MTLLibrary> lib32 = compile_dsp_lib(dev, 0, msg, msg_sz);
    id<MTLLibrary> lib16 =
        lib32 != nil ? compile_dsp_lib(dev, 1, msg, msg_sz) : nil;
    int ok = (lib32 != nil && lib16 != nil) &&
             build_fir_psos(dev, lib32, &node->fir[0], msg, msg_sz) &&
             build_fir_psos(dev, lib16, &node->fir[1], msg, msg_sz);

    if (ok) {
        node->cast_f16_to_f32 =
            make_dsp_pso(dev, lib32, @"dsp_cast_f16_to_f32", msg, msg_sz);
        node->cast_f32_to_f16 =
            make_dsp_pso(dev, lib32, @"dsp_cast_f32_to_f16", msg, msg_sz);
        node->bq_build =
            make_dsp_pso(dev, lib32, @"bq4_build_tables", msg, msg_sz);
        node->bq_pass1 = make_dsp_pso(dev, lib32, @"bq4_pass1_64", msg, msg_sz);
        node->bq_scan_l1 =
            make_dsp_pso(dev, lib32, @"bq4_scan_l1", msg, msg_sz);
        node->bq_scan_l2 =
            make_dsp_pso(dev, lib32, @"bq4_scan_l2_par", msg, msg_sz);
        node->bq_scan_l3 =
            make_dsp_pso(dev, lib32, @"bq4_scan_l3", msg, msg_sz);
        node->bq_pass3 =
            make_dsp_pso(dev, lib32, @"bq4_pass3_zir64", msg, msg_sz);
        node->build_win =
            make_dsp_pso(dev, lib32, @"dsp_build_win", msg, msg_sz);
        node->istft_ola = make_dsp_pso(dev, lib32, @"istft_ola", msg, msg_sz);
        node->mel_trans =
            make_dsp_pso(dev, lib32, @"mel_transpose_pad", msg, msg_sz);
        node->mel_gemm_64 =
            make_dsp_pso(dev, lib32, @"mel_gemm_log_64x64", msg, msg_sz);
        node->mel_gemm_32 =
            make_dsp_pso(dev, lib32, @"mel_gemm_log_32x64", msg, msg_sz);
        node->xc_part =
            make_dsp_pso(dev, lib32, @"xcorr_direct_part", msg, msg_sz);
        node->xc_reduce =
            make_dsp_pso(dev, lib32, @"xcorr_direct_reduce", msg, msg_sz);
        node->xc_pad =
            make_dsp_pso(dev, lib32, @"xcorr_pad_block", msg, msg_sz);
        node->xc_cmul =
            make_dsp_pso(dev, lib32, @"xcorr_cmul_acc", msg, msg_sz);
        node->xc_extract =
            make_dsp_pso(dev, lib32, @"xcorr_extract", msg, msg_sz);

        ok = (node->cast_f16_to_f32 != nil && node->cast_f32_to_f16 != nil &&
              node->bq_build != nil && node->bq_pass1 != nil &&
              node->bq_scan_l1 != nil && node->bq_scan_l2 != nil &&
              node->bq_scan_l3 != nil && node->bq_pass3 != nil &&
              node->build_win != nil && node->istft_ola != nil &&
              node->mel_trans != nil && node->mel_gemm_64 != nil &&
              node->mel_gemm_32 != nil && node->xc_part != nil &&
              node->xc_reduce != nil && node->xc_pad != nil &&
              node->xc_cmul != nil && node->xc_extract != nil);
    }

    for (uint32_t i = 0u; ok && i < 7u; i++) {
        node->stft[i] = make_dsp_pso(
            dev, lib32, [NSString stringWithUTF8String:k_stft_names[i]], msg,
            msg_sz);
        node->istft_c2r[i] = make_dsp_pso(
            dev, lib32, [NSString stringWithUTF8String:k_istft_names[i]], msg,
            msg_sz);
        if (node->stft[i] == nil || node->istft_c2r[i] == nil) {
            ok = 0;
        }
    }

    for (uint32_t i = 0u; ok && i < 9u; i++) {
        const uint32_t n = 32u << i;
        id<MTLBuffer> tb =
            [dev newBufferWithLength:(size_t)n * 2u * sizeof(float)
                             options:MTLResourceStorageModeShared];
        if (tb == nil) {
            set_msg(msg, msg_sz, "failed to allocate DSP twiddle buffer");
            ok = 0;
            break;
        }
        float *dst = (float *)tb.contents;
        for (uint32_t k = 0u; k < n; k++) {
            const double ang = -2.0 * DSP_GPU_PI * (double)k / (double)n;
            dst[2u * k + 0u] = (float)cos(ang);
            dst[2u * k + 1u] = (float)sin(ang);
        }
        node->tw[i] = tb;
    }

    if (!ok) {
        clear_dsp_cache(node);
        free(node);
        pthread_mutex_unlock(&g_dsp_cache_lock);
        return NULL;
    }

    node->next = g_dsp_cache_head;
    g_dsp_cache_head = node;
    pthread_mutex_unlock(&g_dsp_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (callback-free, TSan-clean)
// ---------------------------------------------------------------------------

@interface BmDspScratch : NSObject {
  @public
    id<MTLBuffer> _buf[7];
    bm_gpu_fft *_fft_r2c;
    uint32_t _r2c_n;
    uint32_t _r2c_b;
    bm_gpu_fft *_fft_c2r;
    uint32_t _c2r_n;
    uint32_t _c2r_b;
    bm_gpu_fft *_fft_h;
    uint32_t _h_n;
    uint32_t _h_b;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmDspScratch
- (void)dealloc
{
    bm_gpu_fft_free(_fft_r2c);
    bm_gpu_fft_free(_fft_c2r);
    bm_gpu_fft_free(_fft_h);
    for (int i = 0; i < 7; i++) {
        _buf[i] = nil;
    }
}
@end

static int ensure_dsp_buf(BmDspScratch *sc, id<MTLDevice> dev, int slot,
                          size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_buf[slot] == nil || sc->_buf[slot].length < need) {
        sc->_buf[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_buf[slot] != nil;
}

static bm_status ensure_slot_fft(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 bm_gpu_fft **plan_io, uint32_t *n_io,
                                 uint32_t *b_io, uint32_t n_fft,
                                 uint32_t batch, bm_fft_kind kind)
{
    if (*plan_io != NULL && *n_io == n_fft && *b_io == batch) {
        return BM_OK;
    }
    bm_gpu_fft_free(*plan_io);
    *plan_io = NULL;
    *n_io = 0u;
    *b_io = 0u;

    bm_fft_desc fd = {
        .rank = 1u,
        .n0 = n_fft,
        .n1 = 1u,
        .batch = batch,
        .kind = kind,
        .dir = (kind == BM_FFT_C2R) ? BM_FFT_INVERSE : BM_FFT_FORWARD,
        .scale = (kind == BM_FFT_C2R) ? BM_FFT_SCALE_INV_N : BM_FFT_SCALE_NONE,
    };
    bm_gpu_fft *p = NULL;
    bm_status st = bm_gpu_fft_create((__bridge void *)dev, (__bridge void *)q,
                                     &fd, &p, NULL, 0u);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gpu_fft_prepare(p, BM_FFT_GPU, NULL, 0u);
    if (st != BM_OK) {
        bm_gpu_fft_free(p);
        return st;
    }
    *plan_io = p;
    *n_io = n_fft;
    *b_io = batch;
    return BM_OK;
}

@interface BmDspScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmDspScratch *> *_slots;
}
- (BmDspScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmDspScratch *)sc;
@end

@implementation BmDspScratchPool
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

- (BmDspScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmDspScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmDspScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmDspScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmDspScratch *)sc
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
    DSP_OP_FIR = 0,
    DSP_OP_BIQUAD = 1,
    DSP_OP_STFT = 2,
    DSP_OP_ISTFT = 3,
    DSP_OP_LOGMEL = 4,
    DSP_OP_XCORR = 5,
    DSP_OP_COUNT = 6,
};

typedef struct dsp_hetero_state {
    double gpu_frac;
    uint64_t shape_key;
    uint32_t calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
} dsp_hetero_state;

struct bm_gpu_dsp {
    bm_dsp_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    id<MTLBuffer> dummy_buf;
    dsp_gpu_cache *cache;

    BmDspScratch *sync_scratch;
    BmDspScratchPool *encode_pool;

    float user_split_frac; // <= 0 means adaptive
    dsp_hetero_state hetero[DSP_OP_COUNT];
    uint32_t hetero_cpu_threads;

    pthread_mutex_t lock;
};

static pthread_mutex_t g_dsp_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static dsp_gpu_cache *lazy_cache_build(bm_gpu_dsp *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    dsp_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_dsp_build_lock);
    if (c->cache == NULL) {
        dsp_gpu_cache *built = get_dsp_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    dsp_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_dsp_build_lock);
    return out;
}

static dsp_gpu_cache *lazy_cache_get(const bm_gpu_dsp *ctx_in)
{
    return lazy_cache_build((bm_gpu_dsp *)ctx_in, NULL, 0u);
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

static bm_status wait_dsp_event_spin(bm_gpu_dsp *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + DSP_GPU_SPIN_TIMEOUT_NS;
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
    if (*slot <= 0.0 || cur > (*slot) * DSP_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = DSP_HETERO_RATE_WEIGHT * cur +
                (1.0 - DSP_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > DSP_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    const double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / DSP_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = DSP_HETERO_RATE_WEIGHT * cur +
                (1.0 - DSP_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static double hetero_pick_frac_locked(bm_gpu_dsp *eng, int op, uint64_t key,
                                      double default_frac)
{
    dsp_hetero_state *hs = &eng->hetero[op];
    if (hs->shape_key != key) {
        hs->shape_key = key;
        hs->calls = 0u;
        hs->gpu_rate = 0.0;
        hs->cpu_rate = 0.0;
        hs->gpu_launch_ns = 0.0;
        hs->gpu_wake_ns = 0.0;
        hs->gpu_frac = default_frac;
    }
    if (eng->user_split_frac > 0.0f) {
        return (double)eng->user_split_frac;
    }
    return hs->gpu_frac;
}

static void hetero_record_locked(bm_gpu_dsp *eng, int op, double total_work,
                                 double gpu_work, double cpu_work,
                                 id<MTLCommandBuffer> cb, uint64_t t_submit_ns,
                                 uint64_t t_done_ns, uint64_t cpu_dur_ns)
{
    dsp_hetero_state *hs = &eng->hetero[op];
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
        if (t_done_ns > gpu_end_ns) {
            update_latency(&hs->gpu_wake_ns, t_done_ns - gpu_end_ns);
        }
    }
    if (cpu_dur_ns > 0ull) {
        update_rate(&hs->cpu_rate, cpu_work, cpu_dur_ns);
    }
    if (eng->user_split_frac > 0.0f || hs->gpu_rate <= 0.0 ||
        hs->cpu_rate <= 0.0) {
        return;
    }
    const double oh = hs->gpu_launch_ns + hs->gpu_wake_ns;
    const double t_cpu_all = total_work / hs->cpu_rate;
    const double t_gpu_all = total_work / hs->gpu_rate;
    double f = (t_cpu_all - oh) / (t_gpu_all + t_cpu_all);
    if (f < DSP_HETERO_MIN_FRAC) {
        f = DSP_HETERO_MIN_FRAC;
    }
    if (f > DSP_HETERO_MAX_FRAC) {
        f = DSP_HETERO_MAX_FRAC;
    }
    if (fabs(f - hs->gpu_frac) >= DSP_HETERO_HYSTERESIS) {
        hs->gpu_frac = f;
    }
}

static bm_status commit_and_wait_locked(bm_gpu_dsp *eng,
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
    bm_status st = wait_dsp_event_spin(eng, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static uint64_t hash_u64(uint64_t h, uint64_t v)
{
    return (h * 1315423911ull) ^ v;
}

// ---------------------------------------------------------------------------
// Metal Buffer & Aliasing Validation
// ---------------------------------------------------------------------------

static bm_status validate_fir_bufs(id<MTLDevice> dev,
                                   const bm_dsp_fir_desc *desc, size_t align,
                                   id<MTLBuffer> xb, size_t x_off,
                                   id<MTLBuffer> hb, size_t h_off,
                                   id<MTLBuffer> yb, size_t y_off,
                                   int *any_priv)
{
    bm_status st = bm_dsp_fir_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (xb == nil || hb == nil || yb == nil || xb.device != dev ||
        hb.device != dev || yb.device != dev) {
        return BM_ERR_ARG;
    }
    const size_t eb = dsp_elem_bytes(desc->dtype);
    const uint32_t out_len = bm_dsp_fir_out_len(desc);
    const size_t x_bytes = (size_t)desc->batch * desc->signal_len * eb;
    const size_t h_cnt =
        (desc->flags & BM_DSP_FIR_PER_BATCH_FILTER) ? (size_t)desc->batch : 1u;
    const size_t h_bytes = h_cnt * desc->filter_len * eb;
    const size_t y_bytes = (size_t)desc->batch * out_len * eb;

    if (!check_buf_range(xb, x_off, x_bytes, align) ||
        !check_buf_range(hb, h_off, h_bytes, align) ||
        !check_buf_range(yb, y_off, y_bytes, align)) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(yb, y_off, y_bytes, xb, x_off, x_bytes) ||
        bufs_overlap(yb, y_off, y_bytes, hb, h_off, h_bytes)) {
        return BM_ERR_ARG;
    }
    if (any_priv != NULL) {
        *any_priv =
            is_buf_private(xb) || is_buf_private(hb) || is_buf_private(yb);
    }
    return BM_OK;
}

static bm_status validate_biquad_bufs(
    id<MTLDevice> dev, const bm_dsp_biquad_desc *desc, size_t align,
    id<MTLBuffer> xb, size_t x_off, id<MTLBuffer> cb, size_t c_off,
    id<MTLBuffer> sib, size_t si_off, id<MTLBuffer> yb, size_t y_off,
    id<MTLBuffer> sob, size_t so_off, int *any_priv)
{
    bm_status st = bm_dsp_biquad_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (xb == nil || cb == nil || yb == nil || xb.device != dev ||
        cb.device != dev || yb.device != dev ||
        (sib != nil && sib.device != dev) ||
        (sob != nil && sob.device != dev)) {
        return BM_ERR_ARG;
    }
    const size_t eb = dsp_elem_bytes(desc->dtype);
    const size_t xy_bytes = (size_t)desc->batch * desc->signal_len * eb;
    const size_t c_cnt = (desc->flags & BM_DSP_BIQUAD_PER_BATCH_COEFFS)
                             ? (size_t)desc->batch
                             : 1u;
    const size_t c_bytes = c_cnt * desc->sections * 5u * sizeof(float);
    const size_t st_bytes =
        (size_t)desc->batch * desc->sections * 2u * sizeof(float);

    if (!check_buf_range(xb, x_off, xy_bytes, align) ||
        !check_buf_range(cb, c_off, c_bytes, align) ||
        !check_buf_range(yb, y_off, xy_bytes, align) ||
        (sib != nil && !check_buf_range(sib, si_off, st_bytes, align)) ||
        (sob != nil && !check_buf_range(sob, so_off, st_bytes, align))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(yb, y_off, xy_bytes, xb, x_off, xy_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, cb, c_off, c_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, sib, si_off, st_bytes) ||
        bufs_overlap(yb, y_off, xy_bytes, sob, so_off, st_bytes)) {
        return BM_ERR_ARG;
    }
    if (sob != nil) {
        if (bufs_overlap(sob, so_off, st_bytes, xb, x_off, xy_bytes) ||
            bufs_overlap(sob, so_off, st_bytes, cb, c_off, c_bytes)) {
            return BM_ERR_ARG;
        }
        if (sib != nil && !(sob == sib && so_off == si_off) &&
            bufs_overlap(sob, so_off, st_bytes, sib, si_off, st_bytes)) {
            return BM_ERR_ARG;
        }
    }
    if (any_priv != NULL) {
        *any_priv = is_buf_private(xb) || is_buf_private(cb) ||
                    is_buf_private(sib) || is_buf_private(yb) ||
                    is_buf_private(sob);
    }
    return BM_OK;
}

static bm_status validate_stft_bufs(id<MTLDevice> dev,
                                    const bm_dsp_stft_desc *desc, size_t align,
                                    id<MTLBuffer> xb, size_t x_off,
                                    id<MTLBuffer> ob, size_t o_off, int is_inv,
                                    int *any_priv)
{
    bm_status st = bm_dsp_stft_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (xb == nil || ob == nil || xb.device != dev || ob.device != dev) {
        return BM_ERR_ARG;
    }
    const uint32_t nf = bm_dsp_stft_num_frames(desc);
    const size_t sig_bytes =
        (size_t)desc->batch * desc->signal_len * sizeof(float);
    const size_t spec_bytes = (size_t)desc->batch * nf *
                              ((size_t)(desc->n_fft >> 1) + 1u) *
                              sizeof(bm_cfloat);
    const size_t in_bytes = is_inv ? spec_bytes : sig_bytes;
    const size_t out_bytes = is_inv ? sig_bytes : spec_bytes;

    if (!check_buf_range(xb, x_off, in_bytes, align) ||
        !check_buf_range(ob, o_off, out_bytes, align) ||
        bufs_overlap(ob, o_off, out_bytes, xb, x_off, in_bytes)) {
        return BM_ERR_ARG;
    }
    if (any_priv != NULL) {
        *any_priv = is_buf_private(xb) || is_buf_private(ob);
    }
    return BM_OK;
}

static bm_status validate_logmel_bufs(id<MTLDevice> dev,
                                      const bm_dsp_logmel_desc *desc,
                                      size_t align, id<MTLBuffer> xb,
                                      size_t x_off, id<MTLBuffer> mb,
                                      size_t m_off, id<MTLBuffer> ob,
                                      size_t o_off, int *any_priv)
{
    bm_status st = bm_dsp_logmel_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (xb == nil || mb == nil || ob == nil || xb.device != dev ||
        mb.device != dev || ob.device != dev) {
        return BM_ERR_ARG;
    }
    const uint32_t nf = bm_dsp_stft_num_frames(&desc->stft);
    const size_t k_bins = ((size_t)desc->stft.n_fft >> 1) + 1u;
    const size_t x_bytes =
        (size_t)desc->stft.batch * desc->stft.signal_len * sizeof(float);
    const size_t m_bytes = (size_t)desc->n_mels * k_bins * sizeof(float);
    const size_t o_bytes =
        (size_t)desc->stft.batch * nf * desc->n_mels * sizeof(float);

    if (!check_buf_range(xb, x_off, x_bytes, align) ||
        !check_buf_range(mb, m_off, m_bytes, align) ||
        !check_buf_range(ob, o_off, o_bytes, align) ||
        bufs_overlap(ob, o_off, o_bytes, xb, x_off, x_bytes) ||
        bufs_overlap(ob, o_off, o_bytes, mb, m_off, m_bytes)) {
        return BM_ERR_ARG;
    }
    if (any_priv != NULL) {
        *any_priv =
            is_buf_private(xb) || is_buf_private(mb) || is_buf_private(ob);
    }
    return BM_OK;
}

static bm_status validate_xcorr_bufs(id<MTLDevice> dev,
                                     const bm_dsp_xcorr_desc *desc,
                                     size_t align, id<MTLBuffer> xb,
                                     size_t x_off, id<MTLBuffer> yb,
                                     size_t y_off, id<MTLBuffer> rb,
                                     size_t r_off, int *any_priv)
{
    bm_status st = bm_dsp_xcorr_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (xb == nil || rb == nil || xb.device != dev || rb.device != dev ||
        (yb != nil && yb.device != dev)) {
        return BM_ERR_ARG;
    }
    const size_t eb = dsp_elem_bytes(desc->dtype);
    const size_t x_bytes = (size_t)desc->batch * desc->signal_len * eb;
    const size_t r_bytes = (size_t)desc->batch * desc->max_lag * sizeof(float);

    if (!check_buf_range(xb, x_off, x_bytes, align) ||
        !check_buf_range(rb, r_off, r_bytes, align) ||
        (yb != nil && !check_buf_range(yb, y_off, x_bytes, align))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(rb, r_off, r_bytes, xb, x_off, x_bytes) ||
        (yb != nil && bufs_overlap(rb, r_off, r_bytes, yb, y_off, x_bytes))) {
        return BM_ERR_ARG;
    }
    if (any_priv != NULL) {
        *any_priv =
            is_buf_private(xb) || is_buf_private(yb) || is_buf_private(rb);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Metal Encoders (Zero Host Waits)
// ---------------------------------------------------------------------------

static bm_status encode_fir_range(const bm_gpu_dsp *eng,
                                  id<MTLCommandBuffer> cb, BmDspScratch *sc,
                                  const bm_dsp_fir_desc *desc, uint32_t b_start,
                                  uint32_t b_count, uint32_t t_start,
                                  uint32_t t_end, id<MTLBuffer> xb,
                                  size_t x_off, id<MTLBuffer> hb, size_t h_off,
                                  id<MTLBuffer> yb, size_t y_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const dsp_fir_psos *fp =
        &lazy_cache_get(eng)->fir[desc->dtype == BM_DSP_F16 ? 1 : 0];
    const uint32_t K = desc->filter_len;
    const uint32_t out_len = bm_dsp_fir_out_len(desc);
    const uint32_t n0 = fir_mode_n0(desc->mode, K);
    const uint32_t per_batch =
        (desc->flags & BM_DSP_FIR_PER_BATCH_FILTER) ? 1u : 0u;
    const uint32_t span = (b_count == 1u) ? (t_end - t_start) : out_len;
    const uint32_t hb_cnt = per_batch ? b_count : 1u;

    gpu_fir_p pr = {
        .B = desc->batch,
        .L = desc->signal_len,
        .K = K,
        .out_len = out_len,
        .n0 = n0,
        .per_batch = per_batch,
        .b_start = b_start,
        .b_count = b_count,
        .t_start = t_start,
        .t_end = t_end,
        .n_fft = 0u,
        .hop = 0u,
        .n_blocks = 0u,
        .pad0 = 0u,
    };

    // Tier 1: Sliding-window TG-halo direct FIR (K <= 48 or tiny span with K <= 256)
    if (K <= DSP_GPU_FIR_DIRECT_MAX_K || (span < 256u && K <= 256u)) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:fp->direct];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:hb offset:h_off atIndex:1];
        [enc setBuffer:yb offset:y_off atIndex:2];
        [enc setBytes:&pr length:sizeof pr atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((span + 1023u) / 1024u, b_count,
                                              1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return BM_OK;
    }

    // Tier 2: Zero-Materialization Single-Kernel Fused Overlap-Save (K <= 4096)
    if (K <= 4096u) {
        static const uint32_t k_nfft[5] = {512u, 1024u, 2048u, 4096u, 8192u};
        static const uint32_t k_htgs[5] = {16u, 64u, 64u, 128u, 256u};
        static const uint32_t k_otgs[5] = {128u, 64u, 64u, 128u, 256u};
        static const uint32_t k_bptg[5] = {8u, 1u, 1u, 1u, 1u};
        uint32_t tier = 0u;
        if (K > 1536u) {
            tier = 4u;
        } else if (K > 512u) {
            tier = 3u;
        } else if (K > 128u) {
            tier = 2u;
        }
        const uint32_t n_fft = k_nfft[tier];
        const uint32_t M = n_fft >> 1;
        const uint32_t hop = n_fft - (K - 1u);
        const uint32_t n_blocks = (span + hop - 1u) / hop;
        pr.n_fft = n_fft;
        pr.hop = hop;
        pr.n_blocks = n_blocks;

        const size_t hf_bytes =
            (size_t)hb_cnt * ((size_t)M + 1u) * 2u * sizeof(float);
        if (!ensure_dsp_buf(sc, eng->dev, 0, hf_bytes)) {
            return BM_ERR_MEMORY;
        }

        id<MTLBuffer> twM = lazy_cache_get(eng)->tw[dsp_tw_idx(M)];
        id<MTLBuffer> twN = lazy_cache_get(eng)->tw[dsp_tw_idx(n_fft)];

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:fp->rfft_h[tier]];
        [enc setBuffer:hb offset:h_off atIndex:0];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:1];
        [enc setBuffer:twM offset:0 atIndex:2];
        [enc setBuffer:twN offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(hb_cnt, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(k_htgs[tier], 1, 1)];

        const uint32_t bptg = k_bptg[tier];
        [enc setComputePipelineState:fp->ols[tier]];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:1];
        [enc setBuffer:yb offset:y_off atIndex:2];
        [enc setBuffer:twM offset:0 atIndex:3];
        [enc setBuffer:twN offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof pr atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((n_blocks + bptg - 1u) / bptg,
                                              b_count, 1)
            threadsPerThreadgroup:MTLSizeMake(k_otgs[tier], 1, 1)];
        [enc endEncoding];
        return BM_OK;
    }

    // Tier 3: Ultra-long FIR (4096 < K <= 65536) composing per-slot bm_gpu_fft
    uint32_t n_fft = next_pow2_u32(K <= 32768u ? K * 4u : K * 2u);
    if (n_fft < 16384u) {
        n_fft = 16384u;
    }
    if (n_fft > 131072u) {
        n_fft = 131072u;
    }
    const uint32_t hop = n_fft - (K - 1u);
    const uint32_t n_blocks = (span + hop - 1u) / hop;
    const uint32_t total_blks = b_count * n_blocks;
    const uint32_t k_bins = (n_fft >> 1) + 1u;
    pr.n_fft = n_fft;
    pr.hop = hop;
    pr.n_blocks = n_blocks;

    if (!ensure_dsp_buf(sc, eng->dev, 0,
                        (size_t)hb_cnt * n_fft * sizeof(float)) ||
        !ensure_dsp_buf(sc, eng->dev, 1,
                        (size_t)hb_cnt * k_bins * 2u * sizeof(float)) ||
        !ensure_dsp_buf(sc, eng->dev, 2,
                        (size_t)total_blks * n_fft * sizeof(float)) ||
        !ensure_dsp_buf(sc, eng->dev, 3,
                        (size_t)total_blks * k_bins * 2u * sizeof(float))) {
        return BM_ERR_MEMORY;
    }

    bm_status st = ensure_slot_fft(eng->dev, eng->queue, &sc->_fft_h, &sc->_h_n,
                                   &sc->_h_b, n_fft, hb_cnt, BM_FFT_R2C);
    if (st == BM_OK) {
        st = ensure_slot_fft(eng->dev, eng->queue, &sc->_fft_r2c, &sc->_r2c_n,
                             &sc->_r2c_b, n_fft, total_blks, BM_FFT_R2C);
    }
    if (st == BM_OK) {
        st = ensure_slot_fft(eng->dev, eng->queue, &sc->_fft_c2r, &sc->_c2r_n,
                             &sc->_c2r_b, n_fft, total_blks, BM_FFT_C2R);
    }
    if (st != BM_OK) {
        return st;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:fp->long_pad_h];
    [enc setBuffer:hb offset:h_off atIndex:0];
    [enc setBuffer:sc->_buf[0] offset:0 atIndex:1];
    [enc setBytes:&pr length:sizeof pr atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n_fft, hb_cnt, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:fp->long_gather_x];
    [enc setBuffer:xb offset:x_off atIndex:0];
    [enc setBuffer:sc->_buf[2] offset:0 atIndex:1];
    [enc setBytes:&pr length:sizeof pr atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n_fft, total_blks, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];

    st = bm_gpu_fft_encode(sc->_fft_h, (__bridge void *)cb,
                           (__bridge void *)sc->_buf[0], 0u,
                           (__bridge void *)sc->_buf[1], 0u);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gpu_fft_encode(sc->_fft_r2c, (__bridge void *)cb,
                           (__bridge void *)sc->_buf[2], 0u,
                           (__bridge void *)sc->_buf[3], 0u);
    if (st != BM_OK) {
        return st;
    }

    enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:fp->long_cmul];
    [enc setBuffer:sc->_buf[3] offset:0 atIndex:0];
    [enc setBuffer:sc->_buf[1] offset:0 atIndex:1];
    [enc setBytes:&pr length:sizeof pr atIndex:2];
    [enc dispatchThreads:MTLSizeMake(k_bins, total_blks, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];

    st = bm_gpu_fft_encode(sc->_fft_c2r, (__bridge void *)cb,
                           (__bridge void *)sc->_buf[3], 0u,
                           (__bridge void *)sc->_buf[2], 0u);
    if (st != BM_OK) {
        return st;
    }

    enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:fp->long_scatter_y];
    [enc setBuffer:sc->_buf[2] offset:0 atIndex:0];
    [enc setBuffer:yb offset:y_off atIndex:1];
    [enc setBytes:&pr length:sizeof pr atIndex:2];
    [enc dispatchThreads:MTLSizeMake(hop, total_blks, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_biquad_range(
    const bm_gpu_dsp *eng, id<MTLCommandBuffer> cb, BmDspScratch *sc,
    const bm_dsp_biquad_desc *desc, uint32_t b_start, uint32_t b_count,
    id<MTLBuffer> xb, size_t x_off, id<MTLBuffer> cbuf, size_t c_off,
    id<MTLBuffer> sib, size_t si_off, id<MTLBuffer> yb, size_t y_off,
    id<MTLBuffer> sob, size_t so_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const dsp_gpu_cache *ca = lazy_cache_get(eng);
    const uint32_t L = desc->signal_len;
    const uint32_t S = desc->sections;
    const uint32_t per_batch =
        (desc->flags & BM_DSP_BIQUAD_PER_BATCH_COEFFS) ? 1u : 0u;
    const uint32_t n_blocks = (L + DSP_GPU_BIQUAD_BLK - 1u) / DSP_GPU_BIQUAD_BLK;
    const uint32_t n_sb =
        (n_blocks + DSP_GPU_BIQUAD_SB - 1u) / DSP_GPU_BIQUAD_SB;
    const uint32_t last_len = L - (n_blocks - 1u) * DSP_GPU_BIQUAD_BLK;
    const uint32_t tbl_cnt = per_batch ? b_count : 1u;

    // sizeof(BqTbl) in MSL = (20 + 64 + 64 + 64 + 128*4) * 4 = 2896 bytes
    const size_t tbl_bytes = (size_t)tbl_cnt * 2896u;
    const size_t blk_bytes = (size_t)b_count * n_blocks * 8u * sizeof(float);
    const size_t sb_bytes = (size_t)b_count * n_sb * 8u * sizeof(float);

    if (!ensure_dsp_buf(sc, eng->dev, 0, tbl_bytes) ||
        !ensure_dsp_buf(sc, eng->dev, 1, blk_bytes) ||
        !ensure_dsp_buf(sc, eng->dev, 2, sb_bytes) ||
        !ensure_dsp_buf(sc, eng->dev, 3, sb_bytes) ||
        !ensure_dsp_buf(sc, eng->dev, 4, blk_bytes)) {
        return BM_ERR_MEMORY;
    }

    const int is_f16 = (desc->dtype == BM_DSP_F16);
    if (is_f16) {
        const size_t f32_bytes =
            (size_t)(b_start + b_count) * L * sizeof(float);
        if (!ensure_dsp_buf(sc, eng->dev, 5, f32_bytes)) {
            return BM_ERR_MEMORY;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    id<MTLBuffer> cur_x = xb;
    size_t cur_x_off = x_off;
    id<MTLBuffer> cur_y = yb;
    size_t cur_y_off = y_off;

    if (is_f16) {
        const uint32_t n_elems = b_count * L;
        [enc setComputePipelineState:ca->cast_f16_to_f32];
        [enc setBuffer:xb
                offset:x_off + (size_t)b_start * L * sizeof(uint16_t)
               atIndex:0];
        [enc setBuffer:sc->_buf[5]
                offset:(size_t)b_start * L * sizeof(float)
               atIndex:1];
        [enc setBytes:&n_elems length:sizeof n_elems atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_elems, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        cur_x = sc->_buf[5];
        cur_x_off = 0u;
        cur_y = sc->_buf[5];
        cur_y_off = 0u;
    }

    id<MTLBuffer> b_si = sib != nil ? sib : eng->dummy_buf;
    const size_t o_si = sib != nil ? si_off : 0u;
    id<MTLBuffer> b_so = sob != nil ? sob : eng->dummy_buf;
    const size_t o_so = sob != nil ? so_off : 0u;

    const uint32_t pass1_tgs = (n_blocks + 127u) / 128u;
    const uint32_t pass3_threads = n_blocks * 16u;

    for (uint32_t s0 = 0u; s0 < S; s0 += 4u) {
        const uint32_t ns = (S - s0 < 4u) ? (S - s0) : 4u;
        gpu_bq_p pr = {
            .B = desc->batch,
            .L = L,
            .S = S,
            .s0 = s0,
            .ns = ns,
            .per_batch = per_batch,
            .b_start = b_start,
            .b_count = b_count,
            .n_blocks = n_blocks,
            .n_sb = n_sb,
            .last_len = last_len,
            .has_state_in = sib != nil ? 1u : 0u,
            .has_state_out = sob != nil ? 1u : 0u,
            .pad0 = 0u,
        };

        // 0. Build exact float32 impulse & power tables directly on GPU (8T/TG)
        [enc setComputePipelineState:ca->bq_build];
        [enc setBuffer:cbuf offset:c_off atIndex:0];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:1];
        [enc setBytes:&pr length:sizeof pr atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(tbl_cnt, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];

        // 1. Pass 1: Local zero-state DF2T blocks
        id<MTLBuffer> src_b = (s0 == 0u) ? cur_x : cur_y;
        const size_t src_off = (s0 == 0u) ? cur_x_off : cur_y_off;
        [enc setComputePipelineState:ca->bq_pass1];
        [enc setBuffer:src_b offset:src_off atIndex:0];
        [enc setBuffer:cur_y offset:cur_y_off atIndex:1];
        [enc setBuffer:sc->_buf[1] offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(pass1_tgs, b_count, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const uint32_t sb_tgs = (n_sb + 63u) / 64u;
        // 2a. Pass 2 L1: Super-block summaries (64T/TG with shP[64] in smem)
        [enc setComputePipelineState:ca->bq_scan_l1];
        [enc setBuffer:sc->_buf[1] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[2] offset:0 atIndex:1];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof pr atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(sb_tgs, b_count, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // 2b. Pass 2 L2: 8-thread simd_shuffle row-parallel super-block scan
        [enc setComputePipelineState:ca->bq_scan_l2];
        [enc setBuffer:sc->_buf[2] offset:0 atIndex:0];
        [enc setBuffer:b_si offset:o_si atIndex:1];
        [enc setBuffer:sc->_buf[3] offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];

        // 2c. Pass 2 L3: Propagate to per-block entry states + final state_out
        [enc setComputePipelineState:ca->bq_scan_l3];
        [enc setBuffer:sc->_buf[1] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[3] offset:0 atIndex:1];
        [enc setBuffer:sc->_buf[4] offset:0 atIndex:2];
        [enc setBuffer:b_so offset:o_so atIndex:3];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof pr atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(sb_tgs, b_count, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // 3. Pass 3: Coalesced float4 zero-input response correction
        [enc setComputePipelineState:ca->bq_pass3];
        [enc setBuffer:cur_y offset:cur_y_off atIndex:0];
        [enc setBuffer:sc->_buf[4] offset:0 atIndex:1];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof pr atIndex:3];
        [enc dispatchThreads:MTLSizeMake(pass3_threads, b_count, 1)
            threadsPerThreadgroup:MTLSizeMake(
                pass3_threads < 256u ? pass3_threads : 256u, 1, 1)];
    }

    if (is_f16) {
        const uint32_t n_elems = b_count * L;
        [enc setComputePipelineState:ca->cast_f32_to_f16];
        [enc setBuffer:sc->_buf[5]
                offset:(size_t)b_start * L * sizeof(float)
               atIndex:0];
        [enc setBuffer:yb
                offset:y_off + (size_t)b_start * L * sizeof(uint16_t)
               atIndex:1];
        [enc setBytes:&n_elems length:sizeof n_elems atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_elems, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static void stft_kernel_cfg(uint32_t n_fft, uint32_t *tgsz, uint32_t *kfr)
{
    static const uint32_t k_t[7] = {4u, 8u, 8u, 16u, 64u, 64u, 128u};
    static const uint32_t k_f[7] = {16u, 16u, 16u, 8u, 4u, 2u, 1u};
    const uint32_t idx = dsp_stft_idx(n_fft);
    *tgsz = k_t[idx] * k_f[idx];
    *kfr = k_f[idx];
}

static bm_status encode_stft_range(const bm_gpu_dsp *eng,
                                   id<MTLCommandBuffer> cb, BmDspScratch *sc,
                                   const bm_dsp_stft_desc *desc,
                                   uint32_t f_start, uint32_t f_count,
                                   id<MTLBuffer> xb, size_t x_off,
                                   id<MTLBuffer> ob, size_t o_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const dsp_gpu_cache *ca = lazy_cache_get(eng);
    const uint32_t n_fft = desc->n_fft;
    const uint32_t nf = bm_dsp_stft_num_frames(desc);
    const uint32_t idx = dsp_stft_idx(n_fft);

    if (!ensure_dsp_buf(sc, eng->dev, 0, (size_t)n_fft * sizeof(float))) {
        return BM_ERR_MEMORY;
    }

    gpu_stft_p pr = {
        .B = desc->batch,
        .L = desc->signal_len,
        .n_fft = n_fft,
        .hop = desc->hop_len,
        .win_len = desc->win_len,
        .win_kind = (uint32_t)desc->window,
        .center_pad = desc->center_pad,
        .n_frames = nf,
        .f_start = f_start,
        .f_count = f_count,
        .write_power = 0u,
        .k_pad = 0u,
        .n_mels = 0u,
        .n_pad = 0u,
        .is_log10 = 0u,
        .eps = 1e-10f,
    };

    uint32_t tgsz = 0u, kfr = 0u;
    stft_kernel_cfg(n_fft, &tgsz, &kfr);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:ca->build_win];
    [enc setBuffer:sc->_buf[0] offset:0 atIndex:0];
    [enc setBytes:&pr length:sizeof pr atIndex:1];
    [enc dispatchThreads:MTLSizeMake(n_fft, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(n_fft < 256u ? n_fft : 256u, 1, 1)];

    [enc setComputePipelineState:ca->stft[idx]];
    [enc setBuffer:xb offset:x_off atIndex:0];
    [enc setBuffer:sc->_buf[0] offset:0 atIndex:1];
    [enc setBuffer:ob offset:o_off atIndex:2];
    [enc setBuffer:eng->dummy_buf offset:0 atIndex:3];
    [enc setBuffer:ca->tw[dsp_tw_idx(n_fft >> 1)] offset:0 atIndex:4];
    [enc setBuffer:ca->tw[dsp_tw_idx(n_fft)] offset:0 atIndex:5];
    [enc setBytes:&pr length:sizeof pr atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((f_count + kfr - 1u) / kfr, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tgsz, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_istft_range(const bm_gpu_dsp *eng,
                                    id<MTLCommandBuffer> cb, BmDspScratch *sc,
                                    const bm_dsp_stft_desc *desc,
                                    uint32_t b_start, uint32_t b_count,
                                    id<MTLBuffer> sb, size_t s_off,
                                    id<MTLBuffer> ob, size_t o_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const dsp_gpu_cache *ca = lazy_cache_get(eng);
    const uint32_t n_fft = desc->n_fft;
    const uint32_t nf = bm_dsp_stft_num_frames(desc);
    const uint32_t k_bins = (n_fft >> 1) + 1u;
    const uint32_t idx = dsp_stft_idx(n_fft);

    const size_t one_b_bytes = (size_t)nf * n_fft * sizeof(float);
    uint32_t b_chunk = (uint32_t)(((size_t)64u << 20) / one_b_bytes);
    if (b_chunk < 1u) {
        b_chunk = 1u;
    }
    if (b_chunk > b_count) {
        b_chunk = b_count;
    }

    if (!ensure_dsp_buf(sc, eng->dev, 0, (size_t)n_fft * sizeof(float)) ||
        !ensure_dsp_buf(sc, eng->dev, 1, (size_t)b_chunk * one_b_bytes)) {
        return BM_ERR_MEMORY;
    }

    gpu_stft_p pr = {
        .B = b_chunk,
        .L = desc->signal_len,
        .n_fft = n_fft,
        .hop = desc->hop_len,
        .win_len = desc->win_len,
        .win_kind = (uint32_t)desc->window,
        .center_pad = desc->center_pad,
        .n_frames = nf,
        .f_start = 0u,
        .f_count = b_chunk * nf,
        .write_power = 0u,
        .k_pad = 0u,
        .n_mels = 0u,
        .n_pad = 0u,
        .is_log10 = 0u,
        .eps = 1e-10f,
    };

    uint32_t tgsz = 0u, kfr = 0u;
    stft_kernel_cfg(n_fft, &tgsz, &kfr);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:ca->build_win];
    [enc setBuffer:sc->_buf[0] offset:0 atIndex:0];
    [enc setBytes:&pr length:sizeof pr atIndex:1];
    [enc dispatchThreads:MTLSizeMake(n_fft, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(n_fft < 256u ? n_fft : 256u, 1, 1)];

    const size_t spec_b_stride = (size_t)nf * k_bins * sizeof(bm_cfloat);
    const size_t out_b_stride = (size_t)desc->signal_len * sizeof(float);

    for (uint32_t off = 0u; off < b_count; off += b_chunk) {
        const uint32_t bc =
            (b_count - off < b_chunk) ? (b_count - off) : b_chunk;
        const uint32_t fc = bc * nf;
        pr.B = bc;
        pr.f_count = fc;

        [enc setComputePipelineState:ca->istft_c2r[idx]];
        [enc setBuffer:sb
                offset:s_off + (size_t)(b_start + off) * spec_b_stride
               atIndex:0];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:1];
        [enc setBuffer:sc->_buf[1] offset:0 atIndex:2];
        [enc setBuffer:ca->tw[dsp_tw_idx(n_fft >> 1)] offset:0 atIndex:3];
        [enc setBuffer:ca->tw[dsp_tw_idx(n_fft)] offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof pr atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((fc + kfr - 1u) / kfr, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tgsz, 1, 1)];

        [enc setComputePipelineState:ca->istft_ola];
        [enc setBuffer:sc->_buf[1] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:1];
        [enc setBuffer:ob
                offset:o_off + (size_t)(b_start + off) * out_b_stride
               atIndex:2];
        [enc setBytes:&pr length:sizeof pr atIndex:3];
        [enc dispatchThreads:MTLSizeMake(desc->signal_len, bc, 1)
            threadsPerThreadgroup:MTLSizeMake(
                desc->signal_len < 256u ? desc->signal_len : 256u, 1, 1)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_logmel_range(const bm_gpu_dsp *eng,
                                     id<MTLCommandBuffer> cb, BmDspScratch *sc,
                                     const bm_dsp_logmel_desc *desc,
                                     uint32_t f_start, uint32_t f_count,
                                     id<MTLBuffer> xb, size_t x_off,
                                     id<MTLBuffer> mb, size_t m_off,
                                     id<MTLBuffer> ob, size_t o_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const dsp_gpu_cache *ca = lazy_cache_get(eng);
    const bm_dsp_stft_desc *sd = &desc->stft;
    const uint32_t n_fft = sd->n_fft;
    const uint32_t nf = bm_dsp_stft_num_frames(sd);
    const uint32_t k_bins = (n_fft >> 1) + 1u;
    const uint32_t k_pad = (k_bins + 15u) & ~15u;
    const uint32_t n_pad = (desc->n_mels + 63u) & ~63u;
    const uint32_t idx = dsp_stft_idx(n_fft);

    // Macro-chunk only when power spectrum exceeds 128 MiB so typical Whisper
    // batches run in a single zero-drain STFT -> GEMM+Log pass.
    uint32_t chunk_f =
        (uint32_t)(((size_t)128u << 20) / ((size_t)k_pad * sizeof(float)));
    chunk_f &= ~63u;
    if (chunk_f < 2048u) {
        chunk_f = 2048u;
    }
    if (chunk_f > f_count) {
        chunk_f = f_count;
    }

    if (!ensure_dsp_buf(sc, eng->dev, 0, (size_t)n_fft * sizeof(float)) ||
        !ensure_dsp_buf(sc, eng->dev, 1,
                        (size_t)k_pad * n_pad * sizeof(float)) ||
        !ensure_dsp_buf(sc, eng->dev, 2,
                        (size_t)chunk_f * k_pad * sizeof(float))) {
        return BM_ERR_MEMORY;
    }

    gpu_stft_p pr = {
        .B = sd->batch,
        .L = sd->signal_len,
        .n_fft = n_fft,
        .hop = sd->hop_len,
        .win_len = sd->win_len,
        .win_kind = (uint32_t)sd->window,
        .center_pad = sd->center_pad,
        .n_frames = nf,
        .f_start = f_start,
        .f_count = chunk_f,
        .write_power = 1u,
        .k_pad = k_pad,
        .n_mels = desc->n_mels,
        .n_pad = n_pad,
        .is_log10 = (desc->flags & BM_DSP_LOGMEL_LOG10) ? 1u : 0u,
        .eps = desc->eps,
    };

    uint32_t tgsz = 0u, kfr = 0u;
    stft_kernel_cfg(n_fft, &tgsz, &kfr);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:ca->build_win];
    [enc setBuffer:sc->_buf[0] offset:0 atIndex:0];
    [enc setBytes:&pr length:sizeof pr atIndex:1];
    [enc dispatchThreads:MTLSizeMake(n_fft, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(n_fft < 256u ? n_fft : 256u, 1, 1)];

    [enc setComputePipelineState:ca->mel_trans];
    [enc setBuffer:mb offset:m_off atIndex:0];
    [enc setBuffer:sc->_buf[1] offset:0 atIndex:1];
    [enc setBytes:&pr length:sizeof pr atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n_pad, k_pad, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

    for (uint32_t off = 0u; off < f_count; off += chunk_f) {
        const uint32_t cf =
            (f_count - off < chunk_f) ? (f_count - off) : chunk_f;
        pr.f_start = f_start + off;
        pr.f_count = cf;

        [enc setComputePipelineState:ca->stft[idx]];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:1];
        [enc setBuffer:eng->dummy_buf offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[2] offset:0 atIndex:3];
        [enc setBuffer:ca->tw[dsp_tw_idx(n_fft >> 1)] offset:0 atIndex:4];
        [enc setBuffer:ca->tw[dsp_tw_idx(n_fft)] offset:0 atIndex:5];
        [enc setBytes:&pr length:sizeof pr atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((cf + kfr - 1u) / kfr, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tgsz, 1, 1)];

        if (cf < 4096u) {
            [enc setComputePipelineState:ca->mel_gemm_32];
            [enc setBuffer:sc->_buf[2] offset:0 atIndex:0];
            [enc setBuffer:sc->_buf[1] offset:0 atIndex:1];
            [enc setBuffer:ob offset:o_off atIndex:2];
            [enc setBytes:&pr length:sizeof pr atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_pad / 64u, (cf + 31u) / 32u,
                                                  1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:ca->mel_gemm_64];
            [enc setBuffer:sc->_buf[2] offset:0 atIndex:0];
            [enc setBuffer:sc->_buf[1] offset:0 atIndex:1];
            [enc setBuffer:ob offset:o_off atIndex:2];
            [enc setBytes:&pr length:sizeof pr atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_pad / 64u, (cf + 63u) / 64u,
                                                  1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_xcorr_range(const bm_gpu_dsp *eng,
                                    id<MTLCommandBuffer> cb, BmDspScratch *sc,
                                    const bm_dsp_xcorr_desc *desc,
                                    uint32_t b_start, uint32_t b_count,
                                    id<MTLBuffer> xb, size_t x_off,
                                    id<MTLBuffer> yb, size_t y_off,
                                    id<MTLBuffer> rb, size_t r_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    const dsp_gpu_cache *ca = lazy_cache_get(eng);
    const uint32_t L = desc->signal_len;
    const uint32_t max_lag = desc->max_lag;
    const int is_auto = (yb == nil || (yb == xb && y_off == x_off));
    const int is_f16 = (desc->dtype == BM_DSP_F16);

    id<MTLBuffer> xf_buf = xb;
    size_t xf_off = x_off;
    id<MTLBuffer> yf_buf = is_auto ? xb : yb;
    size_t yf_off = is_auto ? x_off : y_off;

    if (is_f16) {
        const size_t f32_bytes =
            (size_t)(b_start + b_count) * L * sizeof(float);
        if (!ensure_dsp_buf(sc, eng->dev, 4, f32_bytes)) {
            return BM_ERR_MEMORY;
        }
        if (!is_auto && !ensure_dsp_buf(sc, eng->dev, 5, f32_bytes)) {
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        const uint32_t n_elems = b_count * L;
        [enc setComputePipelineState:ca->cast_f16_to_f32];
        [enc setBuffer:xb
                offset:x_off + (size_t)b_start * L * sizeof(uint16_t)
               atIndex:0];
        [enc setBuffer:sc->_buf[4]
                offset:(size_t)b_start * L * sizeof(float)
               atIndex:1];
        [enc setBytes:&n_elems length:sizeof n_elems atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_elems, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (!is_auto) {
            [enc setBuffer:yb
                    offset:y_off + (size_t)b_start * L * sizeof(uint16_t)
                   atIndex:0];
            [enc setBuffer:sc->_buf[5]
                    offset:(size_t)b_start * L * sizeof(float)
                   atIndex:1];
            [enc dispatchThreads:MTLSizeMake(n_elems, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        xf_buf = sc->_buf[4];
        xf_off = 0u;
        yf_buf = is_auto ? sc->_buf[4] : sc->_buf[5];
        yf_off = 0u;
    }

    gpu_xcorr_p pr = {
        .B = desc->batch,
        .L = L,
        .max_lag = max_lag,
        .b_start = b_start,
        .b_count = b_count,
        .n_chunks = 1u,
        .n_fft = 0u,
        .hop = 0u,
        .n_blocks = 0u,
        .blk_idx = 0u,
        .is_auto = is_auto ? 1u : 0u,
        .accum = 0u,
    };

    // Tier 1: Direct 2-stage deterministic reduction (max_lag <= 128 or tiny L)
    if (max_lag <= DSP_GPU_XCORR_DIRECT_MAX_LAG || L < 512u ||
        max_lag >= BM_FFT_MAX_1D) {
        uint32_t nc = (L + 4095u) / 4096u;
        if (nc < 1u) {
            nc = 1u;
        }
        if (nc > 256u) {
            nc = 256u;
        }
        pr.n_chunks = nc;
        const size_t part_bytes =
            (size_t)b_count * nc * max_lag * sizeof(float);
        if (!ensure_dsp_buf(sc, eng->dev, 0, part_bytes)) {
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:ca->xc_part];
        [enc setBuffer:xf_buf offset:xf_off atIndex:0];
        [enc setBuffer:yf_buf offset:yf_off atIndex:1];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof pr atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(nc, b_count, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ca->xc_reduce];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:0];
        [enc setBuffer:rb offset:r_off atIndex:1];
        [enc setBytes:&pr length:sizeof pr atIndex:2];
        [enc dispatchThreads:MTLSizeMake(max_lag, b_count, 1)
            threadsPerThreadgroup:MTLSizeMake(max_lag < 128u ? max_lag : 128u,
                                              1, 1)];
        [enc endEncoding];
        return BM_OK;
    }

    // Tier 2: Exact FFT Cross-/Auto-Correlation via per-slot bm_gpu_fft
    const uint64_t full_len = (uint64_t)L + (uint64_t)max_lag - 1ull;
    const uint64_t single_cap = (b_count <= 4u) ? 1048576ull : 262144ull;
    uint32_t n_fft = 0u;
    if (full_len <= single_cap) {
        n_fft = next_pow2_u32((uint32_t)full_len);
        if (n_fft < 512u) {
            n_fft = 512u;
        }
    } else {
        const uint64_t want = (uint64_t)max_lag * 2ull;
        if (want >= BM_FFT_MAX_1D) {
            n_fft = BM_FFT_MAX_1D;
        } else {
            n_fft = next_pow2_u32((uint32_t)want);
            if (n_fft < 4096u) {
                n_fft = 4096u;
            }
        }
    }

    const uint32_t hop = n_fft - (max_lag - 1u);
    const uint32_t n_blocks = (L + hop - 1u) / hop;
    const uint32_t k_bins = (n_fft >> 1) + 1u;
    const int auto_single = (is_auto && n_blocks == 1u);
    pr.n_fft = n_fft;
    pr.hop = hop;
    pr.n_blocks = n_blocks;

    const size_t real_bytes = (size_t)b_count * n_fft * sizeof(float);
    const size_t freq_bytes = (size_t)b_count * k_bins * 2u * sizeof(float);
    if (!ensure_dsp_buf(sc, eng->dev, 0, real_bytes) ||
        !ensure_dsp_buf(sc, eng->dev, 1, auto_single ? 64u : real_bytes) ||
        !ensure_dsp_buf(sc, eng->dev, 2, freq_bytes) ||
        !ensure_dsp_buf(sc, eng->dev, 3, auto_single ? 64u : freq_bytes) ||
        (n_blocks > 1u && !ensure_dsp_buf(sc, eng->dev, 6, freq_bytes))) {
        return BM_ERR_MEMORY;
    }

    bm_status st =
        ensure_slot_fft(eng->dev, eng->queue, &sc->_fft_r2c, &sc->_r2c_n,
                        &sc->_r2c_b, n_fft, b_count, BM_FFT_R2C);
    if (st == BM_OK) {
        st = ensure_slot_fft(eng->dev, eng->queue, &sc->_fft_c2r, &sc->_c2r_n,
                             &sc->_c2r_b, n_fft, b_count, BM_FFT_C2R);
    }
    if (st != BM_OK) {
        return st;
    }

    id<MTLBuffer> acc_buf = (n_blocks > 1u) ? sc->_buf[6] : sc->_buf[2];
    id<MTLBuffer> uy_buf = auto_single ? sc->_buf[0] : sc->_buf[1];
    id<MTLBuffer> fy_buf = auto_single ? sc->_buf[2] : sc->_buf[3];

    for (uint32_t blk = 0u; blk < n_blocks; blk++) {
        pr.blk_idx = blk;
        pr.accum = (blk > 0u) ? 1u : 0u;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:ca->xc_pad];
        [enc setBuffer:xf_buf offset:xf_off atIndex:0];
        [enc setBuffer:yf_buf offset:yf_off atIndex:1];
        [enc setBuffer:sc->_buf[0] offset:0 atIndex:2];
        [enc setBuffer:uy_buf offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreads:MTLSizeMake(n_fft, b_count, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];

        st = bm_gpu_fft_encode(sc->_fft_r2c, (__bridge void *)cb,
                               (__bridge void *)sc->_buf[0], 0u,
                               (__bridge void *)sc->_buf[2], 0u);
        if (st != BM_OK) {
            return st;
        }
        if (!auto_single) {
            st = bm_gpu_fft_encode(sc->_fft_r2c, (__bridge void *)cb,
                                   (__bridge void *)sc->_buf[1], 0u,
                                   (__bridge void *)sc->_buf[3], 0u);
            if (st != BM_OK) {
                return st;
            }
        }

        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        [enc setComputePipelineState:ca->xc_cmul];
        [enc setBuffer:sc->_buf[2] offset:0 atIndex:0];
        [enc setBuffer:fy_buf offset:0 atIndex:1];
        [enc setBuffer:acc_buf offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof pr atIndex:3];
        [enc dispatchThreads:MTLSizeMake(k_bins, b_count, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    st = bm_gpu_fft_encode(sc->_fft_c2r, (__bridge void *)cb,
                           (__bridge void *)acc_buf, 0u,
                           (__bridge void *)sc->_buf[0], 0u);
    if (st != BM_OK) {
        return st;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:ca->xc_extract];
    [enc setBuffer:sc->_buf[0] offset:0 atIndex:0];
    [enc setBuffer:rb offset:r_off atIndex:1];
    [enc setBytes:&pr length:sizeof pr atIndex:2];
    [enc dispatchThreads:MTLSizeMake(max_lag, b_count, 1)
        threadsPerThreadgroup:MTLSizeMake(max_lag < 256u ? max_lag : 256u, 1,
                                          1)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public API: Lifecycle & Split Configuration
// ---------------------------------------------------------------------------

bm_status bm_gpu_dsp_create(void *device, void *queue, bm_dsp_mode mode,
                            bm_gpu_dsp **out, char *message,
                            size_t message_size)
{
    if (out == NULL || mode < BM_DSP_AUTO || mode > BM_DSP_HETERO) {
        set_msg(message, message_size, "invalid argument to bm_gpu_dsp_create");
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


        bm_gpu_dsp *eng = calloc(1u, sizeof *eng);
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
        eng->sync_scratch = [[BmDspScratch alloc] init];
        eng->encode_pool = [[BmDspScratchPool alloc] init];
        eng->hetero_cpu_threads = detect_hetero_cpu_threads();

        if (eng->event == nil || eng->dummy_buf == nil ||
            eng->sync_scratch == nil || eng->encode_pool == nil) {
            bm_gpu_dsp_free(eng);
            set_msg(message, message_size,
                    "failed to initialize Metal DSP engine");
            return BM_ERR_METAL;
        }

    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_DSP_CPU && mode != BM_DSP_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_dsp_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_dsp_free(bm_gpu_dsp *eng)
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

bm_status bm_gpu_dsp_set_split(bm_gpu_dsp *eng, float gpu_frac)
{
    if (eng == NULL || isnan(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->user_split_frac = gpu_frac > 0.0f ? gpu_frac : 0.0f;
    if (gpu_frac > 0.0f) {
        for (int i = 0; i < DSP_OP_COUNT; i++) {
            eng->hetero[i].gpu_frac = (double)gpu_frac;
        }
    }
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public API: Composable Zero-Wait Single-CB Encoders
// ---------------------------------------------------------------------------

bm_status bm_gpu_dsp_fir_encode(bm_gpu_dsp *eng, void *cb_ptr,
                                const bm_dsp_fir_desc *desc, void *x_buf,
                                size_t x_off, void *h_buf, size_t h_off,
                                void *y_buf, size_t y_off)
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
        id<MTLBuffer> hb = (__bridge id<MTLBuffer>)h_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        bm_status st = validate_fir_bufs(eng->dev, desc, 4u, xb, x_off, hb,
                                         h_off, yb, y_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        BmDspScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        const uint32_t out_len = bm_dsp_fir_out_len(desc);
        st = encode_fir_range(eng, cb, sc, desc, 0u, desc->batch, 0u, out_len,
                              xb, x_off, hb, h_off, yb, y_off);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_dsp_biquad_encode(bm_gpu_dsp *eng, void *cb_ptr,
                                   const bm_dsp_biquad_desc *desc, void *x_buf,
                                   size_t x_off, void *coeffs_buf,
                                   size_t coeffs_off, void *state_in_buf,
                                   size_t state_in_off, void *y_buf,
                                   size_t y_off, void *state_out_buf,
                                   size_t state_out_off)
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
        id<MTLBuffer> cbuf = (__bridge id<MTLBuffer>)coeffs_buf;
        id<MTLBuffer> sib = (__bridge id<MTLBuffer>)state_in_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> sob = (__bridge id<MTLBuffer>)state_out_buf;
        bm_status st = validate_biquad_bufs(
            eng->dev, desc, 4u, xb, x_off, cbuf, coeffs_off, sib, state_in_off,
            yb, y_off, sob, state_out_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        BmDspScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_biquad_range(eng, cb, sc, desc, 0u, desc->batch, xb, x_off,
                                 cbuf, coeffs_off, sib, state_in_off, yb, y_off,
                                 sob, state_out_off);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_dsp_stft_encode(bm_gpu_dsp *eng, void *cb_ptr,
                                 const bm_dsp_stft_desc *desc, void *x_buf,
                                 size_t x_off, void *out_buf, size_t out_off)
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
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        bm_status st = validate_stft_bufs(eng->dev, desc, 4u, xb, x_off, ob,
                                          out_off, 0, NULL);
        if (st != BM_OK) {
            return st;
        }
        BmDspScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        const uint32_t total_f = desc->batch * bm_dsp_stft_num_frames(desc);
        st = encode_stft_range(eng, cb, sc, desc, 0u, total_f, xb, x_off, ob,
                               out_off);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_dsp_istft_encode(bm_gpu_dsp *eng, void *cb_ptr,
                                  const bm_dsp_stft_desc *desc, void *spec_buf,
                                  size_t spec_off, void *out_buf,
                                  size_t out_off)
{
    if (eng == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != eng->dev) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)spec_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        bm_status st = validate_stft_bufs(eng->dev, desc, 4u, sb, spec_off, ob,
                                          out_off, 1, NULL);
        if (st != BM_OK) {
            return st;
        }
        BmDspScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_istft_range(eng, cb, sc, desc, 0u, desc->batch, sb,
                                spec_off, ob, out_off);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_dsp_logmel_encode(bm_gpu_dsp *eng, void *cb_ptr,
                                   const bm_dsp_logmel_desc *desc, void *x_buf,
                                   size_t x_off, void *mel_buf, size_t mel_off,
                                   void *out_buf, size_t out_off)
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
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mel_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        bm_status st = validate_logmel_bufs(eng->dev, desc, 4u, xb, x_off, mb,
                                            mel_off, ob, out_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        BmDspScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        const uint32_t total_f =
            desc->stft.batch * bm_dsp_stft_num_frames(&desc->stft);
        st = encode_logmel_range(eng, cb, sc, desc, 0u, total_f, xb, x_off, mb,
                                 mel_off, ob, out_off);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_dsp_xcorr_encode(bm_gpu_dsp *eng, void *cb_ptr,
                                  const bm_dsp_xcorr_desc *desc, void *x_buf,
                                  size_t x_off, void *y_buf, size_t y_off,
                                  void *r_buf, size_t r_off)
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
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)r_buf;
        bm_status st = validate_xcorr_bufs(eng->dev, desc, 4u, xb, x_off, yb,
                                           y_off, rb, r_off, NULL);
        if (st != BM_OK) {
            return st;
        }
        BmDspScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_xcorr_range(eng, cb, sc, desc, 0u, desc->batch, xb, x_off,
                                yb, y_off, rb, r_off);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public API: Synchronous & Whole-Machine (GPU + 10-Core CPU) Execution
// ---------------------------------------------------------------------------

bm_status bm_gpu_dsp_fir(bm_gpu_dsp *eng, const bm_dsp_fir_desc *desc,
                         void *x_buf, void *h_buf, void *y_buf,
                         double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> hb = (__bridge id<MTLBuffer>)h_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        int any_priv = 0;
        bm_status st = validate_fir_bufs(eng->dev, desc, 4u, xb, 0u, hb, 0u, yb,
                                         0u, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if (any_priv &&
            (eng->mode == BM_DSP_CPU || eng->mode == BM_DSP_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint32_t out_len = bm_dsp_fir_out_len(desc);
        const uint64_t macs =
            (uint64_t)desc->batch * out_len * desc->filter_len;
        bm_dsp_mode run = eng->mode;
        if (run == BM_DSP_AUTO) {
            if (any_priv) {
                run = BM_DSP_GPU;
            } else if ((desc->filter_len <= DSP_GPU_FIR_DIRECT_MAX_K &&
                        (desc->batch == 1u ||
                         (uint64_t)desc->batch * out_len < 131072ull)) ||
                       macs < 2000000ull) {
                run = BM_DSP_CPU;
            } else {
                run = BM_DSP_GPU;
            }
        }

        if (run == BM_DSP_CPU) {
            return bm_cpu_dsp_fir(desc, xb.contents, hb.contents, yb.contents,
                                  0u);
        }

        const size_t align_elems = 128u / dsp_elem_bytes(desc->dtype);
        const int can_split_batch = (desc->batch >= 2u);
        const int can_split_time =
            (desc->batch == 1u && out_len >= (uint32_t)(2u * align_elems));
        if (run == BM_DSP_HETERO && !can_split_batch && !can_split_time) {
            run = BM_DSP_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        if (run == BM_DSP_GPU) {
            st = encode_fir_range(eng, cb, eng->sync_scratch, desc, 0u,
                                  desc->batch, 0u, out_len, xb, 0u, hb, 0u, yb,
                                  0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // Whole-Machine HETERO: batch-split (B >= 2) or 128B-aligned time-split (B == 1)
        uint64_t key = hash_u64((uint64_t)desc->dtype, desc->mode);
        key = hash_u64(key, desc->batch);
        key = hash_u64(key, desc->signal_len);
        key = hash_u64(key, desc->filter_len);
        const double frac = hetero_pick_frac_locked(eng, DSP_OP_FIR, key, 0.72);

        uint32_t gpu_b = desc->batch;
        uint32_t t_split = out_len;
        double gpu_work = 0.0, cpu_work = 0.0, total_work = 0.0;
        if (can_split_batch) {
            gpu_b = (uint32_t)llround((double)desc->batch * frac);
            if (gpu_b < 1u) {
                gpu_b = 1u;
            }
            if (gpu_b >= desc->batch) {
                gpu_b = desc->batch - 1u;
            }
            total_work = (double)desc->batch;
            gpu_work = (double)gpu_b;
            cpu_work = (double)(desc->batch - gpu_b);
            st = encode_fir_range(eng, cb, eng->sync_scratch, desc, 0u, gpu_b,
                                  0u, out_len, xb, 0u, hb, 0u, yb, 0u);
        } else {
            t_split = (uint32_t)llround((double)out_len * frac);
            t_split = (uint32_t)((t_split / align_elems) * align_elems);
            if (t_split < (uint32_t)align_elems) {
                t_split = (uint32_t)align_elems;
            }
            if (t_split > out_len - (uint32_t)align_elems) {
                t_split = out_len - (uint32_t)align_elems;
            }
            total_work = (double)out_len;
            gpu_work = (double)t_split;
            cpu_work = (double)(out_len - t_split);
            st = encode_fir_range(eng, cb, eng->sync_scratch, desc, 0u, 1u, 0u,
                                  t_split, xb, 0u, hb, 0u, yb, 0u);
        }
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const int cal_wait =
            (gpu_ns_out != NULL) ||
            (eng->user_split_frac <= 0.0f && eng->hetero[DSP_OP_FIR].calls < 4u);
        const uint64_t sig = ++eng->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:eng->event value:sig];
        }
        const uint64_t t_submit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st =
            can_split_batch
                ? bm_cpu_dsp_fir_slice(desc, xb.contents, hb.contents,
                                       yb.contents, gpu_b, desc->batch, 0u,
                                       out_len, eng->hetero_cpu_threads)
                : bm_cpu_dsp_fir_slice(desc, xb.contents, hb.contents,
                                       yb.contents, 0u, 1u, t_split, out_len,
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
            gpu_st = wait_dsp_event_spin(eng, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t t_done = bm_cpu_now_ns();
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(eng, DSP_OP_FIR, total_work, gpu_work,
                                 cpu_work, cb, t_submit, t_done, cpu_dur);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_dsp_biquad(bm_gpu_dsp *eng, const bm_dsp_biquad_desc *desc,
                            void *x_buf, void *coeffs_buf, void *state_in_buf,
                            void *y_buf, void *state_out_buf,
                            double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> cbuf = (__bridge id<MTLBuffer>)coeffs_buf;
        id<MTLBuffer> sib = (__bridge id<MTLBuffer>)state_in_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> sob = (__bridge id<MTLBuffer>)state_out_buf;
        int any_priv = 0;
        bm_status st = validate_biquad_bufs(eng->dev, desc, 4u, xb, 0u, cbuf,
                                            0u, sib, 0u, yb, 0u, sob, 0u,
                                            &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if (any_priv &&
            (eng->mode == BM_DSP_CPU || eng->mode == BM_DSP_HETERO)) {
            return BM_ERR_ARG;
        }

        bm_dsp_mode run = eng->mode;
        if (run == BM_DSP_AUTO) {
            if (any_priv) {
                run = BM_DSP_GPU;
            } else if (desc->batch <= 4u ||
                       (uint64_t)desc->batch * desc->signal_len *
                               desc->sections <
                           8000000ull) {
                run = BM_DSP_CPU;
            } else {
                run = BM_DSP_GPU;
            }
        }

        if (run == BM_DSP_CPU) {
            return bm_cpu_dsp_biquad(
                desc, xb.contents, (const float *)cbuf.contents,
                sib != nil ? (const float *)sib.contents : NULL, yb.contents,
                sob != nil ? (float *)sob.contents : NULL, 0u);
        }

        if (run == BM_DSP_HETERO && desc->batch < 2u) {
            run = BM_DSP_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        if (run == BM_DSP_GPU) {
            st = encode_biquad_range(eng, cb, eng->sync_scratch, desc, 0u,
                                     desc->batch, xb, 0u, cbuf, 0u, sib, 0u, yb,
                                     0u, sob, 0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = hash_u64((uint64_t)desc->dtype, desc->batch);
        key = hash_u64(key, desc->signal_len);
        key = hash_u64(key, desc->sections);
        const double frac =
            hetero_pick_frac_locked(eng, DSP_OP_BIQUAD, key, 0.55);
        uint32_t gpu_b = (uint32_t)llround((double)desc->batch * frac);
        if (gpu_b < 1u) {
            gpu_b = 1u;
        }
        if (gpu_b >= desc->batch) {
            gpu_b = desc->batch - 1u;
        }

        st = encode_biquad_range(eng, cb, eng->sync_scratch, desc, 0u, gpu_b,
                                 xb, 0u, cbuf, 0u, sib, 0u, yb, 0u, sob, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const int cal_wait = (gpu_ns_out != NULL) ||
                             (eng->user_split_frac <= 0.0f &&
                              eng->hetero[DSP_OP_BIQUAD].calls < 4u);
        const uint64_t sig = ++eng->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:eng->event value:sig];
        }
        const uint64_t t_submit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_dsp_biquad_slice(
            desc, xb.contents, (const float *)cbuf.contents,
            sib != nil ? (const float *)sib.contents : NULL, yb.contents,
            sob != nil ? (float *)sob.contents : NULL, gpu_b, desc->batch,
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
            gpu_st = wait_dsp_event_spin(eng, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t t_done = bm_cpu_now_ns();
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(eng, DSP_OP_BIQUAD, (double)desc->batch,
                                 (double)gpu_b, (double)(desc->batch - gpu_b),
                                 cb, t_submit, t_done, cpu_dur);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_dsp_stft(bm_gpu_dsp *eng, const bm_dsp_stft_desc *desc,
                          void *x_buf, void *out_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        int any_priv = 0;
        bm_status st =
            validate_stft_bufs(eng->dev, desc, 4u, xb, 0u, ob, 0u, 0, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if (any_priv &&
            (eng->mode == BM_DSP_CPU || eng->mode == BM_DSP_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint32_t nf = bm_dsp_stft_num_frames(desc);
        const uint32_t total_f = desc->batch * nf;
        bm_dsp_mode run = eng->mode;
        if (run == BM_DSP_AUTO) {
            if (any_priv) {
                run = BM_DSP_GPU;
            } else if ((uint64_t)total_f * desc->n_fft < 1048576ull) {
                run = BM_DSP_CPU;
            } else {
                run = BM_DSP_GPU;
            }
        }

        if (run == BM_DSP_CPU) {
            return bm_cpu_dsp_stft(desc, (const float *)xb.contents,
                                   (bm_cfloat *)ob.contents, 0u);
        }
        if (run == BM_DSP_HETERO && total_f < 2u) {
            run = BM_DSP_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        if (run == BM_DSP_GPU) {
            st = encode_stft_range(eng, cb, eng->sync_scratch, desc, 0u,
                                   total_f, xb, 0u, ob, 0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = hash_u64(desc->batch, desc->signal_len);
        key = hash_u64(key, desc->n_fft);
        key = hash_u64(key, desc->hop_len);
        const double frac =
            hetero_pick_frac_locked(eng, DSP_OP_STFT, key, 0.72);
        uint32_t gpu_f = (uint32_t)llround((double)total_f * frac);
        if (total_f >= 32u) {
            gpu_f = (gpu_f + 8u) & ~15u;
        }
        if (gpu_f < 1u) {
            gpu_f = 1u;
        }
        if (gpu_f >= total_f) {
            gpu_f = total_f - 1u;
        }

        st = encode_stft_range(eng, cb, eng->sync_scratch, desc, 0u, gpu_f, xb,
                               0u, ob, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const int cal_wait =
            (gpu_ns_out != NULL) ||
            (eng->user_split_frac <= 0.0f && eng->hetero[DSP_OP_STFT].calls < 4u);
        const uint64_t sig = ++eng->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:eng->event value:sig];
        }
        const uint64_t t_submit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_dsp_stft_slice(
            desc, (const float *)xb.contents, (bm_cfloat *)ob.contents, gpu_f,
            total_f - gpu_f, eng->hetero_cpu_threads);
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
            gpu_st = wait_dsp_event_spin(eng, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t t_done = bm_cpu_now_ns();
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(eng, DSP_OP_STFT, (double)total_f,
                                 (double)gpu_f, (double)(total_f - gpu_f), cb,
                                 t_submit, t_done, cpu_dur);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_dsp_istft(bm_gpu_dsp *eng, const bm_dsp_stft_desc *desc,
                           void *spec_buf, void *out_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)spec_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        int any_priv = 0;
        bm_status st =
            validate_stft_bufs(eng->dev, desc, 4u, sb, 0u, ob, 0u, 1, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if (any_priv &&
            (eng->mode == BM_DSP_CPU || eng->mode == BM_DSP_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint32_t nf = bm_dsp_stft_num_frames(desc);
        bm_dsp_mode run = eng->mode;
        if (run == BM_DSP_AUTO) {
            if (any_priv) {
                run = BM_DSP_GPU;
            } else if ((uint64_t)desc->batch * nf * desc->n_fft < 1048576ull) {
                run = BM_DSP_CPU;
            } else {
                run = BM_DSP_GPU;
            }
        }

        if (run == BM_DSP_CPU) {
            return bm_cpu_dsp_istft(desc, (const bm_cfloat *)sb.contents,
                                    (float *)ob.contents, 0u);
        }
        if (run == BM_DSP_HETERO && desc->batch < 2u) {
            run = BM_DSP_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        if (run == BM_DSP_GPU) {
            st = encode_istft_range(eng, cb, eng->sync_scratch, desc, 0u,
                                    desc->batch, sb, 0u, ob, 0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = hash_u64(desc->batch, desc->signal_len);
        key = hash_u64(key, desc->n_fft);
        key = hash_u64(key, desc->hop_len);
        const double frac =
            hetero_pick_frac_locked(eng, DSP_OP_ISTFT, key, 0.70);
        uint32_t gpu_b = (uint32_t)llround((double)desc->batch * frac);
        if (gpu_b < 1u) {
            gpu_b = 1u;
        }
        if (gpu_b >= desc->batch) {
            gpu_b = desc->batch - 1u;
        }

        st = encode_istft_range(eng, cb, eng->sync_scratch, desc, 0u, gpu_b, sb,
                                0u, ob, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const int cal_wait = (gpu_ns_out != NULL) ||
                             (eng->user_split_frac <= 0.0f &&
                              eng->hetero[DSP_OP_ISTFT].calls < 4u);
        const uint64_t sig = ++eng->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:eng->event value:sig];
        }
        const uint64_t t_submit = bm_cpu_now_ns();
        [cb commit];

        bm_dsp_stft_desc cpu_desc = *desc;
        cpu_desc.batch = desc->batch - gpu_b;
        const size_t k_bins = ((size_t)desc->n_fft >> 1) + 1u;
        const bm_cfloat *spec_cpu =
            (const bm_cfloat *)sb.contents + (size_t)gpu_b * nf * k_bins;
        float *out_cpu = (float *)ob.contents + (size_t)gpu_b * desc->signal_len;

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_dsp_istft(&cpu_desc, spec_cpu, out_cpu,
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
            gpu_st = wait_dsp_event_spin(eng, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t t_done = bm_cpu_now_ns();
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(eng, DSP_OP_ISTFT, (double)desc->batch,
                                 (double)gpu_b, (double)(desc->batch - gpu_b),
                                 cb, t_submit, t_done, cpu_dur);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_dsp_logmel(bm_gpu_dsp *eng, const bm_dsp_logmel_desc *desc,
                            void *x_buf, void *mel_buf, void *out_buf,
                            double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mel_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        int any_priv = 0;
        bm_status st = validate_logmel_bufs(eng->dev, desc, 4u, xb, 0u, mb, 0u,
                                            ob, 0u, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if (any_priv &&
            (eng->mode == BM_DSP_CPU || eng->mode == BM_DSP_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint32_t nf = bm_dsp_stft_num_frames(&desc->stft);
        const uint32_t total_f = desc->stft.batch * nf;
        bm_dsp_mode run = eng->mode;
        if (run == BM_DSP_AUTO) {
            if (any_priv) {
                run = BM_DSP_GPU;
            } else if ((uint64_t)total_f * desc->stft.n_fft < 1048576ull) {
                run = BM_DSP_CPU;
            } else {
                run = BM_DSP_GPU;
            }
        }

        if (run == BM_DSP_CPU) {
            return bm_cpu_dsp_logmel(desc, (const float *)xb.contents,
                                     (const float *)mb.contents,
                                     (float *)ob.contents, 0u);
        }
        if (run == BM_DSP_HETERO && total_f < 2u) {
            run = BM_DSP_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        if (run == BM_DSP_GPU) {
            st = encode_logmel_range(eng, cb, eng->sync_scratch, desc, 0u,
                                     total_f, xb, 0u, mb, 0u, ob, 0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = hash_u64(desc->stft.batch, desc->stft.signal_len);
        key = hash_u64(key, desc->stft.n_fft);
        key = hash_u64(key, desc->stft.hop_len);
        key = hash_u64(key, desc->n_mels);
        const double frac =
            hetero_pick_frac_locked(eng, DSP_OP_LOGMEL, key, 0.82);
        uint32_t gpu_f = (uint32_t)llround((double)total_f * frac);
        if (total_f >= 128u) {
            gpu_f = (gpu_f + 32u) & ~63u;
        }
        if (gpu_f < 1u) {
            gpu_f = 1u;
        }
        if (gpu_f >= total_f) {
            gpu_f = total_f - 1u;
        }

        st = encode_logmel_range(eng, cb, eng->sync_scratch, desc, 0u, gpu_f,
                                 xb, 0u, mb, 0u, ob, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const int cal_wait =
            (gpu_ns_out != NULL) ||
            (eng->user_split_frac <= 0.0f && eng->hetero[DSP_OP_LOGMEL].calls < 4u);
        const uint64_t sig = ++eng->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:eng->event value:sig];
        }
        const uint64_t t_submit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_dsp_logmel_slice(
            desc, (const float *)xb.contents, (const float *)mb.contents,
            (float *)ob.contents, gpu_f, total_f - gpu_f,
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
            gpu_st = wait_dsp_event_spin(eng, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t t_done = bm_cpu_now_ns();
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(eng, DSP_OP_LOGMEL, (double)total_f,
                                 (double)gpu_f, (double)(total_f - gpu_f), cb,
                                 t_submit, t_done, cpu_dur);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_dsp_xcorr(bm_gpu_dsp *eng, const bm_dsp_xcorr_desc *desc,
                           void *x_buf, void *y_buf, void *r_buf,
                           double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)r_buf;
        int any_priv = 0;
        bm_status st = validate_xcorr_bufs(eng->dev, desc, 4u, xb, 0u, yb, 0u,
                                           rb, 0u, &any_priv);
        if (st != BM_OK) {
            return st;
        }
        if (any_priv &&
            (eng->mode == BM_DSP_CPU || eng->mode == BM_DSP_HETERO)) {
            return BM_ERR_ARG;
        }

        bm_dsp_mode run = eng->mode;
        if (run == BM_DSP_AUTO) {
            if (any_priv) {
                run = BM_DSP_GPU;
            } else if ((uint64_t)desc->batch * desc->signal_len < 131072ull) {
                run = BM_DSP_CPU;
            } else {
                run = BM_DSP_GPU;
            }
        }

        if (run == BM_DSP_CPU) {
            return bm_cpu_dsp_xcorr(desc, xb.contents,
                                    yb != nil ? yb.contents : NULL,
                                    (float *)rb.contents, 0u);
        }
        if (run == BM_DSP_HETERO && desc->batch < 2u) {
            run = BM_DSP_GPU;
        }

        pthread_mutex_lock(&eng->lock);
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        if (run == BM_DSP_GPU) {
            st = encode_xcorr_range(eng, cb, eng->sync_scratch, desc, 0u,
                                    desc->batch, xb, 0u, yb, 0u, rb, 0u);
            if (st == BM_OK) {
                st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = hash_u64((uint64_t)desc->dtype, desc->batch);
        key = hash_u64(key, desc->signal_len);
        key = hash_u64(key, desc->max_lag);
        const double frac =
            hetero_pick_frac_locked(eng, DSP_OP_XCORR, key, 0.70);
        uint32_t gpu_b = (uint32_t)llround((double)desc->batch * frac);
        if (gpu_b < 1u) {
            gpu_b = 1u;
        }
        if (gpu_b >= desc->batch) {
            gpu_b = desc->batch - 1u;
        }

        st = encode_xcorr_range(eng, cb, eng->sync_scratch, desc, 0u, gpu_b, xb,
                                0u, yb, 0u, rb, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        const int cal_wait = (gpu_ns_out != NULL) ||
                             (eng->user_split_frac <= 0.0f &&
                              eng->hetero[DSP_OP_XCORR].calls < 4u);
        const uint64_t sig = ++eng->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:eng->event value:sig];
        }
        const uint64_t t_submit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_dsp_xcorr_slice(
            desc, xb.contents, yb != nil ? yb.contents : NULL,
            (float *)rb.contents, gpu_b, desc->batch, eng->hetero_cpu_threads);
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
            gpu_st = wait_dsp_event_spin(eng, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t t_done = bm_cpu_now_ns();
        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(eng, DSP_OP_XCORR, (double)desc->batch,
                                 (double)gpu_b, (double)(desc->batch - gpu_b),
                                 cb, t_submit, t_done, cpu_dur);
        }
        pthread_mutex_unlock(&eng->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}
