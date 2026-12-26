// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/timing.h>
#include <baremetal/vmath.h>

#define BM_GPU_VMATH_MAX_N ((size_t)1u << 30)
#define BM_GPU_VMATH_SPIN_TIMEOUT_NS 10000000000ull
#define BM_GPU_VMATH_OP_COUNT 11

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static int is_buf_private(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static int off_ranges_overlap(size_t a, size_t b, size_t bytes)
{
    if (a < b) {
        return b - a < bytes;
    }
    return a - b < bytes;
}

static int check_buf_slice(id<MTLBuffer> buf, size_t off, size_t bytes)
{
    if (buf == nil || (off & 3u) != 0u) {
        return 0;
    }
    if (off > buf.length || bytes > buf.length - off) {
        return 0;
    }
    return 1;
}

static int valid_unary_op(bm_vmath_op op)
{
    return op >= BM_VMATH_EXP && op <= BM_VMATH_POW &&
           op != BM_VMATH_SINCOS && op != BM_VMATH_POW;
}

static int valid_mode(bm_vmath_mode mode)
{
    return mode >= BM_VMATH_AUTO && mode <= BM_VMATH_HETERO;
}

// ---------------------------------------------------------------------------
// Metal Shading Language source (compiled at runtime with MTLMathModeSafe).
// Each 32-wide SIMD group reads/writes 32 x 4 B = 128 B (one exact G16 cache
// line per load/store instruction), maximizing sustained DRAM bandwidth and
// avoiding float4 register pressure. Subnormal inputs and outputs are handled
// in integer arithmetic because G16 FP32 ALU instructions flush subnormals
// even under MTLMathModeSafe.
// ---------------------------------------------------------------------------

static const char vmath_msl_part1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct vmath_params {\n"
    "    uint n;\n"
    "};\n"
    "\n"
    "static inline void two_sum_f1(float a, float b, thread float &s, thread float &e) {\n"
    "    float sum = a + b;\n"
    "    float v = sum - a;\n"
    "    s = sum;\n"
    "    e = (a - (sum - v)) + (b - v);\n"
    "}\n"
    "\n"
    "static inline float pack_subnormal_from_scaled24(float scaled24) {\n"
    "    uint b = as_type<uint>(scaled24);\n"
    "    int e_sc = int(b >> 23) - 127;\n"
    "    int r = -102 - e_sc;\n"
    "    if (r <= 0) return scaled24 * 0x1.0p-24f;\n"
    "    if (r > 24) return 0.0f;\n"
    "    uint sig = (b & 0x007fffffu) | 0x00800000u;\n"
    "    uint q = (r < 24) ? (sig >> uint(r)) : 0u;\n"
    "    uint half_bit = 1u << uint(r - 1);\n"
    "    uint mask = (half_bit << 1) - 1u;\n"
    "    uint rem = sig & mask;\n"
    "    if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) q++;\n"
    "    return as_type<float>(q);\n"
    "}\n"
    "\n"
    "static inline float vmath_exp_norm_f1(float x) {\n"
    "    float k = rint(x * 1.4426950408889634f);\n"
    "    float r = fma(-k, 0.693145751953125f, x);\n"
    "    r = fma(-k, 1.428606765330187045e-6f, r);\n"
    "    float r2 = r * r;\n"
    "    float p23 = fma(0x1.5554dep-3f, r, 0x1.000000p-1f);\n"
    "    float p45 = fma(0x1.120b66p-7f, r, 0x1.5554b8p-5f);\n"
    "    float poly = fma(r2, fma(r2, fma(0x1.6d7580p-10f, r2, p45), p23), r);\n"
    "    float s = as_type<float>((int(k) + 127) << 23);\n"
    "    return fma(poly, s, s);\n"
    "}\n"
    "\n"
    "// ---- exp (<= 1 ULP, 1-compare normal fast path + exact integer-packed subnormal) ----\n"
    "static inline float vmath_exp_f1(float x) {\n"
    "    uint xi = as_type<uint>(x);\n"
    "    if ((xi & 0x7fffffffu) < 0x42ad47aeu) {\n"
    "        return vmath_exp_norm_f1(x);\n"
    "    }\n"
    "    if ((xi & 0x7fffffffu) > 0x7f800000u) return x;\n"
    "    if (x >= 88.72283935546875f) return INFINITY;\n"
    "    if (x <= -103.97208404541016f) return 0.0f;\n"
    "    float k = rint(x * 1.4426950408889634f);\n"
    "    float r = fma(-k, 0.693145751953125f, x);\n"
    "    r = fma(-k, 1.428606765330187045e-6f, r);\n"
    "    float r2 = r * r;\n"
    "    float p23 = fma(0x1.5554dep-3f, r, 0x1.000000p-1f);\n"
    "    float p45 = fma(0x1.120b66p-7f, r, 0x1.5554b8p-5f);\n"
    "    float poly = fma(r2, fma(r2, fma(0x1.6d7580p-10f, r2, p45), p23), r);\n"
    "    int ki = int(k);\n"
    "    if (ki < -125) {\n"
    "        int ks = ki + 24;\n"
    "        int k1 = ks >> 1;\n"
    "        int k2 = ks - k1;\n"
    "        float s1 = as_type<float>((k1 + 127) << 23);\n"
    "        float s2 = as_type<float>((k2 + 127) << 23);\n"
    "        return pack_subnormal_from_scaled24(fma(poly, s1, s1) * s2);\n"
    "    }\n"
    "    int k1 = ki >> 1;\n"
    "    int k2 = ki - k1;\n"
    "    float s1 = as_type<float>((k1 + 127) << 23);\n"
    "    float s2 = as_type<float>((k2 + 127) << 23);\n"
    "    return fma(poly, s1, s1) * s2;\n"
    "}\n"
    "\n"
    "// ---- exp2 (<= 1 ULP, double-float argument + exact integer-packed subnormal) ----\n"
    "static inline float vmath_exp2_dd_f1(float x_hi, float x_lo) {\n"
    "    if (isnan(x_hi)) return x_hi;\n"
    "    if (x_hi > 128.5f) return INFINITY;\n"
    "    if (x_hi < -150.5f) return 0.0f;\n"
    "    float k = rint(x_hi);\n"
    "    float r_hi = x_hi - k;\n"
    "    float r = r_hi + x_lo;\n"
    "    float r2 = r * r;\n"
    "    float p23 = fma(0x1.c6af6cp-5f, r, 0x1.ebfbe0p-3f);\n"
    "    float p45 = fma(0x1.5f0896p-10f, r, 0x1.3b29e4p-7f);\n"
    "    float hi_poly = r2 * fma(r2, fma(0x1.446d08p-13f, r2, p45), p23);\n"
    "    float lin_hi = r_hi * 0x1.62e430p-1f;\n"
    "    float lin_err = fma(r_hi, 0x1.62e430p-1f, -lin_hi);\n"
    "    float lin_lo = fma(x_lo, 0x1.62e430p-1f, fma(r_hi, -0x1.05c610p-29f, lin_err));\n"
    "    float poly = lin_hi + (lin_lo + hi_poly);\n"
    "    int ki = int(k);\n"
    "    if (ki >= -125 && ki <= 127) {\n"
    "        float s = as_type<float>((ki + 127) << 23);\n"
    "        return fma(poly, s, s);\n"
    "    }\n"
    "    if (ki < -125) {\n"
    "        int ks = ki + 24;\n"
    "        int k1 = ks >> 1;\n"
    "        int k2 = ks - k1;\n"
    "        float s1 = as_type<float>((k1 + 127) << 23);\n"
    "        float s2 = as_type<float>((k2 + 127) << 23);\n"
    "        return pack_subnormal_from_scaled24(fma(poly, s1, s1) * s2);\n"
    "    }\n"
    "    int k1 = ki >> 1;\n"
    "    int k2 = ki - k1;\n"
    "    float s1 = as_type<float>((k1 + 127) << 23);\n"
    "    float s2 = as_type<float>((k2 + 127) << 23);\n"
    "    return fma(poly, s1, s1) * s2;\n"
    "}\n"
    "\n"
    "static inline float vmath_exp2_f1(float x) {\n"
    "    return vmath_exp2_dd_f1(x, 0.0f);\n"
    "}\n"
    "\n"
    "// ---- log / log2 (<= 1 ULP, integer DAZ-proof subnormal normalization) ----\n"
    "static inline float vmath_log_f1(float x) {\n"
    "    uint xi = as_type<uint>(x);\n"
    "    uint ax = xi & 0x7fffffffu;\n"
    "    if (ax == 0u) return -INFINITY;\n"
    "    if (ax > 0x7f800000u) return x;\n"
    "    if ((xi & 0x80000000u) != 0u) return NAN;\n"
    "    if (xi == 0x7f800000u) return INFINITY;\n"
    "    int e_bias = 0;\n"
    "    if (xi < 0x00800000u) {\n"
    "        uint shift = clz(xi) - 8u;\n"
    "        xi = ((xi << shift) & 0x007fffffu) | 0x3f800000u;\n"
    "        e_bias = -126 - int(shift);\n"
    "    }\n"
    "    uint tmp = xi - 0x3f3504f3u;\n"
    "    int e = (as_type<int>(tmp) >> 23) + e_bias;\n"
    "    float m = as_type<float>((tmp & 0x007fffffu) + 0x3f3504f3u);\n"
    "    float r = m - 1.0f;\n"
    "    float r2 = r * r;\n"
    "    float r4 = r2 * r2;\n"
    "    float r8 = r4 * r4;\n"
    "    float p0 = fma(0x1.555548p-2f, r, -0x1.fffffep-2f);\n"
    "    float p1 = fma(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);\n"
    "    float p2 = fma(0x1.22463ep-3f, r, -0x1.548f8cp-3f);\n"
    "    float p3 = fma(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);\n"
    "    float poly = r2 * fma(r8, -0x1.4a4e3cp-4f, fma(r4, fma(r2, p3, p2), fma(r2, p1, p0)));\n"
    "    float ef = float(e);\n"
    "    float lo = fma(ef, 1.428606765330187045e-6f, poly);\n"
    "    float s, err;\n"
    "    two_sum_f1(ef * 0.693145751953125f, r, s, err);\n"
    "    return s + (err + lo);\n"
    "}\n"
    "\n"
    "static inline float vmath_log2_f1(float x) {\n"
    "    uint xi = as_type<uint>(x);\n"
    "    uint ax = xi & 0x7fffffffu;\n"
    "    if (ax == 0u) return -INFINITY;\n"
    "    if (ax > 0x7f800000u) return x;\n"
    "    if ((xi & 0x80000000u) != 0u) return NAN;\n"
    "    if (xi == 0x7f800000u) return INFINITY;\n"
    "    int e_bias = 0;\n"
    "    if (xi < 0x00800000u) {\n"
    "        uint shift = clz(xi) - 8u;\n"
    "        xi = ((xi << shift) & 0x007fffffu) | 0x3f800000u;\n"
    "        e_bias = -126 - int(shift);\n"
    "    }\n"
    "    uint tmp = xi - 0x3f3504f3u;\n"
    "    int e = (as_type<int>(tmp) >> 23) + e_bias;\n"
    "    float m = as_type<float>((tmp & 0x007fffffu) + 0x3f3504f3u);\n"
    "    float r = m - 1.0f;\n"
    "    float r2 = r * r;\n"
    "    float r4 = r2 * r2;\n"
    "    float r8 = r4 * r4;\n"
    "    float p0 = fma(0x1.ec709ap-2f, r, -0x1.715476p-1f);\n"
    "    float p1 = fma(0x1.277b70p-2f, r, -0x1.71576ap-2f);\n"
    "    float p2 = fma(0x1.a3b3c8p-3f, r, -0x1.eb41e6p-3f);\n"
    "    float p3 = fma(0x1.77e8bcp-3f, r, -0x1.83df38p-3f);\n"
    "    float poly = r2 * fma(r8, -0x1.c574f6p-4f, fma(r4, fma(r2, p3, p2), fma(r2, p1, p0)));\n"
    "    float r_hi = r * 0x1.715476p+0f;\n"
    "    float r_err = fma(r, 0x1.715476p+0f, -r_hi);\n"
    "    float r_lo = fma(r, 0x1.4ae0c0p-26f, r_err) + poly;\n"
    "    float s, err;\n"
    "    two_sum_f1(float(e), r_hi, s, err);\n"
    "    return s + (err + r_lo);\n"
    "}\n";

static const char vmath_msl_part2[] =
    "\n"
    "// ---- sin / cos / sincos (<= 1 ULP, Cody-Waite + 192-bit Payne-Hanek) ----\n"
    "static inline uint ph_word_at(uint idx) {\n"
    "    if (idx == 0u) return 0xa2f9836eu;\n"
    "    if (idx == 1u) return 0x4e441529u;\n"
    "    if (idx == 2u) return 0xfc2757d1u;\n"
    "    if (idx == 3u) return 0xf534ddc0u;\n"
    "    if (idx == 4u) return 0xdb629599u;\n"
    "    if (idx == 5u) return 0x3c439041u;\n"
    "    if (idx == 6u) return 0xfe5163abu;\n"
    "    if (idx == 7u) return 0xdebbc561u;\n"
    "    return 0u;\n"
    "}\n"
    "\n"
    "static inline uint ph_extract(uint p0) {\n"
    "    uint wi = p0 >> 5;\n"
    "    uint sh = p0 & 31u;\n"
    "    uint w0 = ph_word_at(wi);\n"
    "    if (sh == 0u) return w0;\n"
    "    uint w1 = ph_word_at(wi + 1u);\n"
    "    return (w0 << sh) | (w1 >> (32u - sh));\n"
    "}\n"
    "\n"
    "static inline void vmath_sincos_eval_f1(float r, float r_lo, uint q, uint sign_x,\n"
    "                                        thread float &so, thread float &co) {\n"
    "    float rr2 = r * r;\n"
    "    float rr2_err = fma(r, r, -rr2);\n"
    "    float r4 = rr2 * rr2;\n"
    "    float sp = fma(r4, fma(0x1.6dbe4cp-19f, rr2, -0x1.a013a8p-13f),\n"
    "                   fma(0x1.11110ep-7f, rr2, -0x1.555556p-3f));\n"
    "    float sr = r + fma(r * rr2, sp, r_lo * fma(-0.5f, rr2, 1.0f));\n"
    "    float cp = fma(r4, fma(-0x1.252474p-22f, rr2, 0x1.a015c6p-16f),\n"
    "                   fma(-0x1.6c16c0p-10f, rr2, 0x1.555556p-5f));\n"
    "    float half_r2 = 0.5f * rr2;\n"
    "    float c_hi = 1.0f - half_r2;\n"
    "    float c_lo = (1.0f - c_hi) - half_r2;\n"
    "    float cr = c_hi + fma(r4, cp, fma(-r, r_lo, fma(-0.5f, rr2_err, c_lo)));\n"
    "    bool sw = (q & 1u) != 0u;\n"
    "    float s = sw ? cr : sr;\n"
    "    float c = sw ? sr : cr;\n"
    "    uint s_neg = sign_x ^ ((q & 2u) << 30);\n"
    "    uint c_neg = ((q + 1u) & 2u) << 30;\n"
    "    so = as_type<float>(as_type<uint>(s) ^ s_neg);\n"
    "    co = as_type<float>(as_type<uint>(c) ^ c_neg);\n"
    "}\n"
    "\n"
    "static inline void vmath_sincos_f1(float x, thread float &so, thread float &co) {\n"
    "    uint xi = as_type<uint>(x);\n"
    "    uint ax = xi & 0x7fffffffu;\n"
    "    if (ax >= 0x7f800000u) { so = NAN; co = NAN; return; }\n"
    "    if (ax < 0x00800000u) { so = x; co = 1.0f; return; }\n"
    "    uint sign_x = xi & 0x80000000u;\n"
    "    float a = as_type<float>(ax);\n"
    "    float r, r_lo;\n"
    "    uint q;\n"
    "    if (ax <= 0x46000000u) {\n"
    "        float qd = rint(a * 0x1.45f306p-1f);\n"
    "        q = uint(int(qd));\n"
    "        float r1 = fma(-qd, 0x1.920000p+0f, a);\n"
    "        float r2 = fma(-qd, 0x1.fb4000p-12f, r1);\n"
    "        float qp3 = qd * 0x1.444000p-24f;\n"
    "        float r3_hi, r3_lo;\n"
    "        two_sum_f1(r2, -qp3, r3_hi, r3_lo);\n"
    "        two_sum_f1(r3_hi, fma(-qd, 0x1.68c234p-39f, r3_lo), r, r_lo);\n"
    "    } else {\n"
    "        int e = int((ax >> 23) & 0xFFu) - 127;\n"
    "        ulong m = ulong((ax & 0x007FFFFFu) | 0x00800000u);\n"
    "        uint p0 = (e > 25) ? uint(e - 25) : 0u;\n"
    "        uint t2 = ph_extract(p0);\n"
    "        uint t1 = ph_extract(p0 + 32u);\n"
    "        uint t0 = ph_extract(p0 + 64u);\n"
    "        ulong p0u = m * ulong(t0);\n"
    "        ulong p1u = m * ulong(t1) + (p0u >> 32);\n"
    "        ulong p2u = m * ulong(t2) + (p1u >> 32);\n"
    "        ulong plo = ((p1u & 0xFFFFFFFFul) << 32) | (p0u & 0xFFFFFFFFul);\n"
    "        uint sh = uint(119 - (e - int(p0)) - 64);\n"
    "        q = uint((p2u >> sh) & 3ul);\n"
    "        ulong frac64 = (p2u << (64u - sh)) | (plo >> sh);\n"
    "        bool neg = (frac64 >= 0x8000000000000000ul);\n"
    "        if (neg) { q = (q + 1u) & 3u; }\n"
    "        ulong ufrac = neg ? (0ul - frac64) : frac64;\n"
    "        if (ufrac == 0ul) {\n"
    "            r = 0.0f; r_lo = 0.0f;\n"
    "        } else {\n"
    "            uint lz = uint(clz(ufrac));\n"
    "            ulong un = ufrac << lz;\n"
    "            float u_hi = float(uint(un >> 40));\n"
    "            float u_lo = float(uint((un >> 16) & 0xFFFFFFul));\n"
    "            float sc1 = as_type<float>((103u - lz) << 23);\n"
    "            float sc2 = as_type<float>((79u - lz) << 23);\n"
    "            float x_hi = u_hi * sc1;\n"
    "            float x_lo = u_lo * sc2;\n"
    "            r = x_hi * 0x1.921fb6p+0f;\n"
    "            float r_err = fma(x_hi, 0x1.921fb6p+0f, -r);\n"
    "            r_lo = fma(x_lo, 0x1.921fb6p+0f, fma(x_hi, -0x1.777a5cp-25f, r_err));\n"
    "            if (neg) { r = -r; r_lo = -r_lo; }\n"
    "        }\n"
    "    }\n"
    "    vmath_sincos_eval_f1(r, r_lo, q, sign_x, so, co);\n"
    "}\n"
    "\n"
    "static inline float vmath_sin_f1(float x) { float s, c; vmath_sincos_f1(x, s, c); return s; }\n"
    "static inline float vmath_cos_f1(float x) { float s, c; vmath_sincos_f1(x, s, c); return c; }\n"
    "\n"
    "// ---- tanh (<= 1 ULP, DAZ/FTZ-proof) ----\n"
    "static inline float vmath_tanh_f1(float x) {\n"
    "    uint xi = as_type<uint>(x);\n"
    "    uint ax = xi & 0x7fffffffu;\n"
    "    if (ax > 0x7f800000u || ax < 0x00800000u) return x;\n"
    "    float a = as_type<float>(ax);\n"
    "    float res;\n"
    "    if (a < 0.70f) {\n"
    "        float u = a * a;\n"
    "        float u2 = u * u;\n"
    "        float u4 = u2 * u2;\n"
    "        float q0 = fma(0x1.1110a8p-3f, u, -0x1.555554p-2f);\n"
    "        float q1 = fma(0x1.636ebcp-6f, u, -0x1.b9f32ap-5f);\n"
    "        float q2 = fma(0x1.0f3368p-9f, u, -0x1.0a3456p-7f);\n"
    "        res = fma(a * u, fma(u4, q2, fma(u2, q1, q0)), a);\n"
    "    } else if (a < 9.02f) {\n"
    "        float e2 = vmath_exp_norm_f1(a + a);\n"
    "        res = 1.0f - (2.0f / (e2 + 1.0f));\n"
    "    } else {\n"
    "        res = 1.0f;\n"
    "    }\n"
    "    return as_type<float>(as_type<uint>(res) | (xi & 0x80000000u));\n"
    "}\n"
    "\n"
    "// ---- erf (<= 1 ULP, DAZ/FTZ-proof) ----\n"
    "static inline float vmath_erf_f1(float x) {\n"
    "    uint xi = as_type<uint>(x);\n"
    "    uint ax = xi & 0x7fffffffu;\n"
    "    if (ax > 0x7f800000u || ax == 0u) return x;\n"
    "    if (ax < 0x00800000u) {\n"
    "        uint shift = clz(ax) - 8u;\n"
    "        float m = as_type<float>(((ax << shift) & 0x007fffffu) | 0x3f800000u);\n"
    "        int e_sc = (-126 - int(shift)) + 24;\n"
    "        float x_sc = m * as_type<float>(uint(e_sc + 127) << 23);\n"
    "        float mag = pack_subnormal_from_scaled24(x_sc * 0x1.20dd76p+0f);\n"
    "        return as_type<float>(as_type<uint>(mag) | (xi & 0x80000000u));\n"
    "    }\n"
    "    float a = as_type<float>(ax);\n"
    "    float res;\n"
    "    if (a <= 0.92f) {\n"
    "        float u = a * a;\n"
    "        float u2 = u * u;\n"
    "        float u4 = u2 * u2;\n"
    "        float p01 = fma(0x1.ce2e24p-4f, u, -0x1.812744p-2f);\n"
    "        float p23 = fma(0x1.54df1cp-8f, u, -0x1.b810e8p-6f);\n"
    "        float p45 = fma(0x1.5f958ep-14f, u, -0x1.ab1074p-11f);\n"
    "        float pu = fma(u4, p45, fma(u2, p23, p01));\n"
    "        res = fma(a, fma(u, pu, 0x1.06eba8p-3f), a);\n"
    "    } else if (a < 4.0f) {\n"
    "        float t = a - 2.0f;\n"
    "        float t2 = t * t;\n"
    "        float t4 = t2 * t2;\n"
    "        float q01 = fma(-0x1.ac325cp-2f, t, -0x1.5d6ccap+0f);\n"
    "        float q23 = fma(-0x1.0dc22ap-6f, t,  0x1.385108p-4f);\n"
    "        float q45 = fma(-0x1.80730cp-11f, t, 0x1.d40a0ap-9f);\n"
    "        float q67 = fma(-0x1.4d8b60p-16f, t, 0x1.1bd014p-13f);\n"
    "        float ql = fma(t4, fma(t4, 0x1.b93140p-20f, fma(t2, q67, q45)), fma(t2, q23, q01));\n"
    "        float a2_hi = a * a;\n"
    "        float a2_lo = fma(a, a, -a2_hi);\n"
    "        float ex = vmath_exp_norm_f1(ql - a2_hi);\n"
    "        res = fma(ex, a2_lo, 1.0f - ex);\n"
    "    } else {\n"
    "        res = 1.0f;\n"
    "    }\n"
    "    return as_type<float>(as_type<uint>(res) | (xi & 0x80000000u));\n"
    "}\n";

static const char vmath_msl_part3[] =
    "\n"
    "// ---- cbrt (<= 1 ULP, DAZ-proof integer subnormals, 1 exact Halley step) ----\n"
    "static inline float vmath_cbrt_f1(float x) {\n"
    "    uint xi = as_type<uint>(x);\n"
    "    uint ab = xi & 0x7fffffffu;\n"
    "    if (ab == 0u || ab >= 0x7f800000u) return x;\n"
    "    int e_unb;\n"
    "    float m;\n"
    "    if (ab < 0x00800000u) {\n"
    "        uint shift = clz(ab) - 8u;\n"
    "        m = as_type<float>(((ab << shift) & 0x007fffffu) | 0x3f800000u);\n"
    "        e_unb = -126 - int(shift);\n"
    "    } else {\n"
    "        m = as_type<float>((ab & 0x007fffffu) | 0x3f800000u);\n"
    "        e_unb = int(ab >> 23) - 127;\n"
    "    }\n"
    "    int e_off = e_unb + 150;\n"
    "    int q_off = int((long(e_off) * 0x55555556l) >> 32);\n"
    "    int rem = e_off - 3 * q_off;\n"
    "    int q = q_off - 50;\n"
    "    float m2 = m * m;\n"
    "    float p01 = fma(0x1.6fb194p-1f, m, 0x1.0392e8p-1f);\n"
    "    float p23 = fma(0x1.60a044p-4f, m, -0x1.33d2eap-2f);\n"
    "    float y0 = fma(m2, fma(m2, -0x1.5b7692p-7f, p23), p01);\n"
    "    float y2 = y0 * y0;\n"
    "    float y2_err = fma(y0, y0, -y2);\n"
    "    float y3_hi = y2 * y0;\n"
    "    float y3_diff = fma(y2_err, y0, fma(y2, y0, -m));\n"
    "    float delta = -y0 * (y3_diff / fma(2.0f, y3_hi, m));\n"
    "    float c_hi = (rem == 0) ? 1.0f : ((rem == 1) ? 0x1.428a30p+0f : 0x1.965feap+0f);\n"
    "    float c_lo = (rem == 0) ? 0.0f : ((rem == 1) ? -0x1.cd22f2p-26f : 0x1.4f5ba2p-25f);\n"
    "    float p_hi = y0 * c_hi;\n"
    "    float p_err = fma(y0, c_hi, -p_hi);\n"
    "    float y = p_hi + fma(delta, c_hi, fma(y0, c_lo, p_err));\n"
    "    float scale = as_type<float>(uint(q + 127) << 23);\n"
    "    return as_type<float>(as_type<uint>(y * scale) | (xi & 0x80000000u));\n"
    "}\n"
    "\n"
    "// ---- pow (<= 2 ULP, zero-LUT double-float + DAZ/FTZ-proof Annex F) ----\n"
    "static inline bool is_odd_int_f1(uint ay_b) {\n"
    "    if (ay_b < 0x3f800000u || ay_b >= 0x4b800000u) return false;\n"
    "    float ay = as_type<float>(ay_b);\n"
    "    if (trunc(ay) != ay) return false;\n"
    "    return (uint(ay) & 1u) != 0u;\n"
    "}\n"
    "\n"
    "static inline float vmath_pow_pos_core(uint xi, int e_bias, float y) {\n"
    "    uint tmp = xi - 0x3f3504f3u;\n"
    "    int e = (as_type<int>(tmp) >> 23) + e_bias;\n"
    "    float m = as_type<float>((tmp & 0x007fffffu) + 0x3f3504f3u);\n"
    "    float num = m - 1.0f;\n"
    "    float den_hi = 1.0f + m;\n"
    "    float den_lo = m - (den_hi - 1.0f);\n"
    "    float inv_d = 1.0f / den_hi;\n"
    "    float u_hi = num * inv_d;\n"
    "    float u_lo = fma(-u_hi, den_lo, fma(-u_hi, den_hi, num)) * inv_d;\n"
    "    float u2_hi = u_hi * u_hi;\n"
    "    float u2_lo = fma(u_hi, u_hi, -u2_hi);\n"
    "    float u3_hi = u2_hi * u_hi;\n"
    "    float u3_lo = fma(u2_hi, u_hi, -u3_hi) + fma(3.0f * u2_hi, u_lo, u2_lo * u_hi);\n"
    "    float t3_hi = u3_hi * 0x1.ec709ep-1f;\n"
    "    float t3_lo = fma(u3_hi, 0x1.ec709ep-1f, -t3_hi) +\n"
    "                  fma(u3_lo, 0x1.ec709ep-1f, u3_hi * -0x1.e2fe00p-28f);\n"
    "    float u5 = u3_hi * u2_hi;\n"
    "    float t5 = u5 * fma(u2_hi, fma(u2_hi, fma(u2_hi, 0x1.0c9a84p-2f, 0x1.484b14p-2f), 0x1.a61762p-2f), 0x1.2776c6p-1f);\n"
    "    float lm_hi = u_hi * 0x1.715476p+1f;\n"
    "    float tp_err = fma(u_hi, 0x1.715476p+1f, -lm_hi);\n"
    "    float lm_lo = fma(u_lo, 0x1.715476p+1f, fma(u_hi, 0x1.4ae0c0p-25f, tp_err)) + (t3_lo + t5);\n"
    "    float m_s, m_e;\n"
    "    two_sum_f1(lm_hi, t3_hi, m_s, m_e);\n"
    "    lm_lo += m_e;\n"
    "    float l_hi, l_err;\n"
    "    two_sum_f1(float(e), m_s, l_hi, l_err);\n"
    "    float l_s, l_e;\n"
    "    two_sum_f1(l_hi, l_err + lm_lo, l_s, l_e);\n"
    "    float p_hi = y * l_s;\n"
    "    if (p_hi > 129.0f) return INFINITY;\n"
    "    if (p_hi < -151.0f) return 0.0f;\n"
    "    float p_err = fma(y, l_s, -p_hi);\n"
    "    float ps, pe;\n"
    "    two_sum_f1(p_hi, fma(y, l_e, p_err), ps, pe);\n"
    "    return vmath_exp2_dd_f1(ps, pe);\n"
    "}\n"
    "\n"
    "static inline float vmath_pow_pos_sub(uint xi, float y, uint ay_b) {\n"
    "    if (ay_b < 0x00800000u) return 1.0f;\n"
    "    int e_bias = 0;\n"
    "    if (xi < 0x00800000u) {\n"
    "        uint shift = clz(xi) - 8u;\n"
    "        xi = ((xi << shift) & 0x007fffffu) | 0x3f800000u;\n"
    "        e_bias = -126 - int(shift);\n"
    "    }\n"
    "    return vmath_pow_pos_core(xi, e_bias, y);\n"
    "}\n"
    "\n"
    "static inline float vmath_pow_f1(float x, float y) {\n"
    "    uint xi = as_type<uint>(x);\n"
    "    uint yi = as_type<uint>(y);\n"
    "    uint ay_b = yi & 0x7fffffffu;\n"
    "    if (((xi - 0x00800000u) < 0x7f000000u) &&\n"
    "        (ay_b >= 0x00800000u && ay_b <= 0x5368d4a5u)) {\n"
    "        return vmath_pow_pos_core(xi, 0, y);\n"
    "    }\n"
    "    uint ax_b = xi & 0x7fffffffu;\n"
    "    if (ay_b == 0u || xi == 0x3f800000u) return 1.0f;\n"
    "    if (ax_b > 0x7f800000u || ay_b > 0x7f800000u) return NAN;\n"
    "    if (xi == 0xbf800000u && ay_b == 0x7f800000u) return 1.0f;\n"
    "    bool y_neg = (yi & 0x80000000u) != 0u;\n"
    "    bool x_neg = (xi & 0x80000000u) != 0u;\n"
    "    if (ax_b == 0u) {\n"
    "        bool odd = is_odd_int_f1(ay_b);\n"
    "        if (y_neg) return odd ? as_type<float>(0x7f800000u | (xi & 0x80000000u)) : INFINITY;\n"
    "        return odd ? x : 0.0f;\n"
    "    }\n"
    "    if (ay_b == 0x7f800000u) {\n"
    "        if (ax_b < 0x3f800000u) return y_neg ? INFINITY : 0.0f;\n"
    "        return y_neg ? 0.0f : INFINITY;\n"
    "    }\n"
    "    if (ax_b == 0x7f800000u) {\n"
    "        if (!x_neg) return y_neg ? 0.0f : INFINITY;\n"
    "        bool odd = is_odd_int_f1(ay_b);\n"
    "        if (!y_neg) return odd ? -INFINITY : INFINITY;\n"
    "        return odd ? -0.0f : 0.0f;\n"
    "    }\n"
    "    if (x_neg) {\n"
    "        if (ay_b < 0x3f800000u || trunc(y) != y) return NAN;\n"
    "        float res = vmath_pow_pos_sub(ax_b, y, ay_b);\n"
    "        return is_odd_int_f1(ay_b) ? as_type<float>(as_type<uint>(res) ^ 0x80000000u) : res;\n"
    "    }\n"
    "    return vmath_pow_pos_sub(ax_b, y, ay_b);\n"
    "}\n"
    "\n"
    "// ---- Coalesced 128-byte-cacheline scalar float kernels (1 elem/thread) ----\n"
    "#define DEFINE_UNARY_KERNEL(NAME, FN1) \\\n"
    "kernel void k_##NAME(device const float *x [[buffer(0)]], \\\n"
    "                     device float *y [[buffer(1)]], \\\n"
    "                     constant vmath_params &p [[buffer(2)]], \\\n"
    "                     uint gid [[thread_position_in_grid]]) { \\\n"
    "    if (gid < p.n) { \\\n"
    "        y[gid] = FN1(x[gid]); \\\n"
    "    } \\\n"
    "}\n"
    "\n"
    "DEFINE_UNARY_KERNEL(exp,  vmath_exp_f1)\n"
    "DEFINE_UNARY_KERNEL(exp2, vmath_exp2_f1)\n"
    "DEFINE_UNARY_KERNEL(log,  vmath_log_f1)\n"
    "DEFINE_UNARY_KERNEL(log2, vmath_log2_f1)\n"
    "DEFINE_UNARY_KERNEL(sin,  vmath_sin_f1)\n"
    "DEFINE_UNARY_KERNEL(cos,  vmath_cos_f1)\n"
    "DEFINE_UNARY_KERNEL(tanh, vmath_tanh_f1)\n"
    "DEFINE_UNARY_KERNEL(erf,  vmath_erf_f1)\n"
    "DEFINE_UNARY_KERNEL(cbrt, vmath_cbrt_f1)\n"
    "\n"
    "kernel void k_sincos(device const float *x [[buffer(0)]],\n"
    "                     device float *so [[buffer(1)]],\n"
    "                     device float *co [[buffer(2)]],\n"
    "                     constant vmath_params &p [[buffer(3)]],\n"
    "                     uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < p.n) {\n"
    "        float sv, cv;\n"
    "        vmath_sincos_f1(x[gid], sv, cv);\n"
    "        so[gid] = sv;\n"
    "        co[gid] = cv;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pow(device const float *x [[buffer(0)]],\n"
    "                  device const float *y [[buffer(1)]],\n"
    "                  device float *z [[buffer(2)]],\n"
    "                  constant vmath_params &p [[buffer(3)]],\n"
    "                  uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < p.n) {\n"
    "        z[gid] = vmath_pow_f1(x[gid], y[gid]);\n"
    "    }\n"
    "}\n";

typedef struct vmath_params {
    uint32_t n;
} vmath_params;

// ---------------------------------------------------------------------------
// Per-device cached MTLLibrary and compute pipeline states
// ---------------------------------------------------------------------------

typedef struct vmath_pso_bundle {
    uint64_t registry_id;
    id<MTLComputePipelineState> pso[BM_GPU_VMATH_OP_COUNT];
    uint32_t max_tg[BM_GPU_VMATH_OP_COUNT];
} vmath_pso_bundle;

static pthread_mutex_t g_vmath_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static vmath_pso_bundle g_vmath_cache[4];
static size_t g_vmath_cache_cnt = 0u;

struct bm_gpu_vmath {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t event_val;
    bm_vmath_mode mode;
    float forced_split;
    double auto_gpu_frac[BM_GPU_VMATH_OP_COUNT][2];
    double c_gpu_ns[BM_GPU_VMATH_OP_COUNT][2];
    double c_cpu_ns[BM_GPU_VMATH_OP_COUNT][2];
    uint64_t hetero_calls[BM_GPU_VMATH_OP_COUNT][2];
    id<MTLComputePipelineState> pso[BM_GPU_VMATH_OP_COUNT];
    uint32_t max_tg[BM_GPU_VMATH_OP_COUNT];
    pthread_mutex_t lock;
};

static const char *const k_op_names[BM_GPU_VMATH_OP_COUNT] = {
    "exp", "exp2", "log", "log2", "sin", "cos",
    "sincos", "tanh", "erf", "cbrt", "pow",
};

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            NSString *fn_name,
                                            char *message,
                                            size_t message_size)
{
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        set_msg(message, message_size, "vmath Metal function missing");
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithDescriptor:desc
                                           options:MTLPipelineOptionNone
                                        reflection:nil
                                             error:&err];
    if (pso == nil) {
        set_msg(message, message_size,
                err != nil ? err.localizedDescription.UTF8String
                           : "vmath pipeline creation failed");
        return nil;
    }
    return pso;
}

static uint32_t clamp_tg(NSUInteger max_t)
{
    if (max_t >= 1024u) {
        return 1024u;
    }
    uint32_t v = (uint32_t)(max_t & ~(NSUInteger)31u);
    return v >= 32u ? v : 32u;
}

static bm_status acquire_vmath_bundle(id<MTLDevice> dev, bm_gpu_vmath *eng,
                                      char *message, size_t message_size)
{
    uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_vmath_cache_mu);
    for (size_t i = 0u; i < g_vmath_cache_cnt; i++) {
        if (g_vmath_cache[i].registry_id == rid) {
            for (int op = 0; op < BM_GPU_VMATH_OP_COUNT; op++) {
                eng->pso[op] = g_vmath_cache[i].pso[op];
                eng->max_tg[op] = g_vmath_cache[i].max_tg[op];
            }
            pthread_mutex_unlock(&g_vmath_cache_mu);
            return BM_OK;
        }
    }
    pthread_mutex_unlock(&g_vmath_cache_mu);

    NSString *src = [NSString
        stringWithFormat:@"%s%s%s", vmath_msl_part1, vmath_msl_part2,
                         vmath_msl_part3];
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        set_msg(message, message_size,
                err != nil ? err.localizedDescription.UTF8String
                           : "vmath Metal shader compilation failed");
        return BM_ERR_METAL;
    }

    for (int op = 0; op < BM_GPU_VMATH_OP_COUNT; op++) {
        NSString *nm = [NSString stringWithFormat:@"k_%s", k_op_names[op]];
        eng->pso[op] = make_pso(dev, lib, nm, message, message_size);
        if (eng->pso[op] == nil) {
            return BM_ERR_METAL;
        }
        eng->max_tg[op] = clamp_tg(eng->pso[op].maxTotalThreadsPerThreadgroup);
    }

    pthread_mutex_lock(&g_vmath_cache_mu);
    int found = 0;
    for (size_t i = 0u; i < g_vmath_cache_cnt; i++) {
        if (g_vmath_cache[i].registry_id == rid) {
            found = 1;
            break;
        }
    }
    if (!found && g_vmath_cache_cnt < 4u) {
        vmath_pso_bundle *slot = &g_vmath_cache[g_vmath_cache_cnt++];
        slot->registry_id = rid;
        for (int op = 0; op < BM_GPU_VMATH_OP_COUNT; op++) {
            slot->pso[op] = eng->pso[op];
            slot->max_tg[op] = eng->max_tg[op];
        }
    }
    pthread_mutex_unlock(&g_vmath_cache_mu);
    return BM_OK;
}

static bm_status wait_cb_event(id<MTLSharedEvent> ev, uint64_t sig,
                               id<MTLCommandBuffer> cb)
{
    uint64_t t0 = bm_cpu_now_ns();
    while (ev.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - t0 > BM_GPU_VMATH_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// Lifecycle & split control
// ---------------------------------------------------------------------------

bm_status bm_gpu_vmath_create(void *device, void *queue, bm_vmath_mode mode,
                              bm_gpu_vmath **out, char *message,
                              size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid vmath engine arguments");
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
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size, "failed to create shared event");
            return BM_ERR_METAL;
        }

        bm_gpu_vmath *eng = (bm_gpu_vmath *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
        eng->device = dev;
        eng->queue = q;
        eng->event = ev;
        eng->mode = mode;
        eng->forced_split = 0.0f;
        for (int op = 0; op < BM_GPU_VMATH_OP_COUNT; op++) {
            eng->auto_gpu_frac[op][0] = (op == BM_VMATH_POW) ? 0.78 : 0.72;
            eng->auto_gpu_frac[op][1] = 0.95;
        }

        bm_status st = acquire_vmath_bundle(dev, eng, message, message_size);
        if (st != BM_OK) {
            bm_gpu_vmath_free(eng);
            return st;
        }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_vmath_free(bm_gpu_vmath *eng)
{
    if (eng == NULL) {
        return;
    }
    for (int op = 0; op < BM_GPU_VMATH_OP_COUNT; op++) {
        eng->pso[op] = nil;
    }
    eng->event = nil;
    eng->queue = nil;
    eng->device = nil;
    pthread_mutex_destroy(&eng->lock);
    free(eng);
}

bm_status bm_gpu_vmath_set_split(bm_gpu_vmath *eng, float gpu_frac)
{
    if (eng == NULL || isnan(gpu_frac) || isinf(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->forced_split = gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Metal encoding helpers (no host waits)
// ---------------------------------------------------------------------------

static uint32_t pick_tg(const bm_gpu_vmath *eng, bm_vmath_op op, size_t n)
{
    uint32_t mx = eng->max_tg[op];
    uint32_t cap = (n >= 4194304u) ? 1024u : 512u;
    return mx < cap ? mx : cap;
}

static uint32_t pick_ntg(size_t n, uint32_t tg)
{
    return (uint32_t)((n + (size_t)tg - 1u) / (size_t)tg);
}

static bm_status encode_unary_raw(const bm_gpu_vmath *eng,
                                  id<MTLCommandBuffer> cb, bm_vmath_op op,
                                  size_t n, id<MTLBuffer> xb, size_t x_off,
                                  id<MTLBuffer> yb, size_t y_off)
{
    if (n == 0u) {
        return BM_OK;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    vmath_params p = {(uint32_t)n};
    uint32_t tg = pick_tg(eng, op, n);
    uint32_t ntg = pick_ntg(n, tg);
    [enc setComputePipelineState:eng->pso[op]];
    [enc setBuffer:xb offset:x_off atIndex:0];
    [enc setBuffer:yb offset:y_off atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sincos_raw(const bm_gpu_vmath *eng,
                                   id<MTLCommandBuffer> cb, size_t n,
                                   id<MTLBuffer> xb, size_t x_off,
                                   id<MTLBuffer> sb, size_t s_off,
                                   id<MTLBuffer> cb_out, size_t c_off)
{
    if (n == 0u) {
        return BM_OK;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    vmath_params p = {(uint32_t)n};
    uint32_t tg = pick_tg(eng, BM_VMATH_SINCOS, n);
    uint32_t ntg = pick_ntg(n, tg);
    [enc setComputePipelineState:eng->pso[BM_VMATH_SINCOS]];
    [enc setBuffer:xb offset:x_off atIndex:0];
    [enc setBuffer:sb offset:s_off atIndex:1];
    [enc setBuffer:cb_out offset:c_off atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_pow_raw(const bm_gpu_vmath *eng,
                                id<MTLCommandBuffer> cb, size_t n,
                                id<MTLBuffer> xb, size_t x_off,
                                id<MTLBuffer> yb, size_t y_off,
                                id<MTLBuffer> zb, size_t z_off)
{
    if (n == 0u) {
        return BM_OK;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    vmath_params p = {(uint32_t)n};
    uint32_t tg = pick_tg(eng, BM_VMATH_POW, n);
    uint32_t ntg = pick_ntg(n, tg);
    [enc setComputePipelineState:eng->pso[BM_VMATH_POW]];
    [enc setBuffer:xb offset:x_off atIndex:0];
    [enc setBuffer:yb offset:y_off atIndex:1];
    [enc setBuffer:zb offset:z_off atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Whole-machine adaptive split helper (called under eng->lock)
// ---------------------------------------------------------------------------

static int hetero_regime(size_t n)
{
    // Above 24M elements (288+ MiB), working sets exceed SLC and saturate
    // unified DRAM; keeping CPU share near 5% maximizes aggregate bandwidth
    // without stealing DRAM channels from the 20-core GPU.
    return (n >= 25165824u) ? 1 : 0;
}

static size_t pick_gpu_split_locked(const bm_gpu_vmath *eng, bm_vmath_op op,
                                    size_t n)
{
    int rg = hetero_regime(n);
    double frac = (eng->forced_split > 0.0f) ? (double)eng->forced_split
                                             : eng->auto_gpu_frac[op][rg];
    if (frac >= 1.0) {
        return n;
    }
    size_t gn = (size_t)(frac * (double)n);
    if (n >= 64u) {
        gn &= ~(size_t)31u;
        if (gn < 32u) {
            gn = 32u;
        }
        if (gn >= n) {
            gn = (n - 1u) & ~(size_t)31u;
        }
    }
    return gn;
}

static void update_split_locked(bm_gpu_vmath *eng, bm_vmath_op op, size_t n,
                                size_t gn, size_t cn, uint64_t t_cpu,
                                uint64_t t_gpu, double gpu_dur_ns,
                                bool have_ts)
{
    if (eng->forced_split > 0.0f || gn == 0u || cn == 0u || t_cpu == 0u ||
        t_gpu == 0u) {
        return;
    }
    int rg = hetero_regime(n);
    const double lo_f = rg ? 0.90 : 0.40;
    const double hi_f = rg ? 0.97 : 0.92;
    const double t_launch = 40000.0;
    double obs_cpu = (double)t_cpu / (double)cn;
    if (eng->c_cpu_ns[op][rg] <= 0.0) {
        eng->c_cpu_ns[op][rg] = obs_cpu;
    } else {
        eng->c_cpu_ns[op][rg] = 0.65 * eng->c_cpu_ns[op][rg] + 0.35 * obs_cpu;
    }
    if (!rg && have_ts && gpu_dur_ns > 0.0) {
        double obs_gpu = gpu_dur_ns / (double)gn;
        if (eng->c_gpu_ns[op][rg] <= 0.0) {
            eng->c_gpu_ns[op][rg] = obs_gpu;
        } else {
            eng->c_gpu_ns[op][rg] =
                0.5 * eng->c_gpu_ns[op][rg] + 0.5 * obs_gpu;
        }
        double denom =
            (eng->c_gpu_ns[op][rg] + eng->c_cpu_ns[op][rg]) * (double)n;
        if (denom > 0.0) {
            double f_tgt =
                (eng->c_cpu_ns[op][rg] * (double)n - t_launch) / denom;
            if (f_tgt < lo_f) {
                f_tgt = lo_f;
            } else if (f_tgt > hi_f) {
                f_tgt = hi_f;
            }
            eng->auto_gpu_frac[op][rg] =
                0.25 * eng->auto_gpu_frac[op][rg] + 0.75 * f_tgt;
        }
    } else if (eng->c_cpu_ns[op][rg] > 0.0) {
        int64_t wait_ns = (int64_t)t_gpu - (int64_t)t_cpu;
        double thresh = (double)t_cpu * (rg ? 0.06 : 0.03);
        double step = rg ? 0.005 : 0.015;
        if ((double)wait_ns > thresh) {
            eng->auto_gpu_frac[op][rg] -= step;
            if (eng->auto_gpu_frac[op][rg] < lo_f) {
                eng->auto_gpu_frac[op][rg] = lo_f;
            }
        } else if (wait_ns < 5000) {
            eng->auto_gpu_frac[op][rg] += step;
            if (eng->auto_gpu_frac[op][rg] > hi_f) {
                eng->auto_gpu_frac[op][rg] = hi_f;
            }
        }
    }
    eng->hetero_calls[op][rg]++;
}

static bm_vmath_mode resolve_mode(bm_vmath_mode mode, bm_vmath_op op, size_t n,
                                  bool any_private)
{
    if (mode != BM_VMATH_AUTO) {
        return mode;
    }
    if (any_private) {
        return BM_VMATH_GPU;
    }
    size_t cpu_cut = (op == BM_VMATH_POW || op == BM_VMATH_ERF ||
                      op == BM_VMATH_SINCOS)
                         ? 262144u
                         : 131072u;
    if (n <= cpu_cut) {
        return BM_VMATH_CPU;
    }
    if (n >= 1048576u) {
        return BM_VMATH_HETERO;
    }
    return BM_VMATH_GPU;
}

// ---------------------------------------------------------------------------
// Public C11 GPU & Whole-Machine API
// ---------------------------------------------------------------------------

bm_status bm_gpu_vmath_unary_encode(bm_gpu_vmath *eng, void *command_buffer,
                                    bm_vmath_op op, size_t n, void *x_buf,
                                    size_t x_off, void *y_buf, size_t y_off)
{
    if (eng == NULL || command_buffer == NULL || !valid_unary_op(op) ||
        n > BM_GPU_VMATH_MAX_N) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        size_t bytes = n * sizeof(float);
        if (!check_buf_slice(xb, x_off, bytes) ||
            !check_buf_slice(yb, y_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (xb == yb && x_off != y_off &&
            off_ranges_overlap(x_off, y_off, bytes)) {
            return BM_ERR_ARG;
        }
        return encode_unary_raw(eng, cb, op, n, xb, x_off, yb, y_off);
    }
}

bm_status bm_gpu_vmath_unary(bm_gpu_vmath *eng, bm_vmath_op op, size_t n,
                             void *x_buf, size_t x_off, void *y_buf,
                             size_t y_off, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || !valid_unary_op(op) || n > BM_GPU_VMATH_MAX_N) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        size_t bytes = n * sizeof(float);
        if (!check_buf_slice(xb, x_off, bytes) ||
            !check_buf_slice(yb, y_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (xb == yb && x_off != y_off &&
            off_ranges_overlap(x_off, y_off, bytes)) {
            return BM_ERR_ARG;
        }
        bool any_priv = is_buf_private(xb) || is_buf_private(yb);
        if ((eng->mode == BM_VMATH_CPU || eng->mode == BM_VMATH_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        bm_vmath_mode eff = resolve_mode(eng->mode, op, n, any_priv);
        if (eff == BM_VMATH_CPU) {
            const float *xp = (const float *)((const uint8_t *)xb.contents + x_off);
            float *yp = (float *)((uint8_t *)yb.contents + y_off);
            return bm_cpu_vmath_unary_f32(op, n, xp, yp, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_VMATH_HETERO && n < 64u && eng->forced_split == 0.0f) {
            eff = BM_VMATH_GPU;
        }
        bm_status st = BM_OK;
        if (eff == BM_VMATH_GPU) {
            id<MTLCommandBuffer> cb =
                [eng->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                st = encode_unary_raw(eng, cb, op, n, xb, x_off, yb, y_off);
                if (st == BM_OK) {
                    if (gpu_ns_out != NULL) {
                        [cb commit];
                        pthread_mutex_unlock(&eng->lock);
                        [cb waitUntilCompleted];
                        pthread_mutex_lock(&eng->lock);
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            st = BM_ERR_GPU;
                        } else if (cb.GPUEndTime > cb.GPUStartTime) {
                            *gpu_ns_out = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                        }
                    } else {
                        uint64_t sig = ++eng->event_val;
                        [cb encodeSignalEvent:eng->event value:sig];
                        [cb commit];
                        pthread_mutex_unlock(&eng->lock);
                        st = wait_cb_event(eng->event, sig, cb);
                        pthread_mutex_lock(&eng->lock);
                    }
                }
            }
        } else {
            size_t gn = pick_gpu_split_locked(eng, op, n);
            size_t cn = n - gn;
            id<MTLCommandBuffer> cb = nil;
            uint64_t sig = 0u;
            int rg = hetero_regime(n);
            bool need_ts = (gpu_ns_out != NULL) ||
                           (eng->forced_split == 0.0f && rg == 0 &&
                            eng->hetero_calls[op][rg] < 4u);
            if (gn > 0u) {
                cb = [eng->queue commandBufferWithUnretainedReferences];
                if (cb == nil) {
                    st = BM_ERR_METAL;
                } else {
                    st = encode_unary_raw(eng, cb, op, gn, xb, x_off, yb, y_off);
                }
            }
            if (st == BM_OK) {
                if (gn > 0u && !need_ts) {
                    sig = ++eng->event_val;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                uint64_t t0 = bm_cpu_now_ns();
                if (gn > 0u) {
                    [cb commit];
                }
                bm_status cpu_st = BM_OK;
                if (cn > 0u) {
                    const float *xp =
                        (const float *)((const uint8_t *)xb.contents + x_off) + gn;
                    float *yp =
                        (float *)((uint8_t *)yb.contents + y_off) + gn;
                    cpu_st = bm_cpu_vmath_unary_f32(op, cn, xp, yp, 0u);
                }
                uint64_t t_cpu = bm_cpu_now_ns() - t0;
                bm_status gpu_st = BM_OK;
                double gpu_dur = 0.0;
                if (gn > 0u) {
                    if (need_ts) {
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            gpu_st = BM_ERR_GPU;
                        } else if (cb.GPUEndTime > cb.GPUStartTime) {
                            gpu_dur = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                            if (gpu_ns_out != NULL) {
                                *gpu_ns_out = gpu_dur;
                            }
                        }
                    } else {
                        gpu_st = wait_cb_event(eng->event, sig, cb);
                    }
                }
                uint64_t t_gpu = bm_cpu_now_ns() - t0;
                if (cpu_st != BM_OK) {
                    st = cpu_st;
                } else if (gpu_st != BM_OK) {
                    st = gpu_st;
                } else {
                    update_split_locked(eng, op, n, gn, cn, t_cpu, t_gpu,
                                        gpu_dur, need_ts);
                }
            }
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_vmath_sincos_encode(bm_gpu_vmath *eng, void *command_buffer,
                                     size_t n, void *x_buf, size_t x_off,
                                     void *s_buf, size_t s_off, void *c_buf,
                                     size_t c_off)
{
    if (eng == NULL || command_buffer == NULL || n > BM_GPU_VMATH_MAX_N) {
        return BM_ERR_ARG;
    }
    if (s_buf != NULL && s_buf == c_buf && s_off == c_off) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)s_buf;
        id<MTLBuffer> cb_out = (__bridge id<MTLBuffer>)c_buf;
        size_t bytes = n * sizeof(float);
        if (!check_buf_slice(xb, x_off, bytes) ||
            !check_buf_slice(sb, s_off, bytes) ||
            !check_buf_slice(cb_out, c_off, bytes)) {
            return BM_ERR_ARG;
        }
        if ((sb == cb_out && off_ranges_overlap(s_off, c_off, bytes)) ||
            (xb == sb && x_off != s_off &&
             off_ranges_overlap(x_off, s_off, bytes)) ||
            (xb == cb_out && x_off != c_off &&
             off_ranges_overlap(x_off, c_off, bytes))) {
            return BM_ERR_ARG;
        }
        return encode_sincos_raw(eng, cb, n, xb, x_off, sb, s_off, cb_out,
                                 c_off);
    }
}

bm_status bm_gpu_vmath_sincos(bm_gpu_vmath *eng, size_t n, void *x_buf,
                              size_t x_off, void *s_buf, size_t s_off,
                              void *c_buf, size_t c_off, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || n > BM_GPU_VMATH_MAX_N) {
        return BM_ERR_ARG;
    }
    if (s_buf != NULL && s_buf == c_buf && s_off == c_off) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)s_buf;
        id<MTLBuffer> cb_out = (__bridge id<MTLBuffer>)c_buf;
        size_t bytes = n * sizeof(float);
        if (!check_buf_slice(xb, x_off, bytes) ||
            !check_buf_slice(sb, s_off, bytes) ||
            !check_buf_slice(cb_out, c_off, bytes)) {
            return BM_ERR_ARG;
        }
        if ((sb == cb_out && off_ranges_overlap(s_off, c_off, bytes)) ||
            (xb == sb && x_off != s_off &&
             off_ranges_overlap(x_off, s_off, bytes)) ||
            (xb == cb_out && x_off != c_off &&
             off_ranges_overlap(x_off, c_off, bytes))) {
            return BM_ERR_ARG;
        }
        bool any_priv =
            is_buf_private(xb) || is_buf_private(sb) || is_buf_private(cb_out);
        if ((eng->mode == BM_VMATH_CPU || eng->mode == BM_VMATH_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        bm_vmath_mode eff =
            resolve_mode(eng->mode, BM_VMATH_SINCOS, n, any_priv);
        if (eff == BM_VMATH_CPU) {
            const float *xp = (const float *)((const uint8_t *)xb.contents + x_off);
            float *sp = (float *)((uint8_t *)sb.contents + s_off);
            float *cp = (float *)((uint8_t *)cb_out.contents + c_off);
            return bm_cpu_vmath_sincos_f32(n, xp, sp, cp, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_VMATH_HETERO && n < 64u && eng->forced_split == 0.0f) {
            eff = BM_VMATH_GPU;
        }
        bm_status st = BM_OK;
        if (eff == BM_VMATH_GPU) {
            id<MTLCommandBuffer> cb =
                [eng->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                st = encode_sincos_raw(eng, cb, n, xb, x_off, sb, s_off, cb_out,
                                       c_off);
                if (st == BM_OK) {
                    if (gpu_ns_out != NULL) {
                        [cb commit];
                        pthread_mutex_unlock(&eng->lock);
                        [cb waitUntilCompleted];
                        pthread_mutex_lock(&eng->lock);
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            st = BM_ERR_GPU;
                        } else if (cb.GPUEndTime > cb.GPUStartTime) {
                            *gpu_ns_out = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                        }
                    } else {
                        uint64_t sig = ++eng->event_val;
                        [cb encodeSignalEvent:eng->event value:sig];
                        [cb commit];
                        pthread_mutex_unlock(&eng->lock);
                        st = wait_cb_event(eng->event, sig, cb);
                        pthread_mutex_lock(&eng->lock);
                    }
                }
            }
        } else {
            size_t gn = pick_gpu_split_locked(eng, BM_VMATH_SINCOS, n);
            size_t cn = n - gn;
            id<MTLCommandBuffer> cb = nil;
            uint64_t sig = 0u;
            int rg = hetero_regime(n);
            bool need_ts =
                (gpu_ns_out != NULL) ||
                (eng->forced_split == 0.0f && rg == 0 &&
                 eng->hetero_calls[BM_VMATH_SINCOS][rg] < 4u);
            if (gn > 0u) {
                cb = [eng->queue commandBufferWithUnretainedReferences];
                if (cb == nil) {
                    st = BM_ERR_METAL;
                } else {
                    st = encode_sincos_raw(eng, cb, gn, xb, x_off, sb, s_off,
                                           cb_out, c_off);
                }
            }
            if (st == BM_OK) {
                if (gn > 0u && !need_ts) {
                    sig = ++eng->event_val;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                uint64_t t0 = bm_cpu_now_ns();
                if (gn > 0u) {
                    [cb commit];
                }
                bm_status cpu_st = BM_OK;
                if (cn > 0u) {
                    const float *xp =
                        (const float *)((const uint8_t *)xb.contents + x_off) + gn;
                    float *sp =
                        (float *)((uint8_t *)sb.contents + s_off) + gn;
                    float *cp =
                        (float *)((uint8_t *)cb_out.contents + c_off) + gn;
                    cpu_st = bm_cpu_vmath_sincos_f32(cn, xp, sp, cp, 0u);
                }
                uint64_t t_cpu = bm_cpu_now_ns() - t0;
                bm_status gpu_st = BM_OK;
                double gpu_dur = 0.0;
                if (gn > 0u) {
                    if (need_ts) {
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            gpu_st = BM_ERR_GPU;
                        } else if (cb.GPUEndTime > cb.GPUStartTime) {
                            gpu_dur = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                            if (gpu_ns_out != NULL) {
                                *gpu_ns_out = gpu_dur;
                            }
                        }
                    } else {
                        gpu_st = wait_cb_event(eng->event, sig, cb);
                    }
                }
                uint64_t t_gpu = bm_cpu_now_ns() - t0;
                if (cpu_st != BM_OK) {
                    st = cpu_st;
                } else if (gpu_st != BM_OK) {
                    st = gpu_st;
                } else {
                    update_split_locked(eng, BM_VMATH_SINCOS, n, gn, cn, t_cpu,
                                        t_gpu, gpu_dur, need_ts);
                }
            }
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_vmath_pow_encode(bm_gpu_vmath *eng, void *command_buffer,
                                  size_t n, void *x_buf, size_t x_off,
                                  void *y_buf, size_t y_off, void *z_buf,
                                  size_t z_off)
{
    if (eng == NULL || command_buffer == NULL || n > BM_GPU_VMATH_MAX_N) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> zb = (__bridge id<MTLBuffer>)z_buf;
        size_t bytes = n * sizeof(float);
        if (!check_buf_slice(xb, x_off, bytes) ||
            !check_buf_slice(yb, y_off, bytes) ||
            !check_buf_slice(zb, z_off, bytes)) {
            return BM_ERR_ARG;
        }
        if ((xb == zb && x_off != z_off &&
             off_ranges_overlap(x_off, z_off, bytes)) ||
            (yb == zb && y_off != z_off &&
             off_ranges_overlap(y_off, z_off, bytes))) {
            return BM_ERR_ARG;
        }
        return encode_pow_raw(eng, cb, n, xb, x_off, yb, y_off, zb, z_off);
    }
}

bm_status bm_gpu_vmath_pow(bm_gpu_vmath *eng, size_t n, void *x_buf,
                           size_t x_off, void *y_buf, size_t y_off,
                           void *z_buf, size_t z_off, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || n > BM_GPU_VMATH_MAX_N) {
        return BM_ERR_ARG;
    }
    if (n == 0u) {
        return BM_OK;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> zb = (__bridge id<MTLBuffer>)z_buf;
        size_t bytes = n * sizeof(float);
        if (!check_buf_slice(xb, x_off, bytes) ||
            !check_buf_slice(yb, y_off, bytes) ||
            !check_buf_slice(zb, z_off, bytes)) {
            return BM_ERR_ARG;
        }
        if ((xb == zb && x_off != z_off &&
             off_ranges_overlap(x_off, z_off, bytes)) ||
            (yb == zb && y_off != z_off &&
             off_ranges_overlap(y_off, z_off, bytes))) {
            return BM_ERR_ARG;
        }
        bool any_priv =
            is_buf_private(xb) || is_buf_private(yb) || is_buf_private(zb);
        if ((eng->mode == BM_VMATH_CPU || eng->mode == BM_VMATH_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        bm_vmath_mode eff = resolve_mode(eng->mode, BM_VMATH_POW, n, any_priv);
        if (eff == BM_VMATH_CPU) {
            const float *xp = (const float *)((const uint8_t *)xb.contents + x_off);
            const float *yp = (const float *)((const uint8_t *)yb.contents + y_off);
            float *zp = (float *)((uint8_t *)zb.contents + z_off);
            return bm_cpu_vmath_pow_f32(n, xp, yp, zp, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_VMATH_HETERO && n < 64u && eng->forced_split == 0.0f) {
            eff = BM_VMATH_GPU;
        }
        bm_status st = BM_OK;
        if (eff == BM_VMATH_GPU) {
            id<MTLCommandBuffer> cb =
                [eng->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                st = encode_pow_raw(eng, cb, n, xb, x_off, yb, y_off, zb, z_off);
                if (st == BM_OK) {
                    if (gpu_ns_out != NULL) {
                        [cb commit];
                        pthread_mutex_unlock(&eng->lock);
                        [cb waitUntilCompleted];
                        pthread_mutex_lock(&eng->lock);
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            st = BM_ERR_GPU;
                        } else if (cb.GPUEndTime > cb.GPUStartTime) {
                            *gpu_ns_out = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                        }
                    } else {
                        uint64_t sig = ++eng->event_val;
                        [cb encodeSignalEvent:eng->event value:sig];
                        [cb commit];
                        pthread_mutex_unlock(&eng->lock);
                        st = wait_cb_event(eng->event, sig, cb);
                        pthread_mutex_lock(&eng->lock);
                    }
                }
            }
        } else {
            size_t gn = pick_gpu_split_locked(eng, BM_VMATH_POW, n);
            size_t cn = n - gn;
            id<MTLCommandBuffer> cb = nil;
            uint64_t sig = 0u;
            int rg = hetero_regime(n);
            bool need_ts = (gpu_ns_out != NULL) ||
                           (eng->forced_split == 0.0f && rg == 0 &&
                            eng->hetero_calls[BM_VMATH_POW][rg] < 4u);
            if (gn > 0u) {
                cb = [eng->queue commandBufferWithUnretainedReferences];
                if (cb == nil) {
                    st = BM_ERR_METAL;
                } else {
                    st = encode_pow_raw(eng, cb, gn, xb, x_off, yb, y_off, zb,
                                        z_off);
                }
            }
            if (st == BM_OK) {
                if (gn > 0u && !need_ts) {
                    sig = ++eng->event_val;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                uint64_t t0 = bm_cpu_now_ns();
                if (gn > 0u) {
                    [cb commit];
                }
                bm_status cpu_st = BM_OK;
                if (cn > 0u) {
                    const float *xp =
                        (const float *)((const uint8_t *)xb.contents + x_off) + gn;
                    const float *yp =
                        (const float *)((const uint8_t *)yb.contents + y_off) + gn;
                    float *zp =
                        (float *)((uint8_t *)zb.contents + z_off) + gn;
                    cpu_st = bm_cpu_vmath_pow_f32(cn, xp, yp, zp, 0u);
                }
                uint64_t t_cpu = bm_cpu_now_ns() - t0;
                bm_status gpu_st = BM_OK;
                double gpu_dur = 0.0;
                if (gn > 0u) {
                    if (need_ts) {
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            gpu_st = BM_ERR_GPU;
                        } else if (cb.GPUEndTime > cb.GPUStartTime) {
                            gpu_dur = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                            if (gpu_ns_out != NULL) {
                                *gpu_ns_out = gpu_dur;
                            }
                        }
                    } else {
                        gpu_st = wait_cb_event(eng->event, sig, cb);
                    }
                }
                uint64_t t_gpu = bm_cpu_now_ns() - t0;
                if (cpu_st != BM_OK) {
                    st = cpu_st;
                } else if (gpu_st != BM_OK) {
                    st = gpu_st;
                } else {
                    update_split_locked(eng, BM_VMATH_POW, n, gn, cn, t_cpu,
                                        t_gpu, gpu_dur, need_ts);
                }
            }
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}
