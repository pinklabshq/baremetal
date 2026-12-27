// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/nufft.h>
#include <baremetal/timing.h>

#define NUFFT_HIDDEN __attribute__((visibility("hidden")))

typedef struct type3_axis_plan {
    double x0;
    double s0;
    double X;
    double S;
    double dx;
    uint32_t nf;
} type3_axis_plan;

// Internal CPU helpers & range workers exported by src/cpu_nufft.c
NUFFT_HIDDEN uint32_t bm_nufft_resolve_threads(uint32_t requested);
NUFFT_HIDDEN const float *bm_nufft_es_horner_coeffs(uint32_t w,
                                                    uint32_t *deg_out,
                                                    uint32_t *w_pad_out);
NUFFT_HIDDEN const float *bm_nufft_es_cont_inv_lut(uint32_t w, uint32_t *n_out);
NUFFT_HIDDEN void bm_nufft_build_deconv_1d(uint32_t n, uint32_t nf, uint32_t w,
                                           int fft_order, float *inv_phi_out);
NUFFT_HIDDEN bm_status bm_nufft_type3_plan_axis(const float *x, uint32_t m,
                                                const float *s, uint32_t k,
                                                uint32_t w, uint32_t nf_hint,
                                                uint32_t max_nf,
                                                type3_axis_plan *out);
NUFFT_HIDDEN bm_status bm_nufft_czt_build_chirps(
    uint32_t n_in, uint32_t n_out, uint32_t L, float a_re, float a_im,
    float w_re, float w_im, float *pre_chirp, float *post_chirp, float *h_buf);
NUFFT_HIDDEN bm_status bm_nufft_cpu_type12_range(
    int is_type2, uint32_t dim, const float *x, const float *y, const float *z,
    const float *in_cpx, float *out_cpx, uint32_t m, uint32_t nx, uint32_t ny,
    uint32_t nz, uint32_t b0, uint32_t b1, bm_nufft_sign isign, uint32_t w,
    uint32_t flags, uint32_t threads);
NUFFT_HIDDEN bm_status bm_nufft_cpu_type2_interp_range(
    const float *grid, uint32_t dim, uint32_t nfx, uint32_t nfy, uint32_t nfz,
    const float *x, const float *y, const float *z, float *c_out, uint32_t j0,
    uint32_t j1, uint32_t w, uint32_t threads);
NUFFT_HIDDEN bm_status bm_nufft_cpu_type3_range(
    uint32_t dim, const float *x, const float *y, const float *c, uint32_t m,
    const float *sx, const float *sy, uint32_t k, uint32_t b0, uint32_t b1,
    bm_nufft_sign isign, uint32_t w, uint32_t flags, uint32_t nfx_hint,
    uint32_t nfy_hint, float *f_out, uint32_t threads, uint32_t *nfx_out,
    uint32_t *nfy_out);
NUFFT_HIDDEN bm_status bm_nufft_cpu_czt_range(
    const float *x_in, uint32_t n_in, uint32_t n_out, uint32_t b0, uint32_t b1,
    float a_re, float a_im, float w_re, float w_im, float *y_out,
    uint32_t threads);
NUFFT_HIDDEN bm_status bm_nufft_cpu_recon_2d_range(
    const float *x, const float *y, const float *y_meas, const float *w_in,
    uint32_t m, uint32_t nx, uint32_t ny, uint32_t b0, uint32_t b1,
    bm_nufft_sign isign, float *x_out, float *w_out, int write_shared_w,
    uint32_t w_ker, uint32_t flags, uint32_t pm_iters, uint32_t cg_iters,
    float lambda, float cg_tol, uint32_t threads, uint32_t *iters_used_out,
    double *rel_res_out);

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define NUFFT_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define NUFFT_POOL_KEEP 8u
#define NUFFT_SUM_BYTES ((size_t)BM_NUFFT_SUMMARY_WORDS * sizeof(uint32_t))
#define NUFFT_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define NUFFT_CONT_LUT_N 512u
#define NUFFT_MAX_DEVS 4u
#define NUFFT_CZT_LRU_CAP 16u
#define NUFFT_DECONV_LRU_CAP 32u

#define NUFFT_HETERO_CAL_CALLS 8u
#define NUFFT_HETERO_WINDOW 64u
#define NUFFT_HETERO_MIN_FRAC 0.05
#define NUFFT_HETERO_MAX_FRAC 0.97
#define NUFFT_HETERO_HYSTERESIS 0.02
#define NUFFT_HETERO_RATE_ALPHA 0.5
#define NUFFT_HETERO_SNAP_RATIO 1.25
#define NUFFT_HETERO_OH_CAP_NS 120000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_nufft_mode m)
{
    return m >= BM_NUFFT_AUTO && m <= BM_NUFFT_HETERO;
}

static inline int valid_sign(bm_nufft_sign s)
{
    return s == BM_NUFFT_SIGN_POS || s == BM_NUFFT_SIGN_NEG;
}

static inline uint32_t resolve_width(uint32_t w)
{
    return w == 0u ? BM_NUFFT_DEFAULT_WIDTH : w;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline uint32_t next_pow2_u32(uint32_t n)
{
    if (n <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < n) {
        if (p >= (1u << 31)) return 0u;
        p <<= 1;
    }
    return p;
}

static inline uint32_t log2_u32(uint32_t n)
{
    uint32_t k = 0u;
    while ((1u << k) < n) k++;
    return k;
}

static inline uint32_t div_up(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

static inline uint64_t cacheline_step_u64(uint64_t row_bytes)
{
    uint64_t a = row_bytes & 127ull;
    uint64_t b = 128ull;
    while (a != 0ull) {
        uint64_t t = b % a;
        b = a;
        a = t;
    }
    return 128ull / b;
}

static inline uint64_t shape_key(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0xD6E8FEB86659FD93ull;
    h ^= h >> 31;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 1:
// Exact Range Reduction, ES Horner Weights, Stockham TG FFT, Transpose, & CZT
// ---------------------------------------------------------------------------

static const char kNufftMslPart1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant float NUFFT_INV_2PI_HI  =  0.15915493667125701904f;\n"
    "constant float NUFFT_INV_2PI_LO  =  6.4206382432985265e-09f;\n"
    "constant float NUFFT_TWO_PI_C0   =  6.283185482025146484375f;\n"
    "constant float NUFFT_TWO_PI_C1   = -1.7484555314695172e-07f;\n"
    "constant float NUFFT_TWO_PI_C2   = -7.1054273576010019e-15f;\n"
    "constant float NUFFT_TWO_PI_F    =  6.2831853071795864769f;\n"
    "constant float NUFFT_PI_F        =  3.1415926535897932385f;\n"
    "constant float NUFFT_C8_F        =  0.7071067811865475244f;\n"
    "\n"
    "inline float2 cmul(float2 a, float2 b) {\n"
    "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
    "}\n"
    "inline float2 load_c32(device const float *b, uint off_f, uint idx) {\n"
    "    uint p = off_f + (idx << 1);\n"
    "    return float2(b[p], b[p + 1u]);\n"
    "}\n"
    "inline void store_c32(device float *b, uint off_f, uint idx, float2 v) {\n"
    "    uint p = off_f + (idx << 1);\n"
    "    b[p] = v.x;\n"
    "    b[p + 1u] = v.y;\n"
    "}\n"
    "inline uint swz16(uint i) { return i ^ (((i >> 4) ^ (i >> 8)) & 15u); }\n"
    "inline void tg_atomic_add_f32(threadgroup atomic_uint *addr, float val) {\n"
    "    if (val == 0.0f) return;\n"
    "    uint cur = atomic_load_explicit(addr, memory_order_relaxed);\n"
    "    for (;;) {\n"
    "        uint nxt = as_type<uint>(as_type<float>(cur) + val);\n"
    "        if (atomic_compare_exchange_weak_explicit(\n"
    "                addr, &cur, nxt, memory_order_relaxed, memory_order_relaxed)) {\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 48-bit compensated double-float helpers & range reduction (x/(2*pi)) mod 1.\n"
    "inline float2 two_sum(float a, float b) {\n"
    "    float s = a + b;\n"
    "    float bb = s - a;\n"
    "    float e = (a - (s - bb)) + (b - bb);\n"
    "    return float2(s, e);\n"
    "}\n"
    "inline float2 two_prod(float a, float b) {\n"
    "    float p = a * b;\n"
    "    float e = fma(a, b, -p);\n"
    "    return float2(p, e);\n"
    "}\n"
    "inline float2 wrap_turns_dd(float x) {\n"
    "    if (!isfinite(x) || fabs(x) >= 5.66e16f) return float2(0.0f);\n"
    "    float k = rint(x * NUFFT_INV_2PI_HI);\n"
    "    float2 p0 = two_prod(k, NUFFT_TWO_PI_C0);\n"
    "    float2 r = two_sum(x, -p0.x);\n"
    "    r.y -= p0.y;\n"
    "    float2 p1 = two_prod(k, NUFFT_TWO_PI_C1);\n"
    "    float2 r2 = two_sum(r.x, -p1.x);\n"
    "    r.y += r2.y - p1.y - k * NUFFT_TWO_PI_C2;\n"
    "    r = two_sum(r2.x, r.y);\n"
    "    float2 t = two_prod(r.x, NUFFT_INV_2PI_HI);\n"
    "    t.y += fma(r.x, NUFFT_INV_2PI_LO, r.y * NUFFT_INV_2PI_HI);\n"
    "    t = two_sum(t.x, t.y);\n"
    "    float tf = floor(t.x);\n"
    "    if (tf != 0.0f) {\n"
    "        float2 s = two_sum(t.x, -tf);\n"
    "        t = two_sum(s.x, t.y + s.y);\n"
    "    }\n"
    "    if (t.x < 0.0f || (t.x == 0.0f && t.y < 0.0f)) {\n"
    "        float2 s = two_sum(t.x, 1.0f);\n"
    "        t = two_sum(s.x, t.y + s.y);\n"
    "    }\n"
    "    if (t.x >= 1.0f) {\n"
    "        float2 s = two_sum(t.x, -1.0f);\n"
    "        t = two_sum(s.x, t.y + s.y);\n"
    "    }\n"
    "    if (!(t.x >= 0.0f && t.x < 1.0f)) {\n"
    "        float tf2 = t.x - floor(t.x);\n"
    "        t = float2((tf2 >= 0.0f && tf2 < 1.0f) ? tf2 : 0.0f, 0.0f);\n"
    "    }\n"
    "    return t;\n"
    "}\n"
    "inline void wrap_to_grid_fu(float x, uint nf, thread int &fp, thread float &u) {\n"
    "    float2 t = wrap_turns_dd(x);\n"
    "    float ph = t.x * (float)nf;\n"
    "    float pl = t.y * (float)nf;\n"
    "    int f = (int)floor(ph);\n"
    "    float uf = (ph - (float)f) + pl;\n"
    "    if (uf < 0.0f) { uf += 1.0f; f -= 1; }\n"
    "    if (uf >= 1.0f) { uf -= 1.0f; f += 1; }\n"
    "    if (!(uf >= 0.0f && uf < 1.0f)) uf = 0.0f;\n"
    "    fp = f & (int)(nf - 1u);\n"
    "    u = uf;\n"
    "}\n"
    "inline float2 sincos_angle(float ang) {\n"
    "    float2 t = wrap_turns_dd(ang);\n"
    "    float th = (t.x >= 0.5f) ? (t.x - 1.0f) : t.x;\n"
    "    float rad = fma(th, NUFFT_TWO_PI_C0, fma(th, NUFFT_TWO_PI_C1, t.y * NUFFT_TWO_PI_C0));\n"
    "    float c;\n"
    "    float s = sincos(rad, c);\n"
    "    return float2(c, s);\n"
    "}\n"
    "inline float2 sincos_prod(float a, float b) {\n"
    "    float2 ab = two_prod(a, b);\n"
    "    if (!isfinite(ab.x) || fabs(ab.x) >= 5.66e16f) return float2(1.0f, 0.0f);\n"
    "    float2 t0 = wrap_turns_dd(ab.x);\n"
    "    float2 t1 = wrap_turns_dd(ab.y);\n"
    "    float2 s = two_sum(t0.x, t1.x);\n"
    "    float2 t = two_sum(s.x, s.y + t0.y + t1.y);\n"
    "    if (t.x >= 1.0f) {\n"
    "        float2 d = two_sum(t.x, -1.0f);\n"
    "        t = two_sum(d.x, t.y + d.y);\n"
    "    }\n"
    "    float th = (t.x >= 0.5f) ? (t.x - 1.0f) : t.x;\n"
    "    float rad = fma(th, NUFFT_TWO_PI_C0, fma(th, NUFFT_TWO_PI_C1, t.y * NUFFT_TWO_PI_C0));\n"
    "    float c;\n"
    "    float sn = sincos(rad, c);\n"
    "    return float2(c, sn);\n"
    "}\n"
    "\n"
    "// Monomial Horner evaluation of w ES kernel weights on u in [0, 1).\n"
    "inline void eval_es_w(device const float *es_tab, uint es_off,\n"
    "                      uint w, uint deg, uint w_pad, float u,\n"
    "                      thread float *out_w) {\n"
    "    float t = fma(2.0f, u, -1.0f);\n"
    "    for (uint r = 0u; r < w; r++) {\n"
    "        float acc = es_tab[es_off + deg * w_pad + r];\n"
    "        for (int k = (int)deg - 1; k >= 0; k--) {\n"
    "            acc = fma(acc, t, es_tab[es_off + (uint)k * w_pad + r]);\n"
    "        }\n"
    "        out_w[r] = acc > 0.0f ? acc : 0.0f;\n"
    "    }\n"
    "}\n"
    "inline float eval_es_one(device const float *es_tab, uint es_off,\n"
    "                         uint deg, uint w_pad, float u, uint r) {\n"
    "    float t = fma(2.0f, u, -1.0f);\n"
    "    float acc = es_tab[es_off + deg * w_pad + r];\n"
    "    for (int k = (int)deg - 1; k >= 0; k--) {\n"
    "        acc = fma(acc, t, es_tab[es_off + (uint)k * w_pad + r]);\n"
    "    }\n"
    "    return acc > 0.0f ? acc : 0.0f;\n"
    "}\n"
    "inline float eval_cont_inv_lut(device const float *lut, uint lut_off,\n"
    "                               uint w, float abs_xi) {\n"
    "    float xi_max = 0.25f * NUFFT_PI_F * (float)w;\n"
    "    float pos = (abs_xi / xi_max) * 512.0f;\n"
    "    if (pos <= 0.0f) return lut[lut_off];\n"
    "    if (pos >= 512.0f) return lut[lut_off + 512u];\n"
    "    uint i = (uint)pos;\n"
    "    if (i >= 511u) i = 510u;\n"
    "    float t = pos - (float)i;\n"
    "    float y0 = lut[lut_off + i];\n"
    "    float y1 = lut[lut_off + i + 1u];\n"
    "    float y2 = lut[lut_off + i + 2u];\n"
    "    float a = 0.5f * (y0 - 2.0f * y1 + y2);\n"
    "    float b = 0.5f * (-3.0f * y0 + 4.0f * y1 - y2);\n"
    "    return fma(fma(a, t, b), t, y0);\n"
    "}\n"
    "inline uint mode_to_fine_bin(uint m, uint n, uint nf, uint fft_order) {\n"
    "    int k;\n"
    "    if (fft_order == 0u) {\n"
    "        k = (int)m - (int)(n >> 1);\n"
    "    } else {\n"
    "        int pos = (int)((n + 1u) >> 1);\n"
    "        k = ((int)m < pos) ? (int)m : ((int)m - (int)n);\n"
    "    }\n"
    "    return (uint)(k < 0 ? (k + (int)nf) : k);\n"
    "}\n"
    "\n"
    "// In-place bit-reversed radix-4 (+ optional radix-2) TG-SRAM FFT for N in [16, 4096].\n"
    "// Caller loads element i into sm[swz16(bitrev(i, lg_n))] BEFORE calling tg_fft_dit.\n"
    "// Uses ONLY N float2 elements (32 KiB at N=4096) and 1 barrier per radix-4 stage!\n"
    "inline uint bitrev_lg(uint i, uint lg_n) {\n"
    "    return reverse_bits(i) >> (32u - lg_n);\n"
    "}\n"
    "inline void tg_fft_dit(threadgroup float2 *sm, uint N, uint lg_n, uint inv,\n"
    "                       uint tid, uint tg_sz, device const float2 *tw) {\n"
    "    const uint mask = N - 1u;\n"
    "    uint m = 1u;\n"
    "    if ((lg_n & 1u) != 0u) {\n"
    "        uint n_bf = N >> 1;\n"
    "        for (uint b = tid; b < n_bf; b += tg_sz) {\n"
    "            uint idx = b << 1;\n"
    "            float2 u = sm[swz16(idx)];\n"
    "            float2 v = sm[swz16(idx + 1u)];\n"
    "            sm[swz16(idx)]      = u + v;\n"
    "            sm[swz16(idx + 1u)] = u - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        m = 2u;\n"
    "    }\n"
    "    while (m < N) {\n"
    "        uint step = m << 2;\n"
    "        uint stride = N / step;\n"
    "        uint n_bf = N >> 2;\n"
    "        for (uint b = tid; b < n_bf; b += tg_sz) {\n"
    "            uint blk = (b / m) * step;\n"
    "            uint j = b & (m - 1u);\n"
    "            uint i0 = blk + j;\n"
    "            uint i1 = i0 + m;\n"
    "            uint i2 = i1 + m;\n"
    "            uint i3 = i2 + m;\n"
    "            float2 v0 = sm[swz16(i0)];\n"
    "            float2 v2 = sm[swz16(i1)];\n"
    "            float2 v1 = sm[swz16(i2)];\n"
    "            float2 v3 = sm[swz16(i3)];\n"
    "            if (j > 0u) {\n"
    "                uint st = j * stride;\n"
    "                v1 = cmul(v1, tw[(1u * st) & mask]);\n"
    "                v2 = cmul(v2, tw[(2u * st) & mask]);\n"
    "                v3 = cmul(v3, tw[(3u * st) & mask]);\n"
    "            }\n"
    "            float2 a0 = v0 + v2, a1 = v0 - v2;\n"
    "            float2 a2 = v1 + v3, a3 = v1 - v3;\n"
    "            sm[swz16(i0)] = a0 + a2;\n"
    "            sm[swz16(i2)] = a0 - a2;\n"
    "            if (inv == 0u) {\n"
    "                sm[swz16(i1)] = float2(a1.x + a3.y, a1.y - a3.x);\n"
    "                sm[swz16(i3)] = float2(a1.x - a3.y, a1.y + a3.x);\n"
    "            } else {\n"
    "                sm[swz16(i1)] = float2(a1.x - a3.y, a1.y + a3.x);\n"
    "                sm[swz16(i3)] = float2(a1.x + a3.y, a1.y - a3.x);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        m = step;\n"
    "    }\n"
    "}\n"
    "// In-place DIF Forward radix-4 (+ trailing radix-2) TG-SRAM FFT:\n"
    "// Natural-order input -> bit-reversed output! Paired with tg_fft_dit(inv=1)\n"
    "// and bit-reversed spectral filter H_br, eliminates ALL bit-reversal passes!\n"
    "inline void tg_fft_dif_fwd(threadgroup float2 *sm, uint N, uint lg_n,\n"
    "                           uint tid, uint tg_sz, device const float2 *tw) {\n"
    "    const uint mask = N - 1u;\n"
    "    uint step = N;\n"
    "    while (step >= 4u) {\n"
    "        uint m = step >> 2;\n"
    "        uint stride = N / step;\n"
    "        uint n_bf = N >> 2;\n"
    "        for (uint b = tid; b < n_bf; b += tg_sz) {\n"
    "            uint blk = (b / m) * step;\n"
    "            uint j = b & (m - 1u);\n"
    "            uint i0 = blk + j, i1 = i0 + m, i2 = i1 + m, i3 = i2 + m;\n"
    "            float2 x0 = sm[swz16(i0)], x1 = sm[swz16(i1)];\n"
    "            float2 x2 = sm[swz16(i2)], x3 = sm[swz16(i3)];\n"
    "            float2 t0 = x0 + x2, t1 = x0 - x2;\n"
    "            float2 t2 = x1 + x3, t3 = x1 - x3;\n"
    "            float2 y0 = t0 + t2;\n"
    "            float2 y2 = t0 - t2;\n"
    "            float2 y1 = float2(t1.x + t3.y, t1.y - t3.x);\n"
    "            float2 y3 = float2(t1.x - t3.y, t1.y + t3.x);\n"
    "            if (j > 0u) {\n"
    "                uint st = j * stride;\n"
    "                y1 = cmul(y1, tw[(1u * st) & mask]);\n"
    "                y2 = cmul(y2, tw[(2u * st) & mask]);\n"
    "                y3 = cmul(y3, tw[(3u * st) & mask]);\n"
    "            }\n"
    "            sm[swz16(i0)] = y0;\n"
    "            sm[swz16(i1)] = y2;\n"
    "            sm[swz16(i2)] = y1;\n"
    "            sm[swz16(i3)] = y3;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        step >>= 2;\n"
    "    }\n"
    "    if (step == 2u) {\n"
    "        uint n_bf = N >> 1;\n"
    "        for (uint b = tid; b < n_bf; b += tg_sz) {\n"
    "            uint idx = b << 1;\n"
    "            float2 u = sm[swz16(idx)];\n"
    "            float2 v = sm[swz16(idx + 1u)];\n"
    "            sm[swz16(idx)]      = u + v;\n"
    "            sm[swz16(idx + 1u)] = u - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    (void)lg_n;\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 2:
// FFTs, Transposes, Prefix Scan, Subgrid-Tiled Type-1 & Gather Type-2 Kernels
// ---------------------------------------------------------------------------

static const char kNufftMslPart2[] =
    "struct Fft1dP {\n"
    "    uint N; uint lg_n; uint count; uint inv;\n"
    "    uint tg_sz; uint do_twid; uint n1; uint n2;\n"
    "    float scale; float angle_step; uint tw_off; uint pad;\n"
    "};\n"
    "kernel void nufft_fft1d_tg_k(\n"
    "    device float2 *data [[buffer(0)]],\n"
    "    device const float2 *tw_all [[buffer(1)]],\n"
    "    constant Fft1dP &P [[buffer(2)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (gid >= P.count) return;\n"
    "    const uint N = P.N;\n"
    "    const uint lg_n = P.lg_n;\n"
    "    device float2 *row = data + (ulong)gid * (ulong)N;\n"
    "    device const float2 *tw = tw_all + P.tw_off;\n"
    "    if (P.do_twid == 2u) {\n"
    "        // Pre-twiddle for inverse Bailey pass (gid = b*n2 + c, i = r)\n"
    "        uint c = gid % P.n2;\n"
    "        uint lmask = P.n1 * P.n2 - 1u;\n"
    "        for (uint i = tid; i < N; i += P.tg_sz) {\n"
    "            float2 v = row[i];\n"
    "            float cs; float sn = sincos(P.angle_step * (float)((i * c) & lmask), cs);\n"
    "            sm[swz16(bitrev_lg(i, lg_n))] = cmul(v, float2(cs, sn));\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = tid; i < N; i += P.tg_sz) {\n"
    "            sm[swz16(bitrev_lg(i, lg_n))] = row[i];\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft_dit(sm, N, lg_n, P.inv, tid, P.tg_sz, tw);\n"
    "    if (P.do_twid == 1u) {\n"
    "        // Post-twiddle for forward Bailey pass (gid = b*n2 + c, i = r')\n"
    "        uint c = gid % P.n2;\n"
    "        uint lmask = P.n1 * P.n2 - 1u;\n"
    "        for (uint i = tid; i < N; i += P.tg_sz) {\n"
    "            float cs; float sn = sincos(P.angle_step * (float)((i * c) & lmask), cs);\n"
    "            row[i] = cmul(sm[swz16(i)], float2(cs, sn)) * P.scale;\n"
    "        }\n"
    "    } else if (P.scale != 1.0f) {\n"
    "        for (uint i = tid; i < N; i += P.tg_sz) {\n"
    "            row[i] = sm[swz16(i)] * P.scale;\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = tid; i < N; i += P.tg_sz) {\n"
    "            row[i] = sm[swz16(i)];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "struct TransP { uint H; uint W; uint batch; uint pad; };\n"
    "kernel void nufft_transpose_2d_k(\n"
    "    device const float2 *src [[buffer(0)]],\n"
    "    device float2 *dst [[buffer(1)]],\n"
    "    constant TransP &P [[buffer(2)]],\n"
    "    uint3 tgp [[threadgroup_position_in_grid]],\n"
    "    uint3 tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float2 tile[16][17];\n"
    "    const uint b = tgp.z;\n"
    "    if (b >= P.batch) return;\n"
    "    const ulong base = (ulong)b * (ulong)P.H * (ulong)P.W;\n"
    "    uint x = tgp.x * 16u + tid.x;\n"
    "    uint y = tgp.y * 16u + tid.y;\n"
    "    if (x < P.W && y < P.H) {\n"
    "        tile[tid.y][tid.x] = src[base + (ulong)y * P.W + x];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint ox = tgp.y * 16u + tid.x;\n"
    "    uint oy = tgp.x * 16u + tid.y;\n"
    "    if (ox < P.H && oy < P.W) {\n"
    "        dst[base + (ulong)oy * P.H + ox] = tile[tid.x][tid.y];\n"
    "    }\n"
    "}\n"
    "\n"
    "// Coalesced X-tiled 3D Pencil FFT (axis=0 -> Y pencils, axis=1 -> Z pencils).\n"
    "struct Pencil3dP {\n"
    "    uint nx; uint ny; uint nz; uint batch;\n"
    "    uint axis; uint inv; uint lg_n; uint tw_off;\n"
    "    uint x_tile; uint tg_sz; uint pad0; uint pad1;\n"
    "};\n"
    "kernel void nufft_fft3d_pencil_k(\n"
    "    device float2 *data [[buffer(0)]],\n"
    "    device const float2 *tw_all [[buffer(1)]],\n"
    "    constant Pencil3dP &P [[buffer(2)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint3 tgp [[threadgroup_position_in_grid]],\n"
    "    uint3 tid3 [[thread_position_in_threadgroup]]) {\n"
    "    const uint tid = tid3.x;\n"
    "    const uint b = tgp.z;\n"
    "    if (b >= P.batch) return;\n"
    "    const uint xt = P.x_tile;\n"
    "    const uint x0 = tgp.x * xt;\n"
    "    const uint outer = tgp.y;\n"
    "    const uint N = (P.axis == 0u) ? P.ny : P.nz;\n"
    "    const uint lg_n = P.lg_n;\n"
    "    const ulong vol = (ulong)P.nx * P.ny * P.nz;\n"
    "    const ulong base = (ulong)b * vol;\n"
    "    const ulong stride = (P.axis == 0u) ? (ulong)P.nx : ((ulong)P.nx * P.ny);\n"
    "    const ulong o_off = (P.axis == 0u) ? ((ulong)outer * P.ny * P.nx)\n"
    "                                       : ((ulong)outer * P.nx);\n"
    "    device const float2 *tw = tw_all + P.tw_off;\n"
    "    const uint tot = N * xt;\n"
    "    const uint s_str = N + 1u;\n"
    "    for (uint k = tid; k < tot; k += P.tg_sz) {\n"
    "        uint lx = k & (xt - 1u);\n"
    "        uint pos = k / xt;\n"
    "        uint gx = x0 + lx;\n"
    "        float2 v = (gx < P.nx) ? data[base + o_off + (ulong)pos * stride + gx] : float2(0.0f);\n"
    "        sm[lx * s_str + bitrev_lg(pos, lg_n)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // Run xt independent length-N FFTs across threads (odd s_str = zero bank conflicts!)\n"
    "    const uint mask = N - 1u;\n"
    "    uint m = 1u;\n"
    "    if ((lg_n & 1u) != 0u) {\n"
    "        uint n_bf = (N >> 1) * xt;\n"
    "        for (uint q = tid; q < n_bf; q += P.tg_sz) {\n"
    "            uint lx = q & (xt - 1u);\n"
    "            uint idx = (q / xt) << 1;\n"
    "            uint sb = lx * s_str;\n"
    "            float2 u = sm[sb + idx];\n"
    "            float2 v = sm[sb + idx + 1u];\n"
    "            sm[sb + idx]      = u + v;\n"
    "            sm[sb + idx + 1u] = u - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        m = 2u;\n"
    "    }\n"
    "    while (m < N) {\n"
    "        uint step = m << 2;\n"
    "        uint s_tw = N / step;\n"
    "        uint n_bf = (N >> 2) * xt;\n"
    "        for (uint q = tid; q < n_bf; q += P.tg_sz) {\n"
    "            uint lx = q & (xt - 1u);\n"
    "            uint bf = q / xt;\n"
    "            uint blk = (bf / m) * step;\n"
    "            uint j = bf & (m - 1u);\n"
    "            uint sb = lx * s_str;\n"
    "            uint i0 = blk + j, i1 = i0 + m, i2 = i1 + m, i3 = i2 + m;\n"
    "            float2 v0 = sm[sb + i0];\n"
    "            float2 v2 = sm[sb + i1];\n"
    "            float2 v1 = sm[sb + i2];\n"
    "            float2 v3 = sm[sb + i3];\n"
    "            if (j > 0u) {\n"
    "                uint st = j * s_tw;\n"
    "                v1 = cmul(v1, tw[(1u * st) & mask]);\n"
    "                v2 = cmul(v2, tw[(2u * st) & mask]);\n"
    "                v3 = cmul(v3, tw[(3u * st) & mask]);\n"
    "            }\n"
    "            float2 a0 = v0 + v2, a1 = v0 - v2;\n"
    "            float2 a2 = v1 + v3, a3 = v1 - v3;\n"
    "            sm[sb + i0] = a0 + a2;\n"
    "            sm[sb + i2] = a0 - a2;\n"
    "            if (P.inv == 0u) {\n"
    "                sm[sb + i1] = float2(a1.x + a3.y, a1.y - a3.x);\n"
    "                sm[sb + i3] = float2(a1.x - a3.y, a1.y + a3.x);\n"
    "            } else {\n"
    "                sm[sb + i1] = float2(a1.x - a3.y, a1.y + a3.x);\n"
    "                sm[sb + i3] = float2(a1.x + a3.y, a1.y - a3.x);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        m = step;\n"
    "    }\n"
    "    for (uint k = tid; k < tot; k += P.tg_sz) {\n"
    "        uint lx = k & (xt - 1u);\n"
    "        uint pos = k / xt;\n"
    "        uint gx = x0 + lx;\n"
    "        if (gx < P.nx) {\n"
    "            data[base + o_off + (ulong)pos * stride + gx] = sm[lx * s_str + pos];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// General 256-wide Blelloch Exclusive Prefix Scan (supports arbitrary n)\n"
    "struct ScanP { uint n; uint n_blks; uint pad0; uint pad1; };\n"
    "kernel void nufft_scan_blk_k(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    device uint *blk_sums [[buffer(2)]],\n"
    "    constant ScanP &P [[buffer(3)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint sm[256];\n"
    "    uint idx = gid * 256u + tid;\n"
    "    uint val = (idx < P.n) ? in_b[idx] : 0u;\n"
    "    sm[tid] = val;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint off = 1u; off < 256u; off <<= 1) {\n"
    "        uint t = (tid >= off) ? sm[tid - off] : 0u;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        sm[tid] += t;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (idx < P.n) out_b[idx] = sm[tid] - val;\n"
    "    if (tid == 255u && P.n_blks > 1u) blk_sums[gid] = sm[255];\n"
    "}\n"
    "kernel void nufft_scan_add_k(\n"
    "    device uint *out_b [[buffer(0)]],\n"
    "    device const uint *blk_offs [[buffer(1)]],\n"
    "    constant ScanP &P [[buffer(2)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    uint idx = gid * 256u + tid;\n"
    "    if (idx < P.n) out_b[idx] += blk_offs[gid];\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Subgrid-Tiled Type-1 Binning & Contention-Free Spreading (1D/2D/3D)\n"
    "// -------------------------------------------------------------------\n"
    "struct BinP {\n"
    "    uint m; uint nfx; uint nfy; uint nfz;\n"
    "    uint tx; uint ty; uint tz; uint w;\n"
    "    uint nbx; uint nby; uint nbz; uint n_bins;\n"
    "    uint x_off; uint y_off; uint z_off; uint dim;\n"
    "};\n"
    "inline uint compute_bin_id(float xv, float yv, float zv, constant BinP &P,\n"
    "                           device atomic_uint *stat) {\n"
    "    if (!isfinite(xv) || (P.dim >= 2u && !isfinite(yv)) ||\n"
    "        (P.dim >= 3u && !isfinite(zv))) {\n"
    "        atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "        return 0u;\n"
    "    }\n"
    "    int hw = (int)(P.w >> 1);\n"
    "    int fx = 0; float ux = 0.0f;\n"
    "    wrap_to_grid_fu(xv, P.nfx, fx, ux);\n"
    "    uint i0x = (uint)((fx - hw + 1) & (int)(P.nfx - 1u));\n"
    "    uint bx = i0x / P.tx;\n"
    "    if (P.dim == 1u) return bx;\n"
    "    int fy = 0; float uy = 0.0f;\n"
    "    wrap_to_grid_fu(yv, P.nfy, fy, uy);\n"
    "    uint i0y = (uint)((fy - hw + 1) & (int)(P.nfy - 1u));\n"
    "    uint by = i0y / P.ty;\n"
    "    if (P.dim == 2u) return by * P.nbx + bx;\n"
    "    int fz = 0; float uz = 0.0f;\n"
    "    wrap_to_grid_fu(zv, P.nfz, fz, uz);\n"
    "    uint i0z = (uint)((fz - hw + 1) & (int)(P.nfz - 1u));\n"
    "    uint bz = i0z / P.tz;\n"
    "    return (bz * P.nby + by) * P.nbx + bx;\n"
    "}\n"
    "kernel void nufft_bin_count_k(\n"
    "    device const float *xb [[buffer(0)]],\n"
    "    device const float *yb [[buffer(1)]],\n"
    "    device const float *zb [[buffer(2)]],\n"
    "    device atomic_uint *bin_cnt [[buffer(3)]],\n"
    "    device atomic_uint *stat [[buffer(4)]],\n"
    "    constant BinP &P [[buffer(5)]],\n"
    "    uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid >= P.m) return;\n"
    "    float xv = xb[P.x_off + tid];\n"
    "    float yv = (P.dim >= 2u) ? yb[P.y_off + tid] : 0.0f;\n"
    "    float zv = (P.dim >= 3u) ? zb[P.z_off + tid] : 0.0f;\n"
    "    uint b = compute_bin_id(xv, yv, zv, P, stat);\n"
    "    atomic_fetch_add_explicit(&bin_cnt[b], 1u, memory_order_relaxed);\n"
    "}\n"
    "struct VblkPrepP { uint n_bins; uint max_per_tg; uint pad0; uint pad1; };\n"
    "kernel void nufft_vblk_count_k(\n"
    "    device const uint *bin_cnt [[buffer(0)]],\n"
    "    device uint *vblk_cnt [[buffer(1)]],\n"
    "    constant VblkPrepP &P [[buffer(2)]],\n"
    "    uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid >= P.n_bins) return;\n"
    "    uint c = bin_cnt[tid];\n"
    "    vblk_cnt[tid] = (c == 0u) ? 0u : ((c + P.max_per_tg - 1u) / P.max_per_tg);\n"
    "}\n"
    "kernel void nufft_vblk_build_k(\n"
    "    device const uint *bin_cnt [[buffer(0)]],\n"
    "    device const uint *bin_off [[buffer(1)]],\n"
    "    device const uint *vblk_cnt [[buffer(2)]],\n"
    "    device const uint *vblk_off [[buffer(3)]],\n"
    "    device uint4 *vblk_tab [[buffer(4)]],\n"
    "    device uint *ind_args [[buffer(5)]],\n"
    "    device const uint *stat [[buffer(6)]],\n"
    "    constant VblkPrepP &P [[buffer(7)]],\n"
    "    uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid >= P.n_bins) return;\n"
    "    uint vc = vblk_cnt[tid];\n"
    "    uint vo = vblk_off[tid];\n"
    "    uint bc = bin_cnt[tid];\n"
    "    uint bo = bin_off[tid];\n"
    "    for (uint k = 0u; k < vc; k++) {\n"
    "        uint s = bo + k * P.max_per_tg;\n"
    "        uint rem = bc - k * P.max_per_tg;\n"
    "        uint cnt = rem < P.max_per_tg ? rem : P.max_per_tg;\n"
    "        vblk_tab[vo + k] = uint4(tid, s, cnt, 0u);\n"
    "    }\n"
    "    if (tid == P.n_bins - 1u) {\n"
    "        uint total = vo + vc;\n"
    "        if (stat[0] != 0u || total == 0u) {\n"
    "            ind_args[0] = 0u; ind_args[1] = 0u; ind_args[2] = 0u;\n"
    "        } else {\n"
    "            ind_args[0] = total; ind_args[1] = 1u; ind_args[2] = 1u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void nufft_bin_scatter_k(\n"
    "    device const float *xb [[buffer(0)]],\n"
    "    device const float *yb [[buffer(1)]],\n"
    "    device const float *zb [[buffer(2)]],\n"
    "    device atomic_uint *bin_cur [[buffer(3)]],\n"
    "    device uint *sorted_idx [[buffer(4)]],\n"
    "    device atomic_uint *stat [[buffer(5)]],\n"
    "    constant BinP &P [[buffer(6)]],\n"
    "    uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid >= P.m) return;\n"
    "    float xv = xb[P.x_off + tid];\n"
    "    float yv = (P.dim >= 2u) ? yb[P.y_off + tid] : 0.0f;\n"
    "    float zv = (P.dim >= 3u) ? zb[P.z_off + tid] : 0.0f;\n"
    "    uint b = compute_bin_id(xv, yv, zv, P, stat);\n"
    "    uint pos = atomic_fetch_add_explicit(&bin_cur[b], 1u, memory_order_relaxed);\n"
    "    sorted_idx[pos] = tid;\n"
    "}\n"
    "\n"
    "struct SpreadP {\n"
    "    uint m; uint nfx; uint nfy; uint nfz;\n"
    "    uint tx; uint ty; uint tz; uint w;\n"
    "    uint deg; uint w_pad; uint es_off; uint nbx;\n"
    "    uint nby; uint batch; uint x_off; uint y_off;\n"
    "    uint z_off; uint c_off; uint real_only; uint pbc;\n"
    "};\n"
    "// 1D Tiled Spreading (tx=256, pad=256+w <= 268 cpx = 2.1 KiB TG-SRAM)\n"
    "kernel void nufft_spread_1d_tiled_k(\n"
    "    device const float *xb [[buffer(0)]],\n"
    "    device const float *cb [[buffer(1)]],\n"
    "    device const uint *sorted_idx [[buffer(2)]],\n"
    "    device const uint4 *vblk_tab [[buffer(3)]],\n"
    "    device atomic<float> *grid [[buffer(4)]],\n"
    "    device const float *es_tab [[buffer(5)]],\n"
    "    device atomic_uint *stat [[buffer(6)]],\n"
    "    constant SpreadP &P [[buffer(7)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup atomic_uint sm[272 * 2];\n"
    "    const uint4 vb = vblk_tab[gid];\n"
    "    const uint bx = vb.x;\n"
    "    const uint start = vb.y;\n"
    "    const uint cnt = vb.z;\n"
    "    const uint sx = P.tx + P.w;\n"
    "    const uint base_x = bx * P.tx;\n"
    "    const uint mx = P.nfx - 1u;\n"
    "    const int hw = (int)(P.w >> 1);\n"
    "    for (uint b = 0u; b < P.batch; b++) {\n"
    "        for (uint i = tid; i < sx * 2u; i += 128u) {\n"
    "            atomic_store_explicit(&sm[i], 0u, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint p = tid; p < cnt; p += 128u) {\n"
    "            uint j = sorted_idx[start + p];\n"
    "            int fx = 0; float ux = 0.0f;\n"
    "            wrap_to_grid_fu(xb[P.x_off + j], P.nfx, fx, ux);\n"
    "            uint i0x = (uint)((fx - hw + 1) & (int)mx);\n"
    "            uint lx0 = i0x - base_x;\n"
    "            float2 c = load_c32(cb, P.c_off + b * P.m * 2u, j);\n"
    "            if (!isfinite(c.x) || !isfinite(c.y)) {\n"
    "                atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "                continue;\n"
    "            }\n"
    "            float wx[12];\n"
    "            eval_es_w(es_tab, P.es_off, P.w, P.deg, P.w_pad, ux, wx);\n"
    "            for (uint rx = 0u; rx < P.w; rx++) {\n"
    "                uint lx = lx0 + rx;\n"
    "                tg_atomic_add_f32(&sm[lx * 2u], c.x * wx[rx]);\n"
    "                tg_atomic_add_f32(&sm[lx * 2u + 1u], c.y * wx[rx]);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const ulong gbase = (ulong)b * P.nfx * 2ul;\n"
    "        for (uint lx = tid; lx < sx; lx += 128u) {\n"
    "            float vr = as_type<float>(atomic_load_explicit(&sm[lx * 2u], memory_order_relaxed));\n"
    "            float vi = as_type<float>(atomic_load_explicit(&sm[lx * 2u + 1u], memory_order_relaxed));\n"
    "            if (vr != 0.0f || vi != 0.0f) {\n"
    "                uint gx = (base_x + lx) & mx;\n"
    "                atomic_fetch_add_explicit(&grid[gbase + gx * 2u], vr, memory_order_relaxed);\n"
    "                atomic_fetch_add_explicit(&grid[gbase + gx * 2u + 1u], vi, memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2D Simdgroup-32 Tiled Spreading (tx=16, ty=16, 28x28 = 6.3 KiB TG-SRAM)\n"
    "// Supports both complex Type-1 (real_only==0) and real Pipe-Menon (real_only==1)!\n"
    "kernel void nufft_spread_2d_tiled_k(\n"
    "    device const float *xb [[buffer(0)]],\n"
    "    device const float *yb [[buffer(1)]],\n"
    "    device const float *cb [[buffer(2)]],\n"
    "    device const uint *sorted_idx [[buffer(3)]],\n"
    "    device const uint4 *vblk_tab [[buffer(4)]],\n"
    "    device atomic<float> *grid [[buffer(5)]],\n"
    "    device const float *es_tab [[buffer(6)]],\n"
    "    device atomic_uint *stat [[buffer(7)]],\n"
    "    constant SpreadP &P [[buffer(8)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup atomic_uint sm[28 * 28 * 2];\n"
    "    threadgroup float sm_w[4][24];\n"
    "    const uint4 vb = vblk_tab[gid];\n"
    "    const uint bin = vb.x;\n"
    "    const uint start = vb.y;\n"
    "    const uint cnt = vb.z;\n"
    "    const uint bx = bin % P.nbx;\n"
    "    const uint by = bin / P.nbx;\n"
    "    const uint sx = P.tx + P.w;\n"
    "    const uint sy = P.ty + P.w;\n"
    "    const uint base_x = bx * P.tx;\n"
    "    const uint base_y = by * P.ty;\n"
    "    const uint mx = P.nfx - 1u;\n"
    "    const uint my = P.nfy - 1u;\n"
    "    const int hw = (int)(P.w >> 1);\n"
    "    const uint w2 = P.w * P.w;\n"
    "    const uint n_cells = sx * sy;\n"
    "    const uint comps = P.real_only ? 1u : 2u;\n"
    "    for (uint b = 0u; b < P.batch; b++) {\n"
    "        for (uint i = tid; i < n_cells * comps; i += 128u) {\n"
    "            atomic_store_explicit(&sm[i], 0u, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint p = sg_id; p < cnt; p += 4u) {\n"
    "            uint j = sorted_idx[start + p];\n"
    "            int fx = 0, fy = 0; float ux = 0.0f, uy = 0.0f;\n"
    "            wrap_to_grid_fu(xb[P.x_off + j], P.nfx, fx, ux);\n"
    "            wrap_to_grid_fu(yb[P.y_off + j], P.nfy, fy, uy);\n"
    "            uint lx0 = (uint)((fx - hw + 1) & (int)mx) - base_x;\n"
    "            uint ly0 = (uint)((fy - hw + 1) & (int)my) - base_y;\n"
    "            float2 c;\n"
    "            if (P.real_only != 0u) {\n"
    "                c = float2(cb[P.c_off + b * P.m + j], 0.0f);\n"
    "            } else {\n"
    "                c = load_c32(cb, P.c_off + b * P.m * 2u, j);\n"
    "            }\n"
    "            if (!isfinite(c.x) || (!P.real_only && !isfinite(c.y))) {\n"
    "                if (sid == 0u) atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "                continue;\n"
    "            }\n"
    "            if (sid < P.w) {\n"
    "                sm_w[sg_id][sid] = eval_es_one(es_tab, P.es_off, P.deg, P.w_pad, ux, sid);\n"
    "            } else if (sid >= 16u && sid < 16u + P.w) {\n"
    "                uint ry = sid - 16u;\n"
    "                sm_w[sg_id][12u + ry] = eval_es_one(es_tab, P.es_off, P.deg, P.w_pad, uy, ry);\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint q = sid; q < w2; q += 32u) {\n"
    "                uint ry = q / P.w;\n"
    "                uint rx = q - ry * P.w;\n"
    "                float wt = sm_w[sg_id][rx] * sm_w[sg_id][12u + ry];\n"
    "                uint cell = (ly0 + ry) * sx + (lx0 + rx);\n"
    "                if (P.real_only != 0u) {\n"
    "                    tg_atomic_add_f32(&sm[cell], c.x * wt);\n"
    "                } else {\n"
    "                    tg_atomic_add_f32(&sm[cell * 2u], c.x * wt);\n"
    "                    tg_atomic_add_f32(&sm[cell * 2u + 1u], c.y * wt);\n"
    "                }\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const ulong gbase = (ulong)b * (ulong)P.nfx * (ulong)P.nfy * (ulong)comps;\n"
    "        for (uint cell = tid; cell < n_cells; cell += 128u) {\n"
    "            uint ly = cell / sx;\n"
    "            uint lx = cell - ly * sx;\n"
    "            uint gx = (base_x + lx) & mx;\n"
    "            uint gy = (base_y + ly) & my;\n"
    "            ulong gi = gbase + ((ulong)gy * P.nfx + gx) * (ulong)comps;\n"
    "            if (P.real_only != 0u) {\n"
    "                float vr = as_type<float>(atomic_load_explicit(&sm[cell], memory_order_relaxed));\n"
    "                if (vr != 0.0f) atomic_fetch_add_explicit(&grid[gi], vr, memory_order_relaxed);\n"
    "            } else {\n"
    "                float vr = as_type<float>(atomic_load_explicit(&sm[cell * 2u], memory_order_relaxed));\n"
    "                float vi = as_type<float>(atomic_load_explicit(&sm[cell * 2u + 1u], memory_order_relaxed));\n"
    "                if (vr != 0.0f || vi != 0.0f) {\n"
    "                    atomic_fetch_add_explicit(&grid[gi], vr, memory_order_relaxed);\n"
    "                    atomic_fetch_add_explicit(&grid[gi + 1ul], vi, memory_order_relaxed);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 3D Simdgroup-32 Tiled Spreading (w<=6: 8^3 -> 14^3=21.9 KiB; w==8: 4^3 -> 12^3=13.8 KiB)\n"
    "kernel void nufft_spread_3d_tiled_k(\n"
    "    device const float *xb [[buffer(0)]],\n"
    "    device const float *yb [[buffer(1)]],\n"
    "    device const float *zb [[buffer(2)]],\n"
    "    device const float *cb [[buffer(3)]],\n"
    "    device const uint *sorted_idx [[buffer(4)]],\n"
    "    device const uint4 *vblk_tab [[buffer(5)]],\n"
    "    device atomic<float> *grid [[buffer(6)]],\n"
    "    device const float *es_tab [[buffer(7)]],\n"
    "    device atomic_uint *stat [[buffer(8)]],\n"
    "    constant SpreadP &P [[buffer(9)]],\n"
    "    threadgroup atomic_uint *sm [[threadgroup(0)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float sm_w[4][36];\n"
    "    const uint4 vb = vblk_tab[gid];\n"
    "    const uint bin = vb.x;\n"
    "    const uint start = vb.y;\n"
    "    const uint cnt = vb.z;\n"
    "    const uint bx = bin % P.nbx;\n"
    "    const uint rem_yz = bin / P.nbx;\n"
    "    const uint by = rem_yz % P.nby;\n"
    "    const uint bz = rem_yz / P.nby;\n"
    "    const uint sx = P.tx + P.w;\n"
    "    const uint sy = P.ty + P.w;\n"
    "    const uint sz = P.tz + P.w;\n"
    "    const uint base_x = bx * P.tx, base_y = by * P.ty, base_z = bz * P.tz;\n"
    "    const uint mx = P.nfx - 1u, my = P.nfy - 1u, mz = P.nfz - 1u;\n"
    "    const int hw = (int)(P.w >> 1);\n"
    "    const uint w2 = P.w * P.w;\n"
    "    const uint w3 = w2 * P.w;\n"
    "    const uint n_cells = sx * sy * sz;\n"
    "    const ulong vol = (ulong)P.nfx * (ulong)P.nfy * (ulong)P.nfz;\n"
    "    for (uint b = 0u; b < P.batch; b++) {\n"
    "        for (uint i = tid; i < n_cells * 2u; i += 128u) {\n"
    "            atomic_store_explicit(&sm[i], 0u, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint p = sg_id; p < cnt; p += 4u) {\n"
    "            uint j = sorted_idx[start + p];\n"
    "            int fx = 0, fy = 0, fz = 0; float ux = 0.0f, uy = 0.0f, uz = 0.0f;\n"
    "            wrap_to_grid_fu(xb[P.x_off + j], P.nfx, fx, ux);\n"
    "            wrap_to_grid_fu(yb[P.y_off + j], P.nfy, fy, uy);\n"
    "            wrap_to_grid_fu(zb[P.z_off + j], P.nfz, fz, uz);\n"
    "            uint lx0 = (uint)((fx - hw + 1) & (int)mx) - base_x;\n"
    "            uint ly0 = (uint)((fy - hw + 1) & (int)my) - base_y;\n"
    "            uint lz0 = (uint)((fz - hw + 1) & (int)mz) - base_z;\n"
    "            float2 c = load_c32(cb, P.c_off + b * P.m * 2u, j);\n"
    "            if (!isfinite(c.x) || !isfinite(c.y)) {\n"
    "                if (sid == 0u) atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "                continue;\n"
    "            }\n"
    "            if (sid < P.w) {\n"
    "                sm_w[sg_id][sid] = eval_es_one(es_tab, P.es_off, P.deg, P.w_pad, ux, sid);\n"
    "                sm_w[sg_id][12u + sid] = eval_es_one(es_tab, P.es_off, P.deg, P.w_pad, uy, sid);\n"
    "                sm_w[sg_id][24u + sid] = eval_es_one(es_tab, P.es_off, P.deg, P.w_pad, uz, sid);\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint q = sid; q < w3; q += 32u) {\n"
    "                uint rz = q / w2;\n"
    "                uint rem = q - rz * w2;\n"
    "                uint ry = rem / P.w;\n"
    "                uint rx = rem - ry * P.w;\n"
    "                float wt = sm_w[sg_id][rx] * sm_w[sg_id][12u + ry] * sm_w[sg_id][24u + rz];\n"
    "                uint cell = ((lz0 + rz) * sy + (ly0 + ry)) * sx + (lx0 + rx);\n"
    "                tg_atomic_add_f32(&sm[cell * 2u], c.x * wt);\n"
    "                tg_atomic_add_f32(&sm[cell * 2u + 1u], c.y * wt);\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const ulong gbase = (ulong)b * vol * 2ul;\n"
    "        for (uint cell = tid; cell < n_cells; cell += 128u) {\n"
    "            float vr = as_type<float>(atomic_load_explicit(&sm[cell * 2u], memory_order_relaxed));\n"
    "            float vi = as_type<float>(atomic_load_explicit(&sm[cell * 2u + 1u], memory_order_relaxed));\n"
    "            if (vr != 0.0f || vi != 0.0f) {\n"
    "                uint lz = cell / (sx * sy);\n"
    "                uint rem = cell - lz * (sx * sy);\n"
    "                uint ly = rem / sx;\n"
    "                uint lx = rem - ly * sx;\n"
    "                uint gx = (base_x + lx) & mx;\n"
    "                uint gy = (base_y + ly) & my;\n"
    "                uint gz = (base_z + lz) & mz;\n"
    "                ulong gi = gbase + (((ulong)gz * P.nfy + gy) * P.nfx + gx) * 2ul;\n"
    "                atomic_fetch_add_explicit(&grid[gi], vr, memory_order_relaxed);\n"
    "                atomic_fetch_add_explicit(&grid[gi + 1ul], vi, memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 3D Sorted Simdgroup-32 Global Spread Fallback for w in {10, 12}\n"
    "kernel void nufft_spread_3d_sorted_k(\n"
    "    device const float *xb [[buffer(0)]],\n"
    "    device const float *yb [[buffer(1)]],\n"
    "    device const float *zb [[buffer(2)]],\n"
    "    device const float *cb [[buffer(3)]],\n"
    "    device const uint *sorted_idx [[buffer(4)]],\n"
    "    device atomic<float> *grid [[buffer(5)]],\n"
    "    device const float *es_tab [[buffer(6)]],\n"
    "    device atomic_uint *stat [[buffer(7)]],\n"
    "    constant SpreadP &P [[buffer(8)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float sm_w[4][36];\n"
    "    const uint p = gid * 4u + sg_id;\n"
    "    if (p >= P.m) return;\n"
    "    const uint j = sorted_idx[p];\n"
    "    int fx = 0, fy = 0, fz = 0; float ux = 0.0f, uy = 0.0f, uz = 0.0f;\n"
    "    wrap_to_grid_fu(xb[P.x_off + j], P.nfx, fx, ux);\n"
    "    wrap_to_grid_fu(yb[P.y_off + j], P.nfy, fy, uy);\n"
    "    wrap_to_grid_fu(zb[P.z_off + j], P.nfz, fz, uz);\n"
    "    const uint mx = P.nfx - 1u, my = P.nfy - 1u, mz = P.nfz - 1u;\n"
    "    const int hw = (int)(P.w >> 1);\n"
    "    uint i0x = (uint)((fx - hw + 1) & (int)mx);\n"
    "    uint i0y = (uint)((fy - hw + 1) & (int)my);\n"
    "    uint i0z = (uint)((fz - hw + 1) & (int)mz);\n"
    "    if (sid < P.w) sm_w[sg_id][sid] = eval_es_one(es_tab, P.es_off, P.deg, P.w_pad, ux, sid);\n"
    "    if (sid < P.w) sm_w[sg_id][12u + sid] = eval_es_one(es_tab, P.es_off, P.deg, P.w_pad, uy, sid);\n"
    "    if (sid < P.w) sm_w[sg_id][24u + sid] = eval_es_one(es_tab, P.es_off, P.deg, P.w_pad, uz, sid);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint w2 = P.w * P.w, w3 = w2 * P.w;\n"
    "    const ulong vol = (ulong)P.nfx * (ulong)P.nfy * (ulong)P.nfz;\n"
    "    for (uint b = 0u; b < P.batch; b++) {\n"
    "        float2 c = load_c32(cb, P.c_off + b * P.m * 2u, j);\n"
    "        if (!isfinite(c.x) || !isfinite(c.y)) {\n"
    "            if (sid == 0u) atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "            continue;\n"
    "        }\n"
    "        const ulong gbase = (ulong)b * vol * 2ul;\n"
    "        for (uint q = sid; q < w3; q += 32u) {\n"
    "            uint rz = q / w2, rem = q - rz * w2, ry = rem / P.w, rx = rem - ry * P.w;\n"
    "            float wt = sm_w[sg_id][rx] * sm_w[sg_id][12u + ry] * sm_w[sg_id][24u + rz];\n"
    "            uint gx = (i0x + rx) & mx, gy = (i0y + ry) & my, gz = (i0z + rz) & mz;\n"
    "            ulong gi = gbase + (((ulong)gz * P.nfy + gy) * P.nfx + gx) * 2ul;\n"
    "            atomic_fetch_add_explicit(&grid[gi], c.x * wt, memory_order_relaxed);\n"
    "            atomic_fetch_add_explicit(&grid[gi + 1ul], c.y * wt, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Type-1 Deconv-Crop & Type-2 Pre-Deconv-Pad (1D/2D/3D)\n"
    "// For 2D: transposed==1 reads/writes grid in transposed (nfx, nfy) layout,\n"
    "// eliminating an entire full-grid transpose pass!\n"
    "struct DeconvP {\n"
    "    uint nx; uint ny; uint nz; uint nfx;\n"
    "    uint nfy; uint nfz; uint batch; uint fft_order;\n"
    "    uint transposed; uint io_off; uint dim; uint pad;\n"
    "};\n"
    "kernel void nufft_deconv_crop_k(\n"
    "    device const float2 *grid [[buffer(0)]],\n"
    "    device const float *ipx [[buffer(1)]],\n"
    "    device const float *ipy [[buffer(2)]],\n"
    "    device const float *ipz [[buffer(3)]],\n"
    "    device float *f_out [[buffer(4)]],\n"
    "    device atomic_uint *stat [[buffer(5)]],\n"
    "    constant DeconvP &P [[buffer(6)]],\n"
    "    uint3 tid [[thread_position_in_grid]]) {\n"
    "    const uint ix = tid.x;\n"
    "    const uint iy = (P.dim >= 2u) ? tid.y : 0u;\n"
    "    const uint iz_b = tid.z;\n"
    "    const uint iz = (P.dim == 3u) ? (iz_b % P.nz) : 0u;\n"
    "    const uint b = (P.dim == 3u) ? (iz_b / P.nz) : iz_b;\n"
    "    if (ix >= P.nx || iy >= P.ny || iz >= P.nz || b >= P.batch) return;\n"
    "    uint bx = mode_to_fine_bin(ix, P.nx, P.nfx, P.fft_order);\n"
    "    uint by = (P.dim >= 2u) ? mode_to_fine_bin(iy, P.ny, P.nfy, P.fft_order) : 0u;\n"
    "    uint bz = (P.dim == 3u) ? mode_to_fine_bin(iz, P.nz, P.nfz, P.fft_order) : 0u;\n"
    "    float d = ipx[ix];\n"
    "    if (P.dim >= 2u) d *= ipy[iy];\n"
    "    if (P.dim == 3u) d *= ipz[iz];\n"
    "    ulong gidx;\n"
    "    if (P.dim == 1u) {\n"
    "        gidx = (ulong)b * P.nfx + bx;\n"
    "    } else if (P.dim == 2u) {\n"
    "        ulong gb = (ulong)b * P.nfx * P.nfy;\n"
    "        gidx = gb + (P.transposed ? ((ulong)bx * P.nfy + by) : ((ulong)by * P.nfx + bx));\n"
    "    } else {\n"
    "        gidx = (((ulong)b * P.nfz + bz) * P.nfy + by) * P.nfx + bx;\n"
    "    }\n"
    "    float2 v = grid[gidx] * d;\n"
    "    if (!isfinite(v.x) || !isfinite(v.y)) {\n"
    "        atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "    }\n"
    "    ulong oidx = (((ulong)b * P.nz + iz) * P.ny + iy) * P.nx + ix;\n"
    "    store_c32(f_out, P.io_off, (uint)oidx, v);\n"
    "}\n"
    "kernel void nufft_pre_deconv_pad_k(\n"
    "    device const float *f_in [[buffer(0)]],\n"
    "    device const float *ipx [[buffer(1)]],\n"
    "    device const float *ipy [[buffer(2)]],\n"
    "    device const float *ipz [[buffer(3)]],\n"
    "    device float2 *grid [[buffer(4)]],\n"
    "    device atomic_uint *stat [[buffer(5)]],\n"
    "    constant DeconvP &P [[buffer(6)]],\n"
    "    uint3 tid [[thread_position_in_grid]]) {\n"
    "    const uint ix = tid.x;\n"
    "    const uint iy = (P.dim >= 2u) ? tid.y : 0u;\n"
    "    const uint iz_b = tid.z;\n"
    "    const uint iz = (P.dim == 3u) ? (iz_b % P.nz) : 0u;\n"
    "    const uint b = (P.dim == 3u) ? (iz_b / P.nz) : iz_b;\n"
    "    if (ix >= P.nx || iy >= P.ny || iz >= P.nz || b >= P.batch) return;\n"
    "    ulong iidx = (((ulong)b * P.nz + iz) * P.ny + iy) * P.nx + ix;\n"
    "    float2 v = load_c32(f_in, P.io_off, (uint)iidx);\n"
    "    if (!isfinite(v.x) || !isfinite(v.y)) {\n"
    "        atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "        v = float2(0.0f);\n"
    "    }\n"
    "    float d = ipx[ix];\n"
    "    if (P.dim >= 2u) d *= ipy[iy];\n"
    "    if (P.dim == 3u) d *= ipz[iz];\n"
    "    uint bx = mode_to_fine_bin(ix, P.nx, P.nfx, P.fft_order);\n"
    "    uint by = (P.dim >= 2u) ? mode_to_fine_bin(iy, P.ny, P.nfy, P.fft_order) : 0u;\n"
    "    uint bz = (P.dim == 3u) ? mode_to_fine_bin(iz, P.nz, P.nfz, P.fft_order) : 0u;\n"
    "    ulong gidx;\n"
    "    if (P.dim == 1u) {\n"
    "        gidx = (ulong)b * P.nfx + bx;\n"
    "    } else if (P.dim == 2u) {\n"
    "        ulong gb = (ulong)b * P.nfx * P.nfy;\n"
    "        gidx = gb + (P.transposed ? ((ulong)bx * P.nfy + by) : ((ulong)by * P.nfx + bx));\n"
    "    } else {\n"
    "        gidx = (((ulong)b * P.nfz + bz) * P.nfy + by) * P.nfx + bx;\n"
    "    }\n"
    "    grid[gidx] = v * d;\n"
    "}\n"
    "\n"
    "// Type-2 Gather Interpolation (1D/2D/3D, zero atomics, optional sorted_idx)\n"
    "struct InterpP {\n"
    "    uint m; uint m_full; uint nfx; uint nfy;\n"
    "    uint nfz; uint w; uint deg; uint w_pad;\n"
    "    uint es_off; uint batch; uint dim; uint use_sorted;\n"
    "    uint x_off; uint y_off; uint z_off; uint c_off;\n"
    "};\n"
    "kernel void nufft_interp_k(\n"
    "    device const float2 *grid [[buffer(0)]],\n"
    "    device const float *xb [[buffer(1)]],\n"
    "    device const float *yb [[buffer(2)]],\n"
    "    device const float *zb [[buffer(3)]],\n"
    "    device const uint *sorted_idx [[buffer(4)]],\n"
    "    device float *c_out [[buffer(5)]],\n"
    "    device const float *es_tab [[buffer(6)]],\n"
    "    device atomic_uint *stat [[buffer(7)]],\n"
    "    constant InterpP &P [[buffer(8)]],\n"
    "    uint2 tid [[thread_position_in_grid]]) {\n"
    "    if (tid.x >= P.m || tid.y >= P.batch) return;\n"
    "    const uint j = P.use_sorted ? sorted_idx[tid.x] : tid.x;\n"
    "    const uint b = tid.y;\n"
    "    float xv = xb[P.x_off + j];\n"
    "    float yv = (P.dim >= 2u) ? yb[P.y_off + j] : 0.0f;\n"
    "    float zv = (P.dim >= 3u) ? zb[P.z_off + j] : 0.0f;\n"
    "    if (!isfinite(xv) || (P.dim >= 2u && !isfinite(yv)) ||\n"
    "        (P.dim >= 3u && !isfinite(zv))) {\n"
    "        atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "        store_c32(c_out, P.c_off + b * P.m_full * 2u, j, float2(0.0f));\n"
    "        return;\n"
    "    }\n"
    "    const int hw = (int)(P.w >> 1);\n"
    "    const uint mx = P.nfx - 1u, my = P.nfy - 1u, mz = P.nfz - 1u;\n"
    "    float wx[12], wy[12], wz[12];\n"
    "    int fx = 0; float ux = 0.0f;\n"
    "    wrap_to_grid_fu(xv, P.nfx, fx, ux);\n"
    "    uint i0x = (uint)((fx - hw + 1) & (int)mx);\n"
    "    eval_es_w(es_tab, P.es_off, P.w, P.deg, P.w_pad, ux, wx);\n"
    "    float2 acc = float2(0.0f);\n"
    "    if (P.dim == 1u) {\n"
    "        device const float2 *g = grid + (ulong)b * P.nfx;\n"
    "        for (uint rx = 0u; rx < P.w; rx++) {\n"
    "            acc = fma(float2(wx[rx]), g[(i0x + rx) & mx], acc);\n"
    "        }\n"
    "    } else if (P.dim == 2u) {\n"
    "        int fy = 0; float uy = 0.0f;\n"
    "        wrap_to_grid_fu(yv, P.nfy, fy, uy);\n"
    "        uint i0y = (uint)((fy - hw + 1) & (int)my);\n"
    "        eval_es_w(es_tab, P.es_off, P.w, P.deg, P.w_pad, uy, wy);\n"
    "        device const float2 *g = grid + (ulong)b * (ulong)P.nfx * P.nfy;\n"
    "        for (uint ry = 0u; ry < P.w; ry++) {\n"
    "            device const float2 *row = g + (ulong)((i0y + ry) & my) * P.nfx;\n"
    "            float2 rs = float2(0.0f);\n"
    "            for (uint rx = 0u; rx < P.w; rx++) {\n"
    "                rs = fma(float2(wx[rx]), row[(i0x + rx) & mx], rs);\n"
    "            }\n"
    "            acc = fma(float2(wy[ry]), rs, acc);\n"
    "        }\n"
    "    } else {\n"
    "        int fy = 0, fz = 0; float uy = 0.0f, uz = 0.0f;\n"
    "        wrap_to_grid_fu(yv, P.nfy, fy, uy);\n"
    "        wrap_to_grid_fu(zv, P.nfz, fz, uz);\n"
    "        uint i0y = (uint)((fy - hw + 1) & (int)my);\n"
    "        uint i0z = (uint)((fz - hw + 1) & (int)mz);\n"
    "        eval_es_w(es_tab, P.es_off, P.w, P.deg, P.w_pad, uy, wy);\n"
    "        eval_es_w(es_tab, P.es_off, P.w, P.deg, P.w_pad, uz, wz);\n"
    "        const ulong xy = (ulong)P.nfx * P.nfy;\n"
    "        device const float2 *g = grid + (ulong)b * xy * P.nfz;\n"
    "        for (uint rz = 0u; rz < P.w; rz++) {\n"
    "            device const float2 *slab = g + (ulong)((i0z + rz) & mz) * xy;\n"
    "            float2 zs = float2(0.0f);\n"
    "            for (uint ry = 0u; ry < P.w; ry++) {\n"
    "                device const float2 *row = slab + (ulong)((i0y + ry) & my) * P.nfx;\n"
    "                float2 rs = float2(0.0f);\n"
    "                for (uint rx = 0u; rx < P.w; rx++) {\n"
    "                    rs = fma(float2(wx[rx]), row[(i0x + rx) & mx], rs);\n"
    "                }\n"
    "                zs = fma(float2(wy[ry]), rs, zs);\n"
    "            }\n"
    "            acc = fma(float2(wz[rz]), zs, acc);\n"
    "        }\n"
    "    }\n"
    "    if (!isfinite(acc.x) || !isfinite(acc.y)) {\n"
    "        atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "    }\n"
    "    store_c32(c_out, P.c_off + b * P.m_full * 2u, j, acc);\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 3:
// Type-3 On-Device Bounds/Pre/Post, Fused CZT, Pruned Toeplitz CG, & Summary
// ---------------------------------------------------------------------------

static const char kNufftMslPart3[] =
    "// --- Type-3 On-Device Min/Max Bounding-Box Reduction (Private-Buffer Safe!) ---\n"
    "struct MinMaxP { uint n; uint off_f; uint n_tgs; uint pad; };\n"
    "kernel void nufft_minmax_p1_k(\n"
    "    device const float *arr [[buffer(0)]],\n"
    "    device float2 *partials [[buffer(1)]],\n"
    "    device atomic_uint *stat [[buffer(2)]],\n"
    "    constant MinMaxP &P [[buffer(3)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float smin[256];\n"
    "    threadgroup float smax[256];\n"
    "    float lo = INFINITY, hi = -INFINITY;\n"
    "    uint stride = P.n_tgs * 256u;\n"
    "    for (uint i = gid * 256u + tid; i < P.n; i += stride) {\n"
    "        float v = arr[P.off_f + i];\n"
    "        if (!isfinite(v)) {\n"
    "            atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "        } else {\n"
    "            lo = v < lo ? v : lo;\n"
    "            hi = v > hi ? v : hi;\n"
    "        }\n"
    "    }\n"
    "    smin[tid] = lo; smax[tid] = hi;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
    "        if (tid < s) {\n"
    "            smin[tid] = smin[tid] < smin[tid + s] ? smin[tid] : smin[tid + s];\n"
    "            smax[tid] = smax[tid] > smax[tid + s] ? smax[tid] : smax[tid + s];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) partials[gid] = float2(smin[0], smax[0]);\n"
    "}\n"
    "struct T3MetaP {\n"
    "    uint n_tgs; uint nfx; uint nfy; uint w;\n"
    "    uint dim; uint pad0; uint pad1; uint pad2;\n"
    "};\n"
    "// Computes axis metadata [x0, s0, dx, inv_dx] for X (slot 0) and Y (slot 1)\n"
    "// and checks 8/pi * X * S + 2*w + 4 <= nf (setting stat |= 2u on overflow!).\n"
    "kernel void nufft_t3_build_meta_k(\n"
    "    device const float2 *px_min [[buffer(0)]],\n"
    "    device const float2 *psx_min [[buffer(1)]],\n"
    "    device const float2 *py_min [[buffer(2)]],\n"
    "    device const float2 *psy_min [[buffer(3)]],\n"
    "    device float4 *meta_out [[buffer(4)]],\n"
    "    device atomic_uint *stat [[buffer(5)]],\n"
    "    constant T3MetaP &P [[buffer(6)]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (tid != 0u) return;\n"
    "    for (uint d = 0u; d < P.dim; d++) {\n"
    "        device const float2 *pa = (d == 0u) ? px_min : py_min;\n"
    "        device const float2 *pb = (d == 0u) ? psx_min : psy_min;\n"
    "        uint nf = (d == 0u) ? P.nfx : P.nfy;\n"
    "        float xlo = INFINITY, xhi = -INFINITY;\n"
    "        float slo = INFINITY, shi = -INFINITY;\n"
    "        for (uint i = 0u; i < P.n_tgs; i++) {\n"
    "            float2 a = pa[i], b = pb[i];\n"
    "            if (a.x < xlo) xlo = a.x;\n"
    "            if (a.y > xhi) xhi = a.y;\n"
    "            if (b.x < slo) slo = b.x;\n"
    "            if (b.y > shi) shi = b.y;\n"
    "        }\n"
    "        float x0 = 0.5f * xlo + 0.5f * xhi;\n"
    "        float X  = 0.5f * xhi - 0.5f * xlo;\n"
    "        float s0 = 0.5f * slo + 0.5f * shi;\n"
    "        float S  = 0.5f * shi - 0.5f * slo;\n"
    "        if (!isfinite(x0) || !isfinite(X) || !isfinite(s0) || !isfinite(S)) {\n"
    "            atomic_fetch_or_explicit(stat, 2u, memory_order_relaxed);\n"
    "            meta_out[d] = float4(0.0f, 0.0f, 1.0f, 1.0f);\n"
    "            continue;\n"
    "        }\n"
    "        float xe = X > 1e-6f ? X : 1e-6f;\n"
    "        float se = S > 1e-6f ? S : 1e-6f;\n"
    "        float need = (8.0f / NUFFT_PI_F) * xe * se + 2.0f * (float)P.w + 4.0f;\n"
    "        if (nf < 32u || !isfinite(need) || need > (float)nf) {\n"
    "            atomic_fetch_or_explicit(stat, 2u, memory_order_relaxed);\n"
    "            meta_out[d] = float4(x0, s0, 1.0f, 1.0f);\n"
    "            continue;\n"
    "        }\n"
    "        float havail = 0.25f * (float)nf - 1.0f - 0.5f * (float)P.w;\n"
    "        float dx = sqrt((0.5f * NUFFT_PI_F / se) * (xe / havail));\n"
    "        meta_out[d] = float4(x0, s0, dx, 1.0f / dx);\n"
    "    }\n"
    "}\n"
    "struct T3PreP {\n"
    "    uint m; uint nfx; uint nfy; uint batch;\n"
    "    uint dim; uint x_off; uint y_off; uint c_off;\n"
    "    float sgn; uint pad0; uint pad1; uint pad2;\n"
    "};\n"
    "// Converts Type-3 source coords x -> scaled periodic angle [0, 2*pi) for our\n"
    "// Type-1 spreader AND pre-modulates c_tilde[j] = c[j] * exp(i*sgn*(s0 . xt)).\n"
    "kernel void nufft_t3_prep_src_k(\n"
    "    device const float *xb [[buffer(0)]],\n"
    "    device const float *yb [[buffer(1)]],\n"
    "    device const float *cb [[buffer(2)]],\n"
    "    device const float4 *meta [[buffer(3)]],\n"
    "    device float *x_scaled [[buffer(4)]],\n"
    "    device float *y_scaled [[buffer(5)]],\n"
    "    device float *c_mod [[buffer(6)]],\n"
    "    device atomic_uint *stat [[buffer(7)]],\n"
    "    constant T3PreP &P [[buffer(8)]],\n"
    "    uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid >= P.m) return;\n"
    "    float4 mx = meta[0];\n"
    "    float xt = xb[P.x_off + tid] - mx.x;\n"
    "    float px = xt * mx.w;\n"
    "    x_scaled[tid] = px * (NUFFT_TWO_PI_F / (float)P.nfx);\n"
    "    float2 ph = sincos_prod(P.sgn * mx.y, xt);\n"
    "    if (P.dim >= 2u) {\n"
    "        float4 my = meta[1];\n"
    "        float yt = yb[P.y_off + tid] - my.x;\n"
    "        float py = yt * my.w;\n"
    "        y_scaled[tid] = py * (NUFFT_TWO_PI_F / (float)P.nfy);\n"
    "        float2 phy = sincos_prod(P.sgn * my.y, yt);\n"
    "        ph = cmul(ph, phy);\n"
    "    }\n"
    "    for (uint b = 0u; b < P.batch; b++) {\n"
    "        float2 c = load_c32(cb, P.c_off + b * P.m * 2u, tid);\n"
    "        if (!isfinite(c.x) || !isfinite(c.y)) {\n"
    "            atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "            c = float2(0.0f);\n"
    "        }\n"
    "        store_c32(c_mod, b * P.m * 2u, tid, cmul(c, ph));\n"
    "    }\n"
    "}\n"
    "struct T3DeconvP { uint nfx; uint nfy; uint batch; uint dim; };\n"
    "kernel void nufft_t3_pre_deconv_k(\n"
    "    device float2 *grid [[buffer(0)]],\n"
    "    device const float *ipx [[buffer(1)]],\n"
    "    device const float *ipy [[buffer(2)]],\n"
    "    constant T3DeconvP &P [[buffer(3)]],\n"
    "    uint3 tid [[thread_position_in_grid]]) {\n"
    "    const uint n1x = P.nfx >> 1;\n"
    "    const uint n1y = (P.dim >= 2u) ? (P.nfy >> 1) : 1u;\n"
    "    if (tid.x >= n1x || tid.y >= n1y || tid.z >= P.batch) return;\n"
    "    int kx = (int)tid.x - (int)(n1x >> 1);\n"
    "    uint bx = (uint)(kx < 0 ? (kx + (int)P.nfx) : kx);\n"
    "    float d = ipx[tid.x];\n"
    "    ulong idx;\n"
    "    if (P.dim == 1u) {\n"
    "        idx = (ulong)tid.z * P.nfx + bx;\n"
    "    } else {\n"
    "        int ky = (int)tid.y - (int)(n1y >> 1);\n"
    "        uint by = (uint)(ky < 0 ? (ky + (int)P.nfy) : ky);\n"
    "        d *= ipy[tid.y];\n"
    "        idx = ((ulong)tid.z * P.nfy + by) * P.nfx + bx;\n"
    "    }\n"
    "    grid[idx] *= d;\n"
    "}\n"
    "struct T3PostP {\n"
    "    uint k; uint nfx; uint nfy; uint w;\n"
    "    uint deg; uint w_pad; uint es_off; uint lut_off;\n"
    "    uint batch; uint dim; uint sx_off; uint sy_off;\n"
    "    uint f_off; float sgn; uint pad0; uint pad1;\n"
    "};\n"
    "kernel void nufft_t3_interp_post_k(\n"
    "    device const float2 *grid [[buffer(0)]],\n"
    "    device const float *sxb [[buffer(1)]],\n"
    "    device const float *syb [[buffer(2)]],\n"
    "    device const float4 *meta [[buffer(3)]],\n"
    "    device const float *es_tab [[buffer(4)]],\n"
    "    device const float *cont_lut [[buffer(5)]],\n"
    "    device float *f_out [[buffer(6)]],\n"
    "    device atomic_uint *stat [[buffer(7)]],\n"
    "    constant T3PostP &P [[buffer(8)]],\n"
    "    uint2 tid [[thread_position_in_grid]]) {\n"
    "    if (tid.x >= P.k || tid.y >= P.batch) return;\n"
    "    const uint i = tid.x;\n"
    "    const uint b = tid.y;\n"
    "    const float4 mx = meta[0];\n"
    "    const float sxv = sxb[P.sx_off + i];\n"
    "    const float spx = (sxv - mx.y) * mx.z;\n"
    "    const int hw = (int)(P.w >> 1);\n"
    "    const uint mask_x = P.nfx - 1u;\n"
    "    int fix = 0; float ux = 0.0f;\n"
    "    wrap_to_grid_fu(spx, P.nfx, fix, ux);\n"
    "    uint ix0 = (uint)((fix - hw + 1) & (int)mask_x);\n"
    "    float wx[12], wy[12];\n"
    "    eval_es_w(es_tab, P.es_off, P.w, P.deg, P.w_pad, ux, wx);\n"
    "    float dec = eval_cont_inv_lut(cont_lut, P.lut_off, P.w, 0.5f * (float)P.w * fabs(spx));\n"
    "    float2 ph = sincos_prod(P.sgn * sxv, mx.x);\n"
    "    float2 acc = float2(0.0f);\n"
    "    if (P.dim == 1u) {\n"
    "        device const float2 *g = grid + (ulong)b * P.nfx;\n"
    "        for (uint rx = 0u; rx < P.w; rx++) {\n"
    "            acc = fma(float2(wx[rx]), g[(ix0 + rx) & mask_x], acc);\n"
    "        }\n"
    "    } else {\n"
    "        const float4 my = meta[1];\n"
    "        const float syv = syb[P.sy_off + i];\n"
    "        const float spy = (syv - my.y) * my.z;\n"
    "        const uint mask_y = P.nfy - 1u;\n"
    "        int fiy = 0; float uy = 0.0f;\n"
    "        wrap_to_grid_fu(spy, P.nfy, fiy, uy);\n"
    "        uint iy0 = (uint)((fiy - hw + 1) & (int)mask_y);\n"
    "        eval_es_w(es_tab, P.es_off, P.w, P.deg, P.w_pad, uy, wy);\n"
    "        dec *= eval_cont_inv_lut(cont_lut, P.lut_off, P.w, 0.5f * (float)P.w * fabs(spy));\n"
    "        ph = cmul(ph, sincos_prod(P.sgn * syv, my.x));\n"
    "        device const float2 *g = grid + (ulong)b * (ulong)P.nfx * P.nfy;\n"
    "        for (uint ry = 0u; ry < P.w; ry++) {\n"
    "            device const float2 *row = g + (ulong)((iy0 + ry) & mask_y) * P.nfx;\n"
    "            float2 rs = float2(0.0f);\n"
    "            for (uint rx = 0u; rx < P.w; rx++) {\n"
    "                rs = fma(float2(wx[rx]), row[(ix0 + rx) & mask_x], rs);\n"
    "            }\n"
    "            acc = fma(float2(wy[ry]), rs, acc);\n"
    "        }\n"
    "    }\n"
    "    float2 res = cmul(acc * dec, ph);\n"
    "    if (!isfinite(res.x) || !isfinite(res.y)) {\n"
    "        atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "    }\n"
    "    store_c32(f_out, P.f_off + b * P.k * 2u, i, res);\n"
    "}\n"
    "\n"
    "// --- Batched Chirp-Z / Bluestein Zoom FFT Kernels ---\n"
    "struct CztSmallP {\n"
    "    uint n_in; uint n_out; uint L; uint lg_L;\n"
    "    uint batch; uint tg_sz; uint tw_fwd; uint tw_inv;\n"
    "    uint x_off; uint y_off; float inv_L; uint pad;\n"
    "};\n"
    "// 1-Pass Fused TG-SRAM CZT for L <= 4096 (ZERO scratch!)\n"
    "kernel void nufft_czt_small_k(\n"
    "    device const float *x_in [[buffer(0)]],\n"
    "    device float *y_out [[buffer(1)]],\n"
    "    device const float2 *pre_c [[buffer(2)]],\n"
    "    device const float2 *post_c [[buffer(3)]],\n"
    "    device const float2 *H_fft [[buffer(4)]],\n"
    "    device const float2 *tw_all [[buffer(5)]],\n"
    "    device atomic_uint *stat [[buffer(6)]],\n"
    "    constant CztSmallP &P [[buffer(7)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (gid >= P.batch) return;\n"
    "    const uint L = P.L, lg_L = P.lg_L;\n"
    "    const uint x_base = P.x_off + gid * P.n_in * 2u;\n"
    "    for (uint i = tid; i < L; i += P.tg_sz) {\n"
    "        float2 v = float2(0.0f);\n"
    "        if (i < P.n_in) {\n"
    "            float2 xi = load_c32(x_in, x_base, i);\n"
    "            if (!isfinite(xi.x) || !isfinite(xi.y)) {\n"
    "                atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "            } else {\n"
    "                v = cmul(xi, pre_c[i]);\n"
    "            }\n"
    "        }\n"
    "        sm[swz16(i)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // ZERO-BITREV DIF -> mul H_br/L -> DIT inverse!\n"
    "    tg_fft_dif_fwd(sm, L, lg_L, tid, P.tg_sz, tw_all + P.tw_fwd);\n"
    "    for (uint i = tid; i < L; i += P.tg_sz) {\n"
    "        sm[swz16(i)] = cmul(sm[swz16(i)], H_fft[i]);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft_dit(sm, L, lg_L, 1u, tid, P.tg_sz, tw_all + P.tw_inv);\n"
    "    const uint y_base = P.y_off + gid * P.n_out * 2u;\n"
    "    for (uint k = tid; k < P.n_out; k += P.tg_sz) {\n"
    "        float2 r = cmul(sm[swz16(k)], post_c[k]);\n"
    "        if (!isfinite(r.x) || !isfinite(r.y)) {\n"
    "            atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "        }\n"
    "        store_c32(y_out, y_base, k, r);\n"
    "    }\n"
    "}\n"
    "struct CztColP {\n"
    "    uint n_lim; uint n1; uint n2; uint lg_n1;\n"
    "    uint batch; uint xt; uint tg_sz; uint tw_off;\n"
    "    uint io_off; float angle_step; uint L_mask; uint inv;\n"
    "};\n"
    "// Fused Coalesced Column-Tile Pre-Chirp + Fwd FFT(n1) + Bailey Twiddle (ZERO transpose!)\n"
    "kernel void nufft_czt_col_fwd_k(\n"
    "    device const float *x_in [[buffer(0)]],\n"
    "    device const float2 *pre_c [[buffer(1)]],\n"
    "    device float2 *dst [[buffer(2)]],\n"
    "    device const float2 *tw_all [[buffer(3)]],\n"
    "    device atomic_uint *stat [[buffer(4)]],\n"
    "    constant CztColP &P [[buffer(5)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint2 tgp [[threadgroup_position_in_grid]],\n"
    "    uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
    "    const uint b = tgp.y;\n"
    "    if (b >= P.batch) return;\n"
    "    const uint tid = tid2.x;\n"
    "    const uint n1 = P.n1, n2 = P.n2, xt = P.xt, lg = P.lg_n1;\n"
    "    const uint c0 = tgp.x * xt;\n"
    "    const uint tot = n1 * xt;\n"
    "    const uint s_str = n1 + 1u;\n"
    "    const uint x_base = P.io_off + b * P.n_lim * 2u;\n"
    "    for (uint q = tid; q < tot; q += P.tg_sz) {\n"
    "        uint lx = q & (xt - 1u);\n"
    "        uint r = q / xt;\n"
    "        uint c = c0 + lx;\n"
    "        uint idx = r * n2 + c;\n"
    "        float2 v = float2(0.0f);\n"
    "        if (idx < P.n_lim) {\n"
    "            float2 xi = load_c32(x_in, x_base, idx);\n"
    "            if (!isfinite(xi.x) || !isfinite(xi.y)) {\n"
    "                atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "            } else {\n"
    "                v = cmul(xi, pre_c[idx]);\n"
    "            }\n"
    "        }\n"
    "        sm[lx * s_str + bitrev_lg(r, lg)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    device const float2 *tw = tw_all + P.tw_off;\n"
    "    const uint mask = n1 - 1u;\n"
    "    uint m = 1u;\n"
    "    if ((lg & 1u) != 0u) {\n"
    "        uint n_bf = (n1 >> 1) * xt;\n"
    "        for (uint q = tid; q < n_bf; q += P.tg_sz) {\n"
    "            uint lx = q & (xt - 1u);\n"
    "            uint idx = (q / xt) << 1;\n"
    "            uint sb = lx * s_str;\n"
    "            float2 u = sm[sb + idx];\n"
    "            float2 v = sm[sb + idx + 1u];\n"
    "            sm[sb + idx]      = u + v;\n"
    "            sm[sb + idx + 1u] = u - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        m = 2u;\n"
    "    }\n"
    "    while (m < n1) {\n"
    "        uint step = m << 2;\n"
    "        uint s_tw = n1 / step;\n"
    "        uint n_bf = (n1 >> 2) * xt;\n"
    "        for (uint q = tid; q < n_bf; q += P.tg_sz) {\n"
    "            uint lx = q & (xt - 1u);\n"
    "            uint bf = q / xt;\n"
    "            uint blk = (bf / m) * step;\n"
    "            uint j = bf & (m - 1u);\n"
    "            uint sb = lx * s_str;\n"
    "            uint i0 = blk + j, i1 = i0 + m, i2 = i1 + m, i3 = i2 + m;\n"
    "            float2 v0 = sm[sb + i0];\n"
    "            float2 v2 = sm[sb + i1];\n"
    "            float2 v1 = sm[sb + i2];\n"
    "            float2 v3 = sm[sb + i3];\n"
    "            if (j > 0u) {\n"
    "                uint st = j * s_tw;\n"
    "                v1 = cmul(v1, tw[(1u * st) & mask]);\n"
    "                v2 = cmul(v2, tw[(2u * st) & mask]);\n"
    "                v3 = cmul(v3, tw[(3u * st) & mask]);\n"
    "            }\n"
    "            float2 a0 = v0 + v2, a1 = v0 - v2;\n"
    "            float2 a2 = v1 + v3, a3 = v1 - v3;\n"
    "            sm[sb + i0] = a0 + a2;\n"
    "            sm[sb + i2] = a0 - a2;\n"
    "            sm[sb + i1] = float2(a1.x + a3.y, a1.y - a3.x);\n"
    "            sm[sb + i3] = float2(a1.x - a3.y, a1.y + a3.x);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        m = step;\n"
    "    }\n"
    "    const ulong base = (ulong)b * (ulong)n1 * n2;\n"
    "    for (uint q = tid; q < tot; q += P.tg_sz) {\n"
    "        uint lx = q & (xt - 1u);\n"
    "        uint k1 = q / xt;\n"
    "        uint c = c0 + lx;\n"
    "        float2 v = sm[lx * s_str + k1];\n"
    "        uint tw_k = (k1 * c) & P.L_mask;\n"
    "        float cs; float sn = sincos(P.angle_step * (float)tw_k, cs);\n"
    "        dst[base + (ulong)k1 * n2 + c] = cmul(v, float2(cs, sn));\n"
    "    }\n"
    "}\n"
    "struct CztMidP {\n"
    "    uint n1; uint n2; uint lg_n2; uint batch;\n"
    "    uint tg_sz; uint tw_fwd; uint tw_inv; float inv_L;\n"
    "};\n"
    "// Fused ZERO-BITREV Middle Kernel: DIF Fwd FFT(n2) + Mul H_br/L + DIT Inv FFT(n2)!\n"
    "kernel void nufft_czt_mid_k(\n"
    "    device float2 *buf [[buffer(0)]],\n"
    "    device const float2 *H_bailey [[buffer(1)]],\n"
    "    device const float2 *tw_all [[buffer(2)]],\n"
    "    constant CztMidP &P [[buffer(3)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    const uint total_rows = P.batch * P.n1;\n"
    "    if (gid >= total_rows) return;\n"
    "    const uint r = gid % P.n1;\n"
    "    const uint N = P.n2, lg_n = P.lg_n2;\n"
    "    device float2 *row = buf + (ulong)gid * N;\n"
    "    device const float2 *hrow = H_bailey + (ulong)r * N;\n"
    "    for (uint i = tid; i < N; i += P.tg_sz) {\n"
    "        sm[swz16(i)] = row[i];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft_dif_fwd(sm, N, lg_n, tid, P.tg_sz, tw_all + P.tw_fwd);\n"
    "    for (uint i = tid; i < N; i += P.tg_sz) {\n"
    "        sm[swz16(i)] = cmul(sm[swz16(i)], hrow[i]);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft_dit(sm, N, lg_n, 1u, tid, P.tg_sz, tw_all + P.tw_inv);\n"
    "    for (uint i = tid; i < N; i += P.tg_sz) {\n"
    "        row[i] = sm[swz16(i)];\n"
    "    }\n"
    "}\n"
    "// Fused Coalesced Column-Tile Inv Bailey Twiddle + Inv FFT(n1) + Post-Chirp Store!\n"
    "kernel void nufft_czt_col_inv_k(\n"
    "    device const float2 *src [[buffer(0)]],\n"
    "    device const float2 *post_c [[buffer(1)]],\n"
    "    device float *y_out [[buffer(2)]],\n"
    "    device const float2 *tw_all [[buffer(3)]],\n"
    "    device atomic_uint *stat [[buffer(4)]],\n"
    "    constant CztColP &P [[buffer(5)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint2 tgp [[threadgroup_position_in_grid]],\n"
    "    uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
    "    const uint b = tgp.y;\n"
    "    if (b >= P.batch) return;\n"
    "    const uint tid = tid2.x;\n"
    "    const uint n1 = P.n1, n2 = P.n2, xt = P.xt, lg = P.lg_n1;\n"
    "    const uint c0 = tgp.x * xt;\n"
    "    const uint tot = n1 * xt;\n"
    "    const uint s_str = n1 + 1u;\n"
    "    const ulong base = (ulong)b * (ulong)n1 * n2;\n"
    "    for (uint q = tid; q < tot; q += P.tg_sz) {\n"
    "        uint lx = q & (xt - 1u);\n"
    "        uint k1 = q / xt;\n"
    "        uint c = c0 + lx;\n"
    "        float2 v = src[base + (ulong)k1 * n2 + c];\n"
    "        uint tw_k = (k1 * c) & P.L_mask;\n"
    "        float cs; float sn = sincos(P.angle_step * (float)tw_k, cs);\n"
    "        sm[lx * s_str + bitrev_lg(k1, lg)] = cmul(v, float2(cs, sn));\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    device const float2 *tw = tw_all + P.tw_off;\n"
    "    const uint mask = n1 - 1u;\n"
    "    uint m = 1u;\n"
    "    if ((lg & 1u) != 0u) {\n"
    "        uint n_bf = (n1 >> 1) * xt;\n"
    "        for (uint q = tid; q < n_bf; q += P.tg_sz) {\n"
    "            uint lx = q & (xt - 1u);\n"
    "            uint idx = (q / xt) << 1;\n"
    "            uint sb = lx * s_str;\n"
    "            float2 u = sm[sb + idx];\n"
    "            float2 v = sm[sb + idx + 1u];\n"
    "            sm[sb + idx]      = u + v;\n"
    "            sm[sb + idx + 1u] = u - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        m = 2u;\n"
    "    }\n"
    "    while (m < n1) {\n"
    "        uint step = m << 2;\n"
    "        uint s_tw = n1 / step;\n"
    "        uint n_bf = (n1 >> 2) * xt;\n"
    "        for (uint q = tid; q < n_bf; q += P.tg_sz) {\n"
    "            uint lx = q & (xt - 1u);\n"
    "            uint bf = q / xt;\n"
    "            uint blk = (bf / m) * step;\n"
    "            uint j = bf & (m - 1u);\n"
    "            uint sb = lx * s_str;\n"
    "            uint i0 = blk + j, i1 = i0 + m, i2 = i1 + m, i3 = i2 + m;\n"
    "            float2 v0 = sm[sb + i0];\n"
    "            float2 v2 = sm[sb + i1];\n"
    "            float2 v1 = sm[sb + i2];\n"
    "            float2 v3 = sm[sb + i3];\n"
    "            if (j > 0u) {\n"
    "                uint st = j * s_tw;\n"
    "                v1 = cmul(v1, tw[(1u * st) & mask]);\n"
    "                v2 = cmul(v2, tw[(2u * st) & mask]);\n"
    "                v3 = cmul(v3, tw[(3u * st) & mask]);\n"
    "            }\n"
    "            float2 a0 = v0 + v2, a1 = v0 - v2;\n"
    "            float2 a2 = v1 + v3, a3 = v1 - v3;\n"
    "            sm[sb + i0] = a0 + a2;\n"
    "            sm[sb + i2] = a0 - a2;\n"
    "            sm[sb + i1] = float2(a1.x - a3.y, a1.y + a3.x);\n"
    "            sm[sb + i3] = float2(a1.x + a3.y, a1.y - a3.x);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        m = step;\n"
    "    }\n"
    "    const uint y_base = P.io_off + b * P.n_lim * 2u;\n"
    "    for (uint q = tid; q < tot; q += P.tg_sz) {\n"
    "        uint lx = q & (xt - 1u);\n"
    "        uint r = q / xt;\n"
    "        uint c = c0 + lx;\n"
    "        uint idx = r * n2 + c;\n"
    "        if (idx < P.n_lim) {\n"
    "            float2 v = cmul(sm[lx * s_str + r], post_c[idx]);\n"
    "            if (!isfinite(v.x) || !isfinite(v.y)) {\n"
    "                atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "            }\n"
    "            store_c32(y_out, y_base, idx, v);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// --- Pipe-Menon & Pruned + Fused Toeplitz CG-NUFFT 2D Recon Kernels ---\n"
    "struct PmGatherP {\n"
    "    uint m; uint nfx; uint nfy; uint w;\n"
    "    uint deg; uint w_pad; uint es_off; uint x_off;\n"
    "    uint y_off; uint pad0; uint pad1; uint pad2;\n"
    "};\n"
    "kernel void nufft_pm_gather_upd_k(\n"
    "    device const float *grid [[buffer(0)]],\n"
    "    device const float *xb [[buffer(1)]],\n"
    "    device const float *yb [[buffer(2)]],\n"
    "    device float *w_buf [[buffer(3)]],\n"
    "    device const float *es_tab [[buffer(4)]],\n"
    "    device atomic_uint *stat [[buffer(5)]],\n"
    "    constant PmGatherP &P [[buffer(6)]],\n"
    "    uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid >= P.m) return;\n"
    "    int fx = 0, fy = 0; float ux = 0.0f, uy = 0.0f;\n"
    "    wrap_to_grid_fu(xb[P.x_off + tid], P.nfx, fx, ux);\n"
    "    wrap_to_grid_fu(yb[P.y_off + tid], P.nfy, fy, uy);\n"
    "    const int hw = (int)(P.w >> 1);\n"
    "    const uint mx = P.nfx - 1u, my = P.nfy - 1u;\n"
    "    uint i0x = (uint)((fx - hw + 1) & (int)mx);\n"
    "    uint i0y = (uint)((fy - hw + 1) & (int)my);\n"
    "    float wx[12], wy[12];\n"
    "    eval_es_w(es_tab, P.es_off, P.w, P.deg, P.w_pad, ux, wx);\n"
    "    eval_es_w(es_tab, P.es_off, P.w, P.deg, P.w_pad, uy, wy);\n"
    "    float d = 0.0f;\n"
    "    for (uint ry = 0u; ry < P.w; ry++) {\n"
    "        device const float *row = grid + (ulong)((i0y + ry) & my) * P.nfx;\n"
    "        float rs = 0.0f;\n"
    "        for (uint rx = 0u; rx < P.w; rx++) rs = fma(wx[rx], row[(i0x + rx) & mx], rs);\n"
    "        d = fma(wy[ry], rs, d);\n"
    "    }\n"
    "    if (!isfinite(d) || d <= 1e-30f) {\n"
    "        atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "        w_buf[tid] = 0.0f;\n"
    "    } else {\n"
    "        w_buf[tid] = w_buf[tid] / d;\n"
    "    }\n"
    "}\n"
    "struct WValP {\n"
    "    uint m; uint in_off; uint out_off; uint copy_out;\n"
    "    uint init_ones; uint pad0; uint pad1; uint pad2;\n"
    "};\n"
    "kernel void nufft_w_prep_k(\n"
    "    device const float *w_in [[buffer(0)]],\n"
    "    device float *w_buf [[buffer(1)]],\n"
    "    device float *w_out [[buffer(2)]],\n"
    "    device atomic_uint *stat [[buffer(3)]],\n"
    "    constant WValP &P [[buffer(4)]],\n"
    "    uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid >= P.m) return;\n"
    "    float v = 1.0f;\n"
    "    if (P.init_ones == 0u) {\n"
    "        v = w_in[P.in_off + tid];\n"
    "        if (!isfinite(v)) {\n"
    "            atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "            v = 0.0f;\n"
    "        } else if (v < 0.0f) {\n"
    "            atomic_fetch_or_explicit(stat, 2u, memory_order_relaxed);\n"
    "            v = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    w_buf[tid] = v;\n"
    "    if (P.copy_out != 0u) w_out[P.out_off + tid] = v;\n"
    "}\n"
    "struct ScaleCP { uint m; uint y_off; uint batch; uint copy_w_only; };\n"
    "kernel void nufft_w_mul_c_k(\n"
    "    device const float *y_meas [[buffer(0)]],\n"
    "    device const float *w_buf [[buffer(1)]],\n"
    "    device float *wy_out [[buffer(2)]],\n"
    "    device atomic_uint *stat [[buffer(3)]],\n"
    "    constant ScaleCP &P [[buffer(4)]],\n"
    "    uint2 tid [[thread_position_in_grid]]) {\n"
    "    if (tid.x >= P.m || tid.y >= P.batch) return;\n"
    "    const uint j = tid.x, b = tid.y;\n"
    "    if (P.copy_w_only != 0u) {\n"
    "        wy_out[j * 2u] = w_buf[j];\n"
    "        wy_out[j * 2u + 1u] = 0.0f;\n"
    "        return;\n"
    "    }\n"
    "    float2 yv = load_c32(y_meas, P.y_off + b * P.m * 2u, j);\n"
    "    if (!isfinite(yv.x) || !isfinite(yv.y)) {\n"
    "        atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "        yv = float2(0.0f);\n"
    "    }\n"
    "    float wj = w_buf[j];\n"
    "    store_c32(wy_out, b * P.m * 2u, j, yv * wj);\n"
    "}\n"
    "struct PsfEmbedP { uint nx; uint ny; uint px; uint py; };\n"
    "kernel void nufft_psf_embed_k(\n"
    "    device const float *psf [[buffer(0)]],\n"
    "    device float2 *circ [[buffer(1)]],\n"
    "    constant PsfEmbedP &P [[buffer(2)]],\n"
    "    uint2 tid [[thread_position_in_grid]]) {\n"
    "    if (tid.x >= P.px || tid.y >= P.py) return;\n"
    "    int dx = (tid.x < P.nx) ? (int)tid.x : ((int)tid.x - (int)P.px);\n"
    "    int dy = (tid.y < P.ny) ? (int)tid.y : ((int)tid.y - (int)P.py);\n"
    "    float2 v = float2(0.0f);\n"
    "    if (dx > -(int)P.nx && dx < (int)P.nx && dy > -(int)P.ny && dy < (int)P.ny) {\n"
    "        uint sx = (uint)(dx + (int)P.nx);\n"
    "        uint sy = (uint)(dy + (int)P.ny);\n"
    "        uint t_nx = P.nx * 2u;\n"
    "        uint idx = sy * t_nx + sx;\n"
    "        v = float2(psf[idx * 2u], psf[idx * 2u + 1u]);\n"
    "    }\n"
    "    circ[(ulong)tid.y * P.px + tid.x] = v;\n"
    "}\n"
    "struct PsfExtractP { uint px; uint py; float inv_p; uint pad; };\n"
    "// Extracts Re(Z) / (px*py) directly from transposed FFT output [px, py]\n"
    "kernel void nufft_psf_extract_t_k(\n"
    "    device const float2 *z_t [[buffer(0)]],\n"
    "    device float *hat_T_T [[buffer(1)]],\n"
    "    constant PsfExtractP &P [[buffer(2)]],\n"
    "    uint tid [[thread_position_in_grid]]) {\n"
    "    uint n = P.px * P.py;\n"
    "    if (tid >= n) return;\n"
    "    hat_T_T[tid] = z_t[tid].x * P.inv_p;\n"
    "}\n"
    "\n"
    "// Pruned + Fused Toeplitz CG Kernels\n"
    "// CG control block (16 floats): [0]=sc, [1]=rho0, [2]=rho, [3]=gamma,\n"
    "// [4]=alpha, [5]=beta, [6]=done_f, [7]=iters_f, [8]=rel_res.\n"
    "struct CgInitP {\n"
    "    uint n_img; uint nx; uint ny; uint px; uint py;\n"
    "    uint b_idx; uint n_tgs_img; float cg_tol; uint fixed_iters;\n"
    "    uint pad0; uint pad1; uint pad2;\n"
    "};\n"
    "kernel void nufft_cg_max_p1_k(\n"
    "    device const float *b_rhs [[buffer(0)]],\n"
    "    device float *partials [[buffer(1)]],\n"
    "    device atomic_uint *stat [[buffer(2)]],\n"
    "    constant CgInitP &P [[buffer(3)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float sm[256];\n"
    "    const uint nf = P.n_img * 2u;\n"
    "    const ulong base = (ulong)P.b_idx * nf;\n"
    "    float mx = 0.0f;\n"
    "    uint stride = P.n_tgs_img * 256u;\n"
    "    for (uint i = gid * 256u + tid; i < nf; i += stride) {\n"
    "        float v = b_rhs[base + i];\n"
    "        if (!isfinite(v)) atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "        float a = fabs(v);\n"
    "        if (a > mx) mx = a;\n"
    "    }\n"
    "    sm[tid] = mx;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
    "        if (tid < s) sm[tid] = sm[tid] > sm[tid + s] ? sm[tid] : sm[tid + s];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) partials[gid] = sm[0];\n"
    "}\n"
    "kernel void nufft_cg_init_norm_k(\n"
    "    device const float *b_rhs [[buffer(0)]],\n"
    "    device const float *max_parts [[buffer(1)]],\n"
    "    device float *x_cg [[buffer(2)]],\n"
    "    device float *r_cg [[buffer(3)]],\n"
    "    device float *p_cg [[buffer(4)]],\n"
    "    device float *rho_parts [[buffer(5)]],\n"
    "    device float *ctl [[buffer(6)]],\n"
    "    device const uint *stat [[buffer(7)]],\n"
    "    constant CgInitP &P [[buffer(8)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float sm[256];\n"
    "    float sc = 0.0f;\n"
    "    for (uint k = 0u; k < P.n_tgs_img; k++) {\n"
    "        float v = max_parts[k];\n"
    "        if (v > sc) sc = v;\n"
    "    }\n"
    "    // Ping-ponged CG control block (16 floats, ZERO cross-TG read/write overlap!):\n"
    "    // [0]=sc, [1]=rho0, [2..3]=rho[par], [4]=unused, [5]=unused,\n"
    "    // [6..7]=done[par], [8]=rel_res, [9]=step_abort, [10]=iters_f.\n"
    "    if (gid == 0u && tid == 0u) {\n"
    "        ctl[0] = sc; ctl[1] = 0.0f; ctl[2] = 0.0f; ctl[3] = 0.0f;\n"
    "        ctl[4] = 0.0f; ctl[5] = 0.0f;\n"
    "        float d0 = (sc == 0.0f || stat[0] != 0u) ? 1.0f : 0.0f;\n"
    "        ctl[6] = d0; ctl[7] = d0; ctl[8] = 0.0f; ctl[9] = 0.0f; ctl[10] = 0.0f;\n"
    "    }\n"
    "    const uint nf = P.n_img * 2u;\n"
    "    const ulong base = (ulong)P.b_idx * nf;\n"
    "    float s2 = 0.0f;\n"
    "    uint stride = P.n_tgs_img * 256u;\n"
    "    for (uint i = gid * 256u + tid; i < nf; i += stride) {\n"
    "        float v = (sc > 0.0f && stat[0] == 0u) ? (b_rhs[base + i] / sc) : 0.0f;\n"
    "        x_cg[i] = 0.0f;\n"
    "        r_cg[i] = v;\n"
    "        p_cg[i] = v;\n"
    "        s2 = fma(v, v, s2);\n"
    "    }\n"
    "    sm[tid] = s2;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
    "        if (tid < s) sm[tid] += sm[tid + s];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) rho_parts[gid] = sm[0];\n"
    "}\n"
    "struct CgArgsP {\n"
    "    uint n_tgs_img; uint ny; uint px; uint n_tr1_x;\n"
    "    uint n_tr1_y; float cg_tol; uint fixed_iters; uint pad;\n"
    "};\n"
    "// Indirect dispatch buffer layout (5 slots x 3 uints = 15 uints):\n"
    "//   [0..2]  fwd_x:  (ny, 1, 1)\n"
    "//   [3..5]  tr1:    (n_tr1_x, n_tr1_y, 1)\n"
    "//   [6..8]  fused_y:(px, 1, 1)\n"
    "//   [9..11] tr2:    (n_tr1_y, n_tr1_x, 1)\n"
    "//   [12..14]img_tg: (n_tgs_img, 1, 1)\n"
    "inline void set_cg_ind_args(device uint *ind, uint active, constant CgArgsP &P) {\n"
    "    if (active != 0u) {\n"
    "        ind[0]  = P.ny;       ind[1]  = 1u;        ind[2]  = 1u;\n"
    "        ind[3]  = P.n_tr1_x;  ind[4]  = P.n_tr1_y; ind[5]  = 1u;\n"
    "        ind[6]  = P.px;       ind[7]  = 1u;        ind[8]  = 1u;\n"
    "        ind[9]  = P.n_tr1_y;  ind[10] = P.n_tr1_x; ind[11] = 1u;\n"
    "        ind[12] = P.n_tgs_img;ind[13] = 1u;        ind[14] = 1u;\n"
    "    } else {\n"
    "        for (uint i = 0u; i < 15u; i++) ind[i] = 0u;\n"
    "    }\n"
    "}\n"
    "kernel void nufft_cg_init_done_k(\n"
    "    device const float *rho_parts [[buffer(0)]],\n"
    "    device float *ctl [[buffer(1)]],\n"
    "    device uint *ind [[buffer(2)]],\n"
    "    device const uint *stat [[buffer(3)]],\n"
    "    constant CgArgsP &P [[buffer(4)]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (tid != 0u) return;\n"
    "    float rho = 0.0f;\n"
    "    for (uint k = 0u; k < P.n_tgs_img; k++) rho += rho_parts[k];\n"
    "    ctl[1] = rho; ctl[2] = rho; ctl[3] = rho;\n"
    "    uint active = (ctl[6] == 0.0f && stat[0] == 0u && rho > 0.0f && isfinite(rho)) ? 1u : 0u;\n"
    "    if (active == 0u) { ctl[6] = 1.0f; ctl[7] = 1.0f; }\n"
    "    else { ctl[8] = 1.0f; }\n"
    "    set_cg_ind_args(ind, active, P);\n"
    "}\n"
    "struct ToepFftP {\n"
    "    uint nx; uint ny; uint px; uint py;\n"
    "    uint lg_px; uint lg_py; uint tg_sz; uint tw_fwd;\n"
    "    uint tw_inv; float lambda; uint pad0; uint pad1;\n"
    "};\n"
    "// Pruned Pass 1: Load p[iy, 0..nx-1], zero-pad X to px, Fwd FFT(px) -> tmp[iy, px]\n"
    "kernel void nufft_toep_fwd_x_k(\n"
    "    device const float *p_cg [[buffer(0)]],\n"
    "    device float2 *tmp [[buffer(1)]],\n"
    "    device const float2 *tw_all [[buffer(2)]],\n"
    "    constant ToepFftP &P [[buffer(3)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (gid >= P.ny) return;\n"
    "    const uint px = P.px, lg = P.lg_px;\n"
    "    device const float *prow = p_cg + (ulong)gid * P.nx * 2ul;\n"
    "    for (uint i = tid; i < px; i += P.tg_sz) {\n"
    "        float2 v = (i < P.nx) ? float2(prow[i * 2u], prow[i * 2u + 1u]) : float2(0.0f);\n"
    "        sm[swz16(bitrev_lg(i, lg))] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft_dit(sm, px, lg, 0u, tid, P.tg_sz, tw_all + P.tw_fwd);\n"
    "    device float2 *dst = tmp + (ulong)gid * px;\n"
    "    for (uint i = tid; i < px; i += P.tg_sz) dst[i] = sm[swz16(i)];\n"
    "}\n"
    "// Pruned + Fused Pass 3: Load tmpT[col, 0..ny-1], zero-pad to py, Fwd FFT(py),\n"
    "// mul hat_T_T[col, 0..py-1], Inv FFT(py), store ONLY [0..ny-1] back!\n"
    "kernel void nufft_toep_fused_y_k(\n"
    "    device float2 *tmpT [[buffer(0)]],\n"
    "    device const float *hat_T_T [[buffer(1)]],\n"
    "    device const float2 *tw_all [[buffer(2)]],\n"
    "    constant ToepFftP &P [[buffer(3)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (gid >= P.px) return;\n"
    "    const uint py = P.py, lg = P.lg_py;\n"
    "    device float2 *col = tmpT + (ulong)gid * P.ny;\n"
    "    device const float *hcol = hat_T_T + (ulong)gid * py;\n"
    "    for (uint i = tid; i < py; i += P.tg_sz) {\n"
    "        float2 v = (i < P.ny) ? col[i] : float2(0.0f);\n"
    "        sm[swz16(i)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft_dif_fwd(sm, py, lg, tid, P.tg_sz, tw_all + P.tw_fwd);\n"
    "    for (uint i = tid; i < py; i += P.tg_sz) {\n"
    "        sm[swz16(i)] *= hcol[bitrev_lg(i, lg)];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft_dit(sm, py, lg, 1u, tid, P.tg_sz, tw_all + P.tw_inv);\n"
    "    for (uint i = tid; i < P.ny; i += P.tg_sz) col[i] = sm[swz16(i)];\n"
    "}\n"
    "// Pruned Pass 5: Inv FFT(px) on tmp[iy, px], crop nx, q = Z + lambda*p, partial <p, q>\n"
    "kernel void nufft_toep_inv_x_dot_k(\n"
    "    device const float2 *tmp [[buffer(0)]],\n"
    "    device const float *p_cg [[buffer(1)]],\n"
    "    device float *q_cg [[buffer(2)]],\n"
    "    device float *gamma_rows [[buffer(3)]],\n"
    "    device const float2 *tw_all [[buffer(4)]],\n"
    "    constant ToepFftP &P [[buffer(5)]],\n"
    "    threadgroup float2 *sm [[threadgroup(0)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float sdot[256];\n"
    "    if (gid >= P.ny) return;\n"
    "    const uint px = P.px, lg = P.lg_px;\n"
    "    device const float2 *src = tmp + (ulong)gid * px;\n"
    "    for (uint i = tid; i < px; i += P.tg_sz) {\n"
    "        sm[swz16(bitrev_lg(i, lg))] = src[i];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft_dit(sm, px, lg, 1u, tid, P.tg_sz, tw_all + P.tw_inv);\n"
    "    device const float *prow = p_cg + (ulong)gid * P.nx * 2ul;\n"
    "    device float *qrow = q_cg + (ulong)gid * P.nx * 2ul;\n"
    "    float acc = 0.0f;\n"
    "    for (uint i = tid; i < P.nx; i += P.tg_sz) {\n"
    "        float2 z = sm[swz16(i)];\n"
    "        float pr = prow[i * 2u], pi = prow[i * 2u + 1u];\n"
    "        float qr = fma(P.lambda, pr, z.x);\n"
    "        float qi = fma(P.lambda, pi, z.y);\n"
    "        qrow[i * 2u] = qr;\n"
    "        qrow[i * 2u + 1u] = qi;\n"
    "        acc = fma(pr, qr, fma(pi, qi, acc));\n"
    "    }\n"
    "    sdot[tid] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = P.tg_sz >> 1; s > 0u; s >>= 1) {\n"
    "        if (tid < s) sdot[tid] += sdot[tid + s];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) gamma_rows[gid] = sdot[0];\n"
    "}\n"
    "struct CgStepP {\n"
    "    uint n_img; uint ny; uint n_tgs_img; uint iter;\n"
    "    float cg_tol; uint fixed_iters; uint px; uint n_tr1_x;\n"
    "    uint n_tr1_y; uint pad0; uint pad1; uint pad2;\n"
    "};\n"
    "kernel void nufft_cg_axpy_dot_k(\n"
    "    device const float *gamma_rows [[buffer(0)]],\n"
    "    device float *x_cg [[buffer(1)]],\n"
    "    device float *r_cg [[buffer(2)]],\n"
    "    device const float *p_cg [[buffer(3)]],\n"
    "    device const float *q_cg [[buffer(4)]],\n"
    "    device float *rho_parts [[buffer(5)]],\n"
    "    device float *ctl [[buffer(6)]],\n"
    "    device atomic_uint *stat [[buffer(7)]],\n"
    "    constant CgStepP &P [[buffer(8)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float sm[256];\n"
    "    const uint par = P.iter & 1u;\n"
    "    float gamma = 0.0f;\n"
    "    for (uint y = 0u; y < P.ny; y++) gamma += gamma_rows[y];\n"
    "    float rho = ctl[2u + par];\n"
    "    float alpha = 0.0f;\n"
    "    uint valid = 0u;\n"
    "    uint abort_step = (ctl[6u + par] != 0.0f) ? 1u : 0u;\n"
    "    if (abort_step == 0u) {\n"
    "        if (!isfinite(gamma)) {\n"
    "            if (gid == 0u && tid == 0u) atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "            abort_step = 1u;\n"
    "        } else if (gamma > 0.0f) {\n"
    "            alpha = rho / gamma;\n"
    "            if (!isfinite(alpha)) {\n"
    "                if (gid == 0u && tid == 0u) atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "                abort_step = 1u;\n"
    "            } else {\n"
    "                valid = 1u;\n"
    "            }\n"
    "        } else {\n"
    "            abort_step = 1u;\n"
    "        }\n"
    "    }\n"
    "    if (gid == 0u && tid == 0u) {\n"
    "        ctl[9] = abort_step ? 1.0f : 0.0f;\n"
    "        if (valid != 0u) ctl[10] = (float)(P.iter + 1u);\n"
    "    }\n"
    "    const uint nf = P.n_img * 2u;\n"
    "    float s2 = 0.0f;\n"
    "    uint stride = P.n_tgs_img * 256u;\n"
    "    if (valid != 0u) {\n"
    "        for (uint i = gid * 256u + tid; i < nf; i += stride) {\n"
    "            x_cg[i] = fma(alpha, p_cg[i], x_cg[i]);\n"
    "            float rn = fma(-alpha, q_cg[i], r_cg[i]);\n"
    "            r_cg[i] = rn;\n"
    "            s2 = fma(rn, rn, s2);\n"
    "        }\n"
    "    }\n"
    "    sm[tid] = s2;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
    "        if (tid < s) sm[tid] += sm[tid + s];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) rho_parts[gid] = sm[0];\n"
    "}\n"
    "kernel void nufft_cg_p_upd_k(\n"
    "    device const float *rho_parts [[buffer(0)]],\n"
    "    device const float *r_cg [[buffer(1)]],\n"
    "    device float *p_cg [[buffer(2)]],\n"
    "    device float *ctl [[buffer(3)]],\n"
    "    device uint *ind [[buffer(4)]],\n"
    "    device atomic_uint *stat [[buffer(5)]],\n"
    "    constant CgStepP &P [[buffer(6)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    const uint par = P.iter & 1u;\n"
    "    const uint nxt = par ^ 1u;\n"
    "    float rho_new = 0.0f;\n"
    "    for (uint k = 0u; k < P.n_tgs_img; k++) rho_new += rho_parts[k];\n"
    "    float rho_old = ctl[2u + par];\n"
    "    float rho0 = ctl[1];\n"
    "    uint aborted = (ctl[6u + par] != 0.0f || ctl[9] != 0.0f) ? 1u : 0u;\n"
    "    uint done = aborted;\n"
    "    if (!done && !isfinite(rho_new)) {\n"
    "        if (gid == 0u && tid == 0u) atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "        done = 1u;\n"
    "    }\n"
    "    float beta = 0.0f;\n"
    "    if (!done) {\n"
    "        if (P.fixed_iters == 0u && P.cg_tol > 0.0f && rho_new <= P.cg_tol * P.cg_tol * rho0) {\n"
    "            done = 1u;\n"
    "        } else if (rho_old > 0.0f) {\n"
    "            beta = rho_new / rho_old;\n"
    "            if (!isfinite(beta)) {\n"
    "                if (gid == 0u && tid == 0u) atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "                done = 1u;\n"
    "            }\n"
    "        } else {\n"
    "            done = 1u;\n"
    "        }\n"
    "    }\n"
    "    if (!done) {\n"
    "        const uint nf = P.n_img * 2u;\n"
    "        uint stride = P.n_tgs_img * 256u;\n"
    "        for (uint i = gid * 256u + tid; i < nf; i += stride) {\n"
    "            p_cg[i] = fma(beta, p_cg[i], r_cg[i]);\n"
    "        }\n"
    "    }\n"
    "    if (gid == 0u && tid == 0u) {\n"
    "        ctl[2u + nxt] = aborted ? rho_old : rho_new;\n"
    "        ctl[6u + nxt] = done ? 1.0f : 0.0f;\n"
    "        if (!aborted) {\n"
    "            ctl[8] = (rho0 > 0.0f && isfinite(rho_new)) ? sqrt(rho_new / rho0) : 0.0f;\n"
    "        }\n"
    "        if (done != 0u) {\n"
    "            for (uint i = 0u; i < 15u; i++) ind[i] = 0u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "struct ReconFinP {\n"
    "    uint nx; uint ny; uint b_idx; uint x_off;\n"
    "    uint fft_order; uint pad0; uint pad1; uint pad2;\n"
    "};\n"
    "kernel void nufft_recon_fin_k(\n"
    "    device const float *x_cg [[buffer(0)]],\n"
    "    device const float *ctl [[buffer(1)]],\n"
    "    device float *x_out [[buffer(2)]],\n"
    "    device uint *meta_acc [[buffer(3)]],\n"
    "    device atomic_uint *stat [[buffer(4)]],\n"
    "    constant ReconFinP &P [[buffer(5)]],\n"
    "    uint2 tid [[thread_position_in_grid]]) {\n"
    "    if (tid.x >= P.nx || tid.y >= P.ny) return;\n"
    "    const float sc = ctl[0];\n"
    "    uint sx = tid.x, sy = tid.y;\n"
    "    if (P.fft_order != 0u) {\n"
    "        uint pos_x = (P.nx + 1u) >> 1, pos_y = (P.ny + 1u) >> 1;\n"
    "        int kx = (tid.x < pos_x) ? (int)tid.x : ((int)tid.x - (int)P.nx);\n"
    "        int ky = (tid.y < pos_y) ? (int)tid.y : ((int)tid.y - (int)P.ny);\n"
    "        sx = (uint)(kx + (int)(P.nx >> 1));\n"
    "        sy = (uint)(ky + (int)(P.ny >> 1));\n"
    "    }\n"
    "    uint si = sy * P.nx + sx;\n"
    "    float2 v = float2(x_cg[si * 2u], x_cg[si * 2u + 1u]) * sc;\n"
    "    if (!isfinite(v.x) || !isfinite(v.y)) {\n"
    "        atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "    }\n"
    "    ulong oi = (ulong)P.b_idx * (ulong)P.nx * P.ny + (ulong)tid.y * P.nx + tid.x;\n"
    "    store_c32(x_out, P.x_off, (uint)oi, v);\n"
    "    if (tid.x == 0u && tid.y == 0u) {\n"
    "        uint iu = (uint)ctl[10];\n"
    "        if (iu > meta_acc[0]) meta_acc[0] = iu;\n"
    "        float rr = ctl[8];\n"
    "        float prev = as_type<float>(meta_acc[1]);\n"
    "        if (rr > prev) meta_acc[1] = as_type<uint>(rr);\n"
    "    }\n"
    "}\n"
    "\n"
    "// --- Utility & Summary Kernels (status strictly checked/written first!) ---\n"
    "struct ZeroP { uint count; uint off_w; };\n"
    "kernel void nufft_zero_u32_k(\n"
    "    device uint *dst [[buffer(0)]],\n"
    "    constant ZeroP &P [[buffer(1)]],\n"
    "    uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid < P.count) dst[P.off_w + tid] = 0u;\n"
    "}\n"
    "struct PeakP { uint n_cpx; uint off_f; uint n_tgs; uint pad; };\n"
    "// Overflow-free componentwise peak |v| = sc * sqrt((re/sc)^2 + (im/sc)^2)\n"
    "kernel void nufft_peak_p1_k(\n"
    "    device const float *buf [[buffer(0)]],\n"
    "    device float *parts [[buffer(1)]],\n"
    "    device atomic_uint *stat [[buffer(2)]],\n"
    "    constant PeakP &P [[buffer(3)]],\n"
    "    uint gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float sm[256];\n"
    "    float pk = 0.0f;\n"
    "    uint stride = P.n_tgs * 256u;\n"
    "    for (uint i = gid * 256u + tid; i < P.n_cpx; i += stride) {\n"
    "        float2 v = load_c32(buf, P.off_f, i);\n"
    "        if (!isfinite(v.x) || !isfinite(v.y)) {\n"
    "            atomic_fetch_or_explicit(stat, 1u, memory_order_relaxed);\n"
    "            continue;\n"
    "        }\n"
    "        float ax = fabs(v.x), ay = fabs(v.y);\n"
    "        float m = ax > ay ? ax : ay;\n"
    "        if (m > 0.0f) {\n"
    "            float rx = ax / m, ry = ay / m;\n"
    "            float mag = m * sqrt(fma(rx, rx, ry * ry));\n"
    "            if (mag > pk) pk = mag;\n"
    "        }\n"
    "    }\n"
    "    sm[tid] = pk;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
    "        if (tid < s) sm[tid] = sm[tid] > sm[tid + s] ? sm[tid] : sm[tid + s];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) parts[gid] = sm[0];\n"
    "}\n"
    "struct SumP {\n"
    "    uint items; uint g0; uint g1; uint g2;\n"
    "    uint sum_off_w; uint is_recon; uint n_pk_tgs; uint pad;\n"
    "};\n"
    "kernel void nufft_write_summary_k(\n"
    "    device const uint *stat_b [[buffer(0)]],\n"
    "    device const uint *meta_acc [[buffer(1)]],\n"
    "    device const float *pk_parts [[buffer(2)]],\n"
    "    device uint *sum_b [[buffer(3)]],\n"
    "    constant SumP &P [[buffer(4)]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (tid != 0u) return;\n"
    "    uint fl = stat_b[0];\n"
    "    uint st = ((fl & 1u) != 0u) ? 1u : (((fl & 2u) != 0u) ? 2u : 0u);\n"
    "    sum_b[P.sum_off_w + 0u] = P.items;\n"
    "    sum_b[P.sum_off_w + 1u] = P.g0;\n"
    "    sum_b[P.sum_off_w + 2u] = st;\n"
    "    if (st != 0u) {\n"
    "        sum_b[P.sum_off_w + 3u] = 0u;\n"
    "        sum_b[P.sum_off_w + 4u] = 0u;\n"
    "        sum_b[P.sum_off_w + 5u] = 0u;\n"
    "    } else {\n"
    "        float pk = 0.0f;\n"
    "        for (uint k = 0u; k < P.n_pk_tgs; k++) {\n"
    "            float v = pk_parts[k];\n"
    "            if (v > pk) pk = v;\n"
    "        }\n"
    "        if (P.is_recon != 0u) {\n"
    "            sum_b[P.sum_off_w + 3u] = meta_acc[0];\n"
    "            sum_b[P.sum_off_w + 4u] = meta_acc[1];\n"
    "        } else {\n"
    "            sum_b[P.sum_off_w + 3u] = P.g1;\n"
    "            sum_b[P.sum_off_w + 4u] = P.g2;\n"
    "        }\n"
    "        sum_b[P.sum_off_w + 5u] = as_type<uint>(pk);\n"
    "    }\n"
    "    sum_b[P.sum_off_w + 6u] = 0u;\n"
    "    sum_b[P.sum_off_w + 7u] = 0u;\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Compiled Pipeline Cache, Twiddle/ES/LUT Tables, & LRU Caches
// ---------------------------------------------------------------------------

enum {
    KN_FFT1D_TG = 0,
    KN_TRANSPOSE_2D,
    KN_FFT3D_PENCIL,
    KN_SCAN_BLK,
    KN_SCAN_ADD,
    KN_BIN_COUNT,
    KN_VBLK_COUNT,
    KN_VBLK_BUILD,
    KN_BIN_SCATTER,
    KN_SPREAD_1D_TILED,
    KN_SPREAD_2D_TILED,
    KN_SPREAD_3D_TILED,
    KN_SPREAD_3D_SORTED,
    KN_DECONV_CROP,
    KN_PRE_DECONV_PAD,
    KN_INTERP,
    KN_MINMAX_P1,
    KN_T3_BUILD_META,
    KN_T3_PREP_SRC,
    KN_T3_PRE_DECONV,
    KN_T3_INTERP_POST,
    KN_CZT_SMALL,
    KN_CZT_PRE_TR,
    KN_CZT_MID,
    KN_CZT_POST,
    KN_PM_GATHER_UPD,
    KN_W_PREP,
    KN_W_MUL_C,
    KN_PSF_EMBED,
    KN_PSF_EXTRACT_T,
    KN_CG_MAX_P1,
    KN_CG_INIT_NORM,
    KN_CG_INIT_DONE,
    KN_TOEP_FWD_X,
    KN_TOEP_FUSED_Y,
    KN_TOEP_INV_X_DOT,
    KN_CG_AXPY_DOT,
    KN_CG_P_UPD,
    KN_RECON_FIN,
    KN_ZERO_U32,
    KN_PEAK_P1,
    KN_WRITE_SUM,
    KN_COUNT
};

static const char *const kNufftKernelNames[KN_COUNT] = {
    "nufft_fft1d_tg_k",
    "nufft_transpose_2d_k",
    "nufft_fft3d_pencil_k",
    "nufft_scan_blk_k",
    "nufft_scan_add_k",
    "nufft_bin_count_k",
    "nufft_vblk_count_k",
    "nufft_vblk_build_k",
    "nufft_bin_scatter_k",
    "nufft_spread_1d_tiled_k",
    "nufft_spread_2d_tiled_k",
    "nufft_spread_3d_tiled_k",
    "nufft_spread_3d_sorted_k",
    "nufft_deconv_crop_k",
    "nufft_pre_deconv_pad_k",
    "nufft_interp_k",
    "nufft_minmax_p1_k",
    "nufft_t3_build_meta_k",
    "nufft_t3_prep_src_k",
    "nufft_t3_pre_deconv_k",
    "nufft_t3_interp_post_k",
    "nufft_czt_small_k",
    "nufft_czt_col_fwd_k",
    "nufft_czt_mid_k",
    "nufft_czt_col_inv_k",
    "nufft_pm_gather_upd_k",
    "nufft_w_prep_k",
    "nufft_w_mul_c_k",
    "nufft_psf_embed_k",
    "nufft_psf_extract_t_k",
    "nufft_cg_max_p1_k",
    "nufft_cg_init_norm_k",
    "nufft_cg_init_done_k",
    "nufft_toep_fwd_x_k",
    "nufft_toep_fused_y_k",
    "nufft_toep_inv_x_dot_k",
    "nufft_cg_axpy_dot_k",
    "nufft_cg_p_upd_k",
    "nufft_recon_fin_k",
    "nufft_zero_u32_k",
    "nufft_peak_p1_k",
    "nufft_write_summary_k",
};

// Twiddle offset for length N = 2^lg (lg in [4, 12]), inv in {0, 1}.
// Packed consecutively: fwd [16, 32, ..., 4096], then inv [16, 32, ..., 4096].
// Total complex entries per direction = 16 + 32 + ... + 4096 = 8176.
static inline uint32_t tw_offset_for(uint32_t N, int inv)
{
    uint32_t off = (N - 16u);
    if (inv) off += 8176u;
    return off;
}

static inline uint32_t es_width_idx(uint32_t w) { return (w - 4u) >> 1; }

@interface BmNufftDeconvEntry : NSObject
@property(nonatomic, assign) uint64_t key;
@property(nonatomic, assign) uint64_t lruTick;
@property(nonatomic, strong) id<MTLBuffer> buf;
@end
@implementation BmNufftDeconvEntry
- (void)dealloc { _buf = nil; }
@end

@interface BmNufftCztEntry : NSObject
@property(nonatomic, assign) uint64_t key;
@property(nonatomic, assign) uint64_t lruTick;
@property(nonatomic, assign) uint32_t nIn;
@property(nonatomic, assign) uint32_t nOut;
@property(nonatomic, assign) uint32_t L;
@property(nonatomic, assign) uint32_t aReBits;
@property(nonatomic, assign) uint32_t aImBits;
@property(nonatomic, assign) uint32_t wReBits;
@property(nonatomic, assign) uint32_t wImBits;
@property(nonatomic, strong) id<MTLBuffer> preBuf;
@property(nonatomic, strong) id<MTLBuffer> postBuf;
@property(nonatomic, strong) id<MTLBuffer> hBuf;
@end
@implementation BmNufftCztEntry
- (void)dealloc { _preBuf = nil; _postBuf = nil; _hBuf = nil; }
@end

typedef struct nufft_gpu_cache {
    uint64_t registry_id;
    id<MTLComputePipelineState> pso[KN_COUNT];
    id<MTLBuffer> tw_all;
    id<MTLBuffer> es_tab;
    id<MTLBuffer> cont_lut;
    uint32_t es_off[5];
    uint32_t es_deg[5];
    uint32_t es_wpad[5];
    uint32_t lut_off[5];
    BmNufftDeconvEntry *dec_lru[NUFFT_DECONV_LRU_CAP];
    BmNufftCztEntry *czt_lru[NUFFT_CZT_LRU_CAP];
    uint64_t lru_clock;
} nufft_gpu_cache;

static pthread_mutex_t g_nufft_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static nufft_gpu_cache g_nufft_caches[NUFFT_MAX_DEVS];
static uint32_t g_nufft_cache_count = 0u;

static __attribute__((destructor)) void nufft_gpu_cache_cleanup(void)
{
    @autoreleasepool {
        pthread_mutex_lock(&g_nufft_cache_lock);
        for (uint32_t i = 0u; i < g_nufft_cache_count; i++) {
            for (int k = 0; k < KN_COUNT; k++) g_nufft_caches[i].pso[k] = nil;
            g_nufft_caches[i].tw_all = nil;
            g_nufft_caches[i].es_tab = nil;
            g_nufft_caches[i].cont_lut = nil;
            for (uint32_t j = 0u; j < NUFFT_DECONV_LRU_CAP; j++) {
                g_nufft_caches[i].dec_lru[j] = nil;
            }
            for (uint32_t j = 0u; j < NUFFT_CZT_LRU_CAP; j++) {
                g_nufft_caches[i].czt_lru[j] = nil;
            }
            g_nufft_caches[i].registry_id = 0ull;
            g_nufft_caches[i].lru_clock = 0ull;
        }
        g_nufft_cache_count = 0u;
        pthread_mutex_unlock(&g_nufft_cache_lock);
    }
}

static nufft_gpu_cache *get_nufft_gpu_cache(id<MTLDevice> dev, char *msg,
                                            size_t msz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_nufft_cache_lock);
    for (uint32_t i = 0u; i < g_nufft_cache_count; i++) {
        if (g_nufft_caches[i].registry_id == rid) {
            pthread_mutex_unlock(&g_nufft_cache_lock);
            return &g_nufft_caches[i];
        }
    }
    pthread_mutex_unlock(&g_nufft_cache_lock);

    NSMutableString *src = [[NSMutableString alloc]
        initWithCapacity:sizeof(kNufftMslPart1) + sizeof(kNufftMslPart2) +
                         sizeof(kNufftMslPart3) + 64u];
    [src appendString:[NSString stringWithUTF8String:kNufftMslPart1]];
    [src appendString:[NSString stringWithUTF8String:kNufftMslPart2]];
    [src appendString:[NSString stringWithUTF8String:kNufftMslPart3]];

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_0;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        NSString *desc = err != nil ? err.localizedDescription : @"MSL compile failed";
        set_msg(msg, msz, desc.UTF8String);
        return NULL;
    }

    id<MTLComputePipelineState> local_pso[KN_COUNT];
    for (int i = 0; i < KN_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:kNufftKernelNames[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing Metal kernel function");
            return NULL;
        }
        NSError *perr = nil;
        local_pso[i] = [dev newComputePipelineStateWithFunction:fn error:&perr];
        if (local_pso[i] == nil) {
            NSString *desc =
                perr != nil ? perr.localizedDescription : @"PSO build failed";
            set_msg(msg, msz, desc.UTF8String);
            return NULL;
        }
        // Strict threadExecutionWidth == 32u guard on simdgroup-32 PSOs
        if ((i == KN_SPREAD_2D_TILED || i == KN_SPREAD_3D_TILED ||
             i == KN_SPREAD_3D_SORTED) &&
            local_pso[i].threadExecutionWidth != 32u) {
            set_msg(msg, msz, "GPU threadExecutionWidth != 32 for simdgroup kernel");
            return NULL;
        }
    }

    // Build shared device twiddle table (fwd + inv for N = 16 .. 4096)
    const size_t tw_cpx = 8176u * 2u;
    float *tw_host = (float *)malloc(tw_cpx * 2u * sizeof(float));
    if (tw_host == NULL) {
        set_msg(msg, msz, "out of memory building twiddle table");
        return NULL;
    }
    for (int inv = 0; inv <= 1; inv++) {
        const double sgn = inv ? 1.0 : -1.0;
        for (uint32_t N = 16u; N <= 4096u; N <<= 1) {
            const uint32_t off = tw_offset_for(N, inv);
            const double step = sgn * 2.0 * M_PI / (double)N;
            for (uint32_t k = 0u; k < N; k++) {
                tw_host[(off + k) * 2u] = (float)cos(step * (double)k);
                tw_host[(off + k) * 2u + 1u] = (float)sin(step * (double)k);
            }
        }
    }
    id<MTLBuffer> tw_buf =
        [dev newBufferWithBytes:tw_host
                         length:tw_cpx * 2u * sizeof(float)
                        options:MTLResourceStorageModeShared];
    free(tw_host);

    // Pack all 5 ES Horner tables and 5 continuous Type-3 LUTs
    uint32_t es_off[5], es_deg[5], es_wpad[5], lut_off[5];
    uint32_t total_es = 0u, total_lut = 0u;
    const uint32_t widths[5] = {4u, 6u, 8u, 10u, 12u};
    for (int wi = 0; wi < 5; wi++) {
        uint32_t d = 0u, wp = 0u, ln = 0u;
        (void)bm_nufft_es_horner_coeffs(widths[wi], &d, &wp);
        (void)bm_nufft_es_cont_inv_lut(widths[wi], &ln);
        es_off[wi] = total_es;
        es_deg[wi] = d;
        es_wpad[wi] = wp;
        total_es += (d + 1u) * wp;
        lut_off[wi] = total_lut;
        total_lut += (ln + 1u);
    }
    float *es_host = (float *)malloc(total_es * sizeof(float));
    float *lut_host = (float *)malloc(total_lut * sizeof(float));
    if (es_host == NULL || lut_host == NULL) {
        free(es_host);
        free(lut_host);
        set_msg(msg, msz, "out of memory building ES tables");
        return NULL;
    }
    for (int wi = 0; wi < 5; wi++) {
        uint32_t d = 0u, wp = 0u, ln = 0u;
        const float *ec = bm_nufft_es_horner_coeffs(widths[wi], &d, &wp);
        const float *lc = bm_nufft_es_cont_inv_lut(widths[wi], &ln);
        memcpy(es_host + es_off[wi], ec, (size_t)(d + 1u) * wp * sizeof(float));
        memcpy(lut_host + lut_off[wi], lc, (size_t)(ln + 1u) * sizeof(float));
    }
    id<MTLBuffer> es_buf =
        [dev newBufferWithBytes:es_host
                         length:total_es * sizeof(float)
                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> lut_buf =
        [dev newBufferWithBytes:lut_host
                         length:total_lut * sizeof(float)
                        options:MTLResourceStorageModeShared];
    free(es_host);
    free(lut_host);
    if (tw_buf == nil || es_buf == nil || lut_buf == nil) {
        set_msg(msg, msz, "failed to allocate Metal constant lookup buffers");
        return NULL;
    }

    pthread_mutex_lock(&g_nufft_cache_lock);
    for (uint32_t i = 0u; i < g_nufft_cache_count; i++) {
        if (g_nufft_caches[i].registry_id == rid) {
            pthread_mutex_unlock(&g_nufft_cache_lock);
            return &g_nufft_caches[i];
        }
    }
    if (g_nufft_cache_count >= NUFFT_MAX_DEVS) {
        pthread_mutex_unlock(&g_nufft_cache_lock);
        set_msg(msg, msz, "exceeded Metal device cache capacity");
        return NULL;
    }
    nufft_gpu_cache *slot = &g_nufft_caches[g_nufft_cache_count++];
    slot->registry_id = rid;
    for (int i = 0; i < KN_COUNT; i++) slot->pso[i] = local_pso[i];
    slot->tw_all = tw_buf;
    slot->es_tab = es_buf;
    slot->cont_lut = lut_buf;
    memcpy(slot->es_off, es_off, sizeof es_off);
    memcpy(slot->es_deg, es_deg, sizeof es_deg);
    memcpy(slot->es_wpad, es_wpad, sizeof es_wpad);
    memcpy(slot->lut_off, lut_off, sizeof lut_off);
    slot->lru_clock = 0ull;
    pthread_mutex_unlock(&g_nufft_cache_lock);
    return slot;
}

// Pre-encoder 1D deconvolution buffer lookup with LRU victim recomputed under lock.
static id<MTLBuffer> get_deconv_buf(nufft_gpu_cache *c, id<MTLDevice> dev,
                                    uint32_t n, uint32_t nf, uint32_t w,
                                    int fft_order)
{
    const uint64_t key = shape_key(n, nf, w, (uint32_t)(fft_order ? 1u : 0u));
    pthread_mutex_lock(&g_nufft_cache_lock);
    for (uint32_t i = 0u; i < NUFFT_DECONV_LRU_CAP; i++) {
        BmNufftDeconvEntry *e = c->dec_lru[i];
        if (e != nil && e.key == key) {
            e.lruTick = ++c->lru_clock;
            id<MTLBuffer> b = e.buf;
            pthread_mutex_unlock(&g_nufft_cache_lock);
            return b;
        }
    }
    pthread_mutex_unlock(&g_nufft_cache_lock);

    float *host = (float *)malloc((size_t)n * sizeof(float));
    if (host == NULL) return nil;
    bm_nufft_build_deconv_1d(n, nf, w, fft_order, host);
    id<MTLBuffer> buf =
        [dev newBufferWithBytes:host
                         length:(size_t)n * sizeof(float)
                        options:MTLResourceStorageModeShared];
    free(host);
    if (buf == nil) return nil;
    BmNufftDeconvEntry *ne = [[BmNufftDeconvEntry alloc] init];
    if (ne == nil) return nil;
    ne.key = key;
    ne.buf = buf;

    pthread_mutex_lock(&g_nufft_cache_lock);
    uint32_t victim = 0u;
    uint64_t min_tick = UINT64_MAX;
    for (uint32_t i = 0u; i < NUFFT_DECONV_LRU_CAP; i++) {
        BmNufftDeconvEntry *e = c->dec_lru[i];
        if (e != nil && e.key == key) {
            e.lruTick = ++c->lru_clock;
            id<MTLBuffer> b = e.buf;
            pthread_mutex_unlock(&g_nufft_cache_lock);
            return b;
        }
        if (e == nil) {
            victim = i;
            min_tick = 0ull;
        } else if (e.lruTick < min_tick) {
            min_tick = e.lruTick;
            victim = i;
        }
    }
    ne.lruTick = ++c->lru_clock;
    c->dec_lru[victim] = ne;
    pthread_mutex_unlock(&g_nufft_cache_lock);
    return buf;
}

static inline uint32_t f32_bits(float v)
{
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof u);
    return u;
}

// Host-side Bailey-layout forward FFT of the CZT filter h[L] (runs once on cache miss!)
// For L <= 4096: standard FFT(h)[0..L-1].
// For L > 4096 (L = n1 * n2): Bailey-layout [r' * n2 + k2] so nufft_czt_mid_k multiplies directly!
static bm_status build_czt_filter_fft_host(float *h_buf, uint32_t L,
                                           uint32_t n1, uint32_t n2)
{
    // Use our exact CPU FFT via bm_cpu_nufft_czt or simple direct DFT/FFT!
    // Even cleaner: compute exact forward FFT of h_buf[L] on CPU via Stockham radix-2!
    const uint32_t lg = log2_u32(L);
    // Bit-reverse in-place
    for (uint32_t i = 0u; i < L; i++) {
        uint32_t x = i, j = 0u;
        for (uint32_t b = 0u; b < lg; b++) {
            j = (j << 1) | (x & 1u);
            x >>= 1;
        }
        if (i < j) {
            float tr = h_buf[2u * i], ti = h_buf[2u * i + 1u];
            h_buf[2u * i] = h_buf[2u * j];
            h_buf[2u * i + 1u] = h_buf[2u * j + 1u];
            h_buf[2u * j] = tr;
            h_buf[2u * j + 1u] = ti;
        }
    }
    for (uint32_t len = 2u; len <= L; len <<= 1) {
        const uint32_t half = len >> 1;
        const double ang = -2.0 * M_PI / (double)len;
        const double wmr = cos(ang), wmi = sin(ang);
        for (uint32_t i = 0u; i < L; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                const uint32_t p = i + j, q = p + half;
                const double ur = h_buf[2u * p], ui = h_buf[2u * p + 1u];
                const double vr = h_buf[2u * q] * wr - h_buf[2u * q + 1u] * wi;
                const double vi = h_buf[2u * q] * wi + h_buf[2u * q + 1u] * wr;
                h_buf[2u * p] = (float)(ur + vr);
                h_buf[2u * p + 1u] = (float)(ui + vi);
                h_buf[2u * q] = (float)(ur - vr);
                h_buf[2u * q + 1u] = (float)(ui - vi);
                const double nwr = wr * wmr - wi * wmi;
                const double nwi = wr * wmi + wi * wmr;
                wr = nwr;
                wi = nwi;
            }
        }
    }
    const float inv_L = 1.0f / (float)L;
    float *tmp = (float *)malloc((size_t)L * 2u * sizeof(float));
    if (tmp == NULL) return BM_ERR_MEMORY;
    if (L <= 4096u) {
        // Store pre-scaled & bit-reversed H[bitrev(k)] / L for ZERO-BITREV DIF->DIT!
        for (uint32_t i = 0u; i < L; i++) {
            uint32_t x = i, k = 0u;
            for (uint32_t b = 0u; b < lg; b++) {
                k = (k << 1) | (x & 1u);
                x >>= 1;
            }
            tmp[2u * i] = h_buf[2u * k] * inv_L;
            tmp[2u * i + 1u] = h_buf[2u * k + 1u] * inv_L;
        }
    } else {
        // Store pre-scaled & bit-reversed along n2: H_bailey[r * n2 + br(k2)] / L!
        const uint32_t lg2 = log2_u32(n2);
        for (uint32_t i2 = 0u; i2 < n2; i2++) {
            uint32_t x = i2, k2 = 0u;
            for (uint32_t b = 0u; b < lg2; b++) {
                k2 = (k2 << 1) | (x & 1u);
                x >>= 1;
            }
            for (uint32_t r = 0u; r < n1; r++) {
                const uint32_t k = k2 * n1 + r;
                const uint32_t dst = r * n2 + i2;
                tmp[2u * dst] = h_buf[2u * k] * inv_L;
                tmp[2u * dst + 1u] = h_buf[2u * k + 1u] * inv_L;
            }
        }
    }
    memcpy(h_buf, tmp, (size_t)L * 2u * sizeof(float));
    free(tmp);
    return BM_OK;
}

static inline void czt_bailey_factor(uint32_t L, uint32_t *n1_out,
                                     uint32_t *n2_out)
{
    // Keep n1 <= 128 whenever L <= 524288 so xt = 16 achieves full 128-byte
    // cache-line coalescing on every column-tile read and write with n2 <= 4096.
    if (L <= 65536u) {
        *n1_out = 64u;
        *n2_out = L >> 6;
    } else if (L <= 524288u) {
        *n1_out = 128u;
        *n2_out = L >> 7;
    } else {
        *n2_out = 4096u;
        *n1_out = L >> 12;
    }
}

// Pre-encoder CZT chirp & filter-FFT plan cache lookup (validates spiral limits!)
static bm_status get_czt_entry(nufft_gpu_cache *c, id<MTLDevice> dev,
                               uint32_t n_in, uint32_t n_out, uint32_t L,
                               float a_re, float a_im, float w_re, float w_im,
                               BmNufftCztEntry *__strong *out)
{
    const uint32_t ab0 = f32_bits(a_re), ab1 = f32_bits(a_im);
    const uint32_t wb0 = f32_bits(w_re), wb1 = f32_bits(w_im);
    const uint64_t key =
        shape_key(n_in, n_out, ab0 ^ (ab1 * 0x9E3779B1u), wb0 ^ (wb1 * 0x85EBCA77u));
    pthread_mutex_lock(&g_nufft_cache_lock);
    for (uint32_t i = 0u; i < NUFFT_CZT_LRU_CAP; i++) {
        BmNufftCztEntry *e = c->czt_lru[i];
        if (e != nil && e.key == key && e.nIn == n_in && e.nOut == n_out &&
            e.aReBits == ab0 && e.aImBits == ab1 && e.wReBits == wb0 &&
            e.wImBits == wb1) {
            e.lruTick = ++c->lru_clock;
            *out = e;
            pthread_mutex_unlock(&g_nufft_cache_lock);
            return BM_OK;
        }
    }
    pthread_mutex_unlock(&g_nufft_cache_lock);

    float *pre = (float *)malloc((size_t)n_in * 2u * sizeof(float));
    float *post = (float *)malloc((size_t)n_out * 2u * sizeof(float));
    float *h = (float *)malloc((size_t)L * 2u * sizeof(float));
    if (!pre || !post || !h) {
        free(pre); free(post); free(h);
        return BM_ERR_MEMORY;
    }
    bm_status st = bm_nufft_czt_build_chirps(n_in, n_out, L, a_re, a_im, w_re,
                                             w_im, pre, post, h);
    if (st == BM_OK) {
        uint32_t n1 = 1u, n2 = L;
        if (L > 4096u) czt_bailey_factor(L, &n1, &n2);
        st = build_czt_filter_fft_host(h, L, n1, n2);
    }
    if (st != BM_OK) {
        free(pre); free(post); free(h);
        return st;
    }
    id<MTLBuffer> pb = [dev newBufferWithBytes:pre
                                        length:(size_t)n_in * 2u * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> qb = [dev newBufferWithBytes:post
                                        length:(size_t)n_out * 2u * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> hb = [dev newBufferWithBytes:h
                                        length:(size_t)L * 2u * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    free(pre); free(post); free(h);
    if (pb == nil || qb == nil || hb == nil) return BM_ERR_METAL;

    BmNufftCztEntry *ne = [[BmNufftCztEntry alloc] init];
    if (ne == nil) return BM_ERR_MEMORY;
    ne.key = key; ne.nIn = n_in; ne.nOut = n_out; ne.L = L;
    ne.aReBits = ab0; ne.aImBits = ab1; ne.wReBits = wb0; ne.wImBits = wb1;
    ne.preBuf = pb; ne.postBuf = qb; ne.hBuf = hb;

    pthread_mutex_lock(&g_nufft_cache_lock);
    uint32_t victim = 0u;
    uint64_t min_tick = UINT64_MAX;
    for (uint32_t i = 0u; i < NUFFT_CZT_LRU_CAP; i++) {
        BmNufftCztEntry *e = c->czt_lru[i];
        if (e != nil && e.key == key && e.nIn == n_in && e.nOut == n_out &&
            e.aReBits == ab0 && e.aImBits == ab1 && e.wReBits == wb0 &&
            e.wImBits == wb1) {
            e.lruTick = ++c->lru_clock;
            *out = e;
            pthread_mutex_unlock(&g_nufft_cache_lock);
            return BM_OK;
        }
        if (e == nil) {
            victim = i;
            min_tick = 0ull;
        } else if (e.lruTick < min_tick) {
            min_tick = e.lruTick;
            victim = i;
        }
    }
    ne.lruTick = ++c->lru_clock;
    c->czt_lru[victim] = ne;
    *out = ne;
    pthread_mutex_unlock(&g_nufft_cache_lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// Enforces UINT32_MAX per-buffer AND 4 GiB total scratch caps pre-encoder!
// ---------------------------------------------------------------------------

enum {
    NP_GRID_A = 0,
    NP_GRID_B,
    NP_BIN_CNT,
    NP_BIN_OFF,
    NP_VBLK_CNT,
    NP_VBLK_OFF,
    NP_VBLK_TAB,
    NP_SORTED_IDX,
    NP_SCAN_S1,
    NP_SCAN_S2,
    NP_IND_ARGS,
    NP_T3_PARTS,
    NP_T3_META,
    NP_T3_XSC,
    NP_T3_YSC,
    NP_T3_CMOD,
    NP_RC_W,
    NP_RC_WY,
    NP_RC_PSF,
    NP_RC_CIRC,
    NP_RC_HATT,
    NP_RC_RHS,
    NP_RC_X,
    NP_RC_R,
    NP_RC_P,
    NP_RC_Q,
    NP_RC_TMP,
    NP_RC_TMPT,
    NP_RC_RED,
    NP_RC_CTL,
    NP_PEAK_PARTS,
    NP_PRIV_COUNT
};

enum {
    NS_STAT = 0,
    NS_RC_META,
    NS_SHARED_GRID, // used only for B == 1 Type-2 M-split HETERO
    NS_SH_COUNT
};

typedef struct nufft_need {
    size_t priv[NP_PRIV_COUNT];
    size_t sh[NS_SH_COUNT];
} nufft_need;

static inline void need_max(size_t *slot, uint64_t bytes)
{
    if (bytes > (uint64_t)UINT32_MAX) {
        *slot = (size_t)UINT32_MAX + 1u;
        return;
    }
    if ((size_t)bytes > *slot) *slot = (size_t)bytes;
}

@interface BmNufftScratch : NSObject {
  @public
    id<MTLBuffer> _priv[NP_PRIV_COUNT];
    id<MTLBuffer> _sh[NS_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmNufftScratch
- (void)dealloc
{
    for (int i = 0; i < NP_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < NS_SH_COUNT; i++) _sh[i] = nil;
    _doneEvent = nil;
}
@end

static int sc_prepare(BmNufftScratch *sc, id<MTLDevice> dev,
                      const nufft_need *nd)
{
    size_t total = 0u;
    for (int i = 0; i < NP_PRIV_COUNT; i++) {
        if (nd->priv[i] > (size_t)UINT32_MAX) return 0;
        const size_t sz =
            sc->_priv[i] != nil && sc->_priv[i].length >= nd->priv[i]
                ? sc->_priv[i].length
                : nd->priv[i];
        if (sz > NUFFT_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < NS_SH_COUNT; i++) {
        if (nd->sh[i] > (size_t)UINT32_MAX) return 0;
        const size_t sz =
            sc->_sh[i] != nil && sc->_sh[i].length >= nd->sh[i]
                ? sc->_sh[i].length
                : nd->sh[i];
        if (sz > NUFFT_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < NP_PRIV_COUNT; i++) {
        if (nd->priv[i] == 0u) continue;
        if (sc->_priv[i] == nil || sc->_priv[i].length < nd->priv[i]) {
            size_t alloc = (nd->priv[i] + 255u) & ~(size_t)255u;
            if (alloc > (size_t)UINT32_MAX) alloc = nd->priv[i];
            id<MTLBuffer> b =
                [dev newBufferWithLength:alloc
                                 options:MTLResourceStorageModePrivate];
            if (b == nil) return 0;
            sc->_priv[i] = b;
        }
    }
    for (int i = 0; i < NS_SH_COUNT; i++) {
        if (nd->sh[i] == 0u) continue;
        if (sc->_sh[i] == nil || sc->_sh[i].length < nd->sh[i]) {
            size_t alloc = (nd->sh[i] + 255u) & ~(size_t)255u;
            if (alloc > (size_t)UINT32_MAX) alloc = nd->sh[i];
            id<MTLBuffer> b =
                [dev newBufferWithLength:alloc
                                 options:MTLResourceStorageModeShared];
            if (b == nil) return 0;
            sc->_sh[i] = b;
        }
    }
    return 1;
}

@interface BmNufftScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmNufftScratch *> *_slots;
}
- (BmNufftScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmNufftScratch *)sc;
@end

@implementation BmNufftScratchPool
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
    _slots = nil;
}
- (BmNufftScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = 0u; i < _slots.count; i++) {
        BmNufftScratch *sc = _slots[i];
        if (sc.doneEvent.signaledValue >= sc.doneSig) {
            [_slots removeObjectAtIndex:i];
            pthread_mutex_unlock(&_lock);
            return sc;
        }
    }
    pthread_mutex_unlock(&_lock);
    BmNufftScratch *sc = [[BmNufftScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = [dev newSharedEvent];
    if (sc.doneEvent == nil) return nil;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmNufftScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < NUFFT_POOL_KEEP) {
        [_slots addObject:sc];
    } else {
        for (NSUInteger i = 0u; i < _slots.count; i++) {
            if (_slots[i].doneEvent.signaledValue >= _slots[i].doneSig) {
                [_slots replaceObjectAtIndex:i withObject:sc];
                break;
            }
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs & Single-CB Core Encoders
// ---------------------------------------------------------------------------

typedef struct Fft1dP {
    uint32_t N, lg_n, count, inv, tg_sz, do_twid, n1, n2;
    float scale, angle_step;
    uint32_t tw_off, pad;
} Fft1dP;
typedef struct TransP { uint32_t H, W, batch, pad; } TransP;
typedef struct Pencil3dP {
    uint32_t nx, ny, nz, batch, axis, inv, lg_n, tw_off, x_tile, tg_sz, pad0, pad1;
} Pencil3dP;
typedef struct ScanP { uint32_t n, n_blks, pad0, pad1; } ScanP;
typedef struct BinP {
    uint32_t m, nfx, nfy, nfz, tx, ty, tz, w, nbx, nby, nbz, n_bins;
    uint32_t x_off, y_off, z_off, dim;
} BinP;
typedef struct VblkPrepP { uint32_t n_bins, max_per_tg, pad0, pad1; } VblkPrepP;
typedef struct SpreadP {
    uint32_t m, nfx, nfy, nfz, tx, ty, tz, w, deg, w_pad, es_off, nbx;
    uint32_t nby, batch, x_off, y_off, z_off, c_off, real_only, pbc;
} SpreadP;
typedef struct DeconvP {
    uint32_t nx, ny, nz, nfx, nfy, nfz, batch, fft_order, transposed, io_off, dim, pad;
} DeconvP;
typedef struct InterpP {
    uint32_t m, m_full, nfx, nfy, nfz, w, deg, w_pad, es_off, batch, dim, use_sorted;
    uint32_t x_off, y_off, z_off, c_off;
} InterpP;
typedef struct MinMaxP { uint32_t n, off_f, n_tgs, pad; } MinMaxP;
typedef struct T3MetaP { uint32_t n_tgs, nfx, nfy, w, dim, pad0, pad1, pad2; } T3MetaP;
typedef struct T3PreP {
    uint32_t m, nfx, nfy, batch, dim, x_off, y_off, c_off;
    float sgn;
    uint32_t pad0, pad1, pad2;
} T3PreP;
typedef struct T3DeconvP { uint32_t nfx, nfy, batch, dim; } T3DeconvP;
typedef struct T3PostP {
    uint32_t k, nfx, nfy, w, deg, w_pad, es_off, lut_off, batch, dim, sx_off, sy_off, f_off;
    float sgn;
    uint32_t pad0, pad1;
} T3PostP;
typedef struct CztSmallP {
    uint32_t n_in, n_out, L, lg_L, batch, tg_sz, tw_fwd, tw_inv, x_off, y_off;
    float inv_L;
    uint32_t pad;
} CztSmallP;
typedef struct CztColP {
    uint32_t n_lim, n1, n2, lg_n1, batch, xt, tg_sz, tw_off, io_off;
    float angle_step;
    uint32_t L_mask, inv;
} CztColP;
typedef struct CztMidP {
    uint32_t n1, n2, lg_n2, batch, tg_sz, tw_fwd, tw_inv;
    float inv_L;
} CztMidP;
typedef struct PmGatherP {
    uint32_t m, nfx, nfy, w, deg, w_pad, es_off, x_off, y_off, pad0, pad1, pad2;
} PmGatherP;
typedef struct WValP { uint32_t m, in_off, out_off, copy_out, init_ones, pad0, pad1, pad2; } WValP;
typedef struct ScaleCP { uint32_t m, y_off, batch, copy_w_only; } ScaleCP;
typedef struct PsfEmbedP { uint32_t nx, ny, px, py; } PsfEmbedP;
typedef struct PsfExtractP { uint32_t px, py; float inv_p; uint32_t pad; } PsfExtractP;
typedef struct CgInitP {
    uint32_t n_img, nx, ny, px, py, b_idx, n_tgs_img;
    float cg_tol;
    uint32_t fixed_iters, pad0, pad1, pad2;
} CgInitP;
typedef struct CgArgsP {
    uint32_t n_tgs_img, ny, px, n_tr1_x, n_tr1_y;
    float cg_tol;
    uint32_t fixed_iters, pad;
} CgArgsP;
typedef struct ToepFftP {
    uint32_t nx, ny, px, py, lg_px, lg_py, tg_sz, tw_fwd, tw_inv;
    float lambda;
    uint32_t pad0, pad1;
} ToepFftP;
typedef struct CgStepP {
    uint32_t n_img, ny, n_tgs_img, iter;
    float cg_tol;
    uint32_t fixed_iters, px, n_tr1_x, n_tr1_y, pad0, pad1, pad2;
} CgStepP;
typedef struct ReconFinP {
    uint32_t nx, ny, b_idx, x_off, fft_order, pad0, pad1, pad2;
} ReconFinP;
typedef struct ZeroP { uint32_t count, off_w; } ZeroP;
typedef struct PeakP { uint32_t n_cpx, off_f, n_tgs, pad; } PeakP;
typedef struct SumP {
    uint32_t items, g0, g1, g2, sum_off_w, is_recon, n_pk_tgs, pad;
} SumP;

static inline uint32_t fft_tg_for(uint32_t N)
{
    uint32_t tg = N >> 2;
    if (tg < 32u) tg = 32u;
    if (tg > 256u) tg = 256u;
    return tg;
}

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, nufft_gpu_cache *c,
                         id<MTLBuffer> dst, uint32_t off_w, uint32_t count)
{
    if (count == 0u) return;
    ZeroP zp = {count, off_w};
    [enc setComputePipelineState:c->pso[KN_ZERO_U32]];
    [enc setBuffer:dst offset:0u atIndex:0u];
    [enc setBytes:&zp length:sizeof zp atIndex:1u];
    const uint32_t tg = count < 256u ? count : 256u;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(count, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

// 3-level exclusive scan supporting up to 256^3 = 16M elements
static void enc_excl_scan(id<MTLComputeCommandEncoder> enc, nufft_gpu_cache *c,
                          BmNufftScratch *sc, id<MTLBuffer> in_b,
                          id<MTLBuffer> out_b, uint32_t n)
{
    if (n == 0u) return;
    const uint32_t nb1 = div_up(n, 256u);
    ScanP p1 = {n, nb1, 0u, 0u};
    [enc setComputePipelineState:c->pso[KN_SCAN_BLK]];
    [enc setBuffer:in_b offset:0u atIndex:0u];
    [enc setBuffer:out_b offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[NP_SCAN_S1] offset:0u atIndex:2u];
    [enc setBytes:&p1 length:sizeof p1 atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(nb1, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    if (nb1 <= 1u) return;

    const uint32_t nb2 = div_up(nb1, 256u);
    ScanP p2 = {nb1, nb2, 0u, 0u};
    [enc setComputePipelineState:c->pso[KN_SCAN_BLK]];
    [enc setBuffer:sc->_priv[NP_SCAN_S1] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[NP_SCAN_S1] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[NP_SCAN_S2] offset:0u atIndex:2u];
    [enc setBytes:&p2 length:sizeof p2 atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(nb2, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (nb2 > 1u) {
        ScanP p3 = {nb2, 1u, 0u, 0u};
        [enc setComputePipelineState:c->pso[KN_SCAN_BLK]];
        [enc setBuffer:sc->_priv[NP_SCAN_S2] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_SCAN_S2] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[NP_SCAN_S2] offset:0u atIndex:2u];
        [enc setBytes:&p3 length:sizeof p3 atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[KN_SCAN_ADD]];
        [enc setBuffer:sc->_priv[NP_SCAN_S1] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_SCAN_S2] offset:0u atIndex:1u];
        [enc setBytes:&p2 length:sizeof p2 atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(nb2, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[KN_SCAN_ADD]];
    [enc setBuffer:out_b offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[NP_SCAN_S1] offset:0u atIndex:1u];
    [enc setBytes:&p1 length:sizeof p1 atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(nb1, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_transpose_2d(id<MTLComputeCommandEncoder> enc,
                             nufft_gpu_cache *c, id<MTLBuffer> src,
                             id<MTLBuffer> dst, uint32_t H, uint32_t W,
                             uint32_t batch)
{
    TransP tp = {H, W, batch, 0u};
    [enc setComputePipelineState:c->pso[KN_TRANSPOSE_2D]];
    [enc setBuffer:src offset:0u atIndex:0u];
    [enc setBuffer:dst offset:0u atIndex:1u];
    [enc setBytes:&tp length:sizeof tp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(W, 16u), div_up(H, 16u), batch)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
}

static void enc_fft1d_rows(id<MTLComputeCommandEncoder> enc, nufft_gpu_cache *c,
                           id<MTLBuffer> buf, uint32_t N, uint32_t count,
                           int inv, uint32_t do_twid, uint32_t n1, uint32_t n2,
                           float scale)
{
    const uint32_t tg = fft_tg_for(N);
    const float ang =
        (float)((inv ? 1.0 : -1.0) * 2.0 * M_PI / ((double)n1 * (double)n2));
    Fft1dP fp = {N, log2_u32(N), count, inv ? 1u : 0u, tg, do_twid, n1, n2,
                 scale, ang, tw_offset_for(N, inv), 0u};
    [enc setComputePipelineState:c->pso[KN_FFT1D_TG]];
    [enc setBuffer:buf offset:0u atIndex:0u];
    [enc setBuffer:c->tw_all offset:0u atIndex:1u];
    [enc setBytes:&fp length:sizeof fp atIndex:2u];
    [enc setThreadgroupMemoryLength:(size_t)N * 8u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static id<MTLBuffer> enc_fft1d_any_out(id<MTLComputeCommandEncoder> enc,
                                       nufft_gpu_cache *c, id<MTLBuffer> buf_a,
                                       id<MTLBuffer> buf_b, uint32_t N,
                                       uint32_t batch, int inv)
{
    if (N <= 4096u) {
        enc_fft1d_rows(enc, c, buf_a, N, batch, inv, 0u, 1u, 1u, 1.0f);
        return buf_a;
    }
    uint32_t n1 = 1u, n2 = N;
    czt_bailey_factor(N, &n1, &n2);
    enc_transpose_2d(enc, c, buf_a, buf_b, n1, n2, batch);
    enc_fft1d_rows(enc, c, buf_b, n1, batch * n2, inv, 1u, n1, n2, 1.0f);
    enc_transpose_2d(enc, c, buf_b, buf_a, n2, n1, batch);
    enc_fft1d_rows(enc, c, buf_a, n2, batch * n1, inv, 0u, 1u, 1u, 1.0f);
    enc_transpose_2d(enc, c, buf_a, buf_b, n1, n2, batch);
    return buf_b;
}

// 2D FFT: input in buf_a [batch, ny, nx]. Supports Bailey decomposition on
// axes > 4096 (e.g. 2D recon doubled PSF grids nf2x/nf2y = 8192).
// If want_transposed == 1: stops at transposed [batch, nx, ny] (saves 1 transpose).
// If want_transposed == 0: transposes back to [batch, ny, nx].
static id<MTLBuffer> enc_fft2d_out(id<MTLComputeCommandEncoder> enc,
                                   nufft_gpu_cache *c, id<MTLBuffer> buf_a,
                                   id<MTLBuffer> buf_b, uint32_t nx,
                                   uint32_t ny, uint32_t batch, int inv,
                                   int want_transposed)
{
    id<MTLBuffer> after_x =
        enc_fft1d_any_out(enc, c, buf_a, buf_b, nx, batch * ny, inv);
    id<MTLBuffer> free_x = (after_x == buf_a) ? buf_b : buf_a;
    enc_transpose_2d(enc, c, after_x, free_x, ny, nx, batch);
    id<MTLBuffer> after_y =
        enc_fft1d_any_out(enc, c, free_x, after_x, ny, batch * nx, inv);
    if (want_transposed) return after_y;
    id<MTLBuffer> free_y = (after_y == free_x) ? after_x : free_x;
    enc_transpose_2d(enc, c, after_y, free_y, nx, ny, batch);
    return free_y;
}

// 3D FFT in-place on buf_a [batch, nz, ny, nx] (zero 3D transpose!).
static void enc_fft3d_inplace(id<MTLComputeCommandEncoder> enc,
                              nufft_gpu_cache *c, id<MTLBuffer> buf_a,
                              uint32_t nx, uint32_t ny, uint32_t nz,
                              uint32_t batch, int inv)
{
    enc_fft1d_rows(enc, c, buf_a, nx, batch * ny * nz, inv, 0u, 1u, 1u, 1.0f);
    // Y pencils (axis = 0)
    const uint32_t xty = (ny <= 128u) ? 16u : ((ny <= 256u) ? 8u : 4u);
    const uint32_t xty_eff = xty < nx ? xty : nx;
    Pencil3dP py = {nx, ny, nz, batch, 0u, inv ? 1u : 0u, log2_u32(ny),
                    tw_offset_for(ny, inv), xty_eff, 256u, 0u, 0u};
    [enc setComputePipelineState:c->pso[KN_FFT3D_PENCIL]];
    [enc setBuffer:buf_a offset:0u atIndex:0u];
    [enc setBuffer:c->tw_all offset:0u atIndex:1u];
    [enc setBytes:&py length:sizeof py atIndex:2u];
    const size_t sm_y = (((size_t)(ny + 1u) * xty_eff * 8u) + 15u) & ~(size_t)15u;
    [enc setThreadgroupMemoryLength:sm_y atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, xty_eff), nz, batch)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    // Z pencils (axis = 1)
    const uint32_t xtz = (nz <= 128u) ? 16u : ((nz <= 256u) ? 8u : 4u);
    const uint32_t xtz_eff = xtz < nx ? xtz : nx;
    Pencil3dP pz = {nx, ny, nz, batch, 1u, inv ? 1u : 0u, log2_u32(nz),
                    tw_offset_for(nz, inv), xtz_eff, 256u, 0u, 0u};
    [enc setComputePipelineState:c->pso[KN_FFT3D_PENCIL]];
    [enc setBuffer:buf_a offset:0u atIndex:0u];
    [enc setBuffer:c->tw_all offset:0u atIndex:1u];
    [enc setBytes:&pz length:sizeof pz atIndex:2u];
    const size_t sm_z = (((size_t)(nz + 1u) * xtz_eff * 8u) + 15u) & ~(size_t)15u;
    [enc setThreadgroupMemoryLength:sm_z atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, xtz_eff), ny, batch)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static inline void tile_dims_for(uint32_t dim, uint32_t nfx, uint32_t nfy,
                                 uint32_t nfz, uint32_t w, uint32_t *tx,
                                 uint32_t *ty, uint32_t *tz)
{
    if (dim == 1u) {
        *tx = nfx < 256u ? nfx : 256u;
        *ty = 1u;
        *tz = 1u;
    } else if (dim == 2u) {
        *tx = nfx < 16u ? nfx : 16u;
        *ty = nfy < 16u ? nfy : 16u;
        *tz = 1u;
    } else {
        const uint32_t t = (w <= 6u) ? 8u : 4u;
        *tx = nfx < t ? nfx : t;
        *ty = nfy < t ? nfy : t;
        *tz = nfz < t ? nfz : t;
    }
}

static void add_bin_need(nufft_need *nd, uint32_t dim, uint32_t m, uint32_t nfx,
                         uint32_t nfy, uint32_t nfz, uint32_t w)
{
    uint32_t tx, ty, tz;
    tile_dims_for(dim, nfx, nfy, nfz, w, &tx, &ty, &tz);
    const uint32_t nbx = nfx / tx, nby = nfy / ty, nbz = nfz / tz;
    const uint64_t n_bins = (uint64_t)nbx * nby * nbz;
    const uint64_t max_vblks = n_bins + (uint64_t)m;
    need_max(&nd->priv[NP_BIN_CNT], n_bins * 4ull);
    need_max(&nd->priv[NP_BIN_OFF], n_bins * 4ull);
    need_max(&nd->priv[NP_VBLK_CNT], n_bins * 4ull);
    need_max(&nd->priv[NP_VBLK_OFF], n_bins * 4ull);
    need_max(&nd->priv[NP_VBLK_TAB], max_vblks * 16ull);
    need_max(&nd->priv[NP_SORTED_IDX], (uint64_t)m * 4ull);
    const uint32_t nb1 = div_up((uint32_t)n_bins, 256u);
    const uint32_t nb2 = div_up(nb1, 256u);
    need_max(&nd->priv[NP_SCAN_S1], (uint64_t)(nb1 > 1u ? nb1 : 1u) * 4ull);
    need_max(&nd->priv[NP_SCAN_S2], (uint64_t)(nb2 > 1u ? nb2 : 1u) * 4ull);
    need_max(&nd->priv[NP_IND_ARGS], 64ull);
}

// Bins M particles into spatial tiles and populates sorted_idx + vblk_tab + ind_args.
static void enc_bin_particles(id<MTLComputeCommandEncoder> enc,
                              nufft_gpu_cache *c, BmNufftScratch *sc,
                              uint32_t dim, id<MTLBuffer> xb, size_t x_off,
                              id<MTLBuffer> yb, size_t y_off, id<MTLBuffer> zb,
                              size_t z_off, uint32_t m, uint32_t nfx,
                              uint32_t nfy, uint32_t nfz, uint32_t w,
                              int build_vblks)
{
    uint32_t tx, ty, tz;
    tile_dims_for(dim, nfx, nfy, nfz, w, &tx, &ty, &tz);
    const uint32_t nbx = nfx / tx, nby = nfy / ty, nbz = nfz / tz;
    const uint32_t n_bins = nbx * nby * nbz;
    id<MTLBuffer> y_bind = (yb != nil) ? yb : xb;
    id<MTLBuffer> z_bind = (zb != nil) ? zb : xb;

    enc_zero_u32(enc, c, sc->_priv[NP_BIN_CNT], 0u, n_bins);
    if (build_vblks) {
        // Zero indirect dispatch args before setup (prevents stale GPU faults on error!)
        enc_zero_u32(enc, c, sc->_priv[NP_IND_ARGS], 0u, 3u);
    }
    BinP bp = {m, nfx, nfy, nfz, tx, ty, tz, w, nbx, nby, nbz, n_bins,
               (uint32_t)(x_off >> 2), (uint32_t)(y_off >> 2),
               (uint32_t)(z_off >> 2), dim};
    [enc setComputePipelineState:c->pso[KN_BIN_COUNT]];
    [enc setBuffer:xb offset:0u atIndex:0u];
    [enc setBuffer:y_bind offset:0u atIndex:1u];
    [enc setBuffer:z_bind offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[NP_BIN_CNT] offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:4u];
    [enc setBytes:&bp length:sizeof bp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    enc_excl_scan(enc, c, sc, sc->_priv[NP_BIN_CNT], sc->_priv[NP_BIN_OFF],
                  n_bins);

    if (build_vblks) {
        VblkPrepP vp = {n_bins, 256u, 0u, 0u};
        [enc setComputePipelineState:c->pso[KN_VBLK_COUNT]];
        [enc setBuffer:sc->_priv[NP_BIN_CNT] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_VBLK_CNT] offset:0u atIndex:1u];
        [enc setBytes:&vp length:sizeof vp atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n_bins, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        enc_excl_scan(enc, c, sc, sc->_priv[NP_VBLK_CNT],
                      sc->_priv[NP_VBLK_OFF], n_bins);

        [enc setComputePipelineState:c->pso[KN_VBLK_BUILD]];
        [enc setBuffer:sc->_priv[NP_BIN_CNT] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_BIN_OFF] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[NP_VBLK_CNT] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[NP_VBLK_OFF] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[NP_VBLK_TAB] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[NP_IND_ARGS] offset:0u atIndex:5u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:6u];
        [enc setBytes:&vp length:sizeof vp atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n_bins, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    // Reuse NP_BIN_OFF as scatter cursor (vblk_tab already snapshotted bin_off!)
    [enc setComputePipelineState:c->pso[KN_BIN_SCATTER]];
    [enc setBuffer:xb offset:0u atIndex:0u];
    [enc setBuffer:y_bind offset:0u atIndex:1u];
    [enc setBuffer:z_bind offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[NP_BIN_OFF] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[NP_SORTED_IDX] offset:0u atIndex:4u];
    [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:5u];
    [enc setBytes:&bp length:sizeof bp atIndex:6u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_spread_binned(id<MTLComputeCommandEncoder> enc,
                              nufft_gpu_cache *c, BmNufftScratch *sc,
                              uint32_t dim, id<MTLBuffer> xb, size_t x_off,
                              id<MTLBuffer> yb, size_t y_off, id<MTLBuffer> zb,
                              size_t z_off, id<MTLBuffer> cb, size_t c_off,
                              id<MTLBuffer> grid, uint32_t m, uint32_t nfx,
                              uint32_t nfy, uint32_t nfz, uint32_t w,
                              uint32_t batch, int real_only)
{
    uint32_t tx, ty, tz;
    tile_dims_for(dim, nfx, nfy, nfz, w, &tx, &ty, &tz);
    const uint32_t nbx = nfx / tx, nby = nfy / ty;
    const uint32_t wi = es_width_idx(w);
    const uint64_t g_words =
        (uint64_t)batch * nfx * nfy * nfz * (real_only ? 1ull : 2ull);
    enc_zero_u32(enc, c, grid, 0u, (uint32_t)g_words);

    SpreadP sp = {m, nfx, nfy, nfz, tx, ty, tz, w, c->es_deg[wi],
                  c->es_wpad[wi], c->es_off[wi], nbx, nby, batch,
                  (uint32_t)(x_off >> 2), (uint32_t)(y_off >> 2),
                  (uint32_t)(z_off >> 2), (uint32_t)(c_off >> 2),
                  real_only ? 1u : 0u, 0u};
    if (dim == 1u) {
        [enc setComputePipelineState:c->pso[KN_SPREAD_1D_TILED]];
        [enc setBuffer:xb offset:0u atIndex:0u];
        [enc setBuffer:cb offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[NP_SORTED_IDX] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[NP_VBLK_TAB] offset:0u atIndex:3u];
        [enc setBuffer:grid offset:0u atIndex:4u];
        [enc setBuffer:c->es_tab offset:0u atIndex:5u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:6u];
        [enc setBytes:&sp length:sizeof sp atIndex:7u];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[NP_IND_ARGS]
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else if (dim == 2u) {
        [enc setComputePipelineState:c->pso[KN_SPREAD_2D_TILED]];
        [enc setBuffer:xb offset:0u atIndex:0u];
        [enc setBuffer:yb offset:0u atIndex:1u];
        [enc setBuffer:cb offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[NP_SORTED_IDX] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[NP_VBLK_TAB] offset:0u atIndex:4u];
        [enc setBuffer:grid offset:0u atIndex:5u];
        [enc setBuffer:c->es_tab offset:0u atIndex:6u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:7u];
        [enc setBytes:&sp length:sizeof sp atIndex:8u];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[NP_IND_ARGS]
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else if (w <= 8u) {
        const size_t sm_bytes =
            (size_t)(tx + w) * (ty + w) * (tz + w) * 2u * sizeof(float);
        [enc setComputePipelineState:c->pso[KN_SPREAD_3D_TILED]];
        [enc setBuffer:xb offset:0u atIndex:0u];
        [enc setBuffer:yb offset:0u atIndex:1u];
        [enc setBuffer:zb offset:0u atIndex:2u];
        [enc setBuffer:cb offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[NP_SORTED_IDX] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[NP_VBLK_TAB] offset:0u atIndex:5u];
        [enc setBuffer:grid offset:0u atIndex:6u];
        [enc setBuffer:c->es_tab offset:0u atIndex:7u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:8u];
        [enc setBytes:&sp length:sizeof sp atIndex:9u];
        [enc setThreadgroupMemoryLength:sm_bytes atIndex:0u];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[NP_IND_ARGS]
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[KN_SPREAD_3D_SORTED]];
        [enc setBuffer:xb offset:0u atIndex:0u];
        [enc setBuffer:yb offset:0u atIndex:1u];
        [enc setBuffer:zb offset:0u atIndex:2u];
        [enc setBuffer:cb offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[NP_SORTED_IDX] offset:0u atIndex:4u];
        [enc setBuffer:grid offset:0u atIndex:5u];
        [enc setBuffer:c->es_tab offset:0u atIndex:6u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:7u];
        [enc setBytes:&sp length:sizeof sp atIndex:8u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 4u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
}

static void enc_write_summary(id<MTLComputeCommandEncoder> enc,
                              nufft_gpu_cache *c, BmNufftScratch *sc,
                              id<MTLBuffer> out_buf, size_t out_off,
                              uint32_t out_cpx, id<MTLBuffer> sum_buf,
                              size_t sum_off, uint32_t items, uint32_t g0,
                              uint32_t g1, uint32_t g2, int is_recon)
{
    if (sum_buf == nil) return;
    uint32_t n_pk = div_up(out_cpx, 256u);
    if (n_pk > 256u) n_pk = 256u;
    if (n_pk < 1u) n_pk = 1u;
    PeakP pp = {out_cpx, (uint32_t)(out_off >> 2), n_pk, 0u};
    [enc setComputePipelineState:c->pso[KN_PEAK_P1]];
    [enc setBuffer:out_buf offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[NP_PEAK_PARTS] offset:0u atIndex:1u];
    [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:2u];
    [enc setBytes:&pp length:sizeof pp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(n_pk, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    id<MTLBuffer> meta_b =
        (sc->_sh[NS_RC_META] != nil) ? sc->_sh[NS_RC_META] : sc->_sh[NS_STAT];
    SumP sp = {items, g0, g1, g2, (uint32_t)(sum_off >> 2),
               is_recon ? 1u : 0u, n_pk, 0u};
    [enc setComputePipelineState:c->pso[KN_WRITE_SUM]];
    [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:0u];
    [enc setBuffer:meta_b offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[NP_PEAK_PARTS] offset:0u atIndex:2u];
    [enc setBuffer:sum_buf offset:0u atIndex:3u];
    [enc setBytes:&sp length:sizeof sp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

// --- Core Type-1 Encoder (handles both shared & per-batch coords) ---
static void enc_type1_core(id<MTLComputeCommandEncoder> enc, nufft_gpu_cache *c,
                           BmNufftScratch *sc, uint32_t dim, id<MTLBuffer> xb,
                           size_t x_off, id<MTLBuffer> yb, size_t y_off,
                           id<MTLBuffer> zb, size_t z_off, id<MTLBuffer> cb,
                           size_t c_off, id<MTLBuffer> fb, size_t f_off,
                           id<MTLBuffer> ipx, id<MTLBuffer> ipy,
                           id<MTLBuffer> ipz, uint32_t m, uint32_t nx,
                           uint32_t ny, uint32_t nz, uint32_t nfx, uint32_t nfy,
                           uint32_t nfz, uint32_t w, uint32_t batch, int inv,
                           int fft_order, int pbc)
{
    id<MTLBuffer> ipy_b = (ipy != nil) ? ipy : ipx;
    id<MTLBuffer> ipz_b = (ipz != nil) ? ipz : ipx;
    const uint32_t n_groups = pbc ? batch : 1u;
    const uint32_t sub_b = pbc ? 1u : batch;
    const size_t grid_slice_bytes = (size_t)nx * ny * nz * 8u;

    for (uint32_t g = 0u; g < n_groups; g++) {
        const size_t xo = x_off + (pbc ? (size_t)g * m * 4u : 0u);
        const size_t yo = y_off + (pbc ? (size_t)g * m * 4u : 0u);
        const size_t zo = z_off + (pbc ? (size_t)g * m * 4u : 0u);
        const size_t co = c_off + (pbc ? (size_t)g * m * 8u : 0u);
        const size_t fo = f_off + (pbc ? (size_t)g * grid_slice_bytes : 0u);

        const int use_vblks = !(dim == 3u && w > 8u);
        enc_bin_particles(enc, c, sc, dim, xb, xo, yb, yo, zb, zo, m, nfx, nfy,
                          nfz, w, use_vblks);
        enc_spread_binned(enc, c, sc, dim, xb, xo, yb, yo, zb, zo, cb, co,
                          sc->_priv[NP_GRID_A], m, nfx, nfy, nfz, w, sub_b, 0);

        id<MTLBuffer> fft_out = sc->_priv[NP_GRID_A];
        uint32_t transposed = 0u;
        if (dim == 1u) {
            fft_out = enc_fft1d_any_out(enc, c, sc->_priv[NP_GRID_A],
                                        sc->_priv[NP_GRID_B], nfx, sub_b, inv);
        } else if (dim == 2u) {
            // Keep 2D FFT output transposed in NP_GRID_B; deconv_crop reads transposed!
            fft_out = enc_fft2d_out(enc, c, sc->_priv[NP_GRID_A],
                                    sc->_priv[NP_GRID_B], nfx, nfy, sub_b, inv,
                                    1);
            transposed = 1u;
        } else {
            enc_fft3d_inplace(enc, c, sc->_priv[NP_GRID_A], nfx, nfy, nfz,
                              sub_b, inv);
        }

        DeconvP dp = {nx, ny, nz, nfx, nfy, nfz, sub_b, fft_order ? 1u : 0u,
                      transposed, (uint32_t)(fo >> 2), dim, 0u};
        [enc setComputePipelineState:c->pso[KN_DECONV_CROP]];
        [enc setBuffer:fft_out offset:0u atIndex:0u];
        [enc setBuffer:ipx offset:0u atIndex:1u];
        [enc setBuffer:ipy_b offset:0u atIndex:2u];
        [enc setBuffer:ipz_b offset:0u atIndex:3u];
        [enc setBuffer:fb offset:0u atIndex:4u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:5u];
        [enc setBytes:&dp length:sizeof dp atIndex:6u];
        const uint32_t tgx = dim == 1u ? 256u : 16u;
        const uint32_t tgy = dim == 1u ? 1u : 16u;
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, tgx), div_up(ny, tgy),
                                              nz * sub_b)
            threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1u)];
    }
}

// --- Core Type-2 Grid Preparation + Gather Encoder ---
// If out_grid_buf != nil (used by B==1 HETERO M-split), writes final fine grid
// into out_grid_buf and gathers only [0, gather_m) when gather_m > 0.
static void enc_type2_core(id<MTLComputeCommandEncoder> enc, nufft_gpu_cache *c,
                           BmNufftScratch *sc, uint32_t dim, id<MTLBuffer> xb,
                           size_t x_off, id<MTLBuffer> yb, size_t y_off,
                           id<MTLBuffer> zb, size_t z_off, id<MTLBuffer> fb,
                           size_t f_off, id<MTLBuffer> cb, size_t c_off,
                           id<MTLBuffer> ipx, id<MTLBuffer> ipy,
                           id<MTLBuffer> ipz, uint32_t m_full,
                           uint32_t gather_m, uint32_t nx, uint32_t ny,
                           uint32_t nz, uint32_t nfx, uint32_t nfy,
                           uint32_t nfz, uint32_t w, uint32_t batch, int inv,
                           int fft_order, int pbc, id<MTLBuffer> shared_grid)
{
    id<MTLBuffer> y_bind = (yb != nil) ? yb : xb;
    id<MTLBuffer> z_bind = (zb != nil) ? zb : xb;
    id<MTLBuffer> ipy_b = (ipy != nil) ? ipy : ipx;
    id<MTLBuffer> ipz_b = (ipz != nil) ? ipz : ipx;
    const uint32_t n_groups = pbc ? batch : 1u;
    const uint32_t sub_b = pbc ? 1u : batch;
    const size_t f_slice_bytes = (size_t)nx * ny * nz * 8u;
    const uint64_t g_words = (uint64_t)sub_b * nfx * nfy * nfz * 2ull;
    const uint32_t wi = es_width_idx(w);

    for (uint32_t g = 0u; g < n_groups; g++) {
        const size_t xo = x_off + (pbc ? (size_t)g * m_full * 4u : 0u);
        const size_t yo = y_off + (pbc ? (size_t)g * m_full * 4u : 0u);
        const size_t zo = z_off + (pbc ? (size_t)g * m_full * 4u : 0u);
        const size_t fo = f_off + (pbc ? (size_t)g * f_slice_bytes : 0u);
        const size_t co = c_off + (pbc ? (size_t)g * m_full * 8u : 0u);

        id<MTLBuffer> grid_a =
            (shared_grid != nil) ? shared_grid : sc->_priv[NP_GRID_A];
        id<MTLBuffer> grid_b = sc->_priv[NP_GRID_B];

        const int bailey_sh = (dim == 1u && nfx > 4096u && shared_grid != nil);
        id<MTLBuffer> pad_dst = (dim == 2u || bailey_sh) ? grid_b : grid_a;
        enc_zero_u32(enc, c, pad_dst, 0u, (uint32_t)g_words);

        // For 2D: pad directly transposed into grid_b [nfx, nfy] -> FFT(nfy) ->
        // transpose to grid_a [nfy, nfx] -> FFT(nfx)! Saves 1 full transpose!
        DeconvP dp = {nx, ny, nz, nfx, nfy, nfz, sub_b, fft_order ? 1u : 0u,
                      (dim == 2u) ? 1u : 0u, (uint32_t)(fo >> 2), dim, 0u};
        [enc setComputePipelineState:c->pso[KN_PRE_DECONV_PAD]];
        [enc setBuffer:fb offset:0u atIndex:0u];
        [enc setBuffer:ipx offset:0u atIndex:1u];
        [enc setBuffer:ipy_b offset:0u atIndex:2u];
        [enc setBuffer:ipz_b offset:0u atIndex:3u];
        [enc setBuffer:pad_dst offset:0u atIndex:4u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:5u];
        [enc setBytes:&dp length:sizeof dp atIndex:6u];
        const uint32_t tgx = dim == 1u ? 256u : 16u;
        const uint32_t tgy = dim == 1u ? 1u : 16u;
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, tgx), div_up(ny, tgy),
                                              nz * sub_b)
            threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1u)];

        id<MTLBuffer> final_grid = grid_a;
        if (dim == 1u) {
            if (bailey_sh) {
                final_grid = enc_fft1d_any_out(enc, c, grid_b, shared_grid, nfx,
                                               sub_b, inv);
            } else {
                final_grid = enc_fft1d_any_out(enc, c, grid_a, grid_b, nfx,
                                               sub_b, inv);
            }
        } else if (dim == 2u) {
            enc_fft1d_rows(enc, c, grid_b, nfy, sub_b * nfx, inv, 0u, 1u, 1u,
                           1.0f);
            enc_transpose_2d(enc, c, grid_b, grid_a, nfx, nfy, sub_b);
            enc_fft1d_rows(enc, c, grid_a, nfx, sub_b * nfy, inv, 0u, 1u, 1u,
                           1.0f);
            final_grid = grid_a;
        } else {
            enc_fft3d_inplace(enc, c, grid_a, nfx, nfy, nfz, sub_b, inv);
            final_grid = grid_a;
        }

        if (gather_m == 0u) continue;
        // Bin-sort query points when 2D/3D fine grid > 8 MiB and M >= 65536
        const uint64_t g_bytes = (uint64_t)nfx * nfy * nfz * 8ull;
        const int use_sorted =
            (dim >= 2u && g_bytes > (8ull << 20) && gather_m >= 65536u &&
             shared_grid == nil);
        if (use_sorted) {
            enc_bin_particles(enc, c, sc, dim, xb, xo, yb, yo, zb, zo, gather_m,
                              nfx, nfy, nfz, w, 0);
        }
        id<MTLBuffer> sidx_b =
            use_sorted ? sc->_priv[NP_SORTED_IDX] : sc->_sh[NS_STAT];
        InterpP ip = {gather_m, m_full, nfx, nfy, nfz, w, c->es_deg[wi],
                      c->es_wpad[wi], c->es_off[wi], sub_b, dim,
                      use_sorted ? 1u : 0u, (uint32_t)(xo >> 2),
                      (uint32_t)(yo >> 2), (uint32_t)(zo >> 2),
                      (uint32_t)(co >> 2)};
        [enc setComputePipelineState:c->pso[KN_INTERP]];
        [enc setBuffer:final_grid offset:0u atIndex:0u];
        [enc setBuffer:xb offset:0u atIndex:1u];
        [enc setBuffer:y_bind offset:0u atIndex:2u];
        [enc setBuffer:z_bind offset:0u atIndex:3u];
        [enc setBuffer:sidx_b offset:0u atIndex:4u];
        [enc setBuffer:cb offset:0u atIndex:5u];
        [enc setBuffer:c->es_tab offset:0u atIndex:6u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:7u];
        [enc setBytes:&ip length:sizeof ip atIndex:8u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(gather_m, 128u), sub_b, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
}

// --- Core Type-3 Encoder (1D & 2D, 100% single-CB & private-buffer safe!) ---
static void enc_type3_core(id<MTLComputeCommandEncoder> enc, nufft_gpu_cache *c,
                           BmNufftScratch *sc, uint32_t dim, id<MTLBuffer> xb,
                           size_t x_off, id<MTLBuffer> yb, size_t y_off,
                           id<MTLBuffer> cb, size_t c_off, id<MTLBuffer> sxb,
                           size_t sx_off, id<MTLBuffer> syb, size_t sy_off,
                           id<MTLBuffer> fb, size_t f_off, id<MTLBuffer> ipx,
                           id<MTLBuffer> ipy, uint32_t m, uint32_t k,
                           uint32_t nfx, uint32_t nfy, uint32_t w,
                           uint32_t batch, bm_nufft_sign isign, int pbc)
{
    id<MTLBuffer> y_bind = (yb != nil) ? yb : xb;
    id<MTLBuffer> sy_bind = (syb != nil) ? syb : sxb;
    id<MTLBuffer> ipy_b = (ipy != nil) ? ipy : ipx;
    const uint32_t n_groups = pbc ? batch : 1u;
    const uint32_t sub_b = pbc ? 1u : batch;
    const int inv = (isign == BM_NUFFT_SIGN_POS) ? 1 : 0;
    const float sgn = (isign == BM_NUFFT_SIGN_POS) ? 1.0f : -1.0f;
    const uint32_t wi = es_width_idx(w);
    const uint32_t n_tgs = 64u;

    for (uint32_t g = 0u; g < n_groups; g++) {
        const size_t xo = x_off + (pbc ? (size_t)g * m * 4u : 0u);
        const size_t yo = y_off + (pbc ? (size_t)g * m * 4u : 0u);
        const size_t co = c_off + (pbc ? (size_t)g * m * 8u : 0u);
        const size_t sxo = sx_off + (pbc ? (size_t)g * k * 4u : 0u);
        const size_t syo = sy_off + (pbc ? (size_t)g * k * 4u : 0u);
        const size_t fo = f_off + (pbc ? (size_t)g * k * 8u : 0u);

        // 1. Reduce min/max for x, sx (and y, sy) on GPU (4 slots of n_tgs float2s)
        const size_t part_stride = (size_t)n_tgs * 8u;
        MinMaxP mpx = {m, (uint32_t)(xo >> 2), n_tgs, 0u};
        [enc setComputePipelineState:c->pso[KN_MINMAX_P1]];
        [enc setBuffer:xb offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_T3_PARTS] offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:2u];
        [enc setBytes:&mpx length:sizeof mpx atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        MinMaxP mpsx = {k, (uint32_t)(sxo >> 2), n_tgs, 0u};
        [enc setBuffer:sxb offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_T3_PARTS] offset:part_stride atIndex:1u];
        [enc setBytes:&mpsx length:sizeof mpsx atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (dim >= 2u) {
            MinMaxP mpy = {m, (uint32_t)(yo >> 2), n_tgs, 0u};
            [enc setBuffer:y_bind offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[NP_T3_PARTS] offset:2u * part_stride atIndex:1u];
            [enc setBytes:&mpy length:sizeof mpy atIndex:3u];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            MinMaxP mpsy = {k, (uint32_t)(syo >> 2), n_tgs, 0u};
            [enc setBuffer:sy_bind offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[NP_T3_PARTS] offset:3u * part_stride atIndex:1u];
            [enc setBytes:&mpsy length:sizeof mpsy atIndex:3u];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        T3MetaP tmp = {n_tgs, nfx, nfy, w, dim, 0u, 0u, 0u};
        [enc setComputePipelineState:c->pso[KN_T3_BUILD_META]];
        [enc setBuffer:sc->_priv[NP_T3_PARTS] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_T3_PARTS] offset:part_stride atIndex:1u];
        [enc setBuffer:sc->_priv[NP_T3_PARTS] offset:(dim >= 2u ? 2u * part_stride : 0u) atIndex:2u];
        [enc setBuffer:sc->_priv[NP_T3_PARTS] offset:(dim >= 2u ? 3u * part_stride : 0u) atIndex:3u];
        [enc setBuffer:sc->_priv[NP_T3_META] offset:0u atIndex:4u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:5u];
        [enc setBytes:&tmp length:sizeof tmp atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        // 2. Scale source coords & pre-modulate c -> x_sc, y_sc, c_mod
        id<MTLBuffer> ysc_b =
            (dim >= 2u) ? sc->_priv[NP_T3_YSC] : sc->_priv[NP_T3_XSC];
        T3PreP tpp = {m, nfx, nfy, sub_b, dim, (uint32_t)(xo >> 2),
                      (uint32_t)(yo >> 2), (uint32_t)(co >> 2), sgn, 0u, 0u, 0u};
        [enc setComputePipelineState:c->pso[KN_T3_PREP_SRC]];
        [enc setBuffer:xb offset:0u atIndex:0u];
        [enc setBuffer:y_bind offset:0u atIndex:1u];
        [enc setBuffer:cb offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[NP_T3_META] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[NP_T3_XSC] offset:0u atIndex:4u];
        [enc setBuffer:ysc_b offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[NP_T3_CMOD] offset:0u atIndex:6u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:7u];
        [enc setBytes:&tpp length:sizeof tpp atIndex:8u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // 3. Bin + Spread c_mod onto grid_a
        enc_bin_particles(enc, c, sc, dim, sc->_priv[NP_T3_XSC], 0u, ysc_b, 0u,
                          nil, 0u, m, nfx, nfy, 1u, w, 1);
        enc_spread_binned(enc, c, sc, dim, sc->_priv[NP_T3_XSC], 0u, ysc_b, 0u,
                          nil, 0u, sc->_priv[NP_T3_CMOD], 0u,
                          sc->_priv[NP_GRID_A], m, nfx, nfy, 1u, w, sub_b, 0);

        // 4. Pre-deconvolve active n1x (x n1y) modes on grid_a
        T3DeconvP tdp = {nfx, nfy, sub_b, dim};
        [enc setComputePipelineState:c->pso[KN_T3_PRE_DECONV]];
        [enc setBuffer:sc->_priv[NP_GRID_A] offset:0u atIndex:0u];
        [enc setBuffer:ipx offset:0u atIndex:1u];
        [enc setBuffer:ipy_b offset:0u atIndex:2u];
        [enc setBytes:&tdp length:sizeof tdp atIndex:3u];
        const uint32_t n1x = nfx >> 1, n1y = dim >= 2u ? (nfy >> 1) : 1u;
        const uint32_t tgx = dim == 1u ? 256u : 16u;
        const uint32_t tgy = dim == 1u ? 1u : 16u;
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n1x, tgx), div_up(n1y, tgy), sub_b)
            threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1u)];

        // 5. FFT of grid_a
        id<MTLBuffer> g_fft = sc->_priv[NP_GRID_A];
        if (dim == 1u) {
            g_fft = enc_fft1d_any_out(enc, c, sc->_priv[NP_GRID_A],
                                      sc->_priv[NP_GRID_B], nfx, sub_b, inv);
        } else {
            g_fft = enc_fft2d_out(enc, c, sc->_priv[NP_GRID_A],
                                  sc->_priv[NP_GRID_B], nfx, nfy, sub_b, inv, 0);
        }

        // 6. Interpolate at s'_k, continuous post-deconv, & post-modulate
        T3PostP pop = {k, nfx, nfy, w, c->es_deg[wi], c->es_wpad[wi],
                       c->es_off[wi], c->lut_off[wi], sub_b, dim,
                       (uint32_t)(sxo >> 2), (uint32_t)(syo >> 2),
                       (uint32_t)(fo >> 2), sgn, 0u, 0u};
        [enc setComputePipelineState:c->pso[KN_T3_INTERP_POST]];
        [enc setBuffer:g_fft offset:0u atIndex:0u];
        [enc setBuffer:sxb offset:0u atIndex:1u];
        [enc setBuffer:sy_bind offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[NP_T3_META] offset:0u atIndex:3u];
        [enc setBuffer:c->es_tab offset:0u atIndex:4u];
        [enc setBuffer:c->cont_lut offset:0u atIndex:5u];
        [enc setBuffer:fb offset:0u atIndex:6u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:7u];
        [enc setBytes:&pop length:sizeof pop atIndex:8u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(k, 128u), sub_b, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
}

// --- Core CZT Encoder (1-pass TG-SRAM <= 4096, fused Bailey > 4096) ---
static void enc_czt_core(id<MTLComputeCommandEncoder> enc, nufft_gpu_cache *c,
                         BmNufftScratch *sc, BmNufftCztEntry *cz,
                         id<MTLBuffer> xb, size_t x_off, id<MTLBuffer> yb,
                         size_t y_off, uint32_t n_in, uint32_t n_out,
                         uint32_t L, uint32_t batch)
{
    if (L <= 4096u) {
        const uint32_t tg = fft_tg_for(L);
        CztSmallP cp = {n_in, n_out, L, log2_u32(L), batch, tg,
                        tw_offset_for(L, 0), tw_offset_for(L, 1),
                        (uint32_t)(x_off >> 2), (uint32_t)(y_off >> 2),
                        1.0f / (float)L, 0u};
        [enc setComputePipelineState:c->pso[KN_CZT_SMALL]];
        [enc setBuffer:xb offset:0u atIndex:0u];
        [enc setBuffer:yb offset:0u atIndex:1u];
        [enc setBuffer:cz.preBuf offset:0u atIndex:2u];
        [enc setBuffer:cz.postBuf offset:0u atIndex:3u];
        [enc setBuffer:cz.hBuf offset:0u atIndex:4u];
        [enc setBuffer:c->tw_all offset:0u atIndex:5u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:6u];
        [enc setBytes:&cp length:sizeof cp atIndex:7u];
        [enc setThreadgroupMemoryLength:(size_t)L * 8u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        return;
    }
    uint32_t n1 = 1u, n2 = L;
    czt_bailey_factor(L, &n1, &n2);
    uint32_t xt = 2048u / n1;
    if (xt > 16u) xt = 16u;
    if (xt > n2) xt = n2;
    if (xt < 1u) xt = 1u;
    uint32_t tg1 = (n1 * xt) >> 2;
    if (tg1 > 256u) tg1 = 256u;
    if (tg1 < 64u) tg1 = 64u;
    const size_t sm1 = ((((size_t)xt * (size_t)(n1 + 1u) * 8u) + 15u) & ~(size_t)15u);
    const float ang_fwd = (float)(-2.0 * M_PI / (double)L);
    const float ang_inv = (float)(2.0 * M_PI / (double)L);

    // 1. Fused Coalesced Column-Tile Pre-Chirp + Fwd FFT(n1) + Bailey Twiddle -> NP_GRID_A
    CztColP fp = {n_in, n1, n2, log2_u32(n1), batch, xt, tg1,
                  tw_offset_for(n1, 0), (uint32_t)(x_off >> 2), ang_fwd,
                  L - 1u, 0u};
    [enc setComputePipelineState:c->pso[KN_CZT_PRE_TR]];
    [enc setBuffer:xb offset:0u atIndex:0u];
    [enc setBuffer:cz.preBuf offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[NP_GRID_A] offset:0u atIndex:2u];
    [enc setBuffer:c->tw_all offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:4u];
    [enc setBytes:&fp length:sizeof fp atIndex:5u];
    [enc setThreadgroupMemoryLength:sm1 atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(n2 / xt, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg1, 1u, 1u)];

    // 2. FUSED MIDDLE: Fwd FFT(n2) + Mul H_bailey/L + Inv FFT(n2) in-place on NP_GRID_A!
    const uint32_t tg2 = fft_tg_for(n2);
    CztMidP mp = {n1, n2, log2_u32(n2), batch, tg2, tw_offset_for(n2, 0),
                  tw_offset_for(n2, 1), 1.0f / (float)L};
    [enc setComputePipelineState:c->pso[KN_CZT_MID]];
    [enc setBuffer:sc->_priv[NP_GRID_A] offset:0u atIndex:0u];
    [enc setBuffer:cz.hBuf offset:0u atIndex:1u];
    [enc setBuffer:c->tw_all offset:0u atIndex:2u];
    [enc setBytes:&mp length:sizeof mp atIndex:3u];
    [enc setThreadgroupMemoryLength:(size_t)n2 * 8u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(batch * n1, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg2, 1u, 1u)];

    // 3. Fused Coalesced Column-Tile Inv Bailey Twiddle + Inv FFT(n1) + Post-Chirp Store!
    CztColP ip = {n_out, n1, n2, log2_u32(n1), batch, xt, tg1,
                  tw_offset_for(n1, 1), (uint32_t)(y_off >> 2), ang_inv,
                  L - 1u, 1u};
    [enc setComputePipelineState:c->pso[KN_CZT_POST]];
    [enc setBuffer:sc->_priv[NP_GRID_A] offset:0u atIndex:0u];
    [enc setBuffer:cz.postBuf offset:0u atIndex:1u];
    [enc setBuffer:yb offset:0u atIndex:2u];
    [enc setBuffer:c->tw_all offset:0u atIndex:3u];
    [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:4u];
    [enc setBytes:&ip length:sizeof ip atIndex:5u];
    [enc setThreadgroupMemoryLength:sm1 atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(n2 / xt, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg1, 1u, 1u)];
}

// --- Core Single-CB Pipe-Menon + Pruned/Fused Toeplitz CG-NUFFT 2D Recon ---
static void enc_recon_2d_core(
    id<MTLComputeCommandEncoder> enc, nufft_gpu_cache *c, BmNufftScratch *sc,
    id<MTLBuffer> xb, size_t x_off, id<MTLBuffer> yb, size_t y_off,
    id<MTLBuffer> ymb, size_t ym_off, id<MTLBuffer> winb, size_t win_off,
    id<MTLBuffer> xoutb, size_t xout_off, id<MTLBuffer> woutb, size_t wout_off,
    id<MTLBuffer> ipx, id<MTLBuffer> ipy, id<MTLBuffer> ip2x,
    id<MTLBuffer> ip2y, uint32_t m, uint32_t nx, uint32_t ny, uint32_t batch,
    bm_nufft_sign isign, uint32_t w_ker, uint32_t pm_iters, uint32_t cg_iters,
    float lambda, float cg_tol, int fft_order, int pbc, int fixed_iters)
{
    const uint32_t nfx = bm_nufft_fine_len(nx, w_ker);
    const uint32_t nfy = bm_nufft_fine_len(ny, w_ker);
    const uint32_t nf2x = bm_nufft_fine_len(2u * nx, w_ker);
    const uint32_t nf2y = bm_nufft_fine_len(2u * ny, w_ker);
    uint32_t px = next_pow2_u32(2u * nx);
    uint32_t py = next_pow2_u32(2u * ny);
    if (px < 16u) px = 16u;
    if (py < 16u) py = 16u;
    const uint32_t n_img = nx * ny;
    const uint32_t adj_inv = (isign == BM_NUFFT_SIGN_POS) ? 0u : 1u;
    const uint32_t wi = es_width_idx(w_ker);

    enc_zero_u32(enc, c, sc->_sh[NS_RC_META], 0u, 2u);

    const uint32_t n_groups = pbc ? batch : 1u;
    const uint32_t sub_b = pbc ? 1u : batch;
    uint32_t n_tgs_img = div_up(n_img * 2u, 256u);
    if (n_tgs_img > 128u) n_tgs_img = 128u;
    if (n_tgs_img < 1u) n_tgs_img = 1u;

    for (uint32_t g = 0u; g < n_groups; g++) {
        const size_t xo = x_off + (pbc ? (size_t)g * m * 4u : 0u);
        const size_t yo = y_off + (pbc ? (size_t)g * m * 4u : 0u);
        const size_t ymo = ym_off + (pbc ? (size_t)g * m * 8u : 0u);
        const size_t wio = win_off + (pbc ? (size_t)g * m * 4u : 0u);
        const size_t woo = wout_off + (pbc ? (size_t)g * m * 4u : 0u);

        // 1. Prepare / validate density weights w_buf (and Pipe-Menon if w_in == nil)
        id<MTLBuffer> win_bind = (winb != nil) ? winb : sc->_priv[NP_RC_W];
        id<MTLBuffer> wout_bind = (woutb != nil) ? woutb : sc->_priv[NP_RC_W];
        const int need_pm = (winb == nil && pm_iters > 0u);
        WValP wvp = {m, (uint32_t)(wio >> 2), (uint32_t)(woo >> 2),
                     (woutb != nil && !need_pm) ? 1u : 0u,
                     (winb == nil) ? 1u : 0u, 0u, 0u, 0u};
        [enc setComputePipelineState:c->pso[KN_W_PREP]];
        [enc setBuffer:win_bind offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_RC_W] offset:0u atIndex:1u];
        [enc setBuffer:wout_bind offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:3u];
        [enc setBytes:&wvp length:sizeof wvp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (need_pm) {
            // Bin particles ONCE for all Pipe-Menon iterations on (nfx, nfy)!
            enc_bin_particles(enc, c, sc, 2u, xb, xo, yb, yo, nil, 0u, m, nfx,
                              nfy, 1u, w_ker, 1);
            PmGatherP pgp = {m, nfx, nfy, w_ker, c->es_deg[wi], c->es_wpad[wi],
                             c->es_off[wi], (uint32_t)(xo >> 2),
                             (uint32_t)(yo >> 2), 0u, 0u, 0u};
            for (uint32_t it = 0u; it < pm_iters; it++) {
                enc_spread_binned(enc, c, sc, 2u, xb, xo, yb, yo, nil, 0u,
                                  sc->_priv[NP_RC_W], 0u, sc->_priv[NP_GRID_A],
                                  m, nfx, nfy, 1u, w_ker, 1u, 1);
                [enc setComputePipelineState:c->pso[KN_PM_GATHER_UPD]];
                [enc setBuffer:sc->_priv[NP_GRID_A] offset:0u atIndex:0u];
                [enc setBuffer:xb offset:0u atIndex:1u];
                [enc setBuffer:yb offset:0u atIndex:2u];
                [enc setBuffer:sc->_priv[NP_RC_W] offset:0u atIndex:3u];
                [enc setBuffer:c->es_tab offset:0u atIndex:4u];
                [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:5u];
                [enc setBytes:&pgp length:sizeof pgp atIndex:6u];
                [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 128u), 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
            if (woutb != nil) {
                WValP wcp = {m, 0u, (uint32_t)(woo >> 2), 1u, 0u, 0u, 0u, 0u};
                [enc setComputePipelineState:c->pso[KN_W_PREP]];
                [enc setBuffer:sc->_priv[NP_RC_W] offset:0u atIndex:0u];
                [enc setBuffer:sc->_priv[NP_RC_W] offset:0u atIndex:1u];
                [enc setBuffer:wout_bind offset:0u atIndex:2u];
                [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:3u];
                [enc setBytes:&wcp length:sizeof wcp atIndex:4u];
                [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 256u), 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
        }

        // 2. Build Toeplitz PSF kernel hat_T_T[px, py] via ONE 2D Type-1 on (2*nx, 2*ny)
        ScaleCP scw = {m, 0u, 1u, 1u};
        [enc setComputePipelineState:c->pso[KN_W_MUL_C]];
        [enc setBuffer:ymb offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_RC_W] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[NP_RC_WY] offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:3u];
        [enc setBytes:&scw length:sizeof scw atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        enc_type1_core(enc, c, sc, 2u, xb, xo, yb, yo, nil, 0u,
                       sc->_priv[NP_RC_WY], 0u, sc->_priv[NP_RC_PSF], 0u, ip2x,
                       ip2y, nil, m, 2u * nx, 2u * ny, 1u, nf2x, nf2y, 1u,
                       w_ker, 1u, (int)adj_inv, 0, 0);

        PsfEmbedP pep = {nx, ny, px, py};
        [enc setComputePipelineState:c->pso[KN_PSF_EMBED]];
        [enc setBuffer:sc->_priv[NP_RC_PSF] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_RC_CIRC] offset:0u atIndex:1u];
        [enc setBytes:&pep length:sizeof pep atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(px, 16u), div_up(py, 16u), 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        // Forward 2D FFT of circ -> transposed [px, py] in NP_GRID_B!
        id<MTLBuffer> t_fft =
            enc_fft2d_out(enc, c, sc->_priv[NP_RC_CIRC], sc->_priv[NP_GRID_B],
                          px, py, 1u, 0, 1);
        PsfExtractP pxp = {px, py, 1.0f / ((float)px * (float)py), 0u};
        [enc setComputePipelineState:c->pso[KN_PSF_EXTRACT_T]];
        [enc setBuffer:t_fft offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_RC_HATT] offset:0u atIndex:1u];
        [enc setBytes:&pxp length:sizeof pxp atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(px * py, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // 3. Compute RHS b_rhs[sub_b, ny, nx] = A^H (W y_meas) via ONE Type-1!
        ScaleCP scy = {m, (uint32_t)(ymo >> 2), sub_b, 0u};
        [enc setComputePipelineState:c->pso[KN_W_MUL_C]];
        [enc setBuffer:ymb offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[NP_RC_W] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[NP_RC_WY] offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:3u];
        [enc setBytes:&scy length:sizeof scy atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 256u), sub_b, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        enc_type1_core(enc, c, sc, 2u, xb, xo, yb, yo, nil, 0u,
                       sc->_priv[NP_RC_WY], 0u, sc->_priv[NP_RC_RHS], 0u, ipx,
                       ipy, nil, m, nx, ny, 1u, nfx, nfy, 1u, w_ker, sub_b,
                       (int)adj_inv, 0, 0);

        // 4. Pruned + Fused Toeplitz CG loop per batch item in this group
        const uint32_t tg_px = fft_tg_for(px);
        const uint32_t tg_py = fft_tg_for(py);
        const uint32_t n_tr1_x = div_up(px, 16u);
        const uint32_t n_tr1_y = div_up(ny, 16u);
        for (uint32_t sb = 0u; sb < sub_b; sb++) {
            const uint32_t global_b = pbc ? g : sb;
            // Zero indirect args before CG setup!
            enc_zero_u32(enc, c, sc->_priv[NP_IND_ARGS], 0u, 15u);

            CgInitP cip = {n_img, nx, ny, px, py, sb, n_tgs_img, cg_tol,
                           fixed_iters ? 1u : 0u, 0u, 0u, 0u};
            [enc setComputePipelineState:c->pso[KN_CG_MAX_P1]];
            [enc setBuffer:sc->_priv[NP_RC_RHS] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[NP_RC_RED] offset:0u atIndex:1u];
            [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:2u];
            [enc setBytes:&cip length:sizeof cip atIndex:3u];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs_img, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:c->pso[KN_CG_INIT_NORM]];
            [enc setBuffer:sc->_priv[NP_RC_RHS] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[NP_RC_RED] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[NP_RC_X] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[NP_RC_R] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[NP_RC_P] offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[NP_RC_RED] offset:n_tgs_img * 4u atIndex:5u];
            [enc setBuffer:sc->_priv[NP_RC_CTL] offset:0u atIndex:6u];
            [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:7u];
            [enc setBytes:&cip length:sizeof cip atIndex:8u];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs_img, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            CgArgsP cap = {n_tgs_img, ny, px, n_tr1_x, n_tr1_y, cg_tol,
                           fixed_iters ? 1u : 0u, 0u};
            [enc setComputePipelineState:c->pso[KN_CG_INIT_DONE]];
            [enc setBuffer:sc->_priv[NP_RC_RED] offset:n_tgs_img * 4u atIndex:0u];
            [enc setBuffer:sc->_priv[NP_RC_CTL] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[NP_IND_ARGS] offset:0u atIndex:2u];
            [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:3u];
            [enc setBytes:&cap length:sizeof cap atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

            ToepFftP tfx = {nx, ny, px, py, log2_u32(px), log2_u32(py), tg_px,
                            tw_offset_for(px, 0), tw_offset_for(px, 1), lambda,
                            0u, 0u};
            ToepFftP tfy = {nx, ny, px, py, log2_u32(px), log2_u32(py), tg_py,
                            tw_offset_for(py, 0), tw_offset_for(py, 1), lambda,
                            0u, 0u};
            TransP tr1p = {ny, px, 1u, 0u};
            TransP tr2p = {px, ny, 1u, 0u};

            for (uint32_t it = 0u; it < cg_iters; it++) {
                // Pass 1: Pruned Fwd Row-FFT(px) on ny rows
                [enc setComputePipelineState:c->pso[KN_TOEP_FWD_X]];
                [enc setBuffer:sc->_priv[NP_RC_P] offset:0u atIndex:0u];
                [enc setBuffer:sc->_priv[NP_RC_TMP] offset:0u atIndex:1u];
                [enc setBuffer:c->tw_all offset:0u atIndex:2u];
                [enc setBytes:&tfx length:sizeof tfx atIndex:3u];
                [enc setThreadgroupMemoryLength:(size_t)px * 8u atIndex:0u];
                [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[NP_IND_ARGS]
                                       indirectBufferOffset:0u
                                      threadsPerThreadgroup:MTLSizeMake(tg_px, 1u, 1u)];

                // Pass 2: Half-size Transpose [ny, px] -> [px, ny]
                [enc setComputePipelineState:c->pso[KN_TRANSPOSE_2D]];
                [enc setBuffer:sc->_priv[NP_RC_TMP] offset:0u atIndex:0u];
                [enc setBuffer:sc->_priv[NP_RC_TMPT] offset:0u atIndex:1u];
                [enc setBytes:&tr1p length:sizeof tr1p atIndex:2u];
                [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[NP_IND_ARGS]
                                       indirectBufferOffset:12u
                                      threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

                // Pass 3: FUSED Y-Col Fwd FFT(py) + Mul hat_T_T + Inv FFT(py) + Crop ny!
                [enc setComputePipelineState:c->pso[KN_TOEP_FUSED_Y]];
                [enc setBuffer:sc->_priv[NP_RC_TMPT] offset:0u atIndex:0u];
                [enc setBuffer:sc->_priv[NP_RC_HATT] offset:0u atIndex:1u];
                [enc setBuffer:c->tw_all offset:0u atIndex:2u];
                [enc setBytes:&tfy length:sizeof tfy atIndex:3u];
                [enc setThreadgroupMemoryLength:(size_t)py * 8u atIndex:0u];
                [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[NP_IND_ARGS]
                                       indirectBufferOffset:24u
                                      threadsPerThreadgroup:MTLSizeMake(tg_py, 1u, 1u)];

                // Pass 4: Half-size Transpose [px, ny] -> [ny, px]
                [enc setComputePipelineState:c->pso[KN_TRANSPOSE_2D]];
                [enc setBuffer:sc->_priv[NP_RC_TMPT] offset:0u atIndex:0u];
                [enc setBuffer:sc->_priv[NP_RC_TMP] offset:0u atIndex:1u];
                [enc setBytes:&tr2p length:sizeof tr2p atIndex:2u];
                [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[NP_IND_ARGS]
                                       indirectBufferOffset:36u
                                      threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

                // Pass 5: Inv Row-FFT(px) + Crop nx + q = Z + lam*p + <p, q>
                [enc setComputePipelineState:c->pso[KN_TOEP_INV_X_DOT]];
                [enc setBuffer:sc->_priv[NP_RC_TMP] offset:0u atIndex:0u];
                [enc setBuffer:sc->_priv[NP_RC_P] offset:0u atIndex:1u];
                [enc setBuffer:sc->_priv[NP_RC_Q] offset:0u atIndex:2u];
                [enc setBuffer:sc->_priv[NP_RC_RED] offset:0u atIndex:3u];
                [enc setBuffer:c->tw_all offset:0u atIndex:4u];
                [enc setBytes:&tfx length:sizeof tfx atIndex:5u];
                [enc setThreadgroupMemoryLength:(size_t)px * 8u atIndex:0u];
                [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[NP_IND_ARGS]
                                       indirectBufferOffset:0u
                                      threadsPerThreadgroup:MTLSizeMake(tg_px, 1u, 1u)];

                // Pass 6: AXPY x/r + ||r||^2 partial
                CgStepP csp = {n_img, ny, n_tgs_img, it, cg_tol,
                               fixed_iters ? 1u : 0u, px, n_tr1_x, n_tr1_y, 0u,
                               0u, 0u};
                [enc setComputePipelineState:c->pso[KN_CG_AXPY_DOT]];
                [enc setBuffer:sc->_priv[NP_RC_RED] offset:0u atIndex:0u];
                [enc setBuffer:sc->_priv[NP_RC_X] offset:0u atIndex:1u];
                [enc setBuffer:sc->_priv[NP_RC_R] offset:0u atIndex:2u];
                [enc setBuffer:sc->_priv[NP_RC_P] offset:0u atIndex:3u];
                [enc setBuffer:sc->_priv[NP_RC_Q] offset:0u atIndex:4u];
                [enc setBuffer:sc->_priv[NP_RC_RED] offset:ny * 4u atIndex:5u];
                [enc setBuffer:sc->_priv[NP_RC_CTL] offset:0u atIndex:6u];
                [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:7u];
                [enc setBytes:&csp length:sizeof csp atIndex:8u];
                [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[NP_IND_ARGS]
                                       indirectBufferOffset:48u
                                      threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                // Pass 7: Ping-pong beta + p update + convergence check
                [enc setComputePipelineState:c->pso[KN_CG_P_UPD]];
                [enc setBuffer:sc->_priv[NP_RC_RED] offset:ny * 4u atIndex:0u];
                [enc setBuffer:sc->_priv[NP_RC_R] offset:0u atIndex:1u];
                [enc setBuffer:sc->_priv[NP_RC_P] offset:0u atIndex:2u];
                [enc setBuffer:sc->_priv[NP_RC_CTL] offset:0u atIndex:3u];
                [enc setBuffer:sc->_priv[NP_IND_ARGS] offset:0u atIndex:4u];
                [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:5u];
                [enc setBytes:&csp length:sizeof csp atIndex:6u];
                [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[NP_IND_ARGS]
                                       indirectBufferOffset:48u
                                      threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }

            // 5. Finalize: rescale x_out = x_cg * sc (+ fft_order shift if set)
            ReconFinP rfp = {nx, ny, global_b, (uint32_t)(xout_off >> 2),
                             fft_order ? 1u : 0u, 0u, 0u, 0u};
            [enc setComputePipelineState:c->pso[KN_RECON_FIN]];
            [enc setBuffer:sc->_priv[NP_RC_X] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[NP_RC_CTL] offset:0u atIndex:1u];
            [enc setBuffer:xoutb offset:0u atIndex:2u];
            [enc setBuffer:sc->_sh[NS_RC_META] offset:0u atIndex:3u];
            [enc setBuffer:sc->_sh[NS_STAT] offset:0u atIndex:4u];
            [enc setBytes:&rfp length:sizeof rfp atIndex:5u];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, 16u), div_up(ny, 16u), 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-Encoder Scratch Need Calculators
// ---------------------------------------------------------------------------

static void add_type1_need(nufft_need *nd, uint32_t dim, uint32_t m,
                           uint32_t nfx, uint32_t nfy, uint32_t nfz, uint32_t w,
                           uint32_t batch, int pbc, int want_sum)
{
    need_max(&nd->sh[NS_STAT], 64ull);
    const uint32_t sub_b = pbc ? 1u : batch;
    const uint64_t g_bytes = (uint64_t)sub_b * nfx * nfy * nfz * 8ull;
    need_max(&nd->priv[NP_GRID_A], g_bytes);
    if ((dim == 1u && nfx > 4096u) || dim == 2u) {
        need_max(&nd->priv[NP_GRID_B], g_bytes);
    }
    add_bin_need(nd, dim, m, nfx, nfy, nfz, w);
    if (want_sum) need_max(&nd->priv[NP_PEAK_PARTS], 256ull * 4ull);
}

static void add_type2_need(nufft_need *nd, uint32_t dim, uint32_t m,
                           uint32_t nfx, uint32_t nfy, uint32_t nfz, uint32_t w,
                           uint32_t batch, int pbc, int shared_grid,
                           int want_sum)
{
    need_max(&nd->sh[NS_STAT], 64ull);
    const uint32_t sub_b = pbc ? 1u : batch;
    const uint64_t g_bytes = (uint64_t)sub_b * nfx * nfy * nfz * 8ull;
    if (shared_grid) {
        need_max(&nd->sh[NS_SHARED_GRID], g_bytes);
    } else {
        need_max(&nd->priv[NP_GRID_A], g_bytes);
    }
    if ((dim == 1u && nfx > 4096u) || dim == 2u) {
        need_max(&nd->priv[NP_GRID_B], g_bytes);
    }
    if (dim >= 2u && (uint64_t)nfx * nfy * nfz * 8ull > (8ull << 20) &&
        m >= 65536u && !shared_grid) {
        add_bin_need(nd, dim, m, nfx, nfy, nfz, w);
    }
    if (want_sum) need_max(&nd->priv[NP_PEAK_PARTS], 256ull * 4ull);
}

static void add_type3_need(nufft_need *nd, uint32_t dim, uint32_t m,
                           uint32_t nfx, uint32_t nfy, uint32_t w,
                           uint32_t batch, int pbc, int want_sum)
{
    need_max(&nd->sh[NS_STAT], 64ull);
    const uint32_t sub_b = pbc ? 1u : batch;
    const uint64_t g_bytes = (uint64_t)sub_b * nfx * nfy * 8ull;
    need_max(&nd->priv[NP_GRID_A], g_bytes);
    if ((dim == 1u && nfx > 4096u) || dim == 2u) {
        need_max(&nd->priv[NP_GRID_B], g_bytes);
    }
    add_bin_need(nd, dim, m, nfx, nfy, 1u, w);
    need_max(&nd->priv[NP_T3_PARTS], 4ull * 64ull * 8ull);
    need_max(&nd->priv[NP_T3_META], 64ull);
    need_max(&nd->priv[NP_T3_XSC], (uint64_t)m * 4ull);
    if (dim >= 2u) need_max(&nd->priv[NP_T3_YSC], (uint64_t)m * 4ull);
    need_max(&nd->priv[NP_T3_CMOD], (uint64_t)sub_b * m * 8ull);
    if (want_sum) need_max(&nd->priv[NP_PEAK_PARTS], 256ull * 4ull);
}

static void add_czt_need(nufft_need *nd, uint32_t L, uint32_t batch,
                         int want_sum)
{
    need_max(&nd->sh[NS_STAT], 64ull);
    if (L > 4096u) {
        const uint64_t bytes = (uint64_t)batch * L * 8ull;
        need_max(&nd->priv[NP_GRID_A], bytes);
    }
    if (want_sum) need_max(&nd->priv[NP_PEAK_PARTS], 256ull * 4ull);
}

static void add_recon_need(nufft_need *nd, uint32_t m, uint32_t nx, uint32_t ny,
                           uint32_t w_ker, uint32_t batch, int pbc,
                           int want_sum)
{
    need_max(&nd->sh[NS_STAT], 64ull);
    const uint32_t sub_b = pbc ? 1u : batch;
    const uint32_t nfx = bm_nufft_fine_len(nx, w_ker);
    const uint32_t nfy = bm_nufft_fine_len(ny, w_ker);
    const uint32_t nf2x = bm_nufft_fine_len(2u * nx, w_ker);
    const uint32_t nf2y = bm_nufft_fine_len(2u * ny, w_ker);
    uint32_t px = next_pow2_u32(2u * nx);
    uint32_t py = next_pow2_u32(2u * ny);
    if (px < 16u) px = 16u;
    if (py < 16u) py = 16u;

    add_type1_need(nd, 2u, m, nf2x, nf2y, 1u, w_ker, 1u, 0, 0);
    add_type1_need(nd, 2u, m, nfx, nfy, 1u, w_ker, sub_b, 0, 0);
    need_max(&nd->priv[NP_GRID_B], (uint64_t)px * py * 8ull);
    need_max(&nd->priv[NP_IND_ARGS], 64ull);
    need_max(&nd->priv[NP_RC_W], (uint64_t)m * 4ull);
    need_max(&nd->priv[NP_RC_WY], (uint64_t)sub_b * m * 8ull);
    need_max(&nd->priv[NP_RC_PSF], (uint64_t)(2u * nx) * (2u * ny) * 8ull);
    need_max(&nd->priv[NP_RC_CIRC], (uint64_t)px * py * 8ull);
    need_max(&nd->priv[NP_RC_HATT], (uint64_t)px * py * 4ull);
    const uint64_t img_b = (uint64_t)nx * ny * 8ull;
    need_max(&nd->priv[NP_RC_RHS], (uint64_t)sub_b * img_b);
    need_max(&nd->priv[NP_RC_X], img_b);
    need_max(&nd->priv[NP_RC_R], img_b);
    need_max(&nd->priv[NP_RC_P], img_b);
    need_max(&nd->priv[NP_RC_Q], img_b);
    need_max(&nd->priv[NP_RC_TMP], (uint64_t)ny * px * 8ull);
    need_max(&nd->priv[NP_RC_TMPT], (uint64_t)px * ny * 8ull);
    need_max(&nd->priv[NP_RC_RED], (uint64_t)(ny + 256u) * 4ull);
    need_max(&nd->priv[NP_RC_CTL], 64ull);
    need_max(&nd->sh[NS_RC_META], 64ull);
    if (want_sum) need_max(&nd->priv[NP_PEAK_PARTS], 256ull * 4ull);
}

// ---------------------------------------------------------------------------
// Engine Lifecycle, Adaptive HETERO Calibration, & Composable _encode APIs
// ---------------------------------------------------------------------------

enum {
    NOP_T1_1D = 0,
    NOP_T1_2D,
    NOP_T1_3D,
    NOP_T2_1D,
    NOP_T2_2D,
    NOP_T2_3D,
    NOP_T2_MSPLIT,
    NOP_T3_1D,
    NOP_T3_2D,
    NOP_CZT,
    NOP_RECON,
    NOP_COUNT
};

typedef struct nufft_hetero_state {
    uint64_t key;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_frac;
    uint32_t calls;
    uint32_t recal;
} nufft_hetero_state;

struct bm_gpu_nufft {
    bm_nufft_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    nufft_gpu_cache *cache;
    BmNufftScratch *sync_scratch;
    BmNufftScratchPool *encode_pool;
    float user_split_frac;
    nufft_hetero_state hetero[NOP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_nufft_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static nufft_gpu_cache *lazy_cache_build(bm_gpu_nufft *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    nufft_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_nufft_build_lock);
    if (c->cache == NULL) {
        nufft_gpu_cache *built = get_nufft_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    nufft_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_nufft_build_lock);
    return out;
}

static nufft_gpu_cache *lazy_cache_get(const bm_gpu_nufft *ctx_in)
{
    return lazy_cache_build((bm_gpu_nufft *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_nufft *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + NUFFT_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_nufft *eng,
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

static bm_status decode_stat_word(uint32_t fl)
{
    if ((fl & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((fl & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static bm_status merge_status(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    if (a != BM_OK) return a;
    return b;
}

static void nufft_update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * NUFFT_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = NUFFT_HETERO_RATE_ALPHA * cur +
                (1.0 - NUFFT_HETERO_RATE_ALPHA) * (*slot);
    }
}

static void nufft_update_launch(double *slot, uint64_t ns)
{
    if (ns > NUFFT_HETERO_OH_CAP_NS) ns = NUFFT_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_nufft *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const nufft_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < NUFFT_HETERO_CAL_CALLS ||
            tr->calls == 8u || tr->calls == 16u || tr->calls == 32u ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_nufft *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    nufft_hetero_state *tr = &eng->hetero[op];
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
                tr->gpu_frac = NUFFT_HETERO_MIN_FRAC;
                return NUFFT_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < NUFFT_HETERO_MIN_FRAC) f = NUFFT_HETERO_MIN_FRAC;
        if (f > NUFFT_HETERO_MAX_FRAC) f = NUFFT_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= NUFFT_HETERO_HYSTERESIS) tr->gpu_frac = f;
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static void hetero_record(bm_gpu_nufft *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    nufft_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        nufft_update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        nufft_update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) {
            nufft_update_launch(&tr->gpu_launch_ns, launch_ns);
        } else if (tr->gpu_launch_ns <= 0.0) {
            tr->gpu_launch_ns = 50000.0;
        }
    }
    tr->calls++;
    tr->recal = ((tr->calls & (NUFFT_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
}

static void hetero_tick_fallback(bm_gpu_nufft *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return;
    nufft_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->recal = ((tr->calls & (NUFFT_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
}

static int hetero_pick_fallback(bm_gpu_nufft *eng, int op, uint64_t key,
                                double total_work, uint32_t total_items,
                                uint32_t split)
{
    if (eng->user_split_frac > 0.0f || split == 0u || split >= total_items) {
        return 0;
    }
    const nufft_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key || tr->calls < NUFFT_HETERO_CAL_CALLS ||
        tr->recal != 0u || tr->gpu_rate <= 0.0 || tr->cpu_rate <= 0.0) {
        return 0;
    }
    const double t_gpu_only = total_work / tr->gpu_rate + tr->gpu_launch_ns;
    const double t_cpu_only = total_work / tr->cpu_rate;
    const double fg = (double)split / (double)total_items;
    const double fc = (double)(total_items - split) / (double)total_items;
    const double t_sp_gpu = (fg * total_work) / tr->gpu_rate + tr->gpu_launch_ns;
    const double t_sp_cpu = (fc * total_work) / tr->cpu_rate;
    const double t_split = t_sp_gpu > t_sp_cpu ? t_sp_gpu : t_sp_cpu;
    const double t_best = t_gpu_only < t_cpu_only ? t_gpu_only : t_cpu_only;
    if (t_best < t_split * 0.99) {
        return (t_cpu_only < t_gpu_only) ? 2 : 1;
    }
    return 0;
}

static int hetero_prefer_gpu_only(bm_gpu_nufft *eng, int op, uint64_t key,
                                  double total_work, uint32_t total_items,
                                  uint32_t split)
{
    return hetero_pick_fallback(eng, op, key, total_work, total_items, split) == 1
               ? 1
               : 0;
}

// Strict 128-byte cache-line-disjoint split count in [1, total - 1] across up
// to 2 simultaneous output buffers. Returns 0 if no aligned split exists.
static uint32_t align_hetero_split_multi(uint32_t total, double frac,
                                         int n_outs, const size_t *offs,
                                         const uint64_t *rows)
{
    if (total < 2u || n_outs <= 0) return 0u;
    uint64_t step = 1ull;
    for (int k = 0; k < n_outs; k++) {
        if (rows[k] == 0ull) continue;
        const uint64_t sk = cacheline_step_u64(rows[k]);
        if (sk > step) step = sk;
    }
    uint64_t rem = UINT64_MAX;
    for (uint64_t r = 0ull; r < step; r++) {
        int ok = 1;
        for (int k = 0; k < n_outs; k++) {
            if (rows[k] == 0ull) continue;
            if (((offs[k] + r * rows[k]) & 127ull) != 0ull) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            rem = r;
            break;
        }
    }
    if (rem == UINT64_MAX) return 0u;
    const uint64_t min_v = (rem == 0ull) ? step : rem;
    if (min_v >= (uint64_t)total) return 0u;
    const uint64_t max_v =
        rem + ((((uint64_t)total - 1ull) - rem) / step) * step;
    if (max_v < min_v) return 0u;
    int64_t target = llround(frac * (double)total);
    if (target <= (int64_t)min_v) return (uint32_t)min_v;
    if (target >= (int64_t)max_v) return (uint32_t)max_v;
    uint64_t k = ((uint64_t)target - rem + (step >> 1)) / step;
    uint64_t g = rem + k * step;
    if (g < min_v) g = min_v;
    if (g > max_v) g = max_v;
    return (uint32_t)g;
}

static bm_nufft_mode resolve_mode(bm_gpu_nufft *eng, int any_priv,
                                  uint64_t work, uint64_t min_gpu_work)
{
    if (eng->mode == BM_NUFFT_CPU) return BM_NUFFT_CPU;
    if (eng->mode == BM_NUFFT_GPU) return BM_NUFFT_GPU;
    if (eng->mode == BM_NUFFT_HETERO) return BM_NUFFT_HETERO;
    if (any_priv) return BM_NUFFT_GPU;
    if (work < min_gpu_work) return BM_NUFFT_CPU;
    return BM_NUFFT_GPU;
}

// Host overflow-free complex output peak computation for shared info != NULL
static double host_peak_c32(const float *buf, size_t n_cpx)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n_cpx; i++) {
        const double ar = fabs((double)buf[2u * i]);
        const double ai = fabs((double)buf[2u * i + 1u]);
        const double m = ar > ai ? ar : ai;
        if (m > mx) mx = m;
    }
    if (mx == 0.0) return 0.0;
    double best = 0.0;
    for (size_t i = 0u; i < n_cpx; i++) {
        const double rx = (double)buf[2u * i] / mx;
        const double ry = (double)buf[2u * i + 1u] / mx;
        const double s2 = rx * rx + ry * ry;
        if (s2 > best) best = s2;
    }
    return mx * sqrt(best);
}

bm_status bm_gpu_nufft_create(void *device, void *queue, bm_nufft_mode mode,
                              bm_gpu_nufft **out, char *message,
                              size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_nufft_create args");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "queue.device does not match device");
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
        BmNufftScratch *sync_sc = [[BmNufftScratch alloc] init];
        BmNufftScratchPool *pool = [[BmNufftScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_nufft *eng = (bm_gpu_nufft *)calloc(1u, sizeof(bm_gpu_nufft));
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
    if (mode != BM_NUFFT_CPU && mode != BM_NUFFT_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_nufft_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_nufft_free(bm_gpu_nufft *ctx)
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

bm_status bm_gpu_nufft_set_split(bm_gpu_nufft *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

static bm_status check_optional_summary(bm_nufft_buf summary)
{
    if (summary.buf == NULL) return BM_OK;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(sb, summary.off, NUFFT_SUM_BYTES)) return BM_ERR_ARG;
    return BM_OK;
}

static bm_status check_summary_disjoint(bm_nufft_buf summary, id<MTLBuffer> b,
                                        size_t off, size_t len)
{
    if (summary.buf == NULL || b == nil) return BM_OK;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
    if (bufs_overlap(sb, summary.off, NUFFT_SUM_BYTES, b, off, len)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Composable Zero-Wait Single-CB _encode APIs (All 10 Ops, 100% Pre-Allocated)
// ---------------------------------------------------------------------------

static bm_status gpu_type12_encode_common(
    int is_type2, uint32_t dim, bm_gpu_nufft *ctx, void *cb, bm_nufft_buf x,
    bm_nufft_buf y, bm_nufft_buf z, bm_nufft_buf in_b, uint32_t m, uint32_t nx,
    uint32_t ny, uint32_t nz, uint32_t batch, bm_nufft_sign isign,
    bm_nufft_buf out_b, const bm_nufft_params *params, bm_nufft_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || x.buf == NULL ||
        (dim >= 2u && y.buf == NULL) || (dim >= 3u && z.buf == NULL) ||
        in_b.buf == NULL || out_b.buf == NULL || m == 0u || nx == 0u ||
        (dim >= 2u && ny == 0u) || (dim >= 3u && nz == 0u) || batch == 0u ||
        !valid_sign(isign)) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed =
        BM_NUFFT_FLAG_FFT_ORDER | BM_NUFFT_FLAG_PER_BATCH_COORDS;
    bm_status pst = bm_nufft_params_check(params, allowed, 0);
    if (pst != BM_OK) return pst;
    if (m > BM_NUFFT_MAX_POINTS || batch > BM_NUFFT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    if (dim == 1u && nx > BM_NUFFT_MAX_1D) return BM_ERR_RANGE;
    if (dim == 2u && (nx > BM_NUFFT_MAX_2D || ny > BM_NUFFT_MAX_2D)) {
        return BM_ERR_RANGE;
    }
    if (dim == 3u &&
        (nx > BM_NUFFT_MAX_3D || ny > BM_NUFFT_MAX_3D || nz > BM_NUFFT_MAX_3D)) {
        return BM_ERR_RANGE;
    }
    const uint32_t w =
        resolve_width(params != NULL ? params->kernel_width : 0u);
    const uint32_t flags = params != NULL ? params->flags : 0u;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    const int fft_order = (flags & BM_NUFFT_FLAG_FFT_ORDER) != 0u;
    const int inv = (isign == BM_NUFFT_SIGN_POS) ? 1 : 0;
    const uint32_t nfx = bm_nufft_fine_len(nx, w);
    const uint32_t nfy = dim >= 2u ? bm_nufft_fine_len(ny, w) : 1u;
    const uint32_t nfz = dim >= 3u ? bm_nufft_fine_len(nz, w) : 1u;
    if (nfx == 0u || (dim >= 2u && nfy == 0u) || (dim >= 3u && nfz == 0u)) {
        return BM_ERR_RANGE;
    }

    uint64_t g_elems = 0ull, m_bytes = 0ull, g_bytes = 0ull, c_bytes = 0ull;
    if (mul_u64_ovf((uint64_t)nx, (uint64_t)ny, &g_elems) ||
        mul_u64_ovf(g_elems, (uint64_t)nz, &g_elems) ||
        mul_u64_ovf((uint64_t)batch * m, 8ull, &m_bytes) ||
        mul_u64_ovf((uint64_t)batch * g_elems, 8ull, &g_bytes) ||
        mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * m, 4ull, &c_bytes) ||
        m_bytes > BM_NUFFT_MAX_BYTES || g_bytes > BM_NUFFT_MAX_BYTES ||
        c_bytes > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    const size_t in_bytes = (size_t)(is_type2 ? g_bytes : m_bytes);
    const size_t out_bytes = (size_t)(is_type2 ? m_bytes : g_bytes);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)cb;
        if (cmd.device != ctx->dev || cmd.commandQueue != ctx->queue) return BM_ERR_ARG;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x.buf;
        id<MTLBuffer> yb = dim >= 2u ? (__bridge id<MTLBuffer>)y.buf : nil;
        id<MTLBuffer> zb = dim >= 3u ? (__bridge id<MTLBuffer>)z.buf : nil;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_b.buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_b.buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(xb, x.off, (size_t)c_bytes) ||
            (dim >= 2u && !check_range(yb, y.off, (size_t)c_bytes)) ||
            (dim >= 3u && !check_range(zb, z.off, (size_t)c_bytes)) ||
            !check_range(ib, in_b.off, in_bytes) ||
            !check_range(ob, out_b.off, out_bytes) ||
            check_optional_summary(summary) != BM_OK) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(ob, out_b.off, out_bytes, ib, in_b.off, in_bytes) ||
            bufs_overlap(ob, out_b.off, out_bytes, xb, x.off, (size_t)c_bytes) ||
            (dim >= 2u &&
             bufs_overlap(ob, out_b.off, out_bytes, yb, y.off, (size_t)c_bytes)) ||
            (dim >= 3u &&
             bufs_overlap(ob, out_b.off, out_bytes, zb, z.off, (size_t)c_bytes)) ||
            check_summary_disjoint(summary, xb, x.off, (size_t)c_bytes) != BM_OK ||
            (dim >= 2u &&
             check_summary_disjoint(summary, yb, y.off, (size_t)c_bytes) != BM_OK) ||
            (dim >= 3u &&
             check_summary_disjoint(summary, zb, z.off, (size_t)c_bytes) != BM_OK) ||
            check_summary_disjoint(summary, ib, in_b.off, in_bytes) != BM_OK ||
            check_summary_disjoint(summary, ob, out_b.off, out_bytes) != BM_OK) {
            return BM_ERR_ARG;
        }

        // Pre-allocate ALL cached deconv buffers & scratch BEFORE encoder!
        id<MTLBuffer> ipx = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, nx, nfx, w, fft_order);
        id<MTLBuffer> ipy = dim >= 2u ? get_deconv_buf(lazy_cache_get(ctx), ctx->dev, ny, nfy, w, fft_order) : nil;
        id<MTLBuffer> ipz = dim >= 3u ? get_deconv_buf(lazy_cache_get(ctx), ctx->dev, nz, nfz, w, fft_order) : nil;
        if (ipx == nil || (dim >= 2u && ipy == nil) || (dim >= 3u && ipz == nil)) {
            return BM_ERR_METAL;
        }
        nufft_need nd;
        memset(&nd, 0, sizeof nd);
        if (!is_type2) {
            add_type1_need(&nd, dim, m, nfx, nfy, nfz, w, batch, pbc, sb != nil);
        } else {
            add_type2_need(&nd, dim, m, nfx, nfy, nfz, w, batch, pbc, 0, sb != nil);
        }
        BmNufftScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !sc_prepare(sc, ctx->dev, &nd)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_sh[NS_STAT], 0u, 1u);
        if (!is_type2) {
            enc_type1_core(enc, lazy_cache_get(ctx), sc, dim, xb, x.off, yb, y.off, zb,
                           z.off, ib, in_b.off, ob, out_b.off, ipx, ipy, ipz, m,
                           nx, ny, nz, nfx, nfy, nfz, w, batch, inv, fft_order,
                           pbc);
        } else {
            enc_type2_core(enc, lazy_cache_get(ctx), sc, dim, xb, x.off, yb, y.off, zb,
                           z.off, ib, in_b.off, ob, out_b.off, ipx, ipy, ipz, m,
                           m, nx, ny, nz, nfx, nfy, nfz, w, batch, inv,
                           fft_order, pbc, nil);
        }
        enc_write_summary(enc, lazy_cache_get(ctx), sc, ob, out_b.off,
                          (uint32_t)(out_bytes / 8u), sb, summary.off, batch,
                          nfx, nfy, nfz, 0);
        [enc endEncoding];
        sc.doneSig++;
        [cmd encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_nufft_type1_1d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf c,
                                           uint32_t m, uint32_t nx,
                                           uint32_t batch, bm_nufft_sign isign,
                                           bm_nufft_buf f_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary)
{
    bm_nufft_buf nil_b = {NULL, 0u};
    return gpu_type12_encode_common(0, 1u, ctx, cb, x, nil_b, nil_b, c, m, nx,
                                    1u, 1u, batch, isign, f_out, params,
                                    summary);
}

bm_status bm_gpu_nufft_type1_2d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf y,
                                           bm_nufft_buf c, uint32_t m,
                                           uint32_t nx, uint32_t ny,
                                           uint32_t batch, bm_nufft_sign isign,
                                           bm_nufft_buf f_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary)
{
    bm_nufft_buf nil_b = {NULL, 0u};
    return gpu_type12_encode_common(0, 2u, ctx, cb, x, y, nil_b, c, m, nx, ny,
                                    1u, batch, isign, f_out, params, summary);
}

bm_status bm_gpu_nufft_type1_3d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf y,
                                           bm_nufft_buf z, bm_nufft_buf c,
                                           uint32_t m, uint32_t nx, uint32_t ny,
                                           uint32_t nz, uint32_t batch,
                                           bm_nufft_sign isign,
                                           bm_nufft_buf f_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary)
{
    return gpu_type12_encode_common(0, 3u, ctx, cb, x, y, z, c, m, nx, ny, nz,
                                    batch, isign, f_out, params, summary);
}

bm_status bm_gpu_nufft_type2_1d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf f,
                                           uint32_t m, uint32_t nx,
                                           uint32_t batch, bm_nufft_sign isign,
                                           bm_nufft_buf c_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary)
{
    bm_nufft_buf nil_b = {NULL, 0u};
    return gpu_type12_encode_common(1, 1u, ctx, cb, x, nil_b, nil_b, f, m, nx,
                                    1u, 1u, batch, isign, c_out, params,
                                    summary);
}

bm_status bm_gpu_nufft_type2_2d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf y,
                                           bm_nufft_buf f, uint32_t m,
                                           uint32_t nx, uint32_t ny,
                                           uint32_t batch, bm_nufft_sign isign,
                                           bm_nufft_buf c_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary)
{
    bm_nufft_buf nil_b = {NULL, 0u};
    return gpu_type12_encode_common(1, 2u, ctx, cb, x, y, nil_b, f, m, nx, ny,
                                    1u, batch, isign, c_out, params, summary);
}

bm_status bm_gpu_nufft_type2_3d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf y,
                                           bm_nufft_buf z, bm_nufft_buf f,
                                           uint32_t m, uint32_t nx, uint32_t ny,
                                           uint32_t nz, uint32_t batch,
                                           bm_nufft_sign isign,
                                           bm_nufft_buf c_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary)
{
    return gpu_type12_encode_common(1, 3u, ctx, cb, x, y, z, f, m, nx, ny, nz,
                                    batch, isign, c_out, params, summary);
}

static bm_status gpu_type3_encode_common(
    uint32_t dim, bm_gpu_nufft *ctx, void *cb, bm_nufft_buf x, bm_nufft_buf y,
    bm_nufft_buf c_in, uint32_t m, bm_nufft_buf sx, bm_nufft_buf sy, uint32_t k,
    uint32_t batch, bm_nufft_sign isign, bm_nufft_buf f_out,
    const bm_nufft_params *params, bm_nufft_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || x.buf == NULL ||
        (dim >= 2u && y.buf == NULL) || c_in.buf == NULL || sx.buf == NULL ||
        (dim >= 2u && sy.buf == NULL) || f_out.buf == NULL || m == 0u ||
        k == 0u || batch == 0u || !valid_sign(isign)) {
        return BM_ERR_ARG;
    }
    bm_status pst =
        bm_nufft_params_check(params, BM_NUFFT_FLAG_PER_BATCH_COORDS, 1);
    if (pst != BM_OK) return pst;
    if (dim == 1u && params != NULL && params->type3_nf_y != 0u) {
        return BM_ERR_ARG;
    }
    if (dim == 2u && params != NULL &&
        params->type3_nf_x > BM_NUFFT_MAX_TYPE3_2D) {
        return BM_ERR_RANGE;
    }
    if (m > BM_NUFFT_MAX_POINTS || k > BM_NUFFT_MAX_POINTS ||
        batch > BM_NUFFT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    const uint32_t w =
        resolve_width(params != NULL ? params->kernel_width : 0u);
    const uint32_t flags = params != NULL ? params->flags : 0u;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    uint64_t bc = 0ull, bf = 0ull, bx = 0ull, bs = 0ull;
    if (mul_u64_ovf((uint64_t)batch * m, 8ull, &bc) ||
        mul_u64_ovf((uint64_t)batch * k, 8ull, &bf) ||
        mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * m, 4ull, &bx) ||
        mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * k, 4ull, &bs) ||
        bc > BM_NUFFT_MAX_BYTES || bf > BM_NUFFT_MAX_BYTES ||
        bx > BM_NUFFT_MAX_BYTES || bs > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)cb;
        if (cmd.device != ctx->dev || cmd.commandQueue != ctx->queue) return BM_ERR_ARG;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x.buf;
        id<MTLBuffer> yb = dim >= 2u ? (__bridge id<MTLBuffer>)y.buf : nil;
        id<MTLBuffer> cb_ = (__bridge id<MTLBuffer>)c_in.buf;
        id<MTLBuffer> sxb = (__bridge id<MTLBuffer>)sx.buf;
        id<MTLBuffer> syb = dim >= 2u ? (__bridge id<MTLBuffer>)sy.buf : nil;
        id<MTLBuffer> fb = (__bridge id<MTLBuffer>)f_out.buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(xb, x.off, (size_t)bx) ||
            (dim >= 2u && !check_range(yb, y.off, (size_t)bx)) ||
            !check_range(cb_, c_in.off, (size_t)bc) ||
            !check_range(sxb, sx.off, (size_t)bs) ||
            (dim >= 2u && !check_range(syb, sy.off, (size_t)bs)) ||
            !check_range(fb, f_out.off, (size_t)bf) ||
            check_optional_summary(summary) != BM_OK) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(fb, f_out.off, (size_t)bf, cb_, c_in.off, (size_t)bc) ||
            bufs_overlap(fb, f_out.off, (size_t)bf, xb, x.off, (size_t)bx) ||
            bufs_overlap(fb, f_out.off, (size_t)bf, sxb, sx.off, (size_t)bs) ||
            (dim >= 2u &&
             (bufs_overlap(fb, f_out.off, (size_t)bf, yb, y.off, (size_t)bx) ||
              bufs_overlap(fb, f_out.off, (size_t)bf, syb, sy.off, (size_t)bs))) ||
            check_summary_disjoint(summary, xb, x.off, (size_t)bx) != BM_OK ||
            check_summary_disjoint(summary, cb_, c_in.off, (size_t)bc) != BM_OK ||
            check_summary_disjoint(summary, sxb, sx.off, (size_t)bs) != BM_OK ||
            check_summary_disjoint(summary, fb, f_out.off, (size_t)bf) != BM_OK ||
            (dim >= 2u &&
             (check_summary_disjoint(summary, yb, y.off, (size_t)bx) != BM_OK ||
              check_summary_disjoint(summary, syb, sy.off, (size_t)bs) != BM_OK))) {
            return BM_ERR_ARG;
        }
        const uint32_t hfx = params != NULL ? params->type3_nf_x : 0u;
        const uint32_t hfy = params != NULL ? params->type3_nf_y : 0u;
        uint32_t nfx = hfx != 0u ? hfx : (dim == 1u ? 1024u : 256u);
        uint32_t nfy = dim >= 2u ? (hfy != 0u ? hfy : 256u) : 1u;
        const uint32_t n_groups = pbc ? batch : 1u;
        // If buffers are shared and a hint is 0, size exact per-batch max nf!
        if (hfx == 0u && !is_private_buf(xb) && !is_private_buf(sxb)) {
            const float *px = (const float *)((const uint8_t *)xb.contents + x.off);
            const float *psx = (const float *)((const uint8_t *)sxb.contents + sx.off);
            uint32_t mx_nf = 32u;
            int all_ok = 1;
            const uint32_t xcap =
                dim == 1u ? BM_NUFFT_MAX_TYPE3_1D : BM_NUFFT_MAX_TYPE3_2D;
            for (uint32_t g = 0u; g < n_groups; g++) {
                type3_axis_plan ax;
                if (bm_nufft_type3_plan_axis(px + (size_t)g * m, m,
                                             psx + (size_t)g * k, k, w, 0u,
                                             xcap, &ax) != BM_OK) {
                    all_ok = 0;
                    break;
                }
                if (ax.nf > mx_nf) mx_nf = ax.nf;
            }
            if (all_ok) nfx = mx_nf;
        }
        if (dim >= 2u && hfy == 0u && !is_private_buf(yb) && !is_private_buf(syb)) {
            const float *py = (const float *)((const uint8_t *)yb.contents + y.off);
            const float *psy = (const float *)((const uint8_t *)syb.contents + sy.off);
            uint32_t my_nf = 32u;
            int all_ok = 1;
            for (uint32_t g = 0u; g < n_groups; g++) {
                type3_axis_plan ay;
                if (bm_nufft_type3_plan_axis(py + (size_t)g * m, m,
                                             psy + (size_t)g * k, k, w, 0u,
                                             BM_NUFFT_MAX_TYPE3_2D, &ay) != BM_OK) {
                    all_ok = 0;
                    break;
                }
                if (ay.nf > my_nf) my_nf = ay.nf;
            }
            if (all_ok) nfy = my_nf;
        }
        id<MTLBuffer> ipx = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, nfx >> 1, nfx, w, 0);
        id<MTLBuffer> ipy =
            dim >= 2u ? get_deconv_buf(lazy_cache_get(ctx), ctx->dev, nfy >> 1, nfy, w, 0) : nil;
        if (ipx == nil || (dim >= 2u && ipy == nil)) return BM_ERR_METAL;

        nufft_need nd;
        memset(&nd, 0, sizeof nd);
        add_type3_need(&nd, dim, m, nfx, nfy, w, batch, pbc, sb != nil);
        BmNufftScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !sc_prepare(sc, ctx->dev, &nd)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_sh[NS_STAT], 0u, 1u);
        enc_type3_core(enc, lazy_cache_get(ctx), sc, dim, xb, x.off, yb, y.off, cb_,
                       c_in.off, sxb, sx.off, syb, sy.off, fb, f_out.off, ipx,
                       ipy, m, k, nfx, nfy, w, batch, isign, pbc);
        enc_write_summary(enc, lazy_cache_get(ctx), sc, fb, f_out.off, batch * k, sb,
                          summary.off, batch, nfx, nfy, 1u, 0);
        [enc endEncoding];
        sc.doneSig++;
        [cmd encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_nufft_type3_1d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf c,
                                           uint32_t m, bm_nufft_buf s,
                                           uint32_t k, uint32_t batch,
                                           bm_nufft_sign isign,
                                           bm_nufft_buf f_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary)
{
    bm_nufft_buf nil_b = {NULL, 0u};
    return gpu_type3_encode_common(1u, ctx, cb, x, nil_b, c, m, s, nil_b, k,
                                   batch, isign, f_out, params, summary);
}

bm_status bm_gpu_nufft_type3_2d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf y,
                                           bm_nufft_buf c, uint32_t m,
                                           bm_nufft_buf sx, bm_nufft_buf sy,
                                           uint32_t k, uint32_t batch,
                                           bm_nufft_sign isign,
                                           bm_nufft_buf f_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary)
{
    return gpu_type3_encode_common(2u, ctx, cb, x, y, c, m, sx, sy, k, batch,
                                   isign, f_out, params, summary);
}

bm_status bm_gpu_nufft_czt_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                      bm_nufft_buf x_in, uint32_t n_in,
                                      uint32_t n_out, uint32_t batch,
                                      float a_re, float a_im, float w_re,
                                      float w_im, bm_nufft_buf y_out,
                                      const bm_nufft_params *params,
                                      bm_nufft_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || x_in.buf == NULL || y_out.buf == NULL ||
        n_in == 0u || n_out == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_nufft_params_check(params, BM_NUFFT_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (!isfinite(a_re) || !isfinite(a_im) || !isfinite(w_re) ||
        !isfinite(w_im)) {
        return BM_ERR_NONFINITE;
    }
    const uint32_t L = bm_nufft_czt_fft_len(n_in, n_out);
    if (L == 0u || batch > BM_NUFFT_MAX_BATCH) return BM_ERR_RANGE;
    uint64_t bi = 0ull, bo = 0ull;
    if (mul_u64_ovf((uint64_t)batch * n_in, 8ull, &bi) ||
        mul_u64_ovf((uint64_t)batch * n_out, 8ull, &bo) ||
        bi > BM_NUFFT_MAX_BYTES || bo > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)cb;
        if (cmd.device != ctx->dev || cmd.commandQueue != ctx->queue) return BM_ERR_ARG;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_in.buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_out.buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(xb, x_in.off, (size_t)bi) ||
            !check_range(yb, y_out.off, (size_t)bo) ||
            check_optional_summary(summary) != BM_OK) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(yb, y_out.off, (size_t)bo, xb, x_in.off, (size_t)bi) ||
            check_summary_disjoint(summary, xb, x_in.off, (size_t)bi) != BM_OK ||
            check_summary_disjoint(summary, yb, y_out.off, (size_t)bo) != BM_OK) {
            return BM_ERR_ARG;
        }
        BmNufftCztEntry *cz = nil;
        bm_status cst = get_czt_entry(lazy_cache_get(ctx), ctx->dev, n_in, n_out, L,
                                      a_re, a_im, w_re, w_im, &cz);
        if (cst != BM_OK) return cst;
        nufft_need nd;
        memset(&nd, 0, sizeof nd);
        add_czt_need(&nd, L, batch, sb != nil);
        BmNufftScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !sc_prepare(sc, ctx->dev, &nd)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_sh[NS_STAT], 0u, 1u);
        enc_czt_core(enc, lazy_cache_get(ctx), sc, cz, xb, x_in.off, yb, y_out.off, n_in,
                     n_out, L, batch);
        enc_write_summary(enc, lazy_cache_get(ctx), sc, yb, y_out.off, batch * n_out, sb,
                          summary.off, batch, L, 1u, 1u, 0);
        [enc endEncoding];
        sc.doneSig++;
        [cmd encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_nufft_recon_2d_c32_encode(
    bm_gpu_nufft *ctx, void *cb, bm_nufft_buf x, bm_nufft_buf y,
    bm_nufft_buf y_meas, bm_nufft_buf w_in, uint32_t m, uint32_t nx,
    uint32_t ny, uint32_t batch, bm_nufft_sign isign, bm_nufft_buf x_out,
    bm_nufft_buf w_out, const bm_nufft_recon_params *params,
    bm_nufft_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || x.buf == NULL || y.buf == NULL ||
        y_meas.buf == NULL || x_out.buf == NULL || m == 0u || nx == 0u ||
        ny == 0u || batch == 0u || !valid_sign(isign)) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_nufft_recon_params_check(params);
    if (pst != BM_OK) return pst;
    if (m > BM_NUFFT_MAX_POINTS || batch > BM_NUFFT_MAX_BATCH ||
        nx > BM_NUFFT_MAX_2D || ny > BM_NUFFT_MAX_2D) {
        return BM_ERR_RANGE;
    }
    const uint32_t w_ker =
        resolve_width(params != NULL ? params->kernel_width : 0u);
    const uint32_t flags = params != NULL ? params->flags : 0u;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    const int fft_order = (flags & BM_NUFFT_FLAG_FFT_ORDER) != 0u;
    const int fixed_iters = (flags & BM_NUFFT_FLAG_RECON_FIXED_ITERS) != 0u;
    const uint32_t pm_iters =
        params != NULL ? params->pm_iters : BM_NUFFT_DEFAULT_PM_ITERS;
    const uint32_t cg_iters =
        (params != NULL && params->cg_iters > 0u) ? params->cg_iters
                                                  : BM_NUFFT_DEFAULT_CG_ITERS;
    const float lambda = params != NULL ? params->lambda : 0.0f;
    const float cg_tol = params != NULL ? params->cg_tol : BM_NUFFT_DEFAULT_CG_TOL;

    uint64_t bm_b = 0ull, bx_b = 0ull, bc_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * m, 8ull, &bm_b) ||
        mul_u64_ovf((uint64_t)batch * nx * ny, 8ull, &bx_b) ||
        mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * m, 4ull, &bc_b) ||
        bm_b > BM_NUFFT_MAX_BYTES || bx_b > BM_NUFFT_MAX_BYTES ||
        bc_b > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)cb;
        if (cmd.device != ctx->dev || cmd.commandQueue != ctx->queue) return BM_ERR_ARG;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x.buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y.buf;
        id<MTLBuffer> ymb = (__bridge id<MTLBuffer>)y_meas.buf;
        id<MTLBuffer> winb = (__bridge id<MTLBuffer>)w_in.buf;
        id<MTLBuffer> xob = (__bridge id<MTLBuffer>)x_out.buf;
        id<MTLBuffer> wob = (__bridge id<MTLBuffer>)w_out.buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(xb, x.off, (size_t)bc_b) ||
            !check_range(yb, y.off, (size_t)bc_b) ||
            !check_range(ymb, y_meas.off, (size_t)bm_b) ||
            (winb != nil && !check_range(winb, w_in.off, (size_t)bc_b)) ||
            !check_range(xob, x_out.off, (size_t)bx_b) ||
            (wob != nil && !check_range(wob, w_out.off, (size_t)bc_b)) ||
            check_optional_summary(summary) != BM_OK) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(xob, x_out.off, (size_t)bx_b, ymb, y_meas.off, (size_t)bm_b) ||
            bufs_overlap(xob, x_out.off, (size_t)bx_b, xb, x.off, (size_t)bc_b) ||
            bufs_overlap(xob, x_out.off, (size_t)bx_b, yb, y.off, (size_t)bc_b) ||
            (winb != nil &&
             bufs_overlap(xob, x_out.off, (size_t)bx_b, winb, w_in.off, (size_t)bc_b)) ||
            (wob != nil &&
             (bufs_overlap(wob, w_out.off, (size_t)bc_b, xob, x_out.off, (size_t)bx_b) ||
              bufs_overlap(wob, w_out.off, (size_t)bc_b, ymb, y_meas.off, (size_t)bm_b) ||
              bufs_overlap(wob, w_out.off, (size_t)bc_b, xb, x.off, (size_t)bc_b) ||
              bufs_overlap(wob, w_out.off, (size_t)bc_b, yb, y.off, (size_t)bc_b) ||
              (winb != nil &&
               bufs_overlap(wob, w_out.off, (size_t)bc_b, winb, w_in.off, (size_t)bc_b)))) ||
            check_summary_disjoint(summary, xb, x.off, (size_t)bc_b) != BM_OK ||
            check_summary_disjoint(summary, yb, y.off, (size_t)bc_b) != BM_OK ||
            check_summary_disjoint(summary, ymb, y_meas.off, (size_t)bm_b) != BM_OK ||
            check_summary_disjoint(summary, winb, w_in.off, (size_t)bc_b) != BM_OK ||
            check_summary_disjoint(summary, xob, x_out.off, (size_t)bx_b) != BM_OK ||
            check_summary_disjoint(summary, wob, w_out.off, (size_t)bc_b) != BM_OK) {
            return BM_ERR_ARG;
        }
        const uint32_t nfx = bm_nufft_fine_len(nx, w_ker);
        const uint32_t nfy = bm_nufft_fine_len(ny, w_ker);
        const uint32_t nf2x = bm_nufft_fine_len(2u * nx, w_ker);
        const uint32_t nf2y = bm_nufft_fine_len(2u * ny, w_ker);
        uint32_t px = next_pow2_u32(2u * nx);
        uint32_t py = next_pow2_u32(2u * ny);
        if (px < 16u) px = 16u;
        if (py < 16u) py = 16u;
        id<MTLBuffer> ipx = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, nx, nfx, w_ker, 0);
        id<MTLBuffer> ipy = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, ny, nfy, w_ker, 0);
        id<MTLBuffer> ip2x = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, 2u * nx, nf2x, w_ker, 0);
        id<MTLBuffer> ip2y = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, 2u * ny, nf2y, w_ker, 0);
        if (!ipx || !ipy || !ip2x || !ip2y) return BM_ERR_METAL;

        nufft_need nd;
        memset(&nd, 0, sizeof nd);
        add_recon_need(&nd, m, nx, ny, w_ker, batch, pbc, sb != nil);
        BmNufftScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !sc_prepare(sc, ctx->dev, &nd)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_sh[NS_STAT], 0u, 1u);
        enc_recon_2d_core(enc, lazy_cache_get(ctx), sc, xb, x.off, yb, y.off, ymb,
                          y_meas.off, winb, w_in.off, xob, x_out.off, wob,
                          w_out.off, ipx, ipy, ip2x, ip2y, m, nx, ny, batch,
                          isign, w_ker, pm_iters, cg_iters, lambda, cg_tol,
                          fft_order, pbc, fixed_iters);
        enc_write_summary(enc, lazy_cache_get(ctx), sc, xob, x_out.off, batch * nx * ny,
                          sb, summary.off, batch, px, py, 1u, 1);
        [enc endEncoding];
        sc.doneSig++;
        [cmd encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Synchronous GPU / AUTO / CPU / HETERO APIs (All 10 Ops)
// ---------------------------------------------------------------------------

static bm_status gpu_type12_sync_common(
    int is_type2, uint32_t dim, bm_gpu_nufft *ctx, bm_nufft_buf x,
    bm_nufft_buf y, bm_nufft_buf z, bm_nufft_buf in_b, uint32_t m, uint32_t nx,
    uint32_t ny, uint32_t nz, uint32_t batch, bm_nufft_sign isign,
    bm_nufft_buf out_b, const bm_nufft_params *params, bm_nufft_info *info)
{
    if (ctx == NULL || x.buf == NULL || (dim >= 2u && y.buf == NULL) ||
        (dim >= 3u && z.buf == NULL) || in_b.buf == NULL || out_b.buf == NULL ||
        m == 0u || nx == 0u || (dim >= 2u && ny == 0u) ||
        (dim >= 3u && nz == 0u) || batch == 0u || !valid_sign(isign)) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed =
        BM_NUFFT_FLAG_FFT_ORDER | BM_NUFFT_FLAG_PER_BATCH_COORDS;
    bm_status pst = bm_nufft_params_check(params, allowed, 0);
    if (pst != BM_OK) return pst;
    if (m > BM_NUFFT_MAX_POINTS || batch > BM_NUFFT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    if (dim == 1u && nx > BM_NUFFT_MAX_1D) return BM_ERR_RANGE;
    if (dim == 2u && (nx > BM_NUFFT_MAX_2D || ny > BM_NUFFT_MAX_2D)) {
        return BM_ERR_RANGE;
    }
    if (dim == 3u &&
        (nx > BM_NUFFT_MAX_3D || ny > BM_NUFFT_MAX_3D || nz > BM_NUFFT_MAX_3D)) {
        return BM_ERR_RANGE;
    }
    const uint32_t w =
        resolve_width(params != NULL ? params->kernel_width : 0u);
    const uint32_t flags = params != NULL ? params->flags : 0u;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    const int fft_order = (flags & BM_NUFFT_FLAG_FFT_ORDER) != 0u;
    const int inv = (isign == BM_NUFFT_SIGN_POS) ? 1 : 0;
    const uint32_t nfx = bm_nufft_fine_len(nx, w);
    const uint32_t nfy = dim >= 2u ? bm_nufft_fine_len(ny, w) : 1u;
    const uint32_t nfz = dim >= 3u ? bm_nufft_fine_len(nz, w) : 1u;
    if (nfx == 0u || (dim >= 2u && nfy == 0u) || (dim >= 3u && nfz == 0u)) {
        return BM_ERR_RANGE;
    }

    uint64_t g_elems = 0ull, m_bytes = 0ull, g_bytes = 0ull, c_bytes = 0ull;
    if (mul_u64_ovf((uint64_t)nx, (uint64_t)ny, &g_elems) ||
        mul_u64_ovf(g_elems, (uint64_t)nz, &g_elems) ||
        mul_u64_ovf((uint64_t)batch * m, 8ull, &m_bytes) ||
        mul_u64_ovf((uint64_t)batch * g_elems, 8ull, &g_bytes) ||
        mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * m, 4ull, &c_bytes) ||
        m_bytes > BM_NUFFT_MAX_BYTES || g_bytes > BM_NUFFT_MAX_BYTES ||
        c_bytes > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    const size_t in_bytes = (size_t)(is_type2 ? g_bytes : m_bytes);
    const size_t out_bytes = (size_t)(is_type2 ? m_bytes : g_bytes);

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x.buf;
        id<MTLBuffer> yb = dim >= 2u ? (__bridge id<MTLBuffer>)y.buf : nil;
        id<MTLBuffer> zb = dim >= 3u ? (__bridge id<MTLBuffer>)z.buf : nil;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_b.buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_b.buf;
        if (!check_range(xb, x.off, (size_t)c_bytes) ||
            (dim >= 2u && !check_range(yb, y.off, (size_t)c_bytes)) ||
            (dim >= 3u && !check_range(zb, z.off, (size_t)c_bytes)) ||
            !check_range(ib, in_b.off, in_bytes) ||
            !check_range(ob, out_b.off, out_bytes)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(ob, out_b.off, out_bytes, ib, in_b.off, in_bytes) ||
            bufs_overlap(ob, out_b.off, out_bytes, xb, x.off, (size_t)c_bytes) ||
            (dim >= 2u &&
             bufs_overlap(ob, out_b.off, out_bytes, yb, y.off, (size_t)c_bytes)) ||
            (dim >= 3u &&
             bufs_overlap(ob, out_b.off, out_bytes, zb, z.off, (size_t)c_bytes))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(xb) || is_private_buf(yb) ||
                             is_private_buf(zb) || is_private_buf(ib) ||
                             is_private_buf(ob);
        if (any_priv &&
            (ctx->mode == BM_NUFFT_CPU || ctx->mode == BM_NUFFT_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t th =
            bm_nufft_resolve_threads(params != NULL ? params->threads : 0u);
        const uint64_t work_est =
            (uint64_t)batch * ((uint64_t)m + g_elems) * (uint64_t)w;
        const bm_nufft_mode eff = resolve_mode(ctx, any_priv, work_est, 16384ull);

        if (eff == BM_NUFFT_CPU) {
            const float *px = (const float *)((const uint8_t *)xb.contents + x.off);
            const float *py =
                yb != nil ? (const float *)((const uint8_t *)yb.contents + y.off) : NULL;
            const float *pz =
                zb != nil ? (const float *)((const uint8_t *)zb.contents + z.off) : NULL;
            const float *pi = (const float *)((const uint8_t *)ib.contents + in_b.off);
            float *po = (float *)((uint8_t *)ob.contents + out_b.off);
            bm_status st = bm_nufft_cpu_type12_range(
                is_type2, dim, px, py, pz, pi, po, m, nx, ny, nz, 0u, batch,
                isign, w, flags, th);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = batch;
                info->grid_n0 = nfx;
                info->grid_n1 = nfy;
                info->grid_n2 = nfz;
                info->output_peak = host_peak_c32(po, out_bytes / 8u);
                info->bytes_in = (uint64_t)in_bytes + (uint64_t)dim * c_bytes;
                info->bytes_out = (uint64_t)out_bytes;
            }
            return st;
        }

        id<MTLBuffer> ipx = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, nx, nfx, w, fft_order);
        id<MTLBuffer> ipy =
            dim >= 2u ? get_deconv_buf(lazy_cache_get(ctx), ctx->dev, ny, nfy, w, fft_order) : nil;
        id<MTLBuffer> ipz =
            dim >= 3u ? get_deconv_buf(lazy_cache_get(ctx), ctx->dev, nz, nfz, w, fft_order) : nil;
        if (ipx == nil || (dim >= 2u && ipy == nil) || (dim >= 3u && ipz == nil)) {
            return BM_ERR_METAL;
        }

        const int op = is_type2 ? (dim == 1u ? NOP_T2_1D : (dim == 2u ? NOP_T2_2D : NOP_T2_3D))
                                : (dim == 1u ? NOP_T1_1D : (dim == 2u ? NOP_T1_2D : NOP_T1_3D));

        pthread_mutex_lock(&ctx->lock);

        // Special whole-machine B == 1 Type-2 M-split path!
        if (eff == BM_NUFFT_HETERO && is_type2 && batch == 1u &&
            (m >= 16384u || (ctx->user_split_frac > 0.0f && m >= 32u))) {
            const uint64_t mkey =
                shape_key(NOP_T2_MSPLIT, (dim << 24) | (w << 16) | (nx & 0xFFFFu),
                          (ny << 16) | (nz & 0xFFFFu), m);
            const double mwork = (double)m * (double)w;
            const double frac =
                hetero_choose_frac(ctx, NOP_T2_MSPLIT, mkey, mwork, 0.72);
            const size_t moffs[1] = {out_b.off};
            const uint64_t mrows[1] = {8ull};
            const uint32_t g_m =
                (frac > 0.0) ? align_hetero_split_multi(m, frac, 1, moffs, mrows)
                             : 0u;
            const int skip_msplit =
                (g_m == 0u ||
                 hetero_prefer_gpu_only(ctx, NOP_T2_MSPLIT, mkey, mwork, m, g_m));
            if (!skip_msplit) {
                const int do_cal = want_hetero_cal_wait(ctx, NOP_T2_MSPLIT, mkey);
                nufft_need nd;
                memset(&nd, 0, sizeof nd);
                add_type2_need(&nd, dim, m, nfx, nfy, nfz, w, 1u, pbc, 1, 0);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                // CB 1: GPU pre-deconv + FFT -> NS_SHARED_GRID
                id<MTLCommandBuffer> cb1 =
                    [ctx->queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
                if (cb1 == nil || e1 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                enc_zero_u32(e1, lazy_cache_get(ctx), ctx->sync_scratch->_sh[NS_STAT], 0u, 1u);
                enc_type2_core(e1, lazy_cache_get(ctx), ctx->sync_scratch, dim, xb, x.off,
                               yb, y.off, zb, z.off, ib, in_b.off, ob, out_b.off,
                               ipx, ipy, ipz, m, 0u, nx, ny, nz, nfx, nfy, nfz, w,
                               1u, inv, fft_order, pbc,
                               ctx->sync_scratch->_sh[NS_SHARED_GRID]);
                [e1 endEncoding];
                double gpu_ns = 0.0;
                bm_status gst =
                    commit_and_wait_locked(ctx, cb1, (do_cal || info != NULL) ? &gpu_ns : NULL);
                if (gst == BM_OK) {
                    const uint32_t fl =
                        ((const uint32_t *)ctx->sync_scratch->_sh[NS_STAT].contents)[0];
                    gst = decode_stat_word(fl);
                }
                if (gst != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return gst;
                }
                // CB 2: GPU gathers [0, g_m) concurrently while CPU gathers [g_m, m)!
                id<MTLCommandBuffer> cb2 =
                    [ctx->queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
                if (cb2 == nil || e2 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLBuffer> y_bind = yb != nil ? yb : xb;
                id<MTLBuffer> z_bind = zb != nil ? zb : xb;
                const uint32_t wi = es_width_idx(w);
                InterpP ip = {g_m, m, nfx, nfy, nfz, w, lazy_cache_get(ctx)->es_deg[wi],
                              lazy_cache_get(ctx)->es_wpad[wi], lazy_cache_get(ctx)->es_off[wi],
                              1u, dim, 0u, (uint32_t)(x.off >> 2),
                              (uint32_t)(y.off >> 2), (uint32_t)(z.off >> 2),
                              (uint32_t)(out_b.off >> 2)};
                [e2 setComputePipelineState:lazy_cache_get(ctx)->pso[KN_INTERP]];
                [e2 setBuffer:ctx->sync_scratch->_sh[NS_SHARED_GRID] offset:0u atIndex:0u];
                [e2 setBuffer:xb offset:0u atIndex:1u];
                [e2 setBuffer:y_bind offset:0u atIndex:2u];
                [e2 setBuffer:z_bind offset:0u atIndex:3u];
                [e2 setBuffer:ctx->sync_scratch->_sh[NS_STAT] offset:0u atIndex:4u];
                [e2 setBuffer:ob offset:0u atIndex:5u];
                [e2 setBuffer:lazy_cache_get(ctx)->es_tab offset:0u atIndex:6u];
                [e2 setBuffer:ctx->sync_scratch->_sh[NS_STAT] offset:0u atIndex:7u];
                [e2 setBytes:&ip length:sizeof ip atIndex:8u];
                [e2 dispatchThreadgroups:MTLSizeMake(div_up(g_m, 128u), 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [e2 endEncoding];

                const uint64_t t_sub = bm_cpu_now_ns();
                uint64_t sig = 0ull;
                if (!do_cal && info == NULL) {
                    sig = ++ctx->signal;
                    [cb2 encodeSignalEvent:ctx->event value:sig];
                }
                [cb2 commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                const float *sh_grid =
                    (const float *)ctx->sync_scratch->_sh[NS_SHARED_GRID].contents;
                const float *px = (const float *)((const uint8_t *)xb.contents + x.off);
                const float *py =
                    yb != nil ? (const float *)((const uint8_t *)yb.contents + y.off) : NULL;
                const float *pz =
                    zb != nil ? (const float *)((const uint8_t *)zb.contents + z.off) : NULL;
                float *po = (float *)((uint8_t *)ob.contents + out_b.off);
                bm_status cst = bm_nufft_cpu_type2_interp_range(
                    sh_grid, dim, nfx, nfy, nfz, px, py, pz, po, g_m, m, w, th);
                const uint64_t t_c1 = bm_cpu_now_ns();
                if (do_cal || info != NULL) {
                    [cb2 waitUntilCompleted];
                    if (cb2.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                    const uint64_t t_end = bm_cpu_now_ns();
                    const CFTimeInterval gs = cb2.GPUStartTime;
                    const CFTimeInterval ge = cb2.GPUEndTime;
                    const double g2_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    gpu_ns += g2_ns;
                    const uint64_t wall = t_end - t_sub;
                    const uint64_t oh =
                        (t_end > t_c1 + 5000ull && wall > (uint64_t)g2_ns)
                            ? (wall - (uint64_t)g2_ns)
                            : 0ull;
                    hetero_record(ctx, NOP_T2_MSPLIT, mkey, (double)g_m * w,
                                  (double)(m - g_m) * w, (uint64_t)g2_ns,
                                  t_c1 - t_c0, oh, 1);
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK && cb2.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                    hetero_record(ctx, NOP_T2_MSPLIT, mkey, 0.0, 0.0, 0ull,
                                  0ull, 0ull, 0);
                }
                if (gst == BM_OK) {
                    const uint32_t fl =
                        ((const uint32_t *)ctx->sync_scratch->_sh[NS_STAT].contents)[0];
                    gst = decode_stat_word(fl);
                }
                pthread_mutex_unlock(&ctx->lock);
                bm_status st = merge_status(gst, cst);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_m;
                    info->cpu_items = m - g_m;
                    info->grid_n0 = nfx;
                    info->grid_n1 = nfy;
                    info->grid_n2 = nfz;
                    info->gpu_ns = gpu_ns;
                    info->output_peak = host_peak_c32(po, m);
                    info->bytes_in = (uint64_t)in_bytes + (uint64_t)dim * c_bytes;
                    info->bytes_out = (uint64_t)out_bytes;
                }
                return st;
            }
            if (frac <= 0.0) {
                hetero_tick_fallback(ctx, NOP_T2_MSPLIT, mkey);
                pthread_mutex_unlock(&ctx->lock);
                const float *px = (const float *)((const uint8_t *)xb.contents + x.off);
                const float *py =
                    yb != nil ? (const float *)((const uint8_t *)yb.contents + y.off) : NULL;
                const float *pz =
                    zb != nil ? (const float *)((const uint8_t *)zb.contents + z.off) : NULL;
                const float *pi = (const float *)((const uint8_t *)ib.contents + in_b.off);
                float *po = (float *)((uint8_t *)ob.contents + out_b.off);
                bm_status st = bm_nufft_cpu_type12_range(
                    1, dim, px, py, pz, pi, po, m, nx, ny, nz, 0u, 1u, isign, w,
                    flags, th);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = 1u;
                    info->grid_n0 = nfx;
                    info->grid_n1 = nfy;
                    info->grid_n2 = nfz;
                    info->output_peak = host_peak_c32(po, m);
                    info->bytes_in = (uint64_t)in_bytes + (uint64_t)dim * c_bytes;
                    info->bytes_out = (uint64_t)out_bytes;
                }
                return st;
            }
            hetero_tick_fallback(ctx, NOP_T2_MSPLIT, mkey);
        }

        // Standard batch HETERO split (batch >= 2) or pure GPU
        uint32_t g_items = batch;
        const uint64_t key =
            shape_key((uint32_t)op, (nx << 12) ^ ny ^ (nz << 20), m,
                      (batch << 8) | (w << 2) | (pbc ? 1u : 0u));
        const double total_work = (double)work_est;
        int do_cal = 0;

        if (eff == BM_NUFFT_HETERO && batch >= 2u) {
            const double frac = hetero_choose_frac(ctx, op, key, total_work, 0.70);
            const size_t offs[1] = {out_b.off};
            const uint64_t rows[1] = {(uint64_t)(out_bytes / batch)};
            const uint32_t split =
                (frac > 0.0) ? align_hetero_split_multi(batch, frac, 1, offs, rows)
                             : 0u;
            const int fb = (frac <= 0.0)
                               ? 2
                               : hetero_pick_fallback(ctx, op, key, total_work,
                                                      batch, split);
            if (fb == 2) {
                hetero_tick_fallback(ctx, op, key);
                pthread_mutex_unlock(&ctx->lock);
                const float *px = (const float *)((const uint8_t *)xb.contents + x.off);
                const float *py =
                    yb != nil ? (const float *)((const uint8_t *)yb.contents + y.off) : NULL;
                const float *pz =
                    zb != nil ? (const float *)((const uint8_t *)zb.contents + z.off) : NULL;
                const float *pi = (const float *)((const uint8_t *)ib.contents + in_b.off);
                float *po = (float *)((uint8_t *)ob.contents + out_b.off);
                bm_status st = bm_nufft_cpu_type12_range(
                    is_type2, dim, px, py, pz, pi, po, m, nx, ny, nz, 0u, batch,
                    isign, w, flags, th);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = batch;
                    info->grid_n0 = nfx;
                    info->grid_n1 = nfy;
                    info->grid_n2 = nfz;
                    info->output_peak = host_peak_c32(po, out_bytes / 8u);
                    info->bytes_in = (uint64_t)in_bytes + (uint64_t)dim * c_bytes;
                    info->bytes_out = (uint64_t)out_bytes;
                }
                return st;
            }
            if (split > 0u) {
                if (fb == 1) {
                    hetero_tick_fallback(ctx, op, key);
                } else {
                    g_items = split;
                    do_cal = want_hetero_cal_wait(ctx, op, key);
                }
            }
        }

        nufft_need nd;
        memset(&nd, 0, sizeof nd);
        if (!is_type2) {
            add_type1_need(&nd, dim, m, nfx, nfy, nfz, w, g_items, pbc, 0);
        } else {
            add_type2_need(&nd, dim, m, nfx, nfy, nfz, w, g_items, pbc, 0, 0);
        }
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cmd =
            [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (cmd == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), ctx->sync_scratch->_sh[NS_STAT], 0u, 1u);
        if (!is_type2) {
            enc_type1_core(enc, lazy_cache_get(ctx), ctx->sync_scratch, dim, xb, x.off,
                           yb, y.off, zb, z.off, ib, in_b.off, ob, out_b.off,
                           ipx, ipy, ipz, m, nx, ny, nz, nfx, nfy, nfz, w,
                           g_items, inv, fft_order, pbc);
        } else {
            enc_type2_core(enc, lazy_cache_get(ctx), ctx->sync_scratch, dim, xb, x.off,
                           yb, y.off, zb, z.off, ib, in_b.off, ob, out_b.off,
                           ipx, ipy, ipz, m, m, nx, ny, nz, nfx, nfy, nfz, w,
                           g_items, inv, fft_order, pbc, nil);
        }
        [enc endEncoding];

        const uint32_t c_items = batch - g_items;
        double gpu_ns = 0.0;
        bm_status cst = BM_OK, gst = BM_OK;
        if (c_items > 0u) {
            const uint64_t t_sub = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!do_cal && info == NULL) {
                sig = ++ctx->signal;
                [cmd encodeSignalEvent:ctx->event value:sig];
            }
            [cmd commit];
            const uint64_t t_c0 = bm_cpu_now_ns();
            const float *px = (const float *)((const uint8_t *)xb.contents + x.off);
            const float *py =
                yb != nil ? (const float *)((const uint8_t *)yb.contents + y.off) : NULL;
            const float *pz =
                zb != nil ? (const float *)((const uint8_t *)zb.contents + z.off) : NULL;
            const float *pi = (const float *)((const uint8_t *)ib.contents + in_b.off);
            float *po = (float *)((uint8_t *)ob.contents + out_b.off);
            cst = bm_nufft_cpu_type12_range(is_type2, dim, px, py, pz, pi, po, m,
                                            nx, ny, nz, g_items, batch, isign, w,
                                            flags, th);
            const uint64_t t_c1 = bm_cpu_now_ns();
            if (do_cal || info != NULL) {
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                const uint64_t t_end = bm_cpu_now_ns();
                const CFTimeInterval gs = cmd.GPUStartTime;
                const CFTimeInterval ge = cmd.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                const uint64_t wall = t_end - t_sub;
                const uint64_t oh =
                    (t_end > t_c1 + 5000ull && wall > (uint64_t)gpu_ns)
                        ? (wall - (uint64_t)gpu_ns)
                        : 0ull;
                hetero_record(ctx, op, key,
                              total_work * ((double)g_items / (double)batch),
                              total_work * ((double)c_items / (double)batch),
                              (uint64_t)gpu_ns, t_c1 - t_c0, oh, 1);
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cmd.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
                hetero_record(ctx, op, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0);
            }
        } else {
            gst = commit_and_wait_locked(ctx, cmd, info != NULL ? &gpu_ns : NULL);
        }
        if (gst == BM_OK) {
            const uint32_t fl =
                ((const uint32_t *)ctx->sync_scratch->_sh[NS_STAT].contents)[0];
            gst = decode_stat_word(fl);
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_status st = merge_status(gst, cst);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->grid_n0 = nfx;
            info->grid_n1 = nfy;
            info->grid_n2 = nfz;
            info->gpu_ns = gpu_ns;
            if (!is_private_buf(ob)) {
                const float *po =
                    (const float *)((const uint8_t *)ob.contents + out_b.off);
                info->output_peak = host_peak_c32(po, out_bytes / 8u);
            }
            info->bytes_in = (uint64_t)in_bytes + (uint64_t)dim * c_bytes;
            info->bytes_out = (uint64_t)out_bytes;
        }
        return st;
    }
}

bm_status bm_gpu_nufft_type1_1d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf c, uint32_t m, uint32_t nx,
                                    uint32_t batch, bm_nufft_sign isign,
                                    bm_nufft_buf f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    bm_nufft_buf nil_b = {NULL, 0u};
    return gpu_type12_sync_common(0, 1u, ctx, x, nil_b, nil_b, c, m, nx, 1u, 1u,
                                  batch, isign, f_out, params, info);
}

bm_status bm_gpu_nufft_type1_2d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf c, uint32_t m,
                                    uint32_t nx, uint32_t ny, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    bm_nufft_buf nil_b = {NULL, 0u};
    return gpu_type12_sync_common(0, 2u, ctx, x, y, nil_b, c, m, nx, ny, 1u,
                                  batch, isign, f_out, params, info);
}

bm_status bm_gpu_nufft_type1_3d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf z,
                                    bm_nufft_buf c, uint32_t m, uint32_t nx,
                                    uint32_t ny, uint32_t nz, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    return gpu_type12_sync_common(0, 3u, ctx, x, y, z, c, m, nx, ny, nz, batch,
                                  isign, f_out, params, info);
}

bm_status bm_gpu_nufft_type2_1d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf f, uint32_t m, uint32_t nx,
                                    uint32_t batch, bm_nufft_sign isign,
                                    bm_nufft_buf c_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    bm_nufft_buf nil_b = {NULL, 0u};
    return gpu_type12_sync_common(1, 1u, ctx, x, nil_b, nil_b, f, m, nx, 1u, 1u,
                                  batch, isign, c_out, params, info);
}

bm_status bm_gpu_nufft_type2_2d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf f, uint32_t m,
                                    uint32_t nx, uint32_t ny, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf c_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    bm_nufft_buf nil_b = {NULL, 0u};
    return gpu_type12_sync_common(1, 2u, ctx, x, y, nil_b, f, m, nx, ny, 1u,
                                  batch, isign, c_out, params, info);
}

bm_status bm_gpu_nufft_type2_3d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf z,
                                    bm_nufft_buf f, uint32_t m, uint32_t nx,
                                    uint32_t ny, uint32_t nz, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf c_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    return gpu_type12_sync_common(1, 3u, ctx, x, y, z, f, m, nx, ny, nz, batch,
                                  isign, c_out, params, info);
}

// Error-path-only GPU finiteness scan for MTLStorageModePrivate buffers so
// NONFINITE > RANGE holds uniformly across Shared and Private buffers with zero
// hot-path cost. Caller must hold ctx->lock.
static bm_status gpu_check_private_finite_f32_locked(bm_gpu_nufft *ctx,
                                                     id<MTLBuffer> buf,
                                                     size_t off,
                                                     uint64_t n_floats)
{
    if (buf == nil || n_floats == 0ull) return BM_OK;
    const uint32_t n_tgs = 64u;
    const size_t pstride = (size_t)n_tgs * 8u;
    nufft_need nd;
    memset(&nd, 0, sizeof nd);
    need_max(&nd.sh[NS_STAT], 64ull);
    need_max(&nd.sh[NS_SHARED_GRID], pstride);
    if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) return BM_ERR_METAL;
    id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (cmd == nil || enc == nil) return BM_ERR_METAL;
    enc_zero_u32(enc, lazy_cache_get(ctx), ctx->sync_scratch->_sh[NS_STAT], 0u, 1u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KN_MINMAX_P1]];
    [enc setBuffer:buf offset:0u atIndex:0u];
    [enc setBuffer:ctx->sync_scratch->_sh[NS_SHARED_GRID] offset:0u atIndex:1u];
    [enc setBuffer:ctx->sync_scratch->_sh[NS_STAT] offset:0u atIndex:2u];
    MinMaxP mp = {(uint32_t)n_floats, (uint32_t)(off >> 2), n_tgs, 0u};
    [enc setBytes:&mp length:sizeof mp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];
    bm_status gst = commit_and_wait_locked(ctx, cmd, NULL);
    if (gst != BM_OK) return gst;
    const uint32_t fl =
        ((const uint32_t *)ctx->sync_scratch->_sh[NS_STAT].contents)[0];
    return decode_stat_word(fl);
}

// Helper for private-buffer sync Type-3 when hints are 0: runs a single-CB GPU
// min/max reduction per coordinate group (per-batch when pbc != 0) into
// NS_SHARED_GRID to compute exact minimal max_g(nfx_g, nfy_g).
static bm_status gpu_type3_probe_private_nf(
    bm_gpu_nufft *ctx, uint32_t dim, id<MTLBuffer> xb, size_t x_off,
    id<MTLBuffer> yb, size_t y_off, id<MTLBuffer> sxb, size_t sx_off,
    id<MTLBuffer> syb, size_t sy_off, uint32_t m, uint32_t k, uint32_t batch,
    int pbc, uint32_t w, uint32_t *nfx_out, uint32_t *nfy_out)
{
    const uint32_t n_groups = pbc ? batch : 1u;
    const uint32_t n_tgs = 64u;
    const size_t pstride = (size_t)n_tgs * 8u;
    const size_t gstride = (size_t)(2u * dim) * pstride;
    nufft_need nd;
    memset(&nd, 0, sizeof nd);
    need_max(&nd.sh[NS_STAT], 64ull);
    need_max(&nd.sh[NS_SHARED_GRID], (uint64_t)n_groups * (uint64_t)gstride);
    if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) return BM_ERR_METAL;

    id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (cmd == nil || enc == nil) return BM_ERR_METAL;
    enc_zero_u32(enc, lazy_cache_get(ctx), ctx->sync_scratch->_sh[NS_STAT], 0u, 1u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KN_MINMAX_P1]];
    [enc setBuffer:ctx->sync_scratch->_sh[NS_STAT] offset:0u atIndex:2u];

    for (uint32_t g = 0u; g < n_groups; g++) {
        const size_t gbase = (size_t)g * gstride;
        const size_t xo = x_off + (pbc ? (size_t)g * m * 4u : 0u);
        const size_t sxo = sx_off + (pbc ? (size_t)g * k * 4u : 0u);

        MinMaxP mpx = {m, (uint32_t)(xo >> 2), n_tgs, 0u};
        [enc setBuffer:xb offset:0u atIndex:0u];
        [enc setBuffer:ctx->sync_scratch->_sh[NS_SHARED_GRID] offset:gbase atIndex:1u];
        [enc setBytes:&mpx length:sizeof mpx atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        MinMaxP mpsx = {k, (uint32_t)(sxo >> 2), n_tgs, 0u};
        [enc setBuffer:sxb offset:0u atIndex:0u];
        [enc setBuffer:ctx->sync_scratch->_sh[NS_SHARED_GRID] offset:gbase + pstride atIndex:1u];
        [enc setBytes:&mpsx length:sizeof mpsx atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (dim >= 2u) {
            const size_t yo = y_off + (pbc ? (size_t)g * m * 4u : 0u);
            const size_t syo = sy_off + (pbc ? (size_t)g * k * 4u : 0u);

            MinMaxP mpy = {m, (uint32_t)(yo >> 2), n_tgs, 0u};
            [enc setBuffer:yb offset:0u atIndex:0u];
            [enc setBuffer:ctx->sync_scratch->_sh[NS_SHARED_GRID] offset:gbase + 2u * pstride atIndex:1u];
            [enc setBytes:&mpy length:sizeof mpy atIndex:3u];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            MinMaxP mpsy = {k, (uint32_t)(syo >> 2), n_tgs, 0u};
            [enc setBuffer:syb offset:0u atIndex:0u];
            [enc setBuffer:ctx->sync_scratch->_sh[NS_SHARED_GRID] offset:gbase + 3u * pstride atIndex:1u];
            [enc setBytes:&mpsy length:sizeof mpsy atIndex:3u];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    }
    [enc endEncoding];
    bm_status gst = commit_and_wait_locked(ctx, cmd, NULL);
    if (gst != BM_OK) return gst;
    const uint32_t fl =
        ((const uint32_t *)ctx->sync_scratch->_sh[NS_STAT].contents)[0];
    bm_status sst = decode_stat_word(fl);
    if (sst != BM_OK) return sst;

    const float *parts =
        (const float *)ctx->sync_scratch->_sh[NS_SHARED_GRID].contents;
    uint32_t max_nfx = 32u, max_nfy = 32u;
    const uint32_t cap =
        (dim == 1u) ? BM_NUFFT_MAX_TYPE3_1D : BM_NUFFT_MAX_TYPE3_2D;
    for (uint32_t g = 0u; g < n_groups; g++) {
        const float *gp = parts + (size_t)g * (size_t)(2u * dim) * n_tgs * 2u;
        for (uint32_t d = 0u; d < dim; d++) {
            const float *pa = gp + (size_t)(2u * d) * n_tgs * 2u;
            const float *pb = gp + (size_t)(2u * d + 1u) * n_tgs * 2u;
            double xlo = INFINITY, xhi = -INFINITY, slo = INFINITY, shi = -INFINITY;
            for (uint32_t i = 0u; i < n_tgs; i++) {
                if (pa[2u * i] < xlo) xlo = pa[2u * i];
                if (pa[2u * i + 1u] > xhi) xhi = pa[2u * i + 1u];
                if (pb[2u * i] < slo) slo = pb[2u * i];
                if (pb[2u * i + 1u] > shi) shi = pb[2u * i + 1u];
            }
            const double X = 0.5 * (xhi - xlo), S = 0.5 * (shi - slo);
            const double xe = X > 1e-6 ? X : 1e-6, se = S > 1e-6 ? S : 1e-6;
            const double need_d = (8.0 / M_PI) * xe * se + 2.0 * (double)w + 4.0;
            if (!isfinite(need_d) || need_d > (double)cap) return BM_ERR_RANGE;
            uint32_t need = (uint32_t)ceil(need_d);
            if (need < 32u) need = 32u;
            uint32_t nf = next_pow2_u32(need);
            if (nf == 0u || nf > cap) return BM_ERR_RANGE;
            if (d == 0u) {
                if (nf > max_nfx) max_nfx = nf;
            } else {
                if (nf > max_nfy) max_nfy = nf;
            }
        }
    }
    *nfx_out = max_nfx;
    if (dim >= 2u) *nfy_out = max_nfy;
    return BM_OK;
}

static bm_status gpu_type3_sync_common(
    uint32_t dim, bm_gpu_nufft *ctx, bm_nufft_buf x, bm_nufft_buf y,
    bm_nufft_buf c_in, uint32_t m, bm_nufft_buf sx, bm_nufft_buf sy, uint32_t k,
    uint32_t batch, bm_nufft_sign isign, bm_nufft_buf f_out,
    const bm_nufft_params *params, bm_nufft_info *info)
{
    if (ctx == NULL || x.buf == NULL || (dim >= 2u && y.buf == NULL) ||
        c_in.buf == NULL || sx.buf == NULL || (dim >= 2u && sy.buf == NULL) ||
        f_out.buf == NULL || m == 0u || k == 0u || batch == 0u ||
        !valid_sign(isign)) {
        return BM_ERR_ARG;
    }
    bm_status pst =
        bm_nufft_params_check(params, BM_NUFFT_FLAG_PER_BATCH_COORDS, 1);
    if (pst != BM_OK) return pst;
    if (dim == 1u && params != NULL && params->type3_nf_y != 0u) {
        return BM_ERR_ARG;
    }
    if (dim == 2u && params != NULL &&
        params->type3_nf_x > BM_NUFFT_MAX_TYPE3_2D) {
        return BM_ERR_RANGE;
    }
    if (m > BM_NUFFT_MAX_POINTS || k > BM_NUFFT_MAX_POINTS ||
        batch > BM_NUFFT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    const uint32_t w =
        resolve_width(params != NULL ? params->kernel_width : 0u);
    const uint32_t flags = params != NULL ? params->flags : 0u;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    const uint32_t hfx = params != NULL ? params->type3_nf_x : 0u;
    const uint32_t hfy = params != NULL ? params->type3_nf_y : 0u;

    uint64_t bc = 0ull, bf = 0ull, bx = 0ull, bs = 0ull;
    if (mul_u64_ovf((uint64_t)batch * m, 8ull, &bc) ||
        mul_u64_ovf((uint64_t)batch * k, 8ull, &bf) ||
        mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * m, 4ull, &bx) ||
        mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * k, 4ull, &bs) ||
        bc > BM_NUFFT_MAX_BYTES || bf > BM_NUFFT_MAX_BYTES ||
        bx > BM_NUFFT_MAX_BYTES || bs > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x.buf;
        id<MTLBuffer> yb = dim >= 2u ? (__bridge id<MTLBuffer>)y.buf : nil;
        id<MTLBuffer> cb_ = (__bridge id<MTLBuffer>)c_in.buf;
        id<MTLBuffer> sxb = (__bridge id<MTLBuffer>)sx.buf;
        id<MTLBuffer> syb = dim >= 2u ? (__bridge id<MTLBuffer>)sy.buf : nil;
        id<MTLBuffer> fb = (__bridge id<MTLBuffer>)f_out.buf;
        if (!check_range(xb, x.off, (size_t)bx) ||
            (dim >= 2u && !check_range(yb, y.off, (size_t)bx)) ||
            !check_range(cb_, c_in.off, (size_t)bc) ||
            !check_range(sxb, sx.off, (size_t)bs) ||
            (dim >= 2u && !check_range(syb, sy.off, (size_t)bs)) ||
            !check_range(fb, f_out.off, (size_t)bf)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(fb, f_out.off, (size_t)bf, cb_, c_in.off, (size_t)bc) ||
            bufs_overlap(fb, f_out.off, (size_t)bf, xb, x.off, (size_t)bx) ||
            bufs_overlap(fb, f_out.off, (size_t)bf, sxb, sx.off, (size_t)bs) ||
            (dim >= 2u &&
             (bufs_overlap(fb, f_out.off, (size_t)bf, yb, y.off, (size_t)bx) ||
              bufs_overlap(fb, f_out.off, (size_t)bf, syb, sy.off, (size_t)bs)))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(xb) || is_private_buf(yb) ||
                             is_private_buf(cb_) || is_private_buf(sxb) ||
                             is_private_buf(syb) || is_private_buf(fb);
        if (any_priv &&
            (ctx->mode == BM_NUFFT_CPU || ctx->mode == BM_NUFFT_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t th =
            bm_nufft_resolve_threads(params != NULL ? params->threads : 0u);
        const bm_nufft_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * (m + k) * w, 16384ull);

        if (eff == BM_NUFFT_CPU) {
            const float *px = (const float *)((const uint8_t *)xb.contents + x.off);
            const float *py =
                yb != nil ? (const float *)((const uint8_t *)yb.contents + y.off) : NULL;
            const float *pc = (const float *)((const uint8_t *)cb_.contents + c_in.off);
            const float *psx = (const float *)((const uint8_t *)sxb.contents + sx.off);
            const float *psy =
                syb != nil ? (const float *)((const uint8_t *)syb.contents + sy.off) : NULL;
            float *pf = (float *)((uint8_t *)fb.contents + f_out.off);
            uint32_t ux = 1u, uy = 1u;
            bm_status st = bm_nufft_cpu_type3_range(
                dim, px, py, pc, m, psx, psy, k, 0u, batch, isign, w, flags,
                hfx, hfy, pf, th, &ux, &uy);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = batch;
                info->grid_n0 = ux;
                info->grid_n1 = uy;
                info->grid_n2 = 1u;
                info->output_peak = host_peak_c32(pf, (size_t)batch * k);
                info->bytes_in = bc + (uint64_t)dim * (bx + bs);
                info->bytes_out = bf;
            }
            return st;
        }

        // Determine fine grid sizes nfx, nfy (per-batch when pbc != 0!)
        uint32_t nfx = hfx, nfy = dim >= 2u ? hfy : 1u;
        const int coords_priv = is_private_buf(xb) || is_private_buf(sxb) ||
                                (dim >= 2u && (is_private_buf(yb) || is_private_buf(syb)));
        if (!coords_priv) {
            const float *px = (const float *)((const uint8_t *)xb.contents + x.off);
            const float *psx = (const float *)((const uint8_t *)sxb.contents + sx.off);
            const float *py =
                dim >= 2u ? (const float *)((const uint8_t *)yb.contents + y.off) : NULL;
            const float *psy =
                dim >= 2u ? (const float *)((const uint8_t *)syb.contents + sy.off) : NULL;
            const uint32_t n_groups = pbc ? batch : 1u;
            const uint32_t xcap =
                dim == 1u ? BM_NUFFT_MAX_TYPE3_1D : BM_NUFFT_MAX_TYPE3_2D;
            uint32_t max_nfx = 32u, max_nfy = 32u;
            bm_status range_err = BM_OK;
            for (uint32_t g = 0u; g < n_groups; g++) {
                type3_axis_plan ax;
                bm_status ast = bm_nufft_type3_plan_axis(
                    px + (size_t)g * m, m, psx + (size_t)g * k, k, w, hfx,
                    xcap, &ax);
                if (ast == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
                if (ast != BM_OK) range_err = ast;
                else if (ax.nf > max_nfx) max_nfx = ax.nf;
                if (dim >= 2u) {
                    type3_axis_plan ay;
                    bm_status ayst = bm_nufft_type3_plan_axis(
                        py + (size_t)g * m, m, psy + (size_t)g * k, k, w, hfy,
                        BM_NUFFT_MAX_TYPE3_2D, &ay);
                    if (ayst == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
                    if (ayst != BM_OK) range_err = ayst;
                    else if (ay.nf > max_nfy) max_nfy = ay.nf;
                }
            }
            if (range_err != BM_OK) {
                // Only scan c_in on error so NONFINITE > RANGE holds across both
                // Shared and Private buffers with zero hot-path overhead!
                if (!is_private_buf(cb_)) {
                    const float *pc = (const float *)((const uint8_t *)cb_.contents + c_in.off);
                    for (size_t i = 0u; i < (size_t)batch * m * 2u; i++) {
                        if (!isfinite(pc[i])) return BM_ERR_NONFINITE;
                    }
                } else {
                    pthread_mutex_lock(&ctx->lock);
                    bm_status fst = gpu_check_private_finite_f32_locked(
                        ctx, cb_, c_in.off, (uint64_t)batch * m * 2ull);
                    pthread_mutex_unlock(&ctx->lock);
                    if (fst == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
                }
                return range_err;
            }
            nfx = max_nfx;
            nfy = dim >= 2u ? max_nfy : 1u;
        } else {
            pthread_mutex_lock(&ctx->lock);
            if (nfx == 0u || (dim >= 2u && nfy == 0u)) {
                uint32_t px_nf = 32u, py_nf = 32u;
                bm_status pr = gpu_type3_probe_private_nf(
                    ctx, dim, xb, x.off, yb, y.off, sxb, sx.off, syb, sy.off,
                    m, k, batch, pbc, w, &px_nf, &py_nf);
                if (pr != BM_OK) {
                    if (pr == BM_ERR_RANGE) {
                        if (!is_private_buf(cb_)) {
                            const float *pc =
                                (const float *)((const uint8_t *)cb_.contents + c_in.off);
                            for (size_t i = 0u; i < (size_t)batch * m * 2u; i++) {
                                if (!isfinite(pc[i])) {
                                    pthread_mutex_unlock(&ctx->lock);
                                    return BM_ERR_NONFINITE;
                                }
                            }
                        } else {
                            bm_status fst = gpu_check_private_finite_f32_locked(
                                ctx, cb_, c_in.off, (uint64_t)batch * m * 2ull);
                            if (fst == BM_ERR_NONFINITE) {
                                pthread_mutex_unlock(&ctx->lock);
                                return BM_ERR_NONFINITE;
                            }
                        }
                    }
                    pthread_mutex_unlock(&ctx->lock);
                    return pr;
                }
                if (nfx == 0u) nfx = px_nf;
                if (dim >= 2u && nfy == 0u) nfy = py_nf;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        id<MTLBuffer> ipx = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, nfx >> 1, nfx, w, 0);
        id<MTLBuffer> ipy =
            dim >= 2u ? get_deconv_buf(lazy_cache_get(ctx), ctx->dev, nfy >> 1, nfy, w, 0) : nil;
        if (ipx == nil || (dim >= 2u && ipy == nil)) return BM_ERR_METAL;

        const int op = dim == 1u ? NOP_T3_1D : NOP_T3_2D;
        pthread_mutex_lock(&ctx->lock);
        uint32_t g_items = batch;
        const uint64_t key =
            shape_key((uint32_t)op, (nfx << 12) ^ nfy, m ^ (k << 16), (batch << 8) | w);
        const double total_work =
            (double)batch * ((double)(m + k) * (double)w + (double)nfx * (double)nfy);
        int do_cal = 0;

        if (eff == BM_NUFFT_HETERO && batch >= 2u) {
            const double frac = hetero_choose_frac(ctx, op, key, total_work, 0.72);
            const size_t offs[1] = {f_out.off};
            const uint64_t rows[1] = {(uint64_t)k * 8ull};
            const uint32_t split =
                (frac > 0.0) ? align_hetero_split_multi(batch, frac, 1, offs, rows)
                             : 0u;
            const int hfb = (frac <= 0.0)
                                ? 2
                                : hetero_pick_fallback(ctx, op, key, total_work,
                                                       batch, split);
            if (hfb == 2) {
                hetero_tick_fallback(ctx, op, key);
                pthread_mutex_unlock(&ctx->lock);
                const float *px = (const float *)((const uint8_t *)xb.contents + x.off);
                const float *py =
                    yb != nil ? (const float *)((const uint8_t *)yb.contents + y.off) : NULL;
                const float *pc = (const float *)((const uint8_t *)cb_.contents + c_in.off);
                const float *psx = (const float *)((const uint8_t *)sxb.contents + sx.off);
                const float *psy =
                    syb != nil ? (const float *)((const uint8_t *)syb.contents + sy.off) : NULL;
                float *pf = (float *)((uint8_t *)fb.contents + f_out.off);
                bm_status st = bm_nufft_cpu_type3_range(
                    dim, px, py, pc, m, psx, psy, k, 0u, batch, isign, w, flags,
                    hfx, hfy, pf, th, NULL, NULL);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = batch;
                    info->grid_n0 = nfx;
                    info->grid_n1 = nfy;
                    info->grid_n2 = 1u;
                    info->output_peak = host_peak_c32(pf, (size_t)batch * k);
                    info->bytes_in = bc + (uint64_t)dim * (bx + bs);
                    info->bytes_out = bf;
                }
                return st;
            }
            if (split > 0u) {
                if (hfb == 1) {
                    hetero_tick_fallback(ctx, op, key);
                } else {
                    g_items = split;
                    do_cal = want_hetero_cal_wait(ctx, op, key);
                }
            }
        }

        nufft_need nd;
        memset(&nd, 0, sizeof nd);
        add_type3_need(&nd, dim, m, nfx, nfy, w, g_items, pbc, 0);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cmd =
            [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (cmd == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), ctx->sync_scratch->_sh[NS_STAT], 0u, 1u);
        enc_type3_core(enc, lazy_cache_get(ctx), ctx->sync_scratch, dim, xb, x.off, yb,
                       y.off, cb_, c_in.off, sxb, sx.off, syb, sy.off, fb,
                       f_out.off, ipx, ipy, m, k, nfx, nfy, w, g_items, isign,
                       pbc);
        [enc endEncoding];

        const uint32_t c_items = batch - g_items;
        double gpu_ns = 0.0;
        bm_status cst = BM_OK, gst = BM_OK;
        if (c_items > 0u) {
            const uint64_t t_sub = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!do_cal && info == NULL) {
                sig = ++ctx->signal;
                [cmd encodeSignalEvent:ctx->event value:sig];
            }
            [cmd commit];
            const uint64_t t_c0 = bm_cpu_now_ns();
            const float *px = (const float *)((const uint8_t *)xb.contents + x.off);
            const float *py =
                yb != nil ? (const float *)((const uint8_t *)yb.contents + y.off) : NULL;
            const float *pc = (const float *)((const uint8_t *)cb_.contents + c_in.off);
            const float *psx = (const float *)((const uint8_t *)sxb.contents + sx.off);
            const float *psy =
                syb != nil ? (const float *)((const uint8_t *)syb.contents + sy.off) : NULL;
            float *pf = (float *)((uint8_t *)fb.contents + f_out.off);
            cst = bm_nufft_cpu_type3_range(dim, px, py, pc, m, psx, psy, k,
                                           g_items, batch, isign, w, flags, hfx,
                                           hfy, pf, th, NULL, NULL);
            const uint64_t t_c1 = bm_cpu_now_ns();
            if (do_cal || info != NULL) {
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                const uint64_t t_end = bm_cpu_now_ns();
                const CFTimeInterval gs = cmd.GPUStartTime;
                const CFTimeInterval ge = cmd.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                const uint64_t wall = t_end - t_sub;
                const uint64_t oh =
                    (t_end > t_c1 + 5000ull && wall > (uint64_t)gpu_ns)
                        ? (wall - (uint64_t)gpu_ns)
                        : 0ull;
                hetero_record(ctx, op, key,
                              total_work * ((double)g_items / (double)batch),
                              total_work * ((double)c_items / (double)batch),
                              (uint64_t)gpu_ns, t_c1 - t_c0, oh, 1);
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cmd.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
                hetero_record(ctx, op, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0);
            }
        } else {
            gst = commit_and_wait_locked(ctx, cmd, info != NULL ? &gpu_ns : NULL);
        }
        if (gst == BM_OK) {
            const uint32_t fl =
                ((const uint32_t *)ctx->sync_scratch->_sh[NS_STAT].contents)[0];
            gst = decode_stat_word(fl);
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_status st = merge_status(gst, cst);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->grid_n0 = nfx;
            info->grid_n1 = nfy;
            info->grid_n2 = 1u;
            info->gpu_ns = gpu_ns;
            if (!is_private_buf(fb)) {
                const float *pf =
                    (const float *)((const uint8_t *)fb.contents + f_out.off);
                info->output_peak = host_peak_c32(pf, (size_t)batch * k);
            }
            info->bytes_in = bc + (uint64_t)dim * (bx + bs);
            info->bytes_out = bf;
        }
        return st;
    }
}

bm_status bm_gpu_nufft_type3_1d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf c, uint32_t m, bm_nufft_buf s,
                                    uint32_t k, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    bm_nufft_buf nil_b = {NULL, 0u};
    return gpu_type3_sync_common(1u, ctx, x, nil_b, c, m, s, nil_b, k, batch,
                                 isign, f_out, params, info);
}

bm_status bm_gpu_nufft_type3_2d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf c, uint32_t m,
                                    bm_nufft_buf sx, bm_nufft_buf sy,
                                    uint32_t k, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info)
{
    return gpu_type3_sync_common(2u, ctx, x, y, c, m, sx, sy, k, batch, isign,
                                 f_out, params, info);
}

bm_status bm_gpu_nufft_czt_c32(bm_gpu_nufft *ctx, bm_nufft_buf x_in,
                               uint32_t n_in, uint32_t n_out, uint32_t batch,
                               float a_re, float a_im, float w_re, float w_im,
                               bm_nufft_buf y_out,
                               const bm_nufft_params *params,
                               bm_nufft_info *info)
{
    if (ctx == NULL || x_in.buf == NULL || y_out.buf == NULL || n_in == 0u ||
        n_out == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_nufft_params_check(params, BM_NUFFT_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (!isfinite(a_re) || !isfinite(a_im) || !isfinite(w_re) ||
        !isfinite(w_im)) {
        return BM_ERR_NONFINITE;
    }
    const uint32_t L = bm_nufft_czt_fft_len(n_in, n_out);
    if (L == 0u || batch > BM_NUFFT_MAX_BATCH) return BM_ERR_RANGE;
    uint64_t bi = 0ull, bo = 0ull;
    if (mul_u64_ovf((uint64_t)batch * n_in, 8ull, &bi) ||
        mul_u64_ovf((uint64_t)batch * n_out, 8ull, &bo) ||
        bi > BM_NUFFT_MAX_BYTES || bo > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_in.buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_out.buf;
        if (!check_range(xb, x_in.off, (size_t)bi) ||
            !check_range(yb, y_out.off, (size_t)bo) ||
            bufs_overlap(yb, y_out.off, (size_t)bo, xb, x_in.off, (size_t)bi)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(xb) || is_private_buf(yb);
        if (any_priv &&
            (ctx->mode == BM_NUFFT_CPU || ctx->mode == BM_NUFFT_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t th =
            bm_nufft_resolve_threads(params != NULL ? params->threads : 0u);
        const bm_nufft_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * L, 4096ull);

        if (eff == BM_NUFFT_CPU) {
            const float *px = (const float *)((const uint8_t *)xb.contents + x_in.off);
            float *py = (float *)((uint8_t *)yb.contents + y_out.off);
            bm_status st = bm_nufft_cpu_czt_range(px, n_in, n_out, 0u, batch,
                                                  a_re, a_im, w_re, w_im, py, th);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = batch;
                info->grid_n0 = L;
                info->grid_n1 = 1u;
                info->grid_n2 = 1u;
                info->output_peak = host_peak_c32(py, (size_t)batch * n_out);
                info->bytes_in = bi;
                info->bytes_out = bo;
            }
            return st;
        }

        BmNufftCztEntry *cz = nil;
        bm_status cst0 = get_czt_entry(lazy_cache_get(ctx), ctx->dev, n_in, n_out, L,
                                       a_re, a_im, w_re, w_im, &cz);
        if (cst0 != BM_OK) {
            // Check input finiteness ONLY on error so NONFINITE > RANGE across
            // both Shared and Private buffers with zero hot-path overhead!
            if (cst0 == BM_ERR_RANGE) {
                if (!is_private_buf(xb)) {
                    const float *px = (const float *)((const uint8_t *)xb.contents + x_in.off);
                    for (size_t i = 0u; i < (size_t)batch * n_in * 2u; i++) {
                        if (!isfinite(px[i])) return BM_ERR_NONFINITE;
                    }
                } else {
                    pthread_mutex_lock(&ctx->lock);
                    bm_status fst = gpu_check_private_finite_f32_locked(
                        ctx, xb, x_in.off, (uint64_t)batch * n_in * 2ull);
                    pthread_mutex_unlock(&ctx->lock);
                    if (fst == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
                }
            }
            return cst0;
        }

        pthread_mutex_lock(&ctx->lock);
        uint32_t g_items = batch;
        const uint64_t key = shape_key(NOP_CZT, n_in, n_out, batch);
        const double total_work = (double)batch * (double)L;
        int do_cal = 0;

        if (eff == BM_NUFFT_HETERO && batch >= 2u) {
            const double frac = hetero_choose_frac(ctx, NOP_CZT, key, total_work, 0.72);
            const size_t offs[1] = {y_out.off};
            const uint64_t rows[1] = {(uint64_t)n_out * 8ull};
            const uint32_t split =
                (frac > 0.0) ? align_hetero_split_multi(batch, frac, 1, offs, rows)
                             : 0u;
            const int tiny_unsplit_cpu =
                (split == 0u && (uint64_t)batch * L <= 32768ull &&
                 ctx->user_split_frac == 0.0f);
            const int fb = (frac <= 0.0 || tiny_unsplit_cpu)
                               ? 2
                               : hetero_pick_fallback(ctx, NOP_CZT, key,
                                                      total_work, batch, split);
            if (fb == 2) {
                hetero_tick_fallback(ctx, NOP_CZT, key);
                pthread_mutex_unlock(&ctx->lock);
                const float *px = (const float *)((const uint8_t *)xb.contents + x_in.off);
                float *py = (float *)((uint8_t *)yb.contents + y_out.off);
                bm_status st = bm_nufft_cpu_czt_range(
                    px, n_in, n_out, 0u, batch, a_re, a_im, w_re, w_im, py, th);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = batch;
                    info->grid_n0 = L;
                    info->grid_n1 = 1u;
                    info->grid_n2 = 1u;
                    info->output_peak = host_peak_c32(py, (size_t)batch * n_out);
                    info->bytes_in = bi;
                    info->bytes_out = bo;
                }
                return st;
            }
            if (split > 0u) {
                if (fb == 1) {
                    hetero_tick_fallback(ctx, NOP_CZT, key);
                } else {
                    g_items = split;
                    do_cal = want_hetero_cal_wait(ctx, NOP_CZT, key);
                }
            }
        }

        nufft_need nd;
        memset(&nd, 0, sizeof nd);
        add_czt_need(&nd, L, g_items, 0);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cmd =
            [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (cmd == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), ctx->sync_scratch->_sh[NS_STAT], 0u, 1u);
        enc_czt_core(enc, lazy_cache_get(ctx), ctx->sync_scratch, cz, xb, x_in.off, yb,
                     y_out.off, n_in, n_out, L, g_items);
        [enc endEncoding];

        const uint32_t c_items = batch - g_items;
        double gpu_ns = 0.0;
        bm_status cst = BM_OK, gst = BM_OK;
        if (c_items > 0u) {
            const uint64_t t_sub = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!do_cal && info == NULL) {
                sig = ++ctx->signal;
                [cmd encodeSignalEvent:ctx->event value:sig];
            }
            [cmd commit];
            const uint64_t t_c0 = bm_cpu_now_ns();
            const float *px = (const float *)((const uint8_t *)xb.contents + x_in.off);
            float *py = (float *)((uint8_t *)yb.contents + y_out.off);
            cst = bm_nufft_cpu_czt_range(px, n_in, n_out, g_items, batch, a_re,
                                         a_im, w_re, w_im, py, th);
            const uint64_t t_c1 = bm_cpu_now_ns();
            if (do_cal || info != NULL) {
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                const uint64_t t_end = bm_cpu_now_ns();
                const CFTimeInterval gs = cmd.GPUStartTime;
                const CFTimeInterval ge = cmd.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                const uint64_t wall = t_end - t_sub;
                const uint64_t oh =
                    (t_end > t_c1 + 5000ull && wall > (uint64_t)gpu_ns)
                        ? (wall - (uint64_t)gpu_ns)
                        : 0ull;
                hetero_record(ctx, NOP_CZT, key, (double)g_items * L,
                              (double)c_items * L, (uint64_t)gpu_ns,
                              t_c1 - t_c0, oh, 1);
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cmd.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
                hetero_record(ctx, NOP_CZT, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0);
            }
        } else {
            gst = commit_and_wait_locked(ctx, cmd, info != NULL ? &gpu_ns : NULL);
        }
        if (gst == BM_OK) {
            const uint32_t fl =
                ((const uint32_t *)ctx->sync_scratch->_sh[NS_STAT].contents)[0];
            gst = decode_stat_word(fl);
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_status st = merge_status(gst, cst);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->grid_n0 = L;
            info->grid_n1 = 1u;
            info->grid_n2 = 1u;
            info->gpu_ns = gpu_ns;
            if (!is_private_buf(yb)) {
                const float *py =
                    (const float *)((const uint8_t *)yb.contents + y_out.off);
                info->output_peak = host_peak_c32(py, (size_t)batch * n_out);
            }
            info->bytes_in = bi;
            info->bytes_out = bo;
        }
        return st;
    }
}

bm_status bm_gpu_nufft_recon_2d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf y_meas,
                                    bm_nufft_buf w_in, uint32_t m, uint32_t nx,
                                    uint32_t ny, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf x_out,
                                    bm_nufft_buf w_out,
                                    const bm_nufft_recon_params *params,
                                    bm_nufft_info *info)
{
    if (ctx == NULL || x.buf == NULL || y.buf == NULL || y_meas.buf == NULL ||
        x_out.buf == NULL || m == 0u || nx == 0u || ny == 0u || batch == 0u ||
        !valid_sign(isign)) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_nufft_recon_params_check(params);
    if (pst != BM_OK) return pst;
    if (m > BM_NUFFT_MAX_POINTS || batch > BM_NUFFT_MAX_BATCH ||
        nx > BM_NUFFT_MAX_2D || ny > BM_NUFFT_MAX_2D) {
        return BM_ERR_RANGE;
    }
    const uint32_t w_ker =
        resolve_width(params != NULL ? params->kernel_width : 0u);
    const uint32_t flags = params != NULL ? params->flags : 0u;
    const int pbc = (flags & BM_NUFFT_FLAG_PER_BATCH_COORDS) != 0u;
    const int fft_order = (flags & BM_NUFFT_FLAG_FFT_ORDER) != 0u;
    const int fixed_iters = (flags & BM_NUFFT_FLAG_RECON_FIXED_ITERS) != 0u;
    const uint32_t pm_iters =
        params != NULL ? params->pm_iters : BM_NUFFT_DEFAULT_PM_ITERS;
    const uint32_t cg_iters =
        (params != NULL && params->cg_iters > 0u) ? params->cg_iters
                                                  : BM_NUFFT_DEFAULT_CG_ITERS;
    const float lambda = params != NULL ? params->lambda : 0.0f;
    const float cg_tol = params != NULL ? params->cg_tol : BM_NUFFT_DEFAULT_CG_TOL;

    uint64_t bm_b = 0ull, bx_b = 0ull, bc_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * m, 8ull, &bm_b) ||
        mul_u64_ovf((uint64_t)batch * nx * ny, 8ull, &bx_b) ||
        mul_u64_ovf((uint64_t)(pbc ? batch : 1u) * m, 4ull, &bc_b) ||
        bm_b > BM_NUFFT_MAX_BYTES || bx_b > BM_NUFFT_MAX_BYTES ||
        bc_b > BM_NUFFT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x.buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y.buf;
        id<MTLBuffer> ymb = (__bridge id<MTLBuffer>)y_meas.buf;
        id<MTLBuffer> winb = (__bridge id<MTLBuffer>)w_in.buf;
        id<MTLBuffer> xob = (__bridge id<MTLBuffer>)x_out.buf;
        id<MTLBuffer> wob = (__bridge id<MTLBuffer>)w_out.buf;
        if (!check_range(xb, x.off, (size_t)bc_b) ||
            !check_range(yb, y.off, (size_t)bc_b) ||
            !check_range(ymb, y_meas.off, (size_t)bm_b) ||
            (winb != nil && !check_range(winb, w_in.off, (size_t)bc_b)) ||
            !check_range(xob, x_out.off, (size_t)bx_b) ||
            (wob != nil && !check_range(wob, w_out.off, (size_t)bc_b))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(xob, x_out.off, (size_t)bx_b, ymb, y_meas.off, (size_t)bm_b) ||
            bufs_overlap(xob, x_out.off, (size_t)bx_b, xb, x.off, (size_t)bc_b) ||
            bufs_overlap(xob, x_out.off, (size_t)bx_b, yb, y.off, (size_t)bc_b) ||
            (winb != nil &&
             bufs_overlap(xob, x_out.off, (size_t)bx_b, winb, w_in.off, (size_t)bc_b)) ||
            (wob != nil &&
             (bufs_overlap(wob, w_out.off, (size_t)bc_b, xob, x_out.off, (size_t)bx_b) ||
              bufs_overlap(wob, w_out.off, (size_t)bc_b, ymb, y_meas.off, (size_t)bm_b) ||
              bufs_overlap(wob, w_out.off, (size_t)bc_b, xb, x.off, (size_t)bc_b) ||
              bufs_overlap(wob, w_out.off, (size_t)bc_b, yb, y.off, (size_t)bc_b) ||
              (winb != nil &&
               bufs_overlap(wob, w_out.off, (size_t)bc_b, winb, w_in.off, (size_t)bc_b))))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(xb) || is_private_buf(yb) ||
                             is_private_buf(ymb) || is_private_buf(winb) ||
                             is_private_buf(xob) || is_private_buf(wob);
        if (any_priv &&
            (ctx->mode == BM_NUFFT_CPU || ctx->mode == BM_NUFFT_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t th =
            bm_nufft_resolve_threads(params != NULL ? params->threads : 0u);
        uint32_t px = next_pow2_u32(2u * nx);
        uint32_t py = next_pow2_u32(2u * ny);
        if (px < 16u) px = 16u;
        if (py < 16u) py = 16u;
        const bm_nufft_mode eff = resolve_mode(
            ctx, any_priv, (uint64_t)batch * (m + (uint64_t)nx * ny * cg_iters),
            32768ull);

        if (eff == BM_NUFFT_CPU) {
            const float *p_x = (const float *)((const uint8_t *)xb.contents + x.off);
            const float *p_y = (const float *)((const uint8_t *)yb.contents + y.off);
            const float *p_ym = (const float *)((const uint8_t *)ymb.contents + y_meas.off);
            const float *p_wi =
                winb != nil ? (const float *)((const uint8_t *)winb.contents + w_in.off) : NULL;
            float *p_xo = (float *)((uint8_t *)xob.contents + x_out.off);
            float *p_wo =
                wob != nil ? (float *)((uint8_t *)wob.contents + w_out.off) : NULL;
            uint32_t it_u = 0u;
            double rr = 0.0;
            bm_status st = bm_nufft_cpu_recon_2d_range(
                p_x, p_y, p_ym, p_wi, m, nx, ny, 0u, batch, isign, p_xo, p_wo, 1,
                w_ker, flags, pm_iters, cg_iters, lambda, cg_tol, th, &it_u, &rr);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = batch;
                info->grid_n0 = px;
                info->grid_n1 = py;
                info->grid_n2 = 1u;
                info->iters_used = it_u;
                info->rel_residual = rr;
                info->output_peak = host_peak_c32(p_xo, (size_t)batch * nx * ny);
                info->bytes_in = bm_b + 2ull * bc_b + (winb != nil ? bc_b : 0ull);
                info->bytes_out = bx_b + (wob != nil ? bc_b : 0ull);
            }
            return st;
        }

        const uint32_t nfx = bm_nufft_fine_len(nx, w_ker);
        const uint32_t nfy = bm_nufft_fine_len(ny, w_ker);
        const uint32_t nf2x = bm_nufft_fine_len(2u * nx, w_ker);
        const uint32_t nf2y = bm_nufft_fine_len(2u * ny, w_ker);
        id<MTLBuffer> ipx = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, nx, nfx, w_ker, 0);
        id<MTLBuffer> ipy = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, ny, nfy, w_ker, 0);
        id<MTLBuffer> ip2x = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, 2u * nx, nf2x, w_ker, 0);
        id<MTLBuffer> ip2y = get_deconv_buf(lazy_cache_get(ctx), ctx->dev, 2u * ny, nf2y, w_ker, 0);
        if (!ipx || !ipy || !ip2x || !ip2y) return BM_ERR_METAL;

        pthread_mutex_lock(&ctx->lock);
        uint32_t g_items = batch;
        const uint64_t key =
            shape_key(NOP_RECON, (nx << 12) ^ ny, m, (batch << 10) | (cg_iters << 2) | (pbc ? 1u : 0u));
        const double total_work =
            (double)batch * ((double)m * w_ker + (double)px * py * cg_iters);
        int do_cal = 0;

        if (eff == BM_NUFFT_HETERO && batch >= 2u) {
            const double frac = hetero_choose_frac(ctx, NOP_RECON, key, total_work, 0.72);
            size_t offs[2] = {x_out.off, 0u};
            uint64_t rows[2] = {(uint64_t)nx * ny * 8ull, 0ull};
            int n_outs = 1;
            if (wob != nil && pbc) {
                offs[1] = w_out.off;
                rows[1] = (uint64_t)m * 4ull;
                n_outs = 2;
            }
            const uint32_t split =
                (frac > 0.0) ? align_hetero_split_multi(batch, frac, n_outs, offs, rows)
                             : 0u;
            const int fb = (frac <= 0.0)
                               ? 2
                               : hetero_pick_fallback(ctx, NOP_RECON, key,
                                                      total_work, batch, split);
            if (fb == 2) {
                hetero_tick_fallback(ctx, NOP_RECON, key);
                pthread_mutex_unlock(&ctx->lock);
                const float *p_x = (const float *)((const uint8_t *)xb.contents + x.off);
                const float *p_y = (const float *)((const uint8_t *)yb.contents + y.off);
                const float *p_ym = (const float *)((const uint8_t *)ymb.contents + y_meas.off);
                const float *p_wi =
                    winb != nil ? (const float *)((const uint8_t *)winb.contents + w_in.off) : NULL;
                float *p_xo = (float *)((uint8_t *)xob.contents + x_out.off);
                float *p_wo =
                    wob != nil ? (float *)((uint8_t *)wob.contents + w_out.off) : NULL;
                uint32_t it_u = 0u;
                double rr = 0.0;
                bm_status st = bm_nufft_cpu_recon_2d_range(
                    p_x, p_y, p_ym, p_wi, m, nx, ny, 0u, batch, isign, p_xo, p_wo,
                    1, w_ker, flags, pm_iters, cg_iters, lambda, cg_tol, th,
                    &it_u, &rr);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = batch;
                    info->grid_n0 = px;
                    info->grid_n1 = py;
                    info->grid_n2 = 1u;
                    info->iters_used = it_u;
                    info->rel_residual = rr;
                    info->output_peak = host_peak_c32(p_xo, (size_t)batch * nx * ny);
                    info->bytes_in = bm_b + 2ull * bc_b + (winb != nil ? bc_b : 0ull);
                    info->bytes_out = bx_b + (wob != nil ? bc_b : 0ull);
                }
                return st;
            }
            if (split > 0u) {
                if (fb == 1) {
                    hetero_tick_fallback(ctx, NOP_RECON, key);
                } else {
                    g_items = split;
                    do_cal = want_hetero_cal_wait(ctx, NOP_RECON, key);
                }
            }
        }

        nufft_need nd;
        memset(&nd, 0, sizeof nd);
        add_recon_need(&nd, m, nx, ny, w_ker, g_items, pbc, 0);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cmd =
            [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (cmd == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), ctx->sync_scratch->_sh[NS_STAT], 0u, 1u);
        enc_recon_2d_core(enc, lazy_cache_get(ctx), ctx->sync_scratch, xb, x.off, yb,
                          y.off, ymb, y_meas.off, winb, w_in.off, xob,
                          x_out.off, wob, w_out.off, ipx, ipy, ip2x, ip2y, m,
                          nx, ny, g_items, isign, w_ker, pm_iters, cg_iters,
                          lambda, cg_tol, fft_order, pbc, fixed_iters);
        [enc endEncoding];

        const uint32_t c_items = batch - g_items;
        double gpu_ns = 0.0;
        uint32_t cpu_it = 0u;
        double cpu_rr = 0.0;
        bm_status cst = BM_OK, gst = BM_OK;
        if (c_items > 0u) {
            const uint64_t t_sub = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!do_cal && info == NULL) {
                sig = ++ctx->signal;
                [cmd encodeSignalEvent:ctx->event value:sig];
            }
            [cmd commit];
            const uint64_t t_c0 = bm_cpu_now_ns();
            const float *p_x = (const float *)((const uint8_t *)xb.contents + x.off);
            const float *p_y = (const float *)((const uint8_t *)yb.contents + y.off);
            const float *p_ym = (const float *)((const uint8_t *)ymb.contents + y_meas.off);
            const float *p_wi =
                winb != nil ? (const float *)((const uint8_t *)winb.contents + w_in.off) : NULL;
            float *p_xo = (float *)((uint8_t *)xob.contents + x_out.off);
            float *p_wo =
                wob != nil ? (float *)((uint8_t *)wob.contents + w_out.off) : NULL;
            // GPU owns shared w_out write when !pbc -> CPU passes write_shared_w = 0!
            cst = bm_nufft_cpu_recon_2d_range(
                p_x, p_y, p_ym, p_wi, m, nx, ny, g_items, batch, isign, p_xo,
                p_wo, 0, w_ker, flags, pm_iters, cg_iters, lambda, cg_tol, th,
                &cpu_it, &cpu_rr);
            const uint64_t t_c1 = bm_cpu_now_ns();
            if (do_cal || info != NULL) {
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                const uint64_t t_end = bm_cpu_now_ns();
                const CFTimeInterval gs = cmd.GPUStartTime;
                const CFTimeInterval ge = cmd.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                const uint64_t wall = t_end - t_sub;
                const uint64_t oh =
                    (t_end > t_c1 + 5000ull && wall > (uint64_t)gpu_ns)
                        ? (wall - (uint64_t)gpu_ns)
                        : 0ull;
                hetero_record(ctx, NOP_RECON, key,
                              total_work * ((double)g_items / (double)batch),
                              total_work * ((double)c_items / (double)batch),
                              (uint64_t)gpu_ns, t_c1 - t_c0, oh, 1);
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cmd.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
                hetero_record(ctx, NOP_RECON, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0);
            }
        } else {
            gst = commit_and_wait_locked(ctx, cmd, info != NULL ? &gpu_ns : NULL);
        }
        uint32_t gpu_it = 0u;
        float gpu_rr = 0.0f;
        if (gst == BM_OK) {
            const uint32_t fl =
                ((const uint32_t *)ctx->sync_scratch->_sh[NS_STAT].contents)[0];
            gst = decode_stat_word(fl);
            if (gst == BM_OK) {
                const uint32_t *ma =
                    (const uint32_t *)ctx->sync_scratch->_sh[NS_RC_META].contents;
                gpu_it = ma[0];
                memcpy(&gpu_rr, &ma[1], sizeof gpu_rr);
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_status st = merge_status(gst, cst);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->grid_n0 = px;
            info->grid_n1 = py;
            info->grid_n2 = 1u;
            info->iters_used = gpu_it > cpu_it ? gpu_it : cpu_it;
            info->rel_residual =
                (double)gpu_rr > cpu_rr ? (double)gpu_rr : cpu_rr;
            info->gpu_ns = gpu_ns;
            if (!is_private_buf(xob)) {
                const float *p_xo =
                    (const float *)((const uint8_t *)xob.contents + x_out.off);
                info->output_peak = host_peak_c32(p_xo, (size_t)batch * nx * ny);
            }
            info->bytes_in = bm_b + 2ull * bc_b + (winb != nil ? bc_b : 0ull);
            info->bytes_out = bx_b + (wob != nil ? bc_b : 0ull);
        }
        return st;
    }
}
