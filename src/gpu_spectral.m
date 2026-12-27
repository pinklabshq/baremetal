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

#include <baremetal/spectral.h>
#include <baremetal/timing.h>

// Hidden CPU helpers from src/cpu_spectral.c for unified-memory HETERO and
// bit-identical Kassam-Trefethen ETDRK4 weights.
__attribute__((visibility("hidden"))) void
bm_spectral_ks1d_etdrk4_weights(uint32_t n, float dt, float lx, uint32_t flags,
                                float *w_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_spectral_cheb_diff_range_f32(const bm_spectral_cheb_diff_desc *desc,
                                    const float *in, float *out,
                                    uint32_t item_start, uint32_t item_end,
                                    double *l2_sq_out, double *max_abs_out,
                                    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_spectral_poisson2d_range_f32(const bm_spectral_poisson2d_desc *desc,
                                    const float *rhs, float *u_out,
                                    uint32_t b_start, uint32_t b_end,
                                    double *l2_sq_out, double *max_abs_out,
                                    double *rhs_sum_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_spectral_ns2d_range_f32(const bm_spectral_ns2d_desc *desc,
                               const float *omega_in, float *omega_out,
                               float *ux_out, float *uy_out, uint32_t b_start,
                               uint32_t b_end, double *ke_sum_out,
                               double *ens_sum_out, double *max_abs_out,
                               uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_spectral_nls2d_range_f32(const bm_spectral_nls2d_desc *desc,
                                const float *psi_in, const float *potential,
                                float *psi_out, uint32_t b_start,
                                uint32_t b_end, double *mass_sum_out,
                                double *max_abs_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_spectral_ks1d_range_f32(const bm_spectral_ks1d_desc *desc,
                               const float *u_in, float *u_out,
                               uint32_t b_start, uint32_t b_end,
                               double *mass_sum_out, double *l2_sq_out,
                               double *max_abs_out, uint32_t threads);

#define SPECTRAL_GPU_PI 3.14159265358979323846264338327950288
#define SPECTRAL_GPU_TWO_PI 6.28318530717958647692528676655900577
#define SPECTRAL_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define SPECTRAL_HETERO_CAL_CALLS 6u
#define SPECTRAL_HETERO_RATE_WEIGHT 0.25
#define SPECTRAL_HETERO_SNAP_RATIO 1.35
#define SPECTRAL_HETERO_OH_CAP_NS 250000ull
#define SPECTRAL_HETERO_MIN_FRAC 0.10
#define SPECTRAL_HETERO_MAX_FRAC 0.96
#define SPECTRAL_HETERO_HYSTERESIS 0.015
#define SPECTRAL_RED_TG 256u
#define SPECTRAL_TW_C2C_TOTAL 8188u
#define SPECTRAL_TW_HALF_TOTAL 4105u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_spectral_mode m)
{
    return m >= BM_SPECTRAL_AUTO && m <= BM_SPECTRAL_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range4(id<MTLBuffer> buf, size_t off, size_t bytes)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || bytes > buf.length - off) return 0;
    return 1;
}

typedef struct mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} mtl_range;

static inline int mtl_ranges_overlap(mtl_range a, mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mtl_range *outs, size_t n_outs,
                              const mtl_range *ins, size_t n_ins)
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

static inline bm_status check_pso_tg(id<MTLComputePipelineState> pso,
                                     NSUInteger want)
{
    if (pso == nil || pso.maxTotalThreadsPerThreadgroup < want) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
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

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t mix_key(uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    uint64_t h = a * 0x9e3779b97f4a7c15ull;
    h ^= (b + 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2));
    h ^= (c + 0x94d049bb133111ebull + (h << 6) + (h >> 2));
    h ^= (d + 0x517cc1b727220a95ull + (h << 6) + (h >> 2));
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

static inline uint32_t f32_bits(float v)
{
    uint32_t b = 0u;
    memcpy(&b, &v, sizeof b);
    return b;
}

static inline uint32_t fft_tg_threads_for(uint32_t m)
{
    if (m <= 256u) return 32u;
    if (m == 512u) return 64u;
    if (m == 1024u) return 128u;
    return 256u; // m == 2048 or 4096
}

static inline void fft_pack_1d(uint32_t m, uint32_t *rows_per_tg,
                               uint32_t *t_per_row)
{
    *rows_per_tg = 1u;
    *t_per_row = fft_tg_threads_for(m);
}

static inline void fft_col_cfg(uint32_t ny, uint32_t *k_cols, uint32_t *t_col)
{
    if (ny <= 128u) {
        *k_cols = 8u;
        *t_col = 32u;
    } else if (ny == 256u) {
        *k_cols = 4u;
        *t_col = 32u;
    } else if (ny == 512u) {
        *k_cols = 4u;
        *t_col = 64u;
    } else if (ny == 1024u) {
        *k_cols = 2u;
        *t_col = 128u;
    } else {
        *k_cols = 1u;
        *t_col = 256u;
    }
}

typedef struct gpu_trans_p {
    uint32_t batch;
    uint32_t h;
    uint32_t w;
    uint32_t src_b_start;
    uint32_t dst_b_start;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_trans_p;

// ---------------------------------------------------------------------------
// Host <-> MSL Parameter & Shared State Structs
// ---------------------------------------------------------------------------

typedef struct gpu_spectral_state {
    uint32_t err_flags; // bit0 = nonfinite, bit1 = range
    uint32_t pad0;
    float s0_hi, s0_lo; // primary 48-bit TwoSum stat (l2_sq / ke / mass)
    float s1_hi, s1_lo; // secondary stat (max_abs / enstrophy)
    float s2_hi, s2_lo; // tertiary stat (rhs_sum / max_abs_omega / mean_mass)
} gpu_spectral_state;

typedef struct gpu_cheb_p {
    uint32_t n_items; // rows (AXIS_X) or batch (Y/LAPLACIAN)
    uint32_t ny;
    uint32_t nx;
    uint32_t m;      // nx - 1 (X) or ny - 1 (Y)
    uint32_t order;  // 0, 1, 2
    uint32_t inv;    // 1 if order==0 && INVERSE
    uint32_t add_to; // 1 for Laplacian Y pass (out += d^2/dy^2)
    uint32_t tw_c2c_off;
    uint32_t tw_half_off;
    uint32_t item_start;
    float scale;
    float pad0;
} gpu_cheb_p;

typedef struct gpu_fft2d_p {
    uint32_t batch;
    uint32_t ny;
    uint32_t nx;
    uint32_t nxh;         // nx / 2 + 1
    uint32_t nyh;         // ny / 2 + 1
    uint32_t m;           // active C2C length (nx/2 or ny or nx-1)
    uint32_t tw_c2c_off;
    uint32_t tw_half_off;
    uint32_t cols_per_tg;
    uint32_t dealias;
    uint32_t flags;       // mode selector
    uint32_t b_start;
    float scale;
    float alpha;
    float dkx;
    float dky;
    float inv_sx2;
    float dt;
    float nu;
    float g;
} gpu_fft2d_p;

typedef struct gpu_ks_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t n;
    uint32_t m; // n / 2
    uint32_t n_steps;
    uint32_t tw_c2c_off;
    uint32_t tw_half_off;
    uint32_t pad0;
    float inv_n;
    float dx;
    float pad1;
    float pad2;
} gpu_ks_p;

typedef struct gpu_ks_w {
    float E, E2, Q, f1, f2, f3, neg_half_k, dealias;
} gpu_ks_w;

typedef struct gpu_sum_p {
    uint32_t count;
    uint32_t count_b;
    uint32_t ny;
    uint32_t nx;
    uint32_t write_sum;
    uint32_t mode;
    float dkx;
    float dky;
    float scale0;
    float scale1;
} gpu_sum_p;

// ---------------------------------------------------------------------------
// MSL Part 1: 48-Bit TwoSum, Safe Stockham FFT (M = 4..4096), R2C/C2R/DCT-I
// ---------------------------------------------------------------------------

static NSString *spectral_msl_part1(void)
{
    static const char *s =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint SP_RED_TG = 256u;\n"
        "\n"
        "struct SpState {\n"
        "    uint err_flags, pad0;\n"
        "    float s0_hi, s0_lo;\n"
        "    float s1_hi, s1_lo;\n"
        "    float s2_hi, s2_lo;\n"
        "};\n"
        "struct PCheb {\n"
        "    uint n_items, ny, nx, m, order, inv, add_to;\n"
        "    uint tw_c2c_off, tw_half_off, item_start;\n"
        "    float scale, pad0;\n"
        "};\n"
        "struct PFft2d {\n"
        "    uint batch, ny, nx, nxh, nyh, m;\n"
        "    uint tw_c2c_off, tw_half_off, cols_per_tg, dealias, flags, b_start;\n"
        "    float scale, alpha, dkx, dky, inv_sx2, dt, nu, g;\n"
        "};\n"
        "struct PKs {\n"
        "    uint b_start, b_count, n, m, n_steps;\n"
        "    uint tw_c2c_off, tw_half_off, pad0;\n"
        "    float inv_n, dx, pad1, pad2;\n"
        "};\n"
        "struct KsW {\n"
        "    float E, E2, Q, f1, f2, f3, neg_half_k, dealias;\n"
        "};\n"
        "struct PSum {\n"
        "    uint count, count_b, ny, nx, write_sum, mode;\n"
        "    float dkx, dky, scale0, scale1;\n"
        "};\n"
        "struct PTrans {\n"
        "    uint batch, h, w, src_b_start, dst_b_start, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    float2 t = df_two_sum(a.y, b.y);\n"
        "    s.y += t.x;\n"
        "    s = df_two_sum(s.x, s.y);\n"
        "    s.y += t.y;\n"
        "    return df_two_sum(s.x, s.y);\n"
        "}\n"
        "static inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 s = df_two_sum(a.x, b);\n"
        "    return df_two_sum(s.x, s.y + a.y);\n"
        "}\n"
        "static inline float2 df_from_u32(uint v) {\n"
        "    return df_two_sum(float(v & 0xFFFF0000u), float(v & 0x0000FFFFu));\n"
        "}\n"
        "static inline float df_to_f(float2 a) { return a.x + a.y; }\n"
        "static inline float df_div_f(float2 a, float2 b) {\n"
        "    float q = a.x / b.x;\n"
        "    float r = (a.x - q * b.x) + (a.y - q * b.y);\n"
        "    return q + r / b.x;\n"
        "}\n"
        "static inline float safe_hypot2(float a, float b) {\n"
        "    float aa = fabs(a), ab = fabs(b);\n"
        "    float mx = max(aa, ab);\n"
        "    if (mx == 0.0f) return 0.0f;\n"
        "    float ra = aa / mx, rb = ab / mx;\n"
        "    return mx * sqrt(fma(ra, ra, rb * rb));\n"
        "}\n"
        "static inline void mark_nf(device SpState *st) {\n"
        "    atomic_fetch_or_explicit((device atomic_uint *)&st->err_flags, 1u,\n"
        "                             memory_order_relaxed);\n"
        "}\n"
        "static inline uint swz16(uint i) {\n"
        "    return i ^ (((i >> 4) ^ (i >> 8)) & 15u);\n"
        "}\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 cmul_tw(float2 a, float2 w, bool inv) {\n"
        "    float wi = inv ? -w.y : w.y;\n"
        "    return float2(fma(a.x, w.x, -a.y * wi), fma(a.x, wi, a.y * w.x));\n"
        "}\n"
        "\n"
        "static inline void radix4(thread float2 &x0, thread float2 &x1,\n"
        "                          thread float2 &x2, thread float2 &x3, bool inv) {\n"
        "    float2 a0 = x0 + x2, a1 = x0 - x2;\n"
        "    float2 a2 = x1 + x3, a3 = x1 - x3;\n"
        "    x0 = a0 + a2; x2 = a0 - a2;\n"
        "    if (!inv) {\n"
        "        x1 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "        x3 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "    } else {\n"
        "        x1 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "        x3 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "    }\n"
        "}\n"
        "static inline void radix8(thread float2 &x0, thread float2 &x1,\n"
        "                          thread float2 &x2, thread float2 &x3,\n"
        "                          thread float2 &x4, thread float2 &x5,\n"
        "                          thread float2 &x6, thread float2 &x7, bool inv) {\n"
        "    const float c8 = 0.7071067811865475244f;\n"
        "    float2 a0 = x0, a1 = x2, a2 = x4, a3 = x6;\n"
        "    radix4(a0, a1, a2, a3, inv);\n"
        "    float2 b0 = x1, b1 = x3, b2 = x5, b3 = x7;\n"
        "    radix4(b0, b1, b2, b3, inv);\n"
        "    x0 = a0 + b0; x4 = a0 - b0;\n"
        "    float2 t1, t2, t3;\n"
        "    if (!inv) {\n"
        "        t1 = float2((b1.x + b1.y) * c8, (b1.y - b1.x) * c8);\n"
        "        t2 = float2(b2.y, -b2.x);\n"
        "        t3 = float2((b3.y - b3.x) * c8, -(b3.x + b3.y) * c8);\n"
        "    } else {\n"
        "        t1 = float2((b1.x - b1.y) * c8, (b1.x + b1.y) * c8);\n"
        "        t2 = float2(-b2.y, b2.x);\n"
        "        t3 = float2(-(b3.x + b3.y) * c8, (b3.x - b3.y) * c8);\n"
        "    }\n"
        "    x1 = a1 + t1; x5 = a1 - t1;\n"
        "    x2 = a2 + t2; x6 = a2 - t2;\n"
        "    x3 = a3 + t3; x7 = a3 - t3;\n"
        "}\n"
        "static inline void radix16(\n"
        "    thread float2 &x0,  thread float2 &x1,  thread float2 &x2,  thread float2 &x3,\n"
        "    thread float2 &x4,  thread float2 &x5,  thread float2 &x6,  thread float2 &x7,\n"
        "    thread float2 &x8,  thread float2 &x9,  thread float2 &x10, thread float2 &x11,\n"
        "    thread float2 &x12, thread float2 &x13, thread float2 &x14, thread float2 &x15,\n"
        "    bool inv) {\n"
        "    radix4(x0, x4, x8,  x12, inv);\n"
        "    radix4(x1, x5, x9,  x13, inv);\n"
        "    radix4(x2, x6, x10, x14, inv);\n"
        "    radix4(x3, x7, x11, x15, inv);\n"
        "    const float c1 = 0.9238795325112867561f;\n"
        "    const float c2 = 0.7071067811865475244f;\n"
        "    if (!inv) {\n"
        "        const float s1 = -0.3826834323650897717f;\n"
        "        x5  = cmul(x5,  float2(c1, s1));\n"
        "        x6  = float2((x6.x + x6.y) * c2, (x6.y - x6.x) * c2);\n"
        "        x7  = cmul(x7,  float2(-s1, -c1));\n"
        "        x9  = float2((x9.x + x9.y) * c2, (x9.y - x9.x) * c2);\n"
        "        x10 = float2(x10.y, -x10.x);\n"
        "        x11 = float2((x11.y - x11.x) * c2, -(x11.x + x11.y) * c2);\n"
        "        x13 = cmul(x13, float2(-s1, -c1));\n"
        "        x14 = float2((x14.y - x14.x) * c2, -(x14.x + x14.y) * c2);\n"
        "        x15 = cmul(x15, float2(-c1, -s1));\n"
        "    } else {\n"
        "        const float s1 = 0.3826834323650897717f;\n"
        "        x5  = cmul(x5,  float2(c1, s1));\n"
        "        x6  = float2((x6.x - x6.y) * c2, (x6.x + x6.y) * c2);\n"
        "        x7  = cmul(x7,  float2(s1, c1));\n"
        "        x9  = float2((x9.x - x9.y) * c2, (x9.x + x9.y) * c2);\n"
        "        x10 = float2(-x10.y, x10.x);\n"
        "        x11 = float2(-(x11.x + x11.y) * c2, (x11.x - x11.y) * c2);\n"
        "        x13 = cmul(x13, float2(s1, c1));\n"
        "        x14 = float2(-(x14.x + x14.y) * c2, (x14.x - x14.y) * c2);\n"
        "        x15 = cmul(x15, float2(-c1, -s1));\n"
        "    }\n"
        "    radix4(x0,  x1,  x2,  x3,  inv);\n"
        "    radix4(x4,  x5,  x6,  x7,  inv);\n"
        "    radix4(x8,  x9,  x10, x11, inv);\n"
        "    radix4(x12, x13, x14, x15, inv);\n"
        "    float2 t;\n"
        "    t=x1; x1=x4; x4=t;   t=x2; x2=x8; x8=t;   t=x3; x3=x12; x12=t;\n"
        "    t=x6; x6=x9; x9=t;   t=x7; x7=x13; x13=t; t=x11; x11=x14; x14=t;\n"
        "}\n"
        "\n"
        "// Stockham stages in swz16-addressed sm[base + ...].\n"
        "// Requires all threads in the threadgroup to participate in barriers.\n"
        "static inline void stage_r4_sm(threadgroup float2 *sm, uint base,\n"
        "                               uint N, uint M_cur, uint S, uint t,\n"
        "                               device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 2u;\n"
        "    const uint mask = N - 1u;\n"
        "    float2 v0=0, v1=0, v2=0, v3=0;\n"
        "    uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0 = sm[base + swz16((j + 0u * S) * M_cur + r)];\n"
        "        v1 = sm[base + swz16((j + 1u * S) * M_cur + r)];\n"
        "        v2 = sm[base + swz16((j + 2u * S) * M_cur + r)];\n"
        "        v3 = sm[base + swz16((j + 3u * S) * M_cur + r)];\n"
        "        if (M_cur > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1 = cmul_tw(v1, tw[(1u * step) & mask], inv);\n"
        "            v2 = cmul_tw(v2, tw[(2u * step) & mask], inv);\n"
        "            v3 = cmul_tw(v3, tw[(3u * step) & mask], inv);\n"
        "        }\n"
        "        radix4(v0, v1, v2, v3, inv);\n"
        "        ob = j * (4u * M_cur) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob + 0u * M_cur)] = v0;\n"
        "        sm[base + swz16(ob + 1u * M_cur)] = v1;\n"
        "        sm[base + swz16(ob + 2u * M_cur)] = v2;\n"
        "        sm[base + swz16(ob + 3u * M_cur)] = v3;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "static inline void stage_r8_sm(threadgroup float2 *sm, uint base,\n"
        "                               uint N, uint M_cur, uint S, uint t,\n"
        "                               device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 3u;\n"
        "    const uint mask = N - 1u;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0 = sm[base + swz16((j + 0u * S) * M_cur + r)];\n"
        "        v1 = sm[base + swz16((j + 1u * S) * M_cur + r)];\n"
        "        v2 = sm[base + swz16((j + 2u * S) * M_cur + r)];\n"
        "        v3 = sm[base + swz16((j + 3u * S) * M_cur + r)];\n"
        "        v4 = sm[base + swz16((j + 4u * S) * M_cur + r)];\n"
        "        v5 = sm[base + swz16((j + 5u * S) * M_cur + r)];\n"
        "        v6 = sm[base + swz16((j + 6u * S) * M_cur + r)];\n"
        "        v7 = sm[base + swz16((j + 7u * S) * M_cur + r)];\n"
        "        if (M_cur > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1 = cmul_tw(v1, tw[(1u * step) & mask], inv);\n"
        "            v2 = cmul_tw(v2, tw[(2u * step) & mask], inv);\n"
        "            v3 = cmul_tw(v3, tw[(3u * step) & mask], inv);\n"
        "            v4 = cmul_tw(v4, tw[(4u * step) & mask], inv);\n"
        "            v5 = cmul_tw(v5, tw[(5u * step) & mask], inv);\n"
        "            v6 = cmul_tw(v6, tw[(6u * step) & mask], inv);\n"
        "            v7 = cmul_tw(v7, tw[(7u * step) & mask], inv);\n"
        "        }\n"
        "        radix8(v0, v1, v2, v3, v4, v5, v6, v7, inv);\n"
        "        ob = j * (8u * M_cur) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob + 0u * M_cur)] = v0; sm[base + swz16(ob + 1u * M_cur)] = v1;\n"
        "        sm[base + swz16(ob + 2u * M_cur)] = v2; sm[base + swz16(ob + 3u * M_cur)] = v3;\n"
        "        sm[base + swz16(ob + 4u * M_cur)] = v4; sm[base + swz16(ob + 5u * M_cur)] = v5;\n"
        "        sm[base + swz16(ob + 6u * M_cur)] = v6; sm[base + swz16(ob + 7u * M_cur)] = v7;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "static inline void stage_r16_sm(threadgroup float2 *sm, uint base,\n"
        "                                uint N, uint M_cur, uint S, uint t,\n"
        "                                device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 4u;\n"
        "    const uint mask = N - 1u;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;\n"
        "    uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0  = sm[base + swz16((j +  0u * S) * M_cur + r)];\n"
        "        v1  = sm[base + swz16((j +  1u * S) * M_cur + r)];\n"
        "        v2  = sm[base + swz16((j +  2u * S) * M_cur + r)];\n"
        "        v3  = sm[base + swz16((j +  3u * S) * M_cur + r)];\n"
        "        v4  = sm[base + swz16((j +  4u * S) * M_cur + r)];\n"
        "        v5  = sm[base + swz16((j +  5u * S) * M_cur + r)];\n"
        "        v6  = sm[base + swz16((j +  6u * S) * M_cur + r)];\n"
        "        v7  = sm[base + swz16((j +  7u * S) * M_cur + r)];\n"
        "        v8  = sm[base + swz16((j +  8u * S) * M_cur + r)];\n"
        "        v9  = sm[base + swz16((j +  9u * S) * M_cur + r)];\n"
        "        v10 = sm[base + swz16((j + 10u * S) * M_cur + r)];\n"
        "        v11 = sm[base + swz16((j + 11u * S) * M_cur + r)];\n"
        "        v12 = sm[base + swz16((j + 12u * S) * M_cur + r)];\n"
        "        v13 = sm[base + swz16((j + 13u * S) * M_cur + r)];\n"
        "        v14 = sm[base + swz16((j + 14u * S) * M_cur + r)];\n"
        "        v15 = sm[base + swz16((j + 15u * S) * M_cur + r)];\n"
        "        if (M_cur > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1  = cmul_tw(v1,  tw[( 1u * step) & mask], inv);\n"
        "            v2  = cmul_tw(v2,  tw[( 2u * step) & mask], inv);\n"
        "            v3  = cmul_tw(v3,  tw[( 3u * step) & mask], inv);\n"
        "            v4  = cmul_tw(v4,  tw[( 4u * step) & mask], inv);\n"
        "            v5  = cmul_tw(v5,  tw[( 5u * step) & mask], inv);\n"
        "            v6  = cmul_tw(v6,  tw[( 6u * step) & mask], inv);\n"
        "            v7  = cmul_tw(v7,  tw[( 7u * step) & mask], inv);\n"
        "            v8  = cmul_tw(v8,  tw[( 8u * step) & mask], inv);\n"
        "            v9  = cmul_tw(v9,  tw[( 9u * step) & mask], inv);\n"
        "            v10 = cmul_tw(v10, tw[(10u * step) & mask], inv);\n"
        "            v11 = cmul_tw(v11, tw[(11u * step) & mask], inv);\n"
        "            v12 = cmul_tw(v12, tw[(12u * step) & mask], inv);\n"
        "            v13 = cmul_tw(v13, tw[(13u * step) & mask], inv);\n"
        "            v14 = cmul_tw(v14, tw[(14u * step) & mask], inv);\n"
        "            v15 = cmul_tw(v15, tw[(15u * step) & mask], inv);\n"
        "        }\n"
        "        radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,inv);\n"
        "        ob = j * (16u * M_cur) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob +  0u * M_cur)] = v0;  sm[base + swz16(ob +  1u * M_cur)] = v1;\n"
        "        sm[base + swz16(ob +  2u * M_cur)] = v2;  sm[base + swz16(ob +  3u * M_cur)] = v3;\n"
        "        sm[base + swz16(ob +  4u * M_cur)] = v4;  sm[base + swz16(ob +  5u * M_cur)] = v5;\n"
        "        sm[base + swz16(ob +  6u * M_cur)] = v6;  sm[base + swz16(ob +  7u * M_cur)] = v7;\n"
        "        sm[base + swz16(ob +  8u * M_cur)] = v8;  sm[base + swz16(ob +  9u * M_cur)] = v9;\n"
        "        sm[base + swz16(ob + 10u * M_cur)] = v10; sm[base + swz16(ob + 11u * M_cur)] = v11;\n"
        "        sm[base + swz16(ob + 12u * M_cur)] = v12; sm[base + swz16(ob + 13u * M_cur)] = v13;\n"
        "        sm[base + swz16(ob + 14u * M_cur)] = v14; sm[base + swz16(ob + 15u * M_cur)] = v15;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "// Full in-SRAM Stockham FFT for M in {4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096}.\n"
        "static inline void fft_c2c_sm(threadgroup float2 *sm, uint base, uint M,\n"
        "                              uint t, uint T, device const float2 *tw, bool inv) {\n"
        "    (void)T;\n"
        "    if (M == 4u) {\n"
        "        stage_r4_sm(sm, base, 4u, 1u, 1u, t, tw, inv);\n"
        "    } else if (M == 8u) {\n"
        "        stage_r8_sm(sm, base, 8u, 1u, 1u, t, tw, inv);\n"
        "    } else if (M == 16u) {\n"
        "        stage_r16_sm(sm, base, 16u, 1u, 1u, t, tw, inv);\n"
        "    } else if (M == 32u) {\n"
        "        stage_r8_sm(sm, base, 32u, 1u, 4u, t, tw, inv);\n"
        "        stage_r4_sm(sm, base, 32u, 8u, 1u, t, tw, inv);\n"
        "    } else if (M == 64u) {\n"
        "        stage_r8_sm(sm, base, 64u, 1u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 64u, 8u, 1u, t, tw, inv);\n"
        "    } else if (M == 128u) {\n"
        "        stage_r16_sm(sm, base, 128u, 1u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 128u, 16u, 1u, t, tw, inv);\n"
        "    } else if (M == 256u) {\n"
        "        stage_r16_sm(sm, base, 256u, 1u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 256u, 16u, 1u, t, tw, inv);\n"
        "    } else if (M == 512u) {\n"
        "        stage_r8_sm(sm, base, 512u, 1u, 64u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 512u, 8u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 512u, 64u, 1u, t, tw, inv);\n"
        "    } else if (M == 1024u) {\n"
        "        stage_r8_sm(sm, base, 1024u, 1u, 128u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 1024u, 8u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 1024u, 64u, 1u, t, tw, inv);\n"
        "    } else if (M == 2048u) {\n"
        "        stage_r8_sm(sm, base, 2048u, 1u, 256u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 2048u, 8u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 2048u, 128u, 1u, t, tw, inv);\n"
        "    } else {\n"
        "        stage_r16_sm(sm, base, 4096u, 1u, 256u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 4096u, 16u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 4096u, 256u, 1u, t, tw, inv);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sp_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                        constant uint &cnt [[buffer(1)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < cnt) dst[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void sp_check_finite(device const float *src [[buffer(0)]],\n"
        "                            device SpState *st [[buffer(1)]],\n"
        "                            constant uint &cnt [[buffer(2)]],\n"
        "                            uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < cnt && !isfinite(src[gid])) mark_nf(st);\n"
        "}\n"
        "\n"
        "// Bank-free 16x16 tiled float2 transpose: [B, H, W] -> [B, W, H] (128B aligned)\n"
        "kernel void sp_transpose_c2c(\n"
        "    device const float2 *src [[buffer(0)]],\n"
        "    device float2 *dst [[buffer(1)]],\n"
        "    constant PTrans &P [[buffer(2)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint3 ltid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float tr[16][17];\n"
        "    threadgroup float ti[16][17];\n"
        "    const uint b = tgid.z;\n"
        "    if (b >= P.batch) return;\n"
        "    const uint H = P.h, W = P.w;\n"
        "    const uint lx = ltid.x, ly = ltid.y;\n"
        "    const uint x0 = tgid.x * 16u, y0 = tgid.y * 16u;\n"
        "    const uint x = x0 + lx, y = y0 + ly;\n"
        "    const ulong slice = ulong(H) * ulong(W);\n"
        "    if (x < W && y < H) {\n"
        "        float2 v = src[ulong(P.src_b_start + b) * slice + ulong(y) * W + x];\n"
        "        tr[ly][lx] = v.x;\n"
        "        ti[ly][lx] = v.y;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint ox = y0 + lx, oy = x0 + ly;\n"
        "    if (ox < H && oy < W) {\n"
        "        dst[ulong(P.dst_b_start + b) * slice + ulong(oy) * H + ox] =\n"
        "            float2(tr[lx][ly], ti[lx][ly]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Bank-free 32x32 dual-plane float transpose: (fr, fi) [B, H, W] -> [B, W, H]\n"
        "kernel void sp_transpose_f32_pair(\n"
        "    device const float *sr [[buffer(0)]],\n"
        "    device const float *si [[buffer(1)]],\n"
        "    device float *dr [[buffer(2)]],\n"
        "    device float *di [[buffer(3)]],\n"
        "    constant PTrans &P [[buffer(4)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint3 ltid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float tr[32][33];\n"
        "    threadgroup float ti[32][33];\n"
        "    const uint b = tgid.z;\n"
        "    if (b >= P.batch) return;\n"
        "    const uint H = P.h, W = P.w;\n"
        "    const uint lx = ltid.x, ly = ltid.y;\n"
        "    const uint x0 = tgid.x * 32u, y0 = tgid.y * 32u;\n"
        "    const ulong slice = ulong(H) * ulong(W);\n"
        "    device const float *srb = sr + ulong(P.src_b_start + b) * slice;\n"
        "    device const float *sib = si + ulong(P.src_b_start + b) * slice;\n"
        "    device float *drb = dr + ulong(P.dst_b_start + b) * slice;\n"
        "    device float *dib = di + ulong(P.dst_b_start + b) * slice;\n"
        "    const uint x = x0 + lx;\n"
        "    if (x < W) {\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            uint y = y0 + ly + k;\n"
        "            if (y < H) {\n"
        "                ulong idx = ulong(y) * W + x;\n"
        "                tr[ly + k][lx] = srb[idx];\n"
        "                ti[ly + k][lx] = sib[idx];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint ox = y0 + lx;\n"
        "    if (ox < H) {\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            uint oy = x0 + ly + k;\n"
        "            if (oy < W) {\n"
        "                ulong idx = ulong(oy) * H + ox;\n"
        "                drb[idx] = tr[lx][ly + k];\n"
        "                dib[idx] = ti[lx][ly + k];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 1 (Chebyshev DCT-I & Diff) & Pillar 2 (2D Poisson)
// ---------------------------------------------------------------------------

static NSString *spectral_msl_part2(void)
{
    static const char *s =
        "\n"
        "// Even-symmetric DCT-I of u_in[0..M] -> u_out[0..M] in threadgroup memory.\n"
        "static inline void dct1_raw_sm(\n"
        "    threadgroup const float *u_in, threadgroup float *u_out,\n"
        "    threadgroup float2 *sm, uint M, uint tid, uint T,\n"
        "    device const float2 *tw_c2c, device const float2 *tw_half) {\n"
        "    const uint mh = M >> 1u;\n"
        "    for (uint j = tid; j < M; j += T) {\n"
        "        uint i0 = 2u * j;\n"
        "        uint i1 = i0 + 1u;\n"
        "        if (i0 > M) i0 = 2u * M - i0;\n"
        "        if (i1 > M) i1 = 2u * M - i1;\n"
        "        sm[swz16(j)] = float2(u_in[i0], u_in[i1]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, M, tid, T, tw_c2c, false);\n"
        "    if (tid == 0u) {\n"
        "        float2 dc = sm[swz16(0u)];\n"
        "        u_out[0u] = dc.x + dc.y;\n"
        "        u_out[M]  = dc.x - dc.y;\n"
        "        u_out[mh] = sm[swz16(mh)].x;\n"
        "    }\n"
        "    for (uint k = 1u + tid; k < mh; k += T) {\n"
        "        uint mk = M - k;\n"
        "        float2 a = sm[swz16(k)];\n"
        "        float2 b = sm[swz16(mk)];\n"
        "        float ex = 0.5f * (a.x + b.x);\n"
        "        float ox = 0.5f * (a.y + b.y);\n"
        "        float oy = 0.5f * (b.x - a.x);\n"
        "        float2 w = tw_half[k];\n"
        "        float tx = fma(w.x, ox, -w.y * oy);\n"
        "        u_out[k]  = ex + tx;\n"
        "        u_out[mk] = ex - tx;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "// Parallel 48-bit TwoSum exact backward 3-term Chebyshev derivative recurrence.\n"
        "// Uses O(log n_act) in-place Hillis-Steele reverse-suffix scan in sm[0..2*n_act-1].\n"
        "static inline void cheb_deriv_inplace_sm(threadgroup float *c,\n"
        "                                         threadgroup float2 *sm,\n"
        "                                         uint M, uint tid, uint T) {\n"
        "    const uint half_m = M >> 1u;\n"
        "    const uint n_act = min(T, half_m);\n"
        "    const uint blk = half_m / n_act; // power of two in [1, 8]\n"
        "    float2 loc_e[8], loc_o[8];\n"
        "    float2 sum_e = float2(0.0f), sum_o = float2(0.0f);\n"
        "    if (tid < n_act) {\n"
        "        uint j0 = tid * blk;\n"
        "        for (int u = int(blk) - 1; u >= 0; u--) {\n"
        "            uint j = j0 + uint(u);\n"
        "            uint ke = 2u * j + 1u; // odd source index for even c'[2j]\n"
        "            uint ko = 2u * j + 2u; // even source index for odd c'[2j+1]\n"
        "            sum_e = df_add_f(sum_e, 2.0f * float(ke) * c[ke]);\n"
        "            sum_o = df_add_f(sum_o, 2.0f * float(ko) * c[ko]);\n"
        "            loc_e[u] = sum_e;\n"
        "            loc_o[u] = sum_o;\n"
        "        }\n"
        "        sm[tid] = sum_e;\n"
        "        sm[n_act + tid] = sum_o;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 ae = sum_e, ao = sum_o;\n"
        "    for (uint off = 1u; off < n_act; off <<= 1u) {\n"
        "        float2 re = float2(0.0f), ro = float2(0.0f);\n"
        "        if (tid + off < n_act) {\n"
        "            re = sm[tid + off];\n"
        "            ro = sm[n_act + tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid + off < n_act) {\n"
        "            ae = df_add(ae, re);\n"
        "            ao = df_add(ao, ro);\n"
        "            sm[tid] = ae;\n"
        "            sm[n_act + tid] = ao;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < n_act) {\n"
        "        float2 carry_e = (tid + 1u < n_act) ? sm[tid + 1u] : float2(0.0f);\n"
        "        float2 carry_o = (tid + 1u < n_act) ? sm[n_act + tid + 1u] : float2(0.0f);\n"
        "        uint j0 = tid * blk;\n"
        "        for (uint u = 0u; u < blk; u++) {\n"
        "            uint j = j0 + u;\n"
        "            float ve = df_to_f(df_add(loc_e[u], carry_e));\n"
        "            float vo = df_to_f(df_add(loc_o[u], carry_o));\n"
        "            c[2u * j] = (j == 0u) ? (0.5f * ve) : ve;\n"
        "            c[2u * j + 1u] = vo;\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) c[M] = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "kernel void sp_cheb_1d_x(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device SpState *st [[buffer(4)]],\n"
        "    constant PCheb &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    threadgroup float *cbuf [[threadgroup(1)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.n_items) return;\n"
        "    const uint M = P.m;\n"
        "    const uint nx = P.nx;\n"
        "    const ulong row_off = ulong(P.item_start + tgid) * ulong(nx);\n"
        "    device const float *xi = in + row_off;\n"
        "    device float *xo = out + row_off;\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    bool bad = false;\n"
        "    for (uint j = tid; j <= M; j += T) {\n"
        "        float v = xi[j];\n"
        "        if (!isfinite(v)) bad = true;\n"
        "        cbuf[j] = v;\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.order == 0u && P.inv != 0u) {\n"
        "        if (tid == 0u) { cbuf[0u] *= 2.0f; cbuf[M] *= 2.0f; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        dct1_raw_sm(cbuf, cbuf, sm, M, tid, T, tw_c2c, tw_half);\n"
        "        for (uint j = tid; j <= M; j += T) {\n"
        "            float v = 0.5f * cbuf[j];\n"
        "            if (!isfinite(v)) bad = true;\n"
        "            xo[j] = v;\n"
        "        }\n"
        "        if (bad) mark_nf(st);\n"
        "        return;\n"
        "    }\n"
        "    dct1_raw_sm(cbuf, cbuf, sm, M, tid, T, tw_c2c, tw_half);\n"
        "    const float inv_m = 1.0f / float(M);\n"
        "    for (uint k = tid; k <= M; k += T) {\n"
        "        float sc = (k == 0u || k == M) ? (0.5f * inv_m) : inv_m;\n"
        "        cbuf[k] *= sc;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.order == 0u) {\n"
        "        for (uint j = tid; j <= M; j += T) {\n"
        "            float v = cbuf[j];\n"
        "            if (!isfinite(v)) bad = true;\n"
        "            xo[j] = v;\n"
        "        }\n"
        "        if (bad) mark_nf(st);\n"
        "        return;\n"
        "    }\n"
        "    cheb_deriv_inplace_sm(cbuf, sm, M, tid, T);\n"
        "    if (P.order == 2u) cheb_deriv_inplace_sm(cbuf, sm, M, tid, T);\n"
        "    if (tid == 0u) { cbuf[0u] *= 2.0f; cbuf[M] *= 2.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    dct1_raw_sm(cbuf, cbuf, sm, M, tid, T, tw_c2c, tw_half);\n"
        "    const float out_sc = 0.5f * P.scale;\n"
        "    for (uint j = tid; j <= M; j += T) {\n"
        "        float v = cbuf[j] * out_sc;\n"
        "        if (!isfinite(v)) bad = true;\n"
        "        xo[j] = v;\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "// M == 4096 path: uses 32 KiB sm[4096] + device scratch cdev[item*(M+1)]\n"
        "kernel void sp_cheb_1d_x_4096(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    device float *cdev [[buffer(2)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(3)]],\n"
        "    device const float2 *tw_half_all [[buffer(4)]],\n"
        "    device SpState *st [[buffer(5)]],\n"
        "    constant PCheb &P [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.n_items) return;\n"
        "    threadgroup float2 sm[4096];\n"
        "    const uint M = 4096u, mh = 2048u;\n"
        "    const bool is_y = (P.pad0 > 0.5f);\n"
        "    const ulong stride = is_y ? ulong(P.nx) : 1ul;\n"
        "    const ulong row_off = is_y\n"
        "        ? (ulong(P.item_start + tgid / P.nx) * ulong(P.ny) * ulong(P.nx) + ulong(tgid % P.nx))\n"
        "        : (ulong(P.item_start + tgid) * 4097ul);\n"
        "    device const float *xi = in + row_off;\n"
        "    device float *xo = out + row_off;\n"
        "    device float *cd = cdev + ulong(tgid) * 4097ul;\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    bool bad = false;\n"
        "    for (uint j = tid; j <= M; j += T) {\n"
        "        float v = xi[ulong(j) * stride];\n"
        "        if (!isfinite(v)) bad = true;\n"
        "        if (P.order == 0u && P.inv != 0u && (j == 0u || j == M)) v *= 2.0f;\n"
        "        cd[j] = v;\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    // Forward DCT-I via sm\n"
        "    for (uint j = tid; j < M; j += T) {\n"
        "        uint i0 = 2u * j, i1 = i0 + 1u;\n"
        "        if (i0 > M) i0 = 2u * M - i0;\n"
        "        if (i1 > M) i1 = 2u * M - i1;\n"
        "        sm[swz16(j)] = float2(cd[i0], cd[i1]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, M, tid, T, tw_c2c, false);\n"
        "    const float inv_m = (P.order == 0u && P.inv != 0u) ? 0.5f : (1.0f / 4096.0f);\n"
        "    if (tid == 0u) {\n"
        "        float2 dc = sm[swz16(0u)];\n"
        "        float e_sc = (P.order == 0u && P.inv != 0u) ? 0.5f : (0.5f * inv_m);\n"
        "        cd[0u] = (dc.x + dc.y) * e_sc;\n"
        "        cd[M]  = (dc.x - dc.y) * e_sc;\n"
        "        cd[mh] = sm[swz16(mh)].x * inv_m;\n"
        "    }\n"
        "    for (uint k = 1u + tid; k < mh; k += T) {\n"
        "        uint mk = M - k;\n"
        "        float2 a = sm[swz16(k)], b = sm[swz16(mk)];\n"
        "        float ex = 0.5f * (a.x + b.x), ox = 0.5f * (a.y + b.y), oy = 0.5f * (b.x - a.x);\n"
        "        float2 w = tw_half[k];\n"
        "        float tx = fma(w.x, ox, -w.y * oy);\n"
        "        cd[k]  = (ex + tx) * inv_m;\n"
        "        cd[mk] = (ex - tx) * inv_m;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (P.order == 0u) {\n"
        "        for (uint j = tid; j <= M; j += T) {\n"
        "            float v = cd[j];\n"
        "            if (!isfinite(v)) bad = true;\n"
        "            xo[ulong(j) * stride] = v;\n"
        "        }\n"
        "        if (bad) mark_nf(st);\n"
        "        return;\n"
        "    }\n"
        "    for (uint dstep = 0u; dstep < P.order; dstep++) {\n"
        "        const uint blk = 8u; // 2048 / 256\n"
        "        float2 loc_e[8], loc_o[8], se = float2(0.0f), so = float2(0.0f);\n"
        "        uint j0 = tid * blk;\n"
        "        for (int u = 7; u >= 0; u--) {\n"
        "            uint j = j0 + uint(u);\n"
        "            uint ke = 2u * j + 1u, ko = 2u * j + 2u;\n"
        "            se = df_add_f(se, 2.0f * float(ke) * cd[ke]);\n"
        "            so = df_add_f(so, 2.0f * float(ko) * cd[ko]);\n"
        "            loc_e[u] = se; loc_o[u] = so;\n"
        "        }\n"
        "        sm[tid] = se; sm[256u + tid] = so;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        float2 ae = se, ao = so;\n"
        "        for (uint off = 1u; off < 256u; off <<= 1u) {\n"
        "            float2 re = float2(0.0f), ro = float2(0.0f);\n"
        "            if (tid + off < 256u) { re = sm[tid + off]; ro = sm[256u + tid + off]; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid + off < 256u) {\n"
        "                ae = df_add(ae, re); ao = df_add(ao, ro);\n"
        "                sm[tid] = ae; sm[256u + tid] = ao;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float2 ce = (tid + 1u < 256u) ? sm[tid + 1u] : float2(0.0f);\n"
        "        float2 co = (tid + 1u < 256u) ? sm[256u + tid + 1u] : float2(0.0f);\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint j = j0 + u;\n"
        "            float ve = df_to_f(df_add(loc_e[u], ce));\n"
        "            float vo = df_to_f(df_add(loc_o[u], co));\n"
        "            cd[2u * j] = (j == 0u) ? (0.5f * ve) : ve;\n"
        "            cd[2u * j + 1u] = vo;\n"
        "        }\n"
        "        if (tid == 0u) cd[M] = 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) { cd[0u] *= 2.0f; cd[M] *= 2.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    for (uint j = tid; j < M; j += T) {\n"
        "        uint i0 = 2u * j, i1 = i0 + 1u;\n"
        "        if (i0 > M) i0 = 2u * M - i0;\n"
        "        if (i1 > M) i1 = 2u * M - i1;\n"
        "        sm[swz16(j)] = float2(cd[i0], cd[i1]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, M, tid, T, tw_c2c, false);\n"
        "    const float out_sc = 0.5f * P.scale;\n"
        "    if (tid == 0u) {\n"
        "        float2 dc = sm[swz16(0u)];\n"
        "        float v0 = (dc.x + dc.y) * out_sc;\n"
        "        float vm = (dc.x - dc.y) * out_sc;\n"
        "        float vh = sm[swz16(mh)].x * out_sc;\n"
        "        if (P.add_to != 0u) { v0 += xo[0u]; vm += xo[ulong(M) * stride]; vh += xo[ulong(mh) * stride]; }\n"
        "        if (!isfinite(v0) || !isfinite(vm) || !isfinite(vh)) bad = true;\n"
        "        xo[0u] = v0; xo[ulong(M) * stride] = vm; xo[ulong(mh) * stride] = vh;\n"
        "    }\n"
        "    for (uint k = 1u + tid; k < mh; k += T) {\n"
        "        uint mk = M - k;\n"
        "        float2 a = sm[swz16(k)], b = sm[swz16(mk)];\n"
        "        float ex = 0.5f * (a.x + b.x), ox = 0.5f * (a.y + b.y), oy = 0.5f * (b.x - a.x);\n"
        "        float2 w = tw_half[k];\n"
        "        float tx = fma(w.x, ox, -w.y * oy);\n"
        "        float v1 = (ex + tx) * out_sc, v2 = (ex - tx) * out_sc;\n"
        "        if (P.add_to != 0u) { v1 += xo[ulong(k) * stride]; v2 += xo[ulong(mk) * stride]; }\n"
        "        if (!isfinite(v1) || !isfinite(v2)) bad = true;\n"
        "        xo[ulong(k) * stride] = v1; xo[ulong(mk) * stride] = v2;\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "// 2D Chebyshev column transform / differentiation along Y (ny <= 2049).\n"
        "kernel void sp_cheb_2d_y(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device SpState *st [[buffer(4)]],\n"
        "    constant PCheb &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    threadgroup float *cbuf [[threadgroup(1)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint x = tgid.x, b = tgid.y;\n"
        "    if (x >= P.nx || b >= P.n_items) return;\n"
        "    const uint M = P.m, nx = P.nx, ny = P.ny;\n"
        "    const ulong slice_off = ulong(P.item_start + b) * ulong(ny) * ulong(nx);\n"
        "    device const float *xi = in + slice_off + x;\n"
        "    device float *xo = out + slice_off + x;\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    bool bad = false;\n"
        "    for (uint y = tid; y <= M; y += T) {\n"
        "        float v = xi[ulong(y) * nx];\n"
        "        if (!isfinite(v)) bad = true;\n"
        "        cbuf[y] = v;\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.order == 0u && P.inv != 0u) {\n"
        "        if (tid == 0u) { cbuf[0u] *= 2.0f; cbuf[M] *= 2.0f; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        dct1_raw_sm(cbuf, cbuf, sm, M, tid, T, tw_c2c, tw_half);\n"
        "        for (uint y = tid; y <= M; y += T) {\n"
        "            float v = 0.5f * cbuf[y];\n"
        "            if (!isfinite(v)) bad = true;\n"
        "            xo[ulong(y) * nx] = v;\n"
        "        }\n"
        "        if (bad) mark_nf(st);\n"
        "        return;\n"
        "    }\n"
        "    dct1_raw_sm(cbuf, cbuf, sm, M, tid, T, tw_c2c, tw_half);\n"
        "    const float inv_m = 1.0f / float(M);\n"
        "    for (uint k = tid; k <= M; k += T) {\n"
        "        cbuf[k] *= (k == 0u || k == M) ? (0.5f * inv_m) : inv_m;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.order == 0u) {\n"
        "        for (uint y = tid; y <= M; y += T) {\n"
        "            float v = cbuf[y];\n"
        "            if (!isfinite(v)) bad = true;\n"
        "            xo[ulong(y) * nx] = v;\n"
        "        }\n"
        "        if (bad) mark_nf(st);\n"
        "        return;\n"
        "    }\n"
        "    cheb_deriv_inplace_sm(cbuf, sm, M, tid, T);\n"
        "    if (P.order == 2u) cheb_deriv_inplace_sm(cbuf, sm, M, tid, T);\n"
        "    if (tid == 0u) { cbuf[0u] *= 2.0f; cbuf[M] *= 2.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    dct1_raw_sm(cbuf, cbuf, sm, M, tid, T, tw_c2c, tw_half);\n"
        "    const float out_sc = 0.5f * P.scale;\n"
        "    for (uint y = tid; y <= M; y += T) {\n"
        "        float v = cbuf[y] * out_sc;\n"
        "        if (P.add_to != 0u) v += xo[ulong(y) * nx];\n"
        "        if (!isfinite(v)) bad = true;\n"
        "        xo[ulong(y) * nx] = v;\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 2A: Periodic 2D Spectral Helmholtz / Poisson (3 Dispatches!)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void sp_r2c_rows(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device SpState *st [[buffer(4)]],\n"
        "    constant PFft2d &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    const uint total_rows = P.batch * P.ny;\n"
        "    const uint R = P.cols_per_tg;\n"
        "    const uint t_row = T / R;\n"
        "    const uint rl = tid / t_row;\n"
        "    const uint t = tid & (t_row - 1u);\n"
        "    const uint row_id = tgid * R + rl;\n"
        "    const uint M = P.m; // nx / 2\n"
        "    const uint mh = M >> 1u;\n"
        "    const uint base = rl * M;\n"
        "    const bool act = (row_id < total_rows);\n"
        "    device const float *xi = in + ulong(P.b_start * P.ny + row_id) * ulong(P.nx);\n"
        "    device float2 *xo = out + ulong(row_id) * ulong(P.nxh);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    bool bad = false;\n"
        "    if (act) {\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            float a = xi[2u * j], b = xi[2u * j + 1u];\n"
        "            if (!isfinite(a) || !isfinite(b)) bad = true;\n"
        "            sm[base + swz16(j)] = float2(a, b);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, t_row, tw_c2c, false);\n"
        "    if (act) {\n"
        "        if (t == 0u) {\n"
        "            float2 dc = sm[base + swz16(0u)];\n"
        "            xo[0u] = float2(dc.x + dc.y, 0.0f);\n"
        "            xo[M]  = float2(dc.x - dc.y, 0.0f);\n"
        "            float2 zm = sm[base + swz16(mh)];\n"
        "            xo[mh] = float2(zm.x, -zm.y);\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = sm[base + swz16(k)], b = sm[base + swz16(mk)];\n"
        "            float2 e = float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y));\n"
        "            float2 o = float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x));\n"
        "            float2 w = cmul(tw_half[k], o);\n"
        "            xo[k]  = e + w;\n"
        "            xo[mk] = float2(e.x - w.x, -(e.y - w.y));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sp_c2r_rows(\n"
        "    device const float2 *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device SpState *st [[buffer(4)]],\n"
        "    constant PFft2d &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    const uint total_rows = P.batch * P.ny;\n"
        "    const uint R = P.cols_per_tg;\n"
        "    const uint t_row = T / R;\n"
        "    const uint rl = tid / t_row;\n"
        "    const uint t = tid & (t_row - 1u);\n"
        "    const uint row_id = tgid * R + rl;\n"
        "    const uint M = P.m; // nx / 2\n"
        "    const uint mh = M >> 1u;\n"
        "    const uint base = rl * M;\n"
        "    const bool act = (row_id < total_rows);\n"
        "    device const float2 *xi = in + ulong(row_id) * ulong(P.nxh);\n"
        "    device float *xo = out + ulong(P.b_start * P.ny + row_id) * ulong(P.nx);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    if (act) {\n"
        "        if (t == 0u) {\n"
        "            float x0 = xi[0u].x, xm = xi[M].x;\n"
        "            sm[base + swz16(0u)] = float2(x0 + xm, x0 - xm);\n"
        "            float2 xh = xi[mh];\n"
        "            sm[base + swz16(mh)] = float2(2.0f * xh.x, -2.0f * xh.y);\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = xi[k], b = xi[mk];\n"
        "            float2 e2 = float2(a.x + b.x, a.y - b.y);\n"
        "            float2 d  = float2(a.x - b.x, a.y + b.y);\n"
        "            float2 w  = tw_half[k];\n"
        "            float2 o2 = float2(fma(w.x, d.x, w.y * d.y), fma(w.x, d.y, -w.y * d.x));\n"
        "            sm[base + swz16(k)]  = float2(e2.x - o2.y, e2.y + o2.x);\n"
        "            sm[base + swz16(mk)] = float2(e2.x + o2.y, -e2.y + o2.x);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, t_row, tw_c2c, true);\n"
        "    bool bad = false;\n"
        "    if (act) {\n"
        "        const float sc = P.scale;\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            float2 v = sm[base + swz16(j)] * sc;\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "            xo[2u * j] = v.x;\n"
        "            xo[2u * j + 1u] = v.y;\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "// 100%-coalesced transposed column forward FFT + Green's function + inverse FFT!\n"
        "// Layout: buf[b, col, y] with shape [B, nxh, ny].\n"
        "kernel void sp_pois_col_contig(\n"
        "    device float2 *buf [[buffer(0)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(1)]],\n"
        "    constant PFft2d &P [[buffer(2)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    const uint total_cols = P.batch * P.nxh;\n"
        "    const uint R = P.cols_per_tg;\n"
        "    const uint t_row = T / R;\n"
        "    const uint rl = tid / t_row;\n"
        "    const uint t = tid & (t_row - 1u);\n"
        "    const uint row_id = tgid * R + rl;\n"
        "    const uint ny = P.ny, nxh = P.nxh;\n"
        "    const uint base = rl * ny;\n"
        "    const bool act = (row_id < total_cols);\n"
        "    device float2 *row = buf + ulong(row_id) * ulong(ny);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_row) sm[base + swz16(y)] = row[y];\n"
        "    } else {\n"
        "        for (uint y = t; y < ny; y += t_row) sm[base + swz16(y)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, t_row, tw_c2c, false);\n"
        "    if (act) {\n"
        "        const uint col = row_id % nxh;\n"
        "        const float kx = P.dkx * float(col);\n"
        "        const float kx2 = kx * kx;\n"
        "        const bool x_ok = (P.dealias == 0u || col * 3u < P.nx);\n"
        "        for (uint q = t; q < ny; q += t_row) {\n"
        "            int qi = (q <= (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "            bool y_ok = (P.dealias == 0u || uint(abs(qi)) * 3u < ny);\n"
        "            float gv = 0.0f;\n"
        "            if (x_ok && y_ok && !(col == 0u && q == 0u && P.alpha == 0.0f)) {\n"
        "                float ky = P.dky * float(qi);\n"
        "                gv = 1.0f / (P.alpha + kx2 + ky * ky);\n"
        "            }\n"
        "            sm[base + swz16(q)] *= gv;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, t_row, tw_c2c, true);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_row) row[y] = sm[base + swz16(y)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused column forward FFT + exact spectral Green's function + inverse FFT!\n"
        "kernel void sp_pois_col_fused(\n"
        "    device float2 *buf [[buffer(0)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(1)]],\n"
        "    constant PFft2d &P [[buffer(2)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint K = P.cols_per_tg;\n"
        "    const uint t_col = T / K;\n"
        "    const uint cl = tid & (K - 1u);\n"
        "    const uint t = tid / K;\n"
        "    const uint col = tgid.x * K + cl;\n"
        "    const uint b = tgid.y;\n"
        "    const uint ny = P.ny, nxh = P.nxh;\n"
        "    const uint base = cl * ny;\n"
        "    const bool act = (b < P.batch && col < nxh);\n"
        "    device float2 *sl = buf + ulong(b) * ulong(ny) * ulong(nxh);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = sl[ulong(y) * nxh + col];\n"
        "    } else {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, t_col, tw_c2c, false);\n"
        "    if (act) {\n"
        "        const float kx = P.dkx * float(col);\n"
        "        const float kx2 = kx * kx;\n"
        "        const bool x_ok = (P.dealias == 0u || col * 3u < P.nx);\n"
        "        for (uint q = t; q < ny; q += t_col) {\n"
        "            int qi = (q <= (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "            bool y_ok = (P.dealias == 0u || uint(abs(qi)) * 3u < ny);\n"
        "            float gv = 0.0f;\n"
        "            if (x_ok && y_ok && !(col == 0u && q == 0u && P.alpha == 0.0f)) {\n"
        "                float ky = P.dky * float(qi);\n"
        "                gv = 1.0f / (P.alpha + kx2 + ky * ky);\n"
        "            }\n"
        "            sm[base + swz16(q)] *= gv;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, t_col, tw_c2c, true);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_col) {\n"
        "            sl[ulong(y) * nxh + col] = sm[base + swz16(y)];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 2B: Mixed 2D Chebyshev-Fourier Dirichlet Helmholtz/Poisson\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void sp_cf_r2c_cols_y(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float *fr [[buffer(1)]],\n"
        "    device float *fi [[buffer(2)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(3)]],\n"
        "    device const float2 *tw_half_all [[buffer(4)]],\n"
        "    device SpState *st [[buffer(5)]],\n"
        "    constant PFft2d &P [[buffer(6)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint K = P.cols_per_tg;\n"
        "    const uint t_col = T / K;\n"
        "    const uint cl = tid & (K - 1u);\n"
        "    const uint t = tid / K;\n"
        "    const uint col = tgid.x * K + cl;\n"
        "    const uint b = tgid.y;\n"
        "    const uint ny = P.ny, nx = P.nx, M = P.m, mh = M >> 1u, nyh = P.nyh;\n"
        "    const uint base = cl * M;\n"
        "    const bool act = (b < P.batch && col < nx);\n"
        "    device const float *xi = in + ulong(P.b_start + b) * ulong(ny) * ulong(nx);\n"
        "    device float *or_ = fr + ulong(b) * ulong(nyh) * ulong(nx);\n"
        "    device float *oi  = fi + ulong(b) * ulong(nyh) * ulong(nx);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    bool bad = false;\n"
        "    if (act) {\n"
        "        for (uint j = t; j < M; j += t_col) {\n"
        "            float a = xi[ulong(2u * j) * nx + col];\n"
        "            float c = xi[ulong(2u * j + 1u) * nx + col];\n"
        "            if (!isfinite(a) || !isfinite(c)) bad = true;\n"
        "            sm[base + swz16(j)] = float2(a, c);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_col) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, t_col, tw_c2c, false);\n"
        "    if (act) {\n"
        "        if (t == 0u) {\n"
        "            float2 dc = sm[base + swz16(0u)];\n"
        "            or_[col] = dc.x + dc.y; oi[col] = 0.0f;\n"
        "            or_[ulong(M) * nx + col] = dc.x - dc.y; oi[ulong(M) * nx + col] = 0.0f;\n"
        "            float2 zm = sm[base + swz16(mh)];\n"
        "            or_[ulong(mh) * nx + col] = zm.x; oi[ulong(mh) * nx + col] = -zm.y;\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_col) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = sm[base + swz16(k)], c = sm[base + swz16(mk)];\n"
        "            float2 e = float2(0.5f * (a.x + c.x), 0.5f * (a.y - c.y));\n"
        "            float2 o = float2(0.5f * (a.y + c.y), 0.5f * (c.x - a.x));\n"
        "            float2 w = cmul(tw_half[k], o);\n"
        "            or_[ulong(k) * nx + col]  = e.x + w.x;\n"
        "            oi[ulong(k) * nx + col]   = e.y + w.y;\n"
        "            or_[ulong(mk) * nx + col] = e.x - w.x;\n"
        "            oi[ulong(mk) * nx + col]  = -(e.y - w.y);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sp_cf_c2r_cols_y(\n"
        "    device const float *fr [[buffer(0)]],\n"
        "    device const float *fi [[buffer(1)]],\n"
        "    device float *out [[buffer(2)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(3)]],\n"
        "    device const float2 *tw_half_all [[buffer(4)]],\n"
        "    device SpState *st [[buffer(5)]],\n"
        "    constant PFft2d &P [[buffer(6)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint K = P.cols_per_tg;\n"
        "    const uint t_col = T / K;\n"
        "    const uint cl = tid & (K - 1u);\n"
        "    const uint t = tid / K;\n"
        "    const uint col = tgid.x * K + cl;\n"
        "    const uint b = tgid.y;\n"
        "    const uint ny = P.ny, nx = P.nx, M = P.m, mh = M >> 1u, nyh = P.nyh;\n"
        "    const uint base = cl * M;\n"
        "    const bool act = (b < P.batch && col < nx);\n"
        "    device const float *ir = fr + ulong(b) * ulong(nyh) * ulong(nx);\n"
        "    device const float *ii = fi + ulong(b) * ulong(nyh) * ulong(nx);\n"
        "    device float *xo = out + ulong(P.b_start + b) * ulong(ny) * ulong(nx);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    if (act) {\n"
        "        if (t == 0u) {\n"
        "            float x0 = ir[col], xm = ir[ulong(M) * nx + col];\n"
        "            sm[base + swz16(0u)] = float2(x0 + xm, x0 - xm);\n"
        "            float hr = ir[ulong(mh) * nx + col], hi = ii[ulong(mh) * nx + col];\n"
        "            sm[base + swz16(mh)] = float2(2.0f * hr, -2.0f * hi);\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_col) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = float2(ir[ulong(k) * nx + col], ii[ulong(k) * nx + col]);\n"
        "            float2 c = float2(ir[ulong(mk) * nx + col], ii[ulong(mk) * nx + col]);\n"
        "            float2 e2 = float2(a.x + c.x, a.y - c.y);\n"
        "            float2 d  = float2(a.x - c.x, a.y + c.y);\n"
        "            float2 w  = tw_half[k];\n"
        "            float2 o2 = float2(fma(w.x, d.x, w.y * d.y), fma(w.x, d.y, -w.y * d.x));\n"
        "            sm[base + swz16(k)]  = float2(e2.x - o2.y, e2.y + o2.x);\n"
        "            sm[base + swz16(mk)] = float2(e2.x + o2.y, -e2.y + o2.x);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_col) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, t_col, tw_c2c, true);\n"
        "    bool bad = false;\n"
        "    if (act) {\n"
        "        const float sc = P.scale;\n"
        "        for (uint j = t; j < M; j += t_col) {\n"
        "            float2 v = sm[base + swz16(j)] * sc;\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "            xo[ulong(2u * j) * nx + col] = v.x;\n"
        "            xo[ulong(2u * j + 1u) * nx + col] = v.y;\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "// Fused in-SRAM DCT-I fwd + exact quasi-tridiagonal Chebyshev-Tau + DCT-I inv!\n"
        "// Grid: (ny/2+1, 2*batch) where tgid.y = 2*b + comp (0=Re, 1=Im).\n"
        "kernel void sp_cf_cheb_tau_rows(\n"
        "    device float *fr [[buffer(0)]],\n"
        "    device float *fi [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    constant PFft2d &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    threadgroup float *cbuf [[threadgroup(1)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint q = tgid.x;\n"
        "    const uint b = tgid.y >> 1u;\n"
        "    const uint comp = tgid.y & 1u;\n"
        "    if (q >= P.nyh || b >= P.batch) return;\n"
        "    const uint nx = P.nx, M = P.m;\n"
        "    device float *row = ((comp == 0u) ? fr : fi) +\n"
        "                        (ulong(b) * ulong(P.nyh) + ulong(q)) * ulong(nx);\n"
        "    if ((comp == 1u && (q == 0u || q == (P.ny >> 1u))) ||\n"
        "        (P.dealias != 0u && q * 3u >= P.ny)) {\n"
        "        for (uint j = tid; j <= M; j += T) row[j] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    for (uint j = tid; j <= M; j += T) cbuf[j] = row[j];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    dct1_raw_sm(cbuf, cbuf, sm, M, tid, T, tw_c2c, tw_half);\n"
        "    const float sc_b = P.inv_sx2 / float(M);\n"
        "    for (uint k = tid; k <= M; k += T) {\n"
        "        cbuf[k] *= (k == 0u || k == M) ? (0.5f * sc_b) : sc_b;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Exact decoupled quasi-tridiagonal solve: tid==0 even, tid==1 odd\n"
        "    if (tid < 2u) {\n"
        "        const uint par = tid;\n"
        "        const uint cnt = (par == 0u) ? ((M >> 1u) + 1u) : (M >> 1u);\n"
        "        const uint bg_off = (par == 0u) ? 0u : (M >> 1u);\n"
        "        const float ky = P.dky * float(q);\n"
        "        const float lam = (P.alpha + ky * ky) * P.inv_sx2;\n"
        "        float next_beta = 0.0f, next_gamma = 0.0f;\n"
        "        float2 Pacc = float2(1.0f, 0.0f);\n"
        "        float2 Qacc = float2(0.0f, 0.0f);\n"
        "        for (int r = int(cnt) - 1; r >= 1; r--) {\n"
        "            uint k = par + 2u * uint(r);\n"
        "            float fk = float(k);\n"
        "            float ck2 = (k == 2u) ? 2.0f : 1.0f;\n"
        "            float ek = (k <= M - 2u) ? 1.0f : 0.0f;\n"
        "            float ek2 = (k + 2u <= M - 2u) ? 1.0f : 0.0f;\n"
        "            float s_lo = ck2 / (4.0f * fk * (fk - 1.0f));\n"
        "            float s_md = ek / (2.0f * (fk * fk - 1.0f));\n"
        "            float s_hi = ek2 / (4.0f * fk * (fk + 1.0f));\n"
        "            float l_r = -lam * s_lo;\n"
        "            float d_r = 1.0f + lam * s_md;\n"
        "            float u_r = -lam * s_hi;\n"
        "            float rhs = -s_lo * cbuf[k - 2u];\n"
        "            if (ek > 0.0f) rhs = fma(s_md, cbuf[k], rhs);\n"
        "            if (ek2 > 0.0f) rhs = fma(-s_hi, cbuf[k + 2u], rhs);\n"
        "            float denom = fma(-u_r, next_beta, d_r);\n"
        "            float beta_r = l_r / denom;\n"
        "            float gamma_r = fma(-u_r, next_gamma, rhs) / denom;\n"
        "            sm[bg_off + uint(r - 1)] = float2(beta_r, gamma_r);\n"
        "            float p_val = df_to_f(Pacc);\n"
        "            Pacc = df_two_sum(1.0f, -p_val * beta_r);\n"
        "            Qacc = df_add_f(Qacc, p_val * gamma_r);\n"
        "            next_beta = beta_r;\n"
        "            next_gamma = gamma_r;\n"
        "        }\n"
        "        float a_cur = (cnt > 1u) ? (-df_div_f(Qacc, Pacc)) : 0.0f;\n"
        "        cbuf[par] = a_cur;\n"
        "        for (uint r = 1u; r < cnt; r++) {\n"
        "            float2 bg = sm[bg_off + r - 1u];\n"
        "            a_cur = fma(-bg.x, a_cur, bg.y);\n"
        "            cbuf[par + 2u * r] = a_cur;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.dealias != 0u) {\n"
        "        for (uint k = tid; k <= M; k += T) {\n"
        "            if (k * 3u >= 2u * M) cbuf[k] = 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) { cbuf[0u] *= 2.0f; cbuf[M] *= 2.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    dct1_raw_sm(cbuf, cbuf, sm, M, tid, T, tw_c2c, tw_half);\n"
        "    for (uint j = tid; j <= M; j += T) row[j] = 0.5f * cbuf[j];\n"
        "}\n"
        "\n"
        "// Contiguous DCT-I along x for [B, nyh, nx]. flags==0 fwd+scale, flags==1 inv+dealias.\n"
        "kernel void sp_cf_dct1_rows_contig(\n"
        "    device float *fr [[buffer(0)]],\n"
        "    device float *fi [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    constant PFft2d &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    threadgroup float *cbuf [[threadgroup(1)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint q = tgid.x;\n"
        "    const uint b = tgid.y >> 1u;\n"
        "    const uint comp = tgid.y & 1u;\n"
        "    if (q >= P.nyh || b >= P.batch) return;\n"
        "    const uint nx = P.nx, M = P.m;\n"
        "    device float *row = ((comp == 0u) ? fr : fi) +\n"
        "                        (ulong(b) * ulong(P.nyh) + ulong(q)) * ulong(nx);\n"
        "    const bool skip_im = (comp == 1u && (q == 0u || q == (P.ny >> 1u)));\n"
        "    const bool cut_q = (P.dealias != 0u && q * 3u >= P.ny);\n"
        "    if (skip_im || cut_q) {\n"
        "        for (uint j = tid; j <= M; j += T) row[j] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    if (P.flags == 0u) {\n"
        "        for (uint j = tid; j <= M; j += T) cbuf[j] = row[j];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        dct1_raw_sm(cbuf, cbuf, sm, M, tid, T, tw_c2c, tw_half);\n"
        "        const float sc_b = P.inv_sx2 / float(M);\n"
        "        for (uint k = tid; k <= M; k += T) {\n"
        "            float sc = (k == 0u || k == M) ? (0.5f * sc_b) : sc_b;\n"
        "            row[k] = cbuf[k] * sc;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint k = tid; k <= M; k += T) {\n"
        "            float v = (P.dealias != 0u && k * 3u >= 2u * M) ? 0.0f : row[k];\n"
        "            cbuf[k] = (k == 0u || k == M) ? (2.0f * v) : v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        dct1_raw_sm(cbuf, cbuf, sm, M, tid, T, tw_c2c, tw_half);\n"
        "        for (uint j = tid; j <= M; j += T) row[j] = 0.5f * cbuf[j];\n"
        "    }\n"
        "}\n"
        "\n"
        "// 100%-SIMD coalesced Chebyshev-Tau solve on [B, nx, nyh] layout!\n"
        "// 1 thread per (b, par, q), stride-1 coalesced along q, shared inv_den/beta for Re+Im.\n"
        "kernel void sp_cf_tau_solve_contig(\n"
        "    device float *fr [[buffer(0)]],\n"
        "    device float *fi [[buffer(1)]],\n"
        "    device float *gr_buf [[buffer(2)]],\n"
        "    device float *gi_buf [[buffer(3)]],\n"
        "    device float *beta_buf [[buffer(4)]],\n"
        "    constant PFft2d &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    const uint nyh = P.nyh;\n"
        "    const uint tot = P.batch * 2u * nyh;\n"
        "    if (gid >= tot) return;\n"
        "    const uint q = gid % nyh;\n"
        "    const uint tmp = gid / nyh;\n"
        "    const uint par = tmp & 1u;\n"
        "    const uint b = tmp >> 1u;\n"
        "    const uint nx = P.nx, M = P.m;\n"
        "    const uint cnt = (par == 0u) ? ((M >> 1u) + 1u) : (M >> 1u);\n"
        "    const ulong b_off = ulong(b) * ulong(nx) * ulong(nyh) + ulong(q);\n"
        "    const ulong stride = ulong(nyh);\n"
        "    if (P.dealias != 0u && q * 3u >= P.ny) {\n"
        "        for (uint r = 0u; r < cnt; r++) {\n"
        "            ulong idx = b_off + ulong(par + 2u * r) * stride;\n"
        "            fr[idx] = 0.0f;\n"
        "            fi[idx] = 0.0f;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    const bool do_im = (q > 0u && q < (P.ny >> 1u));\n"
        "    const float ky = P.dky * float(q);\n"
        "    const float lam = (P.alpha + ky * ky) * P.inv_sx2;\n"
        "    float next_beta = 0.0f, next_gr = 0.0f, next_gi = 0.0f;\n"
        "    float br_md = 0.0f, br_hi = 0.0f;\n"
        "    float bi_md = 0.0f, bi_hi = 0.0f;\n"
        "    float2 Pacc = float2(1.0f, 0.0f);\n"
        "    float2 Qr_acc = float2(0.0f, 0.0f);\n"
        "    float2 Qi_acc = float2(0.0f, 0.0f);\n"
        "    for (int r = int(cnt) - 1; r >= 1; r--) {\n"
        "        const uint k = par + 2u * uint(r);\n"
        "        const ulong km2_idx = b_off + ulong(k - 2u) * stride;\n"
        "        const ulong k_idx = b_off + ulong(k) * stride;\n"
        "        const float br_lo = fr[km2_idx];\n"
        "        const float bi_lo = do_im ? fi[km2_idx] : 0.0f;\n"
        "        const float fk = float(k);\n"
        "        const float ck2 = (k == 2u) ? 2.0f : 1.0f;\n"
        "        const float ek = (k <= M - 2u) ? 1.0f : 0.0f;\n"
        "        const float ek2 = (k + 2u <= M - 2u) ? 1.0f : 0.0f;\n"
        "        const float s_lo = ck2 / (4.0f * fk * (fk - 1.0f));\n"
        "        const float s_md = ek / (2.0f * (fk * fk - 1.0f));\n"
        "        const float s_hi = ek2 / (4.0f * fk * (fk + 1.0f));\n"
        "        const float l_r = -lam * s_lo;\n"
        "        const float d_r = 1.0f + lam * s_md;\n"
        "        const float u_r = -lam * s_hi;\n"
        "        float rhs_r = -s_lo * br_lo;\n"
        "        float rhs_i = do_im ? (-s_lo * bi_lo) : 0.0f;\n"
        "        if (ek > 0.0f) {\n"
        "            rhs_r = fma(s_md, br_md, rhs_r);\n"
        "            if (do_im) rhs_i = fma(s_md, bi_md, rhs_i);\n"
        "        }\n"
        "        if (ek2 > 0.0f) {\n"
        "            rhs_r = fma(-s_hi, br_hi, rhs_r);\n"
        "            if (do_im) rhs_i = fma(-s_hi, bi_hi, rhs_i);\n"
        "        }\n"
        "        const float denom = fma(-u_r, next_beta, d_r);\n"
        "        const float inv_den = 1.0f / denom;\n"
        "        const float beta_r = l_r * inv_den;\n"
        "        const float gr = fma(-u_r, next_gr, rhs_r) * inv_den;\n"
        "        const float gi = do_im ? (fma(-u_r, next_gi, rhs_i) * inv_den) : 0.0f;\n"
        "        beta_buf[k_idx] = beta_r;\n"
        "        gr_buf[k_idx] = gr;\n"
        "        if (do_im) gi_buf[k_idx] = gi;\n"
        "        const float pv = df_to_f(Pacc);\n"
        "        Pacc = df_two_sum(1.0f, -pv * beta_r);\n"
        "        Qr_acc = df_add_f(Qr_acc, pv * gr);\n"
        "        if (do_im) Qi_acc = df_add_f(Qi_acc, pv * gi);\n"
        "        next_beta = beta_r;\n"
        "        next_gr = gr;\n"
        "        next_gi = gi;\n"
        "        br_hi = br_md; br_md = br_lo;\n"
        "        bi_hi = bi_md; bi_md = bi_lo;\n"
        "    }\n"
        "    float ar = (cnt > 1u) ? (-df_div_f(Qr_acc, Pacc)) : 0.0f;\n"
        "    float ai = (do_im && cnt > 1u) ? (-df_div_f(Qi_acc, Pacc)) : 0.0f;\n"
        "    fr[b_off + ulong(par) * stride] = ar;\n"
        "    fi[b_off + ulong(par) * stride] = ai;\n"
        "    for (uint r = 1u; r < cnt; r++) {\n"
        "        const ulong k_idx = b_off + ulong(par + 2u * r) * stride;\n"
        "        const float bv = beta_buf[k_idx];\n"
        "        ar = fma(-bv, ar, gr_buf[k_idx]);\n"
        "        fr[k_idx] = ar;\n"
        "        if (do_im) {\n"
        "            ai = fma(-bv, ai, gi_buf[k_idx]);\n"
        "            fi[k_idx] = ai;\n"
        "        } else {\n"
        "            fi[k_idx] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillars 3 & 4 (NS2D, NLS2D, KS1D) & 48-Bit TwoSum Summaries
// ---------------------------------------------------------------------------

static NSString *spectral_msl_part3(void)
{
    static const char *s =
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 3: Single-CB 2D Incompressible Navier-Stokes IFRK4 + 2/3 Rule\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "// Fused spec prep (ux, uy, wx, wy) + 4-channel batched inverse col FFT!\n"
        "// Grid: (ceil(nxh / K), 4 * batch) where ch = tgid.y & 3, b = tgid.y >> 2.\n"
        "kernel void sp_ns2d_col_inv4(\n"
        "    device const float2 *w_in [[buffer(0)]],\n"
        "    device float2 *out4 [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    constant PFft2d &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint K = P.cols_per_tg;\n"
        "    const uint t_col = T / K;\n"
        "    const uint cl = tid & (K - 1u);\n"
        "    const uint t = tid / K;\n"
        "    const uint col = tgid.x * K + cl;\n"
        "    const uint ch = tgid.y & 3u;\n"
        "    const uint b = tgid.y >> 2u;\n"
        "    const uint ny = P.ny, nxh = P.nxh;\n"
        "    const uint base = cl * ny;\n"
        "    const bool act = (b < P.batch && col < nxh);\n"
        "    const ulong slice = ulong(ny) * ulong(nxh);\n"
        "    device const float2 *wb = w_in + ulong(b) * slice;\n"
        "    device float2 *ob = out4 + ulong(b * 4u + ch) * slice;\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    if (act) {\n"
        "        const bool x_ok = (col * 3u < P.nx);\n"
        "        const float kx = (col == (P.nx >> 1u)) ? 0.0f : (P.dkx * float(col));\n"
        "        const float kx2 = kx * kx;\n"
        "        for (uint q = t; q < ny; q += t_col) {\n"
        "            int qi = (q <= (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "            float2 val = float2(0.0f);\n"
        "            if (x_ok && uint(abs(qi)) * 3u < ny && !(col == 0u && q == 0u)) {\n"
        "                float ky = (q == (ny >> 1u)) ? 0.0f : (P.dky * float(qi));\n"
        "                float2 w = wb[ulong(q) * nxh + col];\n"
        "                if (ch < 2u) {\n"
        "                    float inv_k2 = 1.0f / (kx2 + ky * ky);\n"
        "                    float2 psi = w * inv_k2;\n"
        "                    val = (ch == 0u) ? float2(-ky * psi.y, ky * psi.x)\n"
        "                                     : float2(kx * psi.y, -kx * psi.x);\n"
        "                } else {\n"
        "                    val = (ch == 2u) ? float2(-kx * w.y, kx * w.x)\n"
        "                                     : float2(-ky * w.y, ky * w.x);\n"
        "                }\n"
        "            }\n"
        "            sm[base + swz16(q)] = val;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint q = t; q < ny; q += t_col) sm[base + swz16(q)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, t_col, tw_c2c, true);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_col) ob[ulong(y) * nxh + col] = sm[base + swz16(y)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// ZERO-PHYSICAL-DRAM fused 4x C2R + advect -(ux*wx + uy*wy) + R2C!\n"
        "static inline void ns_c2r_row_to_sm(\n"
        "    device const float2 *xi, threadgroup float2 *sm, uint base, uint M,\n"
        "    uint t, uint t_row, bool act,\n"
        "    device const float2 *tw_c2c, device const float2 *tw_half) {\n"
        "    const uint mh = M >> 1u;\n"
        "    if (act) {\n"
        "        if (t == 0u) {\n"
        "            float x0 = xi[0u].x, xm = xi[M].x;\n"
        "            sm[base + swz16(0u)] = float2(x0 + xm, x0 - xm);\n"
        "            float2 xh = xi[mh];\n"
        "            sm[base + swz16(mh)] = float2(2.0f * xh.x, -2.0f * xh.y);\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = xi[k], b = xi[mk];\n"
        "            float2 e2 = float2(a.x + b.x, a.y - b.y);\n"
        "            float2 d  = float2(a.x - b.x, a.y + b.y);\n"
        "            float2 w  = tw_half[k];\n"
        "            float2 o2 = float2(fma(w.x, d.x, w.y * d.y), fma(w.x, d.y, -w.y * d.x));\n"
        "            sm[base + swz16(k)]  = float2(e2.x - o2.y, e2.y + o2.x);\n"
        "            sm[base + swz16(mk)] = float2(e2.x + o2.y, -e2.y + o2.x);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, t_row, tw_c2c, true);\n"
        "}\n"
        "\n"
        "kernel void sp_ns2d_row_advect_fused(\n"
        "    device const float2 *in4 [[buffer(0)]],\n"
        "    device float2 *nl_out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    constant PFft2d &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    threadgroup float2 *acc_sm [[threadgroup(1)]],\n"
        "    threadgroup float2 *tmp_sm [[threadgroup(2)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint R = P.cols_per_tg;\n"
        "    const uint t_row = T / R;\n"
        "    const uint rl = tid / t_row;\n"
        "    const uint t = tid & (t_row - 1u);\n"
        "    const uint y = tgid.x * R + rl;\n"
        "    const uint b = tgid.y;\n"
        "    const uint M = P.m; // nx / 2\n"
        "    const uint mh = M >> 1u;\n"
        "    const uint base = rl * M;\n"
        "    const bool act = (y < P.ny && b < P.batch);\n"
        "    const ulong slice = ulong(P.ny) * ulong(P.nxh);\n"
        "    const ulong r_off = ulong(act ? y : 0u) * ulong(P.nxh);\n"
        "    const uint b_safe = act ? b : 0u;\n"
        "    device const float2 *ux_r = in4 + ulong(b_safe * 4u + 0u) * slice + r_off;\n"
        "    device const float2 *uy_r = in4 + ulong(b_safe * 4u + 1u) * slice + r_off;\n"
        "    device const float2 *wx_r = in4 + ulong(b_safe * 4u + 2u) * slice + r_off;\n"
        "    device const float2 *wy_r = in4 + ulong(b_safe * 4u + 3u) * slice + r_off;\n"
        "    device float2 *xo = nl_out + ulong(b_safe) * slice + r_off;\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    const float sc = P.scale;\n"
        "    ns_c2r_row_to_sm(ux_r, sm, base, M, t, t_row, act, tw_c2c, tw_half);\n"
        "    for (uint j = t; j < M; j += t_row) tmp_sm[base + j] = sm[base + swz16(j)] * sc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    ns_c2r_row_to_sm(wx_r, sm, base, M, t, t_row, act, tw_c2c, tw_half);\n"
        "    for (uint j = t; j < M; j += t_row) acc_sm[base + j] = -(tmp_sm[base + j] * (sm[base + swz16(j)] * sc));\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    ns_c2r_row_to_sm(uy_r, sm, base, M, t, t_row, act, tw_c2c, tw_half);\n"
        "    for (uint j = t; j < M; j += t_row) tmp_sm[base + j] = sm[base + swz16(j)] * sc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    ns_c2r_row_to_sm(wy_r, sm, base, M, t, t_row, act, tw_c2c, tw_half);\n"
        "    for (uint j = t; j < M; j += t_row) {\n"
        "        float2 vv = acc_sm[base + j] - tmp_sm[base + j] * (sm[base + swz16(j)] * sc);\n"
        "        sm[base + swz16(j)] = vv;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, t_row, tw_c2c, false);\n"
        "    if (act) {\n"
        "        if (t == 0u) {\n"
        "            float2 dc = sm[base + swz16(0u)];\n"
        "            xo[0u] = float2(dc.x + dc.y, 0.0f);\n"
        "            xo[M]  = float2(dc.x - dc.y, 0.0f);\n"
        "            float2 zm = sm[base + swz16(mh)];\n"
        "            xo[mh] = float2(zm.x, -zm.y);\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = sm[base + swz16(k)], c = sm[base + swz16(mk)];\n"
        "            float2 e = float2(0.5f * (a.x + c.x), 0.5f * (a.y - c.y));\n"
        "            float2 o = float2(0.5f * (a.y + c.y), 0.5f * (c.x - a.x));\n"
        "            float2 w = cmul(tw_half[k], o);\n"
        "            xo[k]  = e + w;\n"
        "            xo[mk] = float2(e.x - w.x, -(e.y - w.y));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused forward col FFT of nl_row + 2/3 dealiasing + ZERO-exp separable IFRK4 stage!\n"
        "kernel void sp_ns2d_col_fwd_ifrk4(\n"
        "    device const float2 *nl_in [[buffer(0)]],\n"
        "    device float2 *w_cur [[buffer(1)]],\n"
        "    device float2 *w_st [[buffer(2)]],\n"
        "    device float2 *w_acc [[buffer(3)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(4)]],\n"
        "    device const float *exp_tbl [[buffer(5)]],\n"
        "    constant PFft2d &P [[buffer(6)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint K = P.cols_per_tg;\n"
        "    const uint t_col = T / K;\n"
        "    const uint cl = tid & (K - 1u);\n"
        "    const uint t = tid / K;\n"
        "    const uint col = tgid.x * K + cl;\n"
        "    const uint b = tgid.y;\n"
        "    const uint ny = P.ny, nxh = P.nxh;\n"
        "    const uint base = cl * ny;\n"
        "    const bool act = (b < P.batch && col < nxh);\n"
        "    const ulong slice = ulong(ny) * ulong(nxh);\n"
        "    device const float2 *nlb = nl_in + ulong(b) * slice;\n"
        "    device float2 *wcb = w_cur + ulong(b) * slice;\n"
        "    device float2 *wsb = w_st  + ulong(b) * slice;\n"
        "    device float2 *wab = w_acc + ulong(b) * slice;\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = nlb[ulong(y) * nxh + col];\n"
        "    } else {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, t_col, tw_c2c, false);\n"
        "    if (act) {\n"
        "        const bool x_ok = (col * 3u < P.nx);\n"
        "        const uint stage = P.flags;\n"
        "        const float ex = exp_tbl[col];\n"
        "        for (uint q = t; q < ny; q += t_col) {\n"
        "            const ulong idx = ulong(q) * nxh + col;\n"
        "            int qi = (q <= (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "            float dm = (x_ok && uint(abs(qi)) * 3u < ny) ? P.dt : 0.0f;\n"
        "            float2 kv = sm[base + swz16(q)] * dm;\n"
        "            if (stage == 0u) {\n"
        "                float e1 = ex * exp_tbl[nxh + q];\n"
        "                float e2 = e1 * e1;\n"
        "                float2 wc = wcb[idx];\n"
        "                wab[idx] = e2 * (wc + (1.0f / 6.0f) * kv);\n"
        "                wsb[idx] = e1 * (wc + 0.5f * kv);\n"
        "            } else if (stage == 1u) {\n"
        "                float e1 = ex * exp_tbl[nxh + q];\n"
        "                wab[idx] = wab[idx] + ((1.0f / 3.0f) * e1) * kv;\n"
        "                wsb[idx] = e1 * wcb[idx] + 0.5f * kv;\n"
        "            } else if (stage == 2u) {\n"
        "                float e1 = ex * exp_tbl[nxh + q];\n"
        "                float e2 = e1 * e1;\n"
        "                wab[idx] = wab[idx] + ((1.0f / 3.0f) * e1) * kv;\n"
        "                wsb[idx] = e2 * wcb[idx] + e1 * kv;\n"
        "            } else {\n"
        "                wcb[idx] = wab[idx] + (1.0f / 6.0f) * kv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General column C2C FFT (flags==0 fwd, flags==1 inv, flags==2 vel_ux, flags==3 vel_uy)\n"
        "kernel void sp_col_c2c_general(\n"
        "    device const float2 *in [[buffer(0)]],\n"
        "    device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    constant PFft2d &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint K = P.cols_per_tg;\n"
        "    const uint t_col = T / K;\n"
        "    const uint cl = tid & (K - 1u);\n"
        "    const uint t = tid / K;\n"
        "    const uint col = tgid.x * K + cl;\n"
        "    const uint b = tgid.y;\n"
        "    const uint ny = P.ny, nxh = P.nxh;\n"
        "    const uint base = cl * ny;\n"
        "    const bool act = (b < P.batch && col < nxh);\n"
        "    const ulong slice = ulong(ny) * ulong(nxh);\n"
        "    device const float2 *ib = in + ulong(b) * slice;\n"
        "    device float2 *ob = out + ulong(b) * slice;\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    if (act) {\n"
        "        if (P.flags >= 2u) {\n"
        "            const float kx = (col == (P.nx >> 1u)) ? 0.0f : (P.dkx * float(col));\n"
        "            const float kx2 = kx * kx;\n"
        "            for (uint q = t; q < ny; q += t_col) {\n"
        "                int qi = (q <= (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "                float ky = (q == (ny >> 1u)) ? 0.0f : (P.dky * float(qi));\n"
        "                float k2 = kx2 + ky * ky;\n"
        "                float2 val = float2(0.0f);\n"
        "                if (k2 > 0.0f) {\n"
        "                    float2 psi = ib[ulong(q) * nxh + col] / k2;\n"
        "                    val = (P.flags == 2u) ? float2(-ky * psi.y, ky * psi.x)\n"
        "                                          : float2(kx * psi.y, -kx * psi.x);\n"
        "                }\n"
        "                sm[base + swz16(q)] = val;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = ib[ulong(y) * nxh + col];\n"
        "        }\n"
        "    } else {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, t_col, tw_c2c, P.flags != 0u);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_col) ob[ulong(y) * nxh + col] = sm[base + swz16(y)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 4A: Single-CB 2D Split-Step Fourier NLS / Gross-Pitaevskii\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "// flags: 0 = half_nl + row_fwd (psi_in->F), 1 = row_inv + full_nl + row_fwd (F->F),\n"
        "//        2 = row_inv + half_nl (F->psi_out). Uses packed_float2 for off4=4u safety!\n"
        "kernel void sp_nls2d_row_pass(\n"
        "    device const packed_float2 *psi_in [[buffer(0)]],\n"
        "    device packed_float2 *psi_out [[buffer(1)]],\n"
        "    device float2 *F [[buffer(2)]],\n"
        "    device const float *pot [[buffer(3)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(4)]],\n"
        "    device SpState *st [[buffer(5)]],\n"
        "    constant PFft2d &P [[buffer(6)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint R = P.cols_per_tg;\n"
        "    const uint t_row = T / R;\n"
        "    const uint rl = tid / t_row;\n"
        "    const uint t = tid & (t_row - 1u);\n"
        "    const uint y = tgid.x * R + rl;\n"
        "    const uint b = tgid.y;\n"
        "    const uint nx = P.nx, ny = P.ny;\n"
        "    const uint base = rl * nx;\n"
        "    const bool act = (y < ny && b < P.batch);\n"
        "    const ulong row_f = (ulong(b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    const ulong row_ext = (ulong(P.b_start + b) * ulong(ny) + ulong(y)) * ulong(nx);\n"
        "    const bool has_pot = (P.dealias != 0u);\n"
        "    device const float *prow = (act && has_pot) ? (pot + ulong(y) * ulong(nx)) : nullptr;\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    bool bad = false;\n"
        "    if (P.flags == 0u) {\n"
        "        if (act) {\n"
        "            for (uint x = t; x < nx; x += t_row) {\n"
        "                float2 v = float2(psi_in[row_ext + x]);\n"
        "                float pv = has_pot ? prow[x] : 0.0f;\n"
        "                if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(pv)) bad = true;\n"
        "                float th = P.dt * fma(P.g, fma(v.x, v.x, v.y * v.y), pv);\n"
        "                float cs; float sn = sincos(th, cs);\n"
        "                sm[base + swz16(x)] = float2(fma(v.x, cs, -v.y * sn), fma(v.x, sn, v.y * cs));\n"
        "            }\n"
        "        } else {\n"
        "            for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = float2(0.0f);\n"
        "        }\n"
        "        if (bad) mark_nf(st);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft_c2c_sm(sm, base, nx, t, t_row, tw_c2c, false);\n"
        "        if (act) {\n"
        "            for (uint x = t; x < nx; x += t_row) F[row_f + x] = sm[base + swz16(x)];\n"
        "        }\n"
        "    } else {\n"
        "        if (act) {\n"
        "            for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = F[row_f + x];\n"
        "        } else {\n"
        "            for (uint x = t; x < nx; x += t_row) sm[base + swz16(x)] = float2(0.0f);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft_c2c_sm(sm, base, nx, t, t_row, tw_c2c, true);\n"
        "        if (act) {\n"
        "            const float sc = P.scale;\n"
        "            for (uint x = t; x < nx; x += t_row) {\n"
        "                float2 v = sm[base + swz16(x)] * sc;\n"
        "                float pv = has_pot ? prow[x] : 0.0f;\n"
        "                float th = P.dt * fma(P.g, fma(v.x, v.x, v.y * v.y), pv);\n"
        "                float cs; float sn = sincos(th, cs);\n"
        "                float2 r = float2(fma(v.x, cs, -v.y * sn), fma(v.x, sn, v.y * cs));\n"
        "                if (P.flags == 2u) {\n"
        "                    if (!isfinite(r.x) || !isfinite(r.y)) bad = true;\n"
        "                    psi_out[row_ext + x] = packed_float2(r);\n"
        "                } else {\n"
        "                    sm[base + swz16(x)] = r;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (P.flags == 1u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            fft_c2c_sm(sm, base, nx, t, t_row, tw_c2c, false);\n"
        "            if (act) {\n"
        "                for (uint x = t; x < nx; x += t_row) F[row_f + x] = sm[base + swz16(x)];\n"
        "            }\n"
        "        } else if (bad) {\n"
        "            mark_nf(st);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sp_nls2d_col_kin_fused(\n"
        "    device float2 *F [[buffer(0)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(1)]],\n"
        "    device const float2 *ph_tbl [[buffer(2)]],\n"
        "    constant PFft2d &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    const uint T = T2.x;\n"
        "    const uint K = P.cols_per_tg;\n"
        "    const uint t_col = T / K;\n"
        "    const uint cl = tid & (K - 1u);\n"
        "    const uint t = tid / K;\n"
        "    const uint col = tgid.x * K + cl;\n"
        "    const uint b = tgid.y;\n"
        "    const uint ny = P.ny, nx = P.nx;\n"
        "    const uint base = cl * ny;\n"
        "    const bool act = (b < P.batch && col < nx);\n"
        "    device float2 *Fb = F + ulong(b) * ulong(ny) * ulong(nx);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = Fb[ulong(y) * nx + col];\n"
        "    } else {\n"
        "        for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, t_col, tw_c2c, false);\n"
        "    if (act) {\n"
        "        const float2 phx = ph_tbl[col];\n"
        "        for (uint q = t; q < ny; q += t_col) {\n"
        "            float2 phk = cmul(phx, ph_tbl[nx + q]);\n"
        "            sm[base + swz16(q)] = cmul(sm[base + swz16(q)], phk);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, t_col, tw_c2c, true);\n"
        "    if (act) {\n"
        "        for (uint y = t; y < ny; y += t_col) Fb[ulong(y) * nx + col] = sm[base + swz16(y)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 4B: Persistent Single-Dispatch 1D Kuramoto-Sivashinsky ETDRK4\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "static inline void ks_nl_eval_sm(\n"
        "    const thread float2 *sr, float2 s_nyq,\n"
        "    thread float2 *nr, thread float2 &n_nyq,\n"
        "    threadgroup float2 *sm, threadgroup float2 *nyq_s,\n"
        "    device const KsW *W, uint M, uint tid, uint T, float inv_n,\n"
        "    device const float2 *tw_c2c, device const float2 *tw_half) {\n"
        "    const uint mh = M >> 1u;\n"
        "    // Store sr[u] into sm[k] temporarily so partner M - k can be read\n"
        "    for (uint u = 0u; u < 8u; u++) {\n"
        "        uint k = tid + u * T;\n"
        "        if (k < M) sm[k] = sr[u];\n"
        "    }\n"
        "    if (tid == 0u) nyq_s[0u] = s_nyq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Pack C2R into registers, then write swizzled into sm\n"
        "    float2 pk_lo[4], pk_hi[4];\n"
        "    uint k_lo[4];\n"
        "    uint np = 0u;\n"
        "    float2 pk0 = float2(0.0f), pkh = float2(0.0f);\n"
        "    if (tid == 0u) {\n"
        "        float x0 = sm[0u].x, xm = nyq_s[0u].x;\n"
        "        pk0 = float2(x0 + xm, x0 - xm);\n"
        "        float2 xh = sm[mh];\n"
        "        pkh = float2(2.0f * xh.x, -2.0f * xh.y);\n"
        "    }\n"
        "    for (uint k = 1u + tid; k < mh; k += T) {\n"
        "        uint mk = M - k;\n"
        "        float2 a = sm[k], b = sm[mk];\n"
        "        float2 e2 = float2(a.x + b.x, a.y - b.y);\n"
        "        float2 d  = float2(a.x - b.x, a.y + b.y);\n"
        "        float2 w  = tw_half[k];\n"
        "        float2 o2 = float2(fma(w.x, d.x, w.y * d.y), fma(w.x, d.y, -w.y * d.x));\n"
        "        k_lo[np] = k;\n"
        "        pk_lo[np] = float2(e2.x - o2.y, e2.y + o2.x);\n"
        "        pk_hi[np] = float2(e2.x + o2.y, -e2.y + o2.x);\n"
        "        np++;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        sm[swz16(0u)] = pk0;\n"
        "        sm[swz16(mh)] = pkh;\n"
        "    }\n"
        "    for (uint i = 0u; i < np; i++) {\n"
        "        uint k = k_lo[i];\n"
        "        sm[swz16(k)] = pk_lo[i];\n"
        "        sm[swz16(M - k)] = pk_hi[i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, M, tid, T, tw_c2c, true);\n"
        "    // Square physical u in place inside sm, then forward R2C FFT\n"
        "    for (uint j = tid; j < M; j += T) {\n"
        "        float2 u_val = sm[swz16(j)] * inv_n;\n"
        "        sm[swz16(j)] = u_val * u_val;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, M, tid, T, tw_c2c, false);\n"
        "    // Unpack R2C directly into nr[u] and multiply by i * (-0.5 * k) * dealias\n"
        "    if (tid == 0u) n_nyq = float2(0.0f);\n"
        "    for (uint u = 0u; u < 8u; u++) {\n"
        "        uint k = tid + u * T;\n"
        "        if (k < M) {\n"
        "            float2 X;\n"
        "            if (k == 0u) {\n"
        "                float2 dc = sm[swz16(0u)];\n"
        "                X = float2(dc.x + dc.y, 0.0f);\n"
        "            } else if (k == mh) {\n"
        "                float2 zm = sm[swz16(mh)];\n"
        "                X = float2(zm.x, -zm.y);\n"
        "            } else if (k < mh) {\n"
        "                float2 a = sm[swz16(k)], b = sm[swz16(M - k)];\n"
        "                float2 e = float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y));\n"
        "                float2 o = float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x));\n"
        "                X = e + cmul(tw_half[k], o);\n"
        "            } else {\n"
        "                uint mk = M - k;\n"
        "                float2 a = sm[swz16(mk)], b = sm[swz16(k)];\n"
        "                float2 e = float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y));\n"
        "                float2 o = float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x));\n"
        "                float2 t = cmul(tw_half[mk], o);\n"
        "                X = float2(e.x - t.x, -(e.y - t.y));\n"
        "            }\n"
        "            KsW wk = W[k];\n"
        "            float f = wk.neg_half_k * wk.dealias;\n"
        "            nr[u] = float2(-f * X.y, f * X.x);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "kernel void sp_ks1d_persistent(\n"
        "    device const float *u_in [[buffer(0)]],\n"
        "    device float *u_out [[buffer(1)]],\n"
        "    device const KsW *W [[buffer(2)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(3)]],\n"
        "    device const float2 *tw_half_all [[buffer(4)]],\n"
        "    device SpState *st [[buffer(5)]],\n"
        "    constant PKs &P [[buffer(6)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.b_count) return;\n"
        "    threadgroup float2 nyq_s[4];\n"
        "    const uint M = P.m, mh = M >> 1u;\n"
        "    const ulong off = ulong(P.b_start + tgid) * ulong(P.n);\n"
        "    device const float *xi = u_in + off;\n"
        "    device float *xo = u_out + off;\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    bool bad = false;\n"
        "    for (uint j = tid; j < M; j += T) {\n"
        "        float a = xi[2u * j], b = xi[2u * j + 1u];\n"
        "        if (!isfinite(a) || !isfinite(b)) bad = true;\n"
        "        sm[swz16(j)] = float2(a, b);\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, M, tid, T, tw_c2c, false);\n"
        "    float2 rv[8], ra[8], rnv[8], racc[8], rtmp[8];\n"
        "    float2 v_nyq = float2(0.0f), a_nyq = float2(0.0f), nv_nyq = float2(0.0f);\n"
        "    float2 acc_nyq = float2(0.0f), tmp_nyq = float2(0.0f);\n"
        "    if (tid == 0u) {\n"
        "        float2 dc = sm[swz16(0u)];\n"
        "        v_nyq = float2(dc.x - dc.y, 0.0f);\n"
        "    }\n"
        "    for (uint u = 0u; u < 8u; u++) {\n"
        "        uint k = tid + u * T;\n"
        "        rv[u] = float2(0.0f); ra[u] = float2(0.0f);\n"
        "        rnv[u] = float2(0.0f); racc[u] = float2(0.0f); rtmp[u] = float2(0.0f);\n"
        "        if (k < M) {\n"
        "            if (k == 0u) {\n"
        "                float2 dc = sm[swz16(0u)];\n"
        "                rv[u] = float2(dc.x + dc.y, 0.0f);\n"
        "            } else if (k == mh) {\n"
        "                float2 zm = sm[swz16(mh)];\n"
        "                rv[u] = float2(zm.x, -zm.y);\n"
        "            } else if (k < mh) {\n"
        "                float2 a = sm[swz16(k)], b = sm[swz16(M - k)];\n"
        "                float2 e = float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y));\n"
        "                float2 o = float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x));\n"
        "                rv[u] = e + cmul(tw_half[k], o);\n"
        "            } else {\n"
        "                uint mk = M - k;\n"
        "                float2 a = sm[swz16(mk)], b = sm[swz16(k)];\n"
        "                float2 e = float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y));\n"
        "                float2 o = float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x));\n"
        "                float2 t = cmul(tw_half[mk], o);\n"
        "                rv[u] = float2(e.x - t.x, -(e.y - t.y));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint step = 0u; step < P.n_steps; step++) {\n"
        "        ks_nl_eval_sm(rv, v_nyq, rnv, nv_nyq, sm, nyq_s, W, M, tid, T,\n"
        "                      P.inv_n, tw_c2c, tw_half);\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint k = tid + u * T;\n"
        "            if (k < M) {\n"
        "                KsW wk = W[k];\n"
        "                ra[u]   = wk.E2 * rv[u] + wk.Q * rnv[u];\n"
        "                racc[u] = wk.E  * rv[u] + wk.f1 * rnv[u];\n"
        "            }\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            KsW wm = W[M];\n"
        "            a_nyq   = wm.E2 * v_nyq + wm.Q * nv_nyq;\n"
        "            acc_nyq = wm.E  * v_nyq + wm.f1 * nv_nyq;\n"
        "        }\n"
        "        // Stage 2: Na = N(a), b = E2*v + Q*Na\n"
        "        ks_nl_eval_sm(ra, a_nyq, rtmp, tmp_nyq, sm, nyq_s, W, M, tid, T,\n"
        "                      P.inv_n, tw_c2c, tw_half);\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint k = tid + u * T;\n"
        "            if (k < M) {\n"
        "                KsW wk = W[k];\n"
        "                racc[u] += (2.0f * wk.f2) * rtmp[u];\n"
        "                rtmp[u]  = wk.E2 * rv[u] + wk.Q * rtmp[u];\n"
        "            }\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            KsW wm = W[M];\n"
        "            acc_nyq += (2.0f * wm.f2) * tmp_nyq;\n"
        "            tmp_nyq  = wm.E2 * v_nyq + wm.Q * tmp_nyq;\n"
        "        }\n"
        "        // Stage 3: Nb = N(b), c = E2*a + Q*(2*Nb - Nv)\n"
        "        ks_nl_eval_sm(rtmp, tmp_nyq, rtmp, tmp_nyq, sm, nyq_s, W, M, tid, T,\n"
        "                      P.inv_n, tw_c2c, tw_half);\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint k = tid + u * T;\n"
        "            if (k < M) {\n"
        "                KsW wk = W[k];\n"
        "                racc[u] += (2.0f * wk.f2) * rtmp[u];\n"
        "                rtmp[u]  = wk.E2 * ra[u] + wk.Q * (2.0f * rtmp[u] - rnv[u]);\n"
        "            }\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            KsW wm = W[M];\n"
        "            acc_nyq += (2.0f * wm.f2) * tmp_nyq;\n"
        "            tmp_nyq  = wm.E2 * a_nyq + wm.Q * (2.0f * tmp_nyq - nv_nyq);\n"
        "        }\n"
        "        // Stage 4: Nc = N(c), v = acc + f3*Nc\n"
        "        ks_nl_eval_sm(rtmp, tmp_nyq, rtmp, tmp_nyq, sm, nyq_s, W, M, tid, T,\n"
        "                      P.inv_n, tw_c2c, tw_half);\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint k = tid + u * T;\n"
        "            if (k < M) rv[u] = racc[u] + W[k].f3 * rtmp[u];\n"
        "        }\n"
        "        if (tid == 0u) v_nyq = acc_nyq + W[M].f3 * tmp_nyq;\n"
        "    }\n"
        "\n"
        "    // Final C2R back to u_out\n"
        "    for (uint u = 0u; u < 8u; u++) {\n"
        "        uint k = tid + u * T;\n"
        "        if (k < M) sm[k] = rv[u];\n"
        "    }\n"
        "    if (tid == 0u) nyq_s[0u] = v_nyq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 pk_lo[4], pk_hi[4]; uint k_lo[4]; uint np = 0u;\n"
        "    float2 pk0 = float2(0.0f), pkh = float2(0.0f);\n"
        "    if (tid == 0u) {\n"
        "        float x0 = sm[0u].x, xm = nyq_s[0u].x;\n"
        "        pk0 = float2(x0 + xm, x0 - xm);\n"
        "        float2 xh = sm[mh];\n"
        "        pkh = float2(2.0f * xh.x, -2.0f * xh.y);\n"
        "    }\n"
        "    for (uint k = 1u + tid; k < mh; k += T) {\n"
        "        uint mk = M - k;\n"
        "        float2 a = sm[k], b = sm[mk];\n"
        "        float2 e2 = float2(a.x + b.x, a.y - b.y);\n"
        "        float2 d  = float2(a.x - b.x, a.y + b.y);\n"
        "        float2 w  = tw_half[k];\n"
        "        float2 o2 = float2(fma(w.x, d.x, w.y * d.y), fma(w.x, d.y, -w.y * d.x));\n"
        "        k_lo[np] = k;\n"
        "        pk_lo[np] = float2(e2.x - o2.y, e2.y + o2.x);\n"
        "        pk_hi[np] = float2(e2.x + o2.y, -e2.y + o2.x);\n"
        "        np++;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) { sm[swz16(0u)] = pk0; sm[swz16(mh)] = pkh; }\n"
        "    for (uint i = 0u; i < np; i++) {\n"
        "        sm[swz16(k_lo[i])] = pk_lo[i];\n"
        "        sm[swz16(M - k_lo[i])] = pk_hi[i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, M, tid, T, tw_c2c, true);\n"
        "    for (uint j = tid; j < M; j += T) {\n"
        "        float2 v = sm[swz16(j)] * P.inv_n;\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "        xo[2u * j] = v.x;\n"
        "        xo[2u * j + 1u] = v.y;\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// 48-Bit Knuth TwoSum Summary Kernels (Preserving .x + .y & df_from_u32)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "static inline float2 tg_df_sum(float2 v, uint tid,\n"
        "                               threadgroup float2 *sbuf) {\n"
        "    sbuf[tid] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = SP_RED_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) sbuf[tid] = df_add(sbuf[tid], sbuf[tid + off]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    return sbuf[0u];\n"
        "}\n"
        "static inline float tg_fmax(float v, uint tid, threadgroup float *mbuf) {\n"
        "    mbuf[tid] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = SP_RED_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) mbuf[tid] = max(mbuf[tid], mbuf[tid + off]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    return mbuf[0u];\n"
        "}\n"
        "\n"
        "// mode 0 = cheb_diff, mode 1 = poisson2d (with rhs_mean), mode 2 = ks1d\n"
        "kernel void sp_summary_real(\n"
        "    device const float *out_buf [[buffer(0)]],\n"
        "    device const float *aux_buf [[buffer(1)]],\n"
        "    device SpState *st [[buffer(2)]],\n"
        "    device float *sum_out [[buffer(3)]],\n"
        "    constant PSum &P [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sbuf[SP_RED_TG];\n"
        "    threadgroup float mbuf[SP_RED_TG];\n"
        "    float mx = 0.0f;\n"
        "    bool bad = false;\n"
        "    for (uint i = tid; i < P.count; i += SP_RED_TG) {\n"
        "        float v = out_buf[i];\n"
        "        if (!isfinite(v)) bad = true;\n"
        "        else mx = max(mx, fabs(v));\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    float gmx = tg_fmax(mx, tid, mbuf);\n"
        "    float inv_mx = (gmx > 1e15f) ? (1.0f / gmx) : 1.0f;\n"
        "    float2 sq = float2(0.0f);\n"
        "    float2 lin = float2(0.0f);\n"
        "    for (uint i = tid; i < P.count; i += SP_RED_TG) {\n"
        "        float v = out_buf[i];\n"
        "        if (isfinite(v)) {\n"
        "            float sv = v * inv_mx;\n"
        "            sq = df_add_f(sq, sv * sv);\n"
        "            if (P.mode == 2u) lin = df_add_f(lin, v);\n"
        "        }\n"
        "        if (P.mode == 1u) {\n"
        "            float r = aux_buf[i];\n"
        "            if (isfinite(r)) lin = df_add_f(lin, r);\n"
        "            else bad = true;\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    float2 tsq = tg_df_sum(sq, tid, sbuf);\n"
        "    float2 tlin = tg_df_sum(lin, tid, sbuf);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float l2 = (gmx > 1e15f) ? (gmx * sqrt(max(df_to_f(tsq), 0.0f)))\n"
        "                                 : sqrt(max(df_to_f(tsq), 0.0f));\n"
        "        st->s0_hi = tsq.x; st->s0_lo = tsq.y;\n"
        "        st->s1_hi = gmx; st->s1_lo = 0.0f;\n"
        "        st->s2_hi = tlin.x; st->s2_lo = tlin.y;\n"
        "        if (P.write_sum != 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            float code = ((ef & 1u) != 0u) ? 1.0f : (((ef & 2u) != 0u) ? 2.0f : 0.0f);\n"
        "            if (P.mode == 0u) {\n"
        "                sum_out[0] = l2; sum_out[1] = gmx; sum_out[2] = 0.0f; sum_out[3] = code;\n"
        "            } else if (P.mode == 1u) {\n"
        "                float rmean = df_div_f(tlin, df_from_u32(P.count));\n"
        "                sum_out[0] = l2; sum_out[1] = gmx; sum_out[2] = rmean; sum_out[3] = code;\n"
        "            } else {\n"
        "                float mm = df_div_f(tlin, df_from_u32(P.count_b)) * P.scale0;\n"
        "                sum_out[0] = mm; sum_out[1] = l2; sum_out[2] = gmx; sum_out[3] = code;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sp_summary_ns2d(\n"
        "    device const float *omega_out [[buffer(0)]],\n"
        "    device const float2 *w_spec [[buffer(1)]],\n"
        "    device SpState *st [[buffer(2)]],\n"
        "    device float *sum_out [[buffer(3)]],\n"
        "    constant PSum &P [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sbuf[SP_RED_TG];\n"
        "    threadgroup float mbuf[SP_RED_TG];\n"
        "    float mx = 0.0f;\n"
        "    bool bad = false;\n"
        "    for (uint i = tid; i < P.count; i += SP_RED_TG) {\n"
        "        float v = omega_out[i];\n"
        "        if (!isfinite(v)) bad = true;\n"
        "        else mx = max(mx, fabs(v));\n"
        "    }\n"
        "    float gmx = tg_fmax(mx, tid, mbuf);\n"
        "    float inv_mx = (gmx > 1e15f) ? (1.0f / gmx) : 1.0f;\n"
        "    float2 w2 = float2(0.0f);\n"
        "    for (uint i = tid; i < P.count; i += SP_RED_TG) {\n"
        "        float v = omega_out[i];\n"
        "        if (isfinite(v)) {\n"
        "            float sv = v * inv_mx;\n"
        "            w2 = df_add_f(w2, sv * sv);\n"
        "        }\n"
        "    }\n"
        "    const uint ny = P.ny, nx = P.nx, nxh = (nx >> 1u) + 1u;\n"
        "    const uint spec_tot = P.count_b * ny * nxh;\n"
        "    float wmx = 0.0f;\n"
        "    for (uint idx = tid; idx < spec_tot; idx += SP_RED_TG) {\n"
        "        float2 w = w_spec[idx];\n"
        "        if (!isfinite(w.x) || !isfinite(w.y)) bad = true;\n"
        "        else wmx = max(wmx, max(fabs(w.x), fabs(w.y)));\n"
        "    }\n"
        "    float gwmx = tg_fmax(wmx, tid, mbuf);\n"
        "    float inv_wmx = (gwmx > 1e15f) ? (1.0f / gwmx) : 1.0f;\n"
        "    float2 ke = float2(0.0f);\n"
        "    for (uint idx = tid; idx < spec_tot; idx += SP_RED_TG) {\n"
        "        float2 w = w_spec[idx];\n"
        "        if (!isfinite(w.x) || !isfinite(w.y)) continue;\n"
        "        uint rem = idx % (ny * nxh);\n"
        "        uint q = (P.mode != 0u) ? (rem % ny) : (rem / nxh);\n"
        "        uint col = (P.mode != 0u) ? (rem / ny) : (rem - q * nxh);\n"
        "        int qi = (q <= (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "        float kx = (col == (nx >> 1u)) ? 0.0f : (P.dkx * float(col));\n"
        "        float ky = (q == (ny >> 1u)) ? 0.0f : (P.dky * float(qi));\n"
        "        float k2 = kx * kx + ky * ky;\n"
        "        if (k2 > 0.0f) {\n"
        "            float2 sw = w * inv_wmx;\n"
        "            float mult = (col == 0u || col == (nx >> 1u)) ? 1.0f : 2.0f;\n"
        "            ke = df_add_f(ke, mult * fma(sw.x, sw.x, sw.y * sw.y) / k2);\n"
        "        }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    float2 tw2 = tg_df_sum(w2, tid, sbuf);\n"
        "    float2 tke = tg_df_sum(ke, tid, sbuf);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float hw = float(ny) * float(nx);\n"
        "        float ke_sc = 0.5f * df_to_f(tke) / (hw * hw);\n"
        "        float ens_sc = 0.5f * df_to_f(tw2) / hw;\n"
        "        st->s0_hi = ke_sc; st->s0_lo = (gwmx > 1e15f) ? gwmx : 1.0f;\n"
        "        st->s1_hi = ens_sc; st->s1_lo = 0.0f;\n"
        "        st->s2_hi = gmx; st->s2_lo = 0.0f;\n"
        "        if (P.write_sum != 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            float code = ((ef & 1u) != 0u) ? 1.0f : (((ef & 2u) != 0u) ? 2.0f : 0.0f);\n"
        "            float inv_b = 1.0f / float(P.count_b);\n"
        "            float ke_tot = (gwmx > 1e15f) ? (ke_sc * gwmx * gwmx) : ke_sc;\n"
        "            float ens_tot = (gmx > 1e15f) ? (ens_sc * gmx * gmx) : ens_sc;\n"
        "            sum_out[0] = ke_tot * inv_b;\n"
        "            sum_out[1] = ens_tot * inv_b;\n"
        "            sum_out[2] = gmx;\n"
        "            sum_out[3] = code;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sp_summary_nls2d(\n"
        "    device const packed_float2 *psi_out [[buffer(0)]],\n"
        "    device SpState *st [[buffer(1)]],\n"
        "    device float *sum_out [[buffer(2)]],\n"
        "    constant PSum &P [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sbuf[SP_RED_TG];\n"
        "    threadgroup float mbuf[SP_RED_TG];\n"
        "    float mx = 0.0f;\n"
        "    bool bad = false;\n"
        "    for (uint i = tid; i < P.count; i += SP_RED_TG) {\n"
        "        float2 v = float2(psi_out[i]);\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "        else mx = max(mx, safe_hypot2(v.x, v.y));\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    float gmx = tg_fmax(mx, tid, mbuf);\n"
        "    float inv_mx = (gmx > 1e15f) ? (1.0f / gmx) : 1.0f;\n"
        "    float2 m2 = float2(0.0f);\n"
        "    for (uint i = tid; i < P.count; i += SP_RED_TG) {\n"
        "        float2 v = float2(psi_out[i]);\n"
        "        if (isfinite(v.x) && isfinite(v.y)) {\n"
        "            float2 sv = v * inv_mx;\n"
        "            m2 = df_add_f(m2, fma(sv.x, sv.x, sv.y * sv.y));\n"
        "        }\n"
        "    }\n"
        "    float2 tm2 = tg_df_sum(m2, tid, sbuf);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        st->s0_hi = tm2.x; st->s0_lo = tm2.y;\n"
        "        st->s1_hi = gmx; st->s1_lo = 0.0f;\n"
        "        if (P.write_sum != 0u) {\n"
        "            uint ef = st->err_flags;\n"
        "            float code = ((ef & 1u) != 0u) ? 1.0f : (((ef & 2u) != 0u) ? 2.0f : 0.0f);\n"
        "            float mass = df_div_f(tm2, df_from_u32(P.count_b)) * P.scale0;\n"
        "            if (gmx > 1e15f) mass *= (gmx * gmx);\n"
        "            sum_out[0] = mass; sum_out[1] = gmx; sum_out[2] = 0.0f; sum_out[3] = code;\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Library (MTLMathModeSafe) & Precomputed Twiddles
// ---------------------------------------------------------------------------

typedef struct spectral_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> tw_c2c;
    id<MTLBuffer> tw_half;
    id<MTLBuffer> ro_dummy;
    uint32_t tw_c2c_off[13];
    uint32_t tw_half_off[13];

    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> check_finite;
    id<MTLComputePipelineState> transpose_c2c;
    id<MTLComputePipelineState> transpose_f32_pair;
    id<MTLComputePipelineState> cheb_1d_x;
    id<MTLComputePipelineState> cheb_1d_x_4096;
    id<MTLComputePipelineState> cheb_2d_y;
    id<MTLComputePipelineState> r2c_rows;
    id<MTLComputePipelineState> c2r_rows;
    id<MTLComputePipelineState> pois_col_fused;
    id<MTLComputePipelineState> pois_col_contig;
    id<MTLComputePipelineState> cf_r2c_cols_y;
    id<MTLComputePipelineState> cf_c2r_cols_y;
    id<MTLComputePipelineState> cf_cheb_tau_rows;
    id<MTLComputePipelineState> cf_dct1_rows_contig;
    id<MTLComputePipelineState> cf_tau_solve_contig;
    id<MTLComputePipelineState> ns2d_col_inv4;
    id<MTLComputePipelineState> ns2d_row_advect;
    id<MTLComputePipelineState> ns2d_col_fwd_ifrk4;
    id<MTLComputePipelineState> col_c2c_general;
    id<MTLComputePipelineState> nls2d_row_pass;
    id<MTLComputePipelineState> nls2d_col_kin;
    id<MTLComputePipelineState> ks1d_persistent;
    id<MTLComputePipelineState> sum_real;
    id<MTLComputePipelineState> sum_ns2d;
    id<MTLComputePipelineState> sum_nls2d;
} spectral_gpu_cache;

static pthread_mutex_t g_sp_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static spectral_gpu_cache *g_sp_caches[8];
static size_t g_sp_cache_count = 0u;

static void free_spectral_cache(spectral_gpu_cache *c)
{
    if (c == NULL) return;
    c->lib = nil;
    c->tw_c2c = nil;
    c->tw_half = nil;
    c->ro_dummy = nil;
    c->zero_u32 = nil;
    c->check_finite = nil;
    c->transpose_c2c = nil;
    c->transpose_f32_pair = nil;
    c->cheb_1d_x = nil;
    c->cheb_1d_x_4096 = nil;
    c->cheb_2d_y = nil;
    c->r2c_rows = nil;
    c->c2r_rows = nil;
    c->pois_col_fused = nil;
    c->pois_col_contig = nil;
    c->cf_r2c_cols_y = nil;
    c->cf_c2r_cols_y = nil;
    c->cf_cheb_tau_rows = nil;
    c->cf_dct1_rows_contig = nil;
    c->cf_tau_solve_contig = nil;
    c->ns2d_col_inv4 = nil;
    c->ns2d_row_advect = nil;
    c->ns2d_col_fwd_ifrk4 = nil;
    c->col_c2c_general = nil;
    c->nls2d_row_pass = nil;
    c->nls2d_col_kin = nil;
    c->ks1d_persistent = nil;
    c->sum_real = nil;
    c->sum_ns2d = nil;
    c->sum_nls2d = nil;
    free(c);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "missing Metal function %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg && msz > 0u) {
        snprintf(msg, msz, "pipeline %s failed: %s", name.UTF8String,
                 err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static spectral_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                              size_t msz)
{
    pthread_mutex_lock(&g_sp_cache_lock);
    for (size_t i = 0u; i < g_sp_cache_count; i++) {
        if (g_sp_caches[i] != NULL && g_sp_caches[i]->dev == dev) {
            spectral_gpu_cache *hit = g_sp_caches[i];
            pthread_mutex_unlock(&g_sp_cache_lock);
            return hit;
        }
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSString *src = [NSString
        stringWithFormat:@"%@%@%@", spectral_msl_part1(), spectral_msl_part2(),
                         spectral_msl_part3()];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_sp_cache_lock);
        return NULL;
    }

    spectral_gpu_cache *c = (spectral_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for spectral GPU cache");
        pthread_mutex_unlock(&g_sp_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;

    // Upload exact double-rounded Stockham twiddle tables once per device.
    c->tw_c2c = [dev newBufferWithLength:SPECTRAL_TW_C2C_TOTAL * 2u *
                                         sizeof(float)
                                 options:MTLResourceStorageModeShared];
    c->tw_half = [dev newBufferWithLength:SPECTRAL_TW_HALF_TOTAL * 2u *
                                          sizeof(float)
                                  options:MTLResourceStorageModeShared];
    c->ro_dummy = [dev newBufferWithLength:64u
                                   options:MTLResourceStorageModeShared];
    if (c->tw_c2c == nil || c->tw_half == nil || c->ro_dummy == nil) {
        free_spectral_cache(c);
        set_msg(msg, msz, "failed to allocate spectral twiddle buffers");
        pthread_mutex_unlock(&g_sp_cache_lock);
        return NULL;
    }
    memset(c->ro_dummy.contents, 0, 64u);
    float *tc = (float *)c->tw_c2c.contents;
    float *th = (float *)c->tw_half.contents;
    uint32_t c_off = 0u, h_off = 0u;
    for (uint32_t p = 2u; p <= 12u; p++) {
        uint32_t m = 1u << p;
        c->tw_c2c_off[p] = c_off;
        c->tw_half_off[p] = h_off;
        for (uint32_t k = 0u; k < m; k++) {
            double ang = -SPECTRAL_GPU_TWO_PI * (double)k / (double)m;
            tc[2u * (c_off + k) + 0u] = (float)cos(ang);
            tc[2u * (c_off + k) + 1u] = (float)sin(ang);
        }
        for (uint32_t k = 0u; k <= m / 2u; k++) {
            double ang = -SPECTRAL_GPU_PI * (double)k / (double)m;
            th[2u * (h_off + k) + 0u] = (float)cos(ang);
            th[2u * (h_off + k) + 1u] = (float)sin(ang);
        }
        c_off += m;
        h_off += m / 2u + 1u;
    }

    c->zero_u32 = make_pso(dev, lib, @"sp_zero_u32", msg, msz);
    c->check_finite = make_pso(dev, lib, @"sp_check_finite", msg, msz);
    c->transpose_c2c = make_pso(dev, lib, @"sp_transpose_c2c", msg, msz);
    c->transpose_f32_pair =
        make_pso(dev, lib, @"sp_transpose_f32_pair", msg, msz);
    c->cheb_1d_x = make_pso(dev, lib, @"sp_cheb_1d_x", msg, msz);
    c->cheb_1d_x_4096 = make_pso(dev, lib, @"sp_cheb_1d_x_4096", msg, msz);
    c->cheb_2d_y = make_pso(dev, lib, @"sp_cheb_2d_y", msg, msz);
    c->r2c_rows = make_pso(dev, lib, @"sp_r2c_rows", msg, msz);
    c->c2r_rows = make_pso(dev, lib, @"sp_c2r_rows", msg, msz);
    c->pois_col_fused = make_pso(dev, lib, @"sp_pois_col_fused", msg, msz);
    c->pois_col_contig = make_pso(dev, lib, @"sp_pois_col_contig", msg, msz);
    c->cf_r2c_cols_y = make_pso(dev, lib, @"sp_cf_r2c_cols_y", msg, msz);
    c->cf_c2r_cols_y = make_pso(dev, lib, @"sp_cf_c2r_cols_y", msg, msz);
    c->cf_cheb_tau_rows = make_pso(dev, lib, @"sp_cf_cheb_tau_rows", msg, msz);
    c->cf_dct1_rows_contig =
        make_pso(dev, lib, @"sp_cf_dct1_rows_contig", msg, msz);
    c->cf_tau_solve_contig =
        make_pso(dev, lib, @"sp_cf_tau_solve_contig", msg, msz);
    c->ns2d_col_inv4 = make_pso(dev, lib, @"sp_ns2d_col_inv4", msg, msz);
    c->ns2d_row_advect =
        make_pso(dev, lib, @"sp_ns2d_row_advect_fused", msg, msz);
    c->ns2d_col_fwd_ifrk4 =
        make_pso(dev, lib, @"sp_ns2d_col_fwd_ifrk4", msg, msz);
    c->col_c2c_general = make_pso(dev, lib, @"sp_col_c2c_general", msg, msz);
    c->nls2d_row_pass = make_pso(dev, lib, @"sp_nls2d_row_pass", msg, msz);
    c->nls2d_col_kin = make_pso(dev, lib, @"sp_nls2d_col_kin_fused", msg, msz);
    c->ks1d_persistent = make_pso(dev, lib, @"sp_ks1d_persistent", msg, msz);
    c->sum_real = make_pso(dev, lib, @"sp_summary_real", msg, msz);
    c->sum_ns2d = make_pso(dev, lib, @"sp_summary_ns2d", msg, msz);
    c->sum_nls2d = make_pso(dev, lib, @"sp_summary_nls2d", msg, msz);

    if (!c->zero_u32 || !c->check_finite || !c->transpose_c2c ||
        !c->transpose_f32_pair || !c->cheb_1d_x || !c->cheb_1d_x_4096 ||
        !c->cheb_2d_y || !c->r2c_rows || !c->c2r_rows || !c->pois_col_fused ||
        !c->pois_col_contig || !c->cf_r2c_cols_y || !c->cf_c2r_cols_y ||
        !c->cf_cheb_tau_rows || !c->cf_dct1_rows_contig ||
        !c->cf_tau_solve_contig || !c->ns2d_col_inv4 || !c->ns2d_row_advect ||
        !c->ns2d_col_fwd_ifrk4 || !c->col_c2c_general || !c->nls2d_row_pass ||
        !c->nls2d_col_kin || !c->ks1d_persistent || !c->sum_real ||
        !c->sum_ns2d || !c->sum_nls2d) {
        free_spectral_cache(c);
        pthread_mutex_unlock(&g_sp_cache_lock);
        return NULL;
    }

    if (g_sp_cache_count < 8u) g_sp_caches[g_sp_cache_count++] = c;
    pthread_mutex_unlock(&g_sp_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent-Gated Scratch Pool (ZERO addCompletedHandler!)
// ---------------------------------------------------------------------------

enum {
    SP_SC_A0 = 0,
    SP_SC_A1 = 1,
    SP_SC_A2 = 2,
    SP_SC_A3 = 3,
    SP_SC_A4 = 4,
    SP_SC_A5 = 5,
    SP_SC_DUMMY_W = 6,
    SP_SC_PRIV_CNT = 7
};

enum {
    SP_SC_SH_STATE = 0,
    SP_SC_SH_KS_W = 1,
    SP_SC_SH_CNT = 2
};

@interface BmSpectralScratch : NSObject {
@public
    id<MTLBuffer> _priv[SP_SC_PRIV_CNT];
    id<MTLBuffer> _sh[SP_SC_SH_CNT];
    uint64_t _ks_w_key;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmSpectralScratch
@end

static int ensure_priv(BmSpectralScratch *sc, id<MTLDevice> dev, int idx,
                       size_t bytes)
{
    if (bytes == 0u) bytes = 64u;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) return 1;
    sc->_priv[idx] = [dev newBufferWithLength:bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx] != nil;
}

static int ensure_sh(BmSpectralScratch *sc, id<MTLDevice> dev, int idx,
                     size_t bytes)
{
    if (bytes == 0u) bytes = 64u;
    if (sc->_sh[idx] != nil && sc->_sh[idx].length >= bytes) return 1;
    sc->_sh[idx] = [dev newBufferWithLength:bytes
                                    options:MTLResourceStorageModeShared];
    if (idx == SP_SC_SH_KS_W) sc->_ks_w_key = 0ull;
    return sc->_sh[idx] != nil;
}

@interface BmSpectralScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmSpectralScratch *> *_slots;
}
- (BmSpectralScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmSpectralScratch *)sc;
@end

@implementation BmSpectralScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:8u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmSpectralScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmSpectralScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmSpectralScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmSpectralScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmSpectralScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle & Adaptive Shape-Key-Aware Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    SP_OP_CHEB = 0,
    SP_OP_POIS = 1,
    SP_OP_NS2D = 2,
    SP_OP_NLS2D = 3,
    SP_OP_KS1D = 4,
    SP_OP_COUNT = 5
};

typedef struct spectral_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} spectral_hetero_state;

struct bm_gpu_spectral {
    bm_spectral_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    spectral_gpu_cache *cache;
    BmSpectralScratch *sync_scratch;
    BmSpectralScratchPool *encode_pool;
    float user_split_frac;
    spectral_hetero_state hetero[SP_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_spectral *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + SPECTRAL_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_spectral *eng,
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

static inline bm_status state_err_to_status(uint32_t ef)
{
    if ((ef & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((ef & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * SPECTRAL_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = SPECTRAL_HETERO_RATE_WEIGHT * cur +
                (1.0 - SPECTRAL_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > SPECTRAL_HETERO_OH_CAP_NS) ns = SPECTRAL_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_spectral *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    spectral_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < SPECTRAL_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_spectral *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    spectral_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0 && total_work > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) {
                tr->gpu_frac = SPECTRAL_HETERO_MIN_FRAC;
                return SPECTRAL_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < SPECTRAL_HETERO_MIN_FRAC) f = SPECTRAL_HETERO_MIN_FRAC;
        if (f > SPECTRAL_HETERO_MAX_FRAC) f = SPECTRAL_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= SPECTRAL_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)SPECTRAL_HETERO_OH_CAP_NS) {
            return (uint64_t)d;
        }
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_spectral *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    spectral_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static void hetero_record_cpu_fallback(bm_gpu_spectral *eng, int op,
                                       uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return;
    spectral_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static uint32_t choose_hetero_gpu_items(uint32_t total, double frac,
                                        uint64_t step, uint32_t min_cpu)
{
    if (step == 0ull) step = 1ull;
    if (frac <= 0.0 || (uint64_t)total < step + (uint64_t)min_cpu) return 0u;
    uint64_t max_gpu = ((uint64_t)total - (uint64_t)min_cpu) / step * step;
    if (max_gpu < step) return 0u;
    uint64_t raw = (uint64_t)llround((double)total * frac);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_spectral_mode resolve_sync_mode(bm_spectral_mode req, int any_priv,
                                          uint64_t work, uint64_t min_gpu_work,
                                          uint64_t min_hetero_work)
{
    if (req == BM_SPECTRAL_GPU) return BM_SPECTRAL_GPU;
    if (req == BM_SPECTRAL_CPU) return BM_SPECTRAL_CPU;
    if (req == BM_SPECTRAL_HETERO) return BM_SPECTRAL_HETERO;
    if (any_priv) return BM_SPECTRAL_GPU;
    if (work < min_gpu_work) return BM_SPECTRAL_CPU;
    if (work >= min_hetero_work) return BM_SPECTRAL_HETERO;
    return BM_SPECTRAL_GPU;
}

static void finish_encode_scratch(bm_gpu_spectral *eng, id<MTLCommandBuffer> cb,
                                  BmSpectralScratch *sc, bm_status st)
{
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        sc.doneSig = next_sig;
    }
    [eng->encode_pool recycle:sc];
}

bm_status bm_gpu_spectral_create(void *device, void *queue,
                                 bm_spectral_mode mode, bm_gpu_spectral **out,
                                 char *message, size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid bm_gpu_spectral_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "command queue device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_msg(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size,
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size,
                    "failed to create Metal shared event");
            return BM_ERR_METAL;
        }
        spectral_gpu_cache *cache =
            get_or_build_cache(dev, message, message_size);
        if (cache == NULL) return BM_ERR_METAL;
        bm_gpu_spectral *eng = (bm_gpu_spectral *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_spectral");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->cache = cache;
        eng->sync_scratch = [[BmSpectralScratch alloc] init];
        eng->encode_pool = [[BmSpectralScratchPool alloc] init];
        eng->user_split_frac = 0.0f;
        if (eng->sync_scratch == nil || eng->encode_pool == nil) {
            eng->dev = nil;
            eng->queue = nil;
            eng->event = nil;
            eng->sync_scratch = nil;
            eng->encode_pool = nil;
            free(eng);
            set_msg(message, message_size,
                    "out of memory for spectral scratch pool");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_spectral_free(bm_gpu_spectral *ctx)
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

bm_status bm_gpu_spectral_set_split(bm_gpu_spectral *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Exact Dispatched Threadgroup-Width PSO Guards & Internal Encoders
// ---------------------------------------------------------------------------

static void enc_zero_state(id<MTLComputeCommandEncoder> enc,
                           spectral_gpu_cache *c, id<MTLBuffer> st_b)
{
    uint32_t cnt = (uint32_t)(sizeof(gpu_spectral_state) / sizeof(uint32_t));
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBytes:&cnt length:sizeof cnt atIndex:1];
    [enc dispatchThreads:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(SPECTRAL_RED_TG, 1u, 1u)];
}

static size_t align16(size_t b)
{
    return (b + 15u) & ~(size_t)15u;
}

static void enc_trans_c2c(id<MTLComputeCommandEncoder> enc,
                          spectral_gpu_cache *c, id<MTLBuffer> src,
                          size_t src_off, id<MTLBuffer> dst, size_t dst_off,
                          uint32_t batch, uint32_t h, uint32_t w,
                          uint32_t src_b_start, uint32_t dst_b_start)
{
    gpu_trans_p tp = {batch, h, w, src_b_start, dst_b_start, 0u, 0u, 0u};
    [enc setComputePipelineState:c->transpose_c2c];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:&tp length:sizeof tp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((w + 15u) / 16u, (h + 15u) / 16u,
                                          batch)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
}

static void enc_trans_f32_pair(id<MTLComputeCommandEncoder> enc,
                               spectral_gpu_cache *c, id<MTLBuffer> sr,
                               id<MTLBuffer> si, id<MTLBuffer> dr,
                               id<MTLBuffer> di, uint32_t batch, uint32_t h,
                               uint32_t w)
{
    gpu_trans_p tp = {batch, h, w, 0u, 0u, 0u, 0u, 0u};
    [enc setComputePipelineState:c->transpose_f32_pair];
    [enc setBuffer:sr offset:0u atIndex:0];
    [enc setBuffer:si offset:0u atIndex:1];
    [enc setBuffer:dr offset:0u atIndex:2];
    [enc setBuffer:di offset:0u atIndex:3];
    [enc setBytes:&tp length:sizeof tp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((w + 31u) / 32u, (h + 31u) / 32u,
                                          batch)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
}

static bm_status encode_cheb_impl(
    bm_gpu_spectral *eng, id<MTLCommandBuffer> cb, BmSpectralScratch *sc,
    const bm_spectral_cheb_diff_desc *desc, id<MTLBuffer> in_b, size_t in_off,
    id<MTLBuffer> out_b, size_t out_off, id<MTLBuffer> sum_b, size_t sum_off,
    uint32_t item_start, uint32_t item_end, int need_stats)
{
    spectral_gpu_cache *c = eng->cache;
    const uint32_t mx = desc->nx - 1u;
    const uint32_t tx = fft_tg_threads_for(mx);
    bm_status st;
    if ((st = check_pso_tg(c->zero_u32, SPECTRAL_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sum_real, SPECTRAL_RED_TG)) != BM_OK) return st;
    if (desc->axis == BM_SPECTRAL_CHEB_AXIS_X ||
        desc->axis == BM_SPECTRAL_CHEB_AXIS_LAPLACIAN) {
        id<MTLComputePipelineState> pso =
            (mx == 4096u) ? c->cheb_1d_x_4096 : c->cheb_1d_x;
        if ((st = check_pso_tg(pso, tx)) != BM_OK) return st;
    }
    if (desc->axis == BM_SPECTRAL_CHEB_AXIS_Y ||
        desc->axis == BM_SPECTRAL_CHEB_AXIS_LAPLACIAN) {
        const uint32_t my = desc->ny - 1u;
        const uint32_t ty = fft_tg_threads_for(my);
        id<MTLComputePipelineState> pso =
            (my == 4096u) ? c->cheb_1d_x_4096 : c->cheb_2d_y;
        if ((st = check_pso_tg(pso, ty)) != BM_OK) return st;
    }

    const uint32_t count = item_end - item_start;
    if (!ensure_sh(sc, eng->dev, SP_SC_SH_STATE, sizeof(gpu_spectral_state)) ||
        !ensure_priv(sc, eng->dev, SP_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (mx == 4096u && (desc->axis == BM_SPECTRAL_CHEB_AXIS_X ||
                        desc->axis == BM_SPECTRAL_CHEB_AXIS_LAPLACIAN)) {
        uint32_t n_rows = (desc->axis == BM_SPECTRAL_CHEB_AXIS_X)
                              ? count
                              : (count * desc->ny);
        if (!ensure_priv(sc, eng->dev, SP_SC_A0,
                         (size_t)n_rows * 4097u * sizeof(float))) {
            return BM_ERR_MEMORY;
        }
    }
    if (desc->axis != BM_SPECTRAL_CHEB_AXIS_X && (desc->ny - 1u) == 4096u) {
        uint32_t n_cols = count * desc->nx;
        if (!ensure_priv(sc, eng->dev, SP_SC_A0,
                         (size_t)n_cols * 4097u * sizeof(float))) {
            return BM_ERR_MEMORY;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_b = sc->_sh[SP_SC_SH_STATE];
    enc_zero_state(enc, c, st_b);

    const float sx = 2.0f / desc->lx;
    const float sc_x =
        (desc->order == 0u) ? 1.0f : ((desc->order == 1u) ? sx : (sx * sx));
    const uint32_t inv_f =
        (desc->flags & BM_SPECTRAL_CHEB_INVERSE) != 0u ? 1u : 0u;

    if (desc->axis == BM_SPECTRAL_CHEB_AXIS_X ||
        desc->axis == BM_SPECTRAL_CHEB_AXIS_LAPLACIAN) {
        const uint32_t px = (uint32_t)__builtin_ctz(mx);
        const uint32_t r_start = (desc->axis == BM_SPECTRAL_CHEB_AXIS_X)
                                     ? item_start
                                     : (item_start * desc->ny);
        const uint32_t n_rows = (desc->axis == BM_SPECTRAL_CHEB_AXIS_X)
                                    ? count
                                    : (count * desc->ny);
        gpu_cheb_p cp = {n_rows,
                         desc->ny,
                         desc->nx,
                         mx,
                         desc->order,
                         inv_f,
                         0u,
                         c->tw_c2c_off[px],
                         c->tw_half_off[px],
                         r_start,
                         sc_x,
                         0.0f};
        if (mx == 4096u) {
            [enc setComputePipelineState:c->cheb_1d_x_4096];
            [enc setBuffer:in_b offset:in_off atIndex:0];
            [enc setBuffer:out_b offset:out_off atIndex:1];
            [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:2];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:3];
            [enc setBuffer:c->tw_half offset:0u atIndex:4];
            [enc setBuffer:st_b offset:0u atIndex:5];
            [enc setBytes:&cp length:sizeof cp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->cheb_1d_x];
            [enc setBuffer:in_b offset:in_off atIndex:0];
            [enc setBuffer:out_b offset:out_off atIndex:1];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
            [enc setBuffer:c->tw_half offset:0u atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:&cp length:sizeof cp atIndex:5];
            [enc setThreadgroupMemoryLength:align16((size_t)mx * 8u) atIndex:0];
            [enc setThreadgroupMemoryLength:align16((size_t)(mx + 1u) * 4u)
                                    atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];
        }
    }

    if (desc->axis == BM_SPECTRAL_CHEB_AXIS_Y ||
        desc->axis == BM_SPECTRAL_CHEB_AXIS_LAPLACIAN) {
        const uint32_t my = desc->ny - 1u;
        const uint32_t py = (uint32_t)__builtin_ctz(my);
        const uint32_t ty = fft_tg_threads_for(my);
        const float sy = 2.0f / desc->ly;
        const float sc_y =
            (desc->order == 0u) ? 1.0f : ((desc->order == 1u) ? sy : (sy * sy));
        const uint32_t add_to =
            (desc->axis == BM_SPECTRAL_CHEB_AXIS_LAPLACIAN) ? 1u : 0u;
        if (my == 4096u) {
            uint32_t n_cols = count * desc->nx;
            gpu_cheb_p cp = {n_cols,
                             desc->ny,
                             desc->nx,
                             my,
                             desc->order,
                             inv_f,
                             add_to,
                             c->tw_c2c_off[py],
                             c->tw_half_off[py],
                             item_start,
                             sc_y,
                             1.0f};
            [enc setComputePipelineState:c->cheb_1d_x_4096];
            [enc setBuffer:in_b offset:in_off atIndex:0];
            [enc setBuffer:out_b offset:out_off atIndex:1];
            [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:2];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:3];
            [enc setBuffer:c->tw_half offset:0u atIndex:4];
            [enc setBuffer:st_b offset:0u atIndex:5];
            [enc setBytes:&cp length:sizeof cp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_cols, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];
        } else {
            gpu_cheb_p cp = {count,
                             desc->ny,
                             desc->nx,
                             my,
                             desc->order,
                             inv_f,
                             add_to,
                             c->tw_c2c_off[py],
                             c->tw_half_off[py],
                             item_start,
                             sc_y,
                             0.0f};
            [enc setComputePipelineState:c->cheb_2d_y];
            [enc setBuffer:in_b offset:in_off atIndex:0];
            [enc setBuffer:out_b offset:out_off atIndex:1];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
            [enc setBuffer:c->tw_half offset:0u atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:&cp length:sizeof cp atIndex:5];
            [enc setThreadgroupMemoryLength:align16((size_t)my * 8u) atIndex:0];
            [enc setThreadgroupMemoryLength:align16((size_t)(my + 1u) * 4u)
                                    atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(desc->nx, count, 1u)
                threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];
        }
    }

    if (need_stats || sum_b != nil) {
        const size_t item_elems = (desc->axis == BM_SPECTRAL_CHEB_AXIS_X)
                                      ? (size_t)desc->nx
                                      : ((size_t)desc->ny * desc->nx);
        const size_t base_b = (size_t)item_start * item_elems * sizeof(float);
        gpu_sum_p sp = {(uint32_t)((size_t)count * item_elems),
                        count,
                        desc->ny,
                        desc->nx,
                        sum_b != nil ? 1u : 0u,
                        0u,
                        0.0f,
                        0.0f,
                        0.0f,
                        0.0f};
        [enc setComputePipelineState:c->sum_real];
        [enc setBuffer:out_b offset:out_off + base_b atIndex:0];
        [enc setBuffer:c->ro_dummy offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[SP_SC_DUMMY_W])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:3];
        [enc setBytes:&sp length:sizeof sp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SPECTRAL_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_poisson2d_impl(
    bm_gpu_spectral *eng, id<MTLCommandBuffer> cb, BmSpectralScratch *sc,
    const bm_spectral_poisson2d_desc *desc, id<MTLBuffer> rhs_b, size_t rhs_off,
    id<MTLBuffer> u_b, size_t u_off, id<MTLBuffer> sum_b, size_t sum_off,
    uint32_t b_start, uint32_t b_end, int need_stats)
{
    spectral_gpu_cache *c = eng->cache;
    const uint32_t b_cnt = b_end - b_start;
    const uint32_t ny = desc->ny, nx = desc->nx;
    bm_status st;
    if ((st = check_pso_tg(c->zero_u32, SPECTRAL_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sum_real, SPECTRAL_RED_TG)) != BM_OK) return st;

    if (!ensure_sh(sc, eng->dev, SP_SC_SH_STATE, sizeof(gpu_spectral_state)) ||
        !ensure_priv(sc, eng->dev, SP_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }

    if (desc->domain == BM_SPECTRAL_DOMAIN_PERIODIC_2D) {
        const uint32_t nxh = nx / 2u + 1u;
        const uint32_t mx = nx / 2u;
        uint32_t rx = 1u, t_rx = 32u;
        fft_pack_1d(mx, &rx, &t_rx);
        const uint32_t tx = rx * t_rx;
        const int use_trans = (ny >= 1024u);
        uint32_t ry = 1u, t_ry = 32u, ty = 32u;
        if (use_trans) {
            fft_pack_1d(ny, &ry, &t_ry);
            ty = ry * t_ry;
            if ((st = check_pso_tg(c->transpose_c2c, 256u)) != BM_OK) return st;
            if ((st = check_pso_tg(c->pois_col_contig, ty)) != BM_OK) return st;
        } else {
            fft_col_cfg(ny, &ry, &t_ry);
            ty = ry * t_ry;
            if ((st = check_pso_tg(c->pois_col_fused, ty)) != BM_OK) return st;
        }
        if ((st = check_pso_tg(c->r2c_rows, tx)) != BM_OK) return st;
        if ((st = check_pso_tg(c->c2r_rows, tx)) != BM_OK) return st;

        const size_t spec_b = (size_t)b_cnt * ny * nxh * 2u * sizeof(float);
        if (!ensure_priv(sc, eng->dev, SP_SC_A0, spec_b)) return BM_ERR_MEMORY;
        if (use_trans && !ensure_priv(sc, eng->dev, SP_SC_A1, spec_b)) {
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;

        id<MTLBuffer> st_b = sc->_sh[SP_SC_SH_STATE];
        enc_zero_state(enc, c, st_b);

        const uint32_t px = (uint32_t)__builtin_ctz(mx);
        const uint32_t py = (uint32_t)__builtin_ctz(ny);
        const float dkx = (float)(SPECTRAL_GPU_TWO_PI / (double)desc->lx);
        const float dky = (float)(SPECTRAL_GPU_TWO_PI / (double)desc->ly);
        const float inv_n = 1.0f / (float)((double)nx * (double)ny);
        const uint32_t dealias =
            (desc->flags & BM_SPECTRAL_POISSON_DEALIAS) != 0u ? 1u : 0u;
        const uint32_t row_tgs = (b_cnt * ny + rx - 1u) / rx;

        gpu_fft2d_p pr = {b_cnt, ny, nx, nxh, ny / 2u + 1u, mx,
                          c->tw_c2c_off[px], c->tw_half_off[px], rx, dealias,
                          0u, b_start, 1.0f, desc->alpha, dkx, dky, 0.0f, 0.0f,
                          0.0f, 0.0f};
        [enc setComputePipelineState:c->r2c_rows];
        [enc setBuffer:rhs_b offset:rhs_off atIndex:0];
        [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBuffer:c->tw_half offset:0u atIndex:3];
        [enc setBuffer:st_b offset:0u atIndex:4];
        [enc setBytes:&pr length:sizeof pr atIndex:5];
        [enc setThreadgroupMemoryLength:align16((size_t)rx * mx * 8u)
                                atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(row_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

        gpu_fft2d_p pc = pr;
        pc.m = ny;
        pc.tw_c2c_off = c->tw_c2c_off[py];
        pc.cols_per_tg = ry;
        if (use_trans) {
            enc_trans_c2c(enc, c, sc->_priv[SP_SC_A0], 0u, sc->_priv[SP_SC_A1],
                          0u, b_cnt, ny, nxh, 0u, 0u);
            [enc setComputePipelineState:c->pois_col_contig];
            [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:0];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
            [enc setBytes:&pc length:sizeof pc atIndex:2];
            [enc setThreadgroupMemoryLength:align16((size_t)ry * ny * 8u)
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (b_cnt * nxh + ry - 1u) / ry, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];
            enc_trans_c2c(enc, c, sc->_priv[SP_SC_A1], 0u, sc->_priv[SP_SC_A0],
                          0u, b_cnt, nxh, ny, 0u, 0u);
        } else {
            [enc setComputePipelineState:c->pois_col_fused];
            [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:0];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
            [enc setBytes:&pc length:sizeof pc atIndex:2];
            [enc setThreadgroupMemoryLength:align16((size_t)ry * ny * 8u)
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((nxh + ry - 1u) / ry, b_cnt,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];
        }

        pr.scale = inv_n;
        [enc setComputePipelineState:c->c2r_rows];
        [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:0];
        [enc setBuffer:u_b offset:u_off atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBuffer:c->tw_half offset:0u atIndex:3];
        [enc setBuffer:st_b offset:0u atIndex:4];
        [enc setBytes:&pr length:sizeof pr atIndex:5];
        [enc setThreadgroupMemoryLength:align16((size_t)rx * mx * 8u)
                                atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(row_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

        if (need_stats || sum_b != nil) {
            const size_t hw = (size_t)ny * nx;
            const size_t base_b = (size_t)b_start * hw * sizeof(float);
            gpu_sum_p sp = {(uint32_t)((size_t)b_cnt * hw),
                            b_cnt,
                            ny,
                            nx,
                            sum_b != nil ? 1u : 0u,
                            1u,
                            0.0f,
                            0.0f,
                            0.0f,
                            0.0f};
            [enc setComputePipelineState:c->sum_real];
            [enc setBuffer:u_b offset:u_off + base_b atIndex:0];
            [enc setBuffer:rhs_b offset:rhs_off + base_b atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[SP_SC_DUMMY_W])
                    offset:(sum_b != nil ? sum_off : 0u)
                   atIndex:3];
            [enc setBytes:&sp length:sizeof sp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SPECTRAL_RED_TG, 1u, 1u)];
        }
        [enc endEncoding];
        return BM_OK;
    }

    // Mixed 2D Chebyshev-Fourier Dirichlet Helmholtz/Poisson
    const uint32_t mx = nx - 1u;
    const uint32_t my_half = ny / 2u;
    const uint32_t nyh = my_half + 1u;
    const uint32_t tx = fft_tg_threads_for(mx);
    const int use_cf_fast = (ny >= 64u && mx >= 64u);

    if (use_cf_fast) {
        uint32_t ky_cols = 8u, t_col = 32u;
        fft_col_cfg(my_half, &ky_cols, &t_col);
        const uint32_t ty = ky_cols * t_col;
        if ((st = check_pso_tg(c->transpose_f32_pair, 256u)) != BM_OK) return st;
        if ((st = check_pso_tg(c->cf_r2c_cols_y, ty)) != BM_OK) return st;
        if ((st = check_pso_tg(c->cf_c2r_cols_y, ty)) != BM_OK) return st;
        if ((st = check_pso_tg(c->cf_dct1_rows_contig, tx)) != BM_OK) return st;
        if ((st = check_pso_tg(c->cf_tau_solve_contig, 256u)) != BM_OK) {
            return st;
        }

        const size_t plane_b = (size_t)b_cnt * nyh * nx * sizeof(float);
        if (!ensure_priv(sc, eng->dev, SP_SC_A0, plane_b) ||
            !ensure_priv(sc, eng->dev, SP_SC_A1, plane_b) ||
            !ensure_priv(sc, eng->dev, SP_SC_A2, plane_b) ||
            !ensure_priv(sc, eng->dev, SP_SC_A3, plane_b) ||
            !ensure_priv(sc, eng->dev, SP_SC_A4, plane_b)) {
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;

        id<MTLBuffer> st_b = sc->_sh[SP_SC_SH_STATE];
        enc_zero_state(enc, c, st_b);

        const uint32_t py = (uint32_t)__builtin_ctz(my_half);
        const uint32_t px = (uint32_t)__builtin_ctz(mx);
        const float sx = 2.0f / desc->lx;
        const float inv_sx2 = 1.0f / (sx * sx);
        const float dky = (float)(SPECTRAL_GPU_TWO_PI / (double)desc->ly);
        const uint32_t dealias =
            (desc->flags & BM_SPECTRAL_POISSON_DEALIAS) != 0u ? 1u : 0u;
        const uint32_t col_gx = (nx + ky_cols - 1u) / ky_cols;

        gpu_fft2d_p py_p = {b_cnt, ny, nx, nx / 2u + 1u, nyh, my_half,
                            c->tw_c2c_off[py], c->tw_half_off[py], ky_cols,
                            dealias, 0u, b_start, 1.0f / (float)ny, desc->alpha,
                            0.0f, dky, inv_sx2, 0.0f, 0.0f, 0.0f};
        gpu_fft2d_p px_p = py_p;
        px_p.m = mx;
        px_p.tw_c2c_off = c->tw_c2c_off[px];
        px_p.tw_half_off = c->tw_half_off[px];

        // 1. Direct R2C along y: rhs -> (A0, A1) [B, nyh, nx]
        [enc setComputePipelineState:c->cf_r2c_cols_y];
        [enc setBuffer:rhs_b offset:rhs_off atIndex:0];
        [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:2];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:3];
        [enc setBuffer:c->tw_half offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&py_p length:sizeof py_p atIndex:6];
        [enc setThreadgroupMemoryLength:align16((size_t)ky_cols * my_half * 8u)
                                atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(col_gx, b_cnt, 1u)
            threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

        // 2. Contiguous forward DCT-I along x on (A0, A1) [B, nyh, nx]
        px_p.flags = 0u;
        [enc setComputePipelineState:c->cf_dct1_rows_contig];
        [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBuffer:c->tw_half offset:0u atIndex:3];
        [enc setBytes:&px_p length:sizeof px_p atIndex:4];
        [enc setThreadgroupMemoryLength:align16((size_t)mx * 8u) atIndex:0];
        [enc setThreadgroupMemoryLength:align16((size_t)(mx + 1u) * 4u)
                                atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(nyh, 2u * b_cnt, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

        // 3. Transpose (A0, A1) [B, nyh, nx] -> (A2, A3) [B, nx, nyh]
        enc_trans_f32_pair(enc, c, sc->_priv[SP_SC_A0], sc->_priv[SP_SC_A1],
                           sc->_priv[SP_SC_A2], sc->_priv[SP_SC_A3], b_cnt, nyh,
                           nx);

        // 4. 100%-SIMD coalesced Chebyshev-Tau solve along q on (A2, A3)!
        [enc setComputePipelineState:c->cf_tau_solve_contig];
        [enc setBuffer:sc->_priv[SP_SC_A2] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SP_SC_A3] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SP_SC_A4] offset:0u atIndex:4];
        [enc setBytes:&px_p length:sizeof px_p atIndex:5];
        [enc dispatchThreads:MTLSizeMake((size_t)b_cnt * 2u * nyh, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // 5. Transpose (A2, A3) [B, nx, nyh] -> (A0, A1) [B, nyh, nx]
        enc_trans_f32_pair(enc, c, sc->_priv[SP_SC_A2], sc->_priv[SP_SC_A3],
                           sc->_priv[SP_SC_A0], sc->_priv[SP_SC_A1], b_cnt, nx,
                           nyh);

        // 6. Contiguous inverse DCT-I along x on (A0, A1) [B, nyh, nx]
        px_p.flags = 1u;
        [enc setComputePipelineState:c->cf_dct1_rows_contig];
        [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBuffer:c->tw_half offset:0u atIndex:3];
        [enc setBytes:&px_p length:sizeof px_p atIndex:4];
        [enc setThreadgroupMemoryLength:align16((size_t)mx * 8u) atIndex:0];
        [enc setThreadgroupMemoryLength:align16((size_t)(mx + 1u) * 4u)
                                atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(nyh, 2u * b_cnt, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

        // 7. Direct C2R along y: (A0, A1) -> u_b [B, ny, nx]
        [enc setComputePipelineState:c->cf_c2r_cols_y];
        [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:1];
        [enc setBuffer:u_b offset:u_off atIndex:2];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:3];
        [enc setBuffer:c->tw_half offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&py_p length:sizeof py_p atIndex:6];
        [enc setThreadgroupMemoryLength:align16((size_t)ky_cols * my_half * 8u)
                                atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(col_gx, b_cnt, 1u)
            threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

        if (need_stats || sum_b != nil) {
            const size_t hw = (size_t)ny * nx;
            const size_t base_b = (size_t)b_start * hw * sizeof(float);
            gpu_sum_p sp = {(uint32_t)((size_t)b_cnt * hw),
                            b_cnt,
                            ny,
                            nx,
                            sum_b != nil ? 1u : 0u,
                            1u,
                            0.0f,
                            0.0f,
                            0.0f,
                            0.0f};
            [enc setComputePipelineState:c->sum_real];
            [enc setBuffer:u_b offset:u_off + base_b atIndex:0];
            [enc setBuffer:rhs_b offset:rhs_off + base_b atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[SP_SC_DUMMY_W])
                    offset:(sum_b != nil ? sum_off : 0u)
                   atIndex:3];
            [enc setBytes:&sp length:sizeof sp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SPECTRAL_RED_TG, 1u, 1u)];
        }
        [enc endEncoding];
        return BM_OK;
    }

    uint32_t ky_cols = 8u, t_col = 8u;
    fft_col_cfg(my_half, &ky_cols, &t_col);
    const uint32_t ty = ky_cols * t_col;
    if ((st = check_pso_tg(c->cf_r2c_cols_y, ty)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cf_c2r_cols_y, ty)) != BM_OK) return st;
    if ((st = check_pso_tg(c->cf_cheb_tau_rows, tx)) != BM_OK) return st;

    const size_t plane_b = (size_t)b_cnt * nyh * nx * sizeof(float);
    if (!ensure_priv(sc, eng->dev, SP_SC_A0, plane_b) ||
        !ensure_priv(sc, eng->dev, SP_SC_A1, plane_b)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_b = sc->_sh[SP_SC_SH_STATE];
    enc_zero_state(enc, c, st_b);

    const uint32_t py = (uint32_t)__builtin_ctz(my_half);
    const uint32_t px = (uint32_t)__builtin_ctz(mx);
    const float sx = 2.0f / desc->lx;
    const float inv_sx2 = 1.0f / (sx * sx);
    const float dky = (float)(SPECTRAL_GPU_TWO_PI / (double)desc->ly);
    const uint32_t dealias =
        (desc->flags & BM_SPECTRAL_POISSON_DEALIAS) != 0u ? 1u : 0u;

    gpu_fft2d_p py_p = {b_cnt, ny, nx, nx / 2u + 1u, nyh, my_half,
                        c->tw_c2c_off[py], c->tw_half_off[py], ky_cols,
                        dealias, 0u, b_start, 1.0f / (float)ny, desc->alpha,
                        0.0f, dky, inv_sx2, 0.0f, 0.0f, 0.0f};
    [enc setComputePipelineState:c->cf_r2c_cols_y];
    [enc setBuffer:rhs_b offset:rhs_off atIndex:0];
    [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:2];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:3];
    [enc setBuffer:c->tw_half offset:0u atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&py_p length:sizeof py_p atIndex:6];
    [enc setThreadgroupMemoryLength:align16((size_t)ky_cols * my_half * 8u)
                            atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((nx + ky_cols - 1u) / ky_cols, b_cnt,
                                          1u)
        threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

    gpu_fft2d_p px_p = py_p;
    px_p.m = mx;
    px_p.tw_c2c_off = c->tw_c2c_off[px];
    px_p.tw_half_off = c->tw_half_off[px];
    [enc setComputePipelineState:c->cf_cheb_tau_rows];
    [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBuffer:c->tw_half offset:0u atIndex:3];
    [enc setBytes:&px_p length:sizeof px_p atIndex:4];
    [enc setThreadgroupMemoryLength:align16((size_t)mx * 8u) atIndex:0];
    [enc setThreadgroupMemoryLength:align16((size_t)(mx + 1u) * 4u) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(nyh, 2u * b_cnt, 1u)
        threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

    [enc setComputePipelineState:c->cf_c2r_cols_y];
    [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:1];
    [enc setBuffer:u_b offset:u_off atIndex:2];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:3];
    [enc setBuffer:c->tw_half offset:0u atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&py_p length:sizeof py_p atIndex:6];
    [enc setThreadgroupMemoryLength:align16((size_t)ky_cols * my_half * 8u)
                            atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((nx + ky_cols - 1u) / ky_cols, b_cnt,
                                          1u)
        threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

    if (need_stats || sum_b != nil) {
        const size_t hw = (size_t)ny * nx;
        const size_t base_b = (size_t)b_start * hw * sizeof(float);
        gpu_sum_p sp = {(uint32_t)((size_t)b_cnt * hw),
                        b_cnt,
                        ny,
                        nx,
                        sum_b != nil ? 1u : 0u,
                        1u,
                        0.0f,
                        0.0f,
                        0.0f,
                        0.0f};
        [enc setComputePipelineState:c->sum_real];
        [enc setBuffer:u_b offset:u_off + base_b atIndex:0];
        [enc setBuffer:rhs_b offset:rhs_off + base_b atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[SP_SC_DUMMY_W])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:3];
        [enc setBytes:&sp length:sizeof sp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SPECTRAL_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_ns2d_impl(
    bm_gpu_spectral *eng, id<MTLCommandBuffer> cb, BmSpectralScratch *sc,
    const bm_spectral_ns2d_desc *desc, id<MTLBuffer> wi_b, size_t wi_off,
    id<MTLBuffer> wo_b, size_t wo_off, id<MTLBuffer> ux_b, size_t ux_off,
    id<MTLBuffer> uy_b, size_t uy_off, id<MTLBuffer> sum_b, size_t sum_off,
    uint32_t b_start, uint32_t b_end, int need_stats)
{
    spectral_gpu_cache *c = eng->cache;
    const uint32_t b_cnt = b_end - b_start;
    const uint32_t ny = desc->ny, nx = desc->nx;
    const uint32_t nxh = nx / 2u + 1u;
    const uint32_t mx = nx / 2u;
    const uint32_t tx = fft_tg_threads_for(mx);
    uint32_t ky_cols = 1u, t_col = 32u;
    fft_col_cfg(ny, &ky_cols, &t_col);
    const uint32_t ty = ky_cols * t_col;

    bm_status st;
    if ((st = check_pso_tg(c->zero_u32, SPECTRAL_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->r2c_rows, tx)) != BM_OK) return st;
    if ((st = check_pso_tg(c->c2r_rows, tx)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ns2d_col_inv4, ty)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ns2d_row_advect, tx)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ns2d_col_fwd_ifrk4, ty)) != BM_OK) return st;
    if ((st = check_pso_tg(c->col_c2c_general, ty)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sum_ns2d, SPECTRAL_RED_TG)) != BM_OK) return st;

    const size_t spec_b = (size_t)b_cnt * ny * nxh * 2u * sizeof(float);
    const size_t exp_b = (size_t)(nxh + ny) * sizeof(float);
    if (!ensure_sh(sc, eng->dev, SP_SC_SH_STATE, sizeof(gpu_spectral_state)) ||
        !ensure_sh(sc, eng->dev, SP_SC_SH_KS_W, exp_b) ||
        !ensure_priv(sc, eng->dev, SP_SC_A0, spec_b) ||      // w_cur
        !ensure_priv(sc, eng->dev, SP_SC_A1, spec_b) ||      // w_stage
        !ensure_priv(sc, eng->dev, SP_SC_A2, spec_b) ||      // w_acc
        !ensure_priv(sc, eng->dev, SP_SC_A3, 4u * spec_b) || // 4-ch col inv
        !ensure_priv(sc, eng->dev, SP_SC_A4, spec_b) ||      // nl_row
        !ensure_priv(sc, eng->dev, SP_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }

    const uint64_t ekey = mix_key(
        3ull | ((uint64_t)nx << 16) | ((uint64_t)ny << 32), f32_bits(desc->dt),
        f32_bits(desc->nu),
        ((uint64_t)f32_bits(desc->lx) << 32) | (uint64_t)f32_bits(desc->ly));
    if (sc->_ks_w_key != ekey) {
        float *et = (float *)sc->_sh[SP_SC_SH_KS_W].contents;
        const double dkx_d = SPECTRAL_GPU_TWO_PI / (double)desc->lx;
        const double dky_d = SPECTRAL_GPU_TWO_PI / (double)desc->ly;
        const double half_nu_dt = -0.5 * (double)desc->nu * (double)desc->dt;
        for (uint32_t col = 0u; col < nxh; col++) {
            double kx = dkx_d * (double)col;
            et[col] = (float)exp(half_nu_dt * kx * kx);
        }
        for (uint32_t q = 0u; q < ny; q++) {
            int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
            double ky = dky_d * (double)qi;
            et[nxh + q] = (float)exp(half_nu_dt * ky * ky);
        }
        sc->_ks_w_key = ekey;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_b = sc->_sh[SP_SC_SH_STATE];
    enc_zero_state(enc, c, st_b);

    const uint32_t px = (uint32_t)__builtin_ctz(mx);
    const uint32_t py = (uint32_t)__builtin_ctz(ny);
    const float dkx = (float)(SPECTRAL_GPU_TWO_PI / (double)desc->lx);
    const float dky = (float)(SPECTRAL_GPU_TWO_PI / (double)desc->ly);
    const float inv_n = 1.0f / (float)((double)nx * (double)ny);
    const uint32_t col_gx = (nxh + ky_cols - 1u) / ky_cols;

    gpu_fft2d_p p = {b_cnt, ny, nx, nxh, ny / 2u + 1u, mx, c->tw_c2c_off[px],
                     c->tw_half_off[px], 1u, 1u, 0u, b_start, inv_n, 0.0f, dkx,
                     dky, 0.0f, desc->dt, desc->nu, 0.0f};
    gpu_fft2d_p pc = p;
    pc.m = ny;
    pc.tw_c2c_off = c->tw_c2c_off[py];
    pc.cols_per_tg = ky_cols;
    pc.flags = 0u;

    const size_t sm_row_b = align16((size_t)mx * 8u);
    const size_t sm_col_b = align16((size_t)ky_cols * ny * 8u);

    // 1. Forward 2D R2C FFT of initial vorticity -> w_cur (SP_SC_A0)
    [enc setComputePipelineState:c->r2c_rows];
    [enc setBuffer:wi_b offset:wi_off atIndex:0];
    [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBuffer:c->tw_half offset:0u atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:sm_row_b atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(b_cnt * ny, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

    [enc setComputePipelineState:c->col_c2c_general];
    [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBytes:&pc length:sizeof pc atIndex:3];
    [enc setThreadgroupMemoryLength:sm_col_b atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(col_gx, b_cnt, 1u)
        threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

    // 2. n_steps of IFRK4 inside ONE command buffer (3 dispatches/stage, ZERO exp!)
    for (uint32_t step = 0u; step < desc->n_steps; step++) {
        for (uint32_t stage = 0u; stage < 4u; stage++) {
            id<MTLBuffer> w_src =
                (stage == 0u) ? sc->_priv[SP_SC_A0] : sc->_priv[SP_SC_A1];
            pc.flags = stage;
            [enc setComputePipelineState:c->ns2d_col_inv4];
            [enc setBuffer:w_src offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SP_SC_A3] offset:0u atIndex:1];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
            [enc setBytes:&pc length:sizeof pc atIndex:3];
            [enc setThreadgroupMemoryLength:sm_col_b atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(col_gx, 4u * b_cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

            [enc setComputePipelineState:c->ns2d_row_advect];
            [enc setBuffer:sc->_priv[SP_SC_A3] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SP_SC_A4] offset:0u atIndex:1];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
            [enc setBuffer:c->tw_half offset:0u atIndex:3];
            [enc setBytes:&p length:sizeof p atIndex:4];
            [enc setThreadgroupMemoryLength:sm_row_b atIndex:0];
            [enc setThreadgroupMemoryLength:sm_row_b atIndex:1];
            [enc setThreadgroupMemoryLength:sm_row_b atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(ny, b_cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

            [enc setComputePipelineState:c->ns2d_col_fwd_ifrk4];
            [enc setBuffer:sc->_priv[SP_SC_A4] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SP_SC_A2] offset:0u atIndex:3];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:4];
            [enc setBuffer:sc->_sh[SP_SC_SH_KS_W] offset:0u atIndex:5];
            [enc setBytes:&pc length:sizeof pc atIndex:6];
            [enc setThreadgroupMemoryLength:sm_col_b atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(col_gx, b_cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];
        }
    }

    // 3. Inverse 2D C2R of final vorticity w_cur (keep w_cur intact for KE!)
    pc.flags = 1u;
    [enc setComputePipelineState:c->col_c2c_general];
    [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBytes:&pc length:sizeof pc atIndex:3];
    [enc setThreadgroupMemoryLength:sm_col_b atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(col_gx, b_cnt, 1u)
        threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

    [enc setComputePipelineState:c->c2r_rows];
    [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:0];
    [enc setBuffer:wo_b offset:wo_off atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBuffer:c->tw_half offset:0u atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:sm_row_b atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(b_cnt * ny, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

    if (ux_b != nil) {
        for (uint32_t vc = 0u; vc < 2u; vc++) {
            pc.flags = 2u + vc;
            [enc setComputePipelineState:c->col_c2c_general];
            [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:1];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
            [enc setBytes:&pc length:sizeof pc atIndex:3];
            [enc setThreadgroupMemoryLength:sm_col_b atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(col_gx, b_cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

            [enc setComputePipelineState:c->c2r_rows];
            [enc setBuffer:sc->_priv[SP_SC_A1] offset:0u atIndex:0];
            [enc setBuffer:(vc == 0u ? ux_b : uy_b)
                    offset:(vc == 0u ? ux_off : uy_off)
                   atIndex:1];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
            [enc setBuffer:c->tw_half offset:0u atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:&p length:sizeof p atIndex:5];
            [enc setThreadgroupMemoryLength:sm_row_b atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(b_cnt * ny, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];
        }
    }

    if (need_stats || sum_b != nil) {
        const size_t hw = (size_t)ny * nx;
        const size_t base_b = (size_t)b_start * hw * sizeof(float);
        gpu_sum_p sp = {(uint32_t)((size_t)b_cnt * hw),
                        b_cnt,
                        ny,
                        nx,
                        sum_b != nil ? 1u : 0u,
                        0u,
                        dkx,
                        dky,
                        0.0f,
                        0.0f};
        [enc setComputePipelineState:c->sum_ns2d];
        [enc setBuffer:wo_b offset:wo_off + base_b atIndex:0];
        [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[SP_SC_DUMMY_W])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:3];
        [enc setBytes:&sp length:sizeof sp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SPECTRAL_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_nls2d_impl(
    bm_gpu_spectral *eng, id<MTLCommandBuffer> cb, BmSpectralScratch *sc,
    const bm_spectral_nls2d_desc *desc, id<MTLBuffer> pi_b, size_t pi_off,
    id<MTLBuffer> pot_b, size_t pot_off, id<MTLBuffer> po_b, size_t po_off,
    id<MTLBuffer> sum_b, size_t sum_off, uint32_t b_start, uint32_t b_end,
    int need_stats)
{
    spectral_gpu_cache *c = eng->cache;
    const uint32_t b_cnt = b_end - b_start;
    const uint32_t ny = desc->ny, nx = desc->nx;
    const uint32_t tx = fft_tg_threads_for(nx);
    uint32_t ky_cols = 1u, t_col = 32u;
    fft_col_cfg(ny, &ky_cols, &t_col);
    const uint32_t ty = ky_cols * t_col;

    bm_status st;
    if ((st = check_pso_tg(c->zero_u32, SPECTRAL_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->nls2d_row_pass, tx)) != BM_OK) return st;
    if ((st = check_pso_tg(c->nls2d_col_kin, ty)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sum_nls2d, SPECTRAL_RED_TG)) != BM_OK) return st;

    const size_t f_b = (size_t)b_cnt * ny * nx * 2u * sizeof(float);
    const size_t ph_b = (size_t)(nx + ny) * 2u * sizeof(float);
    if (!ensure_sh(sc, eng->dev, SP_SC_SH_STATE, sizeof(gpu_spectral_state)) ||
        !ensure_sh(sc, eng->dev, SP_SC_SH_KS_W, ph_b) ||
        !ensure_priv(sc, eng->dev, SP_SC_A0, f_b) ||
        !ensure_priv(sc, eng->dev, SP_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }

    const uint64_t pkey = mix_key(
        2ull | ((uint64_t)nx << 16) | ((uint64_t)ny << 32), f32_bits(desc->dt),
        f32_bits(desc->lx), f32_bits(desc->ly));
    if (sc->_ks_w_key != pkey) {
        float *pt = (float *)sc->_sh[SP_SC_SH_KS_W].contents;
        const double dkx_d = SPECTRAL_GPU_TWO_PI / (double)desc->lx;
        const double dky_d = SPECTRAL_GPU_TWO_PI / (double)desc->ly;
        const double neg_half_dt = -0.5 * (double)desc->dt;
        for (uint32_t col = 0u; col < nx; col++) {
            int32_t ci =
                (col <= nx / 2u) ? (int32_t)col : (int32_t)col - (int32_t)nx;
            double kx = dkx_d * (double)ci;
            double ang = neg_half_dt * kx * kx;
            pt[2u * col + 0u] = (float)cos(ang);
            pt[2u * col + 1u] = (float)sin(ang);
        }
        for (uint32_t q = 0u; q < ny; q++) {
            int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
            double ky = dky_d * (double)qi;
            double ang = neg_half_dt * ky * ky;
            pt[2u * (nx + q) + 0u] = (float)cos(ang);
            pt[2u * (nx + q) + 1u] = (float)sin(ang);
        }
        sc->_ks_w_key = pkey;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_b = sc->_sh[SP_SC_SH_STATE];
    enc_zero_state(enc, c, st_b);

    const uint32_t px = (uint32_t)__builtin_ctz(nx);
    const uint32_t py = (uint32_t)__builtin_ctz(ny);
    const float dkx = (float)(SPECTRAL_GPU_TWO_PI / (double)desc->lx);
    const float dky = (float)(SPECTRAL_GPU_TWO_PI / (double)desc->ly);
    const float inv_n = 1.0f / (float)((double)nx * (double)ny);
    const size_t sm_row_b = align16((size_t)nx * 8u);
    const size_t sm_col_b = align16((size_t)ky_cols * ny * 8u);
    const uint32_t col_gx = (nx + ky_cols - 1u) / ky_cols;

    id<MTLBuffer> pot_use = (pot_b != nil) ? pot_b : c->ro_dummy;
    size_t pot_use_off = (pot_b != nil) ? pot_off : 0u;

    gpu_fft2d_p pr = {b_cnt, ny, nx, nx, ny, nx, c->tw_c2c_off[px], 0u, 1u,
                      pot_b != nil ? 1u : 0u, 0u, b_start, inv_n, 0.0f, dkx,
                      dky, 0.0f, -0.5f * desc->dt, 0.0f, desc->g};
    gpu_fft2d_p pc = pr;
    pc.m = ny;
    pc.tw_c2c_off = c->tw_c2c_off[py];
    pc.cols_per_tg = ky_cols;
    pc.dt = desc->dt;

    // Leading half-step nonlinear + forward row FFT
    [enc setComputePipelineState:c->nls2d_row_pass];
    [enc setBuffer:pi_b offset:pi_off atIndex:0];
    [enc setBuffer:po_b offset:po_off atIndex:1];
    [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:2];
    [enc setBuffer:pot_use offset:pot_use_off atIndex:3];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&pr length:sizeof pr atIndex:6];
    [enc setThreadgroupMemoryLength:sm_row_b atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(ny, b_cnt, 1u)
        threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

    for (uint32_t step = 0u; step < desc->n_steps; step++) {
        // Col fwd + ZERO-sincos separable kinetic phase + col inv (1 dispatch!)
        [enc setComputePipelineState:c->nls2d_col_kin];
        [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:0];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
        [enc setBuffer:sc->_sh[SP_SC_SH_KS_W] offset:0u atIndex:2];
        [enc setBytes:&pc length:sizeof pc atIndex:3];
        [enc setThreadgroupMemoryLength:sm_col_b atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(col_gx, b_cnt, 1u)
            threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

        // Row inv + full NL + row fwd (or final half NL -> psi_out)
        if (step + 1u < desc->n_steps) {
            pr.flags = 1u;
            pr.dt = -desc->dt;
        } else {
            pr.flags = 2u;
            pr.dt = -0.5f * desc->dt;
        }
        [enc setComputePipelineState:c->nls2d_row_pass];
        [enc setBuffer:pi_b offset:pi_off atIndex:0];
        [enc setBuffer:po_b offset:po_off atIndex:1];
        [enc setBuffer:sc->_priv[SP_SC_A0] offset:0u atIndex:2];
        [enc setBuffer:pot_use offset:pot_use_off atIndex:3];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&pr length:sizeof pr atIndex:6];
        [enc setThreadgroupMemoryLength:sm_row_b atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(ny, b_cnt, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];
    }

    if (need_stats || sum_b != nil) {
        const size_t hw = (size_t)ny * nx;
        const size_t base_b = (size_t)b_start * hw * 2u * sizeof(float);
        const float darea =
            (float)(((double)desc->lx / (double)nx) *
                    ((double)desc->ly / (double)ny));
        gpu_sum_p sp = {(uint32_t)((size_t)b_cnt * hw),
                        b_cnt,
                        ny,
                        nx,
                        sum_b != nil ? 1u : 0u,
                        0u,
                        0.0f,
                        0.0f,
                        darea,
                        0.0f};
        [enc setComputePipelineState:c->sum_nls2d];
        [enc setBuffer:po_b offset:po_off + base_b atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[SP_SC_DUMMY_W])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:2];
        [enc setBytes:&sp length:sizeof sp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SPECTRAL_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_ks1d_impl(
    bm_gpu_spectral *eng, id<MTLCommandBuffer> cb, BmSpectralScratch *sc,
    const bm_spectral_ks1d_desc *desc, id<MTLBuffer> ui_b, size_t ui_off,
    id<MTLBuffer> uo_b, size_t uo_off, id<MTLBuffer> sum_b, size_t sum_off,
    uint32_t b_start, uint32_t b_end, int need_stats)
{
    spectral_gpu_cache *c = eng->cache;
    const uint32_t b_cnt = b_end - b_start;
    const uint32_t n = desc->n;
    const uint32_t m = n / 2u;
    const uint32_t nh = m + 1u;
    const uint32_t tx = fft_tg_threads_for(m);

    bm_status st;
    if ((st = check_pso_tg(c->zero_u32, SPECTRAL_RED_TG)) != BM_OK) return st;
    if ((st = check_pso_tg(c->ks1d_persistent, tx)) != BM_OK) return st;
    if ((st = check_pso_tg(c->sum_real, SPECTRAL_RED_TG)) != BM_OK) return st;

    const size_t w_bytes = (size_t)nh * sizeof(gpu_ks_w);
    if (!ensure_sh(sc, eng->dev, SP_SC_SH_STATE, sizeof(gpu_spectral_state)) ||
        !ensure_sh(sc, eng->dev, SP_SC_SH_KS_W, w_bytes) ||
        !ensure_priv(sc, eng->dev, SP_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }

    const uint64_t wkey =
        mix_key(1ull | ((uint64_t)desc->n << 16) | ((uint64_t)desc->flags << 32),
                f32_bits(desc->dt), f32_bits(desc->lx), 0xA55Aull);
    if (sc->_ks_w_key != wkey) {
        bm_spectral_ks1d_etdrk4_weights(n, desc->dt, desc->lx, desc->flags,
                                        (float *)sc->_sh[SP_SC_SH_KS_W].contents);
        sc->_ks_w_key = wkey;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_b = sc->_sh[SP_SC_SH_STATE];
    enc_zero_state(enc, c, st_b);

    const uint32_t pm = (uint32_t)__builtin_ctz(m);
    gpu_ks_p kp = {b_start,
                   b_cnt,
                   n,
                   m,
                   desc->n_steps,
                   c->tw_c2c_off[pm],
                   c->tw_half_off[pm],
                   0u,
                   1.0f / (float)n,
                   desc->lx / (float)n,
                   0.0f,
                   0.0f};
    [enc setComputePipelineState:c->ks1d_persistent];
    [enc setBuffer:ui_b offset:ui_off atIndex:0];
    [enc setBuffer:uo_b offset:uo_off atIndex:1];
    [enc setBuffer:sc->_sh[SP_SC_SH_KS_W] offset:0u atIndex:2];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:3];
    [enc setBuffer:c->tw_half offset:0u atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&kp length:sizeof kp atIndex:6];
    [enc setThreadgroupMemoryLength:align16((size_t)m * 8u) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(b_cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

    if (need_stats || sum_b != nil) {
        const size_t base_b = (size_t)b_start * n * sizeof(float);
        gpu_sum_p sp = {(uint32_t)((size_t)b_cnt * n),
                        b_cnt,
                        1u,
                        n,
                        sum_b != nil ? 1u : 0u,
                        2u,
                        0.0f,
                        0.0f,
                        desc->lx / (float)n,
                        0.0f};
        [enc setComputePipelineState:c->sum_real];
        [enc setBuffer:uo_b offset:uo_off + base_b atIndex:0];
        [enc setBuffer:c->ro_dummy offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[SP_SC_DUMMY_W])
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:3];
        [enc setBytes:&sp length:sizeof sp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SPECTRAL_RED_TG, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-Command-Buffer _encode APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_spectral_cheb_diff_f32_encode(
    bm_gpu_spectral *ctx, void *cb_ptr, const bm_spectral_cheb_diff_desc *desc,
    void *in_buf, size_t in_off, void *out_buf, size_t out_off,
    void *summary_buf, size_t summary_off, const bm_spectral_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_spectral_cheb_diff_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t tot_b =
            (size_t)desc->batch * desc->ny * desc->nx * sizeof(float);
        const size_t sum_b = BM_SPECTRAL_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(ib, in_off, tot_b) ||
            !check_range4(ob, out_off, tot_b) ||
            (sb != nil && !check_range4(sb, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{ob, out_off, tot_b},
                             {sb, summary_off, sb != nil ? sum_b : 0u}};
        mtl_range ins[1] = {{ib, in_off, tot_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

        const uint32_t total_items =
            (desc->axis == BM_SPECTRAL_CHEB_AXIS_X) ? (desc->batch * desc->ny)
                                                    : desc->batch;
        BmSpectralScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_cheb_impl(ctx, cb, sc, desc, ib, in_off, ob, out_off, sb,
                              summary_off, 0u, total_items, sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_spectral_poisson2d_f32_encode(
    bm_gpu_spectral *ctx, void *cb_ptr, const bm_spectral_poisson2d_desc *desc,
    void *rhs_buf, size_t rhs_off, void *u_out_buf, size_t u_out_off,
    void *summary_buf, size_t summary_off, const bm_spectral_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_spectral_poisson2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)rhs_buf;
        id<MTLBuffer> ub = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t tot_b =
            (size_t)desc->batch * desc->ny * desc->nx * sizeof(float);
        const size_t sum_b = BM_SPECTRAL_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(rb, rhs_off, tot_b) ||
            !check_range4(ub, u_out_off, tot_b) ||
            (sb != nil && !check_range4(sb, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{ub, u_out_off, tot_b},
                             {sb, summary_off, sb != nil ? sum_b : 0u}};
        mtl_range ins[1] = {{rb, rhs_off, tot_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

        BmSpectralScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_poisson2d_impl(ctx, cb, sc, desc, rb, rhs_off, ub,
                                   u_out_off, sb, summary_off, 0u, desc->batch,
                                   sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_spectral_ns2d_f32_encode(
    bm_gpu_spectral *ctx, void *cb_ptr, const bm_spectral_ns2d_desc *desc,
    void *omega_in_buf, size_t omega_in_off, void *omega_out_buf,
    size_t omega_out_off, void *ux_out_buf, size_t ux_out_off, void *uy_out_buf,
    size_t uy_out_off, void *summary_buf, size_t summary_off,
    const bm_spectral_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_spectral_ns2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;
    if ((ux_out_buf == NULL) != (uy_out_buf == NULL)) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> wib = (__bridge id<MTLBuffer>)omega_in_buf;
        id<MTLBuffer> wob = (__bridge id<MTLBuffer>)omega_out_buf;
        id<MTLBuffer> uxb = (__bridge id<MTLBuffer>)ux_out_buf;
        id<MTLBuffer> uyb = (__bridge id<MTLBuffer>)uy_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t tot_b =
            (size_t)desc->batch * desc->ny * desc->nx * sizeof(float);
        const size_t sum_b = BM_SPECTRAL_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(wib, omega_in_off, tot_b) ||
            !check_range4(wob, omega_out_off, tot_b) ||
            (uxb != nil && (!check_range4(uxb, ux_out_off, tot_b) ||
                            !check_range4(uyb, uy_out_off, tot_b))) ||
            (sb != nil && !check_range4(sb, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[4] = {{wob, omega_out_off, tot_b},
                             {uxb, ux_out_off, uxb != nil ? tot_b : 0u},
                             {uyb, uy_out_off, uyb != nil ? tot_b : 0u},
                             {sb, summary_off, sb != nil ? sum_b : 0u}};
        mtl_range ins[1] = {{wib, omega_in_off, tot_b}};
        if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

        BmSpectralScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_ns2d_impl(ctx, cb, sc, desc, wib, omega_in_off, wob,
                              omega_out_off, uxb, ux_out_off, uyb, uy_out_off,
                              sb, summary_off, 0u, desc->batch, sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_spectral_nls2d_f32_encode(
    bm_gpu_spectral *ctx, void *cb_ptr, const bm_spectral_nls2d_desc *desc,
    void *psi_in_buf, size_t psi_in_off, void *potential_buf,
    size_t potential_off, void *psi_out_buf, size_t psi_out_off,
    void *summary_buf, size_t summary_off, const bm_spectral_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_spectral_nls2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> pib = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> vbb = (__bridge id<MTLBuffer>)potential_buf;
        id<MTLBuffer> pob = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t hw = (size_t)desc->ny * desc->nx;
        const size_t psi_b = (size_t)desc->batch * hw * 2u * sizeof(float);
        const size_t pot_b = hw * sizeof(float);
        const size_t sum_b = BM_SPECTRAL_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(pib, psi_in_off, psi_b) ||
            (vbb != nil && !check_range4(vbb, potential_off, pot_b)) ||
            !check_range4(pob, psi_out_off, psi_b) ||
            (sb != nil && !check_range4(sb, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{pob, psi_out_off, psi_b},
                             {sb, summary_off, sb != nil ? sum_b : 0u}};
        mtl_range ins[2] = {{pib, psi_in_off, psi_b},
                            {vbb, potential_off, vbb != nil ? pot_b : 0u}};
        if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

        BmSpectralScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_nls2d_impl(ctx, cb, sc, desc, pib, psi_in_off, vbb,
                               potential_off, pob, psi_out_off, sb, summary_off,
                               0u, desc->batch, sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_spectral_ks1d_f32_encode(
    bm_gpu_spectral *ctx, void *cb_ptr, const bm_spectral_ks1d_desc *desc,
    void *u_in_buf, size_t u_in_off, void *u_out_buf, size_t u_out_off,
    void *summary_buf, size_t summary_off, const bm_spectral_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_spectral_ks1d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> uib = (__bridge id<MTLBuffer>)u_in_buf;
        id<MTLBuffer> uob = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t tot_b = (size_t)desc->batch * desc->n * sizeof(float);
        const size_t sum_b = BM_SPECTRAL_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(uib, u_in_off, tot_b) ||
            !check_range4(uob, u_out_off, tot_b) ||
            (sb != nil && !check_range4(sb, summary_off, sum_b))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[2] = {{uob, u_out_off, tot_b},
                             {sb, summary_off, sb != nil ? sum_b : 0u}};
        mtl_range ins[1] = {{uib, u_in_off, tot_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

        BmSpectralScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_ks1d_impl(ctx, cb, sc, desc, uib, u_in_off, uob, u_out_off,
                              sb, summary_off, 0u, desc->batch, sb != nil);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous GPU & Whole-Machine BM_SPECTRAL_HETERO APIs
// ---------------------------------------------------------------------------

static inline double state_scaled_sq(const gpu_spectral_state *vst)
{
    double mx = (double)vst->s1_hi;
    double sq = (double)vst->s0_hi + (double)vst->s0_lo;
    return (mx > 1e15) ? (sq * mx * mx) : sq;
}

static inline double state_ns2d_ke(const gpu_spectral_state *vst)
{
    double wmx = (double)vst->s0_lo;
    return (double)vst->s0_hi * wmx * wmx;
}

static inline double state_ns2d_ens(const gpu_spectral_state *vst)
{
    double mx = (double)vst->s2_hi;
    double ens = (double)vst->s1_hi;
    return (mx > 1e15) ? (ens * mx * mx) : ens;
}

bm_status bm_gpu_spectral_cheb_diff_f32(bm_gpu_spectral *ctx,
                                        const bm_spectral_cheb_diff_desc *desc,
                                        void *in_buf, void *out_buf,
                                        const bm_spectral_params *params,
                                        bm_spectral_cheb_diff_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_spectral_cheb_diff_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t tot_b =
            (size_t)desc->batch * desc->ny * desc->nx * sizeof(float);
        if (!check_range4(ib, 0u, tot_b) || !check_range4(ob, 0u, tot_b)) {
            return BM_ERR_ARG;
        }
        mtl_range outs[1] = {{ob, 0u, tot_b}};
        mtl_range ins[1] = {{ib, 0u, tot_b}};
        if (check_mtl_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(ib) || is_private_buf(ob);
        if ((ctx->mode == BM_SPECTRAL_CPU || ctx->mode == BM_SPECTRAL_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint32_t total_items =
            (desc->axis == BM_SPECTRAL_CHEB_AXIS_X) ? (desc->batch * desc->ny)
                                                    : desc->batch;
        const uint64_t per_item =
            (desc->axis == BM_SPECTRAL_CHEB_AXIS_X)
                ? ((uint64_t)desc->nx *
                   (uint64_t)(__builtin_ctz(desc->nx - 1u) + 1u))
                : ((uint64_t)desc->ny * desc->nx * 10ull);
        const uint64_t work = (uint64_t)total_items * per_item;
        const bm_spectral_mode eff = resolve_sync_mode(
            ctx->mode, any_priv, work, 200000ull,
            total_items >= 64u ? 2000000ull : UINT64_MAX);
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_SPECTRAL_CPU) {
            return bm_cpu_spectral_cheb_diff_f32(
                desc, (const float *)ib.contents, (float *)ob.contents, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmSpectralScratch *sc = ctx->sync_scratch;

        if (eff == BM_SPECTRAL_HETERO) {
            const uint64_t item_bytes =
                (desc->axis == BM_SPECTRAL_CHEB_AXIS_X)
                    ? ((uint64_t)desc->nx * sizeof(float))
                    : ((uint64_t)desc->ny * desc->nx * sizeof(float));
            const uint64_t step = cacheline_step_u64(item_bytes);
            const uint64_t key = mix_key(
                (uint64_t)desc->batch | ((uint64_t)desc->ny << 32),
                (uint64_t)desc->nx | ((uint64_t)desc->order << 20) |
                    ((uint64_t)desc->axis << 24) |
                    ((uint64_t)desc->flags << 32),
                f32_bits(desc->lx), f32_bits(desc->ly));
            const double frac = hetero_choose_frac(ctx, SP_OP_CHEB, key,
                                                   (double)work, 0.72);
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, SP_OP_CHEB, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_spectral_cheb_diff_f32(
                    desc, (const float *)ib.contents, (float *)ob.contents,
                    params, info);
            }
            const uint32_t g_items =
                choose_hetero_gpu_items(total_items, frac, step, 1u);
            if (g_items > 0u && g_items < total_items) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_cheb_impl(ctx, cb, sc, desc, ib, 0u, ob, 0u, nil,
                                      0u, 0u, g_items, info != NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(ctx, SP_OP_CHEB, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                double c_sq = 0.0, c_max = 0.0;
                bm_status cst = bm_cpu_spectral_cheb_diff_range_f32(
                    desc, (const float *)ib.contents, (float *)ob.contents,
                    g_items, total_items, &c_sq, &c_max, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();

                bm_status est = BM_OK;
                double g_sq = 0.0, g_max = 0.0;
                if (gst == BM_OK) {
                    const gpu_spectral_state *vst =
                        (const gpu_spectral_state *)sc->_sh[SP_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(vst->err_flags);
                    if (info != NULL) {
                        g_sq = state_scaled_sq(vst);
                        g_max = (double)vst->s1_hi;
                    }
                }
                bm_status fst =
                    (gst != BM_OK) ? gst : ((est != BM_OK) ? est : cst);
                if (fst == BM_OK) {
                    if (info != NULL) {
                        double tot_sq = g_sq + c_sq;
                        double tot_max = (g_max > c_max) ? g_max : c_max;
                        if (!isfinite(tot_sq) || !isfinite(tot_max)) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_NONFINITE;
                        }
                        info->out_l2 = sqrt(tot_sq);
                        info->max_abs = tot_max;
                        info->gpu_ns = gpu_ns;
                    }
                    const uint64_t gns_u = (uint64_t)gpu_ns;
                    const uint64_t cns_u = t_c1 - t_c0;
                    const uint64_t lns =
                        (sig == 0ull)
                            ? measure_gpu_launch_ns(cb, t_g1 - t_c0, gns_u,
                                                    cns_u)
                            : 0ull;
                    hetero_record(ctx, SP_OP_CHEB, key,
                                  (double)g_items * (double)per_item,
                                  (double)(total_items - g_items) *
                                      (double)per_item,
                                  gns_u, cns_u, lns, sig == 0ull);
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_cheb_impl(ctx, cb, sc, desc, ib, 0u, ob, 0u, nil, 0u, 0u,
                              total_items, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_spectral_state *vst =
                (const gpu_spectral_state *)sc->_sh[SP_SC_SH_STATE].contents;
            est = state_err_to_status(vst->err_flags);
            if (est == BM_OK && info != NULL) {
                double out_l2 = sqrt(state_scaled_sq(vst));
                double max_abs = (double)vst->s1_hi;
                if (!isfinite(out_l2) || !isfinite(max_abs)) {
                    est = BM_ERR_NONFINITE;
                } else {
                    info->out_l2 = out_l2;
                    info->max_abs = max_abs;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_spectral_poisson2d_f32(bm_gpu_spectral *ctx,
                                        const bm_spectral_poisson2d_desc *desc,
                                        void *rhs_buf, void *u_out_buf,
                                        const bm_spectral_params *params,
                                        bm_spectral_poisson2d_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_spectral_poisson2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)rhs_buf;
        id<MTLBuffer> ub = (__bridge id<MTLBuffer>)u_out_buf;
        const size_t hw = (size_t)desc->ny * desc->nx;
        const size_t tot = (size_t)desc->batch * hw;
        const size_t tot_b = tot * sizeof(float);
        if (!check_range4(rb, 0u, tot_b) || !check_range4(ub, 0u, tot_b)) {
            return BM_ERR_ARG;
        }
        mtl_range outs[1] = {{ub, 0u, tot_b}};
        mtl_range ins[1] = {{rb, 0u, tot_b}};
        if (check_mtl_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(rb) || is_private_buf(ub);
        if ((ctx->mode == BM_SPECTRAL_CPU || ctx->mode == BM_SPECTRAL_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t per_b = (uint64_t)hw * 16ull;
        const uint64_t work = (uint64_t)desc->batch * per_b;
        const bm_spectral_mode eff = resolve_sync_mode(
            ctx->mode, any_priv, work, 500000ull,
            desc->batch >= 4u ? 8000000ull : UINT64_MAX);
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_SPECTRAL_CPU) {
            return bm_cpu_spectral_poisson2d_f32(
                desc, (const float *)rb.contents, (float *)ub.contents, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmSpectralScratch *sc = ctx->sync_scratch;

        if (eff == BM_SPECTRAL_HETERO) {
            const uint64_t step = cacheline_step_u64((uint64_t)hw * sizeof(float));
            const uint64_t key = mix_key(
                (uint64_t)desc->batch | ((uint64_t)desc->domain << 32),
                (uint64_t)desc->ny | ((uint64_t)desc->nx << 16) |
                    ((uint64_t)desc->flags << 32),
                f32_bits(desc->alpha),
                (uint64_t)f32_bits(desc->lx) |
                    ((uint64_t)f32_bits(desc->ly) << 32));
            const double frac = hetero_choose_frac(ctx, SP_OP_POIS, key,
                                                   (double)work, 0.80);
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, SP_OP_POIS, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_spectral_poisson2d_f32(
                    desc, (const float *)rb.contents, (float *)ub.contents,
                    params, info);
            }
            const uint32_t g_b =
                choose_hetero_gpu_items(desc->batch, frac, step, 1u);
            if (g_b > 0u && g_b < desc->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_poisson2d_impl(ctx, cb, sc, desc, rb, 0u, ub, 0u,
                                           nil, 0u, 0u, g_b, info != NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(ctx, SP_OP_POIS, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                double c_sq = 0.0, c_max = 0.0, c_rsum = 0.0;
                bm_status cst = bm_cpu_spectral_poisson2d_range_f32(
                    desc, (const float *)rb.contents, (float *)ub.contents, g_b,
                    desc->batch, &c_sq, &c_max, &c_rsum, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();

                bm_status est = BM_OK;
                double g_sq = 0.0, g_max = 0.0, g_rsum = 0.0;
                if (gst == BM_OK) {
                    const gpu_spectral_state *vst =
                        (const gpu_spectral_state *)sc->_sh[SP_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(vst->err_flags);
                    if (info != NULL) {
                        g_sq = state_scaled_sq(vst);
                        g_max = (double)vst->s1_hi;
                        g_rsum = (double)vst->s2_hi + (double)vst->s2_lo;
                    }
                }
                bm_status fst =
                    (gst != BM_OK) ? gst : ((est != BM_OK) ? est : cst);
                if (fst == BM_OK) {
                    if (info != NULL) {
                        double tot_sq = g_sq + c_sq;
                        double tot_max = (g_max > c_max) ? g_max : c_max;
                        double tot_rsum = g_rsum + c_rsum;
                        if (!isfinite(tot_sq) || !isfinite(tot_max) ||
                            !isfinite(tot_rsum)) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_NONFINITE;
                        }
                        info->out_l2 = sqrt(tot_sq);
                        info->max_abs = tot_max;
                        info->rhs_mean = tot_rsum / (double)tot;
                        info->gpu_ns = gpu_ns;
                    }
                    const uint64_t gns_u = (uint64_t)gpu_ns;
                    const uint64_t cns_u = t_c1 - t_c0;
                    const uint64_t lns =
                        (sig == 0ull)
                            ? measure_gpu_launch_ns(cb, t_g1 - t_c0, gns_u,
                                                    cns_u)
                            : 0ull;
                    hetero_record(ctx, SP_OP_POIS, key,
                                  (double)g_b * (double)per_b,
                                  (double)(desc->batch - g_b) * (double)per_b,
                                  gns_u, cns_u, lns, sig == 0ull);
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_poisson2d_impl(ctx, cb, sc, desc, rb, 0u, ub, 0u, nil, 0u,
                                   0u, desc->batch, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_spectral_state *vst =
                (const gpu_spectral_state *)sc->_sh[SP_SC_SH_STATE].contents;
            est = state_err_to_status(vst->err_flags);
            if (est == BM_OK && info != NULL) {
                double out_l2 = sqrt(state_scaled_sq(vst));
                double max_abs = (double)vst->s1_hi;
                double rhs_mean =
                    ((double)vst->s2_hi + (double)vst->s2_lo) / (double)tot;
                if (!isfinite(out_l2) || !isfinite(max_abs) ||
                    !isfinite(rhs_mean)) {
                    est = BM_ERR_NONFINITE;
                } else {
                    info->out_l2 = out_l2;
                    info->max_abs = max_abs;
                    info->rhs_mean = rhs_mean;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_spectral_ns2d_f32(bm_gpu_spectral *ctx,
                                   const bm_spectral_ns2d_desc *desc,
                                   void *omega_in_buf, void *omega_out_buf,
                                   void *ux_out_buf, void *uy_out_buf,
                                   const bm_spectral_params *params,
                                   bm_spectral_ns2d_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_spectral_ns2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;
    if ((ux_out_buf == NULL) != (uy_out_buf == NULL)) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLBuffer> wib = (__bridge id<MTLBuffer>)omega_in_buf;
        id<MTLBuffer> wob = (__bridge id<MTLBuffer>)omega_out_buf;
        id<MTLBuffer> uxb = (__bridge id<MTLBuffer>)ux_out_buf;
        id<MTLBuffer> uyb = (__bridge id<MTLBuffer>)uy_out_buf;
        const size_t hw = (size_t)desc->ny * desc->nx;
        const size_t tot_b = (size_t)desc->batch * hw * sizeof(float);
        if (!check_range4(wib, 0u, tot_b) || !check_range4(wob, 0u, tot_b) ||
            (uxb != nil && (!check_range4(uxb, 0u, tot_b) ||
                            !check_range4(uyb, 0u, tot_b)))) {
            return BM_ERR_ARG;
        }
        mtl_range outs[3] = {{wob, 0u, tot_b},
                             {uxb, 0u, uxb != nil ? tot_b : 0u},
                             {uyb, 0u, uyb != nil ? tot_b : 0u}};
        mtl_range ins[1] = {{wib, 0u, tot_b}};
        if (check_mtl_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(wib) || is_private_buf(wob) ||
                             is_private_buf(uxb) || is_private_buf(uyb);
        if ((ctx->mode == BM_SPECTRAL_CPU || ctx->mode == BM_SPECTRAL_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        // n_steps stays in the work term here: the 2D verdicts flip with machine
        // load faster than they flip with steps, so a static cut on the parallel
        // axes is a coin flip.  Measured on hw 4096 batch 1: CPU 0.135 / 0.147 ms
        // against GPU 0.722 / 4.988 ms at load 4 and load 20, and hw 16384 batch
        // 1: CPU 1.62 against GPU 2.89 vs 1.50 against 37.0 - the same row wins
        // on either engine depending on the take.  ks1d is the row that is
        // load-invariant; the 2D solvers keep the shared cut.
        const uint64_t per_b = (uint64_t)hw * desc->n_steps * 64ull;
        const uint64_t work = (uint64_t)desc->batch * per_b;
        const bm_spectral_mode eff = resolve_sync_mode(
            ctx->mode, any_priv, work, 2000000ull,
            desc->batch >= 2u ? 16000000ull : UINT64_MAX);
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_SPECTRAL_CPU) {
            return bm_cpu_spectral_ns2d_f32(
                desc, (const float *)wib.contents, (float *)wob.contents,
                uxb != nil ? (float *)uxb.contents : NULL,
                uyb != nil ? (float *)uyb.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmSpectralScratch *sc = ctx->sync_scratch;

        if (eff == BM_SPECTRAL_HETERO) {
            const uint64_t step = cacheline_step_u64((uint64_t)hw * sizeof(float));
            const uint64_t key = mix_key(
                (uint64_t)desc->batch | ((uint64_t)desc->n_steps << 32),
                (uint64_t)desc->ny | ((uint64_t)desc->nx << 16) |
                    ((uint64_t)(uxb != nil) << 32),
                (uint64_t)f32_bits(desc->dt) |
                    ((uint64_t)f32_bits(desc->nu) << 32),
                (uint64_t)f32_bits(desc->lx) |
                    ((uint64_t)f32_bits(desc->ly) << 32));
            const double frac = hetero_choose_frac(ctx, SP_OP_NS2D, key,
                                                   (double)work, 0.80);
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, SP_OP_NS2D, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_spectral_ns2d_f32(
                    desc, (const float *)wib.contents, (float *)wob.contents,
                    uxb != nil ? (float *)uxb.contents : NULL,
                    uyb != nil ? (float *)uyb.contents : NULL, params, info);
            }
            const uint32_t g_b =
                choose_hetero_gpu_items(desc->batch, frac, step, 1u);
            if (g_b > 0u && g_b < desc->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_ns2d_impl(ctx, cb, sc, desc, wib, 0u, wob, 0u, uxb,
                                      0u, uyb, 0u, nil, 0u, 0u, g_b,
                                      info != NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(ctx, SP_OP_NS2D, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                double c_ke = 0.0, c_ens = 0.0, c_max = 0.0;
                bm_status cst = bm_cpu_spectral_ns2d_range_f32(
                    desc, (const float *)wib.contents, (float *)wob.contents,
                    uxb != nil ? (float *)uxb.contents : NULL,
                    uyb != nil ? (float *)uyb.contents : NULL, g_b, desc->batch,
                    &c_ke, &c_ens, &c_max, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();

                bm_status est = BM_OK;
                double g_ke = 0.0, g_ens = 0.0, g_max = 0.0;
                if (gst == BM_OK) {
                    const gpu_spectral_state *vst =
                        (const gpu_spectral_state *)sc->_sh[SP_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(vst->err_flags);
                    if (info != NULL) {
                        g_ke = state_ns2d_ke(vst);
                        g_ens = state_ns2d_ens(vst);
                        g_max = (double)vst->s2_hi;
                    }
                }
                bm_status fst =
                    (gst != BM_OK) ? gst : ((est != BM_OK) ? est : cst);
                if (fst == BM_OK) {
                    if (info != NULL) {
                        double tot_ke = g_ke + c_ke;
                        double tot_ens = g_ens + c_ens;
                        double tot_max = (g_max > c_max) ? g_max : c_max;
                        if (!isfinite(tot_ke) || !isfinite(tot_ens) ||
                            !isfinite(tot_max)) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_NONFINITE;
                        }
                        info->kinetic_energy = tot_ke / (double)desc->batch;
                        info->enstrophy = tot_ens / (double)desc->batch;
                        info->max_abs_omega = tot_max;
                        info->gpu_ns = gpu_ns;
                    }
                    const uint64_t gns_u = (uint64_t)gpu_ns;
                    const uint64_t cns_u = t_c1 - t_c0;
                    const uint64_t lns =
                        (sig == 0ull)
                            ? measure_gpu_launch_ns(cb, t_g1 - t_c0, gns_u,
                                                    cns_u)
                            : 0ull;
                    hetero_record(ctx, SP_OP_NS2D, key,
                                  (double)g_b * (double)per_b,
                                  (double)(desc->batch - g_b) * (double)per_b,
                                  gns_u, cns_u, lns, sig == 0ull);
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_ns2d_impl(ctx, cb, sc, desc, wib, 0u, wob, 0u, uxb, 0u, uyb,
                              0u, nil, 0u, 0u, desc->batch, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_spectral_state *vst =
                (const gpu_spectral_state *)sc->_sh[SP_SC_SH_STATE].contents;
            est = state_err_to_status(vst->err_flags);
            if (est == BM_OK && info != NULL) {
                double ke = state_ns2d_ke(vst) / (double)desc->batch;
                double ens = state_ns2d_ens(vst) / (double)desc->batch;
                double mx = (double)vst->s2_hi;
                if (!isfinite(ke) || !isfinite(ens) || !isfinite(mx)) {
                    est = BM_ERR_NONFINITE;
                } else {
                    info->kinetic_energy = ke;
                    info->enstrophy = ens;
                    info->max_abs_omega = mx;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_spectral_nls2d_f32(bm_gpu_spectral *ctx,
                                    const bm_spectral_nls2d_desc *desc,
                                    void *psi_in_buf, void *potential_buf,
                                    void *psi_out_buf,
                                    const bm_spectral_params *params,
                                    bm_spectral_nls2d_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_spectral_nls2d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> pib = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> vbb = (__bridge id<MTLBuffer>)potential_buf;
        id<MTLBuffer> pob = (__bridge id<MTLBuffer>)psi_out_buf;
        const size_t hw = (size_t)desc->ny * desc->nx;
        const size_t psi_b = (size_t)desc->batch * hw * 2u * sizeof(float);
        const size_t pot_b = hw * sizeof(float);
        if (!check_range4(pib, 0u, psi_b) ||
            (vbb != nil && !check_range4(vbb, 0u, pot_b)) ||
            !check_range4(pob, 0u, psi_b)) {
            return BM_ERR_ARG;
        }
        mtl_range outs[1] = {{pob, 0u, psi_b}};
        mtl_range ins[2] = {{pib, 0u, psi_b},
                            {vbb, 0u, vbb != nil ? pot_b : 0u}};
        if (check_mtl_overlaps(outs, 1u, ins, 2u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(pib) || is_private_buf(vbb) ||
                             is_private_buf(pob);
        if ((ctx->mode == BM_SPECTRAL_CPU || ctx->mode == BM_SPECTRAL_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        // As in ns2d: the shared cut, unchanged.  nls2d 8x64x64 is the row that
        // pointed at a defect and it is the row that shows why the 2D solvers
        // keep this cut: over seven interleaved before/after pairs it runs 0.76x
        // (min 0.51, max 1.15) with the route unchanged on both builds, i.e. the
        // 8.1x and the 1.17x readings were the machine, not the gate.
        const uint64_t per_b = (uint64_t)hw * desc->n_steps * 32ull;
        const uint64_t work = (uint64_t)desc->batch * per_b;
        const bm_spectral_mode eff = resolve_sync_mode(
            ctx->mode, any_priv, work, 1000000ull,
            desc->batch >= 2u ? 16000000ull : UINT64_MAX);
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_SPECTRAL_CPU) {
            return bm_cpu_spectral_nls2d_f32(
                desc, (const float *)pib.contents,
                vbb != nil ? (const float *)vbb.contents : NULL,
                (float *)pob.contents, params, info);
        }

        const double darea = ((double)desc->lx / (double)desc->nx) *
                             ((double)desc->ly / (double)desc->ny);
        pthread_mutex_lock(&ctx->lock);
        BmSpectralScratch *sc = ctx->sync_scratch;

        if (eff == BM_SPECTRAL_HETERO) {
            const uint64_t step =
                cacheline_step_u64((uint64_t)hw * 2u * sizeof(float));
            const uint64_t key = mix_key(
                (uint64_t)desc->batch | ((uint64_t)desc->n_steps << 32),
                (uint64_t)desc->ny | ((uint64_t)desc->nx << 16) |
                    ((uint64_t)(vbb != nil) << 32),
                (uint64_t)f32_bits(desc->dt) |
                    ((uint64_t)f32_bits(desc->g) << 32),
                (uint64_t)f32_bits(desc->lx) |
                    ((uint64_t)f32_bits(desc->ly) << 32));
            const double frac = hetero_choose_frac(ctx, SP_OP_NLS2D, key,
                                                   (double)work, 0.80);
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, SP_OP_NLS2D, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_spectral_nls2d_f32(
                    desc, (const float *)pib.contents,
                    vbb != nil ? (const float *)vbb.contents : NULL,
                    (float *)pob.contents, params, info);
            }
            const uint32_t g_b =
                choose_hetero_gpu_items(desc->batch, frac, step, 1u);
            if (g_b > 0u && g_b < desc->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_nls2d_impl(ctx, cb, sc, desc, pib, 0u, vbb, 0u, pob,
                                       0u, nil, 0u, 0u, g_b, info != NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(ctx, SP_OP_NLS2D, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                double c_mass = 0.0, c_max = 0.0;
                bm_status cst = bm_cpu_spectral_nls2d_range_f32(
                    desc, (const float *)pib.contents,
                    vbb != nil ? (const float *)vbb.contents : NULL,
                    (float *)pob.contents, g_b, desc->batch, &c_mass, &c_max,
                    threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();

                bm_status est = BM_OK;
                double g_mass = 0.0, g_max = 0.0;
                if (gst == BM_OK) {
                    const gpu_spectral_state *vst =
                        (const gpu_spectral_state *)sc->_sh[SP_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(vst->err_flags);
                    if (info != NULL) {
                        g_mass = state_scaled_sq(vst) * darea;
                        g_max = (double)vst->s1_hi;
                    }
                }
                bm_status fst =
                    (gst != BM_OK) ? gst : ((est != BM_OK) ? est : cst);
                if (fst == BM_OK) {
                    if (info != NULL) {
                        double tot_mass = g_mass + c_mass;
                        double tot_max = (g_max > c_max) ? g_max : c_max;
                        if (!isfinite(tot_mass) || !isfinite(tot_max)) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_NONFINITE;
                        }
                        info->mass_l2 = tot_mass / (double)desc->batch;
                        info->max_abs = tot_max;
                        info->gpu_ns = gpu_ns;
                    }
                    const uint64_t gns_u = (uint64_t)gpu_ns;
                    const uint64_t cns_u = t_c1 - t_c0;
                    const uint64_t lns =
                        (sig == 0ull)
                            ? measure_gpu_launch_ns(cb, t_g1 - t_c0, gns_u,
                                                    cns_u)
                            : 0ull;
                    hetero_record(ctx, SP_OP_NLS2D, key,
                                  (double)g_b * (double)per_b,
                                  (double)(desc->batch - g_b) * (double)per_b,
                                  gns_u, cns_u, lns, sig == 0ull);
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_nls2d_impl(ctx, cb, sc, desc, pib, 0u, vbb, 0u, pob, 0u,
                               nil, 0u, 0u, desc->batch, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_spectral_state *vst =
                (const gpu_spectral_state *)sc->_sh[SP_SC_SH_STATE].contents;
            est = state_err_to_status(vst->err_flags);
            if (est == BM_OK && info != NULL) {
                double mass_l2 =
                    (state_scaled_sq(vst) * darea) / (double)desc->batch;
                double max_abs = (double)vst->s1_hi;
                if (!isfinite(mass_l2) || !isfinite(max_abs)) {
                    est = BM_ERR_NONFINITE;
                } else {
                    info->mass_l2 = mass_l2;
                    info->max_abs = max_abs;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}

bm_status bm_gpu_spectral_ks1d_f32(bm_gpu_spectral *ctx,
                                   const bm_spectral_ks1d_desc *desc,
                                   void *u_in_buf, void *u_out_buf,
                                   const bm_spectral_params *params,
                                   bm_spectral_ks1d_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_spectral_ks1d_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_spectral_params_check(params, 0u);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> uib = (__bridge id<MTLBuffer>)u_in_buf;
        id<MTLBuffer> uob = (__bridge id<MTLBuffer>)u_out_buf;
        const size_t tot_b = (size_t)desc->batch * desc->n * sizeof(float);
        if (!check_range4(uib, 0u, tot_b) || !check_range4(uob, 0u, tot_b)) {
            return BM_ERR_ARG;
        }
        mtl_range outs[1] = {{uob, 0u, tot_b}};
        mtl_range ins[1] = {{uib, 0u, tot_b}};
        if (check_mtl_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(uib) || is_private_buf(uob);
        if ((ctx->mode == BM_SPECTRAL_CPU || ctx->mode == BM_SPECTRAL_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        // The step loop runs inside the persistent kernel, one threadgroup per
        // batch item, and inside the CPU loop as well: n_steps multiplies both
        // engines and can never move the crossing.  What decides is the number
        // of points in flight, batch * n, with a floor on n because a narrow
        // grid leaves every engine idle.  Measured over batch*n on n 256..4096:
        // the CPU holds every row up to 16384 points in flight (batch 8 n=2048
        // 3.17 ms against GPU 7.27; n=4096 at batch 4 and below 6.1-10.5 against
        // 7.9-8.1), and the GPU or the split wins from 24576 up (batch 8-12
        // n=4096 GPU 7.88-8.13 against CPU 10.46-22.84, batch 16-32 n=2048 split
        // 6.26-6.63 against GPU 6.37-7.33).  Which of the two: the split needs
        // items to hand out, so below batch 16 it is the GPU alone that wins
        // (batch 12 n=4096: split 7.99-11.85 across takes, GPU 7.96-8.00), and
        // from 16 up the split matches or beats the GPU.  per_b/work stay as the
        // split's work measure.
        const uint64_t per_b = (uint64_t)desc->n * desc->n_steps * 8ull;
        const uint64_t work = (uint64_t)desc->batch * per_b;
        bm_spectral_mode eff = ctx->mode;
        if (eff == BM_SPECTRAL_AUTO) {
            if (any_priv) {
                eff = BM_SPECTRAL_GPU;
            } else if (desc->n >= 2048u &&
                       (uint64_t)desc->batch * (uint64_t)desc->n >= 24576ull) {
                eff = desc->batch >= 16u ? BM_SPECTRAL_HETERO : BM_SPECTRAL_GPU;
            } else {
                eff = BM_SPECTRAL_CPU;
            }
        }
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_SPECTRAL_CPU) {
            return bm_cpu_spectral_ks1d_f32(
                desc, (const float *)uib.contents, (float *)uob.contents,
                params, info);
        }

        const double dx = (double)desc->lx / (double)desc->n;
        pthread_mutex_lock(&ctx->lock);
        BmSpectralScratch *sc = ctx->sync_scratch;

        if (eff == BM_SPECTRAL_HETERO) {
            const uint64_t step =
                cacheline_step_u64((uint64_t)desc->n * sizeof(float));
            const uint64_t key = mix_key(
                (uint64_t)desc->batch | ((uint64_t)desc->n_steps << 32),
                (uint64_t)desc->n | ((uint64_t)desc->flags << 32),
                f32_bits(desc->dt), f32_bits(desc->lx));
            const double frac = hetero_choose_frac(ctx, SP_OP_KS1D, key,
                                                   (double)work, 0.78);
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, SP_OP_KS1D, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_spectral_ks1d_f32(
                    desc, (const float *)uib.contents, (float *)uob.contents,
                    params, info);
            }
            const uint32_t g_b =
                choose_hetero_gpu_items(desc->batch, frac, step, 1u);
            if (g_b > 0u && g_b < desc->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_ks1d_impl(ctx, cb, sc, desc, uib, 0u, uob, 0u, nil,
                                      0u, 0u, g_b, info != NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(ctx, SP_OP_KS1D, key);
                const uint64_t sig =
                    (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                [cb commit];

                const uint64_t t_c0 = bm_cpu_now_ns();
                double c_mass = 0.0, c_sq = 0.0, c_max = 0.0;
                bm_status cst = bm_cpu_spectral_ks1d_range_f32(
                    desc, (const float *)uib.contents, (float *)uob.contents,
                    g_b, desc->batch, &c_mass, &c_sq, &c_max, threads);
                const uint64_t t_c1 = bm_cpu_now_ns();

                bm_status gst = BM_OK;
                double gpu_ns = 0.0;
                if (sig == 0ull) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_g1 = bm_cpu_now_ns();

                bm_status est = BM_OK;
                double g_mass = 0.0, g_sq = 0.0, g_max = 0.0;
                if (gst == BM_OK) {
                    const gpu_spectral_state *vst =
                        (const gpu_spectral_state *)sc->_sh[SP_SC_SH_STATE]
                            .contents;
                    est = state_err_to_status(vst->err_flags);
                    if (info != NULL) {
                        g_sq = state_scaled_sq(vst);
                        g_max = (double)vst->s1_hi;
                        g_mass = ((double)vst->s2_hi + (double)vst->s2_lo) * dx;
                    }
                }
                bm_status fst =
                    (gst != BM_OK) ? gst : ((est != BM_OK) ? est : cst);
                if (fst == BM_OK) {
                    if (info != NULL) {
                        double tot_mass = g_mass + c_mass;
                        double tot_sq = g_sq + c_sq;
                        double tot_max = (g_max > c_max) ? g_max : c_max;
                        if (!isfinite(tot_mass) || !isfinite(tot_sq) ||
                            !isfinite(tot_max)) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_NONFINITE;
                        }
                        info->mean_mass = tot_mass / (double)desc->batch;
                        info->out_l2 = sqrt(tot_sq);
                        info->max_abs = tot_max;
                        info->gpu_ns = gpu_ns;
                    }
                    const uint64_t gns_u = (uint64_t)gpu_ns;
                    const uint64_t cns_u = t_c1 - t_c0;
                    const uint64_t lns =
                        (sig == 0ull)
                            ? measure_gpu_launch_ns(cb, t_g1 - t_c0, gns_u,
                                                    cns_u)
                            : 0ull;
                    hetero_record(ctx, SP_OP_KS1D, key,
                                  (double)g_b * (double)per_b,
                                  (double)(desc->batch - g_b) * (double)per_b,
                                  gns_u, cns_u, lns, sig == 0ull);
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_ks1d_impl(ctx, cb, sc, desc, uib, 0u, uob, 0u, nil, 0u, 0u,
                              desc->batch, info != NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        bm_status gst = commit_and_wait_locked(ctx, cb, 0,
                                               info != NULL ? &gpu_ns : NULL);
        bm_status est = BM_OK;
        if (gst == BM_OK) {
            const gpu_spectral_state *vst =
                (const gpu_spectral_state *)sc->_sh[SP_SC_SH_STATE].contents;
            est = state_err_to_status(vst->err_flags);
            if (est == BM_OK && info != NULL) {
                double mean_mass =
                    (((double)vst->s2_hi + (double)vst->s2_lo) * dx) /
                    (double)desc->batch;
                double out_l2 = sqrt(state_scaled_sq(vst));
                double max_abs = (double)vst->s1_hi;
                if (!isfinite(mean_mass) || !isfinite(out_l2) ||
                    !isfinite(max_abs)) {
                    est = BM_ERR_NONFINITE;
                } else {
                    info->mean_mass = mean_mass;
                    info->out_l2 = out_l2;
                    info->max_abs = max_abs;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return (gst != BM_OK) ? gst : est;
    }
}
