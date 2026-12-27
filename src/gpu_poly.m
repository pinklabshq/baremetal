// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/poly.h>
#include <baremetal/timing.h>

#define POLY_HIDDEN __attribute__((visibility("hidden")))

// Internal CPU accessors and batch-range workers exported by src/cpu_poly.c
POLY_HIDDEN uint32_t bm_poly_resolve_threads(const bm_poly_params *params);
POLY_HIDDEN uint64_t bm_poly_ctx_id(const bm_poly_context *c);
POLY_HIDDEN uint64_t bm_poly_ctx_mu(const bm_poly_context *c);
POLY_HIDDEN uint32_t bm_poly_ctx_sm1(const bm_poly_context *c);
POLY_HIDDEN uint32_t bm_poly_ctx_shhi(const bm_poly_context *c);
POLY_HIDDEN uint64_t bm_poly_ctx_pinv(const bm_poly_context *c);
POLY_HIDDEN uint64_t bm_poly_ctx_rmodp(const bm_poly_context *c);
POLY_HIDDEN uint64_t bm_poly_ctx_r2modp(const bm_poly_context *c);
POLY_HIDDEN uint32_t bm_poly_ctx_max_lg(const bm_poly_context *c);
POLY_HIDDEN uint32_t bm_poly_ctx_tw_cap(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_ninv(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_ninv_sh(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_ninv_r(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_ninv_r_sh(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_tw_fwd(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_tw_fwd_sh(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_tw_inv(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_tw_inv_sh(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_pow_lo(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_pow_hi(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_ipow_lo(const bm_poly_context *c);
POLY_HIDDEN const uint64_t *bm_poly_ctx_ipow_hi(const bm_poly_context *c);

POLY_HIDDEN bm_status bm_poly_cpu_mul_range(
    const bm_poly_context *c, const uint64_t *a, uint32_t len_a,
    const uint64_t *b, uint32_t len_b, uint64_t *out, uint32_t b0, uint32_t b1,
    uint32_t threads);
POLY_HIDDEN bm_status bm_poly_cpu_inv_range(const bm_poly_context *c,
                                            const uint64_t *a, uint32_t len_a,
                                            uint32_t n_out, uint64_t *out,
                                            uint32_t b0, uint32_t b1,
                                            uint32_t threads);
POLY_HIDDEN bm_status bm_poly_cpu_divrem_range(
    const bm_poly_context *c, const uint64_t *a, uint32_t len_a,
    const uint64_t *b, uint32_t len_b, uint64_t *q_out, uint64_t *r_out,
    uint32_t b0, uint32_t b1, uint32_t threads);
POLY_HIDDEN bm_status bm_poly_cpu_eval_range(
    const bm_poly_context *c, const uint64_t *poly, uint32_t len_poly,
    const uint64_t *pts, uint32_t n_pts, uint64_t *out, uint32_t b0,
    uint32_t b1, uint32_t threads);
POLY_HIDDEN bm_status bm_poly_cpu_interp_range(const bm_poly_context *c,
                                               const uint64_t *xs,
                                               const uint64_t *ys, uint32_t n,
                                               uint64_t *out, uint32_t b0,
                                               uint32_t b1, uint32_t threads);
POLY_HIDDEN bm_status bm_poly_cpu_gcd_range(
    const bm_poly_context *c, const uint64_t *a, uint32_t len_a,
    const uint64_t *b, uint32_t len_b, uint64_t *g_out, uint64_t *u_out,
    uint64_t *v_out, uint32_t b0, uint32_t b1, uint32_t threads);
POLY_HIDDEN bm_status bm_poly_cpu_roots_range(const float *coeffs, uint32_t deg,
                                              float *roots_out, uint32_t b0,
                                              uint32_t b1, uint32_t flags,
                                              uint32_t max_iters, float tol,
                                              uint32_t threads,
                                              uint32_t *steps_out,
                                              double *max_err_out);

#define POLY_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define POLY_POOL_KEEP 8u
#define POLY_SUM_BYTES ((size_t)BM_POLY_SUMMARY_WORDS * sizeof(uint32_t))
#define POLY_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define POLY_POW_TAB 2048u

#define POLY_HETERO_CAL_CALLS 8u
#define POLY_HETERO_WINDOW 64u
#define POLY_HETERO_MIN_FRAC 0.05
#define POLY_HETERO_MAX_FRAC 0.97
#define POLY_HETERO_HYSTERESIS 0.02
#define POLY_HETERO_RATE_ALPHA 0.5
#define POLY_HETERO_SNAP_RATIO 1.25
#define POLY_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_poly_mode m)
{
    return m >= BM_POLY_AUTO && m <= BM_POLY_HETERO;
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

// Host/device prime metadata struct (shared binary layout)
typedef struct PolyPrimeMeta {
    uint64_t p;
    uint64_t mu;
    uint64_t p_inv;
    uint64_t r_mod_p;
    uint64_t r2_mod_p;
    uint32_t s_m1;
    uint32_t sh_hi;
    uint32_t max_lg;
    uint32_t tw_cap;
    uint64_t n_inv[24];
    uint64_t n_inv_sh[24];
    uint64_t n_inv_r[24];
    uint64_t n_inv_r_sh[24];
} PolyPrimeMeta;

_Static_assert(sizeof(PolyPrimeMeta) == 824u, "PolyPrimeMeta layout mismatch");

// ---------------------------------------------------------------------------
// Metal Shader Source — Part 1: 64-Bit Modular Arithmetic & 1/2/3-Pass NTT
// ---------------------------------------------------------------------------

static const char kPolyMslPart1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct PolyPrimeMeta {\n"
    "    ulong p; ulong mu; ulong p_inv; ulong r_mod_p; ulong r2_mod_p;\n"
    "    uint s_m1; uint sh_hi; uint max_lg; uint tw_cap;\n"
    "    ulong n_inv[24]; ulong n_inv_sh[24];\n"
    "    ulong n_inv_r[24]; ulong n_inv_r_sh[24];\n"
    "};\n"
    "\n"
    "inline ulong load_u64(device const uint *b, ulong idx, uint off_w) {\n"
    "    ulong w = (ulong)off_w + (idx << 1);\n"
    "    return (ulong)b[w] | ((ulong)b[w + 1ul] << 32);\n"
    "}\n"
    "inline void store_u64(device uint *b, ulong idx, uint off_w, ulong v) {\n"
    "    ulong w = (ulong)off_w + (idx << 1);\n"
    "    b[w] = (uint)v;\n"
    "    b[w + 1ul] = (uint)(v >> 32);\n"
    "}\n"
    "inline uint swz(uint i) { return i ^ ((i >> 5) & 31u); }\n"
    "inline uint bitrev_u32(uint x, uint bits) {\n"
    "    uint r = 0u;\n"
    "    for (uint i = 0u; i < bits; i++) { r = (r << 1) | (x & 1u); x >>= 1; }\n"
    "    return r;\n"
    "}\n"
    "inline ulong add_mod(ulong a, ulong b, ulong p) {\n"
    "    ulong s = a + b;\n"
    "    return s >= p ? (s - p) : s;\n"
    "}\n"
    "inline ulong sub_mod(ulong a, ulong b, ulong p) {\n"
    "    return a >= b ? (a - b) : (a + p - b);\n"
    "}\n"
    "inline ulong neg_mod(ulong a, ulong p) { return a == 0ul ? 0ul : (p - a); }\n"
    "inline ulong mod_u64_barrett(ulong x, ulong p, ulong mu, uint s_m1) {\n"
    "    if (x < p) return x;\n"
    "    ulong quo = mulhi(x, mu) >> s_m1;\n"
    "    ulong r = x - quo * p;\n"
    "    return r >= p ? (r - p) : r;\n"
    "}\n"
    "inline ulong mul_shoup_lazy(ulong x, ulong w, ulong ws, ulong p) {\n"
    "    return x * w - mulhi(x, ws) * p;\n"
    "}\n"
    "inline ulong mul_shoup(ulong x, ulong w, ulong ws, ulong p) {\n"
    "    ulong r = x * w - mulhi(x, ws) * p;\n"
    "    return r >= p ? (r - p) : r;\n"
    "}\n"
    "inline ulong mul_barrett(ulong a, ulong b, ulong p, ulong mu, uint s_m1, uint sh_hi) {\n"
    "    ulong pl = a * b;\n"
    "    ulong ph = mulhi(a, b);\n"
    "    ulong t = (ph << sh_hi) | (pl >> s_m1);\n"
    "    ulong quo = mulhi(t, mu);\n"
    "    ulong r = pl - quo * p;\n"
    "    if (r >= p) r -= p;\n"
    "    if (r >= p) r -= p;\n"
    "    return r;\n"
    "}\n"
    "inline ulong mul_mont(ulong a, ulong b, ulong p, ulong p_inv) {\n"
    "    ulong lo = a * b;\n"
    "    ulong hi = mulhi(a, b);\n"
    "    ulong m = lo * p_inv;\n"
    "    ulong t = mulhi(m, p);\n"
    "    ulong r = hi + t + (lo != 0ul ? 1ul : 0ul);\n"
    "    return r >= p ? (r - p) : r;\n"
    "}\n"
    "inline ulong pow_mod(ulong base, ulong exp, constant PolyPrimeMeta &M) {\n"
    "    ulong r = 1ul;\n"
    "    ulong b = mod_u64_barrett(base, M.p, M.mu, M.s_m1);\n"
    "    while (exp > 0ul) {\n"
    "        if ((exp & 1ul) != 0ul) r = mul_barrett(r, b, M.p, M.mu, M.s_m1, M.sh_hi);\n"
    "        b = mul_barrett(b, b, M.p, M.mu, M.s_m1, M.sh_hi);\n"
    "        exp >>= 1;\n"
    "    }\n"
    "    return r;\n"
    "}\n"
    "inline ulong inv_mod(ulong a, constant PolyPrimeMeta &M) {\n"
    "    return pow_mod(a, M.p - 2ul, M);\n"
    "}\n"
    "inline ulong omega_pow(device const ulong *plo, device const ulong *phi,\n"
    "                       uint e, constant PolyPrimeMeta &M) {\n"
    "    uint mask = (1u << M.max_lg) - 1u;\n"
    "    uint em = e & mask;\n"
    "    ulong lo = plo[em & 2047u];\n"
    "    uint hi_i = em >> 11;\n"
    "    if (hi_i == 0u) return lo;\n"
    "    return mul_barrett(lo, phi[hi_i], M.p, M.mu, M.s_m1, M.sh_hi);\n"
    "}\n"
    "\n"
    "// Shared TG-SRAM cyclic Harvey CT forward & GS inverse helpers\n"
    "inline void tg_ntt_fwd(threadgroup ulong *sm, uint N, uint lg_n, uint tid, uint tg,\n"
    "                       device const ulong *tw, device const ulong *tws, ulong p) {\n"
    "    const ulong p2 = p << 1;\n"
    "    for (uint s = 0u; s < lg_n; s++) {\n"
    "        uint m = 1u << s;\n"
    "        uint t = N >> (s + 1u);\n"
    "        uint mask = t - 1u;\n"
    "        uint sh_b = lg_n - 1u - s;\n"
    "        for (uint b = tid; b < (N >> 1); b += tg) {\n"
    "            uint blk = b >> sh_b;\n"
    "            uint j = b & mask;\n"
    "            uint i0 = (blk << (sh_b + 1u)) + j;\n"
    "            uint i1 = i0 + t;\n"
    "            ulong u = sm[swz(i0)];\n"
    "            if (u >= p2) u -= p2;\n"
    "            ulong v = mul_shoup_lazy(sm[swz(i1)], tw[m + blk], tws[m + blk], p);\n"
    "            sm[swz(i0)] = u + v;\n"
    "            sm[swz(i1)] = u + p2 - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "inline void tg_ntt_inv(threadgroup ulong *sm, uint N, uint lg_n, uint tid, uint tg,\n"
    "                       device const ulong *tw, device const ulong *tws,\n"
    "                       ulong p, ulong sc, ulong scs) {\n"
    "    const ulong p2 = p << 1;\n"
    "    for (int s = (int)lg_n - 1; s >= 1; s--) {\n"
    "        uint su = (uint)s;\n"
    "        uint m = 1u << su;\n"
    "        uint t = N >> (su + 1u);\n"
    "        uint mask = t - 1u;\n"
    "        uint sh_b = lg_n - 1u - su;\n"
    "        for (uint b = tid; b < (N >> 1); b += tg) {\n"
    "            uint blk = b >> sh_b;\n"
    "            uint j = b & mask;\n"
    "            uint i0 = (blk << (sh_b + 1u)) + j;\n"
    "            uint i1 = i0 + t;\n"
    "            ulong u = sm[swz(i0)];\n"
    "            ulong v = sm[swz(i1)];\n"
    "            ulong sum = u + v;\n"
    "            if (sum >= p2) sum -= p2;\n"
    "            sm[swz(i0)] = sum;\n"
    "            sm[swz(i1)] = mul_shoup_lazy(u + p2 - v, tw[m + blk], tws[m + blk], p);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    const uint h = N >> 1;\n"
    "    for (uint j = tid; j < h; j += tg) {\n"
    "        ulong u = sm[swz(j)];\n"
    "        ulong v = sm[swz(j + h)];\n"
    "        sm[swz(j)] = mul_shoup(u + v, sc, scs, p);\n"
    "        sm[swz(j + h)] = mul_shoup(u + p2 - v, sc, scs, p);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "// Fused 1-Pass TG-SRAM Polynomial Multiply (N <= 2048, zero scratch)\n"
    "struct MulSmallP {\n"
    "    uint len_a; uint len_b; uint len_o; uint N;\n"
    "    uint lg_n; uint batch; uint is_sq; uint tg_sz;\n"
    "    uint a_off_w; uint b_off_w; uint o_off_w; uint pad;\n"
    "};\n"
    "kernel void poly_mul_small_k(\n"
    "    device const uint *a_b [[buffer(0)]],\n"
    "    device const uint *b_b [[buffer(1)]],\n"
    "    device uint *o_b [[buffer(2)]],\n"
    "    device const ulong *tw_f [[buffer(3)]],\n"
    "    device const ulong *tws_f [[buffer(4)]],\n"
    "    device const ulong *tw_i [[buffer(5)]],\n"
    "    device const ulong *tws_i [[buffer(6)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(7)]],\n"
    "    constant MulSmallP &P [[buffer(8)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (tgid >= P.batch) return;\n"
    "    const uint N = P.N;\n"
    "    const uint tg = P.tg_sz;\n"
    "    const ulong p = M.p;\n"
    "    const ulong p2 = p << 1;\n"
    "    const ulong ab = (ulong)tgid * P.len_a;\n"
    "    for (uint i = tid; i < N; i += tg) {\n"
    "        ulong v = (i < P.len_a) ? mod_u64_barrett(load_u64(a_b, ab + i, P.a_off_w), p, M.mu, M.s_m1) : 0ul;\n"
    "        sm[swz(i)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_ntt_fwd(sm, N, P.lg_n, tid, tg, tw_f, tws_f, p);\n"
    "    if (P.is_sq != 0u) {\n"
    "        for (uint i = tid; i < N; i += tg) {\n"
    "            ulong v = sm[swz(i)];\n"
    "            if (v >= p2) v -= p2;\n"
    "            sm[swz(i)] = mul_mont(v, v, p, M.p_inv);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    } else {\n"
    "        ulong ar[8];\n"
    "        uint r = 0u;\n"
    "        for (uint i = tid; i < N; i += tg, r++) {\n"
    "            ulong v = sm[swz(i)];\n"
    "            if (v >= p2) v -= p2;\n"
    "            ar[r] = v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const ulong bb = (ulong)tgid * P.len_b;\n"
    "        for (uint i = tid; i < N; i += tg) {\n"
    "            ulong v = (i < P.len_b) ? mod_u64_barrett(load_u64(b_b, bb + i, P.b_off_w), p, M.mu, M.s_m1) : 0ul;\n"
    "            sm[swz(i)] = v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        tg_ntt_fwd(sm, N, P.lg_n, tid, tg, tw_f, tws_f, p);\n"
    "        r = 0u;\n"
    "        for (uint i = tid; i < N; i += tg, r++) {\n"
    "            ulong v = sm[swz(i)];\n"
    "            if (v >= p2) v -= p2;\n"
    "            sm[swz(i)] = mul_mont(ar[r], v, p, M.p_inv);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    tg_ntt_inv(sm, N, P.lg_n, tid, tg, tw_i, tws_i, p, M.n_inv_r[P.lg_n], M.n_inv_r_sh[P.lg_n]);\n"
    "    const ulong ob = (ulong)tgid * P.len_o;\n"
    "    for (uint i = tid; i < P.len_o; i += tg) {\n"
    "        store_u64(o_b, ob + i, P.o_off_w, sm[swz(i)]);\n"
    "    }\n"
    "}\n"
    "\n"
    "// General 1/2/3-Pass Cyclic Harvey NTT Parameter Block\n"
    "struct NttP {\n"
    "    uint N; uint lg_n; uint batch; uint tg_sz;\n"
    "    uint M1; uint M2; uint M3; uint k1;\n"
    "    uint k2; uint k3; uint in_len; uint in_stride;\n"
    "    uint out_len; uint out_stride; uint in_off_w; uint out_off_w;\n"
    "    uint flags; uint src_shift; uint pad0; uint pad1;\n"
    "};\n"
    "// flags: bit 0 = use_mont_scale, bit 1 = reduce_final, bit 2 = sub_one_at_0,\n"
    "//        bit 3 = extract_slice (reads out[src_shift + i]), bit 4 = is_sq\n"
    "\n"
    "// 1-Pass Forward CT NTT (N <= 2048)\n"
    "kernel void poly_ntt_fwd_1p(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    device const ulong *tw [[buffer(2)]],\n"
    "    device const ulong *tws [[buffer(3)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (tgid >= P.batch) return;\n"
    "    const uint N = P.N;\n"
    "    const uint tg = P.tg_sz;\n"
    "    const ulong p = M.p;\n"
    "    const ulong p2 = p << 1;\n"
    "    const ulong ib = (ulong)tgid * P.in_stride;\n"
    "    for (uint i = tid; i < N; i += tg) {\n"
    "        ulong v = (i < P.in_len) ? mod_u64_barrett(load_u64(in_b, ib + i, P.in_off_w), p, M.mu, M.s_m1) : 0ul;\n"
    "        sm[swz(i)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_ntt_fwd(sm, N, P.lg_n, tid, tg, tw, tws, p);\n"
    "    const ulong ob = (ulong)tgid * P.out_stride;\n"
    "    for (uint i = tid; i < N; i += tg) {\n"
    "        ulong r = sm[swz(i)];\n"
    "        if (r >= p2) r -= p2;\n"
    "        if ((P.flags & 2u) != 0u && r >= p) r -= p;\n"
    "        store_u64(out_b, ob + i, P.out_off_w, r);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 1-Pass Inverse GS NTT (N <= 2048)\n"
    "kernel void poly_ntt_inv_1p(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    device const ulong *tw [[buffer(2)]],\n"
    "    device const ulong *tws [[buffer(3)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (tgid >= P.batch) return;\n"
    "    const uint N = P.N;\n"
    "    const uint tg = P.tg_sz;\n"
    "    const ulong p = M.p;\n"
    "    const ulong ib = (ulong)tgid * P.in_stride;\n"
    "    for (uint i = tid; i < N; i += tg) {\n"
    "        ulong v = load_u64(in_b, ib + i, P.in_off_w);\n"
    "        if (v >= p) v = mod_u64_barrett(v, p, M.mu, M.s_m1);\n"
    "        sm[swz(i)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    ulong sc = (P.flags & 1u) != 0u ? M.n_inv_r[P.lg_n] : M.n_inv[P.lg_n];\n"
    "    ulong scs = (P.flags & 1u) != 0u ? M.n_inv_r_sh[P.lg_n] : M.n_inv_sh[P.lg_n];\n"
    "    tg_ntt_inv(sm, N, P.lg_n, tid, tg, tw, tws, p, sc, scs);\n"
    "    const ulong ob = (ulong)tgid * P.out_stride;\n"
    "    for (uint i = tid; i < P.out_len; i += tg) {\n"
    "        uint si = (P.flags & 8u) != 0u ? (P.src_shift + i) : i;\n"
    "        ulong r = sm[swz(si)];\n"
    "        if ((P.flags & 4u) != 0u && i == 0u) r = sub_mod(r, 1ul, p);\n"
    "        store_u64(out_b, ob + i, P.out_off_w, r);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Top Pass (2-pass & 3-pass Forward CT): M1 <= 256, stride = M2*M3\n"
    "kernel void poly_ntt_fwd_top(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *mid_b [[buffer(1)]],\n"
    "    device const ulong *tw [[buffer(2)]],\n"
    "    device const ulong *tws [[buffer(3)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint poly = tgid.y;\n"
    "    if (poly >= P.batch) return;\n"
    "    const uint M1 = P.M1;\n"
    "    const uint stride = P.M2 * P.M3;\n"
    "    const uint tc_sz = (M1 <= 128u) ? 16u : 8u;\n"
    "    const uint tc_sh = (M1 <= 128u) ? 4u : 3u;\n"
    "    const uint tc_mask = tc_sz - 1u;\n"
    "    const uint c0 = tgid.x * tc_sz;\n"
    "    const uint tc = tid & tc_mask;\n"
    "    const uint rt = tid >> tc_sh;\n"
    "    const uint r_step = 256u >> tc_sh;\n"
    "    const ulong p = M.p;\n"
    "    const ulong p2 = p << 1;\n"
    "    const ulong ib = (ulong)poly * P.in_stride;\n"
    "    const ulong mb = (ulong)poly * P.N + (ulong)c0;\n"
    "    for (uint r = rt; r < M1; r += r_step) {\n"
    "        uint idx = r * stride + c0 + tc;\n"
    "        ulong v = (idx < P.in_len) ? mod_u64_barrett(load_u64(in_b, ib + idx, P.in_off_w), p, M.mu, M.s_m1) : 0ul;\n"
    "        sm[(r << tc_sh) | (tc ^ (r & tc_mask))] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint half_m1 = M1 >> 1;\n"
    "    for (uint s = 0u; s < P.k1; s++) {\n"
    "        uint m = 1u << s;\n"
    "        uint t = M1 >> (s + 1u);\n"
    "        uint tmask = t - 1u;\n"
    "        for (uint b = rt; b < half_m1; b += r_step) {\n"
    "            uint blk = b >> (P.k1 - 1u - s);\n"
    "            uint j = b & tmask;\n"
    "            uint r0 = (blk << (P.k1 - s)) + j;\n"
    "            uint r1 = r0 + t;\n"
    "            uint idx0 = (r0 << tc_sh) | (tc ^ (r0 & tc_mask));\n"
    "            uint idx1 = (r1 << tc_sh) | (tc ^ (r1 & tc_mask));\n"
    "            ulong u = sm[idx0];\n"
    "            if (u >= p2) u -= p2;\n"
    "            ulong v = mul_shoup_lazy(sm[idx1], tw[m + blk], tws[m + blk], p);\n"
    "            sm[idx0] = u + v;\n"
    "            sm[idx1] = u + p2 - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint r = rt; r < M1; r += r_step) {\n"
    "        ulong v = sm[(r << tc_sh) | (tc ^ (r & tc_mask))];\n"
    "        store_u64(mid_b, mb + (ulong)r * stride + tc, 0u, v);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Middle Pass (3-pass Forward CT): M2 <= 128, stride = M3\n"
    "kernel void poly_ntt_fwd_mid(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    device const ulong *tw [[buffer(2)]],\n"
    "    device const ulong *tws [[buffer(3)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint poly = tgid.z;\n"
    "    const uint blk1 = tgid.y;\n"
    "    if (poly >= P.batch || blk1 >= P.M1) return;\n"
    "    const uint M2 = P.M2;\n"
    "    const uint M3 = P.M3;\n"
    "    const uint tc_sz = (M2 <= 128u) ? 16u : 8u;\n"
    "    const uint tc_sh = (M2 <= 128u) ? 4u : 3u;\n"
    "    const uint tc_mask = tc_sz - 1u;\n"
    "    const uint c0 = tgid.x * tc_sz;\n"
    "    const uint tc = tid & tc_mask;\n"
    "    const uint rt = tid >> tc_sh;\n"
    "    const uint r_step = 256u >> tc_sh;\n"
    "    const ulong p = M.p;\n"
    "    const ulong p2 = p << 1;\n"
    "    const ulong base = (ulong)poly * P.N + (ulong)blk1 * (M2 * M3) + (ulong)c0;\n"
    "    for (uint r = rt; r < M2; r += r_step) {\n"
    "        sm[(r << tc_sh) | (tc ^ (r & tc_mask))] = load_u64(in_b, base + (ulong)r * M3 + tc, 0u);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint half_m2 = M2 >> 1;\n"
    "    for (uint s = 0u; s < P.k2; s++) {\n"
    "        uint m = 1u << s;\n"
    "        uint t = M2 >> (s + 1u);\n"
    "        uint tmask = t - 1u;\n"
    "        for (uint b = rt; b < half_m2; b += r_step) {\n"
    "            uint sub = b >> (P.k2 - 1u - s);\n"
    "            uint j = b & tmask;\n"
    "            uint r0 = (sub << (P.k2 - s)) + j;\n"
    "            uint r1 = r0 + t;\n"
    "            uint twi = (P.M1 + blk1) * m + sub;\n"
    "            uint idx0 = (r0 << tc_sh) | (tc ^ (r0 & tc_mask));\n"
    "            uint idx1 = (r1 << tc_sh) | (tc ^ (r1 & tc_mask));\n"
    "            ulong u = sm[idx0];\n"
    "            if (u >= p2) u -= p2;\n"
    "            ulong v = mul_shoup_lazy(sm[idx1], tw[twi], tws[twi], p);\n"
    "            sm[idx0] = u + v;\n"
    "            sm[idx1] = u + p2 - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint r = rt; r < M2; r += r_step) {\n"
    "        store_u64(out_b, base + (ulong)r * M3 + tc, 0u, sm[(r << tc_sh) | (tc ^ (r & tc_mask))]);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Bottom Pass (2-pass & 3-pass Forward CT): M_leaf <= 256 (uses twist when N > 65536)\n"
    "kernel void poly_ntt_fwd_leaf(\n"
    "    device const uint *mid_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    device const ulong *tw [[buffer(2)]],\n"
    "    device const ulong *tws [[buffer(3)]],\n"
    "    device const ulong *pow_lo [[buffer(4)]],\n"
    "    device const ulong *pow_hi [[buffer(5)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(6)]],\n"
    "    constant NttP &P [[buffer(7)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint poly = tgid.y;\n"
    "    if (poly >= P.batch) return;\n"
    "    const uint M_leaf = (P.k3 > 0u) ? P.M3 : P.M2;\n"
    "    const uint k_leaf = (P.k3 > 0u) ? P.k3 : P.k2;\n"
    "    const uint k_pre = P.lg_n - k_leaf;\n"
    "    const uint M_pre = 1u << k_pre;\n"
    "    const uint pack = 1024u / M_leaf;\n"
    "    const uint blk0 = tgid.x * pack;\n"
    "    const ulong p = M.p;\n"
    "    const ulong p2 = p << 1;\n"
    "    threadgroup ulong sm[1024];\n"
    "    const ulong base = (ulong)poly * P.N + (ulong)blk0 * M_leaf;\n"
    "    const bool use_twist = (P.N > M.tw_cap);\n"
    "    const uint sh_max = M.max_lg - P.lg_n;\n"
    "    for (uint i = tid; i < 1024u; i += 256u) {\n"
    "        ulong v = load_u64(mid_b, base + i, 0u);\n"
    "        if (use_twist) {\n"
    "            if (v >= p2) v -= p2;\n"
    "            if (v >= p) v -= p;\n"
    "            uint loc_c = i >> k_leaf;\n"
    "            uint j = i & (M_leaf - 1u);\n"
    "            if (j != 0u) {\n"
    "                uint e0 = bitrev_u32(blk0 + loc_c, k_pre) << sh_max;\n"
    "                if (e0 != 0u) {\n"
    "                    ulong w = omega_pow(pow_lo, pow_hi, j * e0, M);\n"
    "                    v = mul_barrett(v, w, p, M.mu, M.s_m1, M.sh_hi);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        sm[swz(i)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint half_ml = M_leaf >> 1;\n"
    "    const uint hml_sh = k_leaf - 1u;\n"
    "    const uint hml_mask = half_ml - 1u;\n"
    "    for (uint s = 0u; s < k_leaf; s++) {\n"
    "        uint m_loc = 1u << s;\n"
    "        uint t = M_leaf >> (s + 1u);\n"
    "        uint tmask = t - 1u;\n"
    "        for (uint b = tid; b < 512u; b += 256u) {\n"
    "            uint loc_c = b >> hml_sh;\n"
    "            uint loc_b = b & hml_mask;\n"
    "            uint sub = loc_b >> (k_leaf - 1u - s);\n"
    "            uint j = loc_b & tmask;\n"
    "            uint i0 = (loc_c << k_leaf) + (sub << (k_leaf - s)) + j;\n"
    "            uint i1 = i0 + t;\n"
    "            uint twi = use_twist ? (m_loc + sub) : ((M_pre + blk0 + loc_c) * m_loc + sub);\n"
    "            ulong u = sm[swz(i0)];\n"
    "            if (u >= p2) u -= p2;\n"
    "            ulong v = mul_shoup_lazy(sm[swz(i1)], tw[twi], tws[twi], p);\n"
    "            sm[swz(i0)] = u + v;\n"
    "            sm[swz(i1)] = u + p2 - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    const ulong ob = (ulong)poly * P.out_stride + (ulong)blk0 * M_leaf;\n"
    "    for (uint i = tid; i < 1024u; i += 256u) {\n"
    "        ulong r = sm[swz(i)];\n"
    "        if (r >= p2) r -= p2;\n"
    "        if ((P.flags & 2u) != 0u && r >= p) r -= p;\n"
    "        store_u64(out_b, ob + i, P.out_off_w, r);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Fused Leaf Multiply: fwd_leaf(A) + fwd_leaf(B) + mul_mont + inv_leaf(C)\n"
    "kernel void poly_ntt_fused_leaf_mul(\n"
    "    device const uint *mid_a [[buffer(0)]],\n"
    "    device const uint *mid_b [[buffer(1)]],\n"
    "    device uint *mid_c [[buffer(2)]],\n"
    "    device const ulong *tw_f [[buffer(3)]],\n"
    "    device const ulong *tws_f [[buffer(4)]],\n"
    "    device const ulong *tw_i [[buffer(5)]],\n"
    "    device const ulong *tws_i [[buffer(6)]],\n"
    "    device const ulong *pow_lo [[buffer(7)]],\n"
    "    device const ulong *pow_hi [[buffer(8)]],\n"
    "    device const ulong *ipow_lo [[buffer(9)]],\n"
    "    device const ulong *ipow_hi [[buffer(10)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(11)]],\n"
    "    constant NttP &P [[buffer(12)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint poly = tgid.y;\n"
    "    if (poly >= P.batch) return;\n"
    "    const uint M_leaf = (P.k3 > 0u) ? P.M3 : P.M2;\n"
    "    const uint k_leaf = (P.k3 > 0u) ? P.k3 : P.k2;\n"
    "    const uint k_pre = P.lg_n - k_leaf;\n"
    "    const uint M_pre = 1u << k_pre;\n"
    "    const uint pack = 1024u / M_leaf;\n"
    "    const uint blk0 = tgid.x * pack;\n"
    "    const ulong p = M.p;\n"
    "    const ulong p2 = p << 1;\n"
    "    const bool use_twist = (P.N > M.tw_cap);\n"
    "    const uint sh_max = M.max_lg - P.lg_n;\n"
    "    const uint half_ml = M_leaf >> 1;\n"
    "    const uint hml_sh = k_leaf - 1u;\n"
    "    const uint hml_mask = half_ml - 1u;\n"
    "    threadgroup ulong sm[1024];\n"
    "    const ulong base = (ulong)poly * P.N + (ulong)blk0 * M_leaf;\n"
    "\n"
    "    // 1. Load & forward leaf NTT of A\n"
    "    ulong tw_w[4];\n"
    "    for (uint r = 0u; r < 4u; r++) {\n"
    "        uint i = tid + r * 256u;\n"
    "        ulong v = load_u64(mid_a, base + i, 0u);\n"
    "        ulong w_cur = 1ul;\n"
    "        if (use_twist) {\n"
    "            if (v >= p2) v -= p2;\n"
    "            if (v >= p) v -= p;\n"
    "            uint loc_c = i >> k_leaf;\n"
    "            uint j = i & (M_leaf - 1u);\n"
    "            if (j != 0u) {\n"
    "                uint e0 = bitrev_u32(blk0 + loc_c, k_pre) << sh_max;\n"
    "                if (e0 != 0u) {\n"
    "                    w_cur = omega_pow(pow_lo, pow_hi, j * e0, M);\n"
    "                    v = mul_barrett(v, w_cur, p, M.mu, M.s_m1, M.sh_hi);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        tw_w[r] = w_cur;\n"
    "        sm[swz(i)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 0u; s < k_leaf; s++) {\n"
    "        uint m_loc = 1u << s;\n"
    "        uint t = M_leaf >> (s + 1u);\n"
    "        uint tmask = t - 1u;\n"
    "        for (uint b = tid; b < 512u; b += 256u) {\n"
    "            uint loc_c = b >> hml_sh;\n"
    "            uint loc_b = b & hml_mask;\n"
    "            uint sub = loc_b >> (k_leaf - 1u - s);\n"
    "            uint j = loc_b & tmask;\n"
    "            uint i0 = (loc_c << k_leaf) + (sub << (k_leaf - s)) + j;\n"
    "            uint i1 = i0 + t;\n"
    "            uint twi = use_twist ? (m_loc + sub) : ((M_pre + blk0 + loc_c) * m_loc + sub);\n"
    "            ulong u = sm[swz(i0)];\n"
    "            if (u >= p2) u -= p2;\n"
    "            ulong v = mul_shoup_lazy(sm[swz(i1)], tw_f[twi], tws_f[twi], p);\n"
    "            sm[swz(i0)] = u + v;\n"
    "            sm[swz(i1)] = u + p2 - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if ((P.flags & 16u) != 0u) {\n"
    "        for (uint i = tid; i < 1024u; i += 256u) {\n"
    "            ulong v = sm[swz(i)];\n"
    "            if (v >= p2) v -= p2;\n"
    "            sm[swz(i)] = mul_mont(v, v, p, M.p_inv);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    } else {\n"
    "        ulong ar[4];\n"
    "        for (uint r = 0u; r < 4u; r++) {\n"
    "            ulong v = sm[swz(tid + r * 256u)];\n"
    "            if (v >= p2) v -= p2;\n"
    "            ar[r] = v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint r = 0u; r < 4u; r++) {\n"
    "            uint i = tid + r * 256u;\n"
    "            ulong v = load_u64(mid_b, base + i, 0u);\n"
    "            if (use_twist) {\n"
    "                if (v >= p2) v -= p2;\n"
    "                if (v >= p) v -= p;\n"
    "                if (tw_w[r] != 1ul) v = mul_barrett(v, tw_w[r], p, M.mu, M.s_m1, M.sh_hi);\n"
    "            }\n"
    "            sm[swz(i)] = v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint s = 0u; s < k_leaf; s++) {\n"
    "            uint m_loc = 1u << s;\n"
    "            uint t = M_leaf >> (s + 1u);\n"
    "            uint tmask = t - 1u;\n"
    "            for (uint b = tid; b < 512u; b += 256u) {\n"
    "                uint loc_c = b >> hml_sh;\n"
    "                uint loc_b = b & hml_mask;\n"
    "                uint sub = loc_b >> (k_leaf - 1u - s);\n"
    "                uint j = loc_b & tmask;\n"
    "                uint i0 = (loc_c << k_leaf) + (sub << (k_leaf - s)) + j;\n"
    "                uint i1 = i0 + t;\n"
    "                uint twi = use_twist ? (m_loc + sub) : ((M_pre + blk0 + loc_c) * m_loc + sub);\n"
    "                ulong u = sm[swz(i0)];\n"
    "                if (u >= p2) u -= p2;\n"
    "                ulong v = mul_shoup_lazy(sm[swz(i1)], tw_f[twi], tws_f[twi], p);\n"
    "                sm[swz(i0)] = u + v;\n"
    "                sm[swz(i1)] = u + p2 - v;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        for (uint r = 0u; r < 4u; r++) {\n"
    "            uint i = tid + r * 256u;\n"
    "            ulong v = sm[swz(i)];\n"
    "            if (v >= p2) v -= p2;\n"
    "            sm[swz(i)] = mul_mont(ar[r], v, p, M.p_inv);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    // 2. Inverse leaf GS NTT & untwist store\n"
    "    for (int s = (int)k_leaf - 1; s >= 0; s--) {\n"
    "        uint su = (uint)s;\n"
    "        uint m_loc = 1u << su;\n"
    "        uint t = M_leaf >> (su + 1u);\n"
    "        uint tmask = t - 1u;\n"
    "        for (uint b = tid; b < 512u; b += 256u) {\n"
    "            uint loc_c = b >> hml_sh;\n"
    "            uint loc_b = b & hml_mask;\n"
    "            uint sub = loc_b >> (k_leaf - 1u - su);\n"
    "            uint j = loc_b & tmask;\n"
    "            uint i0 = (loc_c << k_leaf) + (sub << (k_leaf - su)) + j;\n"
    "            uint i1 = i0 + t;\n"
    "            uint twi = use_twist ? (m_loc + sub) : ((M_pre + blk0 + loc_c) * m_loc + sub);\n"
    "            ulong u = sm[swz(i0)];\n"
    "            ulong v = sm[swz(i1)];\n"
    "            ulong sum = u + v;\n"
    "            if (sum >= p2) sum -= p2;\n"
    "            sm[swz(i0)] = sum;\n"
    "            sm[swz(i1)] = mul_shoup_lazy(u + p2 - v, tw_i[twi], tws_i[twi], p);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint i = tid; i < 1024u; i += 256u) {\n"
    "        ulong v = sm[swz(i)];\n"
    "        if (use_twist) {\n"
    "            if (v >= p2) v -= p2;\n"
    "            if (v >= p) v -= p;\n"
    "            uint loc_c = i >> k_leaf;\n"
    "            uint j = i & (M_leaf - 1u);\n"
    "            if (j != 0u) {\n"
    "                uint e0 = bitrev_u32(blk0 + loc_c, k_pre) << sh_max;\n"
    "                if (e0 != 0u) {\n"
    "                    ulong w = omega_pow(ipow_lo, ipow_hi, j * e0, M);\n"
    "                    v = mul_barrett(v, w, p, M.mu, M.s_m1, M.sh_hi);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        store_u64(mid_c, base + i, 0u, v);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Inverse Leaf Pass (2-pass & 3-pass Inverse GS)\n"
    "kernel void poly_ntt_inv_leaf(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *mid_b [[buffer(1)]],\n"
    "    device const ulong *tw [[buffer(2)]],\n"
    "    device const ulong *tws [[buffer(3)]],\n"
    "    device const ulong *ipow_lo [[buffer(4)]],\n"
    "    device const ulong *ipow_hi [[buffer(5)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(6)]],\n"
    "    constant NttP &P [[buffer(7)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint poly = tgid.y;\n"
    "    if (poly >= P.batch) return;\n"
    "    const uint M_leaf = (P.k3 > 0u) ? P.M3 : P.M2;\n"
    "    const uint k_leaf = (P.k3 > 0u) ? P.k3 : P.k2;\n"
    "    const uint k_pre = P.lg_n - k_leaf;\n"
    "    const uint M_pre = 1u << k_pre;\n"
    "    const uint pack = 1024u / M_leaf;\n"
    "    const uint blk0 = tgid.x * pack;\n"
    "    const ulong p = M.p;\n"
    "    const ulong p2 = p << 1;\n"
    "    const bool use_twist = (P.N > M.tw_cap);\n"
    "    const uint sh_max = M.max_lg - P.lg_n;\n"
    "    threadgroup ulong sm[1024];\n"
    "    const ulong ib = (ulong)poly * P.in_stride + (ulong)blk0 * M_leaf;\n"
    "    for (uint i = tid; i < 1024u; i += 256u) {\n"
    "        ulong v = load_u64(in_b, ib + i, P.in_off_w);\n"
    "        if (v >= p) v = mod_u64_barrett(v, p, M.mu, M.s_m1);\n"
    "        sm[swz(i)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint half_ml = M_leaf >> 1;\n"
    "    const uint hml_sh = k_leaf - 1u;\n"
    "    const uint hml_mask = half_ml - 1u;\n"
    "    for (int s = (int)k_leaf - 1; s >= 0; s--) {\n"
    "        uint su = (uint)s;\n"
    "        uint m_loc = 1u << su;\n"
    "        uint t = M_leaf >> (su + 1u);\n"
    "        uint tmask = t - 1u;\n"
    "        for (uint b = tid; b < 512u; b += 256u) {\n"
    "            uint loc_c = b >> hml_sh;\n"
    "            uint loc_b = b & hml_mask;\n"
    "            uint sub = loc_b >> (k_leaf - 1u - su);\n"
    "            uint j = loc_b & tmask;\n"
    "            uint i0 = (loc_c << k_leaf) + (sub << (k_leaf - su)) + j;\n"
    "            uint i1 = i0 + t;\n"
    "            uint twi = use_twist ? (m_loc + sub) : ((M_pre + blk0 + loc_c) * m_loc + sub);\n"
    "            ulong u = sm[swz(i0)];\n"
    "            ulong v = sm[swz(i1)];\n"
    "            ulong sum = u + v;\n"
    "            if (sum >= p2) sum -= p2;\n"
    "            sm[swz(i0)] = sum;\n"
    "            sm[swz(i1)] = mul_shoup_lazy(u + p2 - v, tw[twi], tws[twi], p);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    const ulong mb = (ulong)poly * P.N + (ulong)blk0 * M_leaf;\n"
    "    for (uint i = tid; i < 1024u; i += 256u) {\n"
    "        ulong v = sm[swz(i)];\n"
    "        if (use_twist) {\n"
    "            if (v >= p2) v -= p2;\n"
    "            if (v >= p) v -= p;\n"
    "            uint loc_c = i >> k_leaf;\n"
    "            uint j = i & (M_leaf - 1u);\n"
    "            if (j != 0u) {\n"
    "                uint e0 = bitrev_u32(blk0 + loc_c, k_pre) << sh_max;\n"
    "                if (e0 != 0u) {\n"
    "                    ulong w = omega_pow(ipow_lo, ipow_hi, j * e0, M);\n"
    "                    v = mul_barrett(v, w, p, M.mu, M.s_m1, M.sh_hi);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        store_u64(mid_b, mb + i, 0u, v);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Inverse Middle Pass (3-pass Inverse GS)\n"
    "kernel void poly_ntt_inv_mid(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    device const ulong *tw [[buffer(2)]],\n"
    "    device const ulong *tws [[buffer(3)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint poly = tgid.z;\n"
    "    const uint blk1 = tgid.y;\n"
    "    if (poly >= P.batch || blk1 >= P.M1) return;\n"
    "    const uint M2 = P.M2;\n"
    "    const uint M3 = P.M3;\n"
    "    const uint tc_sz = (M2 <= 128u) ? 16u : 8u;\n"
    "    const uint tc_sh = (M2 <= 128u) ? 4u : 3u;\n"
    "    const uint tc_mask = tc_sz - 1u;\n"
    "    const uint c0 = tgid.x * tc_sz;\n"
    "    const uint tc = tid & tc_mask;\n"
    "    const uint rt = tid >> tc_sh;\n"
    "    const uint r_step = 256u >> tc_sh;\n"
    "    const ulong p = M.p;\n"
    "    const ulong p2 = p << 1;\n"
    "    const ulong base = (ulong)poly * P.N + (ulong)blk1 * (M2 * M3) + (ulong)c0;\n"
    "    for (uint r = rt; r < M2; r += r_step) {\n"
    "        sm[(r << tc_sh) | (tc ^ (r & tc_mask))] = load_u64(in_b, base + (ulong)r * M3 + tc, 0u);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint half_m2 = M2 >> 1;\n"
    "    for (int s = (int)P.k2 - 1; s >= 0; s--) {\n"
    "        uint su = (uint)s;\n"
    "        uint m = 1u << su;\n"
    "        uint t = M2 >> (su + 1u);\n"
    "        uint tmask = t - 1u;\n"
    "        for (uint b = rt; b < half_m2; b += r_step) {\n"
    "            uint sub = b >> (P.k2 - 1u - su);\n"
    "            uint j = b & tmask;\n"
    "            uint r0 = (sub << (P.k2 - su)) + j;\n"
    "            uint r1 = r0 + t;\n"
    "            uint twi = (P.M1 + blk1) * m + sub;\n"
    "            uint idx0 = (r0 << tc_sh) | (tc ^ (r0 & tc_mask));\n"
    "            uint idx1 = (r1 << tc_sh) | (tc ^ (r1 & tc_mask));\n"
    "            ulong u = sm[idx0];\n"
    "            ulong v = sm[idx1];\n"
    "            ulong sum = u + v;\n"
    "            if (sum >= p2) sum -= p2;\n"
    "            sm[idx0] = sum;\n"
    "            sm[idx1] = mul_shoup_lazy(u + p2 - v, tw[twi], tws[twi], p);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint r = rt; r < M2; r += r_step) {\n"
    "        store_u64(out_b, base + (ulong)r * M3 + tc, 0u, sm[(r << tc_sh) | (tc ^ (r & tc_mask))]);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Inverse Top Pass (2-pass & 3-pass Inverse GS + fused N^-1 & slice store)\n"
    "kernel void poly_ntt_inv_top(\n"
    "    device const uint *mid_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    device const ulong *tw [[buffer(2)]],\n"
    "    device const ulong *tws [[buffer(3)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint poly = tgid.y;\n"
    "    if (poly >= P.batch) return;\n"
    "    const uint M1 = P.M1;\n"
    "    const uint stride = P.M2 * P.M3;\n"
    "    const uint tc_sz = (M1 <= 128u) ? 16u : 8u;\n"
    "    const uint tc_sh = (M1 <= 128u) ? 4u : 3u;\n"
    "    const uint tc_mask = tc_sz - 1u;\n"
    "    const uint c0 = tgid.x * tc_sz;\n"
    "    const uint tc = tid & tc_mask;\n"
    "    const uint rt = tid >> tc_sh;\n"
    "    const uint r_step = 256u >> tc_sh;\n"
    "    const ulong p = M.p;\n"
    "    const ulong p2 = p << 1;\n"
    "    const ulong mb = (ulong)poly * P.N + (ulong)c0;\n"
    "    for (uint r = rt; r < M1; r += r_step) {\n"
    "        sm[(r << tc_sh) | (tc ^ (r & tc_mask))] = load_u64(mid_b, mb + (ulong)r * stride + tc, 0u);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint half_m1 = M1 >> 1;\n"
    "    for (int s = (int)P.k1 - 1; s >= 1; s--) {\n"
    "        uint su = (uint)s;\n"
    "        uint m = 1u << su;\n"
    "        uint t = M1 >> (su + 1u);\n"
    "        uint tmask = t - 1u;\n"
    "        for (uint b = rt; b < half_m1; b += r_step) {\n"
    "            uint blk = b >> (P.k1 - 1u - su);\n"
    "            uint j = b & tmask;\n"
    "            uint r0 = (blk << (P.k1 - su)) + j;\n"
    "            uint r1 = r0 + t;\n"
    "            uint idx0 = (r0 << tc_sh) | (tc ^ (r0 & tc_mask));\n"
    "            uint idx1 = (r1 << tc_sh) | (tc ^ (r1 & tc_mask));\n"
    "            ulong u = sm[idx0];\n"
    "            ulong v = sm[idx1];\n"
    "            ulong sum = u + v;\n"
    "            if (sum >= p2) sum -= p2;\n"
    "            sm[idx0] = sum;\n"
    "            sm[idx1] = mul_shoup_lazy(u + p2 - v, tw[m + blk], tws[m + blk], p);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    ulong sc = (P.flags & 1u) != 0u ? M.n_inv_r[P.lg_n] : M.n_inv[P.lg_n];\n"
    "    ulong scs = (P.flags & 1u) != 0u ? M.n_inv_r_sh[P.lg_n] : M.n_inv_sh[P.lg_n];\n"
    "    const ulong ob = (ulong)poly * P.out_stride;\n"
    "    for (uint j = rt; j < half_m1; j += r_step) {\n"
    "        ulong u = sm[(j << tc_sh) | (tc ^ (j & tc_mask))];\n"
    "        ulong v = sm[((j + half_m1) << tc_sh) | (tc ^ ((j + half_m1) & tc_mask))];\n"
    "        ulong o0 = mul_shoup(u + v, sc, scs, p);\n"
    "        ulong o1 = mul_shoup(u + p2 - v, sc, scs, p);\n"
    "        uint g0 = j * stride + c0 + tc;\n"
    "        uint g1 = (j + half_m1) * stride + c0 + tc;\n"
    "        if ((P.flags & 8u) != 0u) {\n"
    "            if (g0 >= P.src_shift && g0 - P.src_shift < P.out_len) {\n"
    "                store_u64(out_b, ob + (g0 - P.src_shift), P.out_off_w, o0);\n"
    "            }\n"
    "            if (g1 >= P.src_shift && g1 - P.src_shift < P.out_len) {\n"
    "                store_u64(out_b, ob + (g1 - P.src_shift), P.out_off_w, o1);\n"
    "            }\n"
    "        } else {\n"
    "            if (g0 < P.out_len) {\n"
    "                if ((P.flags & 4u) != 0u && g0 == 0u) o0 = sub_mod(o0, 1ul, p);\n"
    "                store_u64(out_b, ob + g0, P.out_off_w, o0);\n"
    "            }\n"
    "            if (g1 < P.out_len) {\n"
    "                store_u64(out_b, ob + g1, P.out_off_w, o1);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Pointwise Montgomery multiply (optionally negated: out = (-?) a * b)\n"
    "struct PwP { uint total; uint negate; uint pad0; uint pad1; };\n"
    "kernel void poly_pw_mul_k(\n"
    "    device const uint *a_b [[buffer(0)]],\n"
    "    device const uint *b_b [[buffer(1)]],\n"
    "    device uint *o_b [[buffer(2)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(3)]],\n"
    "    constant PwP &P [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.total) return;\n"
    "    ulong a = load_u64(a_b, gid, 0u);\n"
    "    ulong b = load_u64(b_b, gid, 0u);\n"
    "    ulong r = mul_mont(a, b, M.p, M.p_inv);\n"
    "    if (P.negate != 0u) r = neg_mod(r, M.p);\n"
    "    store_u64(o_b, gid, 0u, r);\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Shader Source — Part 2: Inv, DivRem, Subproduct Tree, Eval, & Interp
// ---------------------------------------------------------------------------

static const char kPolyMslPart2[] =
    "\n"
    "// 1B. Newton Power-Series Inversion Base (1 -> min(n_out, 1024) in 1 TG)\n"
    "struct InvBaseP {\n"
    "    uint len_a; uint n_out; uint batch; uint a_off_w;\n"
    "    uint o_off_w; uint pad0; uint pad1; uint pad2;\n"
    "};\n"
    "kernel void poly_inv_up_to_1024_k(\n"
    "    device const uint *a_b [[buffer(0)]],\n"
    "    device uint *o_b [[buffer(1)]],\n"
    "    device atomic_uint *stat_b [[buffer(2)]],\n"
    "    device const ulong *tw_f [[buffer(3)]],\n"
    "    device const ulong *tws_f [[buffer(4)]],\n"
    "    device const ulong *tw_i [[buffer(5)]],\n"
    "    device const ulong *tws_i [[buffer(6)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(7)]],\n"
    "    constant InvBaseP &P [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (tgid >= P.batch) return;\n"
    "    threadgroup ulong sm_a[1024];\n"
    "    threadgroup ulong sm_b[1024];\n"
    "    threadgroup ulong sm_o[1024];\n"
    "    threadgroup uint bad_flag;\n"
    "    const ulong p = M.p;\n"
    "    const ulong p2 = p << 1;\n"
    "    const ulong ab = (ulong)tgid * P.len_a;\n"
    "    const ulong ob = (ulong)tgid * P.n_out;\n"
    "    const uint lim = min(P.n_out, 1024u);\n"
    "    if (tid == 0u) {\n"
    "        ulong a0 = mod_u64_barrett(load_u64(a_b, ab, P.a_off_w), p, M.mu, M.s_m1);\n"
    "        if (a0 == 0ul) {\n"
    "            bad_flag = 1u;\n"
    "            atomic_fetch_or_explicit(stat_b, 2u, memory_order_relaxed);\n"
    "        } else {\n"
    "            bad_flag = 0u;\n"
    "            ulong inv0 = inv_mod(a0, M);\n"
    "            sm_o[0] = inv0;\n"
    "            uint b32 = min(lim, 32u);\n"
    "            for (uint k = 1u; k < b32; k++) {\n"
    "                uint jmax = min(k, P.len_a - 1u);\n"
    "                ulong acc = 0ul;\n"
    "                for (uint j = 1u; j <= jmax; j++) {\n"
    "                    ulong aj = mod_u64_barrett(load_u64(a_b, ab + j, P.a_off_w), p, M.mu, M.s_m1);\n"
    "                    acc = add_mod(acc, mul_barrett(aj, sm_o[k - j], p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "                }\n"
    "                sm_o[k] = mul_barrett(neg_mod(acc, p), inv0, p, M.mu, M.s_m1, M.sh_hi);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (bad_flag != 0u) {\n"
    "        for (uint i = tid; i < lim; i += 256u) store_u64(o_b, ob + i, P.o_off_w, 0ul);\n"
    "        return;\n"
    "    }\n"
    "    uint m = 32u;\n"
    "    uint lg = 6u;\n"
    "    while (m < lim) {\n"
    "        uint n2 = m << 1;\n"
    "        uint L = min(n2, lim);\n"
    "        uint alen = min(L, P.len_a);\n"
    "        for (uint i = tid; i < n2; i += 256u) {\n"
    "            sm_a[swz(i)] = (i < alen) ? mod_u64_barrett(load_u64(a_b, ab + i, P.a_off_w), p, M.mu, M.s_m1) : 0ul;\n"
    "            sm_b[swz(i)] = (i < m) ? sm_o[i] : 0ul;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        tg_ntt_fwd(sm_a, n2, lg, tid, 256u, tw_f, tws_f, p);\n"
    "        tg_ntt_fwd(sm_b, n2, lg, tid, 256u, tw_f, tws_f, p);\n"
    "        for (uint i = tid; i < n2; i += 256u) {\n"
    "            ulong va = sm_a[swz(i)]; if (va >= p2) va -= p2;\n"
    "            ulong vb = sm_b[swz(i)]; if (vb >= p2) vb -= p2;\n"
    "            sm_b[swz(i)] = vb;\n"
    "            sm_a[swz(i)] = mul_mont(va, vb, p, M.p_inv);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        tg_ntt_inv(sm_a, n2, lg, tid, 256u, tw_i, tws_i, p, M.n_inv_r[lg], M.n_inv_r_sh[lg]);\n"
    "        for (uint i = tid; i < m; i += 256u) sm_o[m + i] = sm_a[swz(m + i)];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint i = tid; i < n2; i += 256u) sm_a[swz(i)] = (i < m) ? sm_o[m + i] : 0ul;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        tg_ntt_fwd(sm_a, n2, lg, tid, 256u, tw_f, tws_f, p);\n"
    "        for (uint i = tid; i < n2; i += 256u) {\n"
    "            ulong va = sm_a[swz(i)]; if (va >= p2) va -= p2;\n"
    "            ulong pr = mul_mont(sm_b[swz(i)], va, p, M.p_inv);\n"
    "            sm_a[swz(i)] = neg_mod(pr, p);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        tg_ntt_inv(sm_a, n2, lg, tid, 256u, tw_i, tws_i, p, M.n_inv_r[lg], M.n_inv_r_sh[lg]);\n"
    "        for (uint i = tid; i < L - m; i += 256u) sm_o[m + i] = sm_a[swz(i)];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        m = n2;\n"
    "        lg++;\n"
    "    }\n"
    "    for (uint i = tid; i < lim; i += 256u) {\n"
    "        store_u64(o_b, ob + i, P.o_off_w, sm_o[i]);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Copy high half [m..2m) -> [0..m) and zero [m..2m) for Newton step\n"
    "struct InvHalfP { uint m; uint batch; uint pad0; uint pad1; };\n"
    "kernel void poly_inv_shift_hi_k(\n"
    "    device const uint *src_b [[buffer(0)]],\n"
    "    device uint *dst_b [[buffer(1)]],\n"
    "    constant InvHalfP &P [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint n2 = P.m << 1;\n"
    "    if (gid.x >= n2 || gid.y >= P.batch) return;\n"
    "    ulong base = (ulong)gid.y * n2;\n"
    "    ulong v = (gid.x < P.m) ? load_u64(src_b, base + P.m + gid.x, 0u) : 0ul;\n"
    "    store_u64(dst_b, base + gid.x, 0u, v);\n"
    "}\n"
    "\n"
    "// Copy slice [0..cnt) from src (stride src_stride) into out[dst_start..]\n"
    "struct CopySliceP {\n"
    "    uint cnt; uint src_start; uint src_stride; uint dst_start;\n"
    "    uint dst_stride; uint batch; uint src_off_w; uint dst_off_w;\n"
    "};\n"
    "kernel void poly_copy_slice_k(\n"
    "    device const uint *src_b [[buffer(0)]],\n"
    "    device uint *dst_b [[buffer(1)]],\n"
    "    constant CopySliceP &P [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.cnt || gid.y >= P.batch) return;\n"
    "    ulong v = load_u64(src_b, (ulong)gid.y * P.src_stride + P.src_start + gid.x, P.src_off_w);\n"
    "    store_u64(dst_b, (ulong)gid.y * P.dst_stride + P.dst_start + gid.x, P.dst_off_w, v);\n"
    "}\n"
    "\n"
    "// 2. DivRem Helpers (True Degree Find, Rev Pack, Q Extract, R Sub)\n"
    "struct DivDegP {\n"
    "    uint len_a; uint len_b; uint batch; uint a_off_w; uint b_off_w; uint pad;\n"
    "};\n"
    "kernel void poly_divrem_find_deg_k(\n"
    "    device const uint *a_b [[buffer(0)]],\n"
    "    device const uint *b_b [[buffer(1)]],\n"
    "    device atomic_uint *deg_ab [[buffer(2)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(3)]],\n"
    "    constant DivDegP &P [[buffer(4)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint bi = gid.y;\n"
    "    if (bi >= P.batch) return;\n"
    "    uint max_l = max(P.len_a, P.len_b);\n"
    "    if (gid.x >= max_l) return;\n"
    "    if (gid.x < P.len_a) {\n"
    "        ulong va = mod_u64_barrett(load_u64(a_b, (ulong)bi * P.len_a + gid.x, P.a_off_w), M.p, M.mu, M.s_m1);\n"
    "        if (va != 0ul) atomic_fetch_max_explicit(&deg_ab[2u * bi], gid.x + 1u, memory_order_relaxed);\n"
    "    }\n"
    "    if (gid.x < P.len_b) {\n"
    "        ulong vb = mod_u64_barrett(load_u64(b_b, (ulong)bi * P.len_b + gid.x, P.b_off_w), M.p, M.mu, M.s_m1);\n"
    "        if (vb != 0ul) atomic_fetch_max_explicit(&deg_ab[2u * bi + 1u], gid.x + 1u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct DivPrepP {\n"
    "    uint len_a; uint len_b; uint n_inv; uint batch;\n"
    "    uint a_off_w; uint b_off_w; uint pad0; uint pad1;\n"
    "};\n"
    "kernel void poly_divrem_prep_rev_k(\n"
    "    device const uint *a_b [[buffer(0)]],\n"
    "    device const uint *b_b [[buffer(1)]],\n"
    "    device const uint *deg_ab [[buffer(2)]],\n"
    "    device uint *rev_a [[buffer(3)]],\n"
    "    device uint *rev_b [[buffer(4)]],\n"
    "    device atomic_uint *stat_b [[buffer(5)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(6)]],\n"
    "    constant DivPrepP &P [[buffer(7)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint bi = gid.y;\n"
    "    if (gid.x >= P.n_inv || bi >= P.batch) return;\n"
    "    uint dap1 = deg_ab[2u * bi];\n"
    "    uint dbp1 = deg_ab[2u * bi + 1u];\n"
    "    if (dbp1 == 0u) {\n"
    "        if (gid.x == 0u) atomic_fetch_or_explicit(stat_b, 2u, memory_order_relaxed);\n"
    "        store_u64(rev_a, (ulong)bi * P.n_inv + gid.x, 0u, 0ul);\n"
    "        store_u64(rev_b, (ulong)bi * P.n_inv + gid.x, 0u, gid.x == 0u ? 1ul : 0ul);\n"
    "        return;\n"
    "    }\n"
    "    uint q_len = (dap1 >= dbp1) ? (dap1 - dbp1 + 1u) : 0u;\n"
    "    ulong va = 0ul;\n"
    "    if (q_len > 0u && gid.x < q_len) {\n"
    "        va = mod_u64_barrett(load_u64(a_b, (ulong)bi * P.len_a + (dap1 - 1u - gid.x), P.a_off_w), M.p, M.mu, M.s_m1);\n"
    "    }\n"
    "    ulong vb = 0ul;\n"
    "    if (gid.x < dbp1) {\n"
    "        vb = mod_u64_barrett(load_u64(b_b, (ulong)bi * P.len_b + (dbp1 - 1u - gid.x), P.b_off_w), M.p, M.mu, M.s_m1);\n"
    "    }\n"
    "    store_u64(rev_a, (ulong)bi * P.n_inv + gid.x, 0u, va);\n"
    "    store_u64(rev_b, (ulong)bi * P.n_inv + gid.x, 0u, vb);\n"
    "}\n"
    "\n"
    "struct DivExtQP {\n"
    "    uint len_a; uint len_b; uint prod_stride; uint rem_len;\n"
    "    uint batch; uint b_off_w; uint q_off_w; uint pad;\n"
    "};\n"
    "kernel void poly_divrem_extract_q_k(\n"
    "    device const uint *prod_b [[buffer(0)]],\n"
    "    device const uint *b_b [[buffer(1)]],\n"
    "    device const uint *deg_ab [[buffer(2)]],\n"
    "    device uint *q_out [[buffer(3)]],\n"
    "    device uint *q_tr [[buffer(4)]],\n"
    "    device uint *b_tr [[buffer(5)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(6)]],\n"
    "    constant DivExtQP &P [[buffer(7)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint bi = gid.y;\n"
    "    if (bi >= P.batch) return;\n"
    "    uint dap1 = deg_ab[2u * bi];\n"
    "    uint dbp1 = deg_ab[2u * bi + 1u];\n"
    "    uint q_len = (dbp1 > 0u && dap1 >= dbp1) ? (dap1 - dbp1 + 1u) : 0u;\n"
    "    uint db = (dbp1 > 0u) ? (dbp1 - 1u) : 0u;\n"
    "    if (gid.x < P.len_a) {\n"
    "        ulong qv = 0ul;\n"
    "        if (gid.x < q_len) {\n"
    "            qv = load_u64(prod_b, (ulong)bi * P.prod_stride + (q_len - 1u - gid.x), 0u);\n"
    "        }\n"
    "        store_u64(q_out, (ulong)bi * P.len_a + gid.x, P.q_off_w, qv);\n"
    "    }\n"
    "    if (gid.x < P.rem_len) {\n"
    "        ulong qt = 0ul;\n"
    "        ulong bt = 0ul;\n"
    "        if (q_len > 0u && gid.x < db) {\n"
    "            if (gid.x < q_len) qt = load_u64(prod_b, (ulong)bi * P.prod_stride + (q_len - 1u - gid.x), 0u);\n"
    "            bt = mod_u64_barrett(load_u64(b_b, (ulong)bi * P.len_b + gid.x, P.b_off_w), M.p, M.mu, M.s_m1);\n"
    "        }\n"
    "        store_u64(q_tr, (ulong)bi * P.rem_len + gid.x, 0u, qt);\n"
    "        store_u64(b_tr, (ulong)bi * P.rem_len + gid.x, 0u, bt);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct DivSubRP {\n"
    "    uint len_a; uint len_b; uint qb_stride; uint batch;\n"
    "    uint a_off_w; uint r_off_w; uint pad0; uint pad1;\n"
    "};\n"
    "kernel void poly_divrem_sub_r_k(\n"
    "    device const uint *a_b [[buffer(0)]],\n"
    "    device const uint *qb_b [[buffer(1)]],\n"
    "    device const uint *deg_ab [[buffer(2)]],\n"
    "    device uint *r_out [[buffer(3)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(4)]],\n"
    "    constant DivSubRP &P [[buffer(5)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint bi = gid.y;\n"
    "    if (gid.x >= P.len_b || bi >= P.batch) return;\n"
    "    uint dap1 = deg_ab[2u * bi];\n"
    "    uint dbp1 = deg_ab[2u * bi + 1u];\n"
    "    ulong rv = 0ul;\n"
    "    if (dbp1 > 0u) {\n"
    "        uint db = dbp1 - 1u;\n"
    "        if (gid.x < db) {\n"
    "            ulong av = (gid.x < P.len_a) ? mod_u64_barrett(load_u64(a_b, (ulong)bi * P.len_a + gid.x, P.a_off_w), M.p, M.mu, M.s_m1) : 0ul;\n"
    "            if (dap1 >= dbp1) {\n"
    "                ulong qbv = load_u64(qb_b, (ulong)bi * P.qb_stride + gid.x, 0u);\n"
    "                rv = sub_mod(av, qbv, M.p);\n"
    "            } else {\n"
    "                rv = av;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    store_u64(r_out, (ulong)bi * P.len_b + gid.x, P.r_off_w, rv);\n"
    "}\n"
    "\n"
    "// 3 & 4. Direct Horner, Subproduct Tree, BLS Eval, & Fast Lagrange Interp\n"
    "struct HornerP {\n"
    "    uint len_p; uint m; uint batch; uint p_off_w;\n"
    "    uint x_off_w; uint o_off_w; uint pad0; uint pad1;\n"
    "};\n"
    "kernel void poly_horner_k(\n"
    "    device const uint *poly_b [[buffer(0)]],\n"
    "    device const uint *pts_b [[buffer(1)]],\n"
    "    device uint *out_b [[buffer(2)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(3)]],\n"
    "    constant HornerP &P [[buffer(4)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.m || gid.y >= P.batch) return;\n"
    "    const ulong p = M.p;\n"
    "    ulong x = mod_u64_barrett(load_u64(pts_b, (ulong)gid.y * P.m + gid.x, P.x_off_w), p, M.mu, M.s_m1);\n"
    "    ulong pb = (ulong)gid.y * P.len_p;\n"
    "    ulong acc = mod_u64_barrett(load_u64(poly_b, pb + P.len_p - 1u, P.p_off_w), p, M.mu, M.s_m1);\n"
    "    for (uint i = P.len_p - 1u; i > 0u; i--) {\n"
    "        acc = mul_barrett(acc, x, p, M.mu, M.s_m1, M.sh_hi);\n"
    "        ulong ci = mod_u64_barrett(load_u64(poly_b, pb + i - 1u, P.p_off_w), p, M.mu, M.s_m1);\n"
    "        acc = add_mod(acc, ci, p);\n"
    "    }\n"
    "    store_u64(out_b, (ulong)gid.y * P.m + gid.x, P.o_off_w, acc);\n"
    "}\n"
    "\n"
    "inline uint node_deg(uint m, uint s, uint j) {\n"
    "    uint st = j * s;\n"
    "    if (st >= m) return 0u;\n"
    "    return min(s, m - st);\n"
    "}\n"
    "\n"
    "// Leaf subproduct builder: 1 thread per 32-point block across batch\n"
    "struct TreeLeafP { uint m; uint K; uint batch; uint x_off_w; };\n"
    "kernel void poly_tree_leaf_k(\n"
    "    device const uint *pts_b [[buffer(0)]],\n"
    "    device uint *coeff_b [[buffer(1)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(2)]],\n"
    "    constant TreeLeafP &P [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint n_leaves = P.K >> 5;\n"
    "    if (gid.x >= n_leaves || gid.y >= P.batch) return;\n"
    "    uint j = gid.x;\n"
    "    uint bi = gid.y;\n"
    "    uint d = node_deg(P.m, 32u, j);\n"
    "    ulong dst = (ulong)bi * P.K + (ulong)j * 32ul;\n"
    "    if (d == 0u) {\n"
    "        store_u64(coeff_b, dst, 0u, 1ul);\n"
    "        for (uint k = 1u; k < 32u; k++) store_u64(coeff_b, dst + k, 0u, 0ul);\n"
    "        return;\n"
    "    }\n"
    "    ulong tmp[33];\n"
    "    tmp[0] = 1ul;\n"
    "    const ulong p = M.p;\n"
    "    ulong xbase = (ulong)bi * P.m + (ulong)j * 32ul;\n"
    "    for (uint i = 0u; i < d; i++) {\n"
    "        ulong xi = mod_u64_barrett(load_u64(pts_b, xbase + i, P.x_off_w), p, M.mu, M.s_m1);\n"
    "        tmp[i + 1u] = 1ul;\n"
    "        for (uint k = i; k > 0u; k--) {\n"
    "            ulong pr = mul_barrett(tmp[k], xi, p, M.mu, M.s_m1, M.sh_hi);\n"
    "            tmp[k] = sub_mod(tmp[k - 1u], pr, p);\n"
    "        }\n"
    "        tmp[0] = neg_mod(mul_barrett(tmp[0], xi, p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "    }\n"
    "    for (uint k = 0u; k < 32u; k++) {\n"
    "        ulong v = (k < d) ? tmp[k] : ((k == d) ? 1ul : 0ul);\n"
    "        store_u64(coeff_b, dst + k, 0u, v);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Pack children at level l (size s) into NTT slots of size 2*s\n"
    "struct TreeLvlP {\n"
    "    uint m; uint K; uint s; uint batch;\n"
    "    uint src_lvl_off; uint dst_lvl_off; uint ntt_lvl_off; uint pad;\n"
    "};\n"
    "kernel void poly_tree_pack_up_k(\n"
    "    device const uint *coeff_b [[buffer(0)]],\n"
    "    device uint *ntt_b [[buffer(1)]],\n"
    "    constant TreeLvlP &P [[buffer(2)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    uint s = P.s;\n"
    "    uint s2 = s << 1;\n"
    "    uint n_children = P.K / s;\n"
    "    if (gid.x >= s2 || gid.y >= n_children || gid.z >= P.batch) return;\n"
    "    uint ch = gid.y;\n"
    "    uint d = node_deg(P.m, s, ch);\n"
    "    ulong v = 0ul;\n"
    "    if (d == 0u) {\n"
    "        v = (gid.x == 0u) ? 1ul : 0ul;\n"
    "    } else if (gid.x < d) {\n"
    "        ulong src = (ulong)P.src_lvl_off + (ulong)gid.z * P.K + (ulong)ch * s + gid.x;\n"
    "        v = load_u64(coeff_b, src, 0u);\n"
    "    } else if (gid.x == d) {\n"
    "        v = 1ul;\n"
    "    }\n"
    "    ulong dst = (ulong)P.ntt_lvl_off + ((ulong)gid.z * n_children + ch) * s2 + gid.x;\n"
    "    store_u64(ntt_b, dst, 0u, v);\n"
    "}\n"
    "\n"
    "// Pointwise multiply left & right child NTTs into parent product slot\n"
    "kernel void poly_tree_pw_mul_k(\n"
    "    device const uint *ntt_b [[buffer(0)]],\n"
    "    device uint *prod_b [[buffer(1)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(2)]],\n"
    "    constant TreeLvlP &P [[buffer(3)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    uint s2 = P.s << 1;\n"
    "    uint n_par = P.K / s2;\n"
    "    if (gid.x >= s2 || gid.y >= n_par || gid.z >= P.batch) return;\n"
    "    uint n_ch = n_par << 1;\n"
    "    ulong base_l = (ulong)P.ntt_lvl_off + ((ulong)gid.z * n_ch + 2u * gid.y) * s2 + gid.x;\n"
    "    ulong base_r = base_l + s2;\n"
    "    ulong vl = load_u64(ntt_b, base_l, 0u);\n"
    "    ulong vr = load_u64(ntt_b, base_r, 0u);\n"
    "    ulong pr = mul_mont(vl, vr, M.p, M.p_inv);\n"
    "    ulong dst = ((ulong)gid.z * n_par + gid.y) * s2 + gid.x;\n"
    "    store_u64(prod_b, dst, 0u, pr);\n"
    "}\n"
    "\n"
    "// Finalize parent coefficients from INTT product (subtract wrapped 1 at k=0 when dV == s2)\n"
    "kernel void poly_tree_finish_up_k(\n"
    "    device const uint *prod_b [[buffer(0)]],\n"
    "    device uint *coeff_b [[buffer(1)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(2)]],\n"
    "    constant TreeLvlP &P [[buffer(3)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    uint s2 = P.s << 1;\n"
    "    uint n_par = P.K / s2;\n"
    "    if (gid.x >= s2 || gid.y >= n_par || gid.z >= P.batch) return;\n"
    "    uint dV = node_deg(P.m, s2, gid.y);\n"
    "    ulong v = load_u64(prod_b, ((ulong)gid.z * n_par + gid.y) * s2 + gid.x, 0u);\n"
    "    if (dV == s2 && gid.x == 0u) v = sub_mod(v, 1ul, M.p);\n"
    "    ulong dst = (ulong)P.dst_lvl_off + (ulong)gid.z * P.K + (ulong)gid.y * s2 + gid.x;\n"
    "    store_u64(coeff_b, dst, 0u, v);\n"
    "}\n"
    "\n"
    "// Top-down BLS pointwise: child 2j gets u_hat * ntt_R, child 2j+1 gets u_hat * ntt_L\n"
    "kernel void poly_tree_down_pw_k(\n"
    "    device const uint *u_hat_b [[buffer(0)]],\n"
    "    device const uint *ntt_b [[buffer(1)]],\n"
    "    device uint *w_b [[buffer(2)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(3)]],\n"
    "    constant TreeLvlP &P [[buffer(4)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    uint s2 = P.s << 1;\n"
    "    uint n_par = P.K / s2;\n"
    "    if (gid.x >= s2 || gid.y >= n_par || gid.z >= P.batch) return;\n"
    "    uint n_ch = n_par << 1;\n"
    "    ulong uh = load_u64(u_hat_b, ((ulong)gid.z * n_par + gid.y) * s2 + gid.x, 0u);\n"
    "    ulong base_l = (ulong)P.ntt_lvl_off + ((ulong)gid.z * n_ch + 2u * gid.y) * s2 + gid.x;\n"
    "    ulong base_r = base_l + s2;\n"
    "    ulong nL = load_u64(ntt_b, base_l, 0u);\n"
    "    ulong nR = load_u64(ntt_b, base_r, 0u);\n"
    "    ulong dst_l = ((ulong)gid.z * n_ch + 2u * gid.y) * s2 + gid.x;\n"
    "    store_u64(w_b, dst_l, 0u, mul_mont(uh, nR, M.p, M.p_inv));\n"
    "    store_u64(w_b, dst_l + s2, 0u, mul_mont(uh, nL, M.p, M.p_inv));\n"
    "}\n"
    "\n"
    "// Top-down BLS extract uL[k] = wL[dR + k], uR[k] = wR[dL + k]\n"
    "kernel void poly_tree_down_ext_k(\n"
    "    device const uint *w_b [[buffer(0)]],\n"
    "    device uint *u_out [[buffer(1)]],\n"
    "    constant TreeLvlP &P [[buffer(2)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    uint s = P.s;\n"
    "    uint s2 = s << 1;\n"
    "    uint n_ch = P.K / s;\n"
    "    if (gid.x >= s || gid.y >= n_ch || gid.z >= P.batch) return;\n"
    "    uint ch = gid.y;\n"
    "    uint par = ch >> 1;\n"
    "    uint is_r = ch & 1u;\n"
    "    uint d_me = node_deg(P.m, s, ch);\n"
    "    uint d_sib = node_deg(P.m, s, ch ^ 1u);\n"
    "    ulong v = 0ul;\n"
    "    if (gid.x < d_me) {\n"
    "        uint sh = is_r != 0u ? node_deg(P.m, s, 2u * par) : d_sib;\n"
    "        ulong src = ((ulong)gid.z * n_ch + ch) * s2 + (sh + gid.x);\n"
    "        v = load_u64(w_b, src, 0u);\n"
    "    }\n"
    "    ulong dst = (ulong)gid.z * P.K + (ulong)ch * s + gid.x;\n"
    "    store_u64(u_out, dst, 0u, v);\n"
    "}\n"
    "\n"
    "// Non-recursive 5-level BLS leaf evaluator (32 points/thread)\n"
    "struct TreeLeafEvalP { uint m; uint K; uint batch; uint x_off_w; uint o_off_w; uint pad; };\n"
    "kernel void poly_tree_leaf_eval_k(\n"
    "    device const uint *pts_b [[buffer(0)]],\n"
    "    device const uint *u_in [[buffer(1)]],\n"
    "    device uint *out_b [[buffer(2)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(3)]],\n"
    "    constant TreeLeafEvalP &P [[buffer(4)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint n_leaves = P.K >> 5;\n"
    "    if (gid.x >= n_leaves || gid.y >= P.batch) return;\n"
    "    uint j = gid.x;\n"
    "    uint bi = gid.y;\n"
    "    uint d = node_deg(P.m, 32u, j);\n"
    "    if (d == 0u) return;\n"
    "    const ulong p = M.p;\n"
    "    ulong xbase = (ulong)bi * P.m + (ulong)j * 32ul;\n"
    "    ulong ubase = (ulong)bi * P.K + (ulong)j * 32ul;\n"
    "    // Build 5-level local binary subproduct tree (sizes 1, 2, 4, 8, 16)\n"
    "    // m_lvl[lvl][k]: packed monic polys (omitting leading 1 when deg==sz)\n"
    "    ulong m0[32];\n"
    "    for (uint i = 0u; i < 32u; i++) {\n"
    "        if (i < d) {\n"
    "            ulong xi = mod_u64_barrett(load_u64(pts_b, xbase + i, P.x_off_w), p, M.mu, M.s_m1);\n"
    "            m0[i] = neg_mod(xi, p);\n"
    "        } else {\n"
    "            m0[i] = 1ul;\n"
    "        }\n"
    "    }\n"
    "    ulong m1[32], m2[32], m3[32], m4[32];\n"
    "    // Build levels 1..4 bottom-up (sz = 1, 2, 4, 8 -> parent 2, 4, 8, 16)\n"
    "    for (uint nd = 0u; nd < 16u; nd++) {\n"
    "        uint dL = node_deg(d, 1u, 2u * nd), dR = node_deg(d, 1u, 2u * nd + 1u);\n"
    "        ulong a0 = m0[2u * nd], b0 = m0[2u * nd + 1u];\n"
    "        if (dL == 0u) { m1[2u * nd] = 1ul; m1[2u * nd + 1u] = 0ul; }\n"
    "        else if (dR == 0u) { m1[2u * nd] = a0; m1[2u * nd + 1u] = 1ul; }\n"
    "        else { m1[2u * nd] = mul_barrett(a0, b0, p, M.mu, M.s_m1, M.sh_hi); m1[2u * nd + 1u] = add_mod(a0, b0, p); }\n"
    "    }\n"
    "    // Helper macro-style loops for sizes 2->4, 4->8, 8->16\n"
    "    for (uint lvl = 1u; lvl <= 3u; lvl++) {\n"
    "        uint sz = 1u << lvl;\n"
    "        uint sz2 = sz << 1;\n"
    "        uint npar = 32u >> (lvl + 1u);\n"
    "        thread ulong *src = (lvl == 1u) ? m1 : ((lvl == 2u) ? m2 : m3);\n"
    "        thread ulong *dst = (lvl == 1u) ? m2 : ((lvl == 2u) ? m3 : m4);\n"
    "        for (uint nd = 0u; nd < npar; nd++) {\n"
    "            uint dL = node_deg(d, sz, 2u * nd), dR = node_deg(d, sz, 2u * nd + 1u);\n"
    "            uint dV = dL + dR;\n"
    "            uint ob = nd * sz2;\n"
    "            for (uint k = 0u; k < sz2; k++) dst[ob + k] = 0ul;\n"
    "            if (dV == 0u) { dst[ob] = 1ul; continue; }\n"
    "            uint lb = (2u * nd) * sz, rb = lb + sz;\n"
    "            for (uint i = 0u; i <= dL; i++) {\n"
    "                ulong ai = (i < dL) ? src[lb + i] : 1ul;\n"
    "                for (uint k = 0u; k <= dR; k++) {\n"
    "                    if (i + k >= sz2) continue;\n"
    "                    ulong bk = (k < dR) ? src[rb + k] : 1ul;\n"
    "                    dst[ob + i + k] = add_mod(dst[ob + i + k], mul_barrett(ai, bk, p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    // Top-down 5-level BLS descent (sz2 = 32, 16, 8, 4, 2)\n"
    "    ulong cur[32], nxt[32];\n"
    "    for (uint i = 0u; i < 32u; i++) cur[i] = (i < d) ? load_u64(u_in, ubase + i, 0u) : 0ul;\n"
    "    for (int lvl = 4; lvl >= 0; lvl--) {\n"
    "        uint sz = 1u << (uint)lvl;\n"
    "        uint sz2 = sz << 1;\n"
    "        uint npar = 32u >> ((uint)lvl + 1u);\n"
    "        thread const ulong *ml = (lvl == 4) ? m4 : ((lvl == 3) ? m3 : ((lvl == 2) ? m2 : ((lvl == 1) ? m1 : m0)));\n"
    "        for (uint nd = 0u; nd < npar; nd++) {\n"
    "            uint dL = node_deg(d, sz, 2u * nd), dR = node_deg(d, sz, 2u * nd + 1u);\n"
    "            uint pb = nd * sz2, lb = (2u * nd) * sz, rb = lb + sz;\n"
    "            if (dL == 0u) continue;\n"
    "            if (dR == 0u) {\n"
    "                for (uint k = 0u; k < dL; k++) nxt[lb + k] = cur[pb + k];\n"
    "                continue;\n"
    "            }\n"
    "            for (uint k = 0u; k < dL; k++) {\n"
    "                ulong acc = cur[pb + k]; // r == 0 -> mR[dR] == 1\n"
    "                for (uint r = 1u; r <= dR; r++) {\n"
    "                    ulong mr = ml[rb + dR - r];\n"
    "                    acc = add_mod(acc, mul_barrett(cur[pb + k + r], mr, p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "                }\n"
    "                nxt[lb + k] = acc;\n"
    "            }\n"
    "            for (uint k = 0u; k < dR; k++) {\n"
    "                ulong acc = cur[pb + k]; // r == 0 -> mL[dL] == 1\n"
    "                for (uint r = 1u; r <= dL; r++) {\n"
    "                    ulong mlv = ml[lb + dL - r];\n"
    "                    acc = add_mod(acc, mul_barrett(cur[pb + k + r], mlv, p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "                }\n"
    "                nxt[rb + k] = acc;\n"
    "            }\n"
    "        }\n"
    "        for (uint i = 0u; i < d; i++) cur[i] = nxt[i];\n"
    "    }\n"
    "    ulong obase = (ulong)bi * P.m + (ulong)j * 32ul;\n"
    "    for (uint i = 0u; i < d; i++) store_u64(out_b, obase + i, P.o_off_w, cur[i]);\n"
    "}\n"
    "\n"
    "// Root prep helpers for Eval and Interp\n"
    "struct RootPrepP {\n"
    "    uint m; uint K; uint batch; uint root_lvl_off;\n"
    "    uint len_p; uint p_off_w; uint pad0; uint pad1;\n"
    "};\n"
    "kernel void poly_root_extract_k(\n"
    "    device const uint *coeff_b [[buffer(0)]],\n"
    "    device uint *m_root [[buffer(1)]],\n"
    "    device uint *rev_m [[buffer(2)]],\n"
    "    device uint *mder [[buffer(3)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(4)]],\n"
    "    constant RootPrepP &P [[buffer(5)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x > P.m || gid.y >= P.batch) return;\n"
    "    uint bi = gid.y;\n"
    "    uint i = gid.x;\n"
    "    ulong mv = (i < P.m) ? load_u64(coeff_b, (ulong)P.root_lvl_off + (ulong)bi * P.K + i, 0u) : 1ul;\n"
    "    store_u64(m_root, (ulong)bi * (P.m + 1u) + i, 0u, mv);\n"
    "    store_u64(rev_m, (ulong)bi * (P.m + 1u) + (P.m - i), 0u, mv);\n"
    "    if (i > 0u) {\n"
    "        ulong kmod = mod_u64_barrett((ulong)i, M.p, M.mu, M.s_m1);\n"
    "        ulong dv = mul_barrett(mv, kmod, M.p, M.mu, M.s_m1, M.sh_hi);\n"
    "        store_u64(mder, (ulong)bi * P.m + (i - 1u), 0u, dv);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct RevCopyP { uint m; uint batch; uint src_stride; uint dst_stride; uint src_off_w; uint pad; };\n"
    "kernel void poly_rev_copy_k(\n"
    "    device const uint *src_b [[buffer(0)]],\n"
    "    device uint *dst_b [[buffer(1)]],\n"
    "    constant RevCopyP &P [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.m || gid.y >= P.batch) return;\n"
    "    ulong v = load_u64(src_b, (ulong)gid.y * P.src_stride + (P.m - 1u - gid.x), P.src_off_w);\n"
    "    store_u64(dst_b, (ulong)gid.y * P.dst_stride + gid.x, 0u, v);\n"
    "}\n"
    "\n"
    "struct PadCopyP {\n"
    "    uint src_len; uint dst_len; uint src_stride; uint dst_stride;\n"
    "    uint src_start; uint batch; uint src_off_w; uint dst_off_w;\n"
    "};\n"
    "kernel void poly_pad_copy_k(\n"
    "    device const uint *src_b [[buffer(0)]],\n"
    "    device uint *dst_b [[buffer(1)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(2)]],\n"
    "    constant PadCopyP &P [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.dst_len || gid.y >= P.batch) return;\n"
    "    ulong v = 0ul;\n"
    "    if (gid.x < P.src_len) {\n"
    "        v = mod_u64_barrett(load_u64(src_b, (ulong)gid.y * P.src_stride + P.src_start + gid.x, P.src_off_w), M.p, M.mu, M.s_m1);\n"
    "    }\n"
    "    store_u64(dst_b, (ulong)gid.y * P.dst_stride + gid.x, P.dst_off_w, v);\n"
    "}\n"
    "\n"
    "// Block-wise Montgomery batch inversion + duplicate check (32 pts/thread)\n"
    "struct WeightsP { uint n; uint batch; uint y_off_w; uint pad; };\n"
    "kernel void poly_interp_weights_k(\n"
    "    device const uint *dvals_b [[buffer(0)]],\n"
    "    device const uint *y_b [[buffer(1)]],\n"
    "    device uint *w_b [[buffer(2)]],\n"
    "    device atomic_uint *stat_b [[buffer(3)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(4)]],\n"
    "    constant WeightsP &P [[buffer(5)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint n_blk = (P.n + 31u) >> 5;\n"
    "    if (gid.x >= n_blk || gid.y >= P.batch) return;\n"
    "    uint i0 = gid.x * 32u;\n"
    "    uint cnt = min(32u, P.n - i0);\n"
    "    ulong base = (ulong)gid.y * P.n + i0;\n"
    "    ulong dv[32], pref[32];\n"
    "    ulong acc = 1ul;\n"
    "    const ulong p = M.p;\n"
    "    for (uint k = 0u; k < cnt; k++) {\n"
    "        ulong d = load_u64(dvals_b, base + k, 0u);\n"
    "        if (d == 0ul) {\n"
    "            atomic_fetch_or_explicit(stat_b, 2u, memory_order_relaxed);\n"
    "            for (uint t = 0u; t < cnt; t++) store_u64(w_b, base + t, 0u, 0ul);\n"
    "            return;\n"
    "        }\n"
    "        dv[k] = d;\n"
    "        pref[k] = acc;\n"
    "        acc = mul_barrett(acc, d, p, M.mu, M.s_m1, M.sh_hi);\n"
    "    }\n"
    "    ulong inv_all = inv_mod(acc, M);\n"
    "    for (int k = (int)cnt - 1; k >= 0; k--) {\n"
    "        ulong inv_k = mul_barrett(inv_all, pref[k], p, M.mu, M.s_m1, M.sh_hi);\n"
    "        inv_all = mul_barrett(inv_all, dv[k], p, M.mu, M.s_m1, M.sh_hi);\n"
    "        ulong yk = mod_u64_barrett(load_u64(y_b, base + (uint)k, P.y_off_w), p, M.mu, M.s_m1);\n"
    "        store_u64(w_b, base + (uint)k, 0u, mul_barrett(yk, inv_k, p, M.mu, M.s_m1, M.sh_hi));\n"
    "    }\n"
    "}\n"
    "\n"
    "// Non-recursive 5-level Lagrange leaf combine (32 pts/thread)\n"
    "kernel void poly_interp_leaf_k(\n"
    "    device const uint *pts_b [[buffer(0)]],\n"
    "    device const uint *w_b [[buffer(1)]],\n"
    "    device uint *r_out [[buffer(2)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(3)]],\n"
    "    constant TreeLeafP &P [[buffer(4)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint n_leaves = P.K >> 5;\n"
    "    if (gid.x >= n_leaves || gid.y >= P.batch) return;\n"
    "    uint j = gid.x;\n"
    "    uint bi = gid.y;\n"
    "    uint d = node_deg(P.m, 32u, j);\n"
    "    ulong dst = (ulong)bi * P.K + (ulong)j * 32ul;\n"
    "    if (d == 0u) {\n"
    "        for (uint k = 0u; k < 32u; k++) store_u64(r_out, dst + k, 0u, 0ul);\n"
    "        return;\n"
    "    }\n"
    "    const ulong p = M.p;\n"
    "    ulong base = (ulong)bi * P.m + (ulong)j * 32ul;\n"
    "    ulong m_cur[32], m_nxt[32], r_cur[32], r_nxt[32];\n"
    "    for (uint i = 0u; i < 32u; i++) {\n"
    "        if (i < d) {\n"
    "            ulong xi = mod_u64_barrett(load_u64(pts_b, base + i, P.x_off_w), p, M.mu, M.s_m1);\n"
    "            m_cur[i] = neg_mod(xi, p);\n"
    "            r_cur[i] = load_u64(w_b, base + i, 0u);\n"
    "        } else {\n"
    "            m_cur[i] = 1ul;\n"
    "            r_cur[i] = 0ul;\n"
    "        }\n"
    "    }\n"
    "    for (uint lvl = 0u; lvl < 5u; lvl++) {\n"
    "        uint sz = 1u << lvl;\n"
    "        uint sz2 = sz << 1;\n"
    "        uint npar = 32u >> (lvl + 1u);\n"
    "        for (uint nd = 0u; nd < npar; nd++) {\n"
    "            uint dL = node_deg(d, sz, 2u * nd), dR = node_deg(d, sz, 2u * nd + 1u);\n"
    "            uint dV = dL + dR;\n"
    "            uint ob = nd * sz2, lb = (2u * nd) * sz, rb = lb + sz;\n"
    "            for (uint k = 0u; k < sz2; k++) { m_nxt[ob + k] = 0ul; r_nxt[ob + k] = 0ul; }\n"
    "            if (dV == 0u) { m_nxt[ob] = 1ul; continue; }\n"
    "            if (dR == 0u) {\n"
    "                for (uint k = 0u; k < dL; k++) { m_nxt[ob + k] = m_cur[lb + k]; r_nxt[ob + k] = r_cur[lb + k]; }\n"
    "                if (dL < sz2) m_nxt[ob + dL] = 1ul;\n"
    "                continue;\n"
    "            }\n"
    "            for (uint i = 0u; i <= dL; i++) {\n"
    "                ulong mli = (i < dL) ? m_cur[lb + i] : 1ul;\n"
    "                for (uint k = 0u; k <= dR; k++) {\n"
    "                    if (i + k >= sz2) continue;\n"
    "                    ulong mrk = (k < dR) ? m_cur[rb + k] : 1ul;\n"
    "                    m_nxt[ob + i + k] = add_mod(m_nxt[ob + i + k], mul_barrett(mli, mrk, p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "                }\n"
    "            }\n"
    "            for (uint i = 0u; i < dL; i++) {\n"
    "                ulong rli = r_cur[lb + i];\n"
    "                for (uint k = 0u; k <= dR; k++) {\n"
    "                    ulong mrk = (k < dR) ? m_cur[rb + k] : 1ul;\n"
    "                    r_nxt[ob + i + k] = add_mod(r_nxt[ob + i + k], mul_barrett(rli, mrk, p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "                }\n"
    "            }\n"
    "            for (uint i = 0u; i < dR; i++) {\n"
    "                ulong rri = r_cur[rb + i];\n"
    "                for (uint k = 0u; k <= dL; k++) {\n"
    "                    ulong mlk = (k < dL) ? m_cur[lb + k] : 1ul;\n"
    "                    r_nxt[ob + i + k] = add_mod(r_nxt[ob + i + k], mul_barrett(rri, mlk, p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (uint i = 0u; i < 32u; i++) { m_cur[i] = m_nxt[i]; r_cur[i] = r_nxt[i]; }\n"
    "    }\n"
    "    for (uint k = 0u; k < 32u; k++) {\n"
    "        store_u64(r_out, dst + k, 0u, k < d ? r_cur[k] : 0ul);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Pack R_L and R_R at level l into size-2s NTT slots\n"
    "kernel void poly_interp_pack_k(\n"
    "    device const uint *r_in [[buffer(0)]],\n"
    "    device uint *r_ntt [[buffer(1)]],\n"
    "    constant TreeLvlP &P [[buffer(2)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    uint s = P.s;\n"
    "    uint s2 = s << 1;\n"
    "    uint n_ch = P.K / s;\n"
    "    if (gid.x >= s2 || gid.y >= n_ch || gid.z >= P.batch) return;\n"
    "    uint d = node_deg(P.m, s, gid.y);\n"
    "    ulong v = (gid.x < d) ? load_u64(r_in, (ulong)gid.z * P.K + (ulong)gid.y * s + gid.x, 0u) : 0ul;\n"
    "    store_u64(r_ntt, ((ulong)gid.z * n_ch + gid.y) * s2 + gid.x, 0u, v);\n"
    "}\n"
    "\n"
    "// Pointwise R_L * M_R + R_R * M_L\n"
    "kernel void poly_interp_pw_k(\n"
    "    device const uint *r_ntt [[buffer(0)]],\n"
    "    device const uint *m_ntt [[buffer(1)]],\n"
    "    device uint *par_b [[buffer(2)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(3)]],\n"
    "    constant TreeLvlP &P [[buffer(4)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    uint s2 = P.s << 1;\n"
    "    uint n_par = P.K / s2;\n"
    "    if (gid.x >= s2 || gid.y >= n_par || gid.z >= P.batch) return;\n"
    "    uint n_ch = n_par << 1;\n"
    "    ulong rb = ((ulong)gid.z * n_ch + 2u * gid.y) * s2 + gid.x;\n"
    "    ulong mb = (ulong)P.ntt_lvl_off + rb;\n"
    "    ulong rL = load_u64(r_ntt, rb, 0u);\n"
    "    ulong rR = load_u64(r_ntt, rb + s2, 0u);\n"
    "    ulong mL = load_u64(m_ntt, mb, 0u);\n"
    "    ulong mR = load_u64(m_ntt, mb + s2, 0u);\n"
    "    ulong a0 = mul_mont(rL, mR, M.p, M.p_inv);\n"
    "    ulong a1 = mul_mont(rR, mL, M.p, M.p_inv);\n"
    "    store_u64(par_b, ((ulong)gid.z * n_par + gid.y) * s2 + gid.x, 0u, add_mod(a0, a1, M.p));\n"
    "}\n"
    "\n"
    "// Direct small Lagrange interpolation (n <= 32, 1 thread per batch item)\n"
    "struct InterpSmallP { uint n; uint batch; uint x_off_w; uint y_off_w; uint o_off_w; uint pad; };\n"
    "kernel void poly_interp_small_k(\n"
    "    device const uint *x_b [[buffer(0)]],\n"
    "    device const uint *y_b [[buffer(1)]],\n"
    "    device uint *o_b [[buffer(2)]],\n"
    "    device atomic_uint *stat_b [[buffer(3)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(4)]],\n"
    "    constant InterpSmallP &P [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.batch) return;\n"
    "    const ulong p = M.p;\n"
    "    ulong base = (ulong)gid * P.n;\n"
    "    if (P.n == 1u) {\n"
    "        ulong y0 = mod_u64_barrett(load_u64(y_b, base, P.y_off_w), p, M.mu, M.s_m1);\n"
    "        store_u64(o_b, base, P.o_off_w, y0);\n"
    "        return;\n"
    "    }\n"
    "    ulong xs[32], ys[32], mp[33], out[32];\n"
    "    for (uint i = 0u; i < P.n; i++) {\n"
    "        xs[i] = mod_u64_barrett(load_u64(x_b, base + i, P.x_off_w), p, M.mu, M.s_m1);\n"
    "        ys[i] = mod_u64_barrett(load_u64(y_b, base + i, P.y_off_w), p, M.mu, M.s_m1);\n"
    "        for (uint j = 0u; j < i; j++) {\n"
    "            if (xs[i] == xs[j]) {\n"
    "                atomic_fetch_or_explicit(stat_b, 2u, memory_order_relaxed);\n"
    "                for (uint k = 0u; k < P.n; k++) store_u64(o_b, base + k, P.o_off_w, 0ul);\n"
    "                return;\n"
    "            }\n"
    "        }\n"
    "        out[i] = 0ul;\n"
    "    }\n"
    "    mp[0] = 1ul;\n"
    "    for (uint i = 0u; i < P.n; i++) {\n"
    "        mp[i + 1u] = 1ul;\n"
    "        for (uint k = i; k > 0u; k--) {\n"
    "            mp[k] = sub_mod(mp[k - 1u], mul_barrett(mp[k], xs[i], p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "        }\n"
    "        mp[0] = neg_mod(mul_barrett(mp[0], xs[i], p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "    }\n"
    "    for (uint i = 0u; i < P.n; i++) {\n"
    "        // Synthetic division of mp by (x - xs[i]) gives Lagrange basis L_i(x)\n"
    "        ulong q[32];\n"
    "        q[P.n - 1u] = 1ul;\n"
    "        for (int k = (int)P.n - 2; k >= 0; k--) {\n"
    "            q[k] = add_mod(mp[k + 1], mul_barrett(q[k + 1], xs[i], p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "        }\n"
    "        ulong denom = 0ul;\n"
    "        for (int k = (int)P.n - 1; k >= 0; k--) {\n"
    "            denom = add_mod(mul_barrett(denom, xs[i], p, M.mu, M.s_m1, M.sh_hi), q[k], p);\n"
    "        }\n"
    "        ulong sc = mul_barrett(ys[i], inv_mod(denom, M), p, M.mu, M.s_m1, M.sh_hi);\n"
    "        for (uint k = 0u; k < P.n; k++) {\n"
    "            out[k] = add_mod(out[k], mul_barrett(q[k], sc, p, M.mu, M.s_m1, M.sh_hi), p);\n"
    "        }\n"
    "    }\n"
    "    for (uint k = 0u; k < P.n; k++) store_u64(o_b, base + k, P.o_off_w, out[k]);\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Shader Source — Part 3: Batched Extended GCD & 48-Bit Aberth Roots
// ---------------------------------------------------------------------------

static const char kPolyMslPart3[] =
    "\n"
    "// 5A. Simdgroup-32 TG-SRAM Montgomery Division-Free Extended GCD (L <= 256)\n"
    "struct GcdP {\n"
    "    uint len_a; uint len_b; uint lg; uint cap;\n"
    "    uint batch; uint want_u; uint want_v; uint pairs_per_tg;\n"
    "    uint a_off_w; uint b_off_w; uint g_off_w; uint u_off_w;\n"
    "    uint v_off_w; uint pad0; uint pad1; uint pad2;\n"
    "};\n"
    "kernel void poly_gcd_sg32_k(\n"
    "    device const uint *a_b [[buffer(0)]],\n"
    "    device const uint *b_b [[buffer(1)]],\n"
    "    device uint *g_b [[buffer(2)]],\n"
    "    device uint *u_b [[buffer(3)]],\n"
    "    device uint *v_b [[buffer(4)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(5)]],\n"
    "    constant GcdP &P [[buffer(6)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint bi = tgid * P.pairs_per_tg + sgid;\n"
    "    if (bi >= P.batch) return;\n"
    "    const uint cap = P.cap;\n"
    "    const bool want_u = (P.want_u != 0u);\n"
    "    const bool want_v = (P.want_v != 0u);\n"
    "    const uint n_arr = want_v ? 6u : (want_u ? 4u : 2u);\n"
    "    threadgroup ulong *base_sm = sm + (ulong)sgid * n_arr * cap;\n"
    "    threadgroup ulong *r0 = base_sm;\n"
    "    threadgroup ulong *r1 = base_sm + cap;\n"
    "    threadgroup ulong *u0 = want_u ? (base_sm + 2u * cap) : base_sm;\n"
    "    threadgroup ulong *u1 = want_u ? (base_sm + 3u * cap) : base_sm;\n"
    "    threadgroup ulong *v0 = want_v ? (base_sm + 4u * cap) : base_sm;\n"
    "    threadgroup ulong *v1 = want_v ? (base_sm + 5u * cap) : base_sm;\n"
    "    const ulong p = M.p;\n"
    "    const ulong pinv = M.p_inv;\n"
    "\n"
    "    uint hi0 = 0u, hi1 = 0u;\n"
    "    for (uint i = sgl; i < cap; i += 32u) {\n"
    "        ulong va = (i < P.len_a) ? mod_u64_barrett(load_u64(a_b, (ulong)bi * P.len_a + i, P.a_off_w), p, M.mu, M.s_m1) : 0ul;\n"
    "        ulong vb = (i < P.len_b) ? mod_u64_barrett(load_u64(b_b, (ulong)bi * P.len_b + i, P.b_off_w), p, M.mu, M.s_m1) : 0ul;\n"
    "        r0[i] = va;\n"
    "        r1[i] = vb;\n"
    "        if (va != 0ul) hi0 = i + 1u;\n"
    "        if (vb != 0ul) hi1 = i + 1u;\n"
    "        if (want_u) { u0[i] = (i == 0u) ? 1ul : 0ul; u1[i] = 0ul; }\n"
    "        if (want_v) { v0[i] = 0ul; v1[i] = (i == 0u) ? 1ul : 0ul; }\n"
    "    }\n"
    "    uint l0 = simd_max(hi0);\n"
    "    uint l1 = simd_max(hi1);\n"
    "    uint lu0 = 1u, lu1 = 0u, lv0 = 0u, lv1 = 1u;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    while (l1 > 0u) {\n"
    "        if (l0 < l1) {\n"
    "            threadgroup ulong *tp;\n"
    "            uint tl;\n"
    "            tp = r0; r0 = r1; r1 = tp; tl = l0; l0 = l1; l1 = tl;\n"
    "            if (want_u) { tp = u0; u0 = u1; u1 = tp; tl = lu0; lu0 = lu1; lu1 = tl; }\n"
    "            if (want_v) { tp = v0; v0 = v1; v1 = tp; tl = lv0; lv0 = lv1; lv1 = tl; }\n"
    "            continue;\n"
    "        }\n"
    "        ulong lc0_raw = (sgl == 0u) ? r0[l0 - 1u] : 0ul;\n"
    "        ulong lc1_raw = (sgl == 0u) ? r1[l1 - 1u] : 0ul;\n"
    "        ulong lc0 = (ulong)simd_broadcast((uint)lc0_raw, 0u) | ((ulong)simd_broadcast((uint)(lc0_raw >> 32), 0u) << 32);\n"
    "        ulong lc1 = (ulong)simd_broadcast((uint)lc1_raw, 0u) | ((ulong)simd_broadcast((uint)(lc1_raw >> 32), 0u) << 32);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint sh = l0 - l1;\n"
    "        uint n_hi = 0u;\n"
    "        for (uint i = sgl; i < l0; i += 32u) {\n"
    "            ulong a0 = mul_mont(r0[i], lc1, p, pinv);\n"
    "            ulong rv = a0;\n"
    "            if (i >= sh) {\n"
    "                ulong a1 = mul_mont(r1[i - sh], lc0, p, pinv);\n"
    "                rv = sub_mod(a0, a1, p);\n"
    "            }\n"
    "            r0[i] = rv;\n"
    "            if (rv != 0ul) n_hi = i + 1u;\n"
    "        }\n"
    "        l0 = simd_max(n_hi);\n"
    "        if (want_u) {\n"
    "            uint nu = (lu1 > 0u && lu1 + sh > lu0) ? min(lu1 + sh, cap) : lu0;\n"
    "            uint u_hi = 0u;\n"
    "            for (uint i = sgl; i < nu; i += 32u) {\n"
    "                ulong a0 = (i < lu0) ? mul_mont(u0[i], lc1, p, pinv) : 0ul;\n"
    "                ulong a1 = (i >= sh && (i - sh) < lu1) ? mul_mont(u1[i - sh], lc0, p, pinv) : 0ul;\n"
    "                ulong uv = sub_mod(a0, a1, p);\n"
    "                u0[i] = uv;\n"
    "                if (uv != 0ul) u_hi = i + 1u;\n"
    "            }\n"
    "            lu0 = simd_max(u_hi);\n"
    "        }\n"
    "        if (want_v) {\n"
    "            uint nv = (lv1 > 0u && lv1 + sh > lv0) ? min(lv1 + sh, cap) : lv0;\n"
    "            uint v_hi = 0u;\n"
    "            for (uint i = sgl; i < nv; i += 32u) {\n"
    "                ulong a0 = (i < lv0) ? mul_mont(v0[i], lc1, p, pinv) : 0ul;\n"
    "                ulong a1 = (i >= sh && (i - sh) < lv1) ? mul_mont(v1[i - sh], lc0, p, pinv) : 0ul;\n"
    "                ulong vv = sub_mod(a0, a1, p);\n"
    "                v0[i] = vv;\n"
    "                if (vv != 0ul) v_hi = i + 1u;\n"
    "            }\n"
    "            lv0 = simd_max(v_hi);\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    ulong inv_lc = 0ul;\n"
    "    if (l0 > 0u) {\n"
    "        ulong iv = (sgl == 0u) ? inv_mod(r0[l0 - 1u], M) : 0ul;\n"
    "        uint ilo = simd_broadcast((uint)iv, 0u);\n"
    "        uint ihi = simd_broadcast((uint)(iv >> 32), 0u);\n"
    "        inv_lc = (ulong)ilo | ((ulong)ihi << 32);\n"
    "    }\n"
    "    for (uint i = sgl; i < P.lg; i += 32u) {\n"
    "        ulong gv = (i < l0) ? mul_barrett(r0[i], inv_lc, p, M.mu, M.s_m1, M.sh_hi) : 0ul;\n"
    "        store_u64(g_b, (ulong)bi * P.lg + i, P.g_off_w, gv);\n"
    "    }\n"
    "    if (want_u) {\n"
    "        for (uint i = sgl; i < P.len_b; i += 32u) {\n"
    "            ulong uv = (l0 > 0u && i < lu0) ? mul_barrett(u0[i], inv_lc, p, M.mu, M.s_m1, M.sh_hi) : 0ul;\n"
    "            store_u64(u_b, (ulong)bi * P.len_b + i, P.u_off_w, uv);\n"
    "        }\n"
    "    }\n"
    "    if (want_v) {\n"
    "        for (uint i = sgl; i < P.len_a; i += 32u) {\n"
    "            ulong vv = (l0 > 0u && i < lv0) ? mul_barrett(v0[i], inv_lc, p, M.mu, M.s_m1, M.sh_hi) : 0ul;\n"
    "            store_u64(v_b, (ulong)bi * P.len_a + i, P.v_off_w, vv);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 5B. Threadgroup-SRAM Montgomery Division-Free Extended GCD (L <= 1024)\n"
    "// Supports 128 or 256 threads/TG; uses dynamic TG SRAM (up to 32 KiB)\n"
    "kernel void poly_gcd_tg_k(\n"
    "    device const uint *a_b [[buffer(0)]],\n"
    "    device const uint *b_b [[buffer(1)]],\n"
    "    device uint *g_b [[buffer(2)]],\n"
    "    device uint *u_b [[buffer(3)]],\n"
    "    device uint *v_b [[buffer(4)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(5)]],\n"
    "    constant GcdP &P [[buffer(6)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint bi = tgid;\n"
    "    if (bi >= P.batch) return;\n"
    "    const uint tg = P.pairs_per_tg; // holds tg_sz (128 or 256)\n"
    "    const uint n_sg = tg >> 5;\n"
    "    const uint cap = P.cap;\n"
    "    const bool want_u = (P.want_u != 0u);\n"
    "    const bool want_v = (P.want_v != 0u);\n"
    "    threadgroup uint sg_hi[8];\n"
    "    threadgroup ulong tg_inv;\n"
    "    threadgroup ulong tg_lc0;\n"
    "    threadgroup ulong tg_lc1;\n"
    "    threadgroup ulong *r0 = sm;\n"
    "    threadgroup ulong *r1 = sm + cap;\n"
    "    threadgroup ulong *u0 = want_u ? (sm + 2u * cap) : sm;\n"
    "    threadgroup ulong *u1 = want_u ? (sm + 3u * cap) : sm;\n"
    "    threadgroup ulong *v0 = want_v ? (sm + 4u * cap) : sm;\n"
    "    threadgroup ulong *v1 = want_v ? (sm + 5u * cap) : sm;\n"
    "    const ulong p = M.p;\n"
    "    const ulong pinv = M.p_inv;\n"
    "\n"
    "    uint hi0 = 0u, hi1 = 0u;\n"
    "    for (uint i = tid; i < cap; i += tg) {\n"
    "        ulong va = (i < P.len_a) ? mod_u64_barrett(load_u64(a_b, (ulong)bi * P.len_a + i, P.a_off_w), p, M.mu, M.s_m1) : 0ul;\n"
    "        ulong vb = (i < P.len_b) ? mod_u64_barrett(load_u64(b_b, (ulong)bi * P.len_b + i, P.b_off_w), p, M.mu, M.s_m1) : 0ul;\n"
    "        r0[i] = va;\n"
    "        r1[i] = vb;\n"
    "        if (va != 0ul) hi0 = i + 1u;\n"
    "        if (vb != 0ul) hi1 = i + 1u;\n"
    "        if (want_u) { u0[i] = (i == 0u) ? 1ul : 0ul; u1[i] = 0ul; }\n"
    "        if (want_v) { v0[i] = 0ul; v1[i] = (i == 0u) ? 1ul : 0ul; }\n"
    "    }\n"
    "    uint m0 = simd_max(hi0);\n"
    "    if (sgl == 0u) sg_hi[sgid] = m0;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint l0 = 0u;\n"
    "    for (uint s = 0u; s < n_sg; s++) l0 = max(l0, sg_hi[s]);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint m1 = simd_max(hi1);\n"
    "    if (sgl == 0u) sg_hi[sgid] = m1;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint l1 = 0u;\n"
    "    for (uint s = 0u; s < n_sg; s++) l1 = max(l1, sg_hi[s]);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint lu0 = 1u, lu1 = 0u, lv0 = 0u, lv1 = 1u;\n"
    "\n"
    "    while (l1 > 0u) {\n"
    "        if (l0 < l1) {\n"
    "            threadgroup ulong *tp;\n"
    "            uint tl;\n"
    "            tp = r0; r0 = r1; r1 = tp; tl = l0; l0 = l1; l1 = tl;\n"
    "            if (want_u) { tp = u0; u0 = u1; u1 = tp; tl = lu0; lu0 = lu1; lu1 = tl; }\n"
    "            if (want_v) { tp = v0; v0 = v1; v1 = tp; tl = lv0; lv0 = lv1; lv1 = tl; }\n"
    "            continue;\n"
    "        }\n"
    "        if (tid == 0u) { tg_lc0 = r0[l0 - 1u]; tg_lc1 = r1[l1 - 1u]; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ulong lc0 = tg_lc0;\n"
    "        ulong lc1 = tg_lc1;\n"
    "        uint sh = l0 - l1;\n"
    "        uint n_hi = 0u;\n"
    "        for (uint i = tid; i < l0; i += tg) {\n"
    "            ulong a0 = mul_mont(r0[i], lc1, p, pinv);\n"
    "            ulong rv = a0;\n"
    "            if (i >= sh) {\n"
    "                ulong a1 = mul_mont(r1[i - sh], lc0, p, pinv);\n"
    "                rv = sub_mod(a0, a1, p);\n"
    "            }\n"
    "            r0[i] = rv;\n"
    "            if (rv != 0ul) n_hi = i + 1u;\n"
    "        }\n"
    "        uint smax = simd_max(n_hi);\n"
    "        if (sgl == 0u) sg_hi[sgid] = smax;\n"
    "        if (want_u) {\n"
    "            uint nu = (lu1 > 0u && lu1 + sh > lu0) ? min(lu1 + sh, cap) : lu0;\n"
    "            for (uint i = tid; i < nu; i += tg) {\n"
    "                ulong a0 = (i < lu0) ? mul_mont(u0[i], lc1, p, pinv) : 0ul;\n"
    "                ulong a1 = (i >= sh && (i - sh) < lu1) ? mul_mont(u1[i - sh], lc0, p, pinv) : 0ul;\n"
    "                u0[i] = sub_mod(a0, a1, p);\n"
    "            }\n"
    "            lu0 = nu;\n"
    "        }\n"
    "        if (want_v) {\n"
    "            uint nv = (lv1 > 0u && lv1 + sh > lv0) ? min(lv1 + sh, cap) : lv0;\n"
    "            for (uint i = tid; i < nv; i += tg) {\n"
    "                ulong a0 = (i < lv0) ? mul_mont(v0[i], lc1, p, pinv) : 0ul;\n"
    "                ulong a1 = (i >= sh && (i - sh) < lv1) ? mul_mont(v1[i - sh], lc0, p, pinv) : 0ul;\n"
    "                v0[i] = sub_mod(a0, a1, p);\n"
    "            }\n"
    "            lv0 = nv;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint nl0 = 0u;\n"
    "        for (uint s = 0u; s < n_sg; s++) nl0 = max(nl0, sg_hi[s]);\n"
    "        l0 = nl0;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    if (tid == 0u) tg_inv = (l0 > 0u) ? inv_mod(r0[l0 - 1u], M) : 0ul;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    ulong inv_lc = tg_inv;\n"
    "    for (uint i = tid; i < P.lg; i += tg) {\n"
    "        ulong gv = (i < l0) ? mul_barrett(r0[i], inv_lc, p, M.mu, M.s_m1, M.sh_hi) : 0ul;\n"
    "        store_u64(g_b, (ulong)bi * P.lg + i, P.g_off_w, gv);\n"
    "    }\n"
    "    if (want_u) {\n"
    "        for (uint i = tid; i < P.len_b; i += tg) {\n"
    "            ulong uv = (l0 > 0u && i < lu0) ? mul_barrett(u0[i], inv_lc, p, M.mu, M.s_m1, M.sh_hi) : 0ul;\n"
    "            store_u64(u_b, (ulong)bi * P.len_b + i, P.u_off_w, uv);\n"
    "        }\n"
    "    }\n"
    "    if (want_v) {\n"
    "        for (uint i = tid; i < P.len_a; i += tg) {\n"
    "            ulong vv = (l0 > 0u && i < lv0) ? mul_barrett(v0[i], inv_lc, p, M.mu, M.s_m1, M.sh_hi) : 0ul;\n"
    "            store_u64(v_b, (ulong)bi * P.len_a + i, P.v_off_w, vv);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 5C. Device-Scratch Montgomery Division-Free Extended GCD (L > 1024)\n"
    "kernel void poly_gcd_dev_k(\n"
    "    device const uint *a_b [[buffer(0)]],\n"
    "    device const uint *b_b [[buffer(1)]],\n"
    "    device uint *g_b [[buffer(2)]],\n"
    "    device uint *u_b [[buffer(3)]],\n"
    "    device uint *v_b [[buffer(4)]],\n"
    "    device ulong *ws [[buffer(5)]],\n"
    "    constant PolyPrimeMeta &M [[buffer(6)]],\n"
    "    constant GcdP &P [[buffer(7)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint bi = tgid;\n"
    "    if (bi >= P.batch) return;\n"
    "    const uint cap = P.cap;\n"
    "    const bool want_u = (P.want_u != 0u);\n"
    "    const bool want_v = (P.want_v != 0u);\n"
    "    const uint n_arr = want_v ? 6u : (want_u ? 4u : 2u);\n"
    "    device ulong *base_ws = ws + (ulong)bi * n_arr * cap;\n"
    "    device ulong *r0 = base_ws;\n"
    "    device ulong *r1 = base_ws + cap;\n"
    "    device ulong *u0 = want_u ? (base_ws + 2u * cap) : base_ws;\n"
    "    device ulong *u1 = want_u ? (base_ws + 3u * cap) : base_ws;\n"
    "    device ulong *v0 = want_v ? (base_ws + 4u * cap) : base_ws;\n"
    "    device ulong *v1 = want_v ? (base_ws + 5u * cap) : base_ws;\n"
    "    threadgroup uint sg_hi[8];\n"
    "    threadgroup ulong tg_inv;\n"
    "    threadgroup ulong tg_lc0;\n"
    "    threadgroup ulong tg_lc1;\n"
    "    const ulong p = M.p;\n"
    "    const ulong pinv = M.p_inv;\n"
    "\n"
    "    uint hi0 = 0u, hi1 = 0u;\n"
    "    for (uint i = tid; i < cap; i += 256u) {\n"
    "        ulong va = (i < P.len_a) ? mod_u64_barrett(load_u64(a_b, (ulong)bi * P.len_a + i, P.a_off_w), p, M.mu, M.s_m1) : 0ul;\n"
    "        ulong vb = (i < P.len_b) ? mod_u64_barrett(load_u64(b_b, (ulong)bi * P.len_b + i, P.b_off_w), p, M.mu, M.s_m1) : 0ul;\n"
    "        r0[i] = va;\n"
    "        r1[i] = vb;\n"
    "        if (va != 0ul) hi0 = i + 1u;\n"
    "        if (vb != 0ul) hi1 = i + 1u;\n"
    "        if (want_u) { u0[i] = (i == 0u) ? 1ul : 0ul; u1[i] = 0ul; }\n"
    "        if (want_v) { v0[i] = 0ul; v1[i] = (i == 0u) ? 1ul : 0ul; }\n"
    "    }\n"
    "    uint m0 = simd_max(hi0);\n"
    "    if (sgl == 0u) sg_hi[sgid] = m0;\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    uint l0 = 0u;\n"
    "    for (uint s = 0u; s < 8u; s++) l0 = max(l0, sg_hi[s]);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint m1 = simd_max(hi1);\n"
    "    if (sgl == 0u) sg_hi[sgid] = m1;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint l1 = 0u;\n"
    "    for (uint s = 0u; s < 8u; s++) l1 = max(l1, sg_hi[s]);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint lu0 = 1u, lu1 = 0u, lv0 = 0u, lv1 = 1u;\n"
    "\n"
    "    while (l1 > 0u) {\n"
    "        if (l0 < l1) {\n"
    "            device ulong *tp;\n"
    "            uint tl;\n"
    "            tp = r0; r0 = r1; r1 = tp; tl = l0; l0 = l1; l1 = tl;\n"
    "            if (want_u) { tp = u0; u0 = u1; u1 = tp; tl = lu0; lu0 = lu1; lu1 = tl; }\n"
    "            if (want_v) { tp = v0; v0 = v1; v1 = tp; tl = lv0; lv0 = lv1; lv1 = tl; }\n"
    "            continue;\n"
    "        }\n"
    "        if (tid == 0u) { tg_lc0 = r0[l0 - 1u]; tg_lc1 = r1[l1 - 1u]; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ulong lc0 = tg_lc0;\n"
    "        ulong lc1 = tg_lc1;\n"
    "        uint sh = l0 - l1;\n"
    "        uint n_hi = 0u;\n"
    "        for (uint i = tid; i < l0; i += 256u) {\n"
    "            ulong a0 = mul_mont(r0[i], lc1, p, pinv);\n"
    "            ulong rv = a0;\n"
    "            if (i >= sh) {\n"
    "                ulong a1 = mul_mont(r1[i - sh], lc0, p, pinv);\n"
    "                rv = sub_mod(a0, a1, p);\n"
    "            }\n"
    "            r0[i] = rv;\n"
    "            if (rv != 0ul) n_hi = i + 1u;\n"
    "        }\n"
    "        uint smax = simd_max(n_hi);\n"
    "        if (sgl == 0u) sg_hi[sgid] = smax;\n"
    "        if (want_u) {\n"
    "            uint nu = (lu1 > 0u && lu1 + sh > lu0) ? min(lu1 + sh, cap) : lu0;\n"
    "            for (uint i = tid; i < nu; i += 256u) {\n"
    "                ulong a0 = (i < lu0) ? mul_mont(u0[i], lc1, p, pinv) : 0ul;\n"
    "                ulong a1 = (i >= sh && (i - sh) < lu1) ? mul_mont(u1[i - sh], lc0, p, pinv) : 0ul;\n"
    "                u0[i] = sub_mod(a0, a1, p);\n"
    "            }\n"
    "            lu0 = nu;\n"
    "        }\n"
    "        if (want_v) {\n"
    "            uint nv = (lv1 > 0u && lv1 + sh > lv0) ? min(lv1 + sh, cap) : lv0;\n"
    "            for (uint i = tid; i < nv; i += 256u) {\n"
    "                ulong a0 = (i < lv0) ? mul_mont(v0[i], lc1, p, pinv) : 0ul;\n"
    "                ulong a1 = (i >= sh && (i - sh) < lv1) ? mul_mont(v1[i - sh], lc0, p, pinv) : 0ul;\n"
    "                v0[i] = sub_mod(a0, a1, p);\n"
    "            }\n"
    "            lv0 = nv;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        uint nl0 = 0u;\n"
    "        for (uint s = 0u; s < 8u; s++) nl0 = max(nl0, sg_hi[s]);\n"
    "        l0 = nl0;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    if (tid == 0u) tg_inv = (l0 > 0u) ? inv_mod(r0[l0 - 1u], M) : 0ul;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    ulong inv_lc = tg_inv;\n"
    "    for (uint i = tid; i < P.lg; i += 256u) {\n"
    "        ulong gv = (i < l0) ? mul_barrett(r0[i], inv_lc, p, M.mu, M.s_m1, M.sh_hi) : 0ul;\n"
    "        store_u64(g_b, (ulong)bi * P.lg + i, P.g_off_w, gv);\n"
    "    }\n"
    "    if (want_u) {\n"
    "        for (uint i = tid; i < P.len_b; i += 256u) {\n"
    "            ulong uv = (l0 > 0u && i < lu0) ? mul_barrett(u0[i], inv_lc, p, M.mu, M.s_m1, M.sh_hi) : 0ul;\n"
    "            store_u64(u_b, (ulong)bi * P.len_b + i, P.u_off_w, uv);\n"
    "        }\n"
    "    }\n"
    "    if (want_v) {\n"
    "        for (uint i = tid; i < P.len_a; i += 256u) {\n"
    "            ulong vv = (l0 > 0u && i < lv0) ? mul_barrett(v0[i], inv_lc, p, M.mu, M.s_m1, M.sh_hi) : 0ul;\n"
    "            store_u64(v_b, (ulong)bi * P.len_a + i, P.v_off_w, vv);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 6. Parallel Aberth-Ehrlich Complex Root-Finder (48-bit df Horner, deg <= 512)\n"
    "inline float2 df_two_sum(float a, float b) {\n"
    "    float s = a + b;\n"
    "    float v = s - a;\n"
    "    float e = (a - (s - v)) + (b - v);\n"
    "    return float2(s, e);\n"
    "}\n"
    "inline float2 df_quick_two_sum(float a, float b) {\n"
    "    float s = a + b;\n"
    "    float e = b - (s - a);\n"
    "    return float2(s, e);\n"
    "}\n"
    "inline float2 df_two_prod(float a, float b) {\n"
    "    float p = a * b;\n"
    "    float e = fma(a, b, -p);\n"
    "    return float2(p, e);\n"
    "}\n"
    "inline float2 df_add(float2 a, float2 b) {\n"
    "    float2 s = df_two_sum(a.x, b.x);\n"
    "    float2 t = df_two_sum(a.y, b.y);\n"
    "    s.y += t.x;\n"
    "    s = df_quick_two_sum(s.x, s.y);\n"
    "    s.y += t.y;\n"
    "    return df_quick_two_sum(s.x, s.y);\n"
    "}\n"
    "inline float2 df_sub(float2 a, float2 b) { return df_add(a, float2(-b.x, -b.y)); }\n"
    "inline float2 df_mul(float2 a, float2 b) {\n"
    "    float2 p = df_two_prod(a.x, b.x);\n"
    "    p.y += fma(a.x, b.y, a.y * b.x);\n"
    "    return df_quick_two_sum(p.x, p.y);\n"
    "}\n"
    "struct Dfc { float2 re; float2 im; };\n"
    "inline Dfc dfc_add(Dfc a, Dfc b) { return {df_add(a.re, b.re), df_add(a.im, b.im)}; }\n"
    "inline Dfc dfc_mul(Dfc a, Dfc b) {\n"
    "    float2 rr = df_sub(df_mul(a.re, b.re), df_mul(a.im, b.im));\n"
    "    float2 ri = df_add(df_mul(a.re, b.im), df_mul(a.im, b.re));\n"
    "    return {rr, ri};\n"
    "}\n"
    "// Overflow/FTZ-proof complex division (direct / m scaling)\n"
    "inline float2 cdiv_safe(float2 a, float2 b) {\n"
    "    float m = max(fabs(b.x), fabs(b.y));\n"
    "    if (m == 0.0f) return float2(0.0f, 0.0f);\n"
    "    float cr = b.x / m;\n"
    "    float ci = b.y / m;\n"
    "    float den = cr * cr + ci * ci; // strictly in [1, 2]\n"
    "    float ma = max(fabs(a.x), fabs(a.y));\n"
    "    if (ma == 0.0f) return float2(0.0f, 0.0f);\n"
    "    float ar = a.x / ma;\n"
    "    float ai = a.y / ma;\n"
    "    float qr = (ar * cr + ai * ci) / den;\n"
    "    float qi = (ai * cr - ar * ci) / den;\n"
    "    int ea, eb;\n"
    "    float fa = frexp(ma, ea);\n"
    "    float fb = frexp(m, eb);\n"
    "    float ratio = fa / fb;\n"
    "    return float2(ldexp(qr * ratio, ea - eb), ldexp(qi * ratio, ea - eb));\n"
    "}\n"
    "inline float cabs_safe(float2 z) {\n"
    "    float m = max(fabs(z.x), fabs(z.y));\n"
    "    if (m == 0.0f) return 0.0f;\n"
    "    float xr = z.x / m, yr = z.y / m;\n"
    "    return m * sqrt(xr * xr + yr * yr);\n"
    "}\n"
    "inline float2 cmul_f32(float2 a, float2 b) {\n"
    "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
    "}\n"
    "inline bool root_less(float2 a, float2 b) {\n"
    "    return (a.x < b.x) || (a.x == b.x && a.y < b.y);\n"
    "}\n"
    "\n"
    "struct RootsP {\n"
    "    uint deg; uint pow2_deg; uint batch; uint flags;\n"
    "    uint max_iters; uint c_off_f; uint r_off_f; uint tg_sz;\n"
    "    float tol; uint pad0; uint pad1; uint pad2;\n"
    "};\n"
    "kernel void poly_roots_f32_k(\n"
    "    device const float *coeffs_b [[buffer(0)]],\n"
    "    device float *roots_b [[buffer(1)]],\n"
    "    device atomic_uint *stat_b [[buffer(2)]],\n"
    "    constant RootsP &P [[buffer(3)]],\n"
    "    threadgroup float *sm_raw [[threadgroup(0)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint bi = tgid;\n"
    "    if (bi >= P.batch) return;\n"
    "    const uint deg = P.deg;\n"
    "    const uint tg = P.tg_sz;\n"
    "    const bool real_c = (P.flags & 1u) != 0u;\n"
    "    const uint stride_in = real_c ? (deg + 1u) : (2u * (deg + 1u));\n"
    "    const ulong cbase = (ulong)P.c_off_f + (ulong)bi * stride_in;\n"
    "    const ulong rbase = (ulong)P.r_off_f + (ulong)bi * (2u * deg);\n"
    "\n"
    "    const uint c_cnt = deg + 1u;\n"
    "    const uint z_cnt = P.pow2_deg;\n"
    "    const uint zn_cnt = max(z_cnt, c_cnt);\n"
    "    const uint cab_cnt = max(tg, c_cnt);\n"
    "    threadgroup float2 *sm_c = (threadgroup float2 *)sm_raw;\n"
    "    threadgroup float2 *sm_z = sm_c + c_cnt;\n"
    "    threadgroup float2 *sm_zlo = sm_z + z_cnt;\n"
    "    threadgroup float2 *sm_zn = sm_zlo + z_cnt;\n"
    "    threadgroup float2 *sm_znlo = sm_zn + zn_cnt;\n"
    "    threadgroup float *sm_cab = (threadgroup float *)(sm_znlo + z_cnt);\n"
    "    threadgroup uint *sm_conv = (threadgroup uint *)(sm_cab + cab_cnt);\n"
    "    threadgroup uint *hull = (threadgroup uint *)sm_zn;\n"
    "    threadgroup float *log_c = (threadgroup float *)(hull + c_cnt);\n"
    "    threadgroup atomic_uint tg_flags;\n"
    "    threadgroup uint tg_z0;\n"
    "    threadgroup atomic_uint tg_not_done;\n"
    "    threadgroup float tg_scale;\n"
    "    threadgroup float tg_min;\n"
    "\n"
    "    if (tid == 0u) {\n"
    "        atomic_store_explicit(&tg_flags, 0u, memory_order_relaxed);\n"
    "        tg_scale = 0.0f;\n"
    "        tg_min = INFINITY;\n"
    "        tg_z0 = 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float loc_max = 0.0f;\n"
    "    float loc_min = INFINITY;\n"
    "    uint loc_bad = 0u;\n"
    "    for (uint k = tid; k <= deg; k += tg) {\n"
    "        float re = real_c ? coeffs_b[cbase + k] : coeffs_b[cbase + 2u * k];\n"
    "        float im = real_c ? 0.0f : coeffs_b[cbase + 2u * k + 1u];\n"
    "        if (!isfinite(re) || !isfinite(im)) {\n"
    "            loc_bad |= 1u;\n"
    "        } else {\n"
    "            float cm = max(fabs(re), fabs(im));\n"
    "            loc_max = max(loc_max, cm);\n"
    "            if (cm > 0.0f) loc_min = min(loc_min, cm);\n"
    "        }\n"
    "        sm_c[k] = float2(re, im);\n"
    "    }\n"
    "    if (loc_bad != 0u) atomic_fetch_or_explicit(&tg_flags, 1u, memory_order_relaxed);\n"
    "    // Reduce loc_max and loc_min across TG via sm_cab scratch\n"
    "    sm_cab[tid] = loc_max;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float mx = 0.0f;\n"
    "        for (uint i = 0u; i < tg; i++) mx = max(mx, sm_cab[i]);\n"
    "        tg_scale = mx;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    sm_cab[tid] = loc_min;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float mn = INFINITY;\n"
    "        for (uint i = 0u; i < tg; i++) mn = min(mn, sm_cab[i]);\n"
    "        tg_min = mn;\n"
    "        uint fl = atomic_load_explicit(&tg_flags, memory_order_relaxed);\n"
    "        if ((fl & 1u) != 0u) {\n"
    "            atomic_fetch_or_explicit(stat_b, 1u, memory_order_relaxed);\n"
    "        } else if (tg_scale == 0.0f || (sm_c[deg].x == 0.0f && sm_c[deg].y == 0.0f)) {\n"
    "            atomic_fetch_or_explicit(&tg_flags, 2u, memory_order_relaxed);\n"
    "            atomic_fetch_or_explicit(stat_b, 2u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (atomic_load_explicit(&tg_flags, memory_order_relaxed) != 0u) {\n"
    "        for (uint k = tid; k < deg; k += tg) {\n"
    "            roots_b[rbase + 2u * k] = 0.0f;\n"
    "            roots_b[rbase + 2u * k + 1u] = 0.0f;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    // Exact power-of-two coefficient scaling with balanced headroom for\n"
    "    // wide-ratio polynomials so tiny leading terms do not flush under FTZ\n"
    "    int s_exp;\n"
    "    (void)frexp(tg_scale, s_exp);\n"
    "    if (isfinite(tg_min) && tg_min > 0.0f) {\n"
    "        int e_min;\n"
    "        (void)frexp(tg_min, e_min);\n"
    "        int span = s_exp - e_min;\n"
    "        if (span > 100) {\n"
    "            s_exp -= min(48, span / 2);\n"
    "        }\n"
    "    }\n"
    "    for (uint k = tid; k <= deg; k += tg) {\n"
    "        float2 v = float2(ldexp(sm_c[k].x, -s_exp), ldexp(sm_c[k].y, -s_exp));\n"
    "        sm_c[k] = v;\n"
    "        sm_cab[k] = cabs_safe(v);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sm_cab[deg] == 0.0f || !isfinite(sm_cab[deg])) {\n"
    "        if (tid == 0u) atomic_fetch_or_explicit(stat_b, 1u, memory_order_relaxed);\n"
    "        for (uint k = tid; k < deg; k += tg) {\n"
    "            roots_b[rbase + 2u * k] = 0.0f;\n"
    "            roots_b[rbase + 2u * k + 1u] = 0.0f;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    // Thread 0 deflates zero roots & runs Bini upper convex hull initialization\n"
    "    if (tid == 0u) {\n"
    "        uint z0 = 0u;\n"
    "        while (z0 < deg && sm_c[z0].x == 0.0f && sm_c[z0].y == 0.0f) {\n"
    "            sm_z[z0] = float2(0.0f, 0.0f);\n"
    "            sm_zlo[z0] = float2(0.0f, 0.0f);\n"
    "            sm_conv[z0] = 1u;\n"
    "            z0++;\n"
    "        }\n"
    "        tg_z0 = z0;\n"
    "        uint d = deg - z0;\n"
    "        if (d == 1u) {\n"
    "            float2 neg0 = float2(-sm_c[z0].x, -sm_c[z0].y);\n"
    "            sm_z[z0] = cdiv_safe(neg0, sm_c[z0 + 1u]);\n"
    "            sm_zlo[z0] = float2(0.0f, 0.0f);\n"
    "            sm_conv[z0] = 1u;\n"
    "        } else if (d > 1u) {\n"
    "            uint nh = 0u;\n"
    "            for (uint k = 0u; k <= d; k++) {\n"
    "                float mag = sm_cab[z0 + k];\n"
    "                if (mag == 0.0f) continue;\n"
    "                int em;\n"
    "                float fm = frexp(mag, em);\n"
    "                float lk = log(fm) + (float)em * 0.6931471805599453f;\n"
    "                log_c[k] = lk;\n"
    "                while (nh >= 2u) {\n"
    "                    uint ia = hull[nh - 2u];\n"
    "                    uint ib = hull[nh - 1u];\n"
    "                    float lhs = (lk - log_c[ib]) * (float)(ib - ia);\n"
    "                    float rhs = (log_c[ib] - log_c[ia]) * (float)(k - ib);\n"
    "                    if (lhs >= rhs) nh--; else break;\n"
    "                }\n"
    "                hull[nh++] = k;\n"
    "            }\n"
    "            uint pos = 0u;\n"
    "            for (uint s = 0u; s + 1u < nh; s++) {\n"
    "                uint k0 = hull[s], k1 = hull[s + 1u];\n"
    "                uint mult = k1 - k0;\n"
    "                float lrad = (log_c[k0] - log_c[k1]) / (float)mult;\n"
    "                lrad = clamp(lrad, -80.0f, 80.0f);\n"
    "                float rad = exp(lrad);\n"
    "                float ph0 = 0.1234567f + (6.283185307179586f * (float)(s + 1u)) / (float)(d + 1u);\n"
    "                for (uint j = 0u; j < mult; j++) {\n"
    "                    float ang = ph0 + (6.283185307179586f * (float)j) / (float)mult;\n"
    "                    sm_z[z0 + pos] = float2(rad * cos(ang), rad * sin(ang));\n"
    "                    sm_zlo[z0 + pos] = float2(0.0f, 0.0f);\n"
    "                    sm_conv[z0 + pos] = 0u;\n"
    "                    pos++;\n"
    "                }\n"
    "            }\n"
    "            while (pos < d) {\n"
    "                sm_z[z0 + pos] = float2(1.0f, 0.0f);\n"
    "                sm_zlo[z0 + pos] = float2(0.0f, 0.0f);\n"
    "                sm_conv[z0 + pos] = 0u;\n"
    "                pos++;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    const uint z0 = tg_z0;\n"
    "    const uint d = deg - z0;\n"
    "    if (d > 1u) {\n"
    "        for (uint it = 0u; it < P.max_iters; it++) {\n"
    "            if (tid == 0u) atomic_store_explicit(&tg_not_done, 0u, memory_order_relaxed);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint loc_nd = 0u;\n"
    "            for (uint k = tid; k < d; k += tg) {\n"
    "                uint gk = z0 + k;\n"
    "                float2 zk = sm_z[gk];\n"
    "                float2 zk_lo = sm_zlo[gk];\n"
    "                uint cfl = sm_conv[gk];\n"
    "                if ((cfl & 1u) != 0u) {\n"
    "                    sm_zn[gk] = zk;\n"
    "                    sm_znlo[gk] = zk_lo;\n"
    "                    continue;\n"
    "                }\n"
    "                float az = cabs_safe(zk);\n"
    "                float step_tol = max(1e-5f, 2.0f * P.tol) * (az + 1.0f);\n"
    "                Dfc dz = {float2(zk.x, zk_lo.x), float2(zk.y, zk_lo.y)};\n"
    "                float2 newton = float2(0.0f, 0.0f);\n"
    "                bool converged = false;\n"
    "                bool bad_dp = false;\n"
    "                bool use_df = ((cfl & 2u) != 0u);\n"
    "                float berr = 1.0f;\n"
    "                if (!use_df) {\n"
    "                    if (az <= 1.0f) {\n"
    "                        float2 pv = sm_c[z0 + d];\n"
    "                        float2 dp = float2(0.0f, 0.0f);\n"
    "                        float bnd = sm_cab[z0 + d];\n"
    "                        for (int j = (int)d - 1; j >= 0; j--) {\n"
    "                            dp = float2(fma(dp.x, zk.x, fma(-dp.y, zk.y, pv.x)),\n"
    "                                        fma(dp.x, zk.y, fma(dp.y, zk.x, pv.y)));\n"
    "                            float2 cj = sm_c[z0 + (uint)j];\n"
    "                            pv = float2(fma(pv.x, zk.x, fma(-pv.y, zk.y, cj.x)),\n"
    "                                        fma(pv.x, zk.y, fma(pv.y, zk.x, cj.y)));\n"
    "                            bnd = fma(bnd, az, sm_cab[z0 + (uint)j]);\n"
    "                        }\n"
    "                        float ap = cabs_safe(pv);\n"
    "                        berr = (bnd > 0.0f) ? (ap / bnd) : 0.0f;\n"
    "                        if (berr <= 1e-12f || (berr <= P.tol && dp.x == 0.0f && dp.y == 0.0f)) {\n"
    "                            converged = true;\n"
    "                        } else if (dp.x == 0.0f && dp.y == 0.0f) {\n"
    "                            bad_dp = true;\n"
    "                        } else {\n"
    "                            newton = cdiv_safe(pv, dp);\n"
    "                            if (berr <= P.tol && cabs_safe(newton) <= step_tol) converged = true;\n"
    "                        }\n"
    "                    } else {\n"
    "                        float2 u1 = cdiv_safe(float2(1.0f, 0.0f), zk);\n"
    "                        float au = cabs_safe(u1);\n"
    "                        float2 qv = sm_c[z0];\n"
    "                        float2 dq = float2(0.0f, 0.0f);\n"
    "                        float bnd = sm_cab[z0];\n"
    "                        for (uint j = 1u; j <= d; j++) {\n"
    "                            dq = float2(fma(dq.x, u1.x, fma(-dq.y, u1.y, qv.x)),\n"
    "                                        fma(dq.x, u1.y, fma(dq.y, u1.x, qv.y)));\n"
    "                            float2 cj = sm_c[z0 + j];\n"
    "                            qv = float2(fma(qv.x, u1.x, fma(-qv.y, u1.y, cj.x)),\n"
    "                                        fma(qv.x, u1.y, fma(qv.y, u1.x, cj.y)));\n"
    "                            bnd = fma(bnd, au, sm_cab[z0 + j]);\n"
    "                        }\n"
    "                        float aq = cabs_safe(qv);\n"
    "                        berr = (bnd > 0.0f) ? (aq / bnd) : 0.0f;\n"
    "                        float2 udq = cmul_f32(u1, dq);\n"
    "                        float2 den = float2(fma((float)d, qv.x, -udq.x), fma((float)d, qv.y, -udq.y));\n"
    "                        if (berr <= 1e-12f || (berr <= P.tol && den.x == 0.0f && den.y == 0.0f)) {\n"
    "                            converged = true;\n"
    "                        } else if (den.x == 0.0f && den.y == 0.0f) {\n"
    "                            bad_dp = true;\n"
    "                        } else {\n"
    "                            newton = cmul_f32(zk, cdiv_safe(qv, den));\n"
    "                            if (berr <= P.tol && cabs_safe(newton) <= step_tol) converged = true;\n"
    "                        }\n"
    "                    }\n"
    "                    if (!converged && it >= 16u) {\n"
    "                        sm_conv[gk] = cfl | 2u;\n"
    "                    }\n"
    "                } else if (az <= 1.0f) {\n"
    "                    Dfc pv = {float2(sm_c[z0 + d].x, 0.0f), float2(sm_c[z0 + d].y, 0.0f)};\n"
    "                    Dfc dp = {float2(0.0f, 0.0f), float2(0.0f, 0.0f)};\n"
    "                    float bnd = sm_cab[z0 + d];\n"
    "                    for (int j = (int)d - 1; j >= 0; j--) {\n"
    "                        dp = dfc_add(dfc_mul(dp, dz), pv);\n"
    "                        Dfc cj = {float2(sm_c[z0 + (uint)j].x, 0.0f), float2(sm_c[z0 + (uint)j].y, 0.0f)};\n"
    "                        pv = dfc_add(dfc_mul(pv, dz), cj);\n"
    "                        bnd = fma(bnd, az, sm_cab[z0 + (uint)j]);\n"
    "                    }\n"
    "                    float2 p_f = float2(pv.re.x, pv.im.x);\n"
    "                    float2 dp_f = float2(dp.re.x, dp.im.x);\n"
    "                    float ap = cabs_safe(p_f);\n"
    "                    berr = (bnd > 0.0f) ? (ap / bnd) : 0.0f;\n"
    "                    if (berr <= 1e-12f || (berr <= P.tol && dp_f.x == 0.0f && dp_f.y == 0.0f)) {\n"
    "                        converged = true;\n"
    "                    } else if (dp_f.x == 0.0f && dp_f.y == 0.0f) {\n"
    "                        bad_dp = true;\n"
    "                    } else {\n"
    "                        newton = cdiv_safe(p_f, dp_f);\n"
    "                        if (berr <= P.tol && cabs_safe(newton) <= step_tol) converged = true;\n"
    "                    }\n"
    "                } else {\n"
    "                    // Reversed 48-bit df Horner in u = 1 / zk\n"
    "                    float2 u1 = cdiv_safe(float2(1.0f, 0.0f), zk);\n"
    "                    Dfc du0 = {float2(u1.x, 0.0f), float2(u1.y, 0.0f)};\n"
    "                    Dfc rem = dfc_mul(dz, du0);\n"
    "                    float2 err = float2(1.0f - rem.re.x - rem.re.y, -(rem.im.x + rem.im.y));\n"
    "                    float2 corr = cmul_f32(u1, err);\n"
    "                    Dfc du = {df_add(du0.re, float2(corr.x, 0.0f)), df_add(du0.im, float2(corr.y, 0.0f))};\n"
    "                    float au = cabs_safe(u1);\n"
    "                    Dfc qv = {float2(sm_c[z0].x, 0.0f), float2(sm_c[z0].y, 0.0f)};\n"
    "                    Dfc dq = {float2(0.0f, 0.0f), float2(0.0f, 0.0f)};\n"
    "                    float bnd = sm_cab[z0];\n"
    "                    for (uint j = 1u; j <= d; j++) {\n"
    "                        dq = dfc_add(dfc_mul(dq, du), qv);\n"
    "                        Dfc cj = {float2(sm_c[z0 + j].x, 0.0f), float2(sm_c[z0 + j].y, 0.0f)};\n"
    "                        qv = dfc_add(dfc_mul(qv, du), cj);\n"
    "                        bnd = fma(bnd, au, sm_cab[z0 + j]);\n"
    "                    }\n"
    "                    float2 q_f = float2(qv.re.x, qv.im.x);\n"
    "                    float aq = cabs_safe(q_f);\n"
    "                    berr = (bnd > 0.0f) ? (aq / bnd) : 0.0f;\n"
    "                    Dfc udq = dfc_mul(du, dq);\n"
    "                    Dfc df_d = {float2((float)d, 0.0f), float2(0.0f, 0.0f)};\n"
    "                    Dfc dqv = dfc_mul(df_d, qv);\n"
    "                    float2 den = float2((dqv.re.x - udq.re.x) + (dqv.re.y - udq.re.y),\n"
    "                                        (dqv.im.x - udq.im.x) + (dqv.im.y - udq.im.y));\n"
    "                    if (berr <= 1e-12f || (berr <= P.tol && den.x == 0.0f && den.y == 0.0f)) {\n"
    "                        converged = true;\n"
    "                    } else if (den.x == 0.0f && den.y == 0.0f) {\n"
    "                        bad_dp = true;\n"
    "                    } else {\n"
    "                        newton = cmul_f32(zk, cdiv_safe(q_f, den));\n"
    "                        if (berr <= P.tol && cabs_safe(newton) <= step_tol) converged = true;\n"
    "                    }\n"
    "                }\n"
    "                if (converged) {\n"
    "                    sm_conv[gk] = cfl | 1u;\n"
    "                    sm_zn[gk] = zk;\n"
    "                    sm_znlo[gk] = zk_lo;\n"
    "                } else if (bad_dp) {\n"
    "                    loc_nd = 1u;\n"
    "                    float eps = 1e-5f * (az + 1.0f);\n"
    "                    float2 nr = df_add(dz.re, float2(eps * cos((float)(k + it + 1u)), 0.0f));\n"
    "                    float2 ni = df_add(dz.im, float2(eps * sin((float)(k + it + 1u)), 0.0f));\n"
    "                    sm_zn[gk] = float2(nr.x, ni.x);\n"
    "                    sm_znlo[gk] = float2(nr.y, ni.y);\n"
    "                } else {\n"
    "                    loc_nd = 1u;\n"
    "                    float2 sum = float2(0.0f, 0.0f);\n"
    "                    for (uint j = 0u; j < d; j++) {\n"
    "                        if (j == k) continue;\n"
    "                        float2 zj = sm_z[z0 + j];\n"
    "                        float dx = zk.x - zj.x;\n"
    "                        float dy = zk.y - zj.y;\n"
    "                        float d2 = fma(dx, dx, dy * dy);\n"
    "                        if (d2 > 1e-30f && d2 < 1e30f) {\n"
    "                            sum.x += dx / d2;\n"
    "                            sum.y -= dy / d2;\n"
    "                        } else {\n"
    "                            float2 zjl = sm_zlo[z0 + j];\n"
    "                            float2 diff = float2(dx + (zk_lo.x - zjl.x),\n"
    "                                                 dy + (zk_lo.y - zjl.y));\n"
    "                            if (diff.x != 0.0f || diff.y != 0.0f) {\n"
    "                                sum += cdiv_safe(float2(1.0f, 0.0f), diff);\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                    float2 ns = cmul_f32(newton, sum);\n"
    "                    float2 aden = float2(1.0f - ns.x, -ns.y);\n"
    "                    float2 step = (aden.x != 0.0f || aden.y != 0.0f) ? cdiv_safe(newton, aden) : newton;\n"
    "                    if (isfinite(step.x) && isfinite(step.y)) {\n"
    "                        float2 nr = df_sub(dz.re, float2(step.x, 0.0f));\n"
    "                        float2 ni = df_sub(dz.im, float2(step.y, 0.0f));\n"
    "                        sm_zn[gk] = float2(nr.x, ni.x);\n"
    "                        sm_znlo[gk] = float2(nr.y, ni.y);\n"
    "                    } else {\n"
    "                        float eps = 1e-5f * (az + 1.0f);\n"
    "                        float2 nr = df_add(dz.re, float2(eps * cos((float)(k + it + 1u)), 0.0f));\n"
    "                        float2 ni = df_add(dz.im, float2(eps * sin((float)(k + it + 1u)), 0.0f));\n"
    "                        sm_zn[gk] = float2(nr.x, ni.x);\n"
    "                        sm_znlo[gk] = float2(nr.y, ni.y);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            if (loc_nd != 0u) atomic_fetch_or_explicit(&tg_not_done, 1u, memory_order_relaxed);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint k = tid; k < d; k += tg) {\n"
    "                sm_z[z0 + k] = sm_zn[z0 + k];\n"
    "                sm_zlo[z0 + k] = sm_znlo[z0 + k];\n"
    "            }\n"
    "            uint nd = atomic_load_explicit(&tg_not_done, memory_order_relaxed);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (nd == 0u) break;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Normalize -0.0f -> +0.0f, check finiteness, pad to pow2_deg with +Inf\n"
    "    uint loc_nf = 0u;\n"
    "    for (uint k = tid; k < P.pow2_deg; k += tg) {\n"
    "        if (k < deg) {\n"
    "            float2 v = sm_z[k];\n"
    "            if (!isfinite(v.x) || !isfinite(v.y)) {\n"
    "                loc_nf = 1u;\n"
    "                v = float2(0.0f, 0.0f);\n"
    "            } else {\n"
    "                if (v.x == 0.0f) v.x = 0.0f;\n"
    "                if (v.y == 0.0f) v.y = 0.0f;\n"
    "            }\n"
    "            sm_z[k] = v;\n"
    "        } else {\n"
    "            sm_z[k] = float2(INFINITY, INFINITY);\n"
    "        }\n"
    "    }\n"
    "    if (loc_nf != 0u) atomic_fetch_or_explicit(stat_b, 1u, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Parallel in-TG bitonic sort by (re, im)\n"
    "    for (uint k = 2u; k <= P.pow2_deg; k <<= 1) {\n"
    "        for (uint j = k >> 1; j > 0u; j >>= 1) {\n"
    "            for (uint i = tid; i < P.pow2_deg; i += tg) {\n"
    "                uint ixj = i ^ j;\n"
    "                if (ixj > i) {\n"
    "                    float2 a = sm_z[i], b = sm_z[ixj];\n"
    "                    bool asc = ((i & k) == 0u);\n"
    "                    if (asc ? root_less(b, a) : root_less(a, b)) {\n"
    "                        sm_z[i] = b;\n"
    "                        sm_z[ixj] = a;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    for (uint k = tid; k < deg; k += tg) {\n"
    "        roots_b[rbase + 2u * k] = sm_z[k].x;\n"
    "        roots_b[rbase + 2u * k + 1u] = sm_z[k].y;\n"
    "    }\n"
    "}\n"
    "\n"
    "// 6B. Simdgroup-32 Register-Shuffle Aberth-Ehrlich Root-Finder (deg <= 32)\n"
    "kernel void poly_roots_sg32_f32_k(\n"
    "    device const float *coeffs_b [[buffer(0)]],\n"
    "    device float *roots_b [[buffer(1)]],\n"
    "    device atomic_uint *stat_b [[buffer(2)]],\n"
    "    constant RootsP &P [[buffer(3)]],\n"
    "    threadgroup float *sm_raw [[threadgroup(0)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint bi = tgid * P.pad0 + sgid;\n"
    "    if (bi >= P.batch) return;\n"
    "    const uint deg = P.deg;\n"
    "    const bool real_c = (P.flags & 1u) != 0u;\n"
    "    const uint stride_in = real_c ? (deg + 1u) : (2u * (deg + 1u));\n"
    "    const ulong cbase = (ulong)P.c_off_f + (ulong)bi * stride_in;\n"
    "    const ulong rbase = (ulong)P.r_off_f + (ulong)bi * (2u * deg);\n"
    "\n"
    "    threadgroup float *sm = sm_raw + sgid * 240u;\n"
    "    threadgroup float2 *sm_c = (threadgroup float2 *)sm;\n"
    "    threadgroup float2 *sm_init = (threadgroup float2 *)(sm + 66u);\n"
    "    threadgroup float *sm_cab = sm + 130u;\n"
    "    threadgroup uint *hull = (threadgroup uint *)(sm + 164u);\n"
    "    threadgroup float *log_c = sm + 198u;\n"
    "\n"
    "    float loc_max = 0.0f;\n"
    "    float loc_min = INFINITY;\n"
    "    uint loc_bad = 0u;\n"
    "    for (uint k = sgl; k <= deg; k += 32u) {\n"
    "        float re = real_c ? coeffs_b[cbase + k] : coeffs_b[cbase + 2u * k];\n"
    "        float im = real_c ? 0.0f : coeffs_b[cbase + 2u * k + 1u];\n"
    "        if (!isfinite(re) || !isfinite(im)) {\n"
    "            loc_bad = 1u;\n"
    "        } else {\n"
    "            float cm = max(fabs(re), fabs(im));\n"
    "            loc_max = max(loc_max, cm);\n"
    "            if (cm > 0.0f) loc_min = min(loc_min, cm);\n"
    "        }\n"
    "        sm_c[k] = float2(re, im);\n"
    "    }\n"
    "    bool any_bad = simd_any(loc_bad != 0u);\n"
    "    float mx = simd_max(loc_max);\n"
    "    float mn = simd_min(loc_min);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float2 lead = sm_c[deg];\n"
    "    if (any_bad || mx == 0.0f || (lead.x == 0.0f && lead.y == 0.0f)) {\n"
    "        if (sgl == 0u) {\n"
    "            atomic_fetch_or_explicit(stat_b, any_bad ? 1u : 2u, memory_order_relaxed);\n"
    "        }\n"
    "        if (sgl < deg) {\n"
    "            roots_b[rbase + 2u * sgl] = 0.0f;\n"
    "            roots_b[rbase + 2u * sgl + 1u] = 0.0f;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    int s_exp;\n"
    "    (void)frexp(mx, s_exp);\n"
    "    if (isfinite(mn) && mn > 0.0f) {\n"
    "        int e_min;\n"
    "        (void)frexp(mn, e_min);\n"
    "        int span = s_exp - e_min;\n"
    "        if (span > 100) {\n"
    "            s_exp -= min(48, span / 2);\n"
    "        }\n"
    "    }\n"
    "    for (uint k = sgl; k <= deg; k += 32u) {\n"
    "        float2 v = float2(ldexp(sm_c[k].x, -s_exp), ldexp(sm_c[k].y, -s_exp));\n"
    "        sm_c[k] = v;\n"
    "        sm_cab[k] = cabs_safe(v);\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sm_cab[deg] == 0.0f || !isfinite(sm_cab[deg])) {\n"
    "        if (sgl == 0u) {\n"
    "            atomic_fetch_or_explicit(stat_b, 1u, memory_order_relaxed);\n"
    "        }\n"
    "        if (sgl < deg) {\n"
    "            roots_b[rbase + 2u * sgl] = 0.0f;\n"
    "            roots_b[rbase + 2u * sgl + 1u] = 0.0f;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    uint z0_l = 0u;\n"
    "    if (sgl == 0u) {\n"
    "        while (z0_l < deg && sm_c[z0_l].x == 0.0f && sm_c[z0_l].y == 0.0f) {\n"
    "            sm_init[z0_l] = float2(0.0f, 0.0f);\n"
    "            z0_l++;\n"
    "        }\n"
    "        uint d = deg - z0_l;\n"
    "        if (d == 1u) {\n"
    "            sm_init[z0_l] = cdiv_safe(float2(-sm_c[z0_l].x, -sm_c[z0_l].y), sm_c[z0_l + 1u]);\n"
    "        } else if (d > 1u) {\n"
    "            uint nh = 0u;\n"
    "            for (uint k = 0u; k <= d; k++) {\n"
    "                float mag = sm_cab[z0_l + k];\n"
    "                if (mag == 0.0f) continue;\n"
    "                int em;\n"
    "                float fm = frexp(mag, em);\n"
    "                float lk = log(fm) + (float)em * 0.6931471805599453f;\n"
    "                log_c[k] = lk;\n"
    "                while (nh >= 2u) {\n"
    "                    uint ia = hull[nh - 2u], ib = hull[nh - 1u];\n"
    "                    float lhs = (lk - log_c[ib]) * (float)(ib - ia);\n"
    "                    float rhs = (log_c[ib] - log_c[ia]) * (float)(k - ib);\n"
    "                    if (lhs >= rhs) nh--; else break;\n"
    "                }\n"
    "                hull[nh++] = k;\n"
    "            }\n"
    "            uint pos = 0u;\n"
    "            for (uint s = 0u; s + 1u < nh; s++) {\n"
    "                uint k0 = hull[s], k1 = hull[s + 1u];\n"
    "                uint mult = k1 - k0;\n"
    "                float lrad = clamp((log_c[k0] - log_c[k1]) / (float)mult, -80.0f, 80.0f);\n"
    "                float rad = exp(lrad);\n"
    "                float ph0 = 0.1234567f + (6.283185307179586f * (float)(s + 1u)) / (float)(d + 1u);\n"
    "                for (uint j = 0u; j < mult; j++) {\n"
    "                    float ang = ph0 + (6.283185307179586f * (float)j) / (float)mult;\n"
    "                    sm_init[z0_l + pos] = float2(rad * cos(ang), rad * sin(ang));\n"
    "                    pos++;\n"
    "                }\n"
    "            }\n"
    "            while (pos < d) {\n"
    "                sm_init[z0_l + pos] = float2(1.0f, 0.0f);\n"
    "                pos++;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    const uint z0 = simd_broadcast(z0_l, 0u);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint d = deg - z0;\n"
    "\n"
    "    if (d > 1u) {\n"
    "        float2 zk = (sgl < d) ? sm_init[z0 + sgl] : float2(0.0f, 0.0f);\n"
    "        float2 zk_lo = float2(0.0f, 0.0f);\n"
    "        uint conv = (sgl < d) ? 0u : 1u;\n"
    "        for (uint it = 0u; it < P.max_iters; it++) {\n"
    "            float2 newton = float2(0.0f, 0.0f);\n"
    "            bool bad_dp = false;\n"
    "            float az = 0.0f;\n"
    "            if ((conv & 1u) == 0u) {\n"
    "                az = cabs_safe(zk);\n"
    "                float step_tol = max(1e-5f, 2.0f * P.tol) * (az + 1.0f);\n"
    "                bool converged = false;\n"
    "                float berr = 1.0f;\n"
    "                if ((conv & 2u) == 0u) {\n"
    "                    if (az <= 1.0f) {\n"
    "                        float2 pv = sm_c[z0 + d], dp = float2(0.0f, 0.0f);\n"
    "                        float bnd = sm_cab[z0 + d];\n"
    "                        for (int j = (int)d - 1; j >= 0; j--) {\n"
    "                            dp = float2(fma(dp.x, zk.x, fma(-dp.y, zk.y, pv.x)),\n"
    "                                        fma(dp.x, zk.y, fma(dp.y, zk.x, pv.y)));\n"
    "                            float2 cj = sm_c[z0 + (uint)j];\n"
    "                            pv = float2(fma(pv.x, zk.x, fma(-pv.y, zk.y, cj.x)),\n"
    "                                        fma(pv.x, zk.y, fma(pv.y, zk.x, cj.y)));\n"
    "                            bnd = fma(bnd, az, sm_cab[z0 + (uint)j]);\n"
    "                        }\n"
    "                        berr = (bnd > 0.0f) ? (cabs_safe(pv) / bnd) : 0.0f;\n"
    "                        if (berr <= 1e-12f || (berr <= P.tol && dp.x == 0.0f && dp.y == 0.0f)) {\n"
    "                            converged = true;\n"
    "                        } else if (dp.x == 0.0f && dp.y == 0.0f) {\n"
    "                            bad_dp = true;\n"
    "                        } else {\n"
    "                            newton = cdiv_safe(pv, dp);\n"
    "                            if (berr <= P.tol && cabs_safe(newton) <= step_tol) converged = true;\n"
    "                        }\n"
    "                    } else {\n"
    "                        float2 u1 = cdiv_safe(float2(1.0f, 0.0f), zk);\n"
    "                        float au = cabs_safe(u1);\n"
    "                        float2 qv = sm_c[z0], dq = float2(0.0f, 0.0f);\n"
    "                        float bnd = sm_cab[z0];\n"
    "                        for (uint j = 1u; j <= d; j++) {\n"
    "                            dq = float2(fma(dq.x, u1.x, fma(-dq.y, u1.y, qv.x)),\n"
    "                                        fma(dq.x, u1.y, fma(dq.y, u1.x, qv.y)));\n"
    "                            float2 cj = sm_c[z0 + j];\n"
    "                            qv = float2(fma(qv.x, u1.x, fma(-qv.y, u1.y, cj.x)),\n"
    "                                        fma(qv.x, u1.y, fma(qv.y, u1.x, cj.y)));\n"
    "                            bnd = fma(bnd, au, sm_cab[z0 + j]);\n"
    "                        }\n"
    "                        berr = (bnd > 0.0f) ? (cabs_safe(qv) / bnd) : 0.0f;\n"
    "                        float2 udq = cmul_f32(u1, dq);\n"
    "                        float2 den = float2(fma((float)d, qv.x, -udq.x), fma((float)d, qv.y, -udq.y));\n"
    "                        if (berr <= 1e-12f || (berr <= P.tol && den.x == 0.0f && den.y == 0.0f)) {\n"
    "                            converged = true;\n"
    "                        } else if (den.x == 0.0f && den.y == 0.0f) {\n"
    "                            bad_dp = true;\n"
    "                        } else {\n"
    "                            newton = cmul_f32(zk, cdiv_safe(qv, den));\n"
    "                            if (berr <= P.tol && cabs_safe(newton) <= step_tol) converged = true;\n"
    "                        }\n"
    "                    }\n"
    "                    if (!converged && it >= 16u) conv |= 2u;\n"
    "                } else {\n"
    "                    Dfc dz = {float2(zk.x, zk_lo.x), float2(zk.y, zk_lo.y)};\n"
    "                    if (az <= 1.0f) {\n"
    "                        Dfc pv = {float2(sm_c[z0 + d].x, 0.0f), float2(sm_c[z0 + d].y, 0.0f)};\n"
    "                        Dfc dp = {float2(0.0f, 0.0f), float2(0.0f, 0.0f)};\n"
    "                        float bnd = sm_cab[z0 + d];\n"
    "                        for (int j = (int)d - 1; j >= 0; j--) {\n"
    "                            dp = dfc_add(dfc_mul(dp, dz), pv);\n"
    "                            Dfc cj = {float2(sm_c[z0 + (uint)j].x, 0.0f), float2(sm_c[z0 + (uint)j].y, 0.0f)};\n"
    "                            pv = dfc_add(dfc_mul(pv, dz), cj);\n"
    "                            bnd = fma(bnd, az, sm_cab[z0 + (uint)j]);\n"
    "                        }\n"
    "                        float2 p_f = float2(pv.re.x, pv.im.x), dp_f = float2(dp.re.x, dp.im.x);\n"
    "                        berr = (bnd > 0.0f) ? (cabs_safe(p_f) / bnd) : 0.0f;\n"
    "                        if (berr <= 1e-12f || (berr <= P.tol && dp_f.x == 0.0f && dp_f.y == 0.0f)) {\n"
    "                            converged = true;\n"
    "                        } else if (dp_f.x == 0.0f && dp_f.y == 0.0f) {\n"
    "                            bad_dp = true;\n"
    "                        } else {\n"
    "                            newton = cdiv_safe(p_f, dp_f);\n"
    "                            if (berr <= P.tol && cabs_safe(newton) <= step_tol) converged = true;\n"
    "                        }\n"
    "                    } else {\n"
    "                        float2 u1 = cdiv_safe(float2(1.0f, 0.0f), zk);\n"
    "                        Dfc du0 = {float2(u1.x, 0.0f), float2(u1.y, 0.0f)};\n"
    "                        Dfc rem = dfc_mul(dz, du0);\n"
    "                        float2 err = float2(1.0f - rem.re.x - rem.re.y, -(rem.im.x + rem.im.y));\n"
    "                        float2 corr = cmul_f32(u1, err);\n"
    "                        Dfc du = {df_add(du0.re, float2(corr.x, 0.0f)), df_add(du0.im, float2(corr.y, 0.0f))};\n"
    "                        float au = cabs_safe(u1);\n"
    "                        Dfc qv = {float2(sm_c[z0].x, 0.0f), float2(sm_c[z0].y, 0.0f)};\n"
    "                        Dfc dq = {float2(0.0f, 0.0f), float2(0.0f, 0.0f)};\n"
    "                        float bnd = sm_cab[z0];\n"
    "                        for (uint j = 1u; j <= d; j++) {\n"
    "                            dq = dfc_add(dfc_mul(dq, du), qv);\n"
    "                            Dfc cj = {float2(sm_c[z0 + j].x, 0.0f), float2(sm_c[z0 + j].y, 0.0f)};\n"
    "                            qv = dfc_add(dfc_mul(qv, du), cj);\n"
    "                            bnd = fma(bnd, au, sm_cab[z0 + j]);\n"
    "                        }\n"
    "                        float2 q_f = float2(qv.re.x, qv.im.x);\n"
    "                        berr = (bnd > 0.0f) ? (cabs_safe(q_f) / bnd) : 0.0f;\n"
    "                        Dfc udq = dfc_mul(du, dq);\n"
    "                        Dfc df_d = {float2((float)d, 0.0f), float2(0.0f, 0.0f)};\n"
    "                        Dfc dqv = dfc_mul(df_d, qv);\n"
    "                        float2 den = float2((dqv.re.x - udq.re.x) + (dqv.re.y - udq.re.y),\n"
    "                                            (dqv.im.x - udq.im.x) + (dqv.im.y - udq.im.y));\n"
    "                        if (berr <= 1e-12f || (berr <= P.tol && den.x == 0.0f && den.y == 0.0f)) {\n"
    "                            converged = true;\n"
    "                        } else if (den.x == 0.0f && den.y == 0.0f) {\n"
    "                            bad_dp = true;\n"
    "                        } else {\n"
    "                            newton = cmul_f32(zk, cdiv_safe(q_f, den));\n"
    "                            if (berr <= P.tol && cabs_safe(newton) <= step_tol) converged = true;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                if (converged) conv |= 1u;\n"
    "            }\n"
    "            if (simd_all((conv & 1u) != 0u)) break;\n"
    "            bool need_rep = ((conv & 1u) == 0u) && !bad_dp;\n"
    "            float2 sum = float2(0.0f, 0.0f);\n"
    "            for (uint j = 0u; j < d; j++) {\n"
    "                float2 zj = simd_shuffle(zk, j);\n"
    "                float2 zjl = simd_shuffle(zk_lo, j);\n"
    "                if (need_rep && j != sgl) {\n"
    "                    float dx = zk.x - zj.x;\n"
    "                    float dy = zk.y - zj.y;\n"
    "                    float d2 = fma(dx, dx, dy * dy);\n"
    "                    if (d2 > 1e-30f && d2 < 1e30f) {\n"
    "                        sum.x += dx / d2;\n"
    "                        sum.y -= dy / d2;\n"
    "                    } else {\n"
    "                        float2 diff = float2(dx + (zk_lo.x - zjl.x),\n"
    "                                             dy + (zk_lo.y - zjl.y));\n"
    "                        if (diff.x != 0.0f || diff.y != 0.0f) {\n"
    "                            sum += cdiv_safe(float2(1.0f, 0.0f), diff);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            if ((conv & 1u) == 0u) {\n"
    "                if (bad_dp) {\n"
    "                    float eps = 1e-5f * (az + 1.0f);\n"
    "                    float2 nr = df_add(float2(zk.x, zk_lo.x), float2(eps * cos((float)(sgl + it + 1u)), 0.0f));\n"
    "                    float2 ni = df_add(float2(zk.y, zk_lo.y), float2(eps * sin((float)(sgl + it + 1u)), 0.0f));\n"
    "                    zk = float2(nr.x, ni.x); zk_lo = float2(nr.y, ni.y);\n"
    "                } else {\n"
    "                    float2 ns = cmul_f32(newton, sum);\n"
    "                    float2 aden = float2(1.0f - ns.x, -ns.y);\n"
    "                    float2 step = (aden.x != 0.0f || aden.y != 0.0f) ? cdiv_safe(newton, aden) : newton;\n"
    "                    if (isfinite(step.x) && isfinite(step.y)) {\n"
    "                        float2 nr = df_sub(float2(zk.x, zk_lo.x), float2(step.x, 0.0f));\n"
    "                        float2 ni = df_sub(float2(zk.y, zk_lo.y), float2(step.y, 0.0f));\n"
    "                        zk = float2(nr.x, ni.x); zk_lo = float2(nr.y, ni.y);\n"
    "                    } else {\n"
    "                        float eps = 1e-5f * (az + 1.0f);\n"
    "                        float2 nr = df_add(float2(zk.x, zk_lo.x), float2(eps * cos((float)(sgl + it + 1u)), 0.0f));\n"
    "                        float2 ni = df_add(float2(zk.y, zk_lo.y), float2(eps * sin((float)(sgl + it + 1u)), 0.0f));\n"
    "                        zk = float2(nr.x, ni.x); zk_lo = float2(nr.y, ni.y);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (sgl < d) sm_init[z0 + sgl] = zk;\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    uint loc_nf = 0u;\n"
    "    float2 v = float2(INFINITY, INFINITY);\n"
    "    if (sgl < deg) {\n"
    "        v = sm_init[sgl];\n"
    "        if (!isfinite(v.x) || !isfinite(v.y)) {\n"
    "            loc_nf = 1u;\n"
    "            v = float2(0.0f, 0.0f);\n"
    "        } else {\n"
    "            if (v.x == 0.0f) v.x = 0.0f;\n"
    "            if (v.y == 0.0f) v.y = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    if (simd_any(loc_nf != 0u) && sgl == 0u) {\n"
    "        atomic_fetch_or_explicit(stat_b, 1u, memory_order_relaxed);\n"
    "    }\n"
    "    for (uint k = 2u; k <= 32u; k <<= 1) {\n"
    "        for (uint j = k >> 1; j > 0u; j >>= 1) {\n"
    "            float2 partner = simd_shuffle_xor(v, j);\n"
    "            bool asc = ((sgl & k) == 0u);\n"
    "            bool is_lo = ((sgl & j) == 0u);\n"
    "            bool want_min = (asc == is_lo);\n"
    "            if (want_min ? root_less(partner, v) : root_less(v, partner)) {\n"
    "                v = partner;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (sgl < deg) {\n"
    "        roots_b[rbase + 2u * sgl] = v.x;\n"
    "        roots_b[rbase + 2u * sgl + 1u] = v.y;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Utility kernels: zero u32 words & finalize 8-word composable summary\n"
    "struct ZeroU32P { uint count; uint off_w; };\n"
    "kernel void poly_zero_u32_k(\n"
    "    device uint *dst [[buffer(0)]],\n"
    "    constant ZeroU32P &P [[buffer(1)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < P.count) dst[P.off_w + gid] = 0u;\n"
    "}\n"
    "struct SumP {\n"
    "    uint items; uint out_dim; uint metric; uint sum_off_w; uint use_stat; uint pad;\n"
    "};\n"
    "kernel void poly_write_summary_k(\n"
    "    device const uint *stat_b [[buffer(0)]],\n"
    "    device uint *sum_b [[buffer(1)]],\n"
    "    constant SumP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint code = 0u;\n"
    "    if (P.use_stat != 0u) {\n"
    "        uint fl = stat_b[0];\n"
    "        if ((fl & 1u) != 0u) code = 1u;\n"
    "        else if ((fl & 2u) != 0u) code = 2u;\n"
    "    }\n"
    "    sum_b[P.sum_off_w + 0u] = P.items;\n"
    "    sum_b[P.sum_off_w + 1u] = P.out_dim;\n"
    "    sum_b[P.sum_off_w + 2u] = code;\n"
    "    sum_b[P.sum_off_w + 3u] = P.metric;\n"
    "    sum_b[P.sum_off_w + 4u] = 0u;\n"
    "    sum_b[P.sum_off_w + 5u] = 0u;\n"
    "    sum_b[P.sum_off_w + 6u] = 0u;\n"
    "    sum_b[P.sum_off_w + 7u] = 0u;\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Compiled Pipeline Cache & Thread-Safe LRU Context Buffer Cache
// ---------------------------------------------------------------------------

enum {
    KP_MUL_SMALL = 0,
    KP_NTT_FWD_1P,
    KP_NTT_INV_1P,
    KP_NTT_FWD_TOP,
    KP_NTT_FWD_MID,
    KP_NTT_FWD_LEAF,
    KP_NTT_FUSED_LEAF_MUL,
    KP_NTT_INV_LEAF,
    KP_NTT_INV_MID,
    KP_NTT_INV_TOP,
    KP_PW_MUL,
    KP_INV_1024,
    KP_INV_SHIFT_HI,
    KP_COPY_SLICE,
    KP_DIV_FIND_DEG,
    KP_DIV_PREP_REV,
    KP_DIV_EXT_Q,
    KP_DIV_SUB_R,
    KP_HORNER,
    KP_TREE_LEAF,
    KP_TREE_PACK_UP,
    KP_TREE_PW_MUL,
    KP_TREE_FIN_UP,
    KP_TREE_DOWN_PW,
    KP_TREE_DOWN_EXT,
    KP_TREE_LEAF_EVAL,
    KP_ROOT_EXT,
    KP_REV_COPY,
    KP_PAD_COPY,
    KP_INTERP_WEIGHTS,
    KP_INTERP_LEAF,
    KP_INTERP_PACK,
    KP_INTERP_PW,
    KP_INTERP_SMALL,
    KP_GCD_SG32,
    KP_GCD_TG,
    KP_GCD_DEV,
    KP_ROOTS_F32,
    KP_ROOTS_SG32_F32,
    KP_ZERO_U32,
    KP_WRITE_SUM,
    KP_COUNT
};

static const char *const kPolyKernelNames[KP_COUNT] = {
    "poly_mul_small_k",
    "poly_ntt_fwd_1p",
    "poly_ntt_inv_1p",
    "poly_ntt_fwd_top",
    "poly_ntt_fwd_mid",
    "poly_ntt_fwd_leaf",
    "poly_ntt_fused_leaf_mul",
    "poly_ntt_inv_leaf",
    "poly_ntt_inv_mid",
    "poly_ntt_inv_top",
    "poly_pw_mul_k",
    "poly_inv_up_to_1024_k",
    "poly_inv_shift_hi_k",
    "poly_copy_slice_k",
    "poly_divrem_find_deg_k",
    "poly_divrem_prep_rev_k",
    "poly_divrem_extract_q_k",
    "poly_divrem_sub_r_k",
    "poly_horner_k",
    "poly_tree_leaf_k",
    "poly_tree_pack_up_k",
    "poly_tree_pw_mul_k",
    "poly_tree_finish_up_k",
    "poly_tree_down_pw_k",
    "poly_tree_down_ext_k",
    "poly_tree_leaf_eval_k",
    "poly_root_extract_k",
    "poly_rev_copy_k",
    "poly_pad_copy_k",
    "poly_interp_weights_k",
    "poly_interp_leaf_k",
    "poly_interp_pack_k",
    "poly_interp_pw_k",
    "poly_interp_small_k",
    "poly_gcd_sg32_k",
    "poly_gcd_tg_k",
    "poly_gcd_dev_k",
    "poly_roots_f32_k",
    "poly_roots_sg32_f32_k",
    "poly_zero_u32_k",
    "poly_write_summary_k",
};

@interface BmPolyCtxBufs : NSObject
@property(nonatomic, assign) uint64_t ctxId;
@property(nonatomic, assign) uint64_t lruTick;
@property(nonatomic, strong) id<MTLBuffer> meta;
@property(nonatomic, strong) id<MTLBuffer> twFwd;
@property(nonatomic, strong) id<MTLBuffer> twFwdSh;
@property(nonatomic, strong) id<MTLBuffer> twInv;
@property(nonatomic, strong) id<MTLBuffer> twInvSh;
@property(nonatomic, strong) id<MTLBuffer> powLo;
@property(nonatomic, strong) id<MTLBuffer> powHi;
@property(nonatomic, strong) id<MTLBuffer> ipowLo;
@property(nonatomic, strong) id<MTLBuffer> ipowHi;
@end

@implementation BmPolyCtxBufs
- (void)dealloc
{
    _meta = nil;
    _twFwd = nil;
    _twFwdSh = nil;
    _twInv = nil;
    _twInvSh = nil;
    _powLo = nil;
    _powHi = nil;
    _ipowLo = nil;
    _ipowHi = nil;
}
@end

#define POLY_MAX_DEVS 4u
#define POLY_CTX_LRU_CAP 16u

typedef struct poly_gpu_cache {
    uint64_t registry_id;
    id<MTLComputePipelineState> pso[KP_COUNT];
    BmPolyCtxBufs *ctx_lru[POLY_CTX_LRU_CAP];
    uint64_t lru_clock;
} poly_gpu_cache;

static pthread_mutex_t g_poly_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static poly_gpu_cache g_poly_caches[POLY_MAX_DEVS];
static uint32_t g_poly_cache_count = 0u;

static __attribute__((destructor)) void poly_gpu_cache_cleanup(void)
{
    @autoreleasepool {
        pthread_mutex_lock(&g_poly_cache_lock);
        for (uint32_t i = 0u; i < g_poly_cache_count; i++) {
            for (int k = 0; k < KP_COUNT; k++) g_poly_caches[i].pso[k] = nil;
            for (uint32_t j = 0u; j < POLY_CTX_LRU_CAP; j++) {
                g_poly_caches[i].ctx_lru[j] = nil;
            }
            g_poly_caches[i].registry_id = 0ull;
            g_poly_caches[i].lru_clock = 0ull;
        }
        g_poly_cache_count = 0u;
        pthread_mutex_unlock(&g_poly_cache_lock);
    }
}

static poly_gpu_cache *get_poly_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_poly_cache_lock);
    for (uint32_t i = 0u; i < g_poly_cache_count; i++) {
        if (g_poly_caches[i].registry_id == rid) {
            pthread_mutex_unlock(&g_poly_cache_lock);
            return &g_poly_caches[i];
        }
    }
    pthread_mutex_unlock(&g_poly_cache_lock);

    NSMutableString *src = [[NSMutableString alloc]
        initWithCapacity:sizeof(kPolyMslPart1) + sizeof(kPolyMslPart2) +
                         sizeof(kPolyMslPart3) + 64u];
    [src appendString:[NSString stringWithUTF8String:kPolyMslPart1]];
    [src appendString:[NSString stringWithUTF8String:kPolyMslPart2]];
    [src appendString:[NSString stringWithUTF8String:kPolyMslPart3]];

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        NSString *desc = err != nil ? err.localizedDescription : @"MSL compile failed";
        set_msg(msg, msz, desc.UTF8String);
        return NULL;
    }

    id<MTLComputePipelineState> local_pso[KP_COUNT];
    for (int i = 0; i < KP_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:kPolyKernelNames[i]];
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
        // Strict threadExecutionWidth == 32u guard on simdgroup-32 kernels
        if ((i == KP_GCD_SG32 || i == KP_GCD_TG || i == KP_GCD_DEV ||
             i == KP_ROOTS_SG32_F32) &&
            local_pso[i].threadExecutionWidth != 32u) {
            set_msg(msg, msz, "GPU threadExecutionWidth != 32 for simdgroup kernel");
            return NULL;
        }
    }

    pthread_mutex_lock(&g_poly_cache_lock);
    for (uint32_t i = 0u; i < g_poly_cache_count; i++) {
        if (g_poly_caches[i].registry_id == rid) {
            pthread_mutex_unlock(&g_poly_cache_lock);
            return &g_poly_caches[i];
        }
    }
    if (g_poly_cache_count >= POLY_MAX_DEVS) {
        pthread_mutex_unlock(&g_poly_cache_lock);
        set_msg(msg, msz, "exceeded Metal device cache capacity");
        return NULL;
    }
    poly_gpu_cache *slot = &g_poly_caches[g_poly_cache_count++];
    slot->registry_id = rid;
    for (int i = 0; i < KP_COUNT; i++) slot->pso[i] = local_pso[i];
    slot->lru_clock = 0ull;
    pthread_mutex_unlock(&g_poly_cache_lock);
    return slot;
}

static id<MTLBuffer> make_const_buf(id<MTLDevice> dev, const void *src,
                                    size_t bytes)
{
    if (bytes == 0u) return nil;
    id<MTLBuffer> b = [dev newBufferWithBytes:src
                                       length:bytes
                                      options:MTLResourceStorageModeShared];
    return b;
}

// Pre-encoder context buffer lookup with LRU victim recomputed under lock.
static BmPolyCtxBufs *get_poly_ctx_bufs(poly_gpu_cache *c, id<MTLDevice> dev,
                                        const bm_poly_context *pctx)
{
    const uint64_t cid = bm_poly_ctx_id(pctx);
    pthread_mutex_lock(&g_poly_cache_lock);
    for (uint32_t i = 0u; i < POLY_CTX_LRU_CAP; i++) {
        BmPolyCtxBufs *e = c->ctx_lru[i];
        if (e != nil && e.ctxId == cid) {
            e.lruTick = ++c->lru_clock;
            pthread_mutex_unlock(&g_poly_cache_lock);
            return e;
        }
    }
    pthread_mutex_unlock(&g_poly_cache_lock);

    // Allocate outside cache lock so Metal allocations never serialize lookups
    PolyPrimeMeta meta;
    memset(&meta, 0, sizeof meta);
    meta.p = bm_poly_context_prime(pctx);
    meta.mu = bm_poly_ctx_mu(pctx);
    meta.p_inv = bm_poly_ctx_pinv(pctx);
    meta.r_mod_p = bm_poly_ctx_rmodp(pctx);
    meta.r2_mod_p = bm_poly_ctx_r2modp(pctx);
    meta.s_m1 = bm_poly_ctx_sm1(pctx);
    meta.sh_hi = bm_poly_ctx_shhi(pctx);
    meta.max_lg = bm_poly_ctx_max_lg(pctx);
    meta.tw_cap = bm_poly_ctx_tw_cap(pctx);
    memcpy(meta.n_inv, bm_poly_ctx_ninv(pctx), 23u * sizeof(uint64_t));
    memcpy(meta.n_inv_sh, bm_poly_ctx_ninv_sh(pctx), 23u * sizeof(uint64_t));
    memcpy(meta.n_inv_r, bm_poly_ctx_ninv_r(pctx), 23u * sizeof(uint64_t));
    memcpy(meta.n_inv_r_sh, bm_poly_ctx_ninv_r_sh(pctx), 23u * sizeof(uint64_t));

    const size_t tw_bytes = (size_t)meta.tw_cap * sizeof(uint64_t);
    const size_t pw_bytes = (size_t)POLY_POW_TAB * sizeof(uint64_t);
    BmPolyCtxBufs *b = [[BmPolyCtxBufs alloc] init];
    if (b == nil) return nil;
    b.ctxId = cid;
    b.meta = make_const_buf(dev, &meta, sizeof meta);
    b.twFwd = make_const_buf(dev, bm_poly_ctx_tw_fwd(pctx), tw_bytes);
    b.twFwdSh = make_const_buf(dev, bm_poly_ctx_tw_fwd_sh(pctx), tw_bytes);
    b.twInv = make_const_buf(dev, bm_poly_ctx_tw_inv(pctx), tw_bytes);
    b.twInvSh = make_const_buf(dev, bm_poly_ctx_tw_inv_sh(pctx), tw_bytes);
    b.powLo = make_const_buf(dev, bm_poly_ctx_pow_lo(pctx), pw_bytes);
    b.powHi = make_const_buf(dev, bm_poly_ctx_pow_hi(pctx), pw_bytes);
    b.ipowLo = make_const_buf(dev, bm_poly_ctx_ipow_lo(pctx), pw_bytes);
    b.ipowHi = make_const_buf(dev, bm_poly_ctx_ipow_hi(pctx), pw_bytes);
    if (!b.meta || !b.twFwd || !b.twFwdSh || !b.twInv || !b.twInvSh ||
        !b.powLo || !b.powHi || !b.ipowLo || !b.ipowHi) {
        return nil;
    }

    // Re-acquire lock, check for duplicate insert, and recompute LRU victim
    pthread_mutex_lock(&g_poly_cache_lock);
    uint32_t victim = 0u;
    uint64_t min_tick = UINT64_MAX;
    for (uint32_t i = 0u; i < POLY_CTX_LRU_CAP; i++) {
        BmPolyCtxBufs *e = c->ctx_lru[i];
        if (e != nil && e.ctxId == cid) {
            e.lruTick = ++c->lru_clock;
            pthread_mutex_unlock(&g_poly_cache_lock);
            return e;
        }
        if (e == nil) {
            victim = i;
            min_tick = 0ull;
        } else if (e.lruTick < min_tick) {
            min_tick = e.lruTick;
            victim = i;
        }
    }
    b.lruTick = ++c->lru_clock;
    c->ctx_lru[victim] = b;
    pthread_mutex_unlock(&g_poly_cache_lock);
    return b;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

enum {
    SC_MID_A = 0,
    SC_MID_B,
    SC_MID_C,
    SC_INV_A,
    SC_INV_B,
    SC_INV_E,
    SC_DIV_DEG,
    SC_DIV_REVA,
    SC_DIV_REVB,
    SC_DIV_INVB,
    SC_DIV_PROD,
    SC_DIV_QTR,
    SC_DIV_BTR,
    SC_TREE_COEFF,
    SC_TREE_NTT,
    SC_TREE_U0,
    SC_TREE_U1,
    SC_TREE_W,
    SC_TREE_MROOT,
    SC_TREE_REVM,
    SC_TREE_MDER,
    SC_TREE_PRED,
    SC_TREE_INVM,
    SC_TREE_INVREV,
    SC_TREE_DVALS,
    SC_TREE_WEIGHTS,
    SC_GCD_WS,
    SC_PRIV_COUNT
};

enum {
    SH_STAT = 0,
    SH_COUNT = 1
};

typedef struct poly_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} poly_need;

@interface BmPolyScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmPolyScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_buf(id<MTLBuffer> __strong *slot, id<MTLDevice> dev,
                      size_t bytes, MTLResourceOptions opts)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (*slot == nil || (*slot).length < need) {
        *slot = nil;
        *slot = [dev newBufferWithLength:need options:opts];
    }
    return *slot != nil;
}

static int sc_prepare(BmPolyScratch *sc, id<MTLDevice> dev,
                      const poly_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need->priv[i] > (size_t)UINT32_MAX) return 0;
        if (need->priv[i] > POLY_SCRATCH_MAX_TOTAL - total) return 0;
        total += need->priv[i];
    }
    for (int i = 0; i < SH_COUNT; i++) {
        if (need->sh[i] > (size_t)UINT32_MAX) return 0;
        if (need->sh[i] > POLY_SCRATCH_MAX_TOTAL - total) return 0;
        total += need->sh[i];
    }
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need->priv[i] > 0u &&
            !ensure_buf(&sc->_priv[i], dev, need->priv[i],
                        MTLResourceStorageModePrivate)) {
            return 0;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        if (need->sh[i] > 0u &&
            !ensure_buf(&sc->_sh[i], dev, need->sh[i],
                        MTLResourceStorageModeShared)) {
            return 0;
        }
    }
    return 1;
}

@interface BmPolyScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmPolyScratch *> *_slots;
}
- (BmPolyScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmPolyScratch *)sc;
@end

@implementation BmPolyScratchPool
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
- (BmPolyScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmPolyScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmPolyScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmPolyScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0ull;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmPolyScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    [_slots addObject:sc];
    NSUInteger i = 0u;
    while (_slots.count > POLY_POOL_KEEP && i < _slots.count) {
        BmPolyScratch *cand = _slots[i];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            [_slots removeObjectAtIndex:i];
        } else {
            i++;
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine Lifecycle, Shape-Keyed Adaptive HETERO Calibration, & Core Encoders
// ---------------------------------------------------------------------------

enum {
    POP_MUL = 0,
    POP_INV = 1,
    POP_DIVREM = 2,
    POP_EVAL = 3,
    POP_INTERP = 4,
    POP_GCD = 5,
    POP_ROOTS = 6,
    POP_COUNT = 7
};

typedef struct poly_hetero_state {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} poly_hetero_state;

struct bm_gpu_poly {
    bm_poly_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    poly_gpu_cache *cache;
    BmPolyScratch *sync_scratch;
    BmPolyScratchPool *encode_pool;
    float user_split_frac;
    poly_hetero_state hetero[POP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_poly_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static poly_gpu_cache *lazy_cache_build(bm_gpu_poly *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    poly_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_poly_build_lock);
    if (c->cache == NULL) {
        poly_gpu_cache *built = get_poly_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    poly_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_poly_build_lock);
    return out;
}

static poly_gpu_cache *lazy_cache_get(const bm_gpu_poly *ctx_in)
{
    return lazy_cache_build((bm_gpu_poly *)ctx_in, NULL, 0u);
}

static void poly_ntt_factor(uint32_t N, uint32_t *M1, uint32_t *M2,
                            uint32_t *M3, uint32_t *k1, uint32_t *k2,
                            uint32_t *k3)
{
    const uint32_t lg = log2_u32(N);
    if (N <= 2048u) {
        *M1 = N; *M2 = 1u; *M3 = 1u;
        *k1 = lg; *k2 = 0u; *k3 = 0u;
    } else if (N <= 65536u) {
        *k1 = lg >> 1;
        *k2 = lg - *k1;
        *k3 = 0u;
        *M1 = 1u << *k1;
        *M2 = 1u << *k2;
        *M3 = 1u;
    } else {
        // 2^17..2^22: M1 <= 128, M2 <= 128, M3 in [32, 256]
        if (lg == 17u) { *k1 = 6u; *k2 = 6u; *k3 = 5u; }
        else if (lg == 18u) { *k1 = 6u; *k2 = 6u; *k3 = 6u; }
        else if (lg == 19u) { *k1 = 6u; *k2 = 6u; *k3 = 7u; }
        else if (lg == 20u) { *k1 = 6u; *k2 = 7u; *k3 = 7u; }
        else if (lg == 21u) { *k1 = 7u; *k2 = 7u; *k3 = 7u; }
        else { *k1 = 7u; *k2 = 7u; *k3 = 8u; }
        *M1 = 1u << *k1;
        *M2 = 1u << *k2;
        *M3 = 1u << *k3;
    }
}

typedef struct MulSmallP {
    uint32_t len_a, len_b, len_o, N;
    uint32_t lg_n, batch, is_sq, tg_sz;
    uint32_t a_off_w, b_off_w, o_off_w, pad;
} MulSmallP;

typedef struct NttP {
    uint32_t N, lg_n, batch, tg_sz;
    uint32_t M1, M2, M3, k1;
    uint32_t k2, k3, in_len, in_stride;
    uint32_t out_len, out_stride, in_off_w, out_off_w;
    uint32_t flags, src_shift, pad0, pad1;
} NttP;

typedef struct PwP { uint32_t total, negate, pad0, pad1; } PwP;
typedef struct InvBaseP {
    uint32_t len_a, n_out, batch, a_off_w;
    uint32_t o_off_w, pad0, pad1, pad2;
} InvBaseP;
typedef struct InvHalfP { uint32_t m, batch, pad0, pad1; } InvHalfP;
typedef struct CopySliceP {
    uint32_t cnt, src_start, src_stride, dst_start;
    uint32_t dst_stride, batch, src_off_w, dst_off_w;
} CopySliceP;
typedef struct DivDegP {
    uint32_t len_a, len_b, batch, a_off_w, b_off_w, pad;
} DivDegP;
typedef struct DivPrepP {
    uint32_t len_a, len_b, n_inv, batch, a_off_w, b_off_w, pad0, pad1;
} DivPrepP;
typedef struct DivExtQP {
    uint32_t len_a, len_b, prod_stride, rem_len, batch, b_off_w, q_off_w, pad;
} DivExtQP;
typedef struct DivSubRP {
    uint32_t len_a, len_b, qb_stride, batch, a_off_w, r_off_w, pad0, pad1;
} DivSubRP;
typedef struct HornerP {
    uint32_t len_p, m, batch, p_off_w, x_off_w, o_off_w, pad0, pad1;
} HornerP;
typedef struct TreeLeafP { uint32_t m, K, batch, x_off_w; } TreeLeafP;
typedef struct TreeLvlP {
    uint32_t m, K, s, batch, src_lvl_off, dst_lvl_off, ntt_lvl_off, pad;
} TreeLvlP;
typedef struct TreeLeafEvalP {
    uint32_t m, K, batch, x_off_w, o_off_w, pad;
} TreeLeafEvalP;
typedef struct RootPrepP {
    uint32_t m, K, batch, root_lvl_off, len_p, p_off_w, pad0, pad1;
} RootPrepP;
typedef struct RevCopyP {
    uint32_t m, batch, src_stride, dst_stride, src_off_w, pad;
} RevCopyP;
typedef struct PadCopyP {
    uint32_t src_len, dst_len, src_stride, dst_stride;
    uint32_t src_start, batch, src_off_w, dst_off_w;
} PadCopyP;
typedef struct WeightsP { uint32_t n, batch, y_off_w, pad; } WeightsP;
typedef struct InterpSmallP {
    uint32_t n, batch, x_off_w, y_off_w, o_off_w, pad;
} InterpSmallP;
typedef struct GcdP {
    uint32_t len_a, len_b, lg, cap;
    uint32_t batch, want_u, want_v, pairs_per_tg;
    uint32_t a_off_w, b_off_w, g_off_w, u_off_w;
    uint32_t v_off_w, pad0, pad1, pad2;
} GcdP;
typedef struct RootsP {
    uint32_t deg, pow2_deg, batch, flags;
    uint32_t max_iters, c_off_f, r_off_f, tg_sz;
    float tol; uint32_t pad0, pad1, pad2;
} RootsP;
typedef struct ZeroU32P { uint32_t count, off_w; } ZeroU32P;
typedef struct SumP {
    uint32_t items, out_dim, metric, sum_off_w, use_stat, pad;
} SumP;

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, poly_gpu_cache *c,
                         id<MTLBuffer> dst, uint32_t off_w, uint32_t count)
{
    if (count == 0u) return;
    ZeroU32P zp = {count, off_w};
    [enc setComputePipelineState:c->pso[KP_ZERO_U32]];
    [enc setBuffer:dst offset:0u atIndex:0u];
    [enc setBytes:&zp length:sizeof zp atIndex:1u];
    const uint32_t tg = count < 256u ? count : 256u;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(count, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void enc_write_summary(id<MTLComputeCommandEncoder> enc,
                              poly_gpu_cache *c, id<MTLBuffer> stat_b,
                              id<MTLBuffer> sum_b, size_t sum_off,
                              uint32_t items, uint32_t out_dim,
                              uint32_t metric, uint32_t use_stat)
{
    if (sum_b == nil) return;
    SumP sp = {items, out_dim, metric, (uint32_t)(sum_off >> 2), use_stat, 0u};
    [enc setComputePipelineState:c->pso[KP_WRITE_SUM]];
    [enc setBuffer:stat_b offset:0u atIndex:0u];
    [enc setBuffer:sum_b offset:0u atIndex:1u];
    [enc setBytes:&sp length:sizeof sp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

// General Forward Cyclic NTT (N >= 2, supports in_len/in_stride zero-pad).
// For N > 2048 uses mid_a (and mid_b if 3-pass) of size batch * N * 8.
static void enc_ntt_fwd(id<MTLComputeCommandEncoder> enc, poly_gpu_cache *c,
                        BmPolyCtxBufs *cb, id<MTLBuffer> in_b, size_t in_off,
                        uint32_t in_len, uint32_t in_stride,
                        id<MTLBuffer> out_b, size_t out_off,
                        uint32_t out_stride, id<MTLBuffer> mid_a,
                        id<MTLBuffer> mid_b, uint32_t N, uint32_t batch,
                        uint32_t flags)
{
    uint32_t M1, M2, M3, k1, k2, k3;
    poly_ntt_factor(N, &M1, &M2, &M3, &k1, &k2, &k3);
    const uint32_t lg = log2_u32(N);
    NttP P = {
        N, lg, batch, 0u,
        M1, M2, M3, k1,
        k2, k3, in_len, in_stride,
        N, out_stride, (uint32_t)(in_off >> 2), (uint32_t)(out_off >> 2),
        flags, 0u, 0u, 0u
    };
    if (N <= 2048u) {
        uint32_t tg = N >> 1;
        if (tg < 32u) tg = 32u;
        if (tg > 256u) tg = 256u;
        P.tg_sz = tg;
        [enc setComputePipelineState:c->pso[KP_NTT_FWD_1P]];
        [enc setBuffer:in_b offset:0u atIndex:0u];
        [enc setBuffer:out_b offset:0u atIndex:1u];
        [enc setBuffer:cb.twFwd offset:0u atIndex:2u];
        [enc setBuffer:cb.twFwdSh offset:0u atIndex:3u];
        [enc setBuffer:cb.meta offset:0u atIndex:4u];
        [enc setBytes:&P length:sizeof P atIndex:5u];
        [enc setThreadgroupMemoryLength:(size_t)N * sizeof(uint64_t) atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        return;
    }
    // Pass 1: Top k1 stages -> mid_a
    const uint32_t tc1 = (M1 <= 128u) ? 16u : 8u;
    const uint32_t stride1 = M2 * M3;
    [enc setComputePipelineState:c->pso[KP_NTT_FWD_TOP]];
    [enc setBuffer:in_b offset:0u atIndex:0u];
    [enc setBuffer:mid_a offset:0u atIndex:1u];
    [enc setBuffer:cb.twFwd offset:0u atIndex:2u];
    [enc setBuffer:cb.twFwdSh offset:0u atIndex:3u];
    [enc setBuffer:cb.meta offset:0u atIndex:4u];
    [enc setBytes:&P length:sizeof P atIndex:5u];
    [enc setThreadgroupMemoryLength:(size_t)M1 * tc1 * sizeof(uint64_t) atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(stride1 / tc1, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    id<MTLBuffer> leaf_in = mid_a;
    if (k3 > 0u) {
        // Pass 2: Middle k2 stages mid_a -> mid_b
        const uint32_t tc2 = (M2 <= 128u) ? 16u : 8u;
        [enc setComputePipelineState:c->pso[KP_NTT_FWD_MID]];
        [enc setBuffer:mid_a offset:0u atIndex:0u];
        [enc setBuffer:mid_b offset:0u atIndex:1u];
        [enc setBuffer:cb.twFwd offset:0u atIndex:2u];
        [enc setBuffer:cb.twFwdSh offset:0u atIndex:3u];
        [enc setBuffer:cb.meta offset:0u atIndex:4u];
        [enc setBytes:&P length:sizeof P atIndex:5u];
        [enc setThreadgroupMemoryLength:(size_t)M2 * tc2 * sizeof(uint64_t) atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(M3 / tc2, M1, batch)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        leaf_in = mid_b;
    }
    // Final leaf pass -> out_b
    const uint32_t M_leaf = (k3 > 0u) ? M3 : M2;
    const uint32_t M_pre = N / M_leaf;
    const uint32_t pack = 1024u / M_leaf;
    [enc setComputePipelineState:c->pso[KP_NTT_FWD_LEAF]];
    [enc setBuffer:leaf_in offset:0u atIndex:0u];
    [enc setBuffer:out_b offset:0u atIndex:1u];
    [enc setBuffer:cb.twFwd offset:0u atIndex:2u];
    [enc setBuffer:cb.twFwdSh offset:0u atIndex:3u];
    [enc setBuffer:cb.powLo offset:0u atIndex:4u];
    [enc setBuffer:cb.powHi offset:0u atIndex:5u];
    [enc setBuffer:cb.meta offset:0u atIndex:6u];
    [enc setBytes:&P length:sizeof P atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(M_pre / pack, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

// General Inverse Cyclic NTT (N >= 2, supports out_len/out_stride/src_shift).
static void enc_ntt_inv(id<MTLComputeCommandEncoder> enc, poly_gpu_cache *c,
                        BmPolyCtxBufs *cb, id<MTLBuffer> in_b, size_t in_off,
                        uint32_t in_stride, id<MTLBuffer> out_b, size_t out_off,
                        uint32_t out_len, uint32_t out_stride,
                        id<MTLBuffer> mid_a, id<MTLBuffer> mid_b, uint32_t N,
                        uint32_t batch, uint32_t flags, uint32_t src_shift)
{
    uint32_t M1, M2, M3, k1, k2, k3;
    poly_ntt_factor(N, &M1, &M2, &M3, &k1, &k2, &k3);
    const uint32_t lg = log2_u32(N);
    NttP P = {
        N, lg, batch, 0u,
        M1, M2, M3, k1,
        k2, k3, N, in_stride,
        out_len, out_stride, (uint32_t)(in_off >> 2), (uint32_t)(out_off >> 2),
        flags, src_shift, 0u, 0u
    };
    if (N <= 2048u) {
        uint32_t tg = N >> 1;
        if (tg < 32u) tg = 32u;
        if (tg > 256u) tg = 256u;
        P.tg_sz = tg;
        [enc setComputePipelineState:c->pso[KP_NTT_INV_1P]];
        [enc setBuffer:in_b offset:0u atIndex:0u];
        [enc setBuffer:out_b offset:0u atIndex:1u];
        [enc setBuffer:cb.twInv offset:0u atIndex:2u];
        [enc setBuffer:cb.twInvSh offset:0u atIndex:3u];
        [enc setBuffer:cb.meta offset:0u atIndex:4u];
        [enc setBytes:&P length:sizeof P atIndex:5u];
        [enc setThreadgroupMemoryLength:(size_t)N * sizeof(uint64_t) atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        return;
    }
    const uint32_t M_leaf = (k3 > 0u) ? M3 : M2;
    const uint32_t M_pre = N / M_leaf;
    const uint32_t pack = 1024u / M_leaf;
    [enc setComputePipelineState:c->pso[KP_NTT_INV_LEAF]];
    [enc setBuffer:in_b offset:0u atIndex:0u];
    [enc setBuffer:mid_a offset:0u atIndex:1u];
    [enc setBuffer:cb.twInv offset:0u atIndex:2u];
    [enc setBuffer:cb.twInvSh offset:0u atIndex:3u];
    [enc setBuffer:cb.ipowLo offset:0u atIndex:4u];
    [enc setBuffer:cb.ipowHi offset:0u atIndex:5u];
    [enc setBuffer:cb.meta offset:0u atIndex:6u];
    [enc setBytes:&P length:sizeof P atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(M_pre / pack, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    id<MTLBuffer> top_in = mid_a;
    if (k3 > 0u) {
        const uint32_t tc2 = (M2 <= 128u) ? 16u : 8u;
        [enc setComputePipelineState:c->pso[KP_NTT_INV_MID]];
        [enc setBuffer:mid_a offset:0u atIndex:0u];
        [enc setBuffer:mid_b offset:0u atIndex:1u];
        [enc setBuffer:cb.twInv offset:0u atIndex:2u];
        [enc setBuffer:cb.twInvSh offset:0u atIndex:3u];
        [enc setBuffer:cb.meta offset:0u atIndex:4u];
        [enc setBytes:&P length:sizeof P atIndex:5u];
        [enc setThreadgroupMemoryLength:(size_t)M2 * tc2 * sizeof(uint64_t) atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(M3 / tc2, M1, batch)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        top_in = mid_b;
    }
    const uint32_t tc1 = (M1 <= 128u) ? 16u : 8u;
    const uint32_t stride1 = M2 * M3;
    [enc setComputePipelineState:c->pso[KP_NTT_INV_TOP]];
    [enc setBuffer:top_in offset:0u atIndex:0u];
    [enc setBuffer:out_b offset:0u atIndex:1u];
    [enc setBuffer:cb.twInv offset:0u atIndex:2u];
    [enc setBuffer:cb.twInvSh offset:0u atIndex:3u];
    [enc setBuffer:cb.meta offset:0u atIndex:4u];
    [enc setBytes:&P length:sizeof P atIndex:5u];
    [enc setThreadgroupMemoryLength:(size_t)M1 * tc1 * sizeof(uint64_t) atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(stride1 / tc1, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

// Fused polynomial multiplication (1-pass for N <= 2048, fused leaf for N >= 4096).
static void enc_poly_mul_core(id<MTLComputeCommandEncoder> enc,
                              poly_gpu_cache *c, BmPolyCtxBufs *cb,
                              BmPolyScratch *sc, id<MTLBuffer> a_b,
                              size_t a_off, uint32_t len_a, id<MTLBuffer> b_b,
                              size_t b_off, uint32_t len_b,
                              id<MTLBuffer> out_b, size_t out_off,
                              uint32_t batch)
{
    const uint32_t len_o = len_a + len_b - 1u;
    uint32_t N = next_pow2_u32(len_o);
    if (N < 2u) N = 2u;
    const uint32_t lg = log2_u32(N);
    const uint32_t is_sq = (a_b == b_b && a_off == b_off && len_a == len_b) ? 1u : 0u;

    if (N <= 2048u) {
        uint32_t tg = N >> 1;
        if (tg < 32u) tg = 32u;
        if (tg > 256u) tg = 256u;
        MulSmallP mp = {
            len_a, len_b, len_o, N,
            lg, batch, is_sq, tg,
            (uint32_t)(a_off >> 2), (uint32_t)(b_off >> 2),
            (uint32_t)(out_off >> 2), 0u
        };
        [enc setComputePipelineState:c->pso[KP_MUL_SMALL]];
        [enc setBuffer:a_b offset:0u atIndex:0u];
        [enc setBuffer:b_b offset:0u atIndex:1u];
        [enc setBuffer:out_b offset:0u atIndex:2u];
        [enc setBuffer:cb.twFwd offset:0u atIndex:3u];
        [enc setBuffer:cb.twFwdSh offset:0u atIndex:4u];
        [enc setBuffer:cb.twInv offset:0u atIndex:5u];
        [enc setBuffer:cb.twInvSh offset:0u atIndex:6u];
        [enc setBuffer:cb.meta offset:0u atIndex:7u];
        [enc setBytes:&mp length:sizeof mp atIndex:8u];
        [enc setThreadgroupMemoryLength:(size_t)N * sizeof(uint64_t) atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        return;
    }

    uint32_t M1, M2, M3, k1, k2, k3;
    poly_ntt_factor(N, &M1, &M2, &M3, &k1, &k2, &k3);
    const uint32_t tc1 = (M1 <= 128u) ? 16u : 8u;
    const uint32_t stride1 = M2 * M3;
    id<MTLBuffer> mid_a = sc->_priv[SC_MID_A];
    id<MTLBuffer> mid_b = sc->_priv[SC_MID_B];
    id<MTLBuffer> mid_c = sc->_priv[SC_MID_C];

    NttP Pa = {
        N, lg, batch, 0u, M1, M2, M3, k1, k2, k3, len_a, len_a,
        len_o, len_o, (uint32_t)(a_off >> 2), (uint32_t)(out_off >> 2),
        1u | (is_sq ? 16u : 0u), 0u, 0u, 0u
    };
    // A: top -> mid_a (and if 3-pass, mid_a -> mid_c)
    [enc setComputePipelineState:c->pso[KP_NTT_FWD_TOP]];
    [enc setBuffer:a_b offset:0u atIndex:0u];
    [enc setBuffer:mid_a offset:0u atIndex:1u];
    [enc setBuffer:cb.twFwd offset:0u atIndex:2u];
    [enc setBuffer:cb.twFwdSh offset:0u atIndex:3u];
    [enc setBuffer:cb.meta offset:0u atIndex:4u];
    [enc setBytes:&Pa length:sizeof Pa atIndex:5u];
    [enc setThreadgroupMemoryLength:(size_t)M1 * tc1 * sizeof(uint64_t) atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(stride1 / tc1, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    id<MTLBuffer> leaf_a = mid_a;
    if (k3 > 0u) {
        const uint32_t tc2 = (M2 <= 128u) ? 16u : 8u;
        [enc setComputePipelineState:c->pso[KP_NTT_FWD_MID]];
        [enc setBuffer:mid_a offset:0u atIndex:0u];
        [enc setBuffer:mid_c offset:0u atIndex:1u];
        [enc setBuffer:cb.twFwd offset:0u atIndex:2u];
        [enc setBuffer:cb.twFwdSh offset:0u atIndex:3u];
        [enc setBuffer:cb.meta offset:0u atIndex:4u];
        [enc setBytes:&Pa length:sizeof Pa atIndex:5u];
        [enc setThreadgroupMemoryLength:(size_t)M2 * tc2 * sizeof(uint64_t) atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(M3 / tc2, M1, batch)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        leaf_a = mid_c;
    }

    id<MTLBuffer> leaf_b = leaf_a;
    if (!is_sq) {
        NttP Pb = Pa;
        Pb.in_len = len_b;
        Pb.in_stride = len_b;
        Pb.in_off_w = (uint32_t)(b_off >> 2);
        [enc setComputePipelineState:c->pso[KP_NTT_FWD_TOP]];
        [enc setBuffer:b_b offset:0u atIndex:0u];
        [enc setBuffer:mid_b offset:0u atIndex:1u];
        [enc setBuffer:cb.twFwd offset:0u atIndex:2u];
        [enc setBuffer:cb.twFwdSh offset:0u atIndex:3u];
        [enc setBuffer:cb.meta offset:0u atIndex:4u];
        [enc setBytes:&Pb length:sizeof Pb atIndex:5u];
        [enc setThreadgroupMemoryLength:(size_t)M1 * tc1 * sizeof(uint64_t) atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(stride1 / tc1, batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        leaf_b = mid_b;
        if (k3 > 0u) {
            const uint32_t tc2 = (M2 <= 128u) ? 16u : 8u;
            [enc setComputePipelineState:c->pso[KP_NTT_FWD_MID]];
            [enc setBuffer:mid_b offset:0u atIndex:0u];
            [enc setBuffer:mid_a offset:0u atIndex:1u];
            [enc setBuffer:cb.twFwd offset:0u atIndex:2u];
            [enc setBuffer:cb.twFwdSh offset:0u atIndex:3u];
            [enc setBuffer:cb.meta offset:0u atIndex:4u];
            [enc setBytes:&Pb length:sizeof Pb atIndex:5u];
            [enc setThreadgroupMemoryLength:(size_t)M2 * tc2 * sizeof(uint64_t) atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(M3 / tc2, M1, batch)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            leaf_b = mid_a;
        }
    }

    // Fused leaf forward + mul_mont + leaf inverse -> leaf_out
    id<MTLBuffer> leaf_out = (k3 > 0u) ? mid_b : mid_c;
    const uint32_t M_leaf = (k3 > 0u) ? M3 : M2;
    const uint32_t M_pre = N / M_leaf;
    const uint32_t pack = 1024u / M_leaf;
    [enc setComputePipelineState:c->pso[KP_NTT_FUSED_LEAF_MUL]];
    [enc setBuffer:leaf_a offset:0u atIndex:0u];
    [enc setBuffer:leaf_b offset:0u atIndex:1u];
    [enc setBuffer:leaf_out offset:0u atIndex:2u];
    [enc setBuffer:cb.twFwd offset:0u atIndex:3u];
    [enc setBuffer:cb.twFwdSh offset:0u atIndex:4u];
    [enc setBuffer:cb.twInv offset:0u atIndex:5u];
    [enc setBuffer:cb.twInvSh offset:0u atIndex:6u];
    [enc setBuffer:cb.powLo offset:0u atIndex:7u];
    [enc setBuffer:cb.powHi offset:0u atIndex:8u];
    [enc setBuffer:cb.ipowLo offset:0u atIndex:9u];
    [enc setBuffer:cb.ipowHi offset:0u atIndex:10u];
    [enc setBuffer:cb.meta offset:0u atIndex:11u];
    [enc setBytes:&Pa length:sizeof Pa atIndex:12u];
    [enc dispatchThreadgroups:MTLSizeMake(M_pre / pack, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    id<MTLBuffer> top_in = leaf_out;
    if (k3 > 0u) {
        const uint32_t tc2 = (M2 <= 128u) ? 16u : 8u;
        [enc setComputePipelineState:c->pso[KP_NTT_INV_MID]];
        [enc setBuffer:leaf_out offset:0u atIndex:0u];
        [enc setBuffer:mid_a offset:0u atIndex:1u];
        [enc setBuffer:cb.twInv offset:0u atIndex:2u];
        [enc setBuffer:cb.twInvSh offset:0u atIndex:3u];
        [enc setBuffer:cb.meta offset:0u atIndex:4u];
        [enc setBytes:&Pa length:sizeof Pa atIndex:5u];
        [enc setThreadgroupMemoryLength:(size_t)M2 * tc2 * sizeof(uint64_t) atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(M3 / tc2, M1, batch)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        top_in = mid_a;
    }
    [enc setComputePipelineState:c->pso[KP_NTT_INV_TOP]];
    [enc setBuffer:top_in offset:0u atIndex:0u];
    [enc setBuffer:out_b offset:0u atIndex:1u];
    [enc setBuffer:cb.twInv offset:0u atIndex:2u];
    [enc setBuffer:cb.twInvSh offset:0u atIndex:3u];
    [enc setBuffer:cb.meta offset:0u atIndex:4u];
    [enc setBytes:&Pa length:sizeof Pa atIndex:5u];
    [enc setThreadgroupMemoryLength:(size_t)M1 * tc1 * sizeof(uint64_t) atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(stride1 / tc1, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

// Single-CB Newton power-series inversion B = A^-1 mod (x^n_out, p)
static void enc_poly_inv_core(id<MTLComputeCommandEncoder> enc,
                              poly_gpu_cache *c, BmPolyCtxBufs *cb,
                              BmPolyScratch *sc, id<MTLBuffer> a_b,
                              size_t a_off, uint32_t len_a, uint32_t n_out,
                              id<MTLBuffer> out_b, size_t out_off,
                              uint32_t batch)
{
    InvBaseP ip = {
        len_a, n_out, batch, (uint32_t)(a_off >> 2),
        (uint32_t)(out_off >> 2), 0u, 0u, 0u
    };
    [enc setComputePipelineState:c->pso[KP_INV_1024]];
    [enc setBuffer:a_b offset:0u atIndex:0u];
    [enc setBuffer:out_b offset:0u atIndex:1u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
    [enc setBuffer:cb.twFwd offset:0u atIndex:3u];
    [enc setBuffer:cb.twFwdSh offset:0u atIndex:4u];
    [enc setBuffer:cb.twInv offset:0u atIndex:5u];
    [enc setBuffer:cb.twInvSh offset:0u atIndex:6u];
    [enc setBuffer:cb.meta offset:0u atIndex:7u];
    [enc setBytes:&ip length:sizeof ip atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (n_out <= 1024u) return;

    id<MTLBuffer> buf_a = sc->_priv[SC_INV_A];
    id<MTLBuffer> buf_b = sc->_priv[SC_INV_B];
    id<MTLBuffer> buf_e = sc->_priv[SC_INV_E];
    id<MTLBuffer> mid_a = sc->_priv[SC_MID_A];
    id<MTLBuffer> mid_b = sc->_priv[SC_MID_B];

    uint32_t m = 1024u;
    while (m < n_out) {
        const uint32_t n2 = m << 1;
        const uint32_t L = n2 < n_out ? n2 : n_out;
        const uint32_t alen = L < len_a ? L : len_a;

        // 1. buf_a = NTT_{2m}(A[0..alen-1])
        enc_ntt_fwd(enc, c, cb, a_b, a_off, alen, len_a, buf_a, 0u, n2, mid_a,
                    mid_b, n2, batch, 0u);
        // 2. buf_b = NTT_{2m}(B[0..m-1])
        enc_ntt_fwd(enc, c, cb, out_b, out_off, m, n_out, buf_b, 0u, n2, mid_a,
                    mid_b, n2, batch, 0u);
        // 3. buf_e = buf_a * buf_b (Montgomery pointwise)
        const uint32_t tot = batch * n2;
        PwP pwp = {tot, 0u, 0u, 0u};
        [enc setComputePipelineState:c->pso[KP_PW_MUL]];
        [enc setBuffer:buf_a offset:0u atIndex:0u];
        [enc setBuffer:buf_b offset:0u atIndex:1u];
        [enc setBuffer:buf_e offset:0u atIndex:2u];
        [enc setBuffer:cb.meta offset:0u atIndex:3u];
        [enc setBytes:&pwp length:sizeof pwp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(tot, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        // 4. buf_a = INTT_{2m}(buf_e), shift high half [m..2m) -> buf_e[0..m)
        enc_ntt_inv(enc, c, cb, buf_e, 0u, n2, buf_a, 0u, n2, n2, mid_a, mid_b,
                    n2, batch, 1u, 0u);
        InvHalfP ihp = {m, batch, 0u, 0u};
        [enc setComputePipelineState:c->pso[KP_INV_SHIFT_HI]];
        [enc setBuffer:buf_a offset:0u atIndex:0u];
        [enc setBuffer:buf_e offset:0u atIndex:1u];
        [enc setBytes:&ihp length:sizeof ihp atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n2, 256u), batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        // 5. buf_a = NTT_{2m}(buf_e)
        enc_ntt_fwd(enc, c, cb, buf_e, 0u, m, n2, buf_a, 0u, n2, mid_a, mid_b,
                    n2, batch, 0u);
        // 6. buf_e = -buf_b * buf_a
        pwp.negate = 1u;
        [enc setComputePipelineState:c->pso[KP_PW_MUL]];
        [enc setBuffer:buf_b offset:0u atIndex:0u];
        [enc setBuffer:buf_a offset:0u atIndex:1u];
        [enc setBuffer:buf_e offset:0u atIndex:2u];
        [enc setBuffer:cb.meta offset:0u atIndex:3u];
        [enc setBytes:&pwp length:sizeof pwp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(tot, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        // 7. buf_a = INTT_{2m}(buf_e) -> copy [0..L-m) into out[m..L)
        enc_ntt_inv(enc, c, cb, buf_e, 0u, n2, buf_a, 0u, L - m, n2, mid_a,
                    mid_b, n2, batch, 1u, 0u);
        CopySliceP csp = {
            L - m, 0u, n2, m, n_out, batch, 0u, (uint32_t)(out_off >> 2)
        };
        [enc setComputePipelineState:c->pso[KP_COPY_SLICE]];
        [enc setBuffer:buf_a offset:0u atIndex:0u];
        [enc setBuffer:out_b offset:0u atIndex:1u];
        [enc setBytes:&csp length:sizeof csp atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(L - m, 256u), batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        m = n2;
    }
}

// Single-CB Sieveking-Kung Euclidean divrem (handles trailing zeros & private bufs)
static void enc_poly_divrem_core(id<MTLComputeCommandEncoder> enc,
                                 poly_gpu_cache *c, BmPolyCtxBufs *cb,
                                 BmPolyScratch *sc, id<MTLBuffer> a_b,
                                 size_t a_off, uint32_t len_a,
                                 id<MTLBuffer> b_b, size_t b_off,
                                 uint32_t len_b, id<MTLBuffer> q_b,
                                 size_t q_off, id<MTLBuffer> r_b, size_t r_off,
                                 uint32_t n_inv_max, uint32_t batch)
{
    id<MTLBuffer> deg_ab = sc->_priv[SC_DIV_DEG];
    id<MTLBuffer> rev_a = sc->_priv[SC_DIV_REVA];
    id<MTLBuffer> rev_b = sc->_priv[SC_DIV_REVB];
    id<MTLBuffer> inv_b = sc->_priv[SC_DIV_INVB];
    id<MTLBuffer> prod = sc->_priv[SC_DIV_PROD];
    id<MTLBuffer> q_tr = sc->_priv[SC_DIV_QTR];
    id<MTLBuffer> b_tr = sc->_priv[SC_DIV_BTR];

    enc_zero_u32(enc, c, deg_ab, 0u, 2u * batch);
    DivDegP dp = {
        len_a, len_b, batch, (uint32_t)(a_off >> 2), (uint32_t)(b_off >> 2), 0u
    };
    const uint32_t max_l = len_a > len_b ? len_a : len_b;
    [enc setComputePipelineState:c->pso[KP_DIV_FIND_DEG]];
    [enc setBuffer:a_b offset:0u atIndex:0u];
    [enc setBuffer:b_b offset:0u atIndex:1u];
    [enc setBuffer:deg_ab offset:0u atIndex:2u];
    [enc setBuffer:cb.meta offset:0u atIndex:3u];
    [enc setBytes:&dp length:sizeof dp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(max_l, 256u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    DivPrepP pp = {
        len_a, len_b, n_inv_max, batch,
        (uint32_t)(a_off >> 2), (uint32_t)(b_off >> 2), 0u, 0u
    };
    [enc setComputePipelineState:c->pso[KP_DIV_PREP_REV]];
    [enc setBuffer:a_b offset:0u atIndex:0u];
    [enc setBuffer:b_b offset:0u atIndex:1u];
    [enc setBuffer:deg_ab offset:0u atIndex:2u];
    [enc setBuffer:rev_a offset:0u atIndex:3u];
    [enc setBuffer:rev_b offset:0u atIndex:4u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5u];
    [enc setBuffer:cb.meta offset:0u atIndex:6u];
    [enc setBytes:&pp length:sizeof pp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_inv_max, 256u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    enc_poly_inv_core(enc, c, cb, sc, rev_b, 0u, n_inv_max, n_inv_max, inv_b,
                      0u, batch);
    enc_poly_mul_core(enc, c, cb, sc, rev_a, 0u, n_inv_max, inv_b, 0u,
                      n_inv_max, prod, 0u, batch);

    const uint32_t prod_stride = 2u * n_inv_max - 1u;
    const uint32_t rem_len = len_b > 1u ? (len_b - 1u) : 1u;
    DivExtQP eqp = {
        len_a, len_b, prod_stride, rem_len, batch,
        (uint32_t)(b_off >> 2), (uint32_t)(q_off >> 2), 0u
    };
    const uint32_t ext_n = len_a > rem_len ? len_a : rem_len;
    [enc setComputePipelineState:c->pso[KP_DIV_EXT_Q]];
    [enc setBuffer:prod offset:0u atIndex:0u];
    [enc setBuffer:b_b offset:0u atIndex:1u];
    [enc setBuffer:deg_ab offset:0u atIndex:2u];
    [enc setBuffer:q_b offset:0u atIndex:3u];
    [enc setBuffer:q_tr offset:0u atIndex:4u];
    [enc setBuffer:b_tr offset:0u atIndex:5u];
    [enc setBuffer:cb.meta offset:0u atIndex:6u];
    [enc setBytes:&eqp length:sizeof eqp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(ext_n, 256u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    const uint32_t qb_stride = 2u * rem_len - 1u;
    if (len_b > 1u) {
        enc_poly_mul_core(enc, c, cb, sc, q_tr, 0u, rem_len, b_tr, 0u, rem_len,
                          prod, 0u, batch);
    }
    DivSubRP srp = {
        len_a, len_b, qb_stride, batch,
        (uint32_t)(a_off >> 2), (uint32_t)(r_off >> 2), 0u, 0u
    };
    [enc setComputePipelineState:c->pso[KP_DIV_SUB_R]];
    [enc setBuffer:a_b offset:0u atIndex:0u];
    [enc setBuffer:prod offset:0u atIndex:1u];
    [enc setBuffer:deg_ab offset:0u atIndex:2u];
    [enc setBuffer:r_b offset:0u atIndex:3u];
    [enc setBuffer:cb.meta offset:0u atIndex:4u];
    [enc setBytes:&srp length:sizeof srp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(len_b, 256u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

// Single-CB Subproduct Tree Build (levels l0 = 5 .. lg_k)
static void enc_tree_build(id<MTLComputeCommandEncoder> enc, poly_gpu_cache *c,
                           BmPolyCtxBufs *cb, BmPolyScratch *sc,
                           id<MTLBuffer> pts_b, size_t pts_off, uint32_t m,
                           uint32_t K, uint32_t batch)
{
    const uint32_t lg_k = log2_u32(K);
    const uint32_t l0 = 5u;
    id<MTLBuffer> coeff = sc->_priv[SC_TREE_COEFF];
    id<MTLBuffer> ntt_t = sc->_priv[SC_TREE_NTT];
    id<MTLBuffer> w_b = sc->_priv[SC_TREE_W];
    id<MTLBuffer> u0_b = sc->_priv[SC_TREE_U0];
    id<MTLBuffer> mid_a = sc->_priv[SC_MID_A];
    id<MTLBuffer> mid_b = sc->_priv[SC_MID_B];

    const uint32_t n_leaves = K >> l0;
    TreeLeafP tlp = {m, K, batch, (uint32_t)(pts_off >> 2)};
    [enc setComputePipelineState:c->pso[KP_TREE_LEAF]];
    [enc setBuffer:pts_b offset:0u atIndex:0u];
    [enc setBuffer:coeff offset:0u atIndex:1u];
    [enc setBuffer:cb.meta offset:0u atIndex:2u];
    [enc setBytes:&tlp length:sizeof tlp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_leaves, 64u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    for (uint32_t l = l0; l < lg_k; l++) {
        const uint32_t s = 1u << l;
        const uint32_t s2 = s << 1;
        const uint32_t n_ch = K >> l;
        const uint32_t n_par = K >> (l + 1u);
        const uint32_t src_off = (l - l0) * batch * K;
        const uint32_t dst_off = (l + 1u - l0) * batch * K;
        const uint32_t ntt_off = (l - l0) * batch * (2u * K);
        TreeLvlP lp = {m, K, s, batch, src_off, dst_off, ntt_off, 0u};

        [enc setComputePipelineState:c->pso[KP_TREE_PACK_UP]];
        [enc setBuffer:coeff offset:0u atIndex:0u];
        [enc setBuffer:ntt_t offset:0u atIndex:1u];
        [enc setBytes:&lp length:sizeof lp atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(s2, 64u), n_ch, batch)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        enc_ntt_fwd(enc, c, cb, ntt_t, (size_t)ntt_off * sizeof(uint64_t), s2,
                    s2, ntt_t, (size_t)ntt_off * sizeof(uint64_t), s2, mid_a,
                    mid_b, s2, batch * n_ch, 0u);

        [enc setComputePipelineState:c->pso[KP_TREE_PW_MUL]];
        [enc setBuffer:ntt_t offset:0u atIndex:0u];
        [enc setBuffer:w_b offset:0u atIndex:1u];
        [enc setBuffer:cb.meta offset:0u atIndex:2u];
        [enc setBytes:&lp length:sizeof lp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(s2, 64u), n_par, batch)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        enc_ntt_inv(enc, c, cb, w_b, 0u, s2, u0_b, 0u, s2, s2, mid_a, mid_b,
                    s2, batch * n_par, 1u, 0u);

        [enc setComputePipelineState:c->pso[KP_TREE_FIN_UP]];
        [enc setBuffer:u0_b offset:0u atIndex:0u];
        [enc setBuffer:coeff offset:0u atIndex:1u];
        [enc setBuffer:cb.meta offset:0u atIndex:2u];
        [enc setBytes:&lp length:sizeof lp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(s2, 64u), n_par, batch)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }
}

// Single-CB BLS Top-Down Evaluation using an already-built subproduct tree.
// Evaluates `poly_b` (length len_p) at `pts_b` (m points) -> `out_b` (m).
static void enc_tree_eval(id<MTLComputeCommandEncoder> enc, poly_gpu_cache *c,
                          BmPolyCtxBufs *cb, BmPolyScratch *sc,
                          id<MTLBuffer> pts_b, size_t pts_off, uint32_t m,
                          uint32_t K, id<MTLBuffer> poly_b, size_t poly_off,
                          uint32_t len_p, id<MTLBuffer> out_b, size_t out_off,
                          uint32_t batch)
{
    const uint32_t lg_k = log2_u32(K);
    const uint32_t l0 = 5u;
    id<MTLBuffer> coeff = sc->_priv[SC_TREE_COEFF];
    id<MTLBuffer> ntt_t = sc->_priv[SC_TREE_NTT];
    id<MTLBuffer> u0_b = sc->_priv[SC_TREE_U0];
    id<MTLBuffer> u1_b = sc->_priv[SC_TREE_U1];
    id<MTLBuffer> w_b = sc->_priv[SC_TREE_W];
    id<MTLBuffer> m_root = sc->_priv[SC_TREE_MROOT];
    id<MTLBuffer> rev_m = sc->_priv[SC_TREE_REVM];
    id<MTLBuffer> mder = sc->_priv[SC_TREE_MDER];
    id<MTLBuffer> p_red = sc->_priv[SC_TREE_PRED];
    id<MTLBuffer> inv_m = sc->_priv[SC_TREE_INVM];
    id<MTLBuffer> inv_rev = sc->_priv[SC_TREE_INVREV];
    id<MTLBuffer> mid_a = sc->_priv[SC_MID_A];
    id<MTLBuffer> mid_b = sc->_priv[SC_MID_B];

    // 1. Extract M_root, rev_M, M'
    const uint32_t root_off = (lg_k - l0) * batch * K;
    RootPrepP rpp = {m, K, batch, root_off, len_p, (uint32_t)(poly_off >> 2), 0u, 0u};
    [enc setComputePipelineState:c->pso[KP_ROOT_EXT]];
    [enc setBuffer:coeff offset:0u atIndex:0u];
    [enc setBuffer:m_root offset:0u atIndex:1u];
    [enc setBuffer:rev_m offset:0u atIndex:2u];
    [enc setBuffer:mder offset:0u atIndex:3u];
    [enc setBuffer:cb.meta offset:0u atIndex:4u];
    [enc setBytes:&rpp length:sizeof rpp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(m + 1u, 256u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 2. Reduce poly mod M_root if len_p > m, else copy/pad into p_red
    if (len_p > m) {
        // divrem writes q -> w_b (unused), r -> p_red (needs m+1 words!)
        enc_poly_divrem_core(enc, c, cb, sc, poly_b, poly_off, len_p, m_root,
                             0u, m + 1u, w_b, 0u, u0_b, 0u, len_p - m, batch);
        PadCopyP pcp = {m, m, m + 1u, m, 0u, batch, 0u, 0u};
        [enc setComputePipelineState:c->pso[KP_PAD_COPY]];
        [enc setBuffer:u0_b offset:0u atIndex:0u];
        [enc setBuffer:p_red offset:0u atIndex:1u];
        [enc setBuffer:cb.meta offset:0u atIndex:2u];
        [enc setBytes:&pcp length:sizeof pcp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 256u), batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        PadCopyP pcp = {
            len_p, m, len_p, m, 0u, batch, (uint32_t)(poly_off >> 2), 0u
        };
        [enc setComputePipelineState:c->pso[KP_PAD_COPY]];
        [enc setBuffer:poly_b offset:0u atIndex:0u];
        [enc setBuffer:p_red offset:0u atIndex:1u];
        [enc setBuffer:cb.meta offset:0u atIndex:2u];
        [enc setBytes:&pcp length:sizeof pcp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 256u), batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    // 3. inv_m = rev_M^-1 mod x^m, inv_rev = reverse(inv_m), w = p_red * inv_rev
    enc_poly_inv_core(enc, c, cb, sc, rev_m, 0u, m + 1u, m, inv_m, 0u, batch);
    RevCopyP rcp = {m, batch, m, m, 0u, 0u};
    [enc setComputePipelineState:c->pso[KP_REV_COPY]];
    [enc setBuffer:inv_m offset:0u atIndex:0u];
    [enc setBuffer:inv_rev offset:0u atIndex:1u];
    [enc setBytes:&rcp length:sizeof rcp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(m, 256u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    enc_poly_mul_core(enc, c, cb, sc, p_red, 0u, m, inv_rev, 0u, m, w_b, 0u,
                      batch);

    // 4. U_root[0..m-1] = w[m-1..2m-2], zero-padded to K
    PadCopyP upcp = {m, K, 2u * m - 1u, K, m - 1u, batch, 0u, 0u};
    [enc setComputePipelineState:c->pso[KP_PAD_COPY]];
    [enc setBuffer:w_b offset:0u atIndex:0u];
    [enc setBuffer:u0_b offset:0u atIndex:1u];
    [enc setBuffer:cb.meta offset:0u atIndex:2u];
    [enc setBytes:&upcp length:sizeof upcp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(K, 256u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 5. Top-down BLS levels lg_k - 1 down to l0
    id<MTLBuffer> cur = u0_b;
    id<MTLBuffer> nxt = u1_b;
    for (int l = (int)lg_k - 1; l >= (int)l0; l--) {
        const uint32_t lu = (uint32_t)l;
        const uint32_t s = 1u << lu;
        const uint32_t s2 = s << 1;
        const uint32_t n_par = K >> (lu + 1u);
        const uint32_t n_ch = K >> lu;
        const uint32_t ntt_off = (lu - l0) * batch * (2u * K);
        TreeLvlP lp = {m, K, s, batch, 0u, 0u, ntt_off, 0u};

        enc_ntt_fwd(enc, c, cb, cur, 0u, s2, s2, nxt, 0u, s2, mid_a, mid_b, s2,
                    batch * n_par, 0u);

        [enc setComputePipelineState:c->pso[KP_TREE_DOWN_PW]];
        [enc setBuffer:nxt offset:0u atIndex:0u];
        [enc setBuffer:ntt_t offset:0u atIndex:1u];
        [enc setBuffer:w_b offset:0u atIndex:2u];
        [enc setBuffer:cb.meta offset:0u atIndex:3u];
        [enc setBytes:&lp length:sizeof lp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(s2, 64u), n_par, batch)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        enc_ntt_inv(enc, c, cb, w_b, 0u, s2, w_b, 0u, s2, s2, mid_a, mid_b, s2,
                    batch * n_ch, 1u, 0u);

        [enc setComputePipelineState:c->pso[KP_TREE_DOWN_EXT]];
        [enc setBuffer:w_b offset:0u atIndex:0u];
        [enc setBuffer:nxt offset:0u atIndex:1u];
        [enc setBytes:&lp length:sizeof lp atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(s, 64u), n_ch, batch)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        id<MTLBuffer> swp = cur;
        cur = nxt;
        nxt = swp;
    }

    // 6. Leaf evaluator (32 pts/thread)
    const uint32_t n_leaves = K >> l0;
    TreeLeafEvalP lep = {
        m, K, batch, (uint32_t)(pts_off >> 2), (uint32_t)(out_off >> 2), 0u
    };
    [enc setComputePipelineState:c->pso[KP_TREE_LEAF_EVAL]];
    [enc setBuffer:pts_b offset:0u atIndex:0u];
    [enc setBuffer:cur offset:0u atIndex:1u];
    [enc setBuffer:out_b offset:0u atIndex:2u];
    [enc setBuffer:cb.meta offset:0u atIndex:3u];
    [enc setBytes:&lep length:sizeof lep atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_leaves, 64u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
}

// Single-CB Fast Lagrange Interpolation (n > 32)
static void enc_poly_interp_core(id<MTLComputeCommandEncoder> enc,
                                 poly_gpu_cache *c, BmPolyCtxBufs *cb,
                                 BmPolyScratch *sc, id<MTLBuffer> x_b,
                                 size_t x_off, id<MTLBuffer> y_b, size_t y_off,
                                 uint32_t n, id<MTLBuffer> out_b,
                                 size_t out_off, uint32_t batch)
{
    if (n <= 32u) {
        InterpSmallP isp = {
            n, batch, (uint32_t)(x_off >> 2), (uint32_t)(y_off >> 2),
            (uint32_t)(out_off >> 2), 0u
        };
        [enc setComputePipelineState:c->pso[KP_INTERP_SMALL]];
        [enc setBuffer:x_b offset:0u atIndex:0u];
        [enc setBuffer:y_b offset:0u atIndex:1u];
        [enc setBuffer:out_b offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
        [enc setBuffer:cb.meta offset:0u atIndex:4u];
        [enc setBytes:&isp length:sizeof isp atIndex:5u];
        const uint32_t tg = batch < 64u ? batch : 64u;
        [enc dispatchThreadgroups:MTLSizeMake(div_up(batch, tg), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        return;
    }

    const uint32_t K = next_pow2_u32(n);
    const uint32_t lg_k = log2_u32(K);
    const uint32_t l0 = 5u;
    id<MTLBuffer> ntt_t = sc->_priv[SC_TREE_NTT];
    id<MTLBuffer> mder = sc->_priv[SC_TREE_MDER];
    id<MTLBuffer> dvals = sc->_priv[SC_TREE_DVALS];
    id<MTLBuffer> weights = sc->_priv[SC_TREE_WEIGHTS];
    id<MTLBuffer> r0 = sc->_priv[SC_TREE_U0];
    id<MTLBuffer> r1 = sc->_priv[SC_TREE_U1];
    id<MTLBuffer> w_b = sc->_priv[SC_TREE_W];
    id<MTLBuffer> mid_a = sc->_priv[SC_MID_A];
    id<MTLBuffer> mid_b = sc->_priv[SC_MID_B];

    // 1. Subproduct tree + evaluate M'(x_i) into dvals
    enc_tree_build(enc, c, cb, sc, x_b, x_off, n, K, batch);
    enc_tree_eval(enc, c, cb, sc, x_b, x_off, n, K, mder, 0u, n, dvals, 0u,
                  batch);

    // 2. Duplicate check + block Montgomery batch inversion -> weights
    WeightsP wp = {n, batch, (uint32_t)(y_off >> 2), 0u};
    const uint32_t n_blk = div_up(n, 32u);
    [enc setComputePipelineState:c->pso[KP_INTERP_WEIGHTS]];
    [enc setBuffer:dvals offset:0u atIndex:0u];
    [enc setBuffer:y_b offset:0u atIndex:1u];
    [enc setBuffer:weights offset:0u atIndex:2u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
    [enc setBuffer:cb.meta offset:0u atIndex:4u];
    [enc setBytes:&wp length:sizeof wp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_blk, 64u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    // 3. Leaf Lagrange combine (32 pts/thread) -> r0
    const uint32_t n_leaves = K >> l0;
    TreeLeafP tlp = {n, K, batch, (uint32_t)(x_off >> 2)};
    [enc setComputePipelineState:c->pso[KP_INTERP_LEAF]];
    [enc setBuffer:x_b offset:0u atIndex:0u];
    [enc setBuffer:weights offset:0u atIndex:1u];
    [enc setBuffer:r0 offset:0u atIndex:2u];
    [enc setBuffer:cb.meta offset:0u atIndex:3u];
    [enc setBytes:&tlp length:sizeof tlp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_leaves, 64u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    // 4. Bottom-up combine R_par = R_L * M_R + R_R * M_L reusing tree NTTs
    id<MTLBuffer> cur = r0;
    id<MTLBuffer> nxt = r1;
    for (uint32_t l = l0; l < lg_k; l++) {
        const uint32_t s = 1u << l;
        const uint32_t s2 = s << 1;
        const uint32_t n_ch = K >> l;
        const uint32_t n_par = K >> (l + 1u);
        const uint32_t ntt_off = (l - l0) * batch * (2u * K);
        TreeLvlP lp = {n, K, s, batch, 0u, 0u, ntt_off, 0u};

        [enc setComputePipelineState:c->pso[KP_INTERP_PACK]];
        [enc setBuffer:cur offset:0u atIndex:0u];
        [enc setBuffer:w_b offset:0u atIndex:1u];
        [enc setBytes:&lp length:sizeof lp atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(s2, 64u), n_ch, batch)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        enc_ntt_fwd(enc, c, cb, w_b, 0u, s2, s2, w_b, 0u, s2, mid_a, mid_b, s2,
                    batch * n_ch, 0u);

        [enc setComputePipelineState:c->pso[KP_INTERP_PW]];
        [enc setBuffer:w_b offset:0u atIndex:0u];
        [enc setBuffer:ntt_t offset:0u atIndex:1u];
        [enc setBuffer:nxt offset:0u atIndex:2u];
        [enc setBuffer:cb.meta offset:0u atIndex:3u];
        [enc setBytes:&lp length:sizeof lp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(s2, 64u), n_par, batch)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        enc_ntt_inv(enc, c, cb, nxt, 0u, s2, nxt, 0u, s2, s2, mid_a, mid_b, s2,
                    batch * n_par, 1u, 0u);

        id<MTLBuffer> swp = cur;
        cur = nxt;
        nxt = swp;
    }

    // 5. Copy final root[0..n-1] -> out_b
    CopySliceP csp = {
        n, 0u, K, 0u, n, batch, 0u, (uint32_t)(out_off >> 2)
    };
    [enc setComputePipelineState:c->pso[KP_COPY_SLICE]];
    [enc setBuffer:cur offset:0u atIndex:0u];
    [enc setBuffer:out_b offset:0u atIndex:1u];
    [enc setBytes:&csp length:sizeof csp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, 256u), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

// Single-CB Batched Extended GCD (simdgroup-32 <= 256, TG-SRAM <= 1024, dev > 1024)
static void enc_poly_gcd_core(id<MTLComputeCommandEncoder> enc,
                              poly_gpu_cache *c, BmPolyCtxBufs *cb,
                              BmPolyScratch *sc, id<MTLBuffer> a_b,
                              size_t a_off, uint32_t len_a, id<MTLBuffer> b_b,
                              size_t b_off, uint32_t len_b, id<MTLBuffer> g_b,
                              size_t g_off, id<MTLBuffer> u_b, size_t u_off,
                              id<MTLBuffer> v_b, size_t v_off, uint32_t batch)
{
    const uint32_t lg = len_a > len_b ? len_a : len_b;
    const uint32_t cap = lg + 1u;
    const uint32_t want_u = (u_b != nil) ? 1u : 0u;
    const uint32_t want_v = (v_b != nil) ? 1u : 0u;
    id<MTLBuffer> u_bind = (u_b != nil) ? u_b : g_b;
    id<MTLBuffer> v_bind = (v_b != nil) ? v_b : g_b;
    const uint32_t n_arr = want_v ? 6u : (want_u ? 4u : 2u);

    if (cap <= 257u && (size_t)n_arr * cap * sizeof(uint64_t) <= 16384u) {
        const size_t per_pair = (size_t)n_arr * cap * sizeof(uint64_t);
        uint32_t pptg = (uint32_t)(32768u / per_pair);
        if (pptg > 4u) pptg = 4u;
        if (pptg < 1u) pptg = 1u;
        GcdP gp = {
            len_a, len_b, lg, cap, batch, want_u, want_v, pptg,
            (uint32_t)(a_off >> 2), (uint32_t)(b_off >> 2),
            (uint32_t)(g_off >> 2), (uint32_t)(u_off >> 2),
            (uint32_t)(v_off >> 2), 0u, 0u, 0u
        };
        const size_t sm_bytes = ((size_t)pptg * per_pair + 15u) & ~(size_t)15u;
        [enc setComputePipelineState:c->pso[KP_GCD_SG32]];
        [enc setBuffer:a_b offset:0u atIndex:0u];
        [enc setBuffer:b_b offset:0u atIndex:1u];
        [enc setBuffer:g_b offset:0u atIndex:2u];
        [enc setBuffer:u_bind offset:0u atIndex:3u];
        [enc setBuffer:v_bind offset:0u atIndex:4u];
        [enc setBuffer:cb.meta offset:0u atIndex:5u];
        [enc setBytes:&gp length:sizeof gp atIndex:6u];
        [enc setThreadgroupMemoryLength:sm_bytes atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(batch, pptg), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(pptg * 32u, 1u, 1u)];
        return;
    }
    if ((size_t)n_arr * cap * sizeof(uint64_t) <= 32768u) {
        const uint32_t tg = cap <= 513u ? 128u : 256u;
        GcdP gp = {
            len_a, len_b, lg, cap, batch, want_u, want_v, tg,
            (uint32_t)(a_off >> 2), (uint32_t)(b_off >> 2),
            (uint32_t)(g_off >> 2), (uint32_t)(u_off >> 2),
            (uint32_t)(v_off >> 2), 0u, 0u, 0u
        };
        const size_t sm_bytes =
            ((size_t)n_arr * cap * sizeof(uint64_t) + 15u) & ~(size_t)15u;
        [enc setComputePipelineState:c->pso[KP_GCD_TG]];
        [enc setBuffer:a_b offset:0u atIndex:0u];
        [enc setBuffer:b_b offset:0u atIndex:1u];
        [enc setBuffer:g_b offset:0u atIndex:2u];
        [enc setBuffer:u_bind offset:0u atIndex:3u];
        [enc setBuffer:v_bind offset:0u atIndex:4u];
        [enc setBuffer:cb.meta offset:0u atIndex:5u];
        [enc setBytes:&gp length:sizeof gp atIndex:6u];
        [enc setThreadgroupMemoryLength:sm_bytes atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        return;
    }
    // Device-scratch parallel Montgomery division-free Euclid
    GcdP gp = {
        len_a, len_b, lg, cap, batch, want_u, want_v, 256u,
        (uint32_t)(a_off >> 2), (uint32_t)(b_off >> 2),
        (uint32_t)(g_off >> 2), (uint32_t)(u_off >> 2),
        (uint32_t)(v_off >> 2), 0u, 0u, 0u
    };
    [enc setComputePipelineState:c->pso[KP_GCD_DEV]];
    [enc setBuffer:a_b offset:0u atIndex:0u];
    [enc setBuffer:b_b offset:0u atIndex:1u];
    [enc setBuffer:g_b offset:0u atIndex:2u];
    [enc setBuffer:u_bind offset:0u atIndex:3u];
    [enc setBuffer:v_bind offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[SC_GCD_WS] offset:0u atIndex:5u];
    [enc setBuffer:cb.meta offset:0u atIndex:6u];
    [enc setBytes:&gp length:sizeof gp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_poly_roots_core(id<MTLComputeCommandEncoder> enc,
                                poly_gpu_cache *c, BmPolyScratch *sc,
                                id<MTLBuffer> c_b, size_t c_off, uint32_t deg,
                                uint32_t batch, id<MTLBuffer> r_b, size_t r_off,
                                uint32_t flags, uint32_t max_iters, float tol)
{
    const uint32_t iters =
        max_iters > 0u ? max_iters : BM_POLY_DEFAULT_ROOTS_ITERS;
    const float ftol = tol > 0.0f ? tol : BM_POLY_DEFAULT_ROOTS_TOL;
    if (deg <= 32u) {
        const uint32_t pptg = batch >= 4u ? 4u : batch;
        const uint32_t tg = pptg * 32u;
        RootsP rp = {
            deg, 32u, batch, flags, iters, (uint32_t)(c_off >> 2),
            (uint32_t)(r_off >> 2), tg, ftol, pptg, 0u, 0u
        };
        const size_t sm_bytes = (size_t)pptg * 240u * sizeof(float);
        [enc setComputePipelineState:c->pso[KP_ROOTS_SG32_F32]];
        [enc setBuffer:c_b offset:0u atIndex:0u];
        [enc setBuffer:r_b offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&rp length:sizeof rp atIndex:3u];
        [enc setThreadgroupMemoryLength:sm_bytes atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(batch, pptg), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        return;
    }
    const uint32_t p2 = next_pow2_u32(deg);
    uint32_t tg = p2;
    if (tg < 32u) tg = 32u;
    if (tg > 256u) tg = 256u;
    RootsP rp = {
        deg, p2, batch, flags, iters, (uint32_t)(c_off >> 2),
        (uint32_t)(r_off >> 2), tg, ftol, 0u, 0u, 0u
    };
    const uint32_t c_cnt = deg + 1u;
    const uint32_t zn_cnt = p2 > c_cnt ? p2 : c_cnt;
    const uint32_t cab_cnt = tg > c_cnt ? tg : c_cnt;
    const size_t sm_bytes =
        (((size_t)2u * c_cnt + 4u * p2 + 2u * zn_cnt + 2u * p2 + cab_cnt + p2) *
             sizeof(float) +
         15u) &
        ~(size_t)15u;
    [enc setComputePipelineState:c->pso[KP_ROOTS_F32]];
    [enc setBuffer:c_b offset:0u atIndex:0u];
    [enc setBuffer:r_b offset:0u atIndex:1u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
    [enc setBytes:&rp length:sizeof rp atIndex:3u];
    [enc setThreadgroupMemoryLength:sm_bytes atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Pre-Encoder Scratch Need Calculators (Enforce UINT32_MAX & 4 GiB Caps)
// ---------------------------------------------------------------------------

static inline void need_max(size_t *slot, uint64_t bytes)
{
    if (bytes > (uint64_t)UINT32_MAX) {
        *slot = (size_t)UINT32_MAX + 1u; // forces sc_prepare rejection
        return;
    }
    if ((size_t)bytes > *slot) *slot = (size_t)bytes;
}

static void add_mul_need(poly_need *nd, uint32_t len_a, uint32_t len_b,
                         uint32_t batch)
{
    const uint32_t lo = len_a + len_b - 1u;
    uint32_t N = next_pow2_u32(lo);
    if (N < 2u) N = 2u;
    if (N > 2048u) {
        const uint64_t bytes = (uint64_t)batch * N * sizeof(uint64_t);
        need_max(&nd->priv[SC_MID_A], bytes);
        need_max(&nd->priv[SC_MID_B], bytes);
        need_max(&nd->priv[SC_MID_C], bytes);
    }
}

static void add_inv_need(poly_need *nd, uint32_t n_out, uint32_t batch)
{
    need_max(&nd->sh[SH_STAT], 64u);
    if (n_out > 1024u) {
        const uint32_t n_full = next_pow2_u32(n_out);
        const uint64_t bytes = (uint64_t)batch * n_full * sizeof(uint64_t);
        need_max(&nd->priv[SC_INV_A], bytes);
        need_max(&nd->priv[SC_INV_B], bytes);
        need_max(&nd->priv[SC_INV_E], bytes);
        need_max(&nd->priv[SC_MID_A], bytes);
        need_max(&nd->priv[SC_MID_B], bytes);
    }
}

static void add_divrem_need(poly_need *nd, uint32_t len_a, uint32_t len_b,
                            uint32_t n_inv_max, uint32_t batch)
{
    need_max(&nd->sh[SH_STAT], 64u);
    need_max(&nd->priv[SC_DIV_DEG], (uint64_t)batch * 2u * sizeof(uint32_t));
    const uint64_t inv_bytes = (uint64_t)batch * n_inv_max * sizeof(uint64_t);
    need_max(&nd->priv[SC_DIV_REVA], inv_bytes);
    need_max(&nd->priv[SC_DIV_REVB], inv_bytes);
    need_max(&nd->priv[SC_DIV_INVB], inv_bytes);
    const uint32_t rem_len = len_b > 1u ? (len_b - 1u) : 1u;
    const uint32_t max_p =
        (2u * n_inv_max - 1u) > (2u * rem_len - 1u) ? (2u * n_inv_max - 1u)
                                                    : (2u * rem_len - 1u);
    need_max(&nd->priv[SC_DIV_PROD], (uint64_t)batch * max_p * sizeof(uint64_t));
    need_max(&nd->priv[SC_DIV_QTR], (uint64_t)batch * rem_len * sizeof(uint64_t));
    need_max(&nd->priv[SC_DIV_BTR], (uint64_t)batch * rem_len * sizeof(uint64_t));
    add_inv_need(nd, n_inv_max, batch);
    add_mul_need(nd, n_inv_max, n_inv_max, batch);
    if (len_b > 1u) add_mul_need(nd, rem_len, rem_len, batch);
    (void)len_a;
}

static void add_tree_need(poly_need *nd, uint32_t len_p, uint32_t m,
                          uint32_t batch, int for_interp)
{
    need_max(&nd->sh[SH_STAT], 64u);
    if (m <= 32u || (!for_interp && len_p <= 32u)) return;
    const uint32_t K = next_pow2_u32(m);
    const uint32_t lg_k = log2_u32(K);
    const uint32_t n_lvls = lg_k - 5u + 1u;
    const uint64_t bk = (uint64_t)batch * K * sizeof(uint64_t);
    need_max(&nd->priv[SC_TREE_COEFF], bk * n_lvls);
    need_max(&nd->priv[SC_TREE_NTT], bk * 2u * (n_lvls - 1u));
    const uint64_t w_words =
        (2u * K) > (2u * m) ? (2u * K) : (2u * m);
    const uint64_t w_words2 =
        (!for_interp && len_p > m && len_p > w_words) ? len_p : w_words;
    need_max(&nd->priv[SC_TREE_W], (uint64_t)batch * w_words2 * sizeof(uint64_t));
    need_max(&nd->priv[SC_TREE_U0],
             (uint64_t)batch * (K > (m + 1u) ? K : (m + 1u)) * sizeof(uint64_t));
    need_max(&nd->priv[SC_TREE_U1], bk);
    need_max(&nd->priv[SC_TREE_MROOT], (uint64_t)batch * (m + 1u) * sizeof(uint64_t));
    need_max(&nd->priv[SC_TREE_REVM], (uint64_t)batch * (m + 1u) * sizeof(uint64_t));
    need_max(&nd->priv[SC_TREE_MDER], (uint64_t)batch * m * sizeof(uint64_t));
    need_max(&nd->priv[SC_TREE_PRED], (uint64_t)batch * m * sizeof(uint64_t));
    need_max(&nd->priv[SC_TREE_INVM], (uint64_t)batch * m * sizeof(uint64_t));
    need_max(&nd->priv[SC_TREE_INVREV], (uint64_t)batch * m * sizeof(uint64_t));
    need_max(&nd->priv[SC_MID_A], bk * 2u);
    need_max(&nd->priv[SC_MID_B], bk * 2u);
    need_max(&nd->priv[SC_MID_C], bk * 2u);
    add_inv_need(nd, m, batch);
    add_mul_need(nd, m, m, batch);
    if (!for_interp && len_p > m) {
        add_divrem_need(nd, len_p, m + 1u, len_p - m, batch);
    }
    if (for_interp) {
        need_max(&nd->priv[SC_TREE_DVALS], (uint64_t)batch * m * sizeof(uint64_t));
        need_max(&nd->priv[SC_TREE_WEIGHTS], (uint64_t)batch * m * sizeof(uint64_t));
    }
}

static void add_gcd_need(poly_need *nd, uint32_t len_a, uint32_t len_b,
                         int want_u, int want_v, uint32_t batch)
{
    need_max(&nd->sh[SH_STAT], 64u);
    const uint32_t lg = len_a > len_b ? len_a : len_b;
    const uint32_t cap = lg + 1u;
    const uint32_t n_arr = want_v ? 6u : (want_u ? 4u : 2u);
    if ((size_t)n_arr * cap * sizeof(uint64_t) > 32768u) {
        const uint64_t bytes =
            (uint64_t)batch * n_arr * cap * sizeof(uint64_t);
        need_max(&nd->priv[SC_GCD_WS], bytes);
    }
}

// ---------------------------------------------------------------------------
// Composable Zero-Wait Single-CB Metal Encoders (100% Pre-Allocated Atomic)
// ---------------------------------------------------------------------------

static bm_status check_optional_summary(bm_poly_buf summary)
{
    if (summary.buf == NULL) return BM_OK;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(sb, summary.off, POLY_SUM_BYTES)) return BM_ERR_ARG;
    return BM_OK;
}

static bm_status check_summary_disjoint(bm_poly_buf summary, id<MTLBuffer> b,
                                        size_t off, size_t len)
{
    if (summary.buf == NULL || b == nil) return BM_OK;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
    if (bufs_overlap(sb, summary.off, POLY_SUM_BYTES, b, off, len)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_gpu_poly_mul_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                         const bm_poly_context *pctx,
                                         bm_poly_buf a, uint32_t len_a,
                                         bm_poly_buf b, uint32_t len_b,
                                         bm_poly_buf out, uint32_t batch,
                                         bm_poly_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || pctx == NULL || a.buf == NULL ||
        b.buf == NULL || out.buf == NULL || len_a == 0u || len_b == 0u ||
        batch == 0u) {
        return BM_ERR_ARG;
    }
    if (batch > BM_POLY_MAX_BATCH) return BM_ERR_RANGE;
    const uint32_t len_o = bm_poly_mul_out_len(len_a, len_b);
    if (len_o == 0u) return BM_ERR_RANGE;
    uint32_t ntt_n = next_pow2_u32(len_o);
    if (ntt_n < 2u) ntt_n = 2u;
    if (ntt_n > bm_poly_context_max_ntt_len(pctx)) return BM_ERR_RANGE;

    uint64_t ba = 0ull, bb = 0ull, bo = 0ull;
    if (mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        mul_u64_ovf((uint64_t)batch * len_b, sizeof(uint64_t), &bb) ||
        mul_u64_ovf((uint64_t)batch * len_o, sizeof(uint64_t), &bo) ||
        ba > BM_POLY_MAX_BYTES || bb > BM_POLY_MAX_BYTES ||
        bo > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)cb;
        if (cmd.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out.buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(ab, a.off, (size_t)ba) ||
            !check_range(b_b, b.off, (size_t)bb) ||
            !check_range(ob, out.off, (size_t)bo) ||
            check_optional_summary(summary) != BM_OK) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(ob, out.off, (size_t)bo, ab, a.off, (size_t)ba) ||
            bufs_overlap(ob, out.off, (size_t)bo, b_b, b.off, (size_t)bb) ||
            check_summary_disjoint(summary, ab, a.off, (size_t)ba) != BM_OK ||
            check_summary_disjoint(summary, b_b, b.off, (size_t)bb) != BM_OK ||
            check_summary_disjoint(summary, ob, out.off, (size_t)bo) != BM_OK) {
            return BM_ERR_ARG;
        }
        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;
        poly_need nd;
        memset(&nd, 0, sizeof nd);
        need_max(&nd.sh[SH_STAT], 64u);
        add_mul_need(&nd, len_a, len_b, batch);
        BmPolyScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !sc_prepare(sc, ctx->dev, &nd)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_poly_mul_core(enc, lazy_cache_get(ctx), cbufs, sc, ab, a.off, len_a, b_b,
                          b.off, len_b, ob, out.off, batch);
        enc_write_summary(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], sb, summary.off,
                          batch, len_o, ntt_n, 0u);
        [enc endEncoding];
        sc.doneSig++;
        [cmd encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_poly_inv_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                         const bm_poly_context *pctx,
                                         bm_poly_buf a, uint32_t len_a,
                                         uint32_t n_out, bm_poly_buf out,
                                         uint32_t batch, bm_poly_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || pctx == NULL || a.buf == NULL ||
        out.buf == NULL || len_a == 0u || n_out == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    if (batch > BM_POLY_MAX_BATCH || n_out > BM_POLY_MAX_DIVREM_N ||
        len_a > BM_POLY_MAX_NTT_LEN) {
        return BM_ERR_RANGE;
    }
    const uint32_t n_full = next_pow2_u32(n_out);
    if (n_out > 32u &&
        (n_full == 0u || n_full > bm_poly_context_max_ntt_len(pctx))) {
        return BM_ERR_RANGE;
    }
    uint64_t ba = 0ull, bo = 0ull;
    if (mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        mul_u64_ovf((uint64_t)batch * n_out, sizeof(uint64_t), &bo) ||
        ba > BM_POLY_MAX_BYTES || bo > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)cb;
        if (cmd.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out.buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(ab, a.off, (size_t)ba) ||
            !check_range(ob, out.off, (size_t)bo) ||
            check_optional_summary(summary) != BM_OK) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(ob, out.off, (size_t)bo, ab, a.off, (size_t)ba) ||
            check_summary_disjoint(summary, ab, a.off, (size_t)ba) != BM_OK ||
            check_summary_disjoint(summary, ob, out.off, (size_t)bo) != BM_OK) {
            return BM_ERR_ARG;
        }
        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;
        poly_need nd;
        memset(&nd, 0, sizeof nd);
        add_inv_need(&nd, n_out, batch);
        BmPolyScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !sc_prepare(sc, ctx->dev, &nd)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], 0u, 1u);
        enc_poly_inv_core(enc, lazy_cache_get(ctx), cbufs, sc, ab, a.off, len_a, n_out,
                          ob, out.off, batch);
        enc_write_summary(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], sb, summary.off,
                          batch, n_out, log2_u32(n_full > 1u ? n_full : 1u), 1u);
        [enc endEncoding];
        sc.doneSig++;
        [cmd encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_poly_divrem_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                            const bm_poly_context *pctx,
                                            bm_poly_buf a, uint32_t len_a,
                                            bm_poly_buf b, uint32_t len_b,
                                            bm_poly_buf q_out,
                                            bm_poly_buf r_out, uint32_t batch,
                                            bm_poly_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || pctx == NULL || a.buf == NULL ||
        b.buf == NULL || q_out.buf == NULL || r_out.buf == NULL ||
        len_a == 0u || len_b == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    if (batch > BM_POLY_MAX_BATCH || len_a > BM_POLY_MAX_DIVREM_N ||
        len_b > BM_POLY_MAX_DIVREM_N) {
        return BM_ERR_RANGE;
    }
    const uint32_t max_ab = len_a > len_b ? len_a : len_b;
    const uint32_t need_ntt = next_pow2_u32(max_ab * 2u);
    if (need_ntt == 0u || need_ntt > bm_poly_context_max_ntt_len(pctx)) {
        return BM_ERR_RANGE;
    }
    uint64_t ba = 0ull, bb = 0ull;
    if (mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        mul_u64_ovf((uint64_t)batch * len_b, sizeof(uint64_t), &bb) ||
        ba > BM_POLY_MAX_BYTES || bb > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)cb;
        if (cmd.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> qb = (__bridge id<MTLBuffer>)q_out.buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)r_out.buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(ab, a.off, (size_t)ba) ||
            !check_range(b_b, b.off, (size_t)bb) ||
            !check_range(qb, q_out.off, (size_t)ba) ||
            !check_range(rb, r_out.off, (size_t)bb) ||
            check_optional_summary(summary) != BM_OK) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(qb, q_out.off, (size_t)ba, ab, a.off, (size_t)ba) ||
            bufs_overlap(qb, q_out.off, (size_t)ba, b_b, b.off, (size_t)bb) ||
            bufs_overlap(rb, r_out.off, (size_t)bb, ab, a.off, (size_t)ba) ||
            bufs_overlap(rb, r_out.off, (size_t)bb, b_b, b.off, (size_t)bb) ||
            bufs_overlap(qb, q_out.off, (size_t)ba, rb, r_out.off, (size_t)bb) ||
            check_summary_disjoint(summary, ab, a.off, (size_t)ba) != BM_OK ||
            check_summary_disjoint(summary, b_b, b.off, (size_t)bb) != BM_OK ||
            check_summary_disjoint(summary, qb, q_out.off, (size_t)ba) != BM_OK ||
            check_summary_disjoint(summary, rb, r_out.off, (size_t)bb) != BM_OK) {
            return BM_ERR_ARG;
        }
        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;
        // Private-safe worst-case n_inv_max = len_a (handles trailing zeros in b)
        const uint32_t n_inv_max = len_a;
        poly_need nd;
        memset(&nd, 0, sizeof nd);
        add_divrem_need(&nd, len_a, len_b, n_inv_max, batch);
        BmPolyScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !sc_prepare(sc, ctx->dev, &nd)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], 0u, 1u);
        enc_poly_divrem_core(enc, lazy_cache_get(ctx), cbufs, sc, ab, a.off, len_a, b_b,
                             b.off, len_b, qb, q_out.off, rb, r_out.off,
                             n_inv_max, batch);
        enc_write_summary(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], sb, summary.off,
                          batch, len_a, need_ntt, 1u);
        [enc endEncoding];
        sc.doneSig++;
        [cmd encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_poly_eval_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                          const bm_poly_context *pctx,
                                          bm_poly_buf poly, uint32_t len_poly,
                                          bm_poly_buf points, uint32_t n_points,
                                          bm_poly_buf out, uint32_t batch,
                                          bm_poly_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || pctx == NULL || poly.buf == NULL ||
        points.buf == NULL || out.buf == NULL || len_poly == 0u ||
        n_points == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    if (batch > BM_POLY_MAX_BATCH || len_poly > BM_POLY_MAX_DIVREM_N ||
        n_points > BM_POLY_MAX_EVAL_N) {
        return BM_ERR_RANGE;
    }
    if (n_points > 32u && len_poly > 32u) {
        const uint32_t need_ntt = next_pow2_u32(
            (len_poly > n_points ? len_poly : n_points) * 2u);
        if (need_ntt == 0u || need_ntt > bm_poly_context_max_ntt_len(pctx)) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t bp = 0ull, bx = 0ull;
    if (mul_u64_ovf((uint64_t)batch * len_poly, sizeof(uint64_t), &bp) ||
        mul_u64_ovf((uint64_t)batch * n_points, sizeof(uint64_t), &bx) ||
        bp > BM_POLY_MAX_BYTES || bx > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)cb;
        if (cmd.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)poly.buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)points.buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out.buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(pb, poly.off, (size_t)bp) ||
            !check_range(xb, points.off, (size_t)bx) ||
            !check_range(ob, out.off, (size_t)bx) ||
            check_optional_summary(summary) != BM_OK) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(ob, out.off, (size_t)bx, pb, poly.off, (size_t)bp) ||
            bufs_overlap(ob, out.off, (size_t)bx, xb, points.off, (size_t)bx) ||
            check_summary_disjoint(summary, pb, poly.off, (size_t)bp) != BM_OK ||
            check_summary_disjoint(summary, xb, points.off, (size_t)bx) != BM_OK ||
            check_summary_disjoint(summary, ob, out.off, (size_t)bx) != BM_OK) {
            return BM_ERR_ARG;
        }
        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;
        poly_need nd;
        memset(&nd, 0, sizeof nd);
        add_tree_need(&nd, len_poly, n_points, batch, 0);
        BmPolyScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !sc_prepare(sc, ctx->dev, &nd)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        if (n_points <= 32u || len_poly <= 32u) {
            HornerP hp = {
                len_poly, n_points, batch, (uint32_t)(poly.off >> 2),
                (uint32_t)(points.off >> 2), (uint32_t)(out.off >> 2), 0u, 0u
            };
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_HORNER]];
            [enc setBuffer:pb offset:0u atIndex:0u];
            [enc setBuffer:xb offset:0u atIndex:1u];
            [enc setBuffer:ob offset:0u atIndex:2u];
            [enc setBuffer:cbufs.meta offset:0u atIndex:3u];
            [enc setBytes:&hp length:sizeof hp atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(n_points, 64u), batch, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        } else {
            const uint32_t K = next_pow2_u32(n_points);
            enc_zero_u32(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], 0u, 1u);
            enc_tree_build(enc, lazy_cache_get(ctx), cbufs, sc, xb, points.off, n_points,
                           K, batch);
            enc_tree_eval(enc, lazy_cache_get(ctx), cbufs, sc, xb, points.off, n_points,
                          K, pb, poly.off, len_poly, ob, out.off, batch);
        }
        enc_write_summary(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], sb, summary.off,
                          batch, n_points, log2_u32(next_pow2_u32(n_points)), 0u);
        [enc endEncoding];
        sc.doneSig++;
        [cmd encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_poly_interp_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                            const bm_poly_context *pctx,
                                            bm_poly_buf x, bm_poly_buf y,
                                            uint32_t n, bm_poly_buf out,
                                            uint32_t batch, bm_poly_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || pctx == NULL || x.buf == NULL ||
        y.buf == NULL || out.buf == NULL || n == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    if (batch > BM_POLY_MAX_BATCH || n > BM_POLY_MAX_INTERP_N) {
        return BM_ERR_RANGE;
    }
    if (n > 32u) {
        const uint32_t need_ntt = next_pow2_u32(n * 2u);
        if (need_ntt == 0u || need_ntt > bm_poly_context_max_ntt_len(pctx)) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t bx = 0ull;
    if (mul_u64_ovf((uint64_t)batch * n, sizeof(uint64_t), &bx) ||
        bx > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)cb;
        if (cmd.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x.buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y.buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out.buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(xb, x.off, (size_t)bx) ||
            !check_range(yb, y.off, (size_t)bx) ||
            !check_range(ob, out.off, (size_t)bx) ||
            check_optional_summary(summary) != BM_OK) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(ob, out.off, (size_t)bx, xb, x.off, (size_t)bx) ||
            bufs_overlap(ob, out.off, (size_t)bx, yb, y.off, (size_t)bx) ||
            check_summary_disjoint(summary, xb, x.off, (size_t)bx) != BM_OK ||
            check_summary_disjoint(summary, yb, y.off, (size_t)bx) != BM_OK ||
            check_summary_disjoint(summary, ob, out.off, (size_t)bx) != BM_OK) {
            return BM_ERR_ARG;
        }
        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;
        poly_need nd;
        memset(&nd, 0, sizeof nd);
        add_tree_need(&nd, n, n, batch, 1);
        BmPolyScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !sc_prepare(sc, ctx->dev, &nd)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], 0u, 1u);
        enc_poly_interp_core(enc, lazy_cache_get(ctx), cbufs, sc, xb, x.off, yb, y.off,
                             n, ob, out.off, batch);
        enc_write_summary(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], sb, summary.off,
                          batch, n, log2_u32(next_pow2_u32(n)), 1u);
        [enc endEncoding];
        sc.doneSig++;
        [cmd encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_poly_gcd_mod_u64_encode(bm_gpu_poly *ctx, void *cb,
                                         const bm_poly_context *pctx,
                                         bm_poly_buf a, uint32_t len_a,
                                         bm_poly_buf b, uint32_t len_b,
                                         bm_poly_buf g_out, bm_poly_buf u_out,
                                         bm_poly_buf v_out, uint32_t batch,
                                         bm_poly_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || pctx == NULL || a.buf == NULL ||
        b.buf == NULL || g_out.buf == NULL || len_a == 0u || len_b == 0u ||
        batch == 0u) {
        return BM_ERR_ARG;
    }
    if (batch > BM_POLY_MAX_BATCH || len_a > BM_POLY_MAX_GCD_N ||
        len_b > BM_POLY_MAX_GCD_N) {
        return BM_ERR_RANGE;
    }
    const uint32_t lg = len_a > len_b ? len_a : len_b;
    uint64_t ba = 0ull, bb = 0ull, bg = 0ull;
    if (mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        mul_u64_ovf((uint64_t)batch * len_b, sizeof(uint64_t), &bb) ||
        mul_u64_ovf((uint64_t)batch * lg, sizeof(uint64_t), &bg) ||
        ba > BM_POLY_MAX_BYTES || bb > BM_POLY_MAX_BYTES ||
        bg > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)cb;
        if (cmd.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_out.buf;
        id<MTLBuffer> ub = (__bridge id<MTLBuffer>)u_out.buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_out.buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(ab, a.off, (size_t)ba) ||
            !check_range(b_b, b.off, (size_t)bb) ||
            !check_range(gb, g_out.off, (size_t)bg) ||
            (ub != nil && !check_range(ub, u_out.off, (size_t)bb)) ||
            (vb != nil && !check_range(vb, v_out.off, (size_t)ba)) ||
            check_optional_summary(summary) != BM_OK) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(gb, g_out.off, (size_t)bg, ab, a.off, (size_t)ba) ||
            bufs_overlap(gb, g_out.off, (size_t)bg, b_b, b.off, (size_t)bb) ||
            (ub != nil &&
             (bufs_overlap(ub, u_out.off, (size_t)bb, ab, a.off, (size_t)ba) ||
              bufs_overlap(ub, u_out.off, (size_t)bb, b_b, b.off, (size_t)bb) ||
              bufs_overlap(ub, u_out.off, (size_t)bb, gb, g_out.off, (size_t)bg))) ||
            (vb != nil &&
             (bufs_overlap(vb, v_out.off, (size_t)ba, ab, a.off, (size_t)ba) ||
              bufs_overlap(vb, v_out.off, (size_t)ba, b_b, b.off, (size_t)bb) ||
              bufs_overlap(vb, v_out.off, (size_t)ba, gb, g_out.off, (size_t)bg) ||
              (ub != nil &&
               bufs_overlap(vb, v_out.off, (size_t)ba, ub, u_out.off, (size_t)bb)))) ||
            check_summary_disjoint(summary, ab, a.off, (size_t)ba) != BM_OK ||
            check_summary_disjoint(summary, b_b, b.off, (size_t)bb) != BM_OK ||
            check_summary_disjoint(summary, gb, g_out.off, (size_t)bg) != BM_OK ||
            check_summary_disjoint(summary, ub, u_out.off, (size_t)bb) != BM_OK ||
            check_summary_disjoint(summary, vb, v_out.off, (size_t)ba) != BM_OK) {
            return BM_ERR_ARG;
        }
        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;
        poly_need nd;
        memset(&nd, 0, sizeof nd);
        add_gcd_need(&nd, len_a, len_b, ub != nil, vb != nil, batch);
        BmPolyScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !sc_prepare(sc, ctx->dev, &nd)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_poly_gcd_core(enc, lazy_cache_get(ctx), cbufs, sc, ab, a.off, len_a, b_b,
                          b.off, len_b, gb, g_out.off, ub, u_out.off, vb,
                          v_out.off, batch);
        enc_write_summary(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], sb, summary.off,
                          batch, lg, lg, 0u);
        [enc endEncoding];
        sc.doneSig++;
        [cmd encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_poly_roots_f32_encode(bm_gpu_poly *ctx, void *cb,
                                       bm_poly_buf coeffs, uint32_t deg,
                                       uint32_t batch, bm_poly_buf roots_out,
                                       uint32_t flags, uint32_t max_iters,
                                       float tol, bm_poly_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || coeffs.buf == NULL ||
        roots_out.buf == NULL || deg == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(tol)) return BM_ERR_NONFINITE;
    if ((flags & ~BM_POLY_FLAG_REAL_COEFFS) != 0u) return BM_ERR_ARG;
    if (deg > BM_POLY_MAX_ROOTS_DEG || batch > BM_POLY_MAX_BATCH ||
        max_iters > BM_POLY_MAX_ROOTS_ITERS || tol < 0.0f || tol > 0.1f) {
        return BM_ERR_RANGE;
    }
    const uint32_t stride_in = (flags & BM_POLY_FLAG_REAL_COEFFS) != 0u
                                   ? (deg + 1u)
                                   : (2u * (deg + 1u));
    const uint32_t stride_out = 2u * deg;
    uint64_t bi = 0ull, bo = 0ull;
    if (mul_u64_ovf((uint64_t)batch * stride_in, sizeof(float), &bi) ||
        mul_u64_ovf((uint64_t)batch * stride_out, sizeof(float), &bo) ||
        bi > BM_POLY_MAX_BYTES || bo > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)cb;
        if (cmd.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> c_b = (__bridge id<MTLBuffer>)coeffs.buf;
        id<MTLBuffer> r_b = (__bridge id<MTLBuffer>)roots_out.buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(c_b, coeffs.off, (size_t)bi) ||
            !check_range(r_b, roots_out.off, (size_t)bo) ||
            check_optional_summary(summary) != BM_OK) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(r_b, roots_out.off, (size_t)bo, c_b, coeffs.off,
                         (size_t)bi) ||
            check_summary_disjoint(summary, c_b, coeffs.off, (size_t)bi) != BM_OK ||
            check_summary_disjoint(summary, r_b, roots_out.off, (size_t)bo) != BM_OK) {
            return BM_ERR_ARG;
        }
        poly_need nd;
        memset(&nd, 0, sizeof nd);
        need_max(&nd.sh[SH_STAT], 64u);
        BmPolyScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !sc_prepare(sc, ctx->dev, &nd)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], 0u, 1u);
        enc_poly_roots_core(enc, lazy_cache_get(ctx), sc, c_b, coeffs.off, deg, batch,
                            r_b, roots_out.off, flags, max_iters, tol);
        enc_write_summary(enc, lazy_cache_get(ctx), sc->_sh[SH_STAT], sb, summary.off,
                          batch, deg, max_iters > 0u ? max_iters : BM_POLY_DEFAULT_ROOTS_ITERS, 1u);
        [enc endEncoding];
        sc.doneSig++;
        [cmd encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Engine Lifecycle, Adaptive HETERO Calibration, & Synchronous API
// ---------------------------------------------------------------------------

static bm_status wait_event_spin(bm_gpu_poly *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + POLY_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_poly *eng,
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

static void poly_update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * POLY_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = POLY_HETERO_RATE_ALPHA * cur +
                (1.0 - POLY_HETERO_RATE_ALPHA) * (*slot);
    }
}

static void poly_update_launch(double *slot, uint64_t ns)
{
    if (ns > POLY_HETERO_OH_CAP_NS) ns = POLY_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_poly *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const poly_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < POLY_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_poly *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    poly_hetero_state *tr = &eng->hetero[op];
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
                tr->gpu_frac = POLY_HETERO_MIN_FRAC;
                return POLY_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < POLY_HETERO_MIN_FRAC) f = POLY_HETERO_MIN_FRAC;
        if (f > POLY_HETERO_MAX_FRAC) f = POLY_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= POLY_HETERO_HYSTERESIS) tr->gpu_frac = f;
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static void hetero_record(bm_gpu_poly *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    poly_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        poly_update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        poly_update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) poly_update_launch(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = ((tr->calls & (POLY_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
}

static void hetero_tick_cpu_fallback(bm_gpu_poly *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return;
    poly_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->recal = ((tr->calls & (POLY_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
}

static int hetero_prefer_gpu_only(bm_gpu_poly *eng, int op, uint64_t key,
                                  double total_work, uint32_t batch,
                                  uint32_t split)
{
    if (eng->user_split_frac > 0.0f || split == 0u || split >= batch) return 0;
    const poly_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key || tr->calls < POLY_HETERO_CAL_CALLS || tr->recal != 0u ||
        tr->gpu_rate <= 0.0 || tr->cpu_rate <= 0.0) {
        return 0;
    }
    const double t_gpu_only = total_work / tr->gpu_rate + tr->gpu_launch_ns;
    const double fg = (double)split / (double)batch;
    const double fc = (double)(batch - split) / (double)batch;
    const double t_sp_gpu = (fg * total_work) / tr->gpu_rate + tr->gpu_launch_ns;
    const double t_sp_cpu = (fc * total_work) / tr->cpu_rate;
    const double t_split = t_sp_gpu > t_sp_cpu ? t_sp_gpu : t_sp_cpu;
    return (t_gpu_only < t_split * 0.99) ? 1 : 0;
}

// Strict 128-byte cache-line-disjoint split count in [1, batch - 1] across up
// to 3 simultaneous output buffers. Returns 0 if no aligned split exists.
static uint32_t align_hetero_split_multi(uint32_t batch, double frac,
                                         int n_outs, const size_t *offs,
                                         const uint64_t *rows)
{
    if (batch < 2u || n_outs <= 0) return 0u;
    uint64_t step = 1ull;
    for (int k = 0; k < n_outs; k++) {
        if (rows[k] == 0ull) continue;
        const uint64_t sk = cacheline_step_u64(rows[k]);
        // lcm(step, sk) (both are powers of two dividing 128!)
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
    if (min_v >= (uint64_t)batch) return 0u;
    const uint64_t max_v =
        rem + ((((uint64_t)batch - 1ull) - rem) / step) * step;
    if (max_v < min_v) return 0u;
    int64_t target = llround(frac * (double)batch);
    if (target <= (int64_t)min_v) return (uint32_t)min_v;
    if (target >= (int64_t)max_v) return (uint32_t)max_v;
    uint64_t k = ((uint64_t)target - rem + (step >> 1)) / step;
    uint64_t g = rem + k * step;
    if (g < min_v) g = min_v;
    if (g > max_v) g = max_v;
    return (uint32_t)g;
}

static bm_poly_mode resolve_mode(bm_gpu_poly *eng, int any_priv, uint64_t work,
                                 uint64_t min_gpu_work)
{
    if (eng->mode == BM_POLY_CPU) return BM_POLY_CPU;
    if (eng->mode == BM_POLY_GPU) return BM_POLY_GPU;
    if (eng->mode == BM_POLY_HETERO) return BM_POLY_HETERO;
    if (any_priv) return BM_POLY_GPU;
    if (work < min_gpu_work) return BM_POLY_CPU;
    return BM_POLY_GPU;
}

bm_status bm_gpu_poly_create(void *device, void *queue, bm_poly_mode mode,
                             bm_gpu_poly **out, char *message,
                             size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_poly_create args");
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
            set_msg(message, message_size, "failed to create MTLCommandQueue");
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmPolyScratch *sync_sc = [[BmPolyScratch alloc] init];
        BmPolyScratchPool *pool = [[BmPolyScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_poly *eng = (bm_gpu_poly *)calloc(1u, sizeof(bm_gpu_poly));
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
    if (mode != BM_POLY_CPU && mode != BM_POLY_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_poly_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_poly_free(bm_gpu_poly *ctx)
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

bm_status bm_gpu_poly_set_split(bm_gpu_poly *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1A. Synchronous Polynomial Multiply
// ---------------------------------------------------------------------------

bm_status bm_gpu_poly_mul_mod_u64(bm_gpu_poly *ctx, const bm_poly_context *pctx,
                                  bm_poly_buf a, uint32_t len_a, bm_poly_buf b,
                                  uint32_t len_b, bm_poly_buf out,
                                  uint32_t batch, const bm_poly_params *params,
                                  bm_poly_info *info)
{
    if (ctx == NULL || pctx == NULL || a.buf == NULL || b.buf == NULL ||
        out.buf == NULL || len_a == 0u || len_b == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH) return BM_ERR_RANGE;
    const uint32_t len_o = bm_poly_mul_out_len(len_a, len_b);
    if (len_o == 0u) return BM_ERR_RANGE;
    uint32_t ntt_n = next_pow2_u32(len_o);
    if (ntt_n < 2u) ntt_n = 2u;
    if (ntt_n > bm_poly_context_max_ntt_len(pctx)) return BM_ERR_RANGE;

    uint64_t ba = 0ull, bb = 0ull, bo = 0ull;
    if (mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        mul_u64_ovf((uint64_t)batch * len_b, sizeof(uint64_t), &bb) ||
        mul_u64_ovf((uint64_t)batch * len_o, sizeof(uint64_t), &bo) ||
        ba > BM_POLY_MAX_BYTES || bb > BM_POLY_MAX_BYTES ||
        bo > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out.buf;
        if (!check_range(ab, a.off, (size_t)ba) ||
            !check_range(b_b, b.off, (size_t)bb) ||
            !check_range(ob, out.off, (size_t)bo)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(ob, out.off, (size_t)bo, ab, a.off, (size_t)ba) ||
            bufs_overlap(ob, out.off, (size_t)bo, b_b, b.off, (size_t)bb)) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(ab) || is_private_buf(b_b) || is_private_buf(ob);
        if (any_priv &&
            (ctx->mode == BM_POLY_CPU || ctx->mode == BM_POLY_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t th = bm_poly_resolve_threads(params);
        const bm_poly_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * ntt_n, 4096ull);
        const int is_sq = (ab == b_b && a.off == b.off && len_a == len_b);

        if (eff == BM_POLY_CPU) {
            const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
            const uint64_t *pb = (const uint64_t *)((const uint8_t *)b_b.contents + b.off);
            uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
            bm_status st =
                bm_poly_cpu_mul_range(pctx, pa, len_a, pb, len_b, po, 0u, batch, th);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = batch;
                info->steps = ntt_n;
                info->extra = len_o;
                info->bytes_in = is_sq ? ba : (ba + bb);
                info->bytes_out = bo;
            }
            return st;
        }

        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;

        pthread_mutex_lock(&ctx->lock);
        uint32_t g_items = batch;
        const uint64_t key = shape_key(POP_MUL, len_a, len_b, batch);
        const double total_work = (double)batch * (double)ntt_n;
        int do_cal = 0;

        if (eff == BM_POLY_HETERO && batch >= 2u) {
            const double frac =
                hetero_choose_frac(ctx, POP_MUL, key, total_work, 0.70);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, POP_MUL, key);
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
                const uint64_t *pb = (const uint64_t *)((const uint8_t *)b_b.contents + b.off);
                uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
                bm_status st = bm_poly_cpu_mul_range(pctx, pa, len_a, pb, len_b,
                                                     po, 0u, batch, th);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = batch;
                    info->steps = ntt_n;
                    info->extra = len_o;
                    info->bytes_in = is_sq ? ba : (ba + bb);
                    info->bytes_out = bo;
                }
                return st;
            }
            const size_t offs[1] = {out.off};
            const uint64_t rows[1] = {(uint64_t)len_o * sizeof(uint64_t)};
            const uint32_t split =
                align_hetero_split_multi(batch, frac, 1, offs, rows);
            if (split > 0u) {
                if (hetero_prefer_gpu_only(ctx, POP_MUL, key, total_work, batch,
                                           split)) {
                    hetero_tick_cpu_fallback(ctx, POP_MUL, key);
                } else {
                    g_items = split;
                    do_cal = want_hetero_cal_wait(ctx, POP_MUL, key);
                }
            }
        }

        poly_need nd;
        memset(&nd, 0, sizeof nd);
        add_mul_need(&nd, len_a, len_b, g_items);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (cmd == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_poly_mul_core(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, ab, a.off,
                          len_a, b_b, b.off, len_b, ob, out.off, g_items);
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
            const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
            const uint64_t *pb = (const uint64_t *)((const uint8_t *)b_b.contents + b.off);
            uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
            cst = bm_poly_cpu_mul_range(pctx, pa, len_a, pb, len_b, po, g_items,
                                        batch, th);
            const uint64_t t_c1 = bm_cpu_now_ns();
            if (do_cal || info != NULL) {
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                const uint64_t t_end = bm_cpu_now_ns();
                const CFTimeInterval gs = cmd.GPUStartTime;
                const CFTimeInterval ge = cmd.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                const uint64_t wall = t_end - t_sub;
                const uint64_t oh = (wall > (uint64_t)gpu_ns) ? (wall - (uint64_t)gpu_ns) : 0ull;
                hetero_record(ctx, POP_MUL, key, (double)g_items * ntt_n,
                              (double)c_items * ntt_n, (uint64_t)gpu_ns,
                              t_c1 - t_c0, oh, 1);
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cmd.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
                hetero_record(ctx, POP_MUL, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0);
            }
        } else {
            gst = commit_and_wait_locked(ctx, cmd, info != NULL ? &gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_status st = merge_status(gst, cst);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->steps = ntt_n;
            info->extra = len_o;
            info->gpu_ns = gpu_ns;
            info->bytes_in = is_sq ? ba : (ba + bb);
            info->bytes_out = bo;
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// 1B. Synchronous Newton Power-Series Inversion
// ---------------------------------------------------------------------------

bm_status bm_gpu_poly_inv_mod_u64(bm_gpu_poly *ctx, const bm_poly_context *pctx,
                                  bm_poly_buf a, uint32_t len_a, uint32_t n_out,
                                  bm_poly_buf out, uint32_t batch,
                                  const bm_poly_params *params,
                                  bm_poly_info *info)
{
    if (ctx == NULL || pctx == NULL || a.buf == NULL || out.buf == NULL ||
        len_a == 0u || n_out == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH || n_out > BM_POLY_MAX_DIVREM_N ||
        len_a > BM_POLY_MAX_NTT_LEN) {
        return BM_ERR_RANGE;
    }
    const uint32_t n_full = next_pow2_u32(n_out);
    if (n_out > 32u &&
        (n_full == 0u || n_full > bm_poly_context_max_ntt_len(pctx))) {
        return BM_ERR_RANGE;
    }
    uint64_t ba = 0ull, bo = 0ull;
    if (mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        mul_u64_ovf((uint64_t)batch * n_out, sizeof(uint64_t), &bo) ||
        ba > BM_POLY_MAX_BYTES || bo > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out.buf;
        if (!check_range(ab, a.off, (size_t)ba) ||
            !check_range(ob, out.off, (size_t)bo) ||
            bufs_overlap(ob, out.off, (size_t)bo, ab, a.off, (size_t)ba)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ab) || is_private_buf(ob);
        if (any_priv &&
            (ctx->mode == BM_POLY_CPU || ctx->mode == BM_POLY_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t th = bm_poly_resolve_threads(params);
        const bm_poly_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * n_out, 4096ull);

        if (eff == BM_POLY_CPU) {
            const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
            uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
            bm_status st =
                bm_poly_cpu_inv_range(pctx, pa, len_a, n_out, po, 0u, batch, th);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = batch;
                info->steps = log2_u32(n_full > 1u ? n_full : 1u);
                info->extra = n_out;
                info->bytes_in = ba;
                info->bytes_out = bo;
            }
            return st;
        }

        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;

        pthread_mutex_lock(&ctx->lock);
        uint32_t g_items = batch;
        const uint64_t key = shape_key(POP_INV, len_a, n_out, batch);
        const double total_work = (double)batch * (double)n_out;
        int do_cal = 0;

        if (eff == BM_POLY_HETERO && batch >= 2u) {
            const double frac =
                hetero_choose_frac(ctx, POP_INV, key, total_work, 0.70);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, POP_INV, key);
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
                uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
                bm_status st = bm_poly_cpu_inv_range(pctx, pa, len_a, n_out, po,
                                                     0u, batch, th);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = batch;
                    info->steps = log2_u32(n_full > 1u ? n_full : 1u);
                    info->extra = n_out;
                    info->bytes_in = ba;
                    info->bytes_out = bo;
                }
                return st;
            }
            const size_t offs[1] = {out.off};
            const uint64_t rows[1] = {(uint64_t)n_out * sizeof(uint64_t)};
            const uint32_t split =
                align_hetero_split_multi(batch, frac, 1, offs, rows);
            if (split > 0u) {
                if (hetero_prefer_gpu_only(ctx, POP_INV, key, total_work, batch,
                                           split)) {
                    hetero_tick_cpu_fallback(ctx, POP_INV, key);
                } else {
                    g_items = split;
                    do_cal = want_hetero_cal_wait(ctx, POP_INV, key);
                }
            }
        }

        poly_need nd;
        memset(&nd, 0, sizeof nd);
        add_inv_need(&nd, n_out, g_items);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (cmd == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), ctx->sync_scratch->_sh[SH_STAT], 0u, 1u);
        enc_poly_inv_core(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, ab, a.off,
                          len_a, n_out, ob, out.off, g_items);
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
            const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
            uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
            cst = bm_poly_cpu_inv_range(pctx, pa, len_a, n_out, po, g_items,
                                        batch, th);
            const uint64_t t_c1 = bm_cpu_now_ns();
            if (do_cal || info != NULL) {
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                const uint64_t t_end = bm_cpu_now_ns();
                const CFTimeInterval gs = cmd.GPUStartTime;
                const CFTimeInterval ge = cmd.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                const uint64_t wall = t_end - t_sub;
                const uint64_t oh = (wall > (uint64_t)gpu_ns) ? (wall - (uint64_t)gpu_ns) : 0ull;
                hetero_record(ctx, POP_INV, key, (double)g_items * n_out,
                              (double)c_items * n_out, (uint64_t)gpu_ns,
                              t_c1 - t_c0, oh, 1);
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cmd.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
                hetero_record(ctx, POP_INV, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0);
            }
        } else {
            gst = commit_and_wait_locked(ctx, cmd, info != NULL ? &gpu_ns : NULL);
        }
        if (gst == BM_OK) {
            const uint32_t fl =
                ((const uint32_t *)ctx->sync_scratch->_sh[SH_STAT].contents)[0];
            gst = decode_stat_word(fl);
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_status st = merge_status(gst, cst);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->steps = log2_u32(n_full > 1u ? n_full : 1u);
            info->extra = n_out;
            info->gpu_ns = gpu_ns;
            info->bytes_in = ba;
            info->bytes_out = bo;
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// 2. Synchronous Polynomial Euclidean DivRem
// ---------------------------------------------------------------------------

bm_status bm_gpu_poly_divrem_mod_u64(bm_gpu_poly *ctx,
                                     const bm_poly_context *pctx, bm_poly_buf a,
                                     uint32_t len_a, bm_poly_buf b,
                                     uint32_t len_b, bm_poly_buf q_out,
                                     bm_poly_buf r_out, uint32_t batch,
                                     const bm_poly_params *params,
                                     bm_poly_info *info)
{
    if (ctx == NULL || pctx == NULL || a.buf == NULL || b.buf == NULL ||
        q_out.buf == NULL || r_out.buf == NULL || len_a == 0u || len_b == 0u ||
        batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH || len_a > BM_POLY_MAX_DIVREM_N ||
        len_b > BM_POLY_MAX_DIVREM_N) {
        return BM_ERR_RANGE;
    }
    const uint32_t max_ab = len_a > len_b ? len_a : len_b;
    const uint32_t need_ntt = next_pow2_u32(max_ab * 2u);
    uint64_t ba = 0ull, bb = 0ull;
    if (mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        mul_u64_ovf((uint64_t)batch * len_b, sizeof(uint64_t), &bb) ||
        ba > BM_POLY_MAX_BYTES || bb > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> qb = (__bridge id<MTLBuffer>)q_out.buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)r_out.buf;
        if (!check_range(ab, a.off, (size_t)ba) ||
            !check_range(b_b, b.off, (size_t)bb) ||
            !check_range(qb, q_out.off, (size_t)ba) ||
            !check_range(rb, r_out.off, (size_t)bb)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(qb, q_out.off, (size_t)ba, ab, a.off, (size_t)ba) ||
            bufs_overlap(qb, q_out.off, (size_t)ba, b_b, b.off, (size_t)bb) ||
            bufs_overlap(rb, r_out.off, (size_t)bb, ab, a.off, (size_t)ba) ||
            bufs_overlap(rb, r_out.off, (size_t)bb, b_b, b.off, (size_t)bb) ||
            bufs_overlap(qb, q_out.off, (size_t)ba, rb, r_out.off, (size_t)bb)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ab) || is_private_buf(b_b) ||
                             is_private_buf(qb) || is_private_buf(rb);
        if (any_priv &&
            (ctx->mode == BM_POLY_CPU || ctx->mode == BM_POLY_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t th = bm_poly_resolve_threads(params);
        const bm_poly_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * len_a, 2048ull);
        if ((eff != BM_POLY_CPU || (len_a > 64u && len_b > 32u)) &&
            (need_ntt == 0u || need_ntt > bm_poly_context_max_ntt_len(pctx))) {
            return BM_ERR_RANGE;
        }

        if (eff == BM_POLY_CPU) {
            const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
            const uint64_t *pb = (const uint64_t *)((const uint8_t *)b_b.contents + b.off);
            uint64_t *pq = (uint64_t *)((uint8_t *)qb.contents + q_out.off);
            uint64_t *pr = (uint64_t *)((uint8_t *)rb.contents + r_out.off);
            bm_status st = bm_poly_cpu_divrem_range(pctx, pa, len_a, pb, len_b,
                                                    pq, pr, 0u, batch, th);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = batch;
                info->steps = need_ntt;
                info->extra = len_a;
                info->bytes_in = ba + bb;
                info->bytes_out = ba + bb;
            }
            return st;
        }

        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;

        // Compute tight n_inv_max when b is host-visible and has non-zero leading term
        uint32_t n_inv_max = len_a;
        if (!is_private_buf(b_b) && len_a >= len_b) {
            const uint64_t prime = bm_poly_context_prime(pctx);
            const uint64_t *pb =
                (const uint64_t *)((const uint8_t *)b_b.contents + b.off);
            int all_lead_nz = 1;
            for (uint32_t bi = 0u; bi < batch; bi++) {
                if ((pb[(size_t)bi * len_b + (len_b - 1u)] % prime) == 0ull) {
                    all_lead_nz = 0;
                    break;
                }
            }
            if (all_lead_nz) n_inv_max = len_a - len_b + 1u;
        }

        pthread_mutex_lock(&ctx->lock);
        uint32_t g_items = batch;
        const uint64_t key = shape_key(POP_DIVREM, len_a, len_b, batch);
        const double total_work = (double)batch * (double)len_a;
        int do_cal = 0;

        if (eff == BM_POLY_HETERO && batch >= 2u) {
            const double frac =
                hetero_choose_frac(ctx, POP_DIVREM, key, total_work, 0.70);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, POP_DIVREM, key);
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
                const uint64_t *pb = (const uint64_t *)((const uint8_t *)b_b.contents + b.off);
                uint64_t *pq = (uint64_t *)((uint8_t *)qb.contents + q_out.off);
                uint64_t *pr = (uint64_t *)((uint8_t *)rb.contents + r_out.off);
                bm_status st = bm_poly_cpu_divrem_range(pctx, pa, len_a, pb,
                                                        len_b, pq, pr, 0u,
                                                        batch, th);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = batch;
                    info->steps = need_ntt;
                    info->extra = len_a;
                    info->bytes_in = ba + bb;
                    info->bytes_out = ba + bb;
                }
                return st;
            }
            const size_t offs[2] = {q_out.off, r_out.off};
            const uint64_t rows[2] = {(uint64_t)len_a * sizeof(uint64_t),
                                      (uint64_t)len_b * sizeof(uint64_t)};
            const uint32_t split =
                align_hetero_split_multi(batch, frac, 2, offs, rows);
            if (split > 0u) {
                if (hetero_prefer_gpu_only(ctx, POP_DIVREM, key, total_work,
                                           batch, split)) {
                    hetero_tick_cpu_fallback(ctx, POP_DIVREM, key);
                } else {
                    g_items = split;
                    do_cal = want_hetero_cal_wait(ctx, POP_DIVREM, key);
                }
            }
        }

        poly_need nd;
        memset(&nd, 0, sizeof nd);
        add_divrem_need(&nd, len_a, len_b, n_inv_max, g_items);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (cmd == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), ctx->sync_scratch->_sh[SH_STAT], 0u, 1u);
        enc_poly_divrem_core(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, ab,
                             a.off, len_a, b_b, b.off, len_b, qb, q_out.off, rb,
                             r_out.off, n_inv_max, g_items);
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
            const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
            const uint64_t *pb = (const uint64_t *)((const uint8_t *)b_b.contents + b.off);
            uint64_t *pq = (uint64_t *)((uint8_t *)qb.contents + q_out.off);
            uint64_t *pr = (uint64_t *)((uint8_t *)rb.contents + r_out.off);
            cst = bm_poly_cpu_divrem_range(pctx, pa, len_a, pb, len_b, pq, pr,
                                           g_items, batch, th);
            const uint64_t t_c1 = bm_cpu_now_ns();
            if (do_cal || info != NULL) {
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                const uint64_t t_end = bm_cpu_now_ns();
                const CFTimeInterval gs = cmd.GPUStartTime;
                const CFTimeInterval ge = cmd.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                const uint64_t wall = t_end - t_sub;
                const uint64_t oh = (wall > (uint64_t)gpu_ns) ? (wall - (uint64_t)gpu_ns) : 0ull;
                hetero_record(ctx, POP_DIVREM, key, (double)g_items * len_a,
                              (double)c_items * len_a, (uint64_t)gpu_ns,
                              t_c1 - t_c0, oh, 1);
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cmd.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
                hetero_record(ctx, POP_DIVREM, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0);
            }
        } else {
            gst = commit_and_wait_locked(ctx, cmd, info != NULL ? &gpu_ns : NULL);
        }
        if (gst == BM_OK) {
            const uint32_t fl =
                ((const uint32_t *)ctx->sync_scratch->_sh[SH_STAT].contents)[0];
            gst = decode_stat_word(fl);
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_status st = merge_status(gst, cst);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->steps = need_ntt;
            info->extra = len_a;
            info->gpu_ns = gpu_ns;
            info->bytes_in = ba + bb;
            info->bytes_out = ba + bb;
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// 3. Synchronous Subproduct-Tree Fast Multipoint Evaluation
// ---------------------------------------------------------------------------

bm_status bm_gpu_poly_eval_mod_u64(bm_gpu_poly *ctx,
                                   const bm_poly_context *pctx,
                                   bm_poly_buf poly, uint32_t len_poly,
                                   bm_poly_buf points, uint32_t n_points,
                                   bm_poly_buf out, uint32_t batch,
                                   const bm_poly_params *params,
                                   bm_poly_info *info)
{
    if (ctx == NULL || pctx == NULL || poly.buf == NULL || points.buf == NULL ||
        out.buf == NULL || len_poly == 0u || n_points == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH || len_poly > BM_POLY_MAX_DIVREM_N ||
        n_points > BM_POLY_MAX_EVAL_N) {
        return BM_ERR_RANGE;
    }
    if (n_points > 32u && len_poly > 32u) {
        const uint32_t need_ntt = next_pow2_u32(
            (len_poly > n_points ? len_poly : n_points) * 2u);
        if (need_ntt == 0u || need_ntt > bm_poly_context_max_ntt_len(pctx)) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t bp = 0ull, bx = 0ull;
    if (mul_u64_ovf((uint64_t)batch * len_poly, sizeof(uint64_t), &bp) ||
        mul_u64_ovf((uint64_t)batch * n_points, sizeof(uint64_t), &bx) ||
        bp > BM_POLY_MAX_BYTES || bx > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)poly.buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)points.buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out.buf;
        if (!check_range(pb, poly.off, (size_t)bp) ||
            !check_range(xb, points.off, (size_t)bx) ||
            !check_range(ob, out.off, (size_t)bx)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(ob, out.off, (size_t)bx, pb, poly.off, (size_t)bp) ||
            bufs_overlap(ob, out.off, (size_t)bx, xb, points.off, (size_t)bx)) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(pb) || is_private_buf(xb) || is_private_buf(ob);
        if (any_priv &&
            (ctx->mode == BM_POLY_CPU || ctx->mode == BM_POLY_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t th = bm_poly_resolve_threads(params);
        const bm_poly_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * n_points, 1024ull);

        if (eff == BM_POLY_CPU) {
            const uint64_t *pp = (const uint64_t *)((const uint8_t *)pb.contents + poly.off);
            const uint64_t *px = (const uint64_t *)((const uint8_t *)xb.contents + points.off);
            uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
            bm_status st = bm_poly_cpu_eval_range(pctx, pp, len_poly, px,
                                                  n_points, po, 0u, batch, th);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = batch;
                info->steps = log2_u32(next_pow2_u32(n_points));
                info->extra = n_points;
                info->bytes_in = bp + bx;
                info->bytes_out = bx;
            }
            return st;
        }

        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;

        pthread_mutex_lock(&ctx->lock);
        uint32_t g_items = batch;
        const uint64_t key = shape_key(POP_EVAL, len_poly, n_points, batch);
        const double total_work = (double)batch * (double)n_points;
        int do_cal = 0;

        if (eff == BM_POLY_HETERO && batch >= 2u) {
            const double frac =
                hetero_choose_frac(ctx, POP_EVAL, key, total_work, 0.70);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, POP_EVAL, key);
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t *pp = (const uint64_t *)((const uint8_t *)pb.contents + poly.off);
                const uint64_t *px = (const uint64_t *)((const uint8_t *)xb.contents + points.off);
                uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
                bm_status st = bm_poly_cpu_eval_range(
                    pctx, pp, len_poly, px, n_points, po, 0u, batch, th);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = batch;
                    info->steps = log2_u32(next_pow2_u32(n_points));
                    info->extra = n_points;
                    info->bytes_in = bp + bx;
                    info->bytes_out = bx;
                }
                return st;
            }
            const size_t offs[1] = {out.off};
            const uint64_t rows[1] = {(uint64_t)n_points * sizeof(uint64_t)};
            const uint32_t split =
                align_hetero_split_multi(batch, frac, 1, offs, rows);
            if (split > 0u) {
                if (hetero_prefer_gpu_only(ctx, POP_EVAL, key, total_work,
                                           batch, split)) {
                    hetero_tick_cpu_fallback(ctx, POP_EVAL, key);
                } else {
                    g_items = split;
                    do_cal = want_hetero_cal_wait(ctx, POP_EVAL, key);
                }
            }
        }

        poly_need nd;
        memset(&nd, 0, sizeof nd);
        add_tree_need(&nd, len_poly, n_points, g_items, 0);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (cmd == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        if (n_points <= 32u || len_poly <= 32u) {
            HornerP hp = {
                len_poly, n_points, g_items, (uint32_t)(poly.off >> 2),
                (uint32_t)(points.off >> 2), (uint32_t)(out.off >> 2), 0u, 0u
            };
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[KP_HORNER]];
            [enc setBuffer:pb offset:0u atIndex:0u];
            [enc setBuffer:xb offset:0u atIndex:1u];
            [enc setBuffer:ob offset:0u atIndex:2u];
            [enc setBuffer:cbufs.meta offset:0u atIndex:3u];
            [enc setBytes:&hp length:sizeof hp atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(n_points, 64u), g_items, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        } else {
            const uint32_t K = next_pow2_u32(n_points);
            enc_zero_u32(enc, lazy_cache_get(ctx), ctx->sync_scratch->_sh[SH_STAT], 0u, 1u);
            enc_tree_build(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, xb,
                           points.off, n_points, K, g_items);
            enc_tree_eval(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, xb,
                          points.off, n_points, K, pb, poly.off, len_poly, ob,
                          out.off, g_items);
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
            const uint64_t *pp = (const uint64_t *)((const uint8_t *)pb.contents + poly.off);
            const uint64_t *px = (const uint64_t *)((const uint8_t *)xb.contents + points.off);
            uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
            cst = bm_poly_cpu_eval_range(pctx, pp, len_poly, px, n_points, po,
                                         g_items, batch, th);
            const uint64_t t_c1 = bm_cpu_now_ns();
            if (do_cal || info != NULL) {
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                const uint64_t t_end = bm_cpu_now_ns();
                const CFTimeInterval gs = cmd.GPUStartTime;
                const CFTimeInterval ge = cmd.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                const uint64_t wall = t_end - t_sub;
                const uint64_t oh = (wall > (uint64_t)gpu_ns) ? (wall - (uint64_t)gpu_ns) : 0ull;
                hetero_record(ctx, POP_EVAL, key, (double)g_items * n_points,
                              (double)c_items * n_points, (uint64_t)gpu_ns,
                              t_c1 - t_c0, oh, 1);
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cmd.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
                hetero_record(ctx, POP_EVAL, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0);
            }
        } else {
            gst = commit_and_wait_locked(ctx, cmd, info != NULL ? &gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_status st = merge_status(gst, cst);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->steps = log2_u32(next_pow2_u32(n_points));
            info->extra = n_points;
            info->gpu_ns = gpu_ns;
            info->bytes_in = bp + bx;
            info->bytes_out = bx;
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// 4. Synchronous O(N log^2 N) Fast Lagrange Interpolation
// ---------------------------------------------------------------------------

bm_status bm_gpu_poly_interp_mod_u64(bm_gpu_poly *ctx,
                                     const bm_poly_context *pctx, bm_poly_buf x,
                                     bm_poly_buf y, uint32_t n, bm_poly_buf out,
                                     uint32_t batch,
                                     const bm_poly_params *params,
                                     bm_poly_info *info)
{
    if (ctx == NULL || pctx == NULL || x.buf == NULL || y.buf == NULL ||
        out.buf == NULL || n == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH || n > BM_POLY_MAX_INTERP_N) {
        return BM_ERR_RANGE;
    }
    if (n > 32u) {
        const uint32_t need_ntt = next_pow2_u32(n * 2u);
        if (need_ntt == 0u || need_ntt > bm_poly_context_max_ntt_len(pctx)) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t bx = 0ull;
    if (mul_u64_ovf((uint64_t)batch * n, sizeof(uint64_t), &bx) ||
        bx > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x.buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y.buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out.buf;
        if (!check_range(xb, x.off, (size_t)bx) ||
            !check_range(yb, y.off, (size_t)bx) ||
            !check_range(ob, out.off, (size_t)bx)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(ob, out.off, (size_t)bx, xb, x.off, (size_t)bx) ||
            bufs_overlap(ob, out.off, (size_t)bx, yb, y.off, (size_t)bx)) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(xb) || is_private_buf(yb) || is_private_buf(ob);
        if (any_priv &&
            (ctx->mode == BM_POLY_CPU || ctx->mode == BM_POLY_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t th = bm_poly_resolve_threads(params);
        const bm_poly_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * n, 1024ull);

        if (eff == BM_POLY_CPU) {
            const uint64_t *px = (const uint64_t *)((const uint8_t *)xb.contents + x.off);
            const uint64_t *py = (const uint64_t *)((const uint8_t *)yb.contents + y.off);
            uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
            bm_status st =
                bm_poly_cpu_interp_range(pctx, px, py, n, po, 0u, batch, th);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = batch;
                info->steps = log2_u32(next_pow2_u32(n));
                info->extra = n;
                info->bytes_in = 2ull * bx;
                info->bytes_out = bx;
            }
            return st;
        }

        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;

        pthread_mutex_lock(&ctx->lock);
        uint32_t g_items = batch;
        const uint64_t key = shape_key(POP_INTERP, n, batch, 0u);
        const double total_work = (double)batch * (double)n;
        int do_cal = 0;

        if (eff == BM_POLY_HETERO && batch >= 2u) {
            const double frac =
                hetero_choose_frac(ctx, POP_INTERP, key, total_work, 0.70);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, POP_INTERP, key);
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t *px = (const uint64_t *)((const uint8_t *)xb.contents + x.off);
                const uint64_t *py = (const uint64_t *)((const uint8_t *)yb.contents + y.off);
                uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
                bm_status st = bm_poly_cpu_interp_range(pctx, px, py, n, po, 0u,
                                                        batch, th);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = batch;
                    info->steps = log2_u32(next_pow2_u32(n));
                    info->extra = n;
                    info->bytes_in = 2ull * bx;
                    info->bytes_out = bx;
                }
                return st;
            }
            const size_t offs[1] = {out.off};
            const uint64_t rows[1] = {(uint64_t)n * sizeof(uint64_t)};
            const uint32_t split =
                align_hetero_split_multi(batch, frac, 1, offs, rows);
            if (split > 0u) {
                if (hetero_prefer_gpu_only(ctx, POP_INTERP, key, total_work,
                                           batch, split)) {
                    hetero_tick_cpu_fallback(ctx, POP_INTERP, key);
                } else {
                    g_items = split;
                    do_cal = want_hetero_cal_wait(ctx, POP_INTERP, key);
                }
            }
        }

        poly_need nd;
        memset(&nd, 0, sizeof nd);
        add_tree_need(&nd, n, n, g_items, 1);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (cmd == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), ctx->sync_scratch->_sh[SH_STAT], 0u, 1u);
        enc_poly_interp_core(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, xb,
                             x.off, yb, y.off, n, ob, out.off, g_items);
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
            const uint64_t *px = (const uint64_t *)((const uint8_t *)xb.contents + x.off);
            const uint64_t *py = (const uint64_t *)((const uint8_t *)yb.contents + y.off);
            uint64_t *po = (uint64_t *)((uint8_t *)ob.contents + out.off);
            cst = bm_poly_cpu_interp_range(pctx, px, py, n, po, g_items, batch,
                                           th);
            const uint64_t t_c1 = bm_cpu_now_ns();
            if (do_cal || info != NULL) {
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                const uint64_t t_end = bm_cpu_now_ns();
                const CFTimeInterval gs = cmd.GPUStartTime;
                const CFTimeInterval ge = cmd.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                const uint64_t wall = t_end - t_sub;
                const uint64_t oh = (wall > (uint64_t)gpu_ns) ? (wall - (uint64_t)gpu_ns) : 0ull;
                hetero_record(ctx, POP_INTERP, key, (double)g_items * n,
                              (double)c_items * n, (uint64_t)gpu_ns,
                              t_c1 - t_c0, oh, 1);
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cmd.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
                hetero_record(ctx, POP_INTERP, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0);
            }
        } else {
            gst = commit_and_wait_locked(ctx, cmd, info != NULL ? &gpu_ns : NULL);
        }
        if (gst == BM_OK) {
            const uint32_t fl =
                ((const uint32_t *)ctx->sync_scratch->_sh[SH_STAT].contents)[0];
            gst = decode_stat_word(fl);
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_status st = merge_status(gst, cst);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->steps = log2_u32(next_pow2_u32(n));
            info->extra = n;
            info->gpu_ns = gpu_ns;
            info->bytes_in = 2ull * bx;
            info->bytes_out = bx;
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// 5. Synchronous Batched Extended Polynomial GCD & Half-GCD
// ---------------------------------------------------------------------------

bm_status bm_gpu_poly_gcd_mod_u64(bm_gpu_poly *ctx, const bm_poly_context *pctx,
                                  bm_poly_buf a, uint32_t len_a, bm_poly_buf b,
                                  uint32_t len_b, bm_poly_buf g_out,
                                  bm_poly_buf u_out, bm_poly_buf v_out,
                                  uint32_t batch, const bm_poly_params *params,
                                  bm_poly_info *info)
{
    if (ctx == NULL || pctx == NULL || a.buf == NULL || b.buf == NULL ||
        g_out.buf == NULL || len_a == 0u || len_b == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_NONE, 0);
    if (pst != BM_OK) return pst;
    if (batch > BM_POLY_MAX_BATCH || len_a > BM_POLY_MAX_GCD_N ||
        len_b > BM_POLY_MAX_GCD_N) {
        return BM_ERR_RANGE;
    }
    const uint32_t lg = len_a > len_b ? len_a : len_b;
    uint64_t ba = 0ull, bb = 0ull, bg = 0ull;
    if (mul_u64_ovf((uint64_t)batch * len_a, sizeof(uint64_t), &ba) ||
        mul_u64_ovf((uint64_t)batch * len_b, sizeof(uint64_t), &bb) ||
        mul_u64_ovf((uint64_t)batch * lg, sizeof(uint64_t), &bg) ||
        ba > BM_POLY_MAX_BYTES || bb > BM_POLY_MAX_BYTES ||
        bg > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)g_out.buf;
        id<MTLBuffer> ub = (__bridge id<MTLBuffer>)u_out.buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_out.buf;
        if (!check_range(ab, a.off, (size_t)ba) ||
            !check_range(b_b, b.off, (size_t)bb) ||
            !check_range(gb, g_out.off, (size_t)bg) ||
            (ub != nil && !check_range(ub, u_out.off, (size_t)bb)) ||
            (vb != nil && !check_range(vb, v_out.off, (size_t)ba))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(gb, g_out.off, (size_t)bg, ab, a.off, (size_t)ba) ||
            bufs_overlap(gb, g_out.off, (size_t)bg, b_b, b.off, (size_t)bb) ||
            (ub != nil &&
             (bufs_overlap(ub, u_out.off, (size_t)bb, ab, a.off, (size_t)ba) ||
              bufs_overlap(ub, u_out.off, (size_t)bb, b_b, b.off, (size_t)bb) ||
              bufs_overlap(ub, u_out.off, (size_t)bb, gb, g_out.off, (size_t)bg))) ||
            (vb != nil &&
             (bufs_overlap(vb, v_out.off, (size_t)ba, ab, a.off, (size_t)ba) ||
              bufs_overlap(vb, v_out.off, (size_t)ba, b_b, b.off, (size_t)bb) ||
              bufs_overlap(vb, v_out.off, (size_t)ba, gb, g_out.off, (size_t)bg) ||
              (ub != nil &&
               bufs_overlap(vb, v_out.off, (size_t)ba, ub, u_out.off, (size_t)bb))))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ab) || is_private_buf(b_b) ||
                             is_private_buf(gb) || is_private_buf(ub) ||
                             is_private_buf(vb);
        if (any_priv &&
            (ctx->mode == BM_POLY_CPU || ctx->mode == BM_POLY_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t th = bm_poly_resolve_threads(params);
        // High-degree single pairs route to CPU Half-GCD in AUTO unless private
        const bm_poly_mode eff =
            (ctx->mode == BM_POLY_AUTO && !any_priv && batch < 8u && lg > 1024u)
                ? BM_POLY_CPU
                : resolve_mode(ctx, any_priv, (uint64_t)batch * lg, 1024ull);

        if (eff == BM_POLY_CPU) {
            const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
            const uint64_t *pb = (const uint64_t *)((const uint8_t *)b_b.contents + b.off);
            uint64_t *pg = (uint64_t *)((uint8_t *)gb.contents + g_out.off);
            uint64_t *pu = ub != nil ? (uint64_t *)((uint8_t *)ub.contents + u_out.off) : NULL;
            uint64_t *pv = vb != nil ? (uint64_t *)((uint8_t *)vb.contents + v_out.off) : NULL;
            bm_status st = bm_poly_cpu_gcd_range(pctx, pa, len_a, pb, len_b, pg,
                                                 pu, pv, 0u, batch, th);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = batch;
                info->steps = lg;
                info->extra = lg;
                info->bytes_in = ba + bb;
                info->bytes_out = bg + (ub ? bb : 0ull) + (vb ? ba : 0ull);
            }
            return st;
        }

        BmPolyCtxBufs *cbufs = get_poly_ctx_bufs(lazy_cache_get(ctx), ctx->dev, pctx);
        if (cbufs == nil) return BM_ERR_METAL;

        pthread_mutex_lock(&ctx->lock);
        uint32_t g_items = batch;
        const uint64_t key =
            shape_key(POP_GCD, len_a, len_b, (batch << 2) | ((ub != nil) << 1) | (vb != nil));
        const double total_work = (double)batch * (double)lg;
        int do_cal = 0;

        if (eff == BM_POLY_HETERO && batch >= 2u) {
            const double init_f = (lg <= 1024u) ? 0.75 : 0.50;
            const double frac =
                hetero_choose_frac(ctx, POP_GCD, key, total_work, init_f);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, POP_GCD, key);
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
                const uint64_t *pb = (const uint64_t *)((const uint8_t *)b_b.contents + b.off);
                uint64_t *pg = (uint64_t *)((uint8_t *)gb.contents + g_out.off);
                uint64_t *pu = ub != nil ? (uint64_t *)((uint8_t *)ub.contents + u_out.off) : NULL;
                uint64_t *pv = vb != nil ? (uint64_t *)((uint8_t *)vb.contents + v_out.off) : NULL;
                bm_status st = bm_poly_cpu_gcd_range(pctx, pa, len_a, pb, len_b,
                                                     pg, pu, pv, 0u, batch, th);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = batch;
                    info->steps = lg;
                    info->extra = lg;
                    info->bytes_in = ba + bb;
                    info->bytes_out = bg + (ub ? bb : 0ull) + (vb ? ba : 0ull);
                }
                return st;
            }
            size_t offs[3] = {g_out.off, 0u, 0u};
            uint64_t rows[3] = {(uint64_t)lg * sizeof(uint64_t), 0ull, 0ull};
            int n_outs = 1;
            if (ub != nil) {
                offs[n_outs] = u_out.off;
                rows[n_outs] = (uint64_t)len_b * sizeof(uint64_t);
                n_outs++;
            }
            if (vb != nil) {
                offs[n_outs] = v_out.off;
                rows[n_outs] = (uint64_t)len_a * sizeof(uint64_t);
                n_outs++;
            }
            const uint32_t split =
                align_hetero_split_multi(batch, frac, n_outs, offs, rows);
            if (split > 0u) {
                if (hetero_prefer_gpu_only(ctx, POP_GCD, key, total_work, batch,
                                           split)) {
                    hetero_tick_cpu_fallback(ctx, POP_GCD, key);
                } else {
                    g_items = split;
                    do_cal = want_hetero_cal_wait(ctx, POP_GCD, key);
                }
            }
        }

        poly_need nd;
        memset(&nd, 0, sizeof nd);
        add_gcd_need(&nd, len_a, len_b, ub != nil, vb != nil, g_items);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (cmd == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_poly_gcd_core(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, ab, a.off,
                          len_a, b_b, b.off, len_b, gb, g_out.off, ub,
                          u_out.off, vb, v_out.off, g_items);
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
            const uint64_t *pa = (const uint64_t *)((const uint8_t *)ab.contents + a.off);
            const uint64_t *pb = (const uint64_t *)((const uint8_t *)b_b.contents + b.off);
            uint64_t *pg = (uint64_t *)((uint8_t *)gb.contents + g_out.off);
            uint64_t *pu = ub != nil ? (uint64_t *)((uint8_t *)ub.contents + u_out.off) : NULL;
            uint64_t *pv = vb != nil ? (uint64_t *)((uint8_t *)vb.contents + v_out.off) : NULL;
            cst = bm_poly_cpu_gcd_range(pctx, pa, len_a, pb, len_b, pg, pu, pv,
                                        g_items, batch, th);
            const uint64_t t_c1 = bm_cpu_now_ns();
            if (do_cal || info != NULL) {
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                const uint64_t t_end = bm_cpu_now_ns();
                const CFTimeInterval gs = cmd.GPUStartTime;
                const CFTimeInterval ge = cmd.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                const uint64_t wall = t_end - t_sub;
                const uint64_t oh = (wall > (uint64_t)gpu_ns) ? (wall - (uint64_t)gpu_ns) : 0ull;
                hetero_record(ctx, POP_GCD, key, (double)g_items * lg,
                              (double)c_items * lg, (uint64_t)gpu_ns,
                              t_c1 - t_c0, oh, 1);
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cmd.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
                hetero_record(ctx, POP_GCD, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0);
            }
        } else {
            gst = commit_and_wait_locked(ctx, cmd, info != NULL ? &gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_status st = merge_status(gst, cst);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->steps = lg;
            info->extra = lg;
            info->gpu_ns = gpu_ns;
            info->bytes_in = ba + bb;
            info->bytes_out = bg + (ub ? bb : 0ull) + (vb ? ba : 0ull);
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// 6. Synchronous Parallel Aberth-Ehrlich Complex Polynomial Root-Finder
// ---------------------------------------------------------------------------

bm_status bm_gpu_poly_roots_f32(bm_gpu_poly *ctx, bm_poly_buf coeffs,
                                uint32_t deg, uint32_t batch,
                                bm_poly_buf roots_out,
                                const bm_poly_params *params,
                                bm_poly_info *info)
{
    if (ctx == NULL || coeffs.buf == NULL || roots_out.buf == NULL ||
        deg == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_poly_params_check(params, BM_POLY_FLAG_REAL_COEFFS, 1);
    if (pst != BM_OK) return pst;
    if (deg > BM_POLY_MAX_ROOTS_DEG || batch > BM_POLY_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    const uint32_t flags = params != NULL ? params->flags : 0u;
    const uint32_t max_iters = params != NULL ? params->max_iters : 0u;
    const float tol = params != NULL ? params->tol : 0.0f;
    const uint32_t stride_in = (flags & BM_POLY_FLAG_REAL_COEFFS) != 0u
                                   ? (deg + 1u)
                                   : (2u * (deg + 1u));
    const uint32_t stride_out = 2u * deg;
    uint64_t bi = 0ull, bo = 0ull;
    if (mul_u64_ovf((uint64_t)batch * stride_in, sizeof(float), &bi) ||
        mul_u64_ovf((uint64_t)batch * stride_out, sizeof(float), &bo) ||
        bi > BM_POLY_MAX_BYTES || bo > BM_POLY_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> c_b = (__bridge id<MTLBuffer>)coeffs.buf;
        id<MTLBuffer> r_b = (__bridge id<MTLBuffer>)roots_out.buf;
        if (!check_range(c_b, coeffs.off, (size_t)bi) ||
            !check_range(r_b, roots_out.off, (size_t)bo) ||
            bufs_overlap(r_b, roots_out.off, (size_t)bo, c_b, coeffs.off,
                         (size_t)bi)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(c_b) || is_private_buf(r_b);
        if (any_priv &&
            (ctx->mode == BM_POLY_CPU || ctx->mode == BM_POLY_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint32_t th = bm_poly_resolve_threads(params);
        const bm_poly_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * deg, 512ull);

        if (eff == BM_POLY_CPU) {
            const float *pc = (const float *)((const uint8_t *)c_b.contents + coeffs.off);
            float *pr = (float *)((uint8_t *)r_b.contents + roots_out.off);
            uint32_t steps = 0u;
            double max_err = 0.0;
            bm_status st = bm_poly_cpu_roots_range(pc, deg, pr, 0u, batch,
                                                   flags, max_iters, tol, th,
                                                   &steps, &max_err);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = batch;
                info->steps = steps;
                info->extra = deg;
                info->max_err = max_err;
                info->bytes_in = bi;
                info->bytes_out = bo;
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        uint32_t g_items = batch;
        const uint64_t key = shape_key(POP_ROOTS, deg, batch, flags);
        const double total_work = (double)batch * (double)deg * (double)deg;
        int do_cal = 0;

        if (eff == BM_POLY_HETERO && batch >= 2u) {
            const double frac =
                hetero_choose_frac(ctx, POP_ROOTS, key, total_work, 0.75);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, POP_ROOTS, key);
                pthread_mutex_unlock(&ctx->lock);
                const float *pc = (const float *)((const uint8_t *)c_b.contents + coeffs.off);
                float *pr = (float *)((uint8_t *)r_b.contents + roots_out.off);
                uint32_t steps = 0u;
                double max_err = 0.0;
                bm_status st = bm_poly_cpu_roots_range(pc, deg, pr, 0u, batch,
                                                       flags, max_iters, tol,
                                                       th, &steps, &max_err);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->cpu_items = batch;
                    info->steps = steps;
                    info->extra = deg;
                    info->max_err = max_err;
                    info->bytes_in = bi;
                    info->bytes_out = bo;
                }
                return st;
            }
            const size_t offs[1] = {roots_out.off};
            const uint64_t rows[1] = {(uint64_t)stride_out * sizeof(float)};
            const uint32_t split =
                align_hetero_split_multi(batch, frac, 1, offs, rows);
            if (split > 0u) {
                if (hetero_prefer_gpu_only(ctx, POP_ROOTS, key, total_work,
                                           batch, split)) {
                    hetero_tick_cpu_fallback(ctx, POP_ROOTS, key);
                } else {
                    g_items = split;
                    do_cal = want_hetero_cal_wait(ctx, POP_ROOTS, key);
                }
            }
        }

        poly_need nd;
        memset(&nd, 0, sizeof nd);
        need_max(&nd.sh[SH_STAT], 64u);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &nd)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (cmd == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_zero_u32(enc, lazy_cache_get(ctx), ctx->sync_scratch->_sh[SH_STAT], 0u, 1u);
        enc_poly_roots_core(enc, lazy_cache_get(ctx), ctx->sync_scratch, c_b, coeffs.off,
                            deg, g_items, r_b, roots_out.off, flags, max_iters,
                            tol);
        [enc endEncoding];

        const uint32_t c_items = batch - g_items;
        double gpu_ns = 0.0;
        double cpu_err = 0.0;
        uint32_t cpu_steps = 0u;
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
            const float *pc = (const float *)((const uint8_t *)c_b.contents + coeffs.off);
            float *pr = (float *)((uint8_t *)r_b.contents + roots_out.off);
            cst = bm_poly_cpu_roots_range(pc, deg, pr, g_items, batch, flags,
                                          max_iters, tol, th, &cpu_steps,
                                          &cpu_err);
            const uint64_t t_c1 = bm_cpu_now_ns();
            if (do_cal || info != NULL) {
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                const uint64_t t_end = bm_cpu_now_ns();
                const CFTimeInterval gs = cmd.GPUStartTime;
                const CFTimeInterval ge = cmd.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                const uint64_t wall = t_end - t_sub;
                const uint64_t oh = (wall > (uint64_t)gpu_ns) ? (wall - (uint64_t)gpu_ns) : 0ull;
                hetero_record(ctx, POP_ROOTS, key,
                              (double)g_items * deg * deg,
                              (double)c_items * deg * deg, (uint64_t)gpu_ns,
                              t_c1 - t_c0, oh, 1);
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cmd.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
                hetero_record(ctx, POP_ROOTS, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0);
            }
        } else {
            gst = commit_and_wait_locked(ctx, cmd, info != NULL ? &gpu_ns : NULL);
        }
        if (gst == BM_OK) {
            const uint32_t fl =
                ((const uint32_t *)ctx->sync_scratch->_sh[SH_STAT].contents)[0];
            gst = decode_stat_word(fl);
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_status st = merge_status(gst, cst);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->steps = cpu_steps > 0u ? cpu_steps : (max_iters > 0u ? max_iters : BM_POLY_DEFAULT_ROOTS_ITERS);
            info->extra = deg;
            info->gpu_ns = gpu_ns;
            info->max_err = cpu_err;
            info->bytes_in = bi;
            info->bytes_out = bo;
        }
        return st;
    }
}
