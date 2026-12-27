// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/hom.h>
#include <baremetal/timing.h>

#define HOM_HIDDEN __attribute__((visibility("hidden")))

// Internal CPU helpers exported by src/cpu_hom.c
typedef struct hom_bconv_plan {
    uint32_t src_count;
    uint32_t dst_count;
    uint64_t src_q[BM_HOM_MAX_Q_LIMBS];
    uint64_t src_mu[BM_HOM_MAX_Q_LIMBS];
    uint32_t src_sm1[BM_HOM_MAX_Q_LIMBS];
    uint32_t src_shhi[BM_HOM_MAX_Q_LIMBS];
    uint64_t src_frac[BM_HOM_MAX_Q_LIMBS];
    uint32_t src_lz[BM_HOM_MAX_Q_LIMBS];
    uint64_t qhat_inv[BM_HOM_MAX_Q_LIMBS];
    uint64_t qhat_inv_sh[BM_HOM_MAX_Q_LIMBS];
    uint64_t dst_p[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t dst_mu[BM_HOM_MAX_TOTAL_LIMBS];
    uint32_t dst_sm1[BM_HOM_MAX_TOTAL_LIMBS];
    uint32_t dst_shhi[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t dst_r64[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t dst_r64_sh[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t q_prod_mod_dst[BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t m_mat[BM_HOM_MAX_Q_LIMBS * BM_HOM_MAX_TOTAL_LIMBS];
    uint64_t g_inv[BM_HOM_MAX_Q_LIMBS * BM_HOM_MAX_Q_LIMBS];
} hom_bconv_plan;

typedef struct hom_ps_plan {
    uint32_t degree;
    uint32_t n_leaves;
    double s0, s2, s3, s4, s8, s16;
    double leaf_c[8][4];
    double out_scale;
    uint32_t out_level;
} hom_ps_plan;

HOM_HIDDEN uint32_t bm_hom_resolve_threads(const bm_hom_params *params);
HOM_HIDDEN uint64_t bm_hom_ctx_id(const bm_hom_context *h);
HOM_HIDDEN uint32_t bm_hom_ctx_lg_n(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_primes(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_mu(const bm_hom_context *h);
HOM_HIDDEN const uint32_t *bm_hom_ctx_sm1(const bm_hom_context *h);
HOM_HIDDEN const uint32_t *bm_hom_ctx_shhi(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_r64(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_r64sh(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_frac63(const bm_hom_context *h);
HOM_HIDDEN const uint32_t *bm_hom_ctx_qlz(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_ninv(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_ninvsh(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_ninvpsi(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_ninvpsish(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_tw_fwd(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_tw_fwd_sh(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_tw_inv(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_tw_inv_sh(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_rescale_inv(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_rescale_inv_sh(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_p_inv_q(const bm_hom_context *h);
HOM_HIDDEN const uint64_t *bm_hom_ctx_p_inv_q_sh(const bm_hom_context *h);
HOM_HIDDEN const uint32_t *bm_hom_ctx_rot_q(const bm_hom_context *h);
HOM_HIDDEN const double *bm_hom_ctx_twist_re(const bm_hom_context *h);
HOM_HIDDEN const double *bm_hom_ctx_twist_im(const bm_hom_context *h);
HOM_HIDDEN const double *bm_hom_ctx_fft_re(const bm_hom_context *h);
HOM_HIDDEN const double *bm_hom_ctx_fft_im(const bm_hom_context *h);

HOM_HIDDEN void bm_hom_init_bconv_indexed(const bm_hom_context *hom,
                                          const uint32_t *src_idx,
                                          uint32_t src_count,
                                          const uint32_t *dst_idx,
                                          uint32_t dst_count,
                                          hom_bconv_plan *P);
HOM_HIDDEN void bm_hom_encode_f64_rns(double val, const uint64_t *primes,
                                      uint32_t count, uint64_t *rns_out);
HOM_HIDDEN void bm_hom_build_ps_plan(const bm_hom_context *hom, uint32_t level,
                                     double in_scale, const double *coeffs,
                                     uint32_t degree, hom_ps_plan *P);
HOM_HIDDEN int bm_hom_ps_plan_valid(const bm_hom_context *hom, uint32_t level,
                                    const hom_ps_plan *P);
HOM_HIDDEN uint32_t bm_hom_resolve_bsgs_n1(uint32_t diag_count,
                                           uint32_t baby_steps);

HOM_HIDDEN bm_status bm_hom_cpu_ntt_flat_range(
    const bm_hom_context *hom, const uint64_t *in, uint64_t *out,
    uint32_t limb_start, uint32_t limb_count, uint32_t flat0, uint32_t flat1,
    int inverse, uint32_t threads);
HOM_HIDDEN bm_status bm_hom_cpu_bconv_range(
    const bm_hom_context *hom, const uint64_t *in, uint64_t *out,
    uint32_t src_start, uint32_t src_count, uint32_t dst_start,
    uint32_t dst_count, uint32_t b0, uint32_t b1, uint32_t flags,
    uint32_t threads);
HOM_HIDDEN bm_status bm_hom_cpu_rescale_range(const bm_hom_context *hom,
                                              const uint64_t *in, uint64_t *out,
                                              uint32_t level, uint32_t b0,
                                              uint32_t b1, int centered,
                                              uint32_t threads);
HOM_HIDDEN bm_status bm_hom_cpu_ks_digits(const bm_hom_context *hom,
                                          const uint64_t *c_ntt,
                                          const uint64_t *evk, uint32_t level,
                                          uint32_t d0, uint32_t d1,
                                          uint32_t galois_elt, uint64_t *acc0,
                                          uint64_t *acc1, uint32_t threads);
HOM_HIDDEN bm_status bm_hom_cpu_mul_relin_range(
    const bm_hom_context *hom, const uint64_t *ct_a, const uint64_t *ct_b,
    const uint64_t *evk_relin, uint64_t *ct_out, uint32_t level, uint32_t b0,
    uint32_t b1, uint32_t flags, uint32_t threads);
HOM_HIDDEN bm_status bm_hom_cpu_rotate_range(
    const bm_hom_context *hom, const uint64_t *ct_in, const uint64_t *evk_rot,
    uint64_t *ct_out, uint32_t level, uint32_t galois_elt, uint32_t b0,
    uint32_t b1, uint32_t threads);
HOM_HIDDEN bm_status bm_hom_cpu_ckks_encode_range(
    const bm_hom_context *hom, const double *slots_re_im, uint64_t *pt_out,
    uint32_t level, double scale, uint32_t b0, uint32_t b1, int ntt_out,
    uint32_t threads);
HOM_HIDDEN bm_status bm_hom_cpu_ckks_decode_range(
    const bm_hom_context *hom, const uint64_t *pt_in, double *slots_out,
    uint32_t level, double scale, uint32_t b0, uint32_t b1, int ntt_in,
    uint32_t threads);
HOM_HIDDEN bm_status bm_hom_cpu_eval_poly_range(
    const bm_hom_context *hom, const uint64_t *ct_in, const uint64_t *evk_relin,
    const double *cheb_coeffs, uint32_t degree, uint64_t *ct_out,
    uint32_t level, double in_scale, uint32_t b0, uint32_t b1, uint32_t threads);
HOM_HIDDEN bm_status bm_hom_cpu_bsgs_baby_range(
    const bm_hom_context *hom, const uint64_t *ct_c0,
    const uint64_t *hoisted_w, const uint64_t *evk_baby, uint64_t *baby_cts,
    uint32_t level, uint32_t r0, uint32_t r1, uint32_t threads);
HOM_HIDDEN bm_status bm_hom_cpu_bsgs_giant_range(
    const bm_hom_context *hom, const uint64_t *baby_cts,
    const uint64_t *pt_diags, const uint64_t *evk_giant, uint64_t *giant_cts,
    uint32_t level, uint32_t diag_count, uint32_t n1, uint32_t j0, uint32_t j1,
    uint32_t threads);
HOM_HIDDEN bm_status bm_hom_cpu_bsgs_range(
    const bm_hom_context *hom, const uint64_t *ct_in, const uint64_t *pt_diags,
    const uint64_t *evk_baby, const uint64_t *evk_giant, uint64_t *ct_out,
    uint32_t level, uint32_t diag_count, uint32_t n1, uint32_t b0, uint32_t b1,
    uint32_t flags, uint32_t threads);

#define HOM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define HOM_POOL_KEEP 8u
#define HOM_SUM_BYTES ((size_t)BM_HOM_SUMMARY_WORDS * sizeof(uint32_t))

#define HOM_HETERO_CAL_CALLS 8u
#define HOM_HETERO_WINDOW 64u
#define HOM_HETERO_MIN_FRAC 0.05
#define HOM_HETERO_MAX_FRAC 0.97
#define HOM_HETERO_HYSTERESIS 0.02
#define HOM_HETERO_RATE_ALPHA 0.5
#define HOM_HETERO_SNAP_RATIO 1.25
#define HOM_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_hom_mode m)
{
    return m >= BM_HOM_AUTO && m <= BM_HOM_HETERO;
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

// Host/device shared binary layouts (verified by _Static_assert below)
typedef struct HomPrimeMeta {
    uint64_t q;
    uint64_t mu;
    uint64_t r64;
    uint64_t r64_sh;
    uint64_t frac63;
    uint64_t n_inv;
    uint64_t n_inv_sh;
    uint64_t n_inv_psi;
    uint64_t n_inv_psi_sh;
    uint64_t p_inv_q;
    uint64_t p_inv_q_sh;
    uint32_t s_m1;
    uint32_t sh_hi;
    uint32_t q_lz;
    uint32_t pad0;
} HomPrimeMeta;

_Static_assert(sizeof(HomPrimeMeta) == 104u, "HomPrimeMeta layout mismatch");

typedef struct HomF3 {
    float a;
    float b;
    float c;
    float pad;
} HomF3;

_Static_assert(sizeof(HomF3) == 16u, "HomF3 layout mismatch");

static inline HomF3 f64_to_hom_f3(double x)
{
    float a = (float)x;
    double r1 = x - (double)a;
    float b = (float)r1;
    float c = (float)(r1 - (double)b);
    return (HomF3){a, b, c, 0.0f};
}

// Device-side FastBConv plan struct (matches MSL HomBConvPlan verbatim)
typedef struct HomBConvDevPlan {
    uint32_t src_count;
    uint32_t dst_count;
    uint32_t src_sm1[32];
    uint32_t src_lz[32];
    uint32_t dst_sm1[64];
    uint32_t dst_shhi[64];
    uint32_t dst_slot[64];
    uint64_t src_q[32];
    uint64_t src_mu[32];
    uint64_t src_frac[32];
    uint64_t qhat_inv[32];
    uint64_t qhat_inv_sh[32];
    uint64_t dst_p[64];
    uint64_t dst_mu[64];
    uint64_t dst_r64[64];
    uint64_t dst_r64_sh[64];
    uint64_t q_prod_mod_dst[64];
    uint64_t m_mat[32 * 64];
    uint64_t g_inv[32 * 32];
    uint64_t pad_align[31];
} HomBConvDevPlan;
_Static_assert((sizeof(HomBConvDevPlan) % 256u) == 0u,
               "HomBConvDevPlan must be 256-byte aligned");

// ---------------------------------------------------------------------------
// Metal Shader Source — Part 1: 64-Bit Modular Math & Negacyclic RNS-NTT
// ---------------------------------------------------------------------------

static const char kHomMslPart1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct HomPrimeMeta {\n"
    "    ulong q; ulong mu; ulong r64; ulong r64_sh; ulong frac63;\n"
    "    ulong n_inv; ulong n_inv_sh; ulong n_inv_psi; ulong n_inv_psi_sh;\n"
    "    ulong p_inv_q; ulong p_inv_q_sh;\n"
    "    uint s_m1; uint sh_hi; uint q_lz; uint pad0;\n"
    "};\n"
    "\n"
    "inline ulong load_u64(device const uint *buf, ulong idx, uint off_w) {\n"
    "    if ((off_w & 1u) == 0u) {\n"
    "        return ((device const ulong *)(buf + off_w))[idx];\n"
    "    }\n"
    "    ulong p = (ulong)off_w + (idx << 1);\n"
    "    return (ulong)buf[p] | ((ulong)buf[p + 1ul] << 32);\n"
    "}\n"
    "inline void store_u64(device uint *buf, ulong idx, uint off_w, ulong v) {\n"
    "    if ((off_w & 1u) == 0u) {\n"
    "        ((device ulong *)(buf + off_w))[idx] = v;\n"
    "        return;\n"
    "    }\n"
    "    ulong p = (ulong)off_w + (idx << 1);\n"
    "    buf[p] = (uint)v;\n"
    "    buf[p + 1ul] = (uint)(v >> 32);\n"
    "}\n"
    "\n"
    "inline ulong add_mod(ulong a, ulong b, ulong q) {\n"
    "    ulong s = a + b;\n"
    "    return s >= q ? (s - q) : s;\n"
    "}\n"
    "inline ulong sub_mod(ulong a, ulong b, ulong q) {\n"
    "    return a >= b ? (a - b) : (a + q - b);\n"
    "}\n"
    "inline ulong mul_shoup_lazy(ulong x, ulong w, ulong ws, ulong q) {\n"
    "    ulong t = mulhi(x, ws);\n"
    "    return x * w - t * q;\n"
    "}\n"
    "inline ulong mul_shoup(ulong x, ulong w, ulong ws, ulong q) {\n"
    "    ulong r = mul_shoup_lazy(x, w, ws, q);\n"
    "    return r >= q ? (r - q) : r;\n"
    "}\n"
    "inline ulong mod_u64_barrett(ulong x, ulong q, ulong mu, uint s_m1) {\n"
    "    ulong quo = mulhi(x, mu) >> s_m1;\n"
    "    ulong r = x - quo * q;\n"
    "    return r >= q ? (r - q) : r;\n"
    "}\n"
    "inline ulong mul_mod_barrett(ulong a, ulong b, ulong q, ulong mu,\n"
    "                             uint s_m1, uint sh_hi) {\n"
    "    ulong pl = a * b;\n"
    "    ulong ph = mulhi(a, b);\n"
    "    ulong t = (ph << sh_hi) | (pl >> s_m1);\n"
    "    ulong quo = mulhi(t, mu);\n"
    "    ulong r = pl - quo * q;\n"
    "    if (r >= q) r -= q;\n"
    "    if (r >= q) r -= q;\n"
    "    return r;\n"
    "}\n"
    "inline ulong mod_u128_barrett(ulong hi, ulong lo, ulong p, ulong mu,\n"
    "                              uint s_m1, ulong r64, ulong r64_sh) {\n"
    "    ulong lo_r = mod_u64_barrett(lo, p, mu, s_m1);\n"
    "    ulong hi_r = mod_u64_barrett(hi, p, mu, s_m1);\n"
    "    ulong hi_s = mul_shoup(hi_r, r64, r64_sh, p);\n"
    "    return add_mod(lo_r, hi_s, p);\n"
    "}\n"
    "inline uint bitrev_u32(uint x, uint bits) {\n"
    "    return reverse_bits(x) >> (32u - bits);\n"
    "}\n"
    "inline uint ntt_galois_src(uint k, uint g, uint lg_n, uint mask2n) {\n"
    "    uint u = bitrev_u32(k, lg_n);\n"
    "    uint v = (uint)((((ulong)(2u * u + 1u) * (ulong)g) & (ulong)mask2n) >> 1);\n"
    "    return bitrev_u32(v, lg_n);\n"
    "}\n"
    "inline uint swz(uint i) { return i ^ ((i >> 5) & 31u); }\n"
    "\n"
    "struct NttP {\n"
    "    uint N; uint lg_n; uint M1; uint M2; uint k1; uint k2;\n"
    "    uint total_polys; uint limb_count; uint limb_start;\n"
    "    uint in_off_w; uint out_off_w; uint flags;\n"
    "    uint use_map; uint tg_sz; uint pad1; uint pad2;\n"
    "    uint map[64];\n"
    "};\n"
    "\n"
    "// Single-pass TG-SRAM Forward CT Negacyclic NTT (N <= 4096, dynamic TG SRAM)\n"
    "kernel void hom_ntt_fwd_1pass(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    device const ulong *tw_all [[buffer(2)]],\n"
    "    device const ulong *tws_all [[buffer(3)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (tgid >= P.total_polys) return;\n"
    "    const uint l = tgid % P.limb_count;\n"
    "    const uint pi = P.use_map != 0u ? P.map[l] : (P.limb_start + l);\n"
    "    const HomPrimeMeta M = meta[pi];\n"
    "    const ulong q = M.q;\n"
    "    const ulong q2 = q << 1;\n"
    "    const uint N = P.N;\n"
    "    const uint tg = P.tg_sz;\n"
    "    device const ulong *tw = tw_all + (ulong)pi * N;\n"
    "    device const ulong *tws = tws_all + (ulong)pi * N;\n"
    "    const ulong base = (ulong)tgid * N;\n"
    "    for (uint i = tid; i < N; i += tg) {\n"
    "        ulong v = load_u64(in_b, base + i, P.in_off_w);\n"
    "        if (v >= q) v = mod_u64_barrett(v, q, M.mu, M.s_m1);\n"
    "        sm[swz(i)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 0u; s < P.lg_n; s++) {\n"
    "        uint m = 1u << s;\n"
    "        uint t = N >> (s + 1u);\n"
    "        uint mask = t - 1u;\n"
    "        for (uint b = tid; b < (N >> 1); b += tg) {\n"
    "            uint blk = b >> (P.lg_n - 1u - s);\n"
    "            uint j = b & mask;\n"
    "            uint i0 = (blk << (P.lg_n - s)) + j;\n"
    "            uint i1 = i0 + t;\n"
    "            ulong u = sm[swz(i0)];\n"
    "            if (u >= q2) u -= q2;\n"
    "            ulong v = mul_shoup_lazy(sm[swz(i1)], tw[m + blk], tws[m + blk], q);\n"
    "            sm[swz(i0)] = u + v;\n"
    "            sm[swz(i1)] = u + q2 - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint i = tid; i < N; i += tg) {\n"
    "        ulong r = sm[swz(i)];\n"
    "        if (r >= q2) r -= q2;\n"
    "        if (r >= q) r -= q;\n"
    "        store_u64(out_b, base + i, P.out_off_w, r);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Single-pass TG-SRAM Inverse GS Negacyclic NTT (N <= 4096, dynamic TG SRAM)\n"
    "kernel void hom_ntt_inv_1pass(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    device const ulong *tw_all [[buffer(2)]],\n"
    "    device const ulong *tws_all [[buffer(3)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (tgid >= P.total_polys) return;\n"
    "    const uint l = tgid % P.limb_count;\n"
    "    const uint pi = P.use_map != 0u ? P.map[l] : (P.limb_start + l);\n"
    "    const HomPrimeMeta M = meta[pi];\n"
    "    const ulong q = M.q;\n"
    "    const ulong q2 = q << 1;\n"
    "    const uint N = P.N;\n"
    "    const uint tg = P.tg_sz;\n"
    "    device const ulong *tw = tw_all + (ulong)pi * N;\n"
    "    device const ulong *tws = tws_all + (ulong)pi * N;\n"
    "    const ulong base = (ulong)tgid * N;\n"
    "    for (uint i = tid; i < N; i += tg) {\n"
    "        ulong v = load_u64(in_b, base + i, P.in_off_w);\n"
    "        if (v >= q) v = mod_u64_barrett(v, q, M.mu, M.s_m1);\n"
    "        sm[swz(i)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (int s = (int)P.lg_n - 1; s >= 1; s--) {\n"
    "        uint su = (uint)s;\n"
    "        uint m = 1u << su;\n"
    "        uint t = N >> (su + 1u);\n"
    "        uint mask = t - 1u;\n"
    "        for (uint b = tid; b < (N >> 1); b += tg) {\n"
    "            uint blk = b >> (P.lg_n - 1u - su);\n"
    "            uint j = b & mask;\n"
    "            uint i0 = (blk << (P.lg_n - su)) + j;\n"
    "            uint i1 = i0 + t;\n"
    "            ulong u = sm[swz(i0)];\n"
    "            ulong v = sm[swz(i1)];\n"
    "            ulong sum = u + v;\n"
    "            if (sum >= q2) sum -= q2;\n"
    "            sm[swz(i0)] = sum;\n"
    "            sm[swz(i1)] = mul_shoup_lazy(u + q2 - v, tw[m + blk], tws[m + blk], q);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    const uint h_len = N >> 1;\n"
    "    const ulong half_q = (P.flags & 1u) != 0u ? ((q - 1ul) >> 1) : 0ul;\n"
    "    for (uint j = tid; j < h_len; j += tg) {\n"
    "        ulong u = sm[swz(j)];\n"
    "        ulong v = sm[swz(j + h_len)];\n"
    "        ulong r0 = mul_shoup(u + v, M.n_inv, M.n_inv_sh, q);\n"
    "        ulong r1 = mul_shoup(u + q2 - v, M.n_inv_psi, M.n_inv_psi_sh, q);\n"
    "        if ((P.flags & 1u) != 0u) {\n"
    "            r0 = add_mod(r0, half_q, q);\n"
    "            r1 = add_mod(r1, half_q, q);\n"
    "        }\n"
    "        store_u64(out_b, base + j, P.out_off_w, r0);\n"
    "        store_u64(out_b, base + j + h_len, P.out_off_w, r1);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2-Pass Coalesced Forward CT Pass 1 (Top k1 stages, M1 <= 256, dynamic TG)\n"
    "kernel void hom_ntt_fwd_p1(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *mid_b [[buffer(1)]],\n"
    "    device const ulong *tw_all [[buffer(2)]],\n"
    "    device const ulong *tws_all [[buffer(3)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint poly = tgid.y;\n"
    "    if (poly >= P.total_polys) return;\n"
    "    const uint M1 = P.M1;\n"
    "    const uint M2 = P.M2;\n"
    "    const uint tc_sz = (M1 <= 128u) ? 16u : 8u;\n"
    "    const uint c0 = tgid.x * tc_sz;\n"
    "    const uint l = poly % P.limb_count;\n"
    "    const uint pi = P.use_map != 0u ? P.map[l] : (P.limb_start + l);\n"
    "    const HomPrimeMeta M = meta[pi];\n"
    "    const ulong q = M.q;\n"
    "    const ulong q2 = q << 1;\n"
    "    device const ulong *tw = tw_all + (ulong)pi * P.N;\n"
    "    device const ulong *tws = tws_all + (ulong)pi * P.N;\n"
    "    const uint tc_mask = tc_sz - 1u;\n"
    "    const uint tc_sh = (M1 <= 128u) ? 4u : 3u;\n"
    "    const uint tc = tid & tc_mask;\n"
    "    const uint rt = tid >> tc_sh;\n"
    "    const uint r_step = 256u >> tc_sh;\n"
    "    const ulong base = (ulong)poly * P.N + (ulong)c0;\n"
    "    for (uint r = rt; r < M1; r += r_step) {\n"
    "        ulong v = load_u64(in_b, base + (ulong)r * M2 + tc, P.in_off_w);\n"
    "        if (v >= q) v = mod_u64_barrett(v, q, M.mu, M.s_m1);\n"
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
    "            if (u >= q2) u -= q2;\n"
    "            ulong v = mul_shoup_lazy(sm[idx1], tw[m + blk], tws[m + blk], q);\n"
    "            sm[idx0] = u + v;\n"
    "            sm[idx1] = u + q2 - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint r = rt; r < M1; r += r_step) {\n"
    "        ulong v = sm[(r << tc_sh) | (tc ^ (r & tc_mask))];\n"
    "        store_u64(mid_b, base + (ulong)r * M2 + tc, P.out_off_w, v);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2-Pass Coalesced Forward CT Pass 2 (Bottom k2 stages, M2 <= 256)\n"
    "kernel void hom_ntt_fwd_p2(\n"
    "    device const uint *mid_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    device const ulong *tw_all [[buffer(2)]],\n"
    "    device const ulong *tws_all [[buffer(3)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint poly = tgid.y;\n"
    "    if (poly >= P.total_polys) return;\n"
    "    const uint M1 = P.M1;\n"
    "    const uint M2 = P.M2;\n"
    "    const uint pack = 1024u / M2;\n"
    "    const uint blk0 = tgid.x * pack;\n"
    "    const uint l = poly % P.limb_count;\n"
    "    const uint pi = P.use_map != 0u ? P.map[l] : (P.limb_start + l);\n"
    "    const HomPrimeMeta M = meta[pi];\n"
    "    const ulong q = M.q;\n"
    "    const ulong q2 = q << 1;\n"
    "    device const ulong *tw = tw_all + (ulong)pi * P.N;\n"
    "    device const ulong *tws = tws_all + (ulong)pi * P.N;\n"
    "    threadgroup ulong sm[1024];\n"
    "    const ulong base = (ulong)poly * P.N + (ulong)blk0 * M2;\n"
    "    for (uint i = tid; i < 1024u; i += 256u) {\n"
    "        sm[swz(i)] = load_u64(mid_b, base + i, P.in_off_w);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint half_m2 = M2 >> 1;\n"
    "    const uint hm2_sh = P.k2 - 1u;\n"
    "    const uint hm2_mask = half_m2 - 1u;\n"
    "    for (uint s = 0u; s < P.k2; s++) {\n"
    "        uint m_loc = 1u << s;\n"
    "        uint t = M2 >> (s + 1u);\n"
    "        uint tmask = t - 1u;\n"
    "        for (uint b = tid; b < 512u; b += 256u) {\n"
    "            uint loc_c = b >> hm2_sh;\n"
    "            uint loc_b = b & hm2_mask;\n"
    "            uint blk_g = blk0 + loc_c;\n"
    "            uint sub = loc_b >> (P.k2 - 1u - s);\n"
    "            uint j = loc_b & tmask;\n"
    "            uint i0 = (loc_c << P.k2) + (sub << (P.k2 - s)) + j;\n"
    "            uint i1 = i0 + t;\n"
    "            uint twi = (M1 + blk_g) * m_loc + sub;\n"
    "            ulong u = sm[swz(i0)];\n"
    "            if (u >= q2) u -= q2;\n"
    "            ulong v = mul_shoup_lazy(sm[swz(i1)], tw[twi], tws[twi], q);\n"
    "            sm[swz(i0)] = u + v;\n"
    "            sm[swz(i1)] = u + q2 - v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint i = tid; i < 1024u; i += 256u) {\n"
    "        ulong r = sm[swz(i)];\n"
    "        if (r >= q2) r -= q2;\n"
    "        if (r >= q) r -= q;\n"
    "        store_u64(out_b, base + i, P.out_off_w, r);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2-Pass Coalesced Inverse GS Pass 1 (Bottom k2 stages in reverse)\n"
    "kernel void hom_ntt_inv_p1(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *mid_b [[buffer(1)]],\n"
    "    device const ulong *tw_all [[buffer(2)]],\n"
    "    device const ulong *tws_all [[buffer(3)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint poly = tgid.y;\n"
    "    if (poly >= P.total_polys) return;\n"
    "    const uint M1 = P.M1;\n"
    "    const uint M2 = P.M2;\n"
    "    const uint pack = 1024u / M2;\n"
    "    const uint blk0 = tgid.x * pack;\n"
    "    const uint l = poly % P.limb_count;\n"
    "    const uint pi = P.use_map != 0u ? P.map[l] : (P.limb_start + l);\n"
    "    const HomPrimeMeta M = meta[pi];\n"
    "    const ulong q = M.q;\n"
    "    const ulong q2 = q << 1;\n"
    "    device const ulong *tw = tw_all + (ulong)pi * P.N;\n"
    "    device const ulong *tws = tws_all + (ulong)pi * P.N;\n"
    "    threadgroup ulong sm[1024];\n"
    "    const ulong base = (ulong)poly * P.N + (ulong)blk0 * M2;\n"
    "    for (uint i = tid; i < 1024u; i += 256u) {\n"
    "        ulong v = load_u64(in_b, base + i, P.in_off_w);\n"
    "        if (v >= q) v = mod_u64_barrett(v, q, M.mu, M.s_m1);\n"
    "        sm[swz(i)] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint half_m2 = M2 >> 1;\n"
    "    const uint hm2_sh = P.k2 - 1u;\n"
    "    const uint hm2_mask = half_m2 - 1u;\n"
    "    for (int s = (int)P.k2 - 1; s >= 0; s--) {\n"
    "        uint su = (uint)s;\n"
    "        uint m_loc = 1u << su;\n"
    "        uint t = M2 >> (su + 1u);\n"
    "        uint tmask = t - 1u;\n"
    "        for (uint b = tid; b < 512u; b += 256u) {\n"
    "            uint loc_c = b >> hm2_sh;\n"
    "            uint loc_b = b & hm2_mask;\n"
    "            uint blk_g = blk0 + loc_c;\n"
    "            uint sub = loc_b >> (P.k2 - 1u - su);\n"
    "            uint j = loc_b & tmask;\n"
    "            uint i0 = (loc_c << P.k2) + (sub << (P.k2 - su)) + j;\n"
    "            uint i1 = i0 + t;\n"
    "            uint twi = (M1 + blk_g) * m_loc + sub;\n"
    "            ulong u = sm[swz(i0)];\n"
    "            ulong v = sm[swz(i1)];\n"
    "            ulong sum = u + v;\n"
    "            if (sum >= q2) sum -= q2;\n"
    "            sm[swz(i0)] = sum;\n"
    "            sm[swz(i1)] = mul_shoup_lazy(u + q2 - v, tw[twi], tws[twi], q);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint i = tid; i < 1024u; i += 256u) {\n"
    "        store_u64(mid_b, base + i, P.out_off_w, sm[swz(i)]);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2-Pass Coalesced Inverse GS Pass 2 (Top k1 stages + fused N^-1, dynamic TG)\n"
    "kernel void hom_ntt_inv_p2(\n"
    "    device const uint *mid_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    device const ulong *tw_all [[buffer(2)]],\n"
    "    device const ulong *tws_all [[buffer(3)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(4)]],\n"
    "    constant NttP &P [[buffer(5)]],\n"
    "    threadgroup ulong *sm [[threadgroup(0)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint poly = tgid.y;\n"
    "    if (poly >= P.total_polys) return;\n"
    "    const uint M1 = P.M1;\n"
    "    const uint M2 = P.M2;\n"
    "    const uint tc_sz = (M1 <= 128u) ? 16u : 8u;\n"
    "    const uint c0 = tgid.x * tc_sz;\n"
    "    const uint l = poly % P.limb_count;\n"
    "    const uint pi = P.use_map != 0u ? P.map[l] : (P.limb_start + l);\n"
    "    const HomPrimeMeta M = meta[pi];\n"
    "    const ulong q = M.q;\n"
    "    const ulong q2 = q << 1;\n"
    "    device const ulong *tw = tw_all + (ulong)pi * P.N;\n"
    "    device const ulong *tws = tws_all + (ulong)pi * P.N;\n"
    "    const uint tc_mask = tc_sz - 1u;\n"
    "    const uint tc_sh = (M1 <= 128u) ? 4u : 3u;\n"
    "    const uint tc = tid & tc_mask;\n"
    "    const uint rt = tid >> tc_sh;\n"
    "    const uint r_step = 256u >> tc_sh;\n"
    "    const ulong base = (ulong)poly * P.N + (ulong)c0;\n"
    "    for (uint r = rt; r < M1; r += r_step) {\n"
    "        ulong v = load_u64(mid_b, base + (ulong)r * M2 + tc, P.in_off_w);\n"
    "        sm[(r << tc_sh) | (tc ^ (r & tc_mask))] = v;\n"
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
    "            if (sum >= q2) sum -= q2;\n"
    "            sm[idx0] = sum;\n"
    "            sm[idx1] = mul_shoup_lazy(u + q2 - v, tw[m + blk], tws[m + blk], q);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    const ulong half_q = (P.flags & 1u) != 0u ? ((q - 1ul) >> 1) : 0ul;\n"
    "    for (uint j = rt; j < half_m1; j += r_step) {\n"
    "        uint r0 = j;\n"
    "        uint r1 = j + half_m1;\n"
    "        ulong u = sm[(r0 << tc_sh) | (tc ^ (r0 & tc_mask))];\n"
    "        ulong v = sm[(r1 << tc_sh) | (tc ^ (r1 & tc_mask))];\n"
    "        ulong o0 = mul_shoup(u + v, M.n_inv, M.n_inv_sh, q);\n"
    "        ulong o1 = mul_shoup(u + q2 - v, M.n_inv_psi, M.n_inv_psi_sh, q);\n"
    "        if ((P.flags & 1u) != 0u) {\n"
    "            o0 = add_mod(o0, half_q, q);\n"
    "            o1 = add_mod(o1, half_q, q);\n"
    "        }\n"
    "        store_u64(out_b, base + (ulong)r0 * M2 + tc, P.out_off_w, o0);\n"
    "        store_u64(out_b, base + (ulong)r1 * M2 + tc, P.out_off_w, o1);\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Shader Source — Part 2: FastBConv, Rescale, Key-Switch, EvalPoly & BSGS
// ---------------------------------------------------------------------------

static const char kHomMslPart2[] =
    "\n"
    "struct HomBConvPlan {\n"
    "    uint src_count; uint dst_count;\n"
    "    uint src_sm1[32]; uint src_lz[32];\n"
    "    uint dst_sm1[64]; uint dst_shhi[64]; uint dst_slot[64];\n"
    "    ulong src_q[32]; ulong src_mu[32]; ulong src_frac[32];\n"
    "    ulong qhat_inv[32]; ulong qhat_inv_sh[32];\n"
    "    ulong dst_p[64]; ulong dst_mu[64];\n"
    "    ulong dst_r64[64]; ulong dst_r64_sh[64];\n"
    "    ulong q_prod_mod_dst[64];\n"
    "    ulong m_mat[32 * 64];\n"
    "    ulong g_inv[32 * 32];\n"
    "    ulong pad_align[31];\n"
    "};\n"
    "struct BConvP {\n"
    "    uint N; uint batch; uint mode; uint in_off_w;\n"
    "    uint out_off_w; uint in_stride_limbs; uint out_stride_limbs;\n"
    "    uint src_limb_off; uint use_dst_slot; uint tg_sz; uint pad1; uint pad2;\n"
    "};\n"
    "\n"
    "// Exact 128-bit FastBConv (constant-cache plan + dynamic TG SRAM, zero stack spill)\n"
    "kernel void hom_bconv_u64_k(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    constant HomBConvPlan &PL [[buffer(2)]],\n"
    "    constant BConvP &P [[buffer(3)]],\n"
    "    threadgroup ulong *y_sm [[threadgroup(0)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint tg = P.tg_sz;\n"
    "    const uint i = tgid.x * tg + tid;\n"
    "    const uint b = tgid.y;\n"
    "    if (i >= P.N || b >= P.batch) return;\n"
    "    const uint L = PL.src_count;\n"
    "    const uint K = PL.dst_count;\n"
    "    const ulong in_base = ((ulong)b * P.in_stride_limbs + P.src_limb_off) * P.N;\n"
    "    const ulong out_base = (ulong)b * P.out_stride_limbs * P.N;\n"
    "    ulong sum_lo = (P.mode == 2u) ? (1ul << 62) : 0ul;\n"
    "    ulong sum_hi = 0ul;\n"
    "    bool all_zero = true;\n"
    "    for (uint j = 0u; j < L; j++) {\n"
    "        ulong qj = PL.src_q[j];\n"
    "        ulong av = load_u64(in_b, in_base + (ulong)j * P.N + i, P.in_off_w);\n"
    "        if (av >= qj) av = mod_u64_barrett(av, qj, PL.src_mu[j], PL.src_sm1[j]);\n"
    "        if (av != 0ul) all_zero = false;\n"
    "        ulong yj = mul_shoup(av, PL.qhat_inv[j], PL.qhat_inv_sh[j], qj);\n"
    "        y_sm[j * tg + tid] = yj;\n"
    "        if (P.mode != 0u) {\n"
    "            ulong tj = mulhi(yj << PL.src_lz[j], PL.src_frac[j]);\n"
    "            ulong nlo = sum_lo + tj;\n"
    "            sum_hi += (ulong)(nlo < sum_lo);\n"
    "            sum_lo = nlo;\n"
    "        }\n"
    "    }\n"
    "    const ulong mask63 = (1ul << 63) - 1ul;\n"
    "    const ulong guard = (1ul << 63) - (ulong)(2u * L + 2u);\n"
    "    if (P.mode != 0u && !all_zero && (sum_lo & mask63) >= guard) {\n"
    "        // Exact Garner mixed-radix fallback reusing y_sm (zero private stack!)\n"
    "        for (uint ii = 0u; ii < L; ii++) {\n"
    "            ulong qi = PL.src_q[ii];\n"
    "            ulong x = load_u64(in_b, in_base + (ulong)ii * P.N + i, P.in_off_w);\n"
    "            if (x >= qi) x = mod_u64_barrett(x, qi, PL.src_mu[ii], PL.src_sm1[ii]);\n"
    "            for (uint jj = 0u; jj < ii; jj++) {\n"
    "                ulong cj = y_sm[jj * tg + tid];\n"
    "                if (cj >= qi) cj = mod_u64_barrett(cj, qi, PL.src_mu[ii], PL.src_sm1[ii]);\n"
    "                ulong diff = sub_mod(x, cj, qi);\n"
    "                uint shhi_i = 64u - PL.src_sm1[ii];\n"
    "                x = mul_mod_barrett(diff, PL.g_inv[jj * L + ii], qi,\n"
    "                                    PL.src_mu[ii], PL.src_sm1[ii], shhi_i);\n"
    "            }\n"
    "            y_sm[ii * tg + tid] = x;\n"
    "        }\n"
    "        bool is_neg = false;\n"
    "        if (P.mode == 2u) {\n"
    "            for (uint ii = L; ii > 0u; ii--) {\n"
    "                ulong half_q = (PL.src_q[ii - 1u] - 1ul) >> 1;\n"
    "                ulong cv = y_sm[(ii - 1u) * tg + tid];\n"
    "                if (cv > half_q) { is_neg = true; break; }\n"
    "                if (cv < half_q) break;\n"
    "            }\n"
    "        }\n"
    "        for (uint k = 0u; k < K; k++) {\n"
    "            ulong pk = PL.dst_p[k];\n"
    "            ulong muk = PL.dst_mu[k];\n"
    "            uint sm1k = PL.dst_sm1[k];\n"
    "            uint shhik = PL.dst_shhi[k];\n"
    "            ulong acc = y_sm[(L - 1u) * tg + tid];\n"
    "            if (acc >= pk) acc = mod_u64_barrett(acc, pk, muk, sm1k);\n"
    "            for (uint ii = L - 1u; ii > 0u; ii--) {\n"
    "                ulong qprev = PL.src_q[ii - 1u];\n"
    "                if (qprev >= pk) qprev = mod_u64_barrett(qprev, pk, muk, sm1k);\n"
    "                acc = mul_mod_barrett(acc, qprev, pk, muk, sm1k, shhik);\n"
    "                ulong cv = y_sm[(ii - 1u) * tg + tid];\n"
    "                if (cv >= pk) cv = mod_u64_barrett(cv, pk, muk, sm1k);\n"
    "                acc = add_mod(acc, cv, pk);\n"
    "            }\n"
    "            if (is_neg) acc = sub_mod(acc, PL.q_prod_mod_dst[k], pk);\n"
    "            uint dslot = P.use_dst_slot != 0u ? PL.dst_slot[k] : k;\n"
    "            store_u64(out_b, out_base + (ulong)dslot * P.N + i, P.out_off_w, acc);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    const ulong v = (P.mode == 0u || all_zero) ? 0ul : ((sum_hi << 1) | (sum_lo >> 63));\n"
    "    for (uint k = 0u; k < K; k++) {\n"
    "        ulong pk = PL.dst_p[k];\n"
    "        ulong acc_lo = 0ul, acc_hi = 0ul;\n"
    "        for (uint j = 0u; j < L; j++) {\n"
    "            ulong yj = y_sm[j * tg + tid];\n"
    "            ulong mj = PL.m_mat[j * K + k];\n"
    "            ulong pl = yj * mj;\n"
    "            ulong ph = mulhi(yj, mj);\n"
    "            ulong nlo = acc_lo + pl;\n"
    "            acc_hi += ph + (ulong)(nlo < acc_lo);\n"
    "            acc_lo = nlo;\n"
    "        }\n"
    "        ulong res = mod_u128_barrett(acc_hi, acc_lo, pk, PL.dst_mu[k],\n"
    "                                     PL.dst_sm1[k], PL.dst_r64[k], PL.dst_r64_sh[k]);\n"
    "        if (v != 0ul) {\n"
    "            ulong vq = mul_mod_barrett(v, PL.q_prod_mod_dst[k], pk,\n"
    "                                       PL.dst_mu[k], PL.dst_sm1[k], PL.dst_shhi[k]);\n"
    "            res = sub_mod(res, vq, pk);\n"
    "        }\n"
    "        uint dslot = P.use_dst_slot != 0u ? PL.dst_slot[k] : k;\n"
    "        store_u64(out_b, out_base + (ulong)dslot * P.N + i, P.out_off_w, res);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Extract top limb (j = level - 1) from batch of level-limb polynomials\n"
    "struct ExtractTopP {\n"
    "    uint N; uint batch; uint level; uint in_off_w;\n"
    "};\n"
    "kernel void hom_extract_top_k(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *top_b [[buffer(1)]],\n"
    "    constant ExtractTopP &P [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.N || gid.y >= P.batch) return;\n"
    "    ulong src = ((ulong)gid.y * P.level + (P.level - 1u)) * P.N + gid.x;\n"
    "    ulong dst = (ulong)gid.y * P.N + gid.x;\n"
    "    store_u64(top_b, dst, 0u, load_u64(in_b, src, P.in_off_w));\n"
    "}\n"
    "\n"
    "// Rescale prep: expand top_coeff mod q_j (- half_top mod q_j if centered)\n"
    "struct RescaleP {\n"
    "    uint N; uint batch; uint level; uint centered;\n"
    "    uint in_off_w; uint out_off_w; uint q_count; uint pad;\n"
    "};\n"
    "kernel void hom_rescale_prep_k(\n"
    "    device const uint *top_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(2)]],\n"
    "    constant RescaleP &P [[buffer(3)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    const uint out_l = P.level - 1u;\n"
    "    if (gid.x >= P.N || gid.y >= out_l || gid.z >= P.batch) return;\n"
    "    const uint j = gid.y;\n"
    "    const HomPrimeMeta M = meta[j];\n"
    "    const ulong qj = M.q;\n"
    "    ulong v = load_u64(top_b, (ulong)gid.z * P.N + gid.x, 0u);\n"
    "    if (v >= qj) v = mod_u64_barrett(v, qj, M.mu, M.s_m1);\n"
    "    if (P.centered != 0u) {\n"
    "        ulong qtop = meta[P.level - 1u].q;\n"
    "        ulong h = (qtop - 1ul) >> 1;\n"
    "        if (h >= qj) h = mod_u64_barrett(h, qj, M.mu, M.s_m1);\n"
    "        v = sub_mod(v, h, qj);\n"
    "    }\n"
    "    ulong dst = ((ulong)gid.z * out_l + j) * P.N + gid.x;\n"
    "    store_u64(out_b, dst, P.out_off_w, v);\n"
    "}\n"
    "\n"
    "// Rescale finish: out = (in - out_ntt) * q_top^-1 mod q_j\n"
    "kernel void hom_rescale_finish_k(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(2)]],\n"
    "    device const ulong *res_inv [[buffer(3)]],\n"
    "    device const ulong *res_inv_sh [[buffer(4)]],\n"
    "    constant RescaleP &P [[buffer(5)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    const uint out_l = P.level - 1u;\n"
    "    if (gid.x >= P.N || gid.y >= out_l || gid.z >= P.batch) return;\n"
    "    const uint j = gid.y;\n"
    "    const HomPrimeMeta M = meta[j];\n"
    "    const ulong qj = M.q;\n"
    "    ulong aj = load_u64(in_b, ((ulong)gid.z * P.level + j) * P.N + gid.x, P.in_off_w);\n"
    "    if (aj >= qj) aj = mod_u64_barrett(aj, qj, M.mu, M.s_m1);\n"
    "    ulong dst_idx = ((ulong)gid.z * out_l + j) * P.N + gid.x;\n"
    "    ulong dj = load_u64(out_b, dst_idx, P.out_off_w);\n"
    "    ulong diff = sub_mod(aj, dj, qj);\n"
    "    uint ridx = (P.level - 1u) * P.q_count + j;\n"
    "    ulong res = mul_shoup(diff, res_inv[ridx], res_inv_sh[ridx], qj);\n"
    "    store_u64(out_b, dst_idx, P.out_off_w, res);\n"
    "}\n"
    "\n"
    "// Tensor product (t0 = a0*b0, t1 = a0*b1 + a1*b0, t2 = a1*b1)\n"
    "struct TensorP {\n"
    "    uint N; uint batch; uint level; uint a_off_w; uint b_off_w; uint pad;\n"
    "};\n"
    "kernel void hom_tensor_k(\n"
    "    device const uint *ct_a [[buffer(0)]],\n"
    "    device const uint *ct_b [[buffer(1)]],\n"
    "    device uint *t0_b [[buffer(2)]],\n"
    "    device uint *t1_b [[buffer(3)]],\n"
    "    device uint *t2_b [[buffer(4)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(5)]],\n"
    "    constant TensorP &P [[buffer(6)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.N || gid.y >= P.level || gid.z >= P.batch) return;\n"
    "    const uint j = gid.y;\n"
    "    const HomPrimeMeta M = meta[j];\n"
    "    const ulong q = M.q;\n"
    "    const ulong poly_w = (ulong)P.level * P.N;\n"
    "    const ulong ct_base = (ulong)gid.z * 2ul * poly_w;\n"
    "    const ulong o = (ulong)j * P.N + gid.x;\n"
    "    ulong a0 = load_u64(ct_a, ct_base + o, P.a_off_w);\n"
    "    ulong a1 = load_u64(ct_a, ct_base + poly_w + o, P.a_off_w);\n"
    "    ulong b0 = load_u64(ct_b, ct_base + o, P.b_off_w);\n"
    "    ulong b1 = load_u64(ct_b, ct_base + poly_w + o, P.b_off_w);\n"
    "    if (a0 >= q) a0 = mod_u64_barrett(a0, q, M.mu, M.s_m1);\n"
    "    if (a1 >= q) a1 = mod_u64_barrett(a1, q, M.mu, M.s_m1);\n"
    "    if (b0 >= q) b0 = mod_u64_barrett(b0, q, M.mu, M.s_m1);\n"
    "    if (b1 >= q) b1 = mod_u64_barrett(b1, q, M.mu, M.s_m1);\n"
    "    ulong p00 = mul_mod_barrett(a0, b0, q, M.mu, M.s_m1, M.sh_hi);\n"
    "    ulong p01 = mul_mod_barrett(a0, b1, q, M.mu, M.s_m1, M.sh_hi);\n"
    "    ulong p10 = mul_mod_barrett(a1, b0, q, M.mu, M.s_m1, M.sh_hi);\n"
    "    ulong p11 = mul_mod_barrett(a1, b1, q, M.mu, M.s_m1, M.sh_hi);\n"
    "    ulong out_i = (ulong)gid.z * poly_w + o;\n"
    "    store_u64(t0_b, out_i, 0u, p00);\n"
    "    store_u64(t1_b, out_i, 0u, add_mod(p01, p10, q));\n"
    "    store_u64(t2_b, out_i, 0u, p11);\n"
    "}\n"
    "\n"
    "// Copy (& optionally reduce) contiguous limb slice across batch\n"
    "struct CopyLimbP {\n"
    "    uint N; uint batch; uint src_stride_l; uint dst_stride_l;\n"
    "    uint src_l0; uint dst_l0; uint cnt; uint reduce_flag;\n"
    "    uint in_off_w; uint out_off_w; uint pad0; uint pad1;\n"
    "};\n"
    "kernel void hom_copy_limbs_k(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(2)]],\n"
    "    constant CopyLimbP &P [[buffer(3)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.N || gid.y >= P.cnt || gid.z >= P.batch) return;\n"
    "    const uint sl = P.src_l0 + gid.y;\n"
    "    const uint dl = P.dst_l0 + gid.y;\n"
    "    ulong v = load_u64(in_b, ((ulong)gid.z * P.src_stride_l + sl) * P.N + gid.x, P.in_off_w);\n"
    "    if (P.reduce_flag != 0u) {\n"
    "        HomPrimeMeta M = meta[sl];\n"
    "        if (v >= M.q) v = mod_u64_barrett(v, M.q, M.mu, M.s_m1);\n"
    "    }\n"
    "    store_u64(out_b, ((ulong)gid.z * P.dst_stride_l + dl) * P.N + gid.x, P.out_off_w, v);\n"
    "}\n"
    "\n"
    "// Galois automorphism permutation in NTT domain (supports batch or multi-step)\n"
    "struct GaloisP {\n"
    "    uint N; uint lg_n; uint batch; uint level;\n"
    "    uint g; uint in_off_w; uint out_off_w; uint poly_count;\n"
    "    uint in_stride_p; uint out_stride_p; uint in_p0; uint out_p0;\n"
    "    uint use_g_table; uint src_broadcast; uint pad0; uint pad1;\n"
    "    uint g_table[64];\n"
    "};\n"
    "kernel void hom_galois_perm_k(\n"
    "    device const uint *in_b [[buffer(0)]],\n"
    "    device uint *out_b [[buffer(1)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(2)]],\n"
    "    constant GaloisP &P [[buffer(3)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    const uint total_l = P.poly_count * P.level;\n"
    "    if (gid.x >= P.N || gid.y >= total_l || gid.z >= P.batch) return;\n"
    "    const uint pc = gid.y / P.level;\n"
    "    const uint j = gid.y - pc * P.level;\n"
    "    const uint g = P.use_g_table != 0u ? P.g_table[gid.z] : P.g;\n"
    "    const uint mask2n = (P.N << 1) - 1u;\n"
    "    const uint sk = (g == 1u) ? gid.x : ntt_galois_src(gid.x, g, P.lg_n, mask2n);\n"
    "    const HomPrimeMeta M = meta[j];\n"
    "    const uint sb = P.src_broadcast != 0u ? 0u : gid.z;\n"
    "    ulong src_i = (((ulong)sb * P.in_stride_p + P.in_p0 + pc) * P.level + j) * P.N + sk;\n"
    "    ulong dst_i = (((ulong)gid.z * P.out_stride_p + P.out_p0 + pc) * P.level + j) * P.N + gid.x;\n"
    "    ulong v = load_u64(in_b, src_i, P.in_off_w);\n"
    "    if (v >= M.q) v = mod_u64_barrett(v, M.q, M.mu, M.s_m1);\n"
    "    store_u64(out_b, dst_i, P.out_off_w, v);\n"
    "}\n"
    "\n"
    "// Fused Key-Switch Inner Product over d_count digits (both acc0 and acc1)\n"
    "// Supports normal batched KS (same evk) AND hoisted multi-key BSGS baby steps\n"
    "struct KsAccP {\n"
    "    uint N; uint lg_n; uint batch; uint level;\n"
    "    uint q_full; uint k_cnt; uint d_start; uint d_cnt;\n"
    "    uint dnum_full; uint evk_off_w; uint hoisted_mode; uint pad0;\n"
    "    uint g_table[64];\n"
    "};\n"
    "kernel void hom_ks_acc_k(\n"
    "    device const uint *w_digits [[buffer(0)]],\n"
    "    device const uint *evk_b [[buffer(1)]],\n"
    "    device uint *acc0_b [[buffer(2)]],\n"
    "    device uint *acc1_b [[buffer(3)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(4)]],\n"
    "    constant KsAccP &P [[buffer(5)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    const uint active_m = P.level + P.k_cnt;\n"
    "    if (gid.x >= P.N || gid.y >= active_m || gid.z >= P.batch) return;\n"
    "    const uint slot = gid.y;\n"
    "    const uint pi = (slot < P.level) ? slot : (P.q_full + (slot - P.level));\n"
    "    const HomPrimeMeta M = meta[pi];\n"
    "    const ulong q = M.q;\n"
    "    const uint M_full = P.q_full + P.k_cnt;\n"
    "    const ulong evk_one = (ulong)P.dnum_full * 2ul * M_full * P.N;\n"
    "    const uint g = (P.hoisted_mode == 1u) ? P.g_table[gid.z] : 1u;\n"
    "    const uint mask2n = (P.N << 1) - 1u;\n"
    "    const uint wi = (g == 1u) ? gid.x : ntt_galois_src(gid.x, g, P.lg_n, mask2n);\n"
    "    const uint w_batch = (P.hoisted_mode == 1u) ? 0u : gid.z;\n"
    "    const ulong evk_base = (P.hoisted_mode != 0u) ? ((ulong)gid.z * evk_one) : 0ul;\n"
    "    const ulong w_b_stride = (ulong)P.d_cnt * active_m * P.N;\n"
    "    ulong s0 = 0ul, s1 = 0ul;\n"
    "    for (uint di = 0u; di < P.d_cnt; di++) {\n"
    "        uint d = P.d_start + di;\n"
    "        ulong w_idx = (ulong)w_batch * w_b_stride + ((ulong)di * active_m + slot) * P.N + wi;\n"
    "        ulong wv = load_u64(w_digits, w_idx, 0u);\n"
    "        ulong e0_idx = evk_base + ((ulong)(2u * d) * M_full + pi) * P.N + gid.x;\n"
    "        ulong e1_idx = evk_base + ((ulong)(2u * d + 1u) * M_full + pi) * P.N + gid.x;\n"
    "        ulong e0 = load_u64(evk_b, e0_idx, P.evk_off_w);\n"
    "        ulong e1 = load_u64(evk_b, e1_idx, P.evk_off_w);\n"
    "        if (e0 >= q) e0 = mod_u64_barrett(e0, q, M.mu, M.s_m1);\n"
    "        if (e1 >= q) e1 = mod_u64_barrett(e1, q, M.mu, M.s_m1);\n"
    "        ulong p0 = mul_mod_barrett(wv, e0, q, M.mu, M.s_m1, M.sh_hi);\n"
    "        ulong p1 = mul_mod_barrett(wv, e1, q, M.mu, M.s_m1, M.sh_hi);\n"
    "        s0 = add_mod(s0, p0, q);\n"
    "        s1 = add_mod(s1, p1, q);\n"
    "    }\n"
    "    ulong out_idx = ((ulong)gid.z * active_m + slot) * P.N + gid.x;\n"
    "    store_u64(acc0_b, out_idx, 0u, s0);\n"
    "    store_u64(acc1_b, out_idx, 0u, s1);\n"
    "}\n"
    "\n"
    "// ModDown finish: out = (acc - hat) * P^-1 mod q_j (+ add_in if has_add)\n"
    "struct ModDownFinP {\n"
    "    uint N; uint batch; uint level; uint active_m;\n"
    "    uint has_add; uint out_off_w; uint out_stride_p; uint out_p;\n"
    "    uint add_off_w; uint pad0; uint pad1; uint pad2;\n"
    "};\n"
    "kernel void hom_moddown_finish_k(\n"
    "    device const uint *acc_b [[buffer(0)]],\n"
    "    device const uint *hat_b [[buffer(1)]],\n"
    "    device const uint *add_b [[buffer(2)]],\n"
    "    device uint *out_b [[buffer(3)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(4)]],\n"
    "    constant ModDownFinP &P [[buffer(5)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.N || gid.y >= P.level || gid.z >= P.batch) return;\n"
    "    const uint j = gid.y;\n"
    "    const HomPrimeMeta M = meta[j];\n"
    "    const ulong q = M.q;\n"
    "    ulong a_idx = ((ulong)gid.z * P.active_m + j) * P.N + gid.x;\n"
    "    ulong h_idx = ((ulong)gid.z * P.level + j) * P.N + gid.x;\n"
    "    ulong av = load_u64(acc_b, a_idx, 0u);\n"
    "    ulong hv = load_u64(hat_b, h_idx, 0u);\n"
    "    ulong d = sub_mod(av, hv, q);\n"
    "    ulong res = mul_shoup(d, M.p_inv_q, M.p_inv_q_sh, q);\n"
    "    if (P.has_add != 0u) {\n"
    "        ulong addv = load_u64(add_b, h_idx, P.add_off_w);\n"
    "        res = add_mod(res, addv, q);\n"
    "    }\n"
    "    ulong dst_idx = (((ulong)gid.z * P.out_stride_p + P.out_p) * P.level + j) * P.N + gid.x;\n"
    "    store_u64(out_b, dst_idx, P.out_off_w, res);\n"
    "}\n"
    "\n"
    "// Extract P-limbs (slots [level, level + k_cnt)) from acc into contiguous p_buf\n"
    "struct ExtractPP {\n"
    "    uint N; uint batch; uint level; uint k_cnt;\n"
    "};\n"
    "kernel void hom_extract_p_k(\n"
    "    device const uint *acc_b [[buffer(0)]],\n"
    "    device uint *p_b [[buffer(1)]],\n"
    "    constant ExtractPP &P [[buffer(2)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.N || gid.y >= P.k_cnt || gid.z >= P.batch) return;\n"
    "    const uint active_m = P.level + P.k_cnt;\n"
    "    ulong src = ((ulong)gid.z * active_m + P.level + gid.y) * P.N + gid.x;\n"
    "    ulong dst = ((ulong)gid.z * P.k_cnt + gid.y) * P.N + gid.x;\n"
    "    store_u64(p_b, dst, 0u, load_u64(acc_b, src, 0u));\n"
    "}\n"
    "\n"
    "// Add two active_m-limb accumulators mod r_m (for HETERO digit merge)\n"
    "struct AddAccP {\n"
    "    uint N; uint level; uint q_full; uint k_cnt;\n"
    "};\n"
    "kernel void hom_add_acc_k(\n"
    "    device uint *dst_b [[buffer(0)]],\n"
    "    device const uint *src_b [[buffer(1)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(2)]],\n"
    "    constant AddAccP &P [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    const uint active_m = P.level + P.k_cnt;\n"
    "    if (gid.x >= P.N || gid.y >= active_m) return;\n"
    "    const uint pi = (gid.y < P.level) ? gid.y : (P.q_full + (gid.y - P.level));\n"
    "    const ulong q = meta[pi].q;\n"
    "    ulong idx = (ulong)gid.y * P.N + gid.x;\n"
    "    ulong a = load_u64(dst_b, idx, 0u);\n"
    "    ulong b = load_u64(src_b, idx, 0u);\n"
    "    store_u64(dst_b, idx, 0u, add_mod(a, b, q));\n"
    "}\n"
    "\n"
    "// General Ciphertext Linear Combine / EvalPoly / BSGS Inner & Sum Kernel\n"
    "struct LinCombP {\n"
    "    uint N; uint batch; uint level; uint mode;\n"
    "    uint src0_l; uint src1_l; uint src2_l; uint dst_l;\n"
    "    uint src0_off_w; uint src1_off_w; uint src2_off_w; uint dst_off_w;\n"
    "    uint n1; uint diag_count; uint n2; uint pad0;\n"
    "    ulong k0[32]; ulong k1[32]; ulong k2[32]; ulong k3[32];\n"
    "};\n"
    "kernel void hom_ct_lincomb_k(\n"
    "    device const uint *s0_b [[buffer(0)]],\n"
    "    device const uint *s1_b [[buffer(1)]],\n"
    "    device const uint *s2_b [[buffer(2)]],\n"
    "    device uint *dst_b [[buffer(3)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(4)]],\n"
    "    constant LinCombP &P [[buffer(5)]],\n"
    "    uint3 gid [[thread_position_in_grid]]) {\n"
    "    const uint total_l = 2u * P.level;\n"
    "    if (gid.x >= P.N || gid.y >= total_l || gid.z >= P.batch) return;\n"
    "    const uint p = gid.y / P.level;\n"
    "    const uint j = gid.y - p * P.level;\n"
    "    const HomPrimeMeta M = meta[j];\n"
    "    const ulong q = M.q;\n"
    "    const ulong dst_idx = (((ulong)gid.z * 2ul + p) * P.dst_l + j) * P.N + gid.x;\n"
    "    if (P.mode == 6u) {\n"
    "        store_u64(dst_b, dst_idx, P.dst_off_w, (p == 0u) ? P.k0[j] : 0ul);\n"
    "        return;\n"
    "    }\n"
    "    if (P.mode == 7u) {\n"
    "        ulong s_idx = (((ulong)gid.z * 2ul + p) * P.src0_l + j) * P.N + gid.x;\n"
    "        ulong v = load_u64(s0_b, s_idx, P.src0_off_w);\n"
    "        if (v >= q) v = mod_u64_barrett(v, q, M.mu, M.s_m1);\n"
    "        store_u64(dst_b, dst_idx, P.dst_off_w, v);\n"
    "        return;\n"
    "    }\n"
    "    if (P.mode == 0u) {\n"
    "        // 2 * s0 - (p==0 ? k0 : 0)\n"
    "        ulong s_idx = (((ulong)gid.z * 2ul + p) * P.src0_l + j) * P.N + gid.x;\n"
    "        ulong v = load_u64(s0_b, s_idx, P.src0_off_w);\n"
    "        ulong d = add_mod(v, v, q);\n"
    "        if (p == 0u) d = sub_mod(d, P.k0[j], q);\n"
    "        store_u64(dst_b, dst_idx, P.dst_off_w, d);\n"
    "        return;\n"
    "    }\n"
    "    if (P.mode == 1u) {\n"
    "        // 2 * s0 - k0 * s1\n"
    "        ulong i0 = (((ulong)gid.z * 2ul + p) * P.src0_l + j) * P.N + gid.x;\n"
    "        ulong i1 = (((ulong)gid.z * 2ul + p) * P.src1_l + j) * P.N + gid.x;\n"
    "        ulong v0 = load_u64(s0_b, i0, P.src0_off_w);\n"
    "        ulong v1 = load_u64(s1_b, i1, P.src1_off_w);\n"
    "        if (v1 >= q) v1 = mod_u64_barrett(v1, q, M.mu, M.s_m1);\n"
    "        ulong dbl = add_mod(v0, v0, q);\n"
    "        ulong sub = mul_mod_barrett(v1, P.k0[j], q, M.mu, M.s_m1, M.sh_hi);\n"
    "        store_u64(dst_b, dst_idx, P.dst_off_w, sub_mod(dbl, sub, q));\n"
    "        return;\n"
    "    }\n"
    "    if (P.mode == 2u) {\n"
    "        // s0 + k1 * s1 + (p==0 ? k0 : 0)  (if src1_l == 0: k1*s0 + k0)\n"
    "        ulong i0 = (((ulong)gid.z * 2ul + p) * P.src0_l + j) * P.N + gid.x;\n"
    "        ulong v0 = load_u64(s0_b, i0, P.src0_off_w);\n"
    "        if (v0 >= q) v0 = mod_u64_barrett(v0, q, M.mu, M.s_m1);\n"
    "        if (P.src1_l == 0u) {\n"
    "            ulong pr = mul_mod_barrett(v0, P.k1[j], q, M.mu, M.s_m1, M.sh_hi);\n"
    "            if (p == 0u) pr = add_mod(pr, P.k0[j], q);\n"
    "            store_u64(dst_b, dst_idx, P.dst_off_w, pr);\n"
    "        } else {\n"
    "            ulong i1 = (((ulong)gid.z * 2ul + p) * P.src1_l + j) * P.N + gid.x;\n"
    "            ulong v1 = load_u64(s1_b, i1, P.src1_off_w);\n"
    "            ulong pr = mul_mod_barrett(v1, P.k1[j], q, M.mu, M.s_m1, M.sh_hi);\n"
    "            store_u64(dst_b, dst_idx, P.dst_off_w, add_mod(v0, pr, q));\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (P.mode == 3u) {\n"
    "        // Paterson-Stockmeyer leaf: (p==0?k0:0) + k1*s0 + k2*s1 + k3*s2\n"
    "        ulong i0 = (((ulong)gid.z * 2ul + p) * P.src0_l + j) * P.N + gid.x;\n"
    "        ulong i1 = (((ulong)gid.z * 2ul + p) * P.src1_l + j) * P.N + gid.x;\n"
    "        ulong i2 = (((ulong)gid.z * 2ul + p) * P.src2_l + j) * P.N + gid.x;\n"
    "        ulong v0 = load_u64(s0_b, i0, P.src0_off_w);\n"
    "        if (v0 >= q) v0 = mod_u64_barrett(v0, q, M.mu, M.s_m1);\n"
    "        ulong v1 = load_u64(s1_b, i1, P.src1_off_w);\n"
    "        ulong v2 = load_u64(s2_b, i2, P.src2_off_w);\n"
    "        ulong acc = (p == 0u) ? P.k0[j] : 0ul;\n"
    "        acc = add_mod(acc, mul_mod_barrett(v0, P.k1[j], q, M.mu, M.s_m1, M.sh_hi), q);\n"
    "        acc = add_mod(acc, mul_mod_barrett(v1, P.k2[j], q, M.mu, M.s_m1, M.sh_hi), q);\n"
    "        acc = add_mod(acc, mul_mod_barrett(v2, P.k3[j], q, M.mu, M.s_m1, M.sh_hi), q);\n"
    "        store_u64(dst_b, dst_idx, P.dst_off_w, acc);\n"
    "        return;\n"
    "    }\n"
    "    if (P.mode == 4u) {\n"
    "        // BSGS giant inner sum: gid.z = giant step gj in [0, n2)\n"
    "        // s0_b = baby_cts[0..n1-1], s1_b = pt_diags[0..diag_count-1]\n"
    "        const uint gj = gid.z;\n"
    "        const uint k_start = gj * P.n1;\n"
    "        uint r_lim = (k_start < P.diag_count) ? (P.diag_count - k_start) : 0u;\n"
    "        if (r_lim > P.n1) r_lim = P.n1;\n"
    "        ulong acc = 0ul;\n"
    "        for (uint r = 0u; r < r_lim; r++) {\n"
    "            ulong d_i = ((ulong)(k_start + r) * P.level + j) * P.N + gid.x;\n"
    "            ulong b_i = (((ulong)r * 2ul + p) * P.level + j) * P.N + gid.x;\n"
    "            ulong dv = load_u64(s1_b, d_i, P.src1_off_w);\n"
    "            if (dv >= q) dv = mod_u64_barrett(dv, q, M.mu, M.s_m1);\n"
    "            ulong bv = load_u64(s0_b, b_i, P.src0_off_w);\n"
    "            acc = add_mod(acc, mul_mod_barrett(dv, bv, q, M.mu, M.s_m1, M.sh_hi), q);\n"
    "        }\n"
    "        store_u64(dst_b, dst_idx, P.dst_off_w, acc);\n"
    "        return;\n"
    "    }\n"
    "    if (P.mode == 5u) {\n"
    "        // BSGS final giant sum: dst = sum_{gj=0}^{n2-1} s0_b[gj]\n"
    "        ulong acc = 0ul;\n"
    "        for (uint gj = 0u; gj < P.n2; gj++) {\n"
    "            ulong g_i = (((ulong)gj * 2ul + p) * P.level + j) * P.N + gid.x;\n"
    "            acc = add_mod(acc, load_u64(s0_b, g_i, P.src0_off_w), q);\n"
    "        }\n"
    "        store_u64(dst_b, dst_idx, P.dst_off_w, acc);\n"
    "        return;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct ZeroP { uint n; uint off; };\n"
    "kernel void hom_zero_u32_k(device uint *b [[buffer(0)]],\n"
    "                           constant ZeroP &P [[buffer(1)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < P.n) b[P.off + gid] = 0u;\n"
    "}\n"
    "\n"
    "struct SumP {\n"
    "    uint items; uint out_level; uint status_from_ctl; uint ops;\n"
    "    uint sum_off; uint has_sum; uint pad0; uint pad1;\n"
    "};\n"
    "kernel void hom_write_summary_k(\n"
    "    device const uint *ctl [[buffer(0)]],\n"
    "    device uint *sum_b [[buffer(1)]],\n"
    "    device uint *sh_stat [[buffer(2)]],\n"
    "    constant SumP &P [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint st = 0u;\n"
    "    if (P.status_from_ctl != 0u) {\n"
    "        uint flags = ctl[0];\n"
    "        if ((flags & 1u) != 0u) st = 1u;\n"
    "        else if ((flags & 2u) != 0u) st = 2u;\n"
    "    }\n"
    "    sh_stat[0] = P.items;\n"
    "    sh_stat[1] = P.out_level;\n"
    "    sh_stat[2] = st;\n"
    "    sh_stat[3] = P.ops;\n"
    "    sh_stat[4] = 0u; sh_stat[5] = 0u; sh_stat[6] = 0u; sh_stat[7] = 0u;\n"
    "    if (P.has_sum != 0u) {\n"
    "        for (uint i = 0u; i < 8u; i++) sum_b[P.sum_off + i] = sh_stat[i];\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Shader Source — Part 3: 72-Bit Triple-Float CKKS Canonical Embedding
// (Knuth TwoSum / FMA TwoProd, >53-bit FP64 accuracy, direct IEEE f64 I/O)
// ---------------------------------------------------------------------------

static const char kHomMslPart3[] =
    "\n"
    "struct HomF3 { float a; float b; float c; float pad; };\n"
    "\n"
    "inline float2 two_sum(float x, float y) {\n"
    "    float s = x + y;\n"
    "    float v = s - x;\n"
    "    float e = (x - (s - v)) + (y - v);\n"
    "    return float2(s, e);\n"
    "}\n"
    "inline float2 qtwo_sum(float x, float y) {\n"
    "    float s = x + y;\n"
    "    float e = y - (s - x);\n"
    "    return float2(s, e);\n"
    "}\n"
    "inline float2 two_prod(float x, float y) {\n"
    "    float p = x * y;\n"
    "    float e = fma(x, y, -p);\n"
    "    return float2(p, e);\n"
    "}\n"
    "inline HomF3 f3_renorm(float x0, float x1, float x2, float x3) {\n"
    "    float2 s = two_sum(x2, x3);\n"
    "    float2 t = two_sum(x1, s.x);\n"
    "    float2 u = two_sum(x0, t.x);\n"
    "    float2 p1 = qtwo_sum(u.x, u.y);\n"
    "    float2 p2 = two_sum(p1.y, t.y);\n"
    "    float2 p3 = qtwo_sum(p1.x, p2.x);\n"
    "    float2 p4 = two_sum(p2.y, s.y);\n"
    "    float2 p5 = qtwo_sum(p3.y, p4.x);\n"
    "    float2 p6 = qtwo_sum(p3.x, p5.x);\n"
    "    return {p6.x, p6.y, p5.y + p4.y, 0.0f};\n"
    "}\n"
    "inline HomF3 f3_add(HomF3 x, HomF3 y) {\n"
    "    float2 s0 = two_sum(x.a, y.a);\n"
    "    float2 s1 = two_sum(x.b, y.b);\n"
    "    float2 s2 = two_sum(x.c, y.c);\n"
    "    float2 t1 = two_sum(s0.y, s1.x);\n"
    "    float2 t2 = two_sum(t1.y, s1.y + s2.x);\n"
    "    return f3_renorm(s0.x, t1.x, t2.x, t2.y + s2.y);\n"
    "}\n"
    "inline HomF3 f3_neg(HomF3 x) { return {-x.a, -x.b, -x.c, 0.0f}; }\n"
    "inline HomF3 f3_sub(HomF3 x, HomF3 y) { return f3_add(x, f3_neg(y)); }\n"
    "inline HomF3 f3_mul(HomF3 x, HomF3 y) {\n"
    "    float2 p0 = two_prod(x.a, y.a);\n"
    "    float2 p1 = two_prod(x.a, y.b);\n"
    "    float2 p2 = two_prod(x.b, y.a);\n"
    "    float p3 = x.a * y.c + x.c * y.a + x.b * y.b;\n"
    "    float2 q1 = two_sum(p1.x, p2.x);\n"
    "    float2 q2 = two_sum(p0.y, q1.x);\n"
    "    float lo = q1.y + p1.y + p2.y + p3;\n"
    "    return f3_renorm(p0.x, q2.x, q2.y, lo);\n"
    "}\n"
    "inline HomF3 u64_to_f3(ulong u) {\n"
    "    if (u == 0ul) return {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    uint m0 = (uint)(u >> 42);\n"
    "    uint m1 = (uint)((u >> 21) & 0x1FFFFFul);\n"
    "    uint m2 = (uint)(u & 0x1FFFFFul);\n"
    "    HomF3 t0 = {ldexp((float)m0, 42), 0.0f, 0.0f, 0.0f};\n"
    "    HomF3 t1 = {ldexp((float)m1, 21), 0.0f, 0.0f, 0.0f};\n"
    "    HomF3 t2 = {(float)m2, 0.0f, 0.0f, 0.0f};\n"
    "    return f3_add(f3_add(t0, t1), t2);\n"
    "}\n"
    "// Decode IEEE-754 binary64 bit pattern * 2^exp_bias to 72-bit HomF3; sets err_flags bit0=NONFINITE, bit1=RANGE\n"
    "inline HomF3 f64_bits_to_f3(ulong bits, int exp_bias, thread uint &err_flags) {\n"
    "    uint hi = (uint)(bits >> 32);\n"
    "    uint lo = (uint)bits;\n"
    "    uint exp_raw = (hi >> 20) & 0x7FFu;\n"
    "    if (exp_raw == 0x7FFu) {\n"
    "        err_flags |= 1u;\n"
    "        return {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    }\n"
    "    ulong frac52 = ((ulong)(hi & 0xFFFFFu) << 32) | (ulong)lo;\n"
    "    ulong mant;\n"
    "    int e;\n"
    "    if (exp_raw == 0u) {\n"
    "        if (frac52 == 0ul) return {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "        int shift = (int)clz(frac52) - 11;\n"
    "        mant = frac52 << (uint)shift;\n"
    "        e = -1022 - shift + exp_bias;\n"
    "    } else {\n"
    "        mant = (1ul << 52) | frac52;\n"
    "        e = (int)exp_raw - 1023 + exp_bias;\n"
    "    }\n"
    "    if (e < -108) return {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    if (e > 1023) {\n"
    "        err_flags |= 1u;\n"
    "        return {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    }\n"
    "    if (e > 108) {\n"
    "        err_flags |= 2u;\n"
    "        return {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    }\n"
    "    uint m0 = (uint)(mant >> 32);\n"
    "    uint m1 = (uint)((mant >> 12) & 0xFFFFFu);\n"
    "    uint m2 = (uint)(mant & 0xFFFu);\n"
    "    float f0 = ldexp((float)m0, e - 20);\n"
    "    float f1 = ldexp((float)m1, e - 40);\n"
    "    float f2 = ldexp((float)m2, e - 52);\n"
    "    HomF3 r = f3_renorm(f0, f1, f2, 0.0f);\n"
    "    if ((hi & 0x80000000u) != 0u) r = f3_neg(r);\n"
    "    return r;\n"
    "}\n"
    "// Encode 72-bit HomF3 * 2^exp_bias to exact IEEE-754 binary64 bit pattern\n"
    "inline ulong f3_to_f64_bits(HomF3 x, int exp_bias, thread uint &err_flags) {\n"
    "    x = f3_renorm(x.a, x.b, x.c, 0.0f);\n"
    "    if (!isfinite(x.a) || !isfinite(x.b) || !isfinite(x.c)) {\n"
    "        err_flags |= 1u;\n"
    "        return 0ul;\n"
    "    }\n"
    "    if (x.a == 0.0f) return 0ul;\n"
    "    uint sign = (x.a < 0.0f) ? 1u : 0u;\n"
    "    float a = fabs(x.a);\n"
    "    float b = (sign != 0u) ? -x.b : x.b;\n"
    "    float c = (sign != 0u) ? -x.c : x.c;\n"
    "    int e = 0;\n"
    "    (void)frexp(a, e); // a in [0.5, 1.0) * 2^e\n"
    "    int sh = 55 - e;\n"
    "    // Scale into [2^54, 2^55) so 2 extra guard bits sit below IEEE f64 LSB\n"
    "    float sa = ldexp(a, sh);\n"
    "    float sb = ldexp(b, sh);\n"
    "    float sc = ldexp(c, sh);\n"
    "    long ma = (long)sa;\n"
    "    float sbi = trunc(sb);\n"
    "    float sci = trunc(sc);\n"
    "    float rem = (sb - sbi) + (sc - sci);\n"
    "    long mi = ma + (long)sbi + (long)sci;\n"
    "    // Exact integer + remainder in (-2, 2)\n"
    "    long rf = (long)floor(rem);\n"
    "    mi += rf;\n"
    "    float frac = rem - (float)rf; // in [0, 1)\n"
    "    // Normalize mi into [2^54, 2^55)\n"
    "    while (mi >= (1l << 55)) {\n"
    "        bool odd = (mi & 1l) != 0l;\n"
    "        mi >>= 1;\n"
    "        frac = 0.5f * (frac + (odd ? 1.0f : 0.0f));\n"
    "        e++;\n"
    "    }\n"
    "    while (mi < (1l << 54)) {\n"
    "        mi <<= 1;\n"
    "        frac *= 2.0f;\n"
    "        if (frac >= 1.0f) { mi += 1l; frac -= 1.0f; }\n"
    "        e--;\n"
    "    }\n"
    "    // Quantize mi (55 bits + frac) down by 2 bits to 53 bits (nearest-even)\n"
    "    ulong q53 = (ulong)(mi >> 2);\n"
    "    uint rem2 = (uint)(mi & 3l);\n"
    "    bool up = (rem2 > 2u) || (rem2 == 2u && (frac > 0.0f || (q53 & 1ul) != 0ul));\n"
    "    if (up) {\n"
    "        q53++;\n"
    "        if (q53 == (1ul << 53)) { q53 >>= 1; e++; }\n"
    "    }\n"
    "    int bexp = e + exp_bias + 1022;\n"
    "    if (bexp >= 2047) { err_flags |= 1u; return 0ul; }\n"
    "    if (bexp <= 0) return 0ul;\n"
    "    return ((ulong)sign << 63) | ((ulong)(uint)bexp << 52) | (q53 & ((1ul << 52) - 1ul));\n"
    "}\n"
    "inline long f3_to_i64_nearest(HomF3 x, thread uint &err_flags) {\n"
    "    x = f3_renorm(x.a, x.b, x.c, 0.0f);\n"
    "    if (!isfinite(x.a) || !isfinite(x.b) || !isfinite(x.c)) {\n"
    "        err_flags |= 1u;\n"
    "        return 0l;\n"
    "    }\n"
    "    const float max_c = ldexp(1.0f, 61);\n"
    "    const float ax = fabs(x.a);\n"
    "    if (ax > max_c || (ax == max_c &&\n"
    "        ((x.a > 0.0f && (x.b > 0.0f || (x.b == 0.0f && x.c > 0.0f))) ||\n"
    "         (x.a < 0.0f && (x.b < 0.0f || (x.b == 0.0f && x.c < 0.0f)))))) {\n"
    "        err_flags |= 2u;\n"
    "        return 0l;\n"
    "    }\n"
    "    long acc = 0l;\n"
    "    float frac = 0.0f;\n"
    "    float comps[3] = {x.a, x.b, x.c};\n"
    "    for (int k = 0; k < 3; k++) {\n"
    "        float v = comps[k];\n"
    "        if (fabs(v) >= 16777216.0f) {\n"
    "            acc += (long)v;\n"
    "        } else {\n"
    "            float vi = trunc(v);\n"
    "            acc += (long)vi;\n"
    "            frac += (v - vi);\n"
    "        }\n"
    "    }\n"
    "    long rf = (frac >= 0.0f) ? (long)floor(frac + 0.5f) : -(long)floor(-frac + 0.5f);\n"
    "    return acc + rf;\n"
    "}\n"
    "\n"
    "struct CkksP {\n"
    "    uint N; uint S; uint lg_s; uint batch; uint level;\n"
    "    uint M1; uint M2; uint k1; uint k2;\n"
    "    uint in_off_w; uint out_off_w; int fft_sign;\n"
    "    int scale_exp; uint pad0; uint pad1; uint pad2;\n"
    "    HomF3 scale_f3;\n"
    "    HomF3 inv_scale_f3;\n"
    "    HomF3 inv_s_f3;\n"
    "};\n"
    "\n"
    "// 1. CKKS Encode Unpack: read IEEE f64 slots, permute via rot_q + bitrev into f3 buffers\n"
    "kernel void hom_ckks_enc_unpack_k(\n"
    "    device const uint *slots_b [[buffer(0)]],\n"
    "    device HomF3 *re_b [[buffer(1)]],\n"
    "    device HomF3 *im_b [[buffer(2)]],\n"
    "    device const uint *rot_q [[buffer(3)]],\n"
    "    device atomic_uint *ctl [[buffer(4)]],\n"
    "    constant CkksP &P [[buffer(5)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.S || gid.y >= P.batch) return;\n"
    "    const uint j = gid.x;\n"
    "    const ulong base = (ulong)gid.y * P.N;\n"
    "    ulong br = load_u64(slots_b, base + (ulong)(2u * j), P.in_off_w);\n"
    "    ulong bi = load_u64(slots_b, base + (ulong)(2u * j + 1u), P.in_off_w);\n"
    "    uint ef = 0u;\n"
    "    HomF3 xr = f64_bits_to_f3(br, P.scale_exp, ef);\n"
    "    HomF3 xi = f64_bits_to_f3(bi, P.scale_exp, ef);\n"
    "    if (ef != 0u) atomic_fetch_or_explicit(&ctl[0], ef, memory_order_relaxed);\n"
    "    uint dst_k = bitrev_u32(rot_q[j], P.lg_s);\n"
    "    ulong dst = (ulong)gid.y * P.S + dst_k;\n"
    "    re_b[dst] = xr;\n"
    "    im_b[dst] = xi;\n"
    "}\n"
    "\n"
    "// 2A. 1-Pass TG-SRAM 72-bit f3 Complex FFT (S <= 512, input already bit-reversed)\n"
    "kernel void hom_ckks_fft_1pass_k(\n"
    "    device HomF3 *re_b [[buffer(0)]],\n"
    "    device HomF3 *im_b [[buffer(1)]],\n"
    "    device const HomF3 *tw_r [[buffer(2)]],\n"
    "    device const HomF3 *tw_i [[buffer(3)]],\n"
    "    constant CkksP &P [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (tgid >= P.batch) return;\n"
    "    threadgroup HomF3 sr[512];\n"
    "    threadgroup HomF3 si[512];\n"
    "    const uint S = P.S;\n"
    "    const ulong base = (ulong)tgid * S;\n"
    "    for (uint i = tid; i < S; i += 256u) {\n"
    "        sr[i] = re_b[base + i];\n"
    "        si[i] = im_b[base + i];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const bool neg_i = (P.fft_sign < 0);\n"
    "    for (uint s = 0u; s < P.lg_s; s++) {\n"
    "        uint h = 1u << s;\n"
    "        uint mask = h - 1u;\n"
    "        for (uint b = tid; b < (S >> 1); b += 256u) {\n"
    "            uint blk = b >> s;\n"
    "            uint j = b & mask;\n"
    "            uint i0 = (blk << (s + 1u)) + j;\n"
    "            uint i1 = i0 + h;\n"
    "            HomF3 wr = tw_r[h + j];\n"
    "            HomF3 wi = neg_i ? f3_neg(tw_i[h + j]) : tw_i[h + j];\n"
    "            HomF3 xr = sr[i1], xi = si[i1];\n"
    "            HomF3 vr = f3_sub(f3_mul(wr, xr), f3_mul(wi, xi));\n"
    "            HomF3 vi = f3_add(f3_mul(wr, xi), f3_mul(wi, xr));\n"
    "            HomF3 ur = sr[i0], ui = si[i0];\n"
    "            sr[i0] = f3_add(ur, vr);\n"
    "            si[i0] = f3_add(ui, vi);\n"
    "            sr[i1] = f3_sub(ur, vr);\n"
    "            si[i1] = f3_sub(ui, vi);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint i = tid; i < S; i += 256u) {\n"
    "        re_b[base + i] = sr[i];\n"
    "        im_b[base + i] = si[i];\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2B. 2-Pass 72-bit f3 DIT FFT Pass 1 (Bottom k2 stages, chunk size M2 <= 256)\n"
    "kernel void hom_ckks_fft_p1_k(\n"
    "    device HomF3 *re_b [[buffer(0)]],\n"
    "    device HomF3 *im_b [[buffer(1)]],\n"
    "    device const HomF3 *tw_r [[buffer(2)]],\n"
    "    device const HomF3 *tw_i [[buffer(3)]],\n"
    "    constant CkksP &P [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint b_idx = tgid.y;\n"
    "    if (b_idx >= P.batch) return;\n"
    "    const uint M2 = P.M2;\n"
    "    const uint pack = 512u / M2;\n"
    "    const uint blk0 = tgid.x * pack;\n"
    "    threadgroup HomF3 sr[512];\n"
    "    threadgroup HomF3 si[512];\n"
    "    const ulong base = (ulong)b_idx * P.S + (ulong)blk0 * M2;\n"
    "    for (uint i = tid; i < 512u; i += 256u) {\n"
    "        sr[i] = re_b[base + i];\n"
    "        si[i] = im_b[base + i];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const bool neg_i = (P.fft_sign < 0);\n"
    "    const uint half_m2 = M2 >> 1;\n"
    "    for (uint s = 0u; s < P.k2; s++) {\n"
    "        uint h = 1u << s;\n"
    "        uint mask = h - 1u;\n"
    "        uint loc_c = tid / half_m2;\n"
    "        uint loc_b = tid - loc_c * half_m2;\n"
    "        uint sub = loc_b >> s;\n"
    "        uint j = loc_b & mask;\n"
    "        uint i0 = loc_c * M2 + (sub << (s + 1u)) + j;\n"
    "        uint i1 = i0 + h;\n"
    "        HomF3 wr = tw_r[h + j];\n"
    "        HomF3 wi = neg_i ? f3_neg(tw_i[h + j]) : tw_i[h + j];\n"
    "        HomF3 xr = sr[i1], xi = si[i1];\n"
    "        HomF3 vr = f3_sub(f3_mul(wr, xr), f3_mul(wi, xi));\n"
    "        HomF3 vi = f3_add(f3_mul(wr, xi), f3_mul(wi, xr));\n"
    "        HomF3 ur = sr[i0], ui = si[i0];\n"
    "        sr[i0] = f3_add(ur, vr);\n"
    "        si[i0] = f3_add(ui, vi);\n"
    "        sr[i1] = f3_sub(ur, vr);\n"
    "        si[i1] = f3_sub(ui, vi);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint i = tid; i < 512u; i += 256u) {\n"
    "        re_b[base + i] = sr[i];\n"
    "        im_b[base + i] = si[i];\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2C. 2-Pass 72-bit f3 DIT FFT Pass 2 (Top k1 stages, M1 <= 128)\n"
    "kernel void hom_ckks_fft_p2_k(\n"
    "    device HomF3 *re_b [[buffer(0)]],\n"
    "    device HomF3 *im_b [[buffer(1)]],\n"
    "    device const HomF3 *tw_r [[buffer(2)]],\n"
    "    device const HomF3 *tw_i [[buffer(3)]],\n"
    "    constant CkksP &P [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint b_idx = tgid.y;\n"
    "    if (b_idx >= P.batch) return;\n"
    "    const uint M1 = P.M1;\n"
    "    const uint M2 = P.M2;\n"
    "    const uint tc_sz = (M1 <= 64u) ? 8u : 4u;\n"
    "    const uint tc_sh = (M1 <= 64u) ? 3u : 2u;\n"
    "    const uint tc_mask = tc_sz - 1u;\n"
    "    const uint c0 = tgid.x * tc_sz;\n"
    "    threadgroup HomF3 sr[512];\n"
    "    threadgroup HomF3 si[512];\n"
    "    const uint tc = tid & tc_mask;\n"
    "    const uint rt = tid >> tc_sh;\n"
    "    const uint r_step = 256u >> tc_sh;\n"
    "    const ulong base = (ulong)b_idx * P.S + (ulong)c0;\n"
    "    for (uint r = rt; r < M1; r += r_step) {\n"
    "        ulong idx = base + (ulong)r * M2 + tc;\n"
    "        sr[(r << tc_sh) | tc] = re_b[idx];\n"
    "        si[(r << tc_sh) | tc] = im_b[idx];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const bool neg_i = (P.fft_sign < 0);\n"
    "    const uint half_m1 = M1 >> 1;\n"
    "    for (uint s = 0u; s < P.k1; s++) {\n"
    "        uint h_r = 1u << s;\n"
    "        uint r_mask = h_r - 1u;\n"
    "        uint g_half = M2 << s;\n"
    "        for (uint b = rt; b < half_m1; b += r_step) {\n"
    "            uint blk = b >> s;\n"
    "            uint jr = b & r_mask;\n"
    "            uint r0 = (blk << (s + 1u)) + jr;\n"
    "            uint r1 = r0 + h_r;\n"
    "            uint twi = g_half + jr * M2 + (c0 + tc);\n"
    "            HomF3 wr = tw_r[twi];\n"
    "            HomF3 wi = neg_i ? f3_neg(tw_i[twi]) : tw_i[twi];\n"
    "            uint i0 = (r0 << tc_sh) | tc;\n"
    "            uint i1 = (r1 << tc_sh) | tc;\n"
    "            HomF3 xr = sr[i1], xi = si[i1];\n"
    "            HomF3 vr = f3_sub(f3_mul(wr, xr), f3_mul(wi, xi));\n"
    "            HomF3 vi = f3_add(f3_mul(wr, xi), f3_mul(wi, xr));\n"
    "            HomF3 ur = sr[i0], ui = si[i0];\n"
    "            sr[i0] = f3_add(ur, vr);\n"
    "            si[i0] = f3_add(ui, vi);\n"
    "            sr[i1] = f3_sub(ur, vr);\n"
    "            si[i1] = f3_sub(ui, vi);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint r = rt; r < M1; r += r_step) {\n"
    "        ulong idx = base + (ulong)r * M2 + tc;\n"
    "        re_b[idx] = sr[(r << tc_sh) | tc];\n"
    "        im_b[idx] = si[(r << tc_sh) | tc];\n"
    "    }\n"
    "}\n"
    "\n"
    "// 3. CKKS Encode Pack: un-twist, scale, quantize to i64, write RNS limbs\n"
    "kernel void hom_ckks_enc_pack_k(\n"
    "    device const HomF3 *re_b [[buffer(0)]],\n"
    "    device const HomF3 *im_b [[buffer(1)]],\n"
    "    device uint *pt_out [[buffer(2)]],\n"
    "    device const HomF3 *twist_r [[buffer(3)]],\n"
    "    device const HomF3 *twist_i [[buffer(4)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(5)]],\n"
    "    device atomic_uint *ctl [[buffer(6)]],\n"
    "    constant CkksP &P [[buffer(7)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.S || gid.y >= P.batch) return;\n"
    "    const uint k = gid.x;\n"
    "    const ulong fi = (ulong)gid.y * P.S + k;\n"
    "    HomF3 vr = f3_mul(re_b[fi], P.inv_s_f3);\n"
    "    HomF3 vi = f3_mul(im_b[fi], P.inv_s_f3);\n"
    "    HomF3 cr = twist_r[k];\n"
    "    HomF3 ci = f3_neg(twist_i[k]);\n"
    "    HomF3 ur = f3_mul(f3_sub(f3_mul(vr, cr), f3_mul(vi, ci)), P.scale_f3);\n"
    "    HomF3 ui = f3_mul(f3_add(f3_mul(vr, ci), f3_mul(vi, cr)), P.scale_f3);\n"
    "    uint ef = 0u;\n"
    "    long c_lo = f3_to_i64_nearest(ur, ef);\n"
    "    long c_hi = f3_to_i64_nearest(ui, ef);\n"
    "    if (ef != 0u) {\n"
    "        atomic_fetch_or_explicit(&ctl[0], ef, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    const ulong out_base = (ulong)gid.y * P.level * P.N;\n"
    "    for (uint j = 0u; j < P.level; j++) {\n"
    "        HomPrimeMeta M = meta[j];\n"
    "        ulong q = M.q;\n"
    "        ulong r0, r1;\n"
    "        if (c_lo >= 0l) {\n"
    "            ulong u = (ulong)c_lo;\n"
    "            r0 = u < q ? u : mod_u64_barrett(u, q, M.mu, M.s_m1);\n"
    "        } else {\n"
    "            ulong u = (ulong)(-c_lo);\n"
    "            ulong m = u < q ? u : mod_u64_barrett(u, q, M.mu, M.s_m1);\n"
    "            r0 = (m == 0ul) ? 0ul : (q - m);\n"
    "        }\n"
    "        if (c_hi >= 0l) {\n"
    "            ulong u = (ulong)c_hi;\n"
    "            r1 = u < q ? u : mod_u64_barrett(u, q, M.mu, M.s_m1);\n"
    "        } else {\n"
    "            ulong u = (ulong)(-c_hi);\n"
    "            ulong m = u < q ? u : mod_u64_barrett(u, q, M.mu, M.s_m1);\n"
    "            r1 = (m == 0ul) ? 0ul : (q - m);\n"
    "        }\n"
    "        store_u64(pt_out, out_base + (ulong)j * P.N + k, P.out_off_w, r0);\n"
    "        store_u64(pt_out, out_base + (ulong)j * P.N + k + P.S, P.out_off_w, r1);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Helper: exact centered RNS -> HomF3 (supports level == 1 fast & level >= 2 Garner)\n"
    "inline HomF3 rns_centered_to_f3(thread const ulong *a, uint level,\n"
    "                                constant HomPrimeMeta *meta,\n"
    "                                device const ulong *g_inv) {\n"
    "    if (level == 1u) {\n"
    "        ulong q0 = meta[0].q;\n"
    "        ulong half_q = (q0 - 1ul) >> 1;\n"
    "        if (a[0] <= half_q) return u64_to_f3(a[0]);\n"
    "        return f3_neg(u64_to_f3(q0 - a[0]));\n"
    "    }\n"
    "    ulong c[32];\n"
    "    for (uint i = 0u; i < level; i++) {\n"
    "        ulong qi = meta[i].q;\n"
    "        ulong x = a[i];\n"
    "        for (uint j = 0u; j < i; j++) {\n"
    "            ulong cj = c[j];\n"
    "            if (cj >= qi) cj = mod_u64_barrett(cj, qi, meta[i].mu, meta[i].s_m1);\n"
    "            ulong d = sub_mod(x, cj, qi);\n"
    "            x = mul_mod_barrett(d, g_inv[j * level + i], qi,\n"
    "                                meta[i].mu, meta[i].s_m1, meta[i].sh_hi);\n"
    "        }\n"
    "        c[i] = x;\n"
    "    }\n"
    "    bool is_neg = false;\n"
    "    for (uint i = level; i > 0u; i--) {\n"
    "        ulong half_q = (meta[i - 1u].q - 1ul) >> 1;\n"
    "        if (c[i - 1u] > half_q) { is_neg = true; break; }\n"
    "        if (c[i - 1u] < half_q) break;\n"
    "    }\n"
    "    if (is_neg) {\n"
    "        for (uint i = 0u; i < level; i++) {\n"
    "            ulong qi = meta[i].q;\n"
    "            ulong x = (a[i] == 0ul) ? 0ul : (qi - a[i]);\n"
    "            for (uint j = 0u; j < i; j++) {\n"
    "                ulong cj = c[j];\n"
    "                if (cj >= qi) cj = mod_u64_barrett(cj, qi, meta[i].mu, meta[i].s_m1);\n"
    "                ulong d = sub_mod(x, cj, qi);\n"
    "                x = mul_mod_barrett(d, g_inv[j * level + i], qi,\n"
    "                                    meta[i].mu, meta[i].s_m1, meta[i].sh_hi);\n"
    "            }\n"
    "            c[i] = x;\n"
    "        }\n"
    "    }\n"
    "    HomF3 acc = {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    for (uint i = level; i > 0u; i--) {\n"
    "        acc = f3_add(f3_mul(acc, u64_to_f3(meta[i - 1u].q)), u64_to_f3(c[i - 1u]));\n"
    "    }\n"
    "    return is_neg ? f3_neg(acc) : acc;\n"
    "}\n"
    "\n"
    "// 4. CKKS Decode Unpack: RNS -> centered f3 / scale -> twist -> bitrev store\n"
    "kernel void hom_ckks_dec_unpack_k(\n"
    "    device const uint *pt_in [[buffer(0)]],\n"
    "    device HomF3 *re_b [[buffer(1)]],\n"
    "    device HomF3 *im_b [[buffer(2)]],\n"
    "    device const HomF3 *twist_r [[buffer(3)]],\n"
    "    device const HomF3 *twist_i [[buffer(4)]],\n"
    "    constant HomPrimeMeta *meta [[buffer(5)]],\n"
    "    device const ulong *g_inv [[buffer(6)]],\n"
    "    constant CkksP &P [[buffer(7)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.S || gid.y >= P.batch) return;\n"
    "    const uint k = gid.x;\n"
    "    const ulong base = (ulong)gid.y * P.level * P.N;\n"
    "    ulong a_lo[32], a_hi[32];\n"
    "    for (uint j = 0u; j < P.level; j++) {\n"
    "        HomPrimeMeta M = meta[j];\n"
    "        ulong v0 = load_u64(pt_in, base + (ulong)j * P.N + k, P.in_off_w);\n"
    "        ulong v1 = load_u64(pt_in, base + (ulong)j * P.N + k + P.S, P.in_off_w);\n"
    "        if (v0 >= M.q) v0 = mod_u64_barrett(v0, M.q, M.mu, M.s_m1);\n"
    "        if (v1 >= M.q) v1 = mod_u64_barrett(v1, M.q, M.mu, M.s_m1);\n"
    "        a_lo[j] = v0;\n"
    "        a_hi[j] = v1;\n"
    "    }\n"
    "    HomF3 mr = f3_mul(rns_centered_to_f3(a_lo, P.level, meta, g_inv), P.inv_scale_f3);\n"
    "    HomF3 mi = f3_mul(rns_centered_to_f3(a_hi, P.level, meta, g_inv), P.inv_scale_f3);\n"
    "    HomF3 cr = twist_r[k];\n"
    "    HomF3 ci = twist_i[k];\n"
    "    uint dst_k = bitrev_u32(k, P.lg_s);\n"
    "    ulong dst = (ulong)gid.y * P.S + dst_k;\n"
    "    re_b[dst] = f3_sub(f3_mul(mr, cr), f3_mul(mi, ci));\n"
    "    im_b[dst] = f3_add(f3_mul(mr, ci), f3_mul(mi, cr));\n"
    "}\n"
    "\n"
    "// 5. CKKS Decode Pack: read via rot_q, convert f3 -> exact IEEE f64 bits\n"
    "kernel void hom_ckks_dec_pack_k(\n"
    "    device const HomF3 *re_b [[buffer(0)]],\n"
    "    device const HomF3 *im_b [[buffer(1)]],\n"
    "    device uint *slots_out [[buffer(2)]],\n"
    "    device const uint *rot_q [[buffer(3)]],\n"
    "    device atomic_uint *ctl [[buffer(4)]],\n"
    "    constant CkksP &P [[buffer(5)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.S || gid.y >= P.batch) return;\n"
    "    const uint j = gid.x;\n"
    "    const uint q = rot_q[j];\n"
    "    const ulong src = (ulong)gid.y * P.S + q;\n"
    "    uint ef = 0u;\n"
    "    ulong br = f3_to_f64_bits(re_b[src], -P.scale_exp, ef);\n"
    "    ulong bi = f3_to_f64_bits(im_b[src], -P.scale_exp, ef);\n"
    "    if (ef != 0u) atomic_fetch_or_explicit(&ctl[0], ef, memory_order_relaxed);\n"
    "    const ulong base = (ulong)gid.y * P.N;\n"
    "    store_u64(slots_out, base + (ulong)(2u * j), P.out_off_w, br);\n"
    "    store_u64(slots_out, base + (ulong)(2u * j + 1u), P.out_off_w, bi);\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Pipeline Cache (ARC-Safe) & ABA-Proof Per-Context GPU Buffer Cache
// ---------------------------------------------------------------------------

enum {
    K_NTT_FWD_1P = 0,
    K_NTT_INV_1P,
    K_NTT_FWD_P1,
    K_NTT_FWD_P2,
    K_NTT_INV_P1,
    K_NTT_INV_P2,
    K_BCONV,
    K_EXTRACT_TOP,
    K_RESCALE_PREP,
    K_RESCALE_FIN,
    K_TENSOR,
    K_COPY_LIMBS,
    K_GALOIS_PERM,
    K_KS_ACC,
    K_MODDOWN_FIN,
    K_EXTRACT_P,
    K_ADD_ACC,
    K_CT_LINCOMB,
    K_CKKS_ENC_UNPACK,
    K_CKKS_FFT_1P,
    K_CKKS_FFT_P1,
    K_CKKS_FFT_P2,
    K_CKKS_ENC_PACK,
    K_CKKS_DEC_UNPACK,
    K_CKKS_DEC_PACK,
    K_ZERO_U32,
    K_WRITE_SUM,
    K_NUM
};

static const char *const kHomKernelNames[K_NUM] = {
    "hom_ntt_fwd_1pass",
    "hom_ntt_inv_1pass",
    "hom_ntt_fwd_p1",
    "hom_ntt_fwd_p2",
    "hom_ntt_inv_p1",
    "hom_ntt_inv_p2",
    "hom_bconv_u64_k",
    "hom_extract_top_k",
    "hom_rescale_prep_k",
    "hom_rescale_finish_k",
    "hom_tensor_k",
    "hom_copy_limbs_k",
    "hom_galois_perm_k",
    "hom_ks_acc_k",
    "hom_moddown_finish_k",
    "hom_extract_p_k",
    "hom_add_acc_k",
    "hom_ct_lincomb_k",
    "hom_ckks_enc_unpack_k",
    "hom_ckks_fft_1pass_k",
    "hom_ckks_fft_p1_k",
    "hom_ckks_fft_p2_k",
    "hom_ckks_enc_pack_k",
    "hom_ckks_dec_unpack_k",
    "hom_ckks_dec_pack_k",
    "hom_zero_u32_k",
    "hom_write_summary_k",
};

#define HOM_CTX_CACHE_SLOTS 16u
#define HOM_PLAN_CACHE_MAX 256u

typedef struct hom_plan_key {
    uint16_t sc;
    uint16_t dc;
    uint8_t has_slot;
    uint8_t src[32];
    uint8_t dst[64];
    uint8_t sl[64];
} hom_plan_key;

@interface BmHomCtxBufs : NSObject {
  @public
    hom_plan_key _plan_keys[HOM_PLAN_CACHE_MAX];
    uint32_t _plan_count;
}
@property(nonatomic, assign) uint64_t ctxId;
@property(nonatomic, assign) uint64_t lruTick;
@property(nonatomic, strong) id<MTLBuffer> meta;
@property(nonatomic, strong) id<MTLBuffer> twFwd;
@property(nonatomic, strong) id<MTLBuffer> twFwdSh;
@property(nonatomic, strong) id<MTLBuffer> twInv;
@property(nonatomic, strong) id<MTLBuffer> twInvSh;
@property(nonatomic, strong) id<MTLBuffer> resInv;
@property(nonatomic, strong) id<MTLBuffer> resInvSh;
@property(nonatomic, strong) id<MTLBuffer> rotQ;
@property(nonatomic, strong) id<MTLBuffer> twistRe;
@property(nonatomic, strong) id<MTLBuffer> twistIm;
@property(nonatomic, strong) id<MTLBuffer> fftRe;
@property(nonatomic, strong) id<MTLBuffer> fftIm;
@property(nonatomic, strong) id<MTLBuffer> planBuf;
@end

@implementation BmHomCtxBufs
@end

typedef struct hom_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_NUM];
    BmHomCtxBufs *ctx_lru[HOM_CTX_CACHE_SLOTS];
    uint64_t lru_clock;
    struct hom_gpu_cache *next;
} hom_gpu_cache;

static pthread_mutex_t g_hom_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static hom_gpu_cache *g_hom_cache_head = NULL;

static void free_hom_gpu_cache(hom_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_NUM; i++) c->pso[i] = nil;
    for (uint32_t i = 0u; i < HOM_CTX_CACHE_SLOTS; i++) c->ctx_lru[i] = nil;
    c->lib = nil;
    c->dev = nil;
    free(c);
}

static hom_gpu_cache *get_hom_gpu_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_hom_cache_lock);
    for (hom_gpu_cache *c = g_hom_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_hom_cache_lock);
            return c;
        }
    }
    NSMutableString *src = [[NSMutableString alloc] init];
    [src appendFormat:@"%s%s%s", kHomMslPart1, kHomMslPart2, kHomMslPart3];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_hom_cache_lock);
        return NULL;
    }
    hom_gpu_cache *c = (hom_gpu_cache *)calloc(1u, sizeof(hom_gpu_cache));
    if (c == NULL) {
        set_msg(msg, msz, "out of memory allocating HE GPU cache");
        pthread_mutex_unlock(&g_hom_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    // Pre-build core utility PSOs; clean up via free_hom_gpu_cache on failure.
    const int core_k[2] = {K_ZERO_U32, K_WRITE_SUM};
    for (int i = 0; i < 2; i++) {
        id<MTLFunction> fn =
            [lib newFunctionWithName:@(kHomKernelNames[core_k[i]])];
        id<MTLComputePipelineState> pso =
            (fn != nil) ? [dev newComputePipelineStateWithFunction:fn
                                                             error:&err]
                        : nil;
        if (pso == nil) {
            free_hom_gpu_cache(c);
            set_msg(msg, msz, "failed to create core HE compute pipelines");
            pthread_mutex_unlock(&g_hom_cache_lock);
            return NULL;
        }
        c->pso[core_k[i]] = pso;
    }
    c->next = g_hom_cache_head;
    g_hom_cache_head = c;
    pthread_mutex_unlock(&g_hom_cache_lock);
    return c;
}

static id<MTLComputePipelineState> hom_pso(hom_gpu_cache *c, int k)
{
    pthread_mutex_lock(&g_hom_cache_lock);
    id<MTLComputePipelineState> pso = c->pso[k];
    if (pso == nil) {
        id<MTLFunction> fn = [c->lib newFunctionWithName:@(kHomKernelNames[k])];
        if (fn != nil) {
            NSError *err = nil;
            pso = [c->dev newComputePipelineStateWithFunction:fn error:&err];
            c->pso[k] = pso;
        }
    }
    pthread_mutex_unlock(&g_hom_cache_lock);
    return pso;
}

static inline int pso_fits(hom_gpu_cache *c, int k, uint32_t tg)
{
    id<MTLComputePipelineState> pso = hom_pso(c, k);
    return pso != nil && pso.maxTotalThreadsPerThreadgroup >= tg &&
           pso.threadExecutionWidth == 32u;
}

static BmHomCtxBufs *get_ctx_bufs(hom_gpu_cache *c, const bm_hom_context *hom)
{
    const uint64_t cid = bm_hom_ctx_id(hom);
    pthread_mutex_lock(&g_hom_cache_lock);
    for (uint32_t i = 0u; i < HOM_CTX_CACHE_SLOTS; i++) {
        BmHomCtxBufs *e = c->ctx_lru[i];
        if (e != nil && e.ctxId == cid) {
            e.lruTick = ++c->lru_clock;
            pthread_mutex_unlock(&g_hom_cache_lock);
            return e;
        }
    }
    pthread_mutex_unlock(&g_hom_cache_lock);

    // Build device buffers outside cache lock
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t S = N >> 1;
    const uint32_t L = bm_hom_context_q_count(hom);
    const uint32_t K = bm_hom_context_p_count(hom);
    const uint32_t M = L + K;
    id<MTLDevice> dev = c->dev;

    BmHomCtxBufs *b = [[BmHomCtxBufs alloc] init];
    b.ctxId = cid;
    b.meta = [dev newBufferWithLength:(size_t)M * sizeof(HomPrimeMeta)
                              options:MTLResourceStorageModeShared];
    const size_t tw_b = (size_t)M * N * sizeof(uint64_t);
    b.twFwd = [dev newBufferWithBytes:bm_hom_ctx_tw_fwd(hom)
                               length:tw_b
                              options:MTLResourceStorageModeShared];
    b.twFwdSh = [dev newBufferWithBytes:bm_hom_ctx_tw_fwd_sh(hom)
                                 length:tw_b
                                options:MTLResourceStorageModeShared];
    b.twInv = [dev newBufferWithBytes:bm_hom_ctx_tw_inv(hom)
                               length:tw_b
                              options:MTLResourceStorageModeShared];
    b.twInvSh = [dev newBufferWithBytes:bm_hom_ctx_tw_inv_sh(hom)
                                 length:tw_b
                                options:MTLResourceStorageModeShared];
    const size_t ri_b = (size_t)L * L * sizeof(uint64_t);
    b.resInv = [dev newBufferWithBytes:bm_hom_ctx_rescale_inv(hom)
                                length:ri_b
                               options:MTLResourceStorageModeShared];
    b.resInvSh = [dev newBufferWithBytes:bm_hom_ctx_rescale_inv_sh(hom)
                                  length:ri_b
                                 options:MTLResourceStorageModeShared];
    b.rotQ = [dev newBufferWithBytes:bm_hom_ctx_rot_q(hom)
                              length:(size_t)S * sizeof(uint32_t)
                             options:MTLResourceStorageModeShared];
    const size_t f3_b = (size_t)S * sizeof(HomF3);
    b.twistRe = [dev newBufferWithLength:f3_b
                                 options:MTLResourceStorageModeShared];
    b.twistIm = [dev newBufferWithLength:f3_b
                                 options:MTLResourceStorageModeShared];
    b.fftRe = [dev newBufferWithLength:f3_b
                               options:MTLResourceStorageModeShared];
    b.fftIm = [dev newBufferWithLength:f3_b
                               options:MTLResourceStorageModeShared];
    b.planBuf = [dev newBufferWithLength:(size_t)HOM_PLAN_CACHE_MAX *
                                         sizeof(HomBConvDevPlan)
                                 options:MTLResourceStorageModeShared];
    if (!b.meta || !b.twFwd || !b.twFwdSh || !b.twInv || !b.twInvSh ||
        !b.resInv || !b.resInvSh || !b.rotQ || !b.twistRe || !b.twistIm ||
        !b.fftRe || !b.fftIm || !b.planBuf) {
        return nil;
    }

    HomPrimeMeta *pm = (HomPrimeMeta *)b.meta.contents;
    const uint64_t *primes = bm_hom_ctx_primes(hom);
    const uint64_t *mu = bm_hom_ctx_mu(hom);
    const uint32_t *sm1 = bm_hom_ctx_sm1(hom);
    const uint32_t *shhi = bm_hom_ctx_shhi(hom);
    const uint64_t *r64 = bm_hom_ctx_r64(hom);
    const uint64_t *r64sh = bm_hom_ctx_r64sh(hom);
    const uint64_t *frac63 = bm_hom_ctx_frac63(hom);
    const uint32_t *qlz = bm_hom_ctx_qlz(hom);
    const uint64_t *ninv = bm_hom_ctx_ninv(hom);
    const uint64_t *ninvsh = bm_hom_ctx_ninvsh(hom);
    const uint64_t *ninvp = bm_hom_ctx_ninvpsi(hom);
    const uint64_t *ninvpsh = bm_hom_ctx_ninvpsish(hom);
    const uint64_t *pinvq = bm_hom_ctx_p_inv_q(hom);
    const uint64_t *pinvqsh = bm_hom_ctx_p_inv_q_sh(hom);
    for (uint32_t m = 0u; m < M; m++) {
        pm[m].q = primes[m];
        pm[m].mu = mu[m];
        pm[m].r64 = r64[m];
        pm[m].r64_sh = r64sh[m];
        pm[m].frac63 = frac63[m];
        pm[m].n_inv = ninv[m];
        pm[m].n_inv_sh = ninvsh[m];
        pm[m].n_inv_psi = ninvp[m];
        pm[m].n_inv_psi_sh = ninvpsh[m];
        pm[m].p_inv_q = (m < L) ? pinvq[m] : 0ull;
        pm[m].p_inv_q_sh = (m < L) ? pinvqsh[m] : 0ull;
        pm[m].s_m1 = sm1[m];
        pm[m].sh_hi = shhi[m];
        pm[m].q_lz = qlz[m];
        pm[m].pad0 = 0u;
    }
    HomF3 *tr = (HomF3 *)b.twistRe.contents;
    HomF3 *ti = (HomF3 *)b.twistIm.contents;
    HomF3 *fr = (HomF3 *)b.fftRe.contents;
    HomF3 *fi = (HomF3 *)b.fftIm.contents;
    const double *dtr = bm_hom_ctx_twist_re(hom);
    const double *dti = bm_hom_ctx_twist_im(hom);
    const double *dfr = bm_hom_ctx_fft_re(hom);
    const double *dfi = bm_hom_ctx_fft_im(hom);
    for (uint32_t k = 0u; k < S; k++) {
        tr[k] = f64_to_hom_f3(dtr[k]);
        ti[k] = f64_to_hom_f3(dti[k]);
        fr[k] = f64_to_hom_f3(dfr[k]);
        fi[k] = f64_to_hom_f3(dfi[k]);
    }

    pthread_mutex_lock(&g_hom_cache_lock);
    uint32_t victim = 0u;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0u; i < HOM_CTX_CACHE_SLOTS; i++) {
        BmHomCtxBufs *e = c->ctx_lru[i];
        if (e != nil && e.ctxId == cid) {
            e.lruTick = ++c->lru_clock;
            pthread_mutex_unlock(&g_hom_cache_lock);
            return e;
        }
        if (e == nil) {
            victim = i;
            oldest = 0ull;
        } else if (e.lruTick < oldest) {
            oldest = e.lruTick;
            victim = i;
        }
    }
    b.lruTick = ++c->lru_clock;
    c->ctx_lru[victim] = b;
    pthread_mutex_unlock(&g_hom_cache_lock);
    return b;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

enum {
    SC_NTT_MID = 0,
    SC_TOP,
    SC_T0,
    SC_T1,
    SC_T2,
    SC_COEFF,
    SC_WDIGITS,
    SC_ACC0,
    SC_ACC1,
    SC_PBUF,
    SC_HAT,
    SC_TMP_CT,
    SC_TMP_CT2,
    SC_EP_T1,
    SC_EP_T2,
    SC_EP_T3,
    SC_EP_T4,
    SC_EP_T8,
    SC_EP_T16,
    SC_EP_LEAVES,
    SC_EP_P4,
    SC_EP_P8,
    SC_BSGS_BABY,
    SC_BSGS_INNER,
    SC_BSGS_GIANT,
    SC_FFT_RE,
    SC_FFT_IM,
    SC_CTL,
    SC_PRIV_COUNT
};

enum {
    SH_STAT = 0,
    SH_PLANS = 1,
    SH_GINV = 2,
    SH_ACC0_CPU = 3,
    SH_ACC1_CPU = 4,
    SH_HOISTED = 5,
    SH_BABY = 6,
    SH_GIANT = 7,
    SH_COUNT = 8
};

typedef struct hom_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} hom_need;

@interface BmHomScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmHomScratch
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

#define HOM_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)

static int sc_prepare(BmHomScratch *sc, id<MTLDevice> dev, const hom_need *need)
{
    size_t total_need = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need->priv[i] > (size_t)UINT32_MAX) return 0;
        if (need->priv[i] > HOM_SCRATCH_MAX_TOTAL - total_need) return 0;
        total_need += need->priv[i];
    }
    for (int i = 0; i < SH_COUNT; i++) {
        if (need->sh[i] > (size_t)UINT32_MAX) return 0;
        if (need->sh[i] > HOM_SCRATCH_MAX_TOTAL - total_need) return 0;
        total_need += need->sh[i];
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

@interface BmHomScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmHomScratch *> *_slots;
}
- (BmHomScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmHomScratch *)sc;
@end

@implementation BmHomScratchPool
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
- (BmHomScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmHomScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmHomScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmHomScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0ull;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmHomScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    [_slots addObject:sc];
    NSUInteger i = 0u;
    while (_slots.count > HOM_POOL_KEEP && i < _slots.count) {
        BmHomScratch *cand = _slots[i];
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
// Engine Lifecycle & Shape-Keyed Adaptive HETERO Calibration
// ---------------------------------------------------------------------------

enum {
    HOP_NTT_FWD = 0,
    HOP_NTT_INV = 1,
    HOP_BCONV = 2,
    HOP_RESCALE = 3,
    HOP_MUL_RELIN = 4,
    HOP_ROTATE = 5,
    HOP_CKKS_ENC = 6,
    HOP_CKKS_DEC = 7,
    HOP_EVAL_POLY = 8,
    HOP_BSGS = 9,
    HOP_COUNT = 10
};

typedef struct hom_hetero_state {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    // For single-item collaborative split vs pure GPU 1-CB
    double split_wall_ns;
    double gpu_wall_ns;
    uint32_t use_gpu_only;
} hom_hetero_state;

struct bm_gpu_hom {
    bm_hom_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    hom_gpu_cache *cache;
    BmHomScratch *sync_scratch;
    BmHomScratchPool *encode_pool;
    float user_split_frac;
    hom_hetero_state hetero[HOP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_hom_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static hom_gpu_cache *lazy_cache_build(bm_gpu_hom *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    hom_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_hom_build_lock);
    if (c->cache == NULL) {
        hom_gpu_cache *built = get_hom_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    hom_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_hom_build_lock);
    return out;
}

static hom_gpu_cache *lazy_cache_get(const bm_gpu_hom *ctx_in)
{
    return lazy_cache_build((bm_gpu_hom *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_hom *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + HOM_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_hom *eng, id<MTLCommandBuffer> cb,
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

static void hom_update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * HOM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = HOM_HETERO_RATE_ALPHA * cur +
                (1.0 - HOM_HETERO_RATE_ALPHA) * (*slot);
    }
}

static void hom_update_launch(double *slot, uint64_t ns)
{
    if (ns > HOM_HETERO_OH_CAP_NS) ns = HOM_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_hom *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const hom_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < HOM_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_hom *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    hom_hetero_state *tr = &eng->hetero[op];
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
                tr->gpu_frac = HOM_HETERO_MIN_FRAC;
                return HOM_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < HOM_HETERO_MIN_FRAC) f = HOM_HETERO_MIN_FRAC;
        if (f > HOM_HETERO_MAX_FRAC) f = HOM_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= HOM_HETERO_HYSTERESIS) tr->gpu_frac = f;
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static void hetero_record(bm_gpu_hom *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    hom_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        hom_update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        hom_update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) hom_update_launch(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = ((tr->calls & (HOM_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
}

static void hetero_tick_cpu_fallback(bm_gpu_hom *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return;
    hom_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->recal = ((tr->calls & (HOM_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
}

static void hetero_collab_tick(hom_hetero_state *tr, double dt, int is_split,
                               int measured)
{
    if (measured) {
        if (is_split) {
            tr->split_wall_ns = (tr->split_wall_ns <= 0.0)
                                    ? dt
                                    : 0.5 * dt + 0.5 * tr->split_wall_ns;
        } else {
            tr->gpu_wall_ns = (tr->gpu_wall_ns <= 0.0)
                                  ? dt
                                  : 0.5 * dt + 0.5 * tr->gpu_wall_ns;
        }
    }
    tr->calls++;
    if (tr->recal > 0u) {
        tr->recal--;
    } else if ((tr->calls & (HOM_HETERO_WINDOW - 1u)) == 0u) {
        tr->recal = 2u;
    }
    if (tr->split_wall_ns > 0.0 && tr->gpu_wall_ns > 0.0) {
        tr->use_gpu_only =
            (tr->gpu_wall_ns < tr->split_wall_ns * 0.98) ? 1u : 0u;
    }
}

// Strict 128-byte cache-line-disjoint split count in [1, batch - 1].
static uint32_t align_hetero_split(uint32_t batch, double frac, size_t off0,
                                   uint64_t row_bytes)
{
    if (batch < 2u || row_bytes == 0ull) return 0u;
    const uint64_t step = cacheline_step_u64(row_bytes);
    uint64_t rem = UINT64_MAX;
    for (uint64_t r = 0ull; r < step; r++) {
        if (((off0 + r * row_bytes) & 127ull) == 0ull) {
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

static bm_hom_mode resolve_mode(bm_gpu_hom *eng, int any_priv, uint64_t work,
                                uint64_t min_gpu_work)
{
    if (eng->mode == BM_HOM_CPU) return BM_HOM_CPU;
    if (eng->mode == BM_HOM_GPU) return BM_HOM_GPU;
    if (eng->mode == BM_HOM_HETERO) return BM_HOM_HETERO;
    if (any_priv) return BM_HOM_GPU;
    if (work < min_gpu_work) return BM_HOM_CPU;
    return BM_HOM_GPU;
}

bm_status bm_gpu_hom_create(void *device, void *queue, bm_hom_mode mode,
                            bm_gpu_hom **out, char *message,
                            size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_hom_create args");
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
        BmHomScratch *sync_sc = [[BmHomScratch alloc] init];
        BmHomScratchPool *pool = [[BmHomScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_hom *eng = (bm_gpu_hom *)calloc(1u, sizeof(bm_gpu_hom));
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
    if (mode != BM_HOM_CPU && mode != BM_HOM_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_hom_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_hom_free(bm_gpu_hom *ctx)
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

bm_status bm_gpu_hom_set_split(bm_gpu_hom *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_RANGE;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Host Parameter Structs (Matching MSL Layouts Verbatim)
// ---------------------------------------------------------------------------

typedef struct HomNttP {
    uint32_t N, lg_n, M1, M2, k1, k2;
    uint32_t total_polys, limb_count, limb_start;
    uint32_t in_off_w, out_off_w, flags;
    uint32_t use_map, pad0, pad1, pad2;
    uint32_t map[64];
} HomNttP;

typedef struct HomBConvP {
    uint32_t N, batch, mode, in_off_w;
    uint32_t out_off_w, in_stride_limbs, out_stride_limbs;
    uint32_t src_limb_off, use_dst_slot, pad0, pad1, pad2;
} HomBConvP;

typedef struct HomExtractTopP {
    uint32_t N, batch, level, in_off_w;
} HomExtractTopP;

typedef struct HomRescaleP {
    uint32_t N, batch, level, centered;
    uint32_t in_off_w, out_off_w, q_count, pad;
} HomRescaleP;

typedef struct HomTensorP {
    uint32_t N, batch, level, a_off_w, b_off_w, pad;
} HomTensorP;

typedef struct HomCopyLimbP {
    uint32_t N, batch, src_stride_l, dst_stride_l;
    uint32_t src_l0, dst_l0, cnt, reduce_flag;
    uint32_t in_off_w, out_off_w, pad0, pad1;
} HomCopyLimbP;

typedef struct HomGaloisP {
    uint32_t N, lg_n, batch, level;
    uint32_t g, in_off_w, out_off_w, poly_count;
    uint32_t in_stride_p, out_stride_p, in_p0, out_p0;
    uint32_t use_g_table, src_broadcast, pad0, pad1;
    uint32_t g_table[64];
} HomGaloisP;

typedef struct HomKsAccP {
    uint32_t N, lg_n, batch, level;
    uint32_t q_full, k_cnt, d_start, d_cnt;
    uint32_t dnum_full, evk_off_w, hoisted_mode, pad0;
    uint32_t g_table[64];
} HomKsAccP;

typedef struct HomModDownFinP {
    uint32_t N, batch, level, active_m;
    uint32_t has_add, out_off_w, out_stride_p, out_p;
    uint32_t add_off_w, pad0, pad1, pad2;
} HomModDownFinP;

typedef struct HomExtractPP {
    uint32_t N, batch, level, k_cnt;
} HomExtractPP;

typedef struct HomAddAccP {
    uint32_t N, level, q_full, k_cnt;
} HomAddAccP;

typedef struct HomLinCombP {
    uint32_t N, batch, level, mode;
    uint32_t src0_l, src1_l, src2_l, dst_l;
    uint32_t src0_off_w, src1_off_w, src2_off_w, dst_off_w;
    uint32_t n1, diag_count, n2, pad0;
    uint64_t k0[32], k1[32], k2[32], k3[32];
} HomLinCombP;

typedef struct HomCkksP {
    uint32_t N, S, lg_s, batch, level;
    uint32_t M1, M2, k1, k2;
    uint32_t in_off_w, out_off_w;
    int32_t fft_sign;
    int32_t scale_exp;
    uint32_t pad0, pad1, pad2;
    HomF3 scale_f3;
    HomF3 inv_scale_f3;
    HomF3 inv_s_f3;
} HomCkksP;
_Static_assert(sizeof(HomCkksP) == 112u, "HomCkksP layout mismatch");

typedef struct HomZeroP {
    uint32_t n, off;
} HomZeroP;

typedef struct HomSumP {
    uint32_t items, out_level, status_from_ctl, ops;
    uint32_t sum_off, has_sum, pad0, pad1;
} HomSumP;

static void hom_ntt_2pass_dims(uint32_t N, uint32_t *M1, uint32_t *M2,
                               uint32_t *k1, uint32_t *k2)
{
    const uint32_t lg = (uint32_t)__builtin_ctz(N);
    const uint32_t a = lg >> 1;
    const uint32_t b = lg - a;
    *k1 = a;
    *k2 = b;
    *M1 = 1u << a;
    *M2 = 1u << b;
}

static void hom_fft_2pass_dims(uint32_t S, uint32_t *M1, uint32_t *M2,
                               uint32_t *k1, uint32_t *k2)
{
    const uint32_t lg = (uint32_t)__builtin_ctz(S);
    const uint32_t a = lg >> 1;
    const uint32_t b = lg - a;
    *k1 = a;
    *k2 = b;
    *M1 = 1u << a;
    *M2 = 1u << b;
}

static void fill_dev_bconv_plan(const hom_bconv_plan *src,
                                const uint32_t *dst_slot, HomBConvDevPlan *dst)
{
    memset(dst, 0, sizeof *dst);
    dst->src_count = src->src_count;
    dst->dst_count = src->dst_count;
    for (uint32_t j = 0u; j < src->src_count; j++) {
        dst->src_sm1[j] = src->src_sm1[j];
        dst->src_lz[j] = src->src_lz[j];
        dst->src_q[j] = src->src_q[j];
        dst->src_mu[j] = src->src_mu[j];
        dst->src_frac[j] = src->src_frac[j];
        dst->qhat_inv[j] = src->qhat_inv[j];
        dst->qhat_inv_sh[j] = src->qhat_inv_sh[j];
    }
    for (uint32_t k = 0u; k < src->dst_count; k++) {
        dst->dst_sm1[k] = src->dst_sm1[k];
        dst->dst_shhi[k] = src->dst_shhi[k];
        dst->dst_slot[k] = (dst_slot != NULL) ? dst_slot[k] : k;
        dst->dst_p[k] = src->dst_p[k];
        dst->dst_mu[k] = src->dst_mu[k];
        dst->dst_r64[k] = src->dst_r64[k];
        dst->dst_r64_sh[k] = src->dst_r64_sh[k];
        dst->q_prod_mod_dst[k] = src->q_prod_mod_dst[k];
    }
    memcpy(dst->m_mat, src->m_mat,
           (size_t)src->src_count * src->dst_count * sizeof(uint64_t));
    memcpy(dst->g_inv, src->g_inv,
           (size_t)src->src_count * src->src_count * sizeof(uint64_t));
}

// ---------------------------------------------------------------------------
// Internal Single-CB Metal Encoders
// ---------------------------------------------------------------------------

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, hom_gpu_cache *c,
                         id<MTLBuffer> buf, uint32_t off_w, uint32_t n)
{
    if (n == 0u) return;
    HomZeroP p = {n, off_w};
    const uint32_t tg = n < 256u ? n : 256u;
    [enc setComputePipelineState:hom_pso(c, K_ZERO_U32)];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBytes:&p length:sizeof p atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, tg), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static void enc_write_summary(id<MTLComputeCommandEncoder> enc,
                              hom_gpu_cache *c, id<MTLBuffer> ctl,
                              id<MTLBuffer> sum_buf, uint32_t sum_off_w,
                              id<MTLBuffer> sh_stat, uint32_t items,
                              uint32_t out_level, uint32_t status_from_ctl,
                              uint32_t ops, uint32_t has_sum)
{
    HomSumP p = {items, out_level, status_from_ctl, ops, sum_off_w, has_sum,
                 0u,    0u};
    [enc setComputePipelineState:hom_pso(c, K_WRITE_SUM)];
    [enc setBuffer:ctl offset:0 atIndex:0];
    [enc setBuffer:(has_sum != 0u ? sum_buf : sh_stat) offset:0 atIndex:1];
    [enc setBuffer:sh_stat offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

static void enc_ntt_into(id<MTLComputeCommandEncoder> enc, hom_gpu_cache *c,
                         BmHomCtxBufs *cbufs, BmHomScratch *sc,
                         const bm_hom_context *hom, id<MTLBuffer> in_b,
                         uint32_t in_off_w, id<MTLBuffer> out_b,
                         uint32_t out_off_w, uint32_t total_polys,
                         uint32_t limb_start, uint32_t limb_count,
                         const uint32_t *prime_map, int inverse, uint32_t flags)
{
    if (total_polys == 0u || limb_count == 0u) return;
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t lg_n = bm_hom_ctx_lg_n(hom);
    HomNttP p;
    memset(&p, 0, sizeof p);
    p.N = N;
    p.lg_n = lg_n;
    p.total_polys = total_polys;
    p.limb_count = limb_count;
    p.limb_start = limb_start;
    p.in_off_w = in_off_w;
    p.out_off_w = out_off_w;
    p.flags = flags;
    if (prime_map != NULL) {
        p.use_map = 1u;
        for (uint32_t i = 0u; i < limb_count; i++) p.map[i] = prime_map[i];
    }
    id<MTLBuffer> tw = inverse ? cbufs.twInv : cbufs.twFwd;
    id<MTLBuffer> tws = inverse ? cbufs.twInvSh : cbufs.twFwdSh;

    const int use_1p =
        (N <= 2048u && (size_t)N * 8u <= c->dev.maxThreadgroupMemoryLength);
    if (use_1p) {
        id<MTLComputePipelineState> pso =
            hom_pso(c, inverse ? K_NTT_INV_1P : K_NTT_FWD_1P);
        const uint32_t tg = 256u;
        p.pad0 = tg;
        [enc setComputePipelineState:pso];
        [enc setBuffer:in_b offset:0 atIndex:0];
        [enc setBuffer:out_b offset:0 atIndex:1];
        [enc setBuffer:tw offset:0 atIndex:2];
        [enc setBuffer:tws offset:0 atIndex:3];
        [enc setBuffer:cbufs.meta offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc setThreadgroupMemoryLength:(size_t)N * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(total_polys, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        return;
    }

    uint32_t M1 = 0u, M2 = 0u, k1 = 0u, k2 = 0u;
    hom_ntt_2pass_dims(N, &M1, &M2, &k1, &k2);
    p.M1 = M1;
    p.M2 = M2;
    p.k1 = k1;
    p.k2 = k2;
    const uint32_t tc_sz = (M1 <= 128u) ? 16u : 8u;
    const uint32_t pack = 1024u / M2;
    const size_t p1_sm_b = (size_t)M1 * tc_sz * 8u;

    if (!inverse) {
        // Pass 1: in_b -> SC_NTT_MID
        HomNttP p1 = p;
        p1.out_off_w = 0u;
        [enc setComputePipelineState:hom_pso(c, K_NTT_FWD_P1)];
        [enc setBuffer:in_b offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_NTT_MID] offset:0 atIndex:1];
        [enc setBuffer:tw offset:0 atIndex:2];
        [enc setBuffer:tws offset:0 atIndex:3];
        [enc setBuffer:cbufs.meta offset:0 atIndex:4];
        [enc setBytes:&p1 length:sizeof p1 atIndex:5];
        [enc setThreadgroupMemoryLength:p1_sm_b atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(M2 / tc_sz, total_polys, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Pass 2: SC_NTT_MID -> out_b
        HomNttP p2 = p;
        p2.in_off_w = 0u;
        [enc setComputePipelineState:hom_pso(c, K_NTT_FWD_P2)];
        [enc setBuffer:sc->_priv[SC_NTT_MID] offset:0 atIndex:0];
        [enc setBuffer:out_b offset:0 atIndex:1];
        [enc setBuffer:tw offset:0 atIndex:2];
        [enc setBuffer:tws offset:0 atIndex:3];
        [enc setBuffer:cbufs.meta offset:0 atIndex:4];
        [enc setBytes:&p2 length:sizeof p2 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M1 / pack, total_polys, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        // Pass 1: in_b -> SC_NTT_MID
        HomNttP p1 = p;
        p1.out_off_w = 0u;
        [enc setComputePipelineState:hom_pso(c, K_NTT_INV_P1)];
        [enc setBuffer:in_b offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_NTT_MID] offset:0 atIndex:1];
        [enc setBuffer:tw offset:0 atIndex:2];
        [enc setBuffer:tws offset:0 atIndex:3];
        [enc setBuffer:cbufs.meta offset:0 atIndex:4];
        [enc setBytes:&p1 length:sizeof p1 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M1 / pack, total_polys, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Pass 2: SC_NTT_MID -> out_b
        HomNttP p2 = p;
        p2.in_off_w = 0u;
        [enc setComputePipelineState:hom_pso(c, K_NTT_INV_P2)];
        [enc setBuffer:sc->_priv[SC_NTT_MID] offset:0 atIndex:0];
        [enc setBuffer:out_b offset:0 atIndex:1];
        [enc setBuffer:tw offset:0 atIndex:2];
        [enc setBuffer:tws offset:0 atIndex:3];
        [enc setBuffer:cbufs.meta offset:0 atIndex:4];
        [enc setBytes:&p2 length:sizeof p2 atIndex:5];
        [enc setThreadgroupMemoryLength:p1_sm_b atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(M2 / tc_sz, total_polys, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void enc_bconv_indexed(id<MTLComputeCommandEncoder> enc,
                              hom_gpu_cache *c, BmHomCtxBufs *cbufs,
                              BmHomScratch *sc, const bm_hom_context *hom,
                              id<MTLBuffer> in_b, uint32_t in_off_w,
                              uint32_t in_stride_limbs, uint32_t src_limb_off,
                              id<MTLBuffer> out_b, uint32_t out_off_w,
                              uint32_t out_stride_limbs, uint32_t batch,
                              const uint32_t *src_idx, uint32_t src_count,
                              const uint32_t *dst_idx, const uint32_t *dst_slot,
                              uint32_t dst_count, uint32_t mode,
                              uint32_t *plan_cursor)
{
    if (batch == 0u || src_count == 0u || dst_count == 0u) return;

    // Look up or populate immutable cached HomBConvDevPlan in pre-allocated cbufs.planBuf
    id<MTLBuffer> plan_buf = nil;
    size_t plan_off = 0u;
    if (cbufs != nil && cbufs.planBuf != nil) {
        hom_plan_key key;
        memset(&key, 0, sizeof key);
        key.sc = (uint16_t)src_count;
        key.dc = (uint16_t)dst_count;
        key.has_slot = (dst_slot != NULL) ? 1u : 0u;
        for (uint32_t i = 0u; i < src_count; i++) key.src[i] = (uint8_t)src_idx[i];
        for (uint32_t k = 0u; k < dst_count; k++) {
            key.dst[k] = (uint8_t)dst_idx[k];
            if (dst_slot != NULL) key.sl[k] = (uint8_t)dst_slot[k];
        }
        int found = -1;
        pthread_mutex_lock(&g_hom_cache_lock);
        for (uint32_t i = 0u; i < cbufs->_plan_count; i++) {
            if (memcmp(&cbufs->_plan_keys[i], &key, sizeof key) == 0) {
                found = (int)i;
                break;
            }
        }
        if (found >= 0) {
            plan_buf = cbufs.planBuf;
            plan_off = (size_t)found * sizeof(HomBConvDevPlan);
            pthread_mutex_unlock(&g_hom_cache_lock);
        } else {
            uint32_t cur_cnt = cbufs->_plan_count;
            pthread_mutex_unlock(&g_hom_cache_lock);
            if (cur_cnt < HOM_PLAN_CACHE_MAX) {
                hom_bconv_plan hp;
                bm_hom_init_bconv_indexed(hom, src_idx, src_count, dst_idx,
                                          dst_count, &hp);
                pthread_mutex_lock(&g_hom_cache_lock);
                for (uint32_t i = 0u; i < cbufs->_plan_count; i++) {
                    if (memcmp(&cbufs->_plan_keys[i], &key, sizeof key) == 0) {
                        found = (int)i;
                        break;
                    }
                }
                if (found >= 0) {
                    plan_buf = cbufs.planBuf;
                    plan_off = (size_t)found * sizeof(HomBConvDevPlan);
                } else if (cbufs->_plan_count < HOM_PLAN_CACHE_MAX) {
                    uint32_t idx = cbufs->_plan_count;
                    size_t off = (size_t)idx * sizeof(HomBConvDevPlan);
                    HomBConvDevPlan *dp =
                        (HomBConvDevPlan *)((uint8_t *)cbufs.planBuf.contents +
                                            off);
                    fill_dev_bconv_plan(&hp, dst_slot, dp);
                    cbufs->_plan_keys[idx] = key;
                    cbufs->_plan_count = idx + 1u;
                    plan_buf = cbufs.planBuf;
                    plan_off = off;
                }
                pthread_mutex_unlock(&g_hom_cache_lock);
            }
        }
    }
    if (plan_buf == nil) {
        hom_bconv_plan hp;
        bm_hom_init_bconv_indexed(hom, src_idx, src_count, dst_idx, dst_count,
                                  &hp);
        const uint32_t slot_id = (*plan_cursor)++;
        plan_off = (size_t)slot_id * sizeof(HomBConvDevPlan);
        HomBConvDevPlan *dp =
            (HomBConvDevPlan *)((uint8_t *)sc->_sh[SH_PLANS].contents +
                                plan_off);
        fill_dev_bconv_plan(&hp, dst_slot, dp);
        plan_buf = sc->_sh[SH_PLANS];
    }

    const uint32_t N = bm_hom_context_ring_dim(hom);
    id<MTLComputePipelineState> pso = hom_pso(c, K_BCONV);
    uint32_t tg =
        (src_count <= 12u && pso.maxTotalThreadsPerThreadgroup >= 128u) ? 128u
                                                                        : 64u;
    if ((size_t)src_count * tg * 8u > c->dev.maxThreadgroupMemoryLength) {
        tg = 64u;
    }
    HomBConvP p = {N,
                   batch,
                   mode,
                   in_off_w,
                   out_off_w,
                   in_stride_limbs,
                   out_stride_limbs,
                   src_limb_off,
                   dst_slot != NULL ? 1u : 0u,
                   tg,
                   0u,
                   0u};
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_b offset:0 atIndex:0];
    [enc setBuffer:out_b offset:0 atIndex:1];
    [enc setBuffer:plan_buf offset:plan_off atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc setThreadgroupMemoryLength:(size_t)src_count * tg * 8u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(N, tg), batch, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static void enc_rescale_into(id<MTLComputeCommandEncoder> enc, hom_gpu_cache *c,
                             BmHomCtxBufs *cbufs, BmHomScratch *sc,
                             const bm_hom_context *hom, id<MTLBuffer> in_b,
                             uint32_t in_off_w, id<MTLBuffer> out_b,
                             uint32_t out_off_w, uint32_t batch, uint32_t level,
                             int centered)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t out_l = level - 1u;
    // 1. Extract top limb (j = level - 1) into SC_TOP
    {
        HomExtractTopP ep = {N, batch, level, in_off_w};
        [enc setComputePipelineState:hom_pso(c, K_EXTRACT_TOP)];
        [enc setBuffer:in_b offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_TOP] offset:0 atIndex:1];
        [enc setBytes:&ep length:sizeof ep atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), batch, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 2. INTT top limb in-place on SC_TOP (with centered + (q_top-1)/2 fused!)
    enc_ntt_into(enc, c, cbufs, sc, hom, sc->_priv[SC_TOP], 0u,
                 sc->_priv[SC_TOP], 0u, batch, level - 1u, 1u, NULL, 1,
                 centered ? 1u : 0u);
    // 3. Expand SC_TOP mod q_j into out_b
    HomRescaleP rp = {N,        batch,    level,
                      centered ? 1u : 0u, in_off_w, out_off_w,
                      bm_hom_context_q_count(hom), 0u};
    {
        [enc setComputePipelineState:hom_pso(c, K_RESCALE_PREP)];
        [enc setBuffer:sc->_priv[SC_TOP] offset:0 atIndex:0];
        [enc setBuffer:out_b offset:0 atIndex:1];
        [enc setBuffer:cbufs.meta offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof rp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), out_l, batch)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 4. Forward NTT out_b across batch * out_l limbs
    enc_ntt_into(enc, c, cbufs, sc, hom, out_b, out_off_w, out_b, out_off_w,
                 batch * out_l, 0u, out_l, NULL, 0, 0u);
    // 5. Final combine: (in - out_ntt) * q_top^-1 mod q_j
    {
        [enc setComputePipelineState:hom_pso(c, K_RESCALE_FIN)];
        [enc setBuffer:in_b offset:0 atIndex:0];
        [enc setBuffer:out_b offset:0 atIndex:1];
        [enc setBuffer:cbufs.meta offset:0 atIndex:2];
        [enc setBuffer:cbufs.resInv offset:0 atIndex:3];
        [enc setBuffer:cbufs.resInvSh offset:0 atIndex:4];
        [enc setBytes:&rp length:sizeof rp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), out_l, batch)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

// ModUp digits [d_start, d_end) of `c_ntt` (batch * level * N) into `w_out`
// (batch * (d_end - d_start) * (level + K) * N).
static void enc_modup_digits(id<MTLComputeCommandEncoder> enc, hom_gpu_cache *c,
                             BmHomCtxBufs *cbufs, BmHomScratch *sc,
                             const bm_hom_context *hom, id<MTLBuffer> c_ntt,
                             uint32_t c_off_w, id<MTLBuffer> w_out,
                             uint32_t batch, uint32_t level, uint32_t d_start,
                             uint32_t d_end, uint32_t *plan_cursor)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t L_full = bm_hom_context_q_count(hom);
    const uint32_t K = bm_hom_context_p_count(hom);
    const uint32_t alpha = bm_hom_context_digit_size(hom);
    const uint32_t active_m = level + K;
    const uint32_t d_cnt = d_end - d_start;
    if (d_cnt == 0u) return;

    // 1. INTT all level limbs of c_ntt -> SC_COEFF (batch * level * N)
    enc_ntt_into(enc, c, cbufs, sc, hom, c_ntt, c_off_w, sc->_priv[SC_COEFF],
                 0u, batch * level, 0u, level, NULL, 1, 0u);

    // 2. For each digit d in [d_start, d_end), populate w_out at digit offset di
    for (uint32_t di = 0u; di < d_cnt; di++) {
        const uint32_t d = d_start + di;
        const uint32_t j0 = d * alpha;
        const uint32_t j1 = (j0 + alpha < level) ? (j0 + alpha) : level;
        const uint32_t src_cnt = j1 - j0;
        uint32_t src_idx[32], dst_idx[64], dst_slot[64];
        for (uint32_t i = 0u; i < src_cnt; i++) src_idx[i] = j0 + i;
        uint32_t dst_cnt = 0u;
        for (uint32_t j = 0u; j < level; j++) {
            if (j >= j0 && j < j1) continue;
            dst_idx[dst_cnt] = j;
            dst_slot[dst_cnt] = j;
            dst_cnt++;
        }
        for (uint32_t k = 0u; k < K; k++) {
            dst_idx[dst_cnt] = L_full + k;
            dst_slot[dst_cnt] = level + k;
            dst_cnt++;
        }
        // w_out layout: [b][di][slot][i] -> stride per batch = d_cnt * active_m
        const uint32_t digit_off_w = (uint32_t)((size_t)di * active_m * N * 2u);
        // Copy & reduce in-digit limbs from c_ntt -> w_out
        {
            HomCopyLimbP cp = {N,       batch, level, d_cnt * active_m,
                               j0,      j0,    src_cnt, 1u,
                               c_off_w, digit_off_w, 0u, 0u};
            [enc setComputePipelineState:hom_pso(c, K_COPY_LIMBS)];
            [enc setBuffer:c_ntt offset:0 atIndex:0];
            [enc setBuffer:w_out offset:0 atIndex:1];
            [enc setBuffer:cbufs.meta offset:0 atIndex:2];
            [enc setBytes:&cp length:sizeof cp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), src_cnt, batch)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (dst_cnt > 0u) {
            if (batch == 1u) {
                // Zero-copy fast path: BConv directly into w_out[di] at dst_slot
                // and run forward NTT in-place on contiguous Q-before, Q-after, P!
                enc_bconv_indexed(enc, c, cbufs, sc, hom, sc->_priv[SC_COEFF],
                                  0u, level, j0, w_out, digit_off_w, active_m,
                                  1u, src_idx, src_cnt, dst_idx, dst_slot,
                                  dst_cnt, 2u, plan_cursor);
                if (j0 > 0u) {
                    enc_ntt_into(enc, c, cbufs, sc, hom, w_out, digit_off_w,
                                 w_out, digit_off_w, j0, 0u, j0, NULL, 0, 0u);
                }
                if (j1 < level) {
                    const uint32_t off_a = digit_off_w + j1 * N * 2u;
                    enc_ntt_into(enc, c, cbufs, sc, hom, w_out, off_a, w_out,
                                 off_a, level - j1, j1, level - j1, NULL, 0, 0u);
                }
                if (K > 0u) {
                    const uint32_t off_p = digit_off_w + level * N * 2u;
                    enc_ntt_into(enc, c, cbufs, sc, hom, w_out, off_p, w_out,
                                 off_p, K, L_full, K, NULL, 0, 0u);
                }
            } else {
                // Batched path: BConv -> SC_TMP_CT2, 1 batched NTT, 1-3 batched copies
                enc_bconv_indexed(enc, c, cbufs, sc, hom, sc->_priv[SC_COEFF],
                                  0u, level, j0, sc->_priv[SC_TMP_CT2], 0u,
                                  dst_cnt, batch, src_idx, src_cnt, dst_idx,
                                  NULL, dst_cnt, 2u, plan_cursor);
                enc_ntt_into(enc, c, cbufs, sc, hom, sc->_priv[SC_TMP_CT2], 0u,
                             sc->_priv[SC_TMP_CT2], 0u, batch * dst_cnt, 0u,
                             dst_cnt, dst_idx, 0, 0u);
                if (j0 > 0u) {
                    HomCopyLimbP cp = {N,       batch, dst_cnt, d_cnt * active_m,
                                       0u,      0u,    j0,      0u,
                                       0u,      digit_off_w, 0u, 0u};
                    [enc setComputePipelineState:hom_pso(c, K_COPY_LIMBS)];
                    [enc setBuffer:sc->_priv[SC_TMP_CT2] offset:0 atIndex:0];
                    [enc setBuffer:w_out offset:0 atIndex:1];
                    [enc setBuffer:cbufs.meta offset:0 atIndex:2];
                    [enc setBytes:&cp length:sizeof cp atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), j0,
                                                         batch)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (j1 < level) {
                    const uint32_t cnt_a = level - j1;
                    HomCopyLimbP cp = {N,     batch, dst_cnt, d_cnt * active_m,
                                       j0,    j1,    cnt_a,   0u,
                                       0u,    digit_off_w, 0u, 0u};
                    [enc setComputePipelineState:hom_pso(c, K_COPY_LIMBS)];
                    [enc setBuffer:sc->_priv[SC_TMP_CT2] offset:0 atIndex:0];
                    [enc setBuffer:w_out offset:0 atIndex:1];
                    [enc setBuffer:cbufs.meta offset:0 atIndex:2];
                    [enc setBytes:&cp length:sizeof cp atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), cnt_a,
                                                         batch)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (K > 0u) {
                    HomCopyLimbP cp = {N,  batch, dst_cnt, d_cnt * active_m,
                                       level - src_cnt, level, K, 0u,
                                       0u, digit_off_w, 0u, 0u};
                    [enc setComputePipelineState:hom_pso(c, K_COPY_LIMBS)];
                    [enc setBuffer:sc->_priv[SC_TMP_CT2] offset:0 atIndex:0];
                    [enc setBuffer:w_out offset:0 atIndex:1];
                    [enc setBuffer:cbufs.meta offset:0 atIndex:2];
                    [enc setBytes:&cp length:sizeof cp atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), K,
                                                         batch)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }
    }
}

static void enc_moddown_poly(id<MTLComputeCommandEncoder> enc, hom_gpu_cache *c,
                             BmHomCtxBufs *cbufs, BmHomScratch *sc,
                             const bm_hom_context *hom, id<MTLBuffer> acc_b,
                             id<MTLBuffer> add_b, uint32_t add_off_w,
                             int has_add, id<MTLBuffer> out_b,
                             uint32_t out_off_w, uint32_t out_stride_p,
                             uint32_t out_p, uint32_t batch, uint32_t level,
                             uint32_t *plan_cursor)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t L_full = bm_hom_context_q_count(hom);
    const uint32_t K = bm_hom_context_p_count(hom);
    const uint32_t active_m = level + K;
    // 1. Extract P limbs from acc_b -> SC_PBUF (batch * K * N)
    {
        HomExtractPP ep = {N, batch, level, K};
        [enc setComputePipelineState:hom_pso(c, K_EXTRACT_P)];
        [enc setBuffer:acc_b offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_PBUF] offset:0 atIndex:1];
        [enc setBytes:&ep length:sizeof ep atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), K, batch)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 2. INTT K P-limbs in-place on SC_PBUF
    enc_ntt_into(enc, c, cbufs, sc, hom, sc->_priv[SC_PBUF], 0u,
                 sc->_priv[SC_PBUF], 0u, batch * K, L_full, K, NULL, 1, 0u);
    // 3. Exact centered FastBConv P -> Q[0..level-1] into SC_HAT (batch * level * N)
    uint32_t src_idx[32], dst_idx[32];
    for (uint32_t k = 0u; k < K; k++) src_idx[k] = L_full + k;
    for (uint32_t j = 0u; j < level; j++) dst_idx[j] = j;
    enc_bconv_indexed(enc, c, cbufs, sc, hom, sc->_priv[SC_PBUF], 0u, K, 0u,
                      sc->_priv[SC_HAT], 0u, level, batch, src_idx, K, dst_idx,
                      NULL, level, 2u, plan_cursor);
    // 4. Forward NTT SC_HAT across batch * level limbs
    enc_ntt_into(enc, c, cbufs, sc, hom, sc->_priv[SC_HAT], 0u,
                 sc->_priv[SC_HAT], 0u, batch * level, 0u, level, NULL, 0, 0u);
    // 5. Final combine: (acc - hat) * P^-1 (+ add_in) -> out_b
    {
        HomModDownFinP fp = {N,
                             batch,
                             level,
                             active_m,
                             has_add ? 1u : 0u,
                             out_off_w,
                             out_stride_p,
                             out_p,
                             add_off_w,
                             0u,
                             0u,
                             0u};
        [enc setComputePipelineState:hom_pso(c, K_MODDOWN_FIN)];
        [enc setBuffer:acc_b offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_HAT] offset:0 atIndex:1];
        [enc setBuffer:(has_add ? add_b : acc_b) offset:0 atIndex:2];
        [enc setBuffer:out_b offset:0 atIndex:3];
        [enc setBuffer:cbufs.meta offset:0 atIndex:4];
        [enc setBytes:&fp length:sizeof fp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), level, batch)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void enc_mul_relin_into(id<MTLComputeCommandEncoder> enc,
                               hom_gpu_cache *c, BmHomCtxBufs *cbufs,
                               BmHomScratch *sc, const bm_hom_context *hom,
                               id<MTLBuffer> ct_a, uint32_t a_off_w,
                               id<MTLBuffer> ct_b, uint32_t b_off_w,
                               id<MTLBuffer> evk_b, uint32_t evk_off_w,
                               id<MTLBuffer> ct_out, uint32_t out_off_w,
                               uint32_t batch, uint32_t level, uint32_t flags,
                               uint32_t *plan_cursor)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t L_full = bm_hom_context_q_count(hom);
    const uint32_t K = bm_hom_context_p_count(hom);
    const uint32_t alpha = bm_hom_context_digit_size(hom);
    const uint32_t active_dnum = (level + alpha - 1u) / alpha;
    const uint32_t active_m = level + K;
    const int do_res = (flags & BM_HOM_FLAG_RESCALE) != 0u;

    // 1. Tensor product: (t0, t1, t2) into SC_T0, SC_T1, SC_T2
    {
        HomTensorP tp = {N, batch, level, a_off_w, b_off_w, 0u};
        [enc setComputePipelineState:hom_pso(c, K_TENSOR)];
        [enc setBuffer:ct_a offset:0 atIndex:0];
        [enc setBuffer:ct_b offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_T0] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_T1] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_T2] offset:0 atIndex:4];
        [enc setBuffer:cbufs.meta offset:0 atIndex:5];
        [enc setBytes:&tp length:sizeof tp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), level, batch)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 2. ModUp t2 across active_dnum digits -> SC_WDIGITS
    enc_modup_digits(enc, c, cbufs, sc, hom, sc->_priv[SC_T2], 0u,
                     sc->_priv[SC_WDIGITS], batch, level, 0u, active_dnum,
                     plan_cursor);
    // 3. Fused Key-Switch inner product -> SC_ACC0, SC_ACC1
    {
        HomKsAccP kp;
        memset(&kp, 0, sizeof kp);
        kp.N = N;
        kp.lg_n = bm_hom_ctx_lg_n(hom);
        kp.batch = batch;
        kp.level = level;
        kp.q_full = L_full;
        kp.k_cnt = K;
        kp.d_start = 0u;
        kp.d_cnt = active_dnum;
        kp.dnum_full = bm_hom_context_dnum(hom);
        kp.evk_off_w = evk_off_w;
        kp.hoisted_mode = 0u;
        [enc setComputePipelineState:hom_pso(c, K_KS_ACC)];
        [enc setBuffer:sc->_priv[SC_WDIGITS] offset:0 atIndex:0];
        [enc setBuffer:evk_b offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_ACC0] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_ACC1] offset:0 atIndex:3];
        [enc setBuffer:cbufs.meta offset:0 atIndex:4];
        [enc setBytes:&kp length:sizeof kp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), active_m, batch)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 4. ModDown acc0 + t0 -> dst.c0, acc1 + t1 -> dst.c1 (+ optional Rescale)
    id<MTLBuffer> md_dst = do_res ? sc->_priv[SC_TMP_CT] : ct_out;
    const uint32_t md_off = do_res ? 0u : out_off_w;
    enc_moddown_poly(enc, c, cbufs, sc, hom, sc->_priv[SC_ACC0],
                     sc->_priv[SC_T0], 0u, 1, md_dst, md_off, 2u, 0u, batch,
                     level, plan_cursor);
    enc_moddown_poly(enc, c, cbufs, sc, hom, sc->_priv[SC_ACC1],
                     sc->_priv[SC_T1], 0u, 1, md_dst, md_off, 2u, 1u, batch,
                     level, plan_cursor);
    if (do_res) {
        const int cent = ((flags & BM_HOM_FLAG_CENTERED) != 0u) ? 1 : 0;
        enc_rescale_into(enc, c, cbufs, sc, hom, sc->_priv[SC_TMP_CT], 0u,
                         ct_out, out_off_w, batch * 2u, level, cent);
    }
}

static void enc_rotate_into(id<MTLComputeCommandEncoder> enc, hom_gpu_cache *c,
                            BmHomCtxBufs *cbufs, BmHomScratch *sc,
                            const bm_hom_context *hom, id<MTLBuffer> ct_in,
                            uint32_t in_off_w, id<MTLBuffer> evk_b,
                            uint32_t evk_off_w, id<MTLBuffer> ct_out,
                            uint32_t out_off_w, uint32_t batch, uint32_t level,
                            uint32_t galois_elt, uint32_t *plan_cursor)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t lg_n = bm_hom_ctx_lg_n(hom);
    if (galois_elt == 1u) {
        HomGaloisP gp;
        memset(&gp, 0, sizeof gp);
        gp.N = N;
        gp.lg_n = lg_n;
        gp.batch = batch;
        gp.level = level;
        gp.g = 1u;
        gp.in_off_w = in_off_w;
        gp.out_off_w = out_off_w;
        gp.poly_count = 2u;
        gp.in_stride_p = 2u;
        gp.out_stride_p = 2u;
        [enc setComputePipelineState:hom_pso(c, K_GALOIS_PERM)];
        [enc setBuffer:ct_in offset:0 atIndex:0];
        [enc setBuffer:ct_out offset:0 atIndex:1];
        [enc setBuffer:cbufs.meta offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof gp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), 2u * level, batch)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    const uint32_t L_full = bm_hom_context_q_count(hom);
    const uint32_t K = bm_hom_context_p_count(hom);
    const uint32_t alpha = bm_hom_context_digit_size(hom);
    const uint32_t active_dnum = (level + alpha - 1u) / alpha;
    const uint32_t active_m = level + K;

    // 1. Permute c0 -> SC_T0 and c1 -> SC_T1 in NTT domain
    {
        HomGaloisP gp;
        memset(&gp, 0, sizeof gp);
        gp.N = N;
        gp.lg_n = lg_n;
        gp.batch = batch;
        gp.level = level;
        gp.g = galois_elt;
        gp.in_off_w = in_off_w;
        gp.out_off_w = 0u;
        gp.poly_count = 1u;
        gp.in_stride_p = 2u;
        gp.out_stride_p = 1u;
        gp.in_p0 = 0u;
        gp.out_p0 = 0u;
        [enc setComputePipelineState:hom_pso(c, K_GALOIS_PERM)];
        [enc setBuffer:ct_in offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_T0] offset:0 atIndex:1];
        [enc setBuffer:cbufs.meta offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof gp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), level, batch)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        gp.in_p0 = 1u;
        [enc setBuffer:sc->_priv[SC_T1] offset:0 atIndex:1];
        [enc setBytes:&gp length:sizeof gp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), level, batch)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 2. ModUp SC_T1 -> SC_WDIGITS
    enc_modup_digits(enc, c, cbufs, sc, hom, sc->_priv[SC_T1], 0u,
                     sc->_priv[SC_WDIGITS], batch, level, 0u, active_dnum,
                     plan_cursor);
    // 3. Key-Switch inner product -> SC_ACC0, SC_ACC1
    {
        HomKsAccP kp;
        memset(&kp, 0, sizeof kp);
        kp.N = N;
        kp.lg_n = lg_n;
        kp.batch = batch;
        kp.level = level;
        kp.q_full = L_full;
        kp.k_cnt = K;
        kp.d_start = 0u;
        kp.d_cnt = active_dnum;
        kp.dnum_full = bm_hom_context_dnum(hom);
        kp.evk_off_w = evk_off_w;
        [enc setComputePipelineState:hom_pso(c, K_KS_ACC)];
        [enc setBuffer:sc->_priv[SC_WDIGITS] offset:0 atIndex:0];
        [enc setBuffer:evk_b offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_ACC0] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_ACC1] offset:0 atIndex:3];
        [enc setBuffer:cbufs.meta offset:0 atIndex:4];
        [enc setBytes:&kp length:sizeof kp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), active_m, batch)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 4. ModDown acc0 + c0_rot -> ct_out.c0, acc1 -> ct_out.c1
    enc_moddown_poly(enc, c, cbufs, sc, hom, sc->_priv[SC_ACC0],
                     sc->_priv[SC_T0], 0u, 1, ct_out, out_off_w, 2u, 0u, batch,
                     level, plan_cursor);
    enc_moddown_poly(enc, c, cbufs, sc, hom, sc->_priv[SC_ACC1], nil, 0u, 0,
                     ct_out, out_off_w, 2u, 1u, batch, level, plan_cursor);
}

static void enc_ckks_fft(id<MTLComputeCommandEncoder> enc, hom_gpu_cache *c,
                         BmHomCtxBufs *cbufs, BmHomScratch *sc,
                         const HomCkksP *p)
{
    if (p->S <= 512u) {
        [enc setComputePipelineState:hom_pso(c, K_CKKS_FFT_1P)];
        [enc setBuffer:sc->_priv[SC_FFT_RE] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_FFT_IM] offset:0 atIndex:1];
        [enc setBuffer:cbufs.fftRe offset:0 atIndex:2];
        [enc setBuffer:cbufs.fftIm offset:0 atIndex:3];
        [enc setBytes:p length:sizeof *p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(p->batch, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    const uint32_t pack = 512u / p->M2;
    [enc setComputePipelineState:hom_pso(c, K_CKKS_FFT_P1)];
    [enc setBuffer:sc->_priv[SC_FFT_RE] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_FFT_IM] offset:0 atIndex:1];
    [enc setBuffer:cbufs.fftRe offset:0 atIndex:2];
    [enc setBuffer:cbufs.fftIm offset:0 atIndex:3];
    [enc setBytes:p length:sizeof *p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(p->M1 / pack, p->batch, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    const uint32_t tc_sz = (p->M1 <= 64u) ? 8u : 4u;
    [enc setComputePipelineState:hom_pso(c, K_CKKS_FFT_P2)];
    [enc setBuffer:sc->_priv[SC_FFT_RE] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_FFT_IM] offset:0 atIndex:1];
    [enc setBuffer:cbufs.fftRe offset:0 atIndex:2];
    [enc setBuffer:cbufs.fftIm offset:0 atIndex:3];
    [enc setBytes:p length:sizeof *p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(p->M2 / tc_sz, p->batch, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_ckks_encode_into(id<MTLComputeCommandEncoder> enc,
                                 hom_gpu_cache *c, BmHomCtxBufs *cbufs,
                                 BmHomScratch *sc, const bm_hom_context *hom,
                                 id<MTLBuffer> slots_b, uint32_t in_off_w,
                                 id<MTLBuffer> pt_out, uint32_t out_off_w,
                                 uint32_t batch, uint32_t level, double scale,
                                 int ntt_out)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t S = N >> 1;
    HomCkksP p;
    memset(&p, 0, sizeof p);
    p.N = N;
    p.S = S;
    p.lg_s = bm_hom_ctx_lg_n(hom) - 1u;
    p.batch = batch;
    p.level = level;
    if (S > 512u) hom_fft_2pass_dims(S, &p.M1, &p.M2, &p.k1, &p.k2);
    p.in_off_w = in_off_w;
    p.out_off_w = out_off_w;
    p.fft_sign = -1;
    int s_exp = 0;
    const double s_mant = frexp(scale, &s_exp);
    p.scale_exp = s_exp;
    p.scale_f3 = f64_to_hom_f3(s_mant);
    p.inv_scale_f3 = f64_to_hom_f3(1.0 / s_mant);
    p.inv_s_f3 = f64_to_hom_f3(1.0 / (double)S);

    enc_zero_u32(enc, c, sc->_priv[SC_CTL], 0u, 4u);
    [enc setComputePipelineState:hom_pso(c, K_CKKS_ENC_UNPACK)];
    [enc setBuffer:slots_b offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_FFT_RE] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_FFT_IM] offset:0 atIndex:2];
    [enc setBuffer:cbufs.rotQ offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(S, 256u), batch, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    enc_ckks_fft(enc, c, cbufs, sc, &p);

    [enc setComputePipelineState:hom_pso(c, K_CKKS_ENC_PACK)];
    [enc setBuffer:sc->_priv[SC_FFT_RE] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_FFT_IM] offset:0 atIndex:1];
    [enc setBuffer:pt_out offset:0 atIndex:2];
    [enc setBuffer:cbufs.twistRe offset:0 atIndex:3];
    [enc setBuffer:cbufs.twistIm offset:0 atIndex:4];
    [enc setBuffer:cbufs.meta offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(S, 256u), batch, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (ntt_out) {
        enc_ntt_into(enc, c, cbufs, sc, hom, pt_out, out_off_w, pt_out,
                     out_off_w, batch * level, 0u, level, NULL, 0, 0u);
    }
}

static uint64_t gpu_pow_mod_u64(uint64_t b, uint64_t e, uint64_t q)
{
    uint64_t r = 1ull % q;
    b %= q;
    while (e > 0ull) {
        if ((e & 1ull) != 0ull) {
            r = (uint64_t)(((__uint128_t)r * b) % q);
        }
        b = (uint64_t)(((__uint128_t)b * b) % q);
        e >>= 1;
    }
    return r;
}

static void enc_ckks_decode_into(id<MTLComputeCommandEncoder> enc,
                                 hom_gpu_cache *c, BmHomCtxBufs *cbufs,
                                 BmHomScratch *sc, const bm_hom_context *hom,
                                 id<MTLBuffer> pt_in, uint32_t in_off_w,
                                 id<MTLBuffer> slots_out, uint32_t out_off_w,
                                 uint32_t batch, uint32_t level, double scale,
                                 int ntt_in)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t S = N >> 1;
    const uint64_t *primes = bm_hom_ctx_primes(hom);
    // Populate Garner inverse table in SH_GINV for level >= 2
    uint64_t *ginv = (uint64_t *)sc->_sh[SH_GINV].contents;
    if (level >= 2u) {
        memset(ginv, 0, (size_t)level * level * sizeof(uint64_t));
        for (uint32_t i = 0u; i < level; i++) {
            for (uint32_t j = i + 1u; j < level; j++) {
                ginv[i * level + j] =
                    gpu_pow_mod_u64(primes[i] % primes[j], primes[j] - 2ull,
                                    primes[j]);
            }
        }
    }

    id<MTLBuffer> src_coeff = pt_in;
    uint32_t src_off = in_off_w;
    if (ntt_in) {
        enc_ntt_into(enc, c, cbufs, sc, hom, pt_in, in_off_w,
                     sc->_priv[SC_COEFF], 0u, batch * level, 0u, level, NULL, 1,
                     0u);
        src_coeff = sc->_priv[SC_COEFF];
        src_off = 0u;
    }

    HomCkksP p;
    memset(&p, 0, sizeof p);
    p.N = N;
    p.S = S;
    p.lg_s = bm_hom_ctx_lg_n(hom) - 1u;
    p.batch = batch;
    p.level = level;
    if (S > 512u) hom_fft_2pass_dims(S, &p.M1, &p.M2, &p.k1, &p.k2);
    p.in_off_w = src_off;
    p.out_off_w = out_off_w;
    p.fft_sign = +1;
    int s_exp = 0;
    const double s_mant = frexp(scale, &s_exp);
    p.scale_exp = s_exp;
    p.scale_f3 = f64_to_hom_f3(s_mant);
    p.inv_scale_f3 = f64_to_hom_f3(1.0 / s_mant);
    p.inv_s_f3 = f64_to_hom_f3(1.0 / (double)S);

    enc_zero_u32(enc, c, sc->_priv[SC_CTL], 0u, 4u);
    [enc setComputePipelineState:hom_pso(c, K_CKKS_DEC_UNPACK)];
    [enc setBuffer:src_coeff offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_FFT_RE] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_FFT_IM] offset:0 atIndex:2];
    [enc setBuffer:cbufs.twistRe offset:0 atIndex:3];
    [enc setBuffer:cbufs.twistIm offset:0 atIndex:4];
    [enc setBuffer:cbufs.meta offset:0 atIndex:5];
    [enc setBuffer:sc->_sh[SH_GINV] offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(S, 256u), batch, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    enc_ckks_fft(enc, c, cbufs, sc, &p);

    [enc setComputePipelineState:hom_pso(c, K_CKKS_DEC_PACK)];
    [enc setBuffer:sc->_priv[SC_FFT_RE] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_FFT_IM] offset:0 atIndex:1];
    [enc setBuffer:slots_out offset:0 atIndex:2];
    [enc setBuffer:cbufs.rotQ offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(S, 256u), batch, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_lincomb(id<MTLComputeCommandEncoder> enc, hom_gpu_cache *c,
                        BmHomCtxBufs *cbufs, id<MTLBuffer> s0, id<MTLBuffer> s1,
                        id<MTLBuffer> s2, id<MTLBuffer> dst,
                        const HomLinCombP *p)
{
    [enc setComputePipelineState:hom_pso(c, K_CT_LINCOMB)];
    [enc setBuffer:(s0 != nil ? s0 : dst) offset:0 atIndex:0];
    [enc setBuffer:(s1 != nil ? s1 : dst) offset:0 atIndex:1];
    [enc setBuffer:(s2 != nil ? s2 : dst) offset:0 atIndex:2];
    [enc setBuffer:dst offset:0 atIndex:3];
    [enc setBuffer:cbufs.meta offset:0 atIndex:4];
    [enc setBytes:p length:sizeof *p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(p->N, 256u), 2u * p->level,
                                          p->batch)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_cheb_dbl_sq_sub1(id<MTLComputeCommandEncoder> enc,
                                 hom_gpu_cache *c, BmHomCtxBufs *cbufs,
                                 BmHomScratch *sc, const bm_hom_context *hom,
                                 id<MTLBuffer> ct_a, uint32_t a_off_w,
                                 id<MTLBuffer> evk_b, uint32_t evk_off_w,
                                 double scale_sq, id<MTLBuffer> ct_out,
                                 uint32_t out_off_w, uint32_t batch,
                                 uint32_t level, uint32_t *plan_cursor)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    enc_mul_relin_into(enc, c, cbufs, sc, hom, ct_a, a_off_w, ct_a, a_off_w,
                       evk_b, evk_off_w, sc->_priv[SC_TMP_CT], 0u, batch, level,
                       BM_HOM_FLAG_NONE, plan_cursor);
    HomLinCombP lp;
    memset(&lp, 0, sizeof lp);
    lp.N = N;
    lp.batch = batch;
    lp.level = level;
    lp.mode = 0u;
    lp.src0_l = level;
    lp.dst_l = level;
    bm_hom_encode_f64_rns(scale_sq, bm_hom_ctx_primes(hom), level, lp.k0);
    enc_lincomb(enc, c, cbufs, sc->_priv[SC_TMP_CT], nil, nil,
                sc->_priv[SC_TMP_CT], &lp);
    enc_rescale_into(enc, c, cbufs, sc, hom, sc->_priv[SC_TMP_CT], 0u, ct_out,
                     out_off_w, batch * 2u, level, 1);
}

static void enc_ps_combine(id<MTLComputeCommandEncoder> enc, hom_gpu_cache *c,
                           BmHomCtxBufs *cbufs, BmHomScratch *sc,
                           const bm_hom_context *hom, id<MTLBuffer> ct_hi,
                           uint32_t hi_off_w, id<MTLBuffer> ct_tpow,
                           uint32_t tpow_level, id<MTLBuffer> ct_lo,
                           uint32_t lo_off_w, id<MTLBuffer> evk_b,
                           uint32_t evk_off_w, double scale_pow,
                           id<MTLBuffer> ct_out, uint32_t out_off_w,
                           uint32_t batch, uint32_t level,
                           uint32_t *plan_cursor)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    id<MTLBuffer> t_use = ct_tpow;
    if (tpow_level != level) {
        HomLinCombP tp;
        memset(&tp, 0, sizeof tp);
        tp.N = N;
        tp.batch = batch;
        tp.level = level;
        tp.mode = 7u;
        tp.src0_l = tpow_level;
        tp.dst_l = level;
        enc_lincomb(enc, c, cbufs, ct_tpow, nil, nil, sc->_priv[SC_EP_T1], &tp);
        t_use = sc->_priv[SC_EP_T1];
    }
    enc_mul_relin_into(enc, c, cbufs, sc, hom, ct_hi, hi_off_w, t_use, 0u,
                       evk_b, evk_off_w, sc->_priv[SC_TMP_CT], 0u, batch, level,
                       BM_HOM_FLAG_NONE, plan_cursor);
    HomLinCombP lp;
    memset(&lp, 0, sizeof lp);
    lp.N = N;
    lp.batch = batch;
    lp.level = level;
    lp.mode = 2u;
    lp.src0_l = level;
    lp.src1_l = level;
    lp.dst_l = level;
    lp.src1_off_w = lo_off_w;
    bm_hom_encode_f64_rns(scale_pow, bm_hom_ctx_primes(hom), level, lp.k1);
    enc_lincomb(enc, c, cbufs, sc->_priv[SC_TMP_CT], ct_lo, nil,
                sc->_priv[SC_TMP_CT], &lp);
    enc_rescale_into(enc, c, cbufs, sc, hom, sc->_priv[SC_TMP_CT], 0u, ct_out,
                     out_off_w, batch * 2u, level, 1);
}

static void enc_eval_poly_into(id<MTLComputeCommandEncoder> enc,
                               hom_gpu_cache *c, BmHomCtxBufs *cbufs,
                               BmHomScratch *sc, const bm_hom_context *hom,
                               id<MTLBuffer> ct_in, uint32_t in_off_w,
                               id<MTLBuffer> evk_b, uint32_t evk_off_w,
                               const double *cheb_coeffs, uint32_t degree,
                               id<MTLBuffer> ct_out, uint32_t out_off_w,
                               uint32_t batch, uint32_t level, double in_scale,
                               uint32_t *plan_cursor)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint64_t *primes = bm_hom_ctx_primes(hom);
    hom_ps_plan P;
    bm_hom_build_ps_plan(hom, level, in_scale, cheb_coeffs, degree, &P);

    if (degree == 0u) {
        HomLinCombP lp;
        memset(&lp, 0, sizeof lp);
        lp.N = N;
        lp.batch = batch;
        lp.level = level;
        lp.mode = 6u;
        lp.dst_l = level;
        lp.dst_off_w = out_off_w;
        bm_hom_encode_f64_rns(P.leaf_c[0][0] * P.s0, primes, level, lp.k0);
        enc_lincomb(enc, c, cbufs, nil, nil, nil, ct_out, &lp);
        return;
    }
    if (degree == 1u) {
        const double qtop = (double)primes[level - 1u];
        HomLinCombP lp;
        memset(&lp, 0, sizeof lp);
        lp.N = N;
        lp.batch = batch;
        lp.level = level;
        lp.mode = 2u;
        lp.src0_l = level;
        lp.src1_l = 0u;
        lp.dst_l = level;
        lp.src0_off_w = in_off_w;
        bm_hom_encode_f64_rns(P.leaf_c[0][0] * P.s0 * qtop, primes, level,
                              lp.k0);
        bm_hom_encode_f64_rns(P.leaf_c[0][1] * qtop, primes, level, lp.k1);
        enc_lincomb(enc, c, cbufs, ct_in, nil, nil, sc->_priv[SC_TMP_CT], &lp);
        enc_rescale_into(enc, c, cbufs, sc, hom, sc->_priv[SC_TMP_CT], 0u,
                         ct_out, out_off_w, batch * 2u, level, 1);
        return;
    }

    const uint32_t l1 = level - 1u;
    const uint32_t l2 = level - 2u;
    const uint32_t l3 = level - 3u;

    // 1. T2 at l1
    enc_cheb_dbl_sq_sub1(enc, c, cbufs, sc, hom, ct_in, in_off_w, evk_b,
                         evk_off_w, P.s0 * P.s0, sc->_priv[SC_EP_T2], 0u, batch,
                         level, plan_cursor);
    // 2. T1 truncated to l1 -> SC_EP_T1, then T3 = Rescale(2*T2*T1_l1 - s2*T1_l1) -> SC_EP_T3
    {
        HomLinCombP tp;
        memset(&tp, 0, sizeof tp);
        tp.N = N;
        tp.batch = batch;
        tp.level = l1;
        tp.mode = 7u;
        tp.src0_l = level;
        tp.dst_l = l1;
        tp.src0_off_w = in_off_w;
        enc_lincomb(enc, c, cbufs, ct_in, nil, nil, sc->_priv[SC_EP_T1], &tp);
    }
    enc_mul_relin_into(enc, c, cbufs, sc, hom, sc->_priv[SC_EP_T2], 0u,
                       sc->_priv[SC_EP_T1], 0u, evk_b, evk_off_w,
                       sc->_priv[SC_TMP_CT], 0u, batch, l1, BM_HOM_FLAG_NONE,
                       plan_cursor);
    {
        HomLinCombP lp;
        memset(&lp, 0, sizeof lp);
        lp.N = N;
        lp.batch = batch;
        lp.level = l1;
        lp.mode = 1u;
        lp.src0_l = l1;
        lp.src1_l = l1;
        lp.dst_l = l1;
        bm_hom_encode_f64_rns(P.s2, primes, l1, lp.k0);
        enc_lincomb(enc, c, cbufs, sc->_priv[SC_TMP_CT], sc->_priv[SC_EP_T1],
                    nil, sc->_priv[SC_TMP_CT], &lp);
    }
    enc_rescale_into(enc, c, cbufs, sc, hom, sc->_priv[SC_TMP_CT], 0u,
                     sc->_priv[SC_EP_T3], 0u, batch * 2u, l1, 1);

    // 3. T4 at l2, T8 at l3, T16 at l4
    if (degree >= 4u) {
        enc_cheb_dbl_sq_sub1(enc, c, cbufs, sc, hom, sc->_priv[SC_EP_T2], 0u,
                             evk_b, evk_off_w, P.s2 * P.s2, sc->_priv[SC_EP_T4],
                             0u, batch, l1, plan_cursor);
    }
    if (degree >= 8u) {
        enc_cheb_dbl_sq_sub1(enc, c, cbufs, sc, hom, sc->_priv[SC_EP_T4], 0u,
                             evk_b, evk_off_w, P.s4 * P.s4, sc->_priv[SC_EP_T8],
                             0u, batch, l2, plan_cursor);
    }
    if (degree >= 16u) {
        enc_cheb_dbl_sq_sub1(enc, c, cbufs, sc, hom, sc->_priv[SC_EP_T8], 0u,
                             evk_b, evk_off_w, P.s8 * P.s8,
                             sc->_priv[SC_EP_T16], 0u, batch, l3, plan_cursor);
    }

    // 4. Evaluate all leaves L_b at l2 and rescale to l3
    const double s_pre = P.s0 * (double)primes[l2 - 1u];
    const uint32_t leaf_stride_w = (uint32_t)((size_t)batch * 2u * l3 * N * 2u);
    for (uint32_t b = 0u; b < P.n_leaves; b++) {
        HomLinCombP lp;
        memset(&lp, 0, sizeof lp);
        lp.N = N;
        lp.batch = batch;
        lp.level = l2;
        lp.mode = 3u;
        lp.src0_l = level;
        lp.src1_l = l1;
        lp.src2_l = l2;
        lp.dst_l = l2;
        lp.src0_off_w = in_off_w;
        bm_hom_encode_f64_rns(P.leaf_c[b][0] * s_pre, primes, l2, lp.k0);
        bm_hom_encode_f64_rns(P.leaf_c[b][1] * s_pre / P.s0, primes, l2, lp.k1);
        bm_hom_encode_f64_rns(P.leaf_c[b][2] * s_pre / P.s2, primes, l2, lp.k2);
        bm_hom_encode_f64_rns(P.leaf_c[b][3] * s_pre / P.s3, primes, l2, lp.k3);
        enc_lincomb(enc, c, cbufs, ct_in, sc->_priv[SC_EP_T2],
                    sc->_priv[SC_EP_T3], sc->_priv[SC_TMP_CT], &lp);
        id<MTLBuffer> dst_b = (degree <= 3u) ? ct_out : sc->_priv[SC_EP_LEAVES];
        const uint32_t dst_off =
            (degree <= 3u) ? out_off_w : (b * leaf_stride_w);
        enc_rescale_into(enc, c, cbufs, sc, hom, sc->_priv[SC_TMP_CT], 0u,
                         dst_b, dst_off, batch * 2u, l2, 1);
    }

    // 5. Giant-step tree combine: T4 -> T8 -> T16
    if (degree >= 4u) {
        const uint32_t l4 = level - 4u;
        const uint32_t n_p4 = P.n_leaves >> 1;
        const uint32_t p4_stride_w = (uint32_t)((size_t)batch * 2u * l4 * N * 2u);
        for (uint32_t b = 0u; b < n_p4; b++) {
            id<MTLBuffer> dst_b = (degree <= 7u) ? ct_out : sc->_priv[SC_EP_P4];
            const uint32_t dst_off =
                (degree <= 7u) ? out_off_w : (b * p4_stride_w);
            enc_ps_combine(enc, c, cbufs, sc, hom, sc->_priv[SC_EP_LEAVES],
                           (2u * b + 1u) * leaf_stride_w, sc->_priv[SC_EP_T4],
                           l2, sc->_priv[SC_EP_LEAVES], (2u * b) * leaf_stride_w,
                           evk_b, evk_off_w, P.s4, dst_b, dst_off, batch, l3,
                           plan_cursor);
        }
        if (degree >= 8u) {
            const uint32_t l5 = level - 5u;
            const uint32_t n_p8 = n_p4 >> 1;
            const uint32_t p8_stride_w =
                (uint32_t)((size_t)batch * 2u * l5 * N * 2u);
            for (uint32_t b = 0u; b < n_p8; b++) {
                id<MTLBuffer> dst_b =
                    (degree <= 15u) ? ct_out : sc->_priv[SC_EP_P8];
                const uint32_t dst_off =
                    (degree <= 15u) ? out_off_w : (b * p8_stride_w);
                enc_ps_combine(enc, c, cbufs, sc, hom, sc->_priv[SC_EP_P4],
                               (2u * b + 1u) * p4_stride_w, sc->_priv[SC_EP_T8],
                               l3, sc->_priv[SC_EP_P4], (2u * b) * p4_stride_w,
                               evk_b, evk_off_w, P.s8, dst_b, dst_off, batch,
                               l4, plan_cursor);
            }
            if (degree >= 16u) {
                enc_ps_combine(enc, c, cbufs, sc, hom, sc->_priv[SC_EP_P8],
                               p8_stride_w, sc->_priv[SC_EP_T16], l4,
                               sc->_priv[SC_EP_P8], 0u, evk_b, evk_off_w, P.s16,
                               ct_out, out_off_w, batch, l5, plan_cursor);
            }
        }
    }
}

// Hoisted BSGS Halevi-Shoup encrypted MatVec for ONE item at byte word offsets
static void enc_bsgs_one(id<MTLComputeCommandEncoder> enc, hom_gpu_cache *c,
                         BmHomCtxBufs *cbufs, BmHomScratch *sc,
                         const bm_hom_context *hom, id<MTLBuffer> ct_in,
                         uint32_t in_off_w, id<MTLBuffer> pt_diags,
                         uint32_t diag_off_w, id<MTLBuffer> evk_baby,
                         uint32_t baby_off_w, id<MTLBuffer> evk_giant,
                         uint32_t giant_off_w, id<MTLBuffer> ct_out,
                         uint32_t out_off_w, uint32_t level,
                         uint32_t diag_count, uint32_t n1, uint32_t flags,
                         uint32_t *plan_cursor)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t lg_n = bm_hom_ctx_lg_n(hom);
    const uint32_t L_full = bm_hom_context_q_count(hom);
    const uint32_t K = bm_hom_context_p_count(hom);
    const uint32_t alpha = bm_hom_context_digit_size(hom);
    const uint32_t active_dnum = (level + alpha - 1u) / alpha;
    const uint32_t active_m = level + K;
    const uint32_t n2 = (diag_count + n1 - 1u) / n1;
    const uint32_t poly_w2 = (uint32_t)((size_t)level * N * 2u);
    const uint32_t ct_w2 = 2u * poly_w2;

    // 1. Copy & reduce ct_in -> SC_BSGS_BABY[0]
    {
        HomGaloisP gp;
        memset(&gp, 0, sizeof gp);
        gp.N = N;
        gp.lg_n = lg_n;
        gp.batch = 1u;
        gp.level = level;
        gp.g = 1u;
        gp.in_off_w = in_off_w;
        gp.out_off_w = 0u;
        gp.poly_count = 2u;
        gp.in_stride_p = 2u;
        gp.out_stride_p = 2u;
        [enc setComputePipelineState:hom_pso(c, K_GALOIS_PERM)];
        [enc setBuffer:ct_in offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_BSGS_BABY] offset:0 atIndex:1];
        [enc setBuffer:cbufs.meta offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof gp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), 2u * level, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 2. Hoisted ModUp ONCE on ct_in.c1 -> SC_WDIGITS, then ALL (n1-1) baby steps in parallel!
    if (n1 > 1u) {
        enc_modup_digits(enc, c, cbufs, sc, hom, sc->_priv[SC_BSGS_BABY],
                         poly_w2, sc->_priv[SC_WDIGITS], 1u, level, 0u,
                         active_dnum, plan_cursor);
        // Process baby steps in chunks of <= 64 (g_table holds 64 entries)
        for (uint32_t r0 = 1u; r0 < n1; r0 += 64u) {
            uint32_t chunk = n1 - r0;
            if (chunk > 64u) chunk = 64u;
            // Permute c0 by g_{r0..r0+chunk-1} into SC_T0[0..chunk-1]
            {
                HomGaloisP gp;
                memset(&gp, 0, sizeof gp);
                gp.N = N;
                gp.lg_n = lg_n;
                gp.batch = chunk;
                gp.level = level;
                gp.in_off_w = 0u;
                gp.out_off_w = 0u;
                gp.poly_count = 1u;
                gp.in_stride_p = 2u;
                gp.out_stride_p = 1u;
                gp.use_g_table = 1u;
                gp.src_broadcast = 1u;
                for (uint32_t t = 0u; t < chunk; t++) {
                    gp.g_table[t] =
                        bm_hom_galois_elt_for_step(N, (int32_t)(r0 + t));
                }
                [enc setComputePipelineState:hom_pso(c, K_GALOIS_PERM)];
                [enc setBuffer:sc->_priv[SC_BSGS_BABY] offset:0 atIndex:0];
                [enc setBuffer:sc->_priv[SC_T0] offset:0 atIndex:1];
                [enc setBuffer:cbufs.meta offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof gp atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), level,
                                                      chunk)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            // Hoisted KS inner product across chunk baby steps in ONE dispatch!
            const uint32_t evk_w2 =
                (uint32_t)((size_t)bm_hom_context_dnum(hom) * 2u *
                           (L_full + K) * N * 2u);
            {
                HomKsAccP kp;
                memset(&kp, 0, sizeof kp);
                kp.N = N;
                kp.lg_n = lg_n;
                kp.batch = chunk;
                kp.level = level;
                kp.q_full = L_full;
                kp.k_cnt = K;
                kp.d_start = 0u;
                kp.d_cnt = active_dnum;
                kp.dnum_full = bm_hom_context_dnum(hom);
                kp.evk_off_w = baby_off_w + (r0 - 1u) * evk_w2;
                kp.hoisted_mode = 1u;
                for (uint32_t t = 0u; t < chunk; t++) {
                    kp.g_table[t] =
                        bm_hom_galois_elt_for_step(N, (int32_t)(r0 + t));
                }
                [enc setComputePipelineState:hom_pso(c, K_KS_ACC)];
                [enc setBuffer:sc->_priv[SC_WDIGITS] offset:0 atIndex:0];
                [enc setBuffer:evk_baby offset:0 atIndex:1];
                [enc setBuffer:sc->_priv[SC_ACC0] offset:0 atIndex:2];
                [enc setBuffer:sc->_priv[SC_ACC1] offset:0 atIndex:3];
                [enc setBuffer:cbufs.meta offset:0 atIndex:4];
                [enc setBytes:&kp length:sizeof kp atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), active_m,
                                                      chunk)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            // Batched ModDown for all `chunk` baby steps into SC_BSGS_BABY[r0..]
            enc_moddown_poly(enc, c, cbufs, sc, hom, sc->_priv[SC_ACC0],
                             sc->_priv[SC_T0], 0u, 1, sc->_priv[SC_BSGS_BABY],
                             r0 * ct_w2, 2u, 0u, chunk, level, plan_cursor);
            enc_moddown_poly(enc, c, cbufs, sc, hom, sc->_priv[SC_ACC1], nil,
                             0u, 0, sc->_priv[SC_BSGS_BABY], r0 * ct_w2, 2u, 1u,
                             chunk, level, plan_cursor);
        }
    }

    // 3. ALL n2 inner diagonal linear combinations in ONE dispatch -> SC_BSGS_INNER[0..n2-1]
    {
        HomLinCombP lp;
        memset(&lp, 0, sizeof lp);
        lp.N = N;
        lp.batch = n2;
        lp.level = level;
        lp.mode = 4u;
        lp.dst_l = level;
        lp.src1_off_w = diag_off_w;
        lp.n1 = n1;
        lp.diag_count = diag_count;
        lp.n2 = n2;
        enc_lincomb(enc, c, cbufs, sc->_priv[SC_BSGS_BABY], pt_diags, nil,
                    sc->_priv[SC_BSGS_INNER], &lp);
    }

    // 4. Giant step 0 copies straight to SC_BSGS_GIANT[0]; giant steps 1..n2-1 rotate!
    {
        HomLinCombP cp;
        memset(&cp, 0, sizeof cp);
        cp.N = N;
        cp.batch = 1u;
        cp.level = level;
        cp.mode = 7u;
        cp.src0_l = level;
        cp.dst_l = level;
        enc_lincomb(enc, c, cbufs, sc->_priv[SC_BSGS_INNER], nil, nil,
                    sc->_priv[SC_BSGS_GIANT], &cp);
    }
    if (n2 > 1u) {
        const uint32_t evk_w2 =
            (uint32_t)((size_t)bm_hom_context_dnum(hom) * 2u * (L_full + K) *
                       N * 2u);
        for (uint32_t g0 = 1u; g0 < n2; g0 += 64u) {
            uint32_t chunk = n2 - g0;
            if (chunk > 64u) chunk = 64u;
            // 1. Batched Galois permute of SC_BSGS_INNER[g0..g0+chunk-1] -> SC_T0 (c0), SC_T1 (c1)
            {
                HomGaloisP gp;
                memset(&gp, 0, sizeof gp);
                gp.N = N;
                gp.lg_n = lg_n;
                gp.batch = chunk;
                gp.level = level;
                gp.in_off_w = g0 * ct_w2;
                gp.out_off_w = 0u;
                gp.poly_count = 1u;
                gp.in_stride_p = 2u;
                gp.out_stride_p = 1u;
                gp.in_p0 = 0u;
                gp.out_p0 = 0u;
                gp.use_g_table = 1u;
                gp.src_broadcast = 0u;
                for (uint32_t t = 0u; t < chunk; t++) {
                    gp.g_table[t] =
                        bm_hom_galois_elt_for_step(N, (int32_t)((g0 + t) * n1));
                }
                [enc setComputePipelineState:hom_pso(c, K_GALOIS_PERM)];
                [enc setBuffer:sc->_priv[SC_BSGS_INNER] offset:0 atIndex:0];
                [enc setBuffer:sc->_priv[SC_T0] offset:0 atIndex:1];
                [enc setBuffer:cbufs.meta offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof gp atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), level,
                                                      chunk)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                gp.in_p0 = 1u;
                [enc setBuffer:sc->_priv[SC_T1] offset:0 atIndex:1];
                [enc setBytes:&gp length:sizeof gp atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), level,
                                                      chunk)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            // 2. Batched ModUp SC_T1 -> SC_WDIGITS (batch = chunk)
            enc_modup_digits(enc, c, cbufs, sc, hom, sc->_priv[SC_T1], 0u,
                             sc->_priv[SC_WDIGITS], chunk, level, 0u,
                             active_dnum, plan_cursor);
            // 3. Batched multi-key KS inner product (hoisted_mode == 2)
            {
                HomKsAccP kp;
                memset(&kp, 0, sizeof kp);
                kp.N = N;
                kp.lg_n = lg_n;
                kp.batch = chunk;
                kp.level = level;
                kp.q_full = L_full;
                kp.k_cnt = K;
                kp.d_start = 0u;
                kp.d_cnt = active_dnum;
                kp.dnum_full = bm_hom_context_dnum(hom);
                kp.evk_off_w = giant_off_w + (g0 - 1u) * evk_w2;
                kp.hoisted_mode = 2u;
                [enc setComputePipelineState:hom_pso(c, K_KS_ACC)];
                [enc setBuffer:sc->_priv[SC_WDIGITS] offset:0 atIndex:0];
                [enc setBuffer:evk_giant offset:0 atIndex:1];
                [enc setBuffer:sc->_priv[SC_ACC0] offset:0 atIndex:2];
                [enc setBuffer:sc->_priv[SC_ACC1] offset:0 atIndex:3];
                [enc setBuffer:cbufs.meta offset:0 atIndex:4];
                [enc setBytes:&kp length:sizeof kp atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), active_m,
                                                      chunk)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            // 4. Batched ModDown -> SC_BSGS_GIANT[g0..g0+chunk-1]
            enc_moddown_poly(enc, c, cbufs, sc, hom, sc->_priv[SC_ACC0],
                             sc->_priv[SC_T0], 0u, 1, sc->_priv[SC_BSGS_GIANT],
                             g0 * ct_w2, 2u, 0u, chunk, level, plan_cursor);
            enc_moddown_poly(enc, c, cbufs, sc, hom, sc->_priv[SC_ACC1], nil,
                             0u, 0, sc->_priv[SC_BSGS_GIANT], g0 * ct_w2, 2u,
                             1u, chunk, level, plan_cursor);
        }
    }

    // 5. Sum SC_BSGS_GIANT[0..n2-1] + optional Rescale -> ct_out
    const int do_res = (flags & BM_HOM_FLAG_RESCALE) != 0u;
    id<MTLBuffer> sum_dst = do_res ? sc->_priv[SC_TMP_CT] : ct_out;
    const uint32_t sum_off = do_res ? 0u : out_off_w;
    {
        HomLinCombP lp;
        memset(&lp, 0, sizeof lp);
        lp.N = N;
        lp.batch = 1u;
        lp.level = level;
        lp.mode = 5u;
        lp.dst_l = level;
        lp.dst_off_w = sum_off;
        lp.n2 = n2;
        enc_lincomb(enc, c, cbufs, sc->_priv[SC_BSGS_GIANT], nil, nil, sum_dst,
                    &lp);
    }
    if (do_res) {
        const int cent = ((flags & BM_HOM_FLAG_CENTERED) != 0u) ? 1 : 0;
        enc_rescale_into(enc, c, cbufs, sc, hom, sc->_priv[SC_TMP_CT], 0u,
                         ct_out, out_off_w, 2u, level, cent);
    }
}

// ---------------------------------------------------------------------------
// Scratch Requirement Planners & PSO Verification Helpers
// ---------------------------------------------------------------------------

static inline void bump(size_t *slot, size_t val)
{
    if (*slot < val) *slot = val;
}

static void ntt_scratch_need(hom_need *need, uint32_t N, uint32_t total_polys)
{
    bump(&need->priv[SC_CTL], 64u);
    bump(&need->sh[SH_STAT], HOM_SUM_BYTES);
    if (N > 2048u) {
        bump(&need->priv[SC_NTT_MID], (size_t)total_polys * N * 8u);
    }
}

static void bconv_scratch_need(hom_need *need, uint32_t n_plans)
{
    bump(&need->priv[SC_CTL], 64u);
    bump(&need->sh[SH_STAT], HOM_SUM_BYTES);
    bump(&need->sh[SH_PLANS], (size_t)n_plans * sizeof(HomBConvDevPlan));
}

static void rescale_scratch_need(hom_need *need, uint32_t N, uint32_t batch,
                                 uint32_t level)
{
    bump(&need->priv[SC_TOP], (size_t)batch * N * 8u);
    ntt_scratch_need(need, N, batch * (level - 1u));
}

static void ks_scratch_need(hom_need *need, const bm_hom_context *hom,
                            uint32_t batch, uint32_t level, uint32_t d_cnt,
                            uint32_t n_plan_mult)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t K = bm_hom_context_p_count(hom);
    const uint32_t active_m = level + K;
    const size_t poly_b = (size_t)batch * level * N * 8u;
    const size_t act_b = (size_t)batch * active_m * N * 8u;
    bump(&need->priv[SC_T0], poly_b);
    bump(&need->priv[SC_T1], poly_b);
    bump(&need->priv[SC_T2], poly_b);
    bump(&need->priv[SC_COEFF], poly_b);
    bump(&need->priv[SC_WDIGITS], (size_t)d_cnt * act_b);
    bump(&need->priv[SC_ACC0], act_b);
    bump(&need->priv[SC_ACC1], act_b);
    bump(&need->priv[SC_PBUF], (size_t)batch * K * N * 8u);
    bump(&need->priv[SC_HAT], poly_b);
    bump(&need->priv[SC_TMP_CT], 2u * poly_b);
    bump(&need->priv[SC_TMP_CT2], act_b);
    ntt_scratch_need(need, N, batch * active_m);
    rescale_scratch_need(need, N, batch * 2u, level > 1u ? level : 2u);
    bconv_scratch_need(need, n_plan_mult * (d_cnt + 2u));
}

static void ckks_scratch_need(hom_need *need, uint32_t N, uint32_t batch,
                              uint32_t level, int is_decode)
{
    const uint32_t S = N >> 1;
    bump(&need->priv[SC_CTL], 64u);
    bump(&need->sh[SH_STAT], HOM_SUM_BYTES);
    bump(&need->priv[SC_FFT_RE], (size_t)batch * S * sizeof(HomF3));
    bump(&need->priv[SC_FFT_IM], (size_t)batch * S * sizeof(HomF3));
    if (is_decode) {
        bump(&need->priv[SC_COEFF], (size_t)batch * level * N * 8u);
        bump(&need->sh[SH_GINV], (size_t)level * level * 8u + 64u);
    }
    ntt_scratch_need(need, N, batch * level);
}

static void eval_poly_scratch_need(hom_need *need, const bm_hom_context *hom,
                                   uint32_t batch, uint32_t level,
                                   uint32_t degree)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t alpha = bm_hom_context_digit_size(hom);
    const uint32_t active_dnum = (level + alpha - 1u) / alpha;
    const size_t ct_b = (size_t)batch * 2u * level * N * 8u;
    bump(&need->priv[SC_TMP_CT], ct_b);
    if (degree >= 2u) {
        ks_scratch_need(need, hom, batch, level, active_dnum, 16u);
        bump(&need->priv[SC_EP_T1], ct_b);
        bump(&need->priv[SC_EP_T2], ct_b);
        bump(&need->priv[SC_EP_T3], ct_b);
        if (degree >= 4u) bump(&need->priv[SC_EP_T4], ct_b);
        if (degree >= 8u) bump(&need->priv[SC_EP_T8], ct_b);
        if (degree >= 16u) bump(&need->priv[SC_EP_T16], ct_b);
        const uint32_t n_leaves =
            degree <= 3u ? 1u : (degree <= 7u ? 2u : (degree <= 15u ? 4u : 8u));
        bump(&need->priv[SC_EP_LEAVES], (size_t)n_leaves * ct_b);
        if (degree >= 8u) bump(&need->priv[SC_EP_P4], 4u * ct_b);
        if (degree >= 16u) bump(&need->priv[SC_EP_P8], 2u * ct_b);
    } else if (degree == 1u) {
        rescale_scratch_need(need, N, batch * 2u, level);
    } else {
        bump(&need->priv[SC_CTL], 64u);
        bump(&need->sh[SH_STAT], HOM_SUM_BYTES);
    }
}

static void bsgs_scratch_need(hom_need *need, const bm_hom_context *hom,
                              uint32_t level, uint32_t diag_count, uint32_t n1)
{
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t n2 = (diag_count + n1 - 1u) / n1;
    const uint32_t alpha = bm_hom_context_digit_size(hom);
    const uint32_t active_dnum = (level + alpha - 1u) / alpha;
    const size_t ct_b = (size_t)2u * level * N * 8u;
    const uint32_t b_chunk = (n1 > 1u && n1 - 1u < 64u) ? (n1 - 1u) : (n1 > 1u ? 64u : 1u);
    const uint32_t g_chunk = (n2 > 1u && n2 - 1u < 64u) ? (n2 - 1u) : (n2 > 1u ? 64u : 1u);
    const uint32_t chunk = b_chunk > g_chunk ? b_chunk : g_chunk;
    const uint32_t plan_mult = div_up(n1, 64u) + div_up(n2, 64u) + 4u;
    ks_scratch_need(need, hom, chunk, level, active_dnum, plan_mult);
    bump(&need->priv[SC_BSGS_BABY], (size_t)n1 * ct_b);
    bump(&need->priv[SC_BSGS_INNER], (size_t)n2 * ct_b);
    bump(&need->priv[SC_BSGS_GIANT], (size_t)n2 * ct_b);
}

static int ntt_psos_ok(hom_gpu_cache *c, uint32_t N)
{
    if (!pso_fits(c, K_ZERO_U32, 4u) || !pso_fits(c, K_WRITE_SUM, 1u)) return 0;
    if (N <= 2048u && (size_t)N * 8u <= c->dev.maxThreadgroupMemoryLength) {
        return pso_fits(c, K_NTT_FWD_1P, 256u) &&
               pso_fits(c, K_NTT_INV_1P, 256u);
    }
    return pso_fits(c, K_NTT_FWD_P1, 256u) && pso_fits(c, K_NTT_FWD_P2, 256u) &&
           pso_fits(c, K_NTT_INV_P1, 256u) && pso_fits(c, K_NTT_INV_P2, 256u);
}

static int bconv_psos_ok(hom_gpu_cache *c)
{
    return pso_fits(c, K_BCONV, 64u) && pso_fits(c, K_ZERO_U32, 4u) &&
           pso_fits(c, K_WRITE_SUM, 1u);
}

static int rescale_psos_ok(hom_gpu_cache *c, uint32_t N)
{
    return ntt_psos_ok(c, N) && pso_fits(c, K_EXTRACT_TOP, 256u) &&
           pso_fits(c, K_RESCALE_PREP, 256u) &&
           pso_fits(c, K_RESCALE_FIN, 256u);
}

static int ks_psos_ok(hom_gpu_cache *c, uint32_t N)
{
    return rescale_psos_ok(c, N) && bconv_psos_ok(c) &&
           pso_fits(c, K_TENSOR, 256u) && pso_fits(c, K_COPY_LIMBS, 256u) &&
           pso_fits(c, K_GALOIS_PERM, 256u) && pso_fits(c, K_KS_ACC, 256u) &&
           pso_fits(c, K_MODDOWN_FIN, 256u) && pso_fits(c, K_EXTRACT_P, 256u) &&
           pso_fits(c, K_ADD_ACC, 256u) && pso_fits(c, K_CT_LINCOMB, 256u);
}

static int ckks_psos_ok(hom_gpu_cache *c, uint32_t N)
{
    const uint32_t S = N >> 1;
    if (!ntt_psos_ok(c, N)) return 0;
    if (!pso_fits(c, K_CKKS_ENC_UNPACK, 256u) ||
        !pso_fits(c, K_CKKS_ENC_PACK, 256u) ||
        !pso_fits(c, K_CKKS_DEC_UNPACK, 256u) ||
        !pso_fits(c, K_CKKS_DEC_PACK, 256u)) {
        return 0;
    }
    if (S <= 512u) return pso_fits(c, K_CKKS_FFT_1P, 256u);
    return pso_fits(c, K_CKKS_FFT_P1, 256u) && pso_fits(c, K_CKKS_FFT_P2, 256u);
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB Metal Encoders (_encode APIs)
// ---------------------------------------------------------------------------

bm_status bm_gpu_hom_ntt_u64_encode(bm_gpu_hom *ctx, void *cb,
                                    const bm_hom_context *hom, bm_hom_buf in,
                                    bm_hom_buf out, uint32_t batch,
                                    uint32_t limb_start, uint32_t limb_count,
                                    int inverse, bm_hom_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || hom == NULL || batch == 0u ||
        limb_count == 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t total_l =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    if (batch > BM_HOM_MAX_BATCH || limb_start >= total_l ||
        limb_count > total_l - limb_start) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    uint64_t flat = 0ull, bytes = 0ull;
    if (mul_u64_ovf((uint64_t)batch, limb_count, &flat) ||
        mul_u64_ovf(flat, (uint64_t)N * 8ull, &bytes) ||
        bytes > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        if (mcb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)in.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(bi, in.off, (size_t)bytes) ||
            !check_range(bo, out.off, (size_t)bytes) ||
            (bs != nil && !check_range(bs, summary.off, HOM_SUM_BYTES))) {
            return BM_ERR_ARG;
        }
        if (!(bi == bo && in.off == out.off) &&
            bufs_overlap(bi, in.off, (size_t)bytes, bo, out.off, (size_t)bytes)) {
            return BM_ERR_ARG;
        }
        if (bs != nil &&
            (bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bi, in.off,
                          (size_t)bytes) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bo, out.off,
                          (size_t)bytes))) {
            return BM_ERR_ARG;
        }
        if (!ntt_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;
        BmHomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        hom_need need;
        memset(&need, 0, sizeof need);
        ntt_scratch_need(&need, N, (uint32_t)flat);
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_ntt_into(enc, lazy_cache_get(ctx), cbufs, sc, hom, bi,
                     (uint32_t)(in.off >> 2), bo, (uint32_t)(out.off >> 2),
                     (uint32_t)flat, limb_start, limb_count, NULL, inverse, 0u);
        if (bs != nil) {
            enc_write_summary(enc, lazy_cache_get(ctx), sc->_priv[SC_CTL], bs,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, limb_count, 0u, N, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_hom_bconv_u64_encode(bm_gpu_hom *ctx, void *cb,
                                      const bm_hom_context *hom, bm_hom_buf in,
                                      bm_hom_buf out, uint32_t batch,
                                      uint32_t src_start, uint32_t src_count,
                                      uint32_t dst_start, uint32_t dst_count,
                                      uint32_t flags, bm_hom_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || hom == NULL || batch == 0u ||
        src_count == 0u || dst_count == 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = BM_HOM_FLAG_EXACT | BM_HOM_FLAG_CENTERED;
    if ((flags & ~allowed) != 0u) return BM_ERR_RANGE;
    if ((flags & BM_HOM_FLAG_EXACT) != 0u &&
        (flags & BM_HOM_FLAG_CENTERED) != 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t total_l =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    if (batch > BM_HOM_MAX_BATCH || src_count > BM_HOM_MAX_Q_LIMBS ||
        dst_count > BM_HOM_MAX_Q_LIMBS || src_start >= total_l ||
        src_count > total_l - src_start || dst_start >= total_l ||
        dst_count > total_l - dst_start) {
        return BM_ERR_RANGE;
    }
    if (src_start < dst_start + dst_count && dst_start < src_start + src_count) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    uint64_t in_b = 0ull, out_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * src_count, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * dst_count, (uint64_t)N * 8ull, &out_b) ||
        in_b > BM_HOM_MAX_BYTES || out_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        if (mcb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)in.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(bi, in.off, (size_t)in_b) ||
            !check_range(bo, out.off, (size_t)out_b) ||
            (bs != nil && !check_range(bs, summary.off, HOM_SUM_BYTES))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bi, in.off, (size_t)in_b, bo, out.off, (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        if (bs != nil &&
            (bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bi, in.off,
                          (size_t)in_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bo, out.off,
                          (size_t)out_b))) {
            return BM_ERR_ARG;
        }
        if (!bconv_psos_ok(lazy_cache_get(ctx))) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;
        BmHomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        hom_need need;
        memset(&need, 0, sizeof need);
        bconv_scratch_need(&need, 1u);
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        uint32_t src_idx[32], dst_idx[32];
        for (uint32_t i = 0u; i < src_count; i++) src_idx[i] = src_start + i;
        for (uint32_t i = 0u; i < dst_count; i++) dst_idx[i] = dst_start + i;
        const uint32_t mode =
            ((flags & BM_HOM_FLAG_CENTERED) != 0u)
                ? 2u
                : (((flags & BM_HOM_FLAG_EXACT) != 0u) ? 1u : 0u);
        uint32_t pcur = 0u;
        enc_bconv_indexed(enc, lazy_cache_get(ctx), cbufs, sc, hom, bi,
                          (uint32_t)(in.off >> 2), src_count, 0u, bo,
                          (uint32_t)(out.off >> 2), dst_count, batch, src_idx,
                          src_count, dst_idx, NULL, dst_count, mode, &pcur);
        if (bs != nil) {
            enc_write_summary(enc, lazy_cache_get(ctx), sc->_priv[SC_CTL], bs,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, dst_count, 0u, N, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_hom_rescale_u64_encode(bm_gpu_hom *ctx, void *cb,
                                        const bm_hom_context *hom,
                                        bm_hom_buf in, bm_hom_buf out,
                                        uint32_t batch, uint32_t level,
                                        uint32_t flags, bm_hom_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || hom == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    if ((flags & ~BM_HOM_FLAG_CENTERED) != 0u) return BM_ERR_RANGE;
    if (batch > BM_HOM_MAX_BATCH || level < 2u ||
        level > bm_hom_context_q_count(hom)) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    uint64_t in_b = 0ull, out_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * level, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * (level - 1u), (uint64_t)N * 8ull,
                    &out_b) ||
        in_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        if (mcb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)in.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(bi, in.off, (size_t)in_b) ||
            !check_range(bo, out.off, (size_t)out_b) ||
            (bs != nil && !check_range(bs, summary.off, HOM_SUM_BYTES))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bi, in.off, (size_t)in_b, bo, out.off, (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        if (bs != nil &&
            (bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bi, in.off,
                          (size_t)in_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bo, out.off,
                          (size_t)out_b))) {
            return BM_ERR_ARG;
        }
        if (!rescale_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;
        BmHomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        hom_need need;
        memset(&need, 0, sizeof need);
        rescale_scratch_need(&need, N, batch, level);
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_rescale_into(enc, lazy_cache_get(ctx), cbufs, sc, hom, bi,
                         (uint32_t)(in.off >> 2), bo, (uint32_t)(out.off >> 2),
                         batch, level,
                         (flags & BM_HOM_FLAG_CENTERED) != 0u ? 1 : 0);
        if (bs != nil) {
            enc_write_summary(enc, lazy_cache_get(ctx), sc->_priv[SC_CTL], bs,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, level - 1u, 0u, N, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_hom_mul_relin_u64_encode(bm_gpu_hom *ctx, void *cb,
                                          const bm_hom_context *hom,
                                          bm_hom_buf ct_a, bm_hom_buf ct_b,
                                          bm_hom_buf evk_relin,
                                          bm_hom_buf ct_out, uint32_t batch,
                                          uint32_t level, uint32_t flags,
                                          bm_hom_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || hom == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED;
    if ((flags & ~allowed) != 0u) return BM_ERR_RANGE;
    const int do_res = (flags & BM_HOM_FLAG_RESCALE) != 0u;
    if ((flags & BM_HOM_FLAG_CENTERED) != 0u && !do_res) return BM_ERR_ARG;
    if (bm_hom_context_p_count(hom) == 0u || batch > BM_HOM_MAX_BATCH ||
        level == 0u || level > bm_hom_context_q_count(hom) ||
        (do_res && level < 2u)) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t out_l = do_res ? (level - 1u) : level;
    const uint32_t M_full =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    uint64_t in_b = 0ull, out_b = 0ull, evk_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 2ull * level, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * 2ull * out_l, (uint64_t)N * 8ull,
                    &out_b) ||
        mul_u64_ovf((uint64_t)bm_hom_context_dnum(hom) * 2ull * M_full,
                    (uint64_t)N * 8ull, &evk_b) ||
        in_b > BM_HOM_MAX_BYTES || evk_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        if (mcb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)ct_a.buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)ct_b.buf;
        id<MTLBuffer> be = (__bridge id<MTLBuffer>)evk_relin.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)ct_out.buf;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(ba, ct_a.off, (size_t)in_b) ||
            !check_range(bb, ct_b.off, (size_t)in_b) ||
            !check_range(be, evk_relin.off, (size_t)evk_b) ||
            !check_range(bo, ct_out.off, (size_t)out_b) ||
            (bs != nil && !check_range(bs, summary.off, HOM_SUM_BYTES))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, ct_out.off, (size_t)out_b, ba, ct_a.off,
                         (size_t)in_b) ||
            bufs_overlap(bo, ct_out.off, (size_t)out_b, bb, ct_b.off,
                         (size_t)in_b) ||
            bufs_overlap(bo, ct_out.off, (size_t)out_b, be, evk_relin.off,
                         (size_t)evk_b)) {
            return BM_ERR_ARG;
        }
        if (bs != nil &&
            (bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bo, ct_out.off,
                          (size_t)out_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, ba, ct_a.off,
                          (size_t)in_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bb, ct_b.off,
                          (size_t)in_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, be, evk_relin.off,
                          (size_t)evk_b))) {
            return BM_ERR_ARG;
        }
        if (!ks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;
        BmHomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        const uint32_t alpha = bm_hom_context_digit_size(hom);
        const uint32_t active_dnum = (level + alpha - 1u) / alpha;
        hom_need need;
        memset(&need, 0, sizeof need);
        ks_scratch_need(&need, hom, batch, level, active_dnum, 1u);
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        uint32_t pcur = 0u;
        enc_mul_relin_into(enc, lazy_cache_get(ctx), cbufs, sc, hom, ba,
                           (uint32_t)(ct_a.off >> 2), bb,
                           (uint32_t)(ct_b.off >> 2), be,
                           (uint32_t)(evk_relin.off >> 2), bo,
                           (uint32_t)(ct_out.off >> 2), batch, level, flags,
                           &pcur);
        if (bs != nil) {
            enc_write_summary(enc, lazy_cache_get(ctx), sc->_priv[SC_CTL], bs,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, out_l, 0u, N, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_hom_rotate_u64_encode(bm_gpu_hom *ctx, void *cb,
                                       const bm_hom_context *hom,
                                       bm_hom_buf ct_in, bm_hom_buf evk_rot,
                                       bm_hom_buf ct_out, uint32_t batch,
                                       uint32_t level, uint32_t galois_elt,
                                       bm_hom_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || hom == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    if (bm_hom_context_p_count(hom) == 0u || batch > BM_HOM_MAX_BATCH ||
        level == 0u || level > bm_hom_context_q_count(hom) ||
        (galois_elt & 1u) == 0u || galois_elt >= (N << 1)) {
        return BM_ERR_RANGE;
    }
    const uint32_t M_full =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    uint64_t ct_b = 0ull, evk_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 2ull * level, (uint64_t)N * 8ull, &ct_b) ||
        mul_u64_ovf((uint64_t)bm_hom_context_dnum(hom) * 2ull * M_full,
                    (uint64_t)N * 8ull, &evk_b) ||
        ct_b > BM_HOM_MAX_BYTES || evk_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        if (mcb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)ct_in.buf;
        id<MTLBuffer> be = (__bridge id<MTLBuffer>)evk_rot.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)ct_out.buf;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(bi, ct_in.off, (size_t)ct_b) ||
            !check_range(be, evk_rot.off, (size_t)evk_b) ||
            !check_range(bo, ct_out.off, (size_t)ct_b) ||
            (bs != nil && !check_range(bs, summary.off, HOM_SUM_BYTES))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, ct_out.off, (size_t)ct_b, bi, ct_in.off,
                         (size_t)ct_b) ||
            bufs_overlap(bo, ct_out.off, (size_t)ct_b, be, evk_rot.off,
                         (size_t)evk_b)) {
            return BM_ERR_ARG;
        }
        if (bs != nil &&
            (bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bo, ct_out.off,
                          (size_t)ct_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bi, ct_in.off,
                          (size_t)ct_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, be, evk_rot.off,
                          (size_t)evk_b))) {
            return BM_ERR_ARG;
        }
        if (!ks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;
        BmHomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        const uint32_t alpha = bm_hom_context_digit_size(hom);
        const uint32_t active_dnum = (level + alpha - 1u) / alpha;
        hom_need need;
        memset(&need, 0, sizeof need);
        ks_scratch_need(&need, hom, batch, level, active_dnum, 1u);
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        uint32_t pcur = 0u;
        enc_rotate_into(enc, lazy_cache_get(ctx), cbufs, sc, hom, bi,
                        (uint32_t)(ct_in.off >> 2), be,
                        (uint32_t)(evk_rot.off >> 2), bo,
                        (uint32_t)(ct_out.off >> 2), batch, level, galois_elt,
                        &pcur);
        if (bs != nil) {
            enc_write_summary(enc, lazy_cache_get(ctx), sc->_priv[SC_CTL], bs,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, level, 0u, N, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_hom_ckks_encode_f64_encode(bm_gpu_hom *ctx, void *cb,
                                            const bm_hom_context *hom,
                                            bm_hom_buf slots_re_im,
                                            bm_hom_buf pt_out, uint32_t batch,
                                            uint32_t level, double scale,
                                            uint32_t flags, bm_hom_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || hom == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    if ((flags & ~BM_HOM_FLAG_NTT_OUT) != 0u) return BM_ERR_RANGE;
    if (!isfinite(scale)) return BM_ERR_NONFINITE;
    if (scale <= 0.0 || batch > BM_HOM_MAX_BATCH || level == 0u ||
        level > bm_hom_context_q_count(hom)) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    uint64_t in_b = 0ull, out_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * level, (uint64_t)N * 8ull, &out_b) ||
        out_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        if (mcb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)slots_re_im.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)pt_out.buf;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(bi, slots_re_im.off, (size_t)in_b) ||
            !check_range(bo, pt_out.off, (size_t)out_b) ||
            (bs != nil && !check_range(bs, summary.off, HOM_SUM_BYTES))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bi, slots_re_im.off, (size_t)in_b, bo, pt_out.off,
                         (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        if (bs != nil &&
            (bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bi, slots_re_im.off,
                          (size_t)in_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bo, pt_out.off,
                          (size_t)out_b))) {
            return BM_ERR_ARG;
        }
        if (!ckks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;
        BmHomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        hom_need need;
        memset(&need, 0, sizeof need);
        ckks_scratch_need(&need, N, batch, level, 0);
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_ckks_encode_into(enc, lazy_cache_get(ctx), cbufs, sc, hom, bi,
                             (uint32_t)(slots_re_im.off >> 2), bo,
                             (uint32_t)(pt_out.off >> 2), batch, level, scale,
                             (flags & BM_HOM_FLAG_NTT_OUT) != 0u ? 1 : 0);
        if (bs != nil) {
            enc_write_summary(enc, lazy_cache_get(ctx), sc->_priv[SC_CTL], bs,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, level, 1u, N, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_hom_ckks_decode_f64_encode(bm_gpu_hom *ctx, void *cb,
                                            const bm_hom_context *hom,
                                            bm_hom_buf pt_in,
                                            bm_hom_buf slots_re_im,
                                            uint32_t batch, uint32_t level,
                                            double scale, uint32_t flags,
                                            bm_hom_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || hom == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    if ((flags & ~BM_HOM_FLAG_NTT_IN) != 0u) return BM_ERR_RANGE;
    if (!isfinite(scale)) return BM_ERR_NONFINITE;
    if (scale <= 0.0 || batch > BM_HOM_MAX_BATCH || level == 0u ||
        level > bm_hom_context_q_count(hom)) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    uint64_t in_b = 0ull, out_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * level, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch, (uint64_t)N * 8ull, &out_b) ||
        in_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        if (mcb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)pt_in.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)slots_re_im.buf;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(bi, pt_in.off, (size_t)in_b) ||
            !check_range(bo, slots_re_im.off, (size_t)out_b) ||
            (bs != nil && !check_range(bs, summary.off, HOM_SUM_BYTES))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bi, pt_in.off, (size_t)in_b, bo, slots_re_im.off,
                         (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        if (bs != nil &&
            (bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bi, pt_in.off,
                          (size_t)in_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bo, slots_re_im.off,
                          (size_t)out_b))) {
            return BM_ERR_ARG;
        }
        if (!ckks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;
        BmHomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        hom_need need;
        memset(&need, 0, sizeof need);
        ckks_scratch_need(&need, N, batch, level, 1);
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_ckks_decode_into(enc, lazy_cache_get(ctx), cbufs, sc, hom, bi,
                             (uint32_t)(pt_in.off >> 2), bo,
                             (uint32_t)(slots_re_im.off >> 2), batch, level,
                             scale, (flags & BM_HOM_FLAG_NTT_IN) != 0u ? 1 : 0);
        if (bs != nil) {
            enc_write_summary(enc, lazy_cache_get(ctx), sc->_priv[SC_CTL], bs,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, level, 1u, N, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_hom_eval_poly_u64_encode(bm_gpu_hom *ctx, void *cb,
                                          const bm_hom_context *hom,
                                          bm_hom_buf ct_in,
                                          bm_hom_buf evk_relin,
                                          const double *cheb_coeffs,
                                          uint32_t degree, bm_hom_buf ct_out,
                                          uint32_t batch, uint32_t level,
                                          double in_scale, bm_hom_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || hom == NULL || cheb_coeffs == NULL ||
        batch == 0u) {
        return BM_ERR_ARG;
    }
    if (degree > BM_HOM_MAX_POLY_DEG || batch > BM_HOM_MAX_BATCH ||
        level == 0u || level > bm_hom_context_q_count(hom)) {
        return BM_ERR_RANGE;
    }
    if (in_scale != 0.0 && !isfinite(in_scale)) return BM_ERR_NONFINITE;
    if (in_scale < 0.0) return BM_ERR_RANGE;
    for (uint32_t i = 0u; i <= degree; i++) {
        if (!isfinite(cheb_coeffs[i])) return BM_ERR_NONFINITE;
    }
    const uint32_t out_l = bm_hom_eval_poly_out_level(level, degree);
    if (out_l == 0u || (degree >= 2u && bm_hom_context_p_count(hom) == 0u)) {
        return BM_ERR_RANGE;
    }
    hom_ps_plan plan_chk;
    bm_hom_build_ps_plan(hom, level, in_scale, cheb_coeffs, degree, &plan_chk);
    if (!bm_hom_ps_plan_valid(hom, level, &plan_chk)) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t M_full =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    uint64_t in_b = 0ull, out_b = 0ull, evk_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 2ull * level, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * 2ull * out_l, (uint64_t)N * 8ull,
                    &out_b) ||
        mul_u64_ovf((uint64_t)bm_hom_context_dnum(hom) * 2ull * M_full,
                    (uint64_t)N * 8ull, &evk_b) ||
        in_b > BM_HOM_MAX_BYTES || evk_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        if (mcb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)ct_in.buf;
        id<MTLBuffer> be = (__bridge id<MTLBuffer>)evk_relin.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)ct_out.buf;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(bi, ct_in.off, (size_t)in_b) ||
            !check_range(be, evk_relin.off, (size_t)evk_b) ||
            !check_range(bo, ct_out.off, (size_t)out_b) ||
            (bs != nil && !check_range(bs, summary.off, HOM_SUM_BYTES))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, ct_out.off, (size_t)out_b, bi, ct_in.off,
                         (size_t)in_b) ||
            bufs_overlap(bo, ct_out.off, (size_t)out_b, be, evk_relin.off,
                         (size_t)evk_b)) {
            return BM_ERR_ARG;
        }
        if (bs != nil &&
            (bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bo, ct_out.off,
                          (size_t)out_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bi, ct_in.off,
                          (size_t)in_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, be, evk_relin.off,
                          (size_t)evk_b))) {
            return BM_ERR_ARG;
        }
        if (!ks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;
        BmHomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        hom_need need;
        memset(&need, 0, sizeof need);
        eval_poly_scratch_need(&need, hom, batch, level, degree);
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        uint32_t pcur = 0u;
        enc_eval_poly_into(enc, lazy_cache_get(ctx), cbufs, sc, hom, bi,
                           (uint32_t)(ct_in.off >> 2), be,
                           (uint32_t)(evk_relin.off >> 2), cheb_coeffs, degree,
                           bo, (uint32_t)(ct_out.off >> 2), batch, level,
                           in_scale, &pcur);
        if (bs != nil) {
            enc_write_summary(enc, lazy_cache_get(ctx), sc->_priv[SC_CTL], bs,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, out_l, 0u, degree, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_hom_bsgs_matvec_u64_encode(
    bm_gpu_hom *ctx, void *cb, const bm_hom_context *hom, bm_hom_buf ct_in,
    bm_hom_buf pt_diags, bm_hom_buf evk_baby, bm_hom_buf evk_giant,
    bm_hom_buf ct_out, uint32_t batch, uint32_t level, uint32_t diag_count,
    uint32_t baby_steps, uint32_t flags, bm_hom_buf summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || hom == NULL || batch == 0u ||
        diag_count == 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED;
    if ((flags & ~allowed) != 0u) return BM_ERR_RANGE;
    const int do_res = (flags & BM_HOM_FLAG_RESCALE) != 0u;
    if ((flags & BM_HOM_FLAG_CENTERED) != 0u && !do_res) return BM_ERR_ARG;
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t slots = N >> 1;
    if (batch > BM_HOM_MAX_BATCH || level == 0u ||
        level > bm_hom_context_q_count(hom) || (do_res && level < 2u) ||
        diag_count > slots || baby_steps > diag_count) {
        return BM_ERR_RANGE;
    }
    const uint32_t n1 = bm_hom_resolve_bsgs_n1(diag_count, baby_steps);
    const uint32_t n2 = (diag_count + n1 - 1u) / n1;
    if ((n1 > 1u || n2 > 1u) && bm_hom_context_p_count(hom) == 0u) {
        return BM_ERR_RANGE;
    }
    const uint32_t out_l = do_res ? (level - 1u) : level;
    const uint32_t M_full =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    uint64_t in_b = 0ull, out_b = 0ull, diag_b = 0ull, evk_one = 0ull;
    uint64_t baby_b = 0ull, giant_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 2ull * level, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * 2ull * out_l, (uint64_t)N * 8ull,
                    &out_b) ||
        mul_u64_ovf((uint64_t)diag_count * level, (uint64_t)N * 8ull, &diag_b) ||
        mul_u64_ovf((uint64_t)bm_hom_context_dnum(hom) * 2ull * M_full,
                    (uint64_t)N * 8ull, &evk_one) ||
        mul_u64_ovf((uint64_t)(n1 > 1u ? n1 - 1u : 0u), evk_one, &baby_b) ||
        mul_u64_ovf((uint64_t)(n2 > 1u ? n2 - 1u : 0u), evk_one, &giant_b) ||
        in_b > BM_HOM_MAX_BYTES || diag_b > BM_HOM_MAX_BYTES ||
        baby_b > BM_HOM_MAX_BYTES || giant_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        if (mcb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)ct_in.buf;
        id<MTLBuffer> bd = (__bridge id<MTLBuffer>)pt_diags.buf;
        id<MTLBuffer> beb = (__bridge id<MTLBuffer>)evk_baby.buf;
        id<MTLBuffer> beg = (__bridge id<MTLBuffer>)evk_giant.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)ct_out.buf;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;
        if (!check_range(bi, ct_in.off, (size_t)in_b) ||
            !check_range(bd, pt_diags.off, (size_t)diag_b) ||
            !check_range(bo, ct_out.off, (size_t)out_b) ||
            (n1 > 1u && !check_range(beb, evk_baby.off, (size_t)baby_b)) ||
            (n2 > 1u && !check_range(beg, evk_giant.off, (size_t)giant_b)) ||
            (bs != nil && !check_range(bs, summary.off, HOM_SUM_BYTES))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, ct_out.off, (size_t)out_b, bi, ct_in.off,
                         (size_t)in_b) ||
            bufs_overlap(bo, ct_out.off, (size_t)out_b, bd, pt_diags.off,
                         (size_t)diag_b) ||
            (n1 > 1u && bufs_overlap(bo, ct_out.off, (size_t)out_b, beb,
                                     evk_baby.off, (size_t)baby_b)) ||
            (n2 > 1u && bufs_overlap(bo, ct_out.off, (size_t)out_b, beg,
                                     evk_giant.off, (size_t)giant_b))) {
            return BM_ERR_ARG;
        }
        if (bs != nil &&
            (bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bo, ct_out.off,
                          (size_t)out_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bi, ct_in.off,
                          (size_t)in_b) ||
             bufs_overlap(bs, summary.off, HOM_SUM_BYTES, bd, pt_diags.off,
                          (size_t)diag_b) ||
             (n1 > 1u && bufs_overlap(bs, summary.off, HOM_SUM_BYTES, beb,
                                      evk_baby.off, (size_t)baby_b)) ||
             (n2 > 1u && bufs_overlap(bs, summary.off, HOM_SUM_BYTES, beg,
                                      evk_giant.off, (size_t)giant_b)))) {
            return BM_ERR_ARG;
        }
        if (!ks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;
        BmHomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        hom_need need;
        memset(&need, 0, sizeof need);
        bsgs_scratch_need(&need, hom, level, diag_count, n1);
        // Scale plan buffer for batch > 1
        bump(&need.sh[SH_PLANS],
             (size_t)batch * (div_up(n1, 64u) + div_up(n2, 64u) + 4u) *
                 (bm_hom_context_dnum(hom) + 2u) * sizeof(HomBConvDevPlan));
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        uint32_t pcur = 0u;
        const uint32_t in_str_w = (uint32_t)((size_t)2u * level * N * 2u);
        const uint32_t out_str_w = (uint32_t)((size_t)2u * out_l * N * 2u);
        for (uint32_t b = 0u; b < batch; b++) {
            enc_bsgs_one(enc, lazy_cache_get(ctx), cbufs, sc, hom, bi,
                         (uint32_t)(ct_in.off >> 2) + b * in_str_w, bd,
                         (uint32_t)(pt_diags.off >> 2), beb,
                         n1 > 1u ? (uint32_t)(evk_baby.off >> 2) : 0u, beg,
                         n2 > 1u ? (uint32_t)(evk_giant.off >> 2) : 0u, bo,
                         (uint32_t)(ct_out.off >> 2) + b * out_str_w, level,
                         diag_count, n1, flags, &pcur);
        }
        if (bs != nil) {
            enc_write_summary(enc, lazy_cache_get(ctx), sc->_priv[SC_CTL], bs,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, out_l, 0u, diag_count, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Synchronous Metal GPU / CPU / AUTO / HETERO APIs
// ---------------------------------------------------------------------------

// UBSan-safe 8-byte aligned host pointer acquisition for 4-byte-aligned off4=4u
typedef struct hom_host_view {
    void *ptr;
    void *dst_unaligned;
    size_t bytes;
    int owned;
} hom_host_view;

static int hom_view_read(id<MTLBuffer> buf, size_t off, size_t bytes,
                         hom_host_view *v)
{
    memset(v, 0, sizeof *v);
    uint8_t *raw = (uint8_t *)buf.contents + off;
    if (((uintptr_t)raw & 7u) == 0u) {
        v->ptr = raw;
        return 1;
    }
    void *p = NULL;
    if (posix_memalign(&p, 64u, bytes > 64u ? bytes : 64u) != 0) return 0;
    memcpy(p, raw, bytes);
    v->ptr = p;
    v->bytes = bytes;
    v->owned = 1;
    return 1;
}

static int hom_view_write(id<MTLBuffer> buf, size_t off, size_t bytes,
                          hom_host_view *v)
{
    memset(v, 0, sizeof *v);
    uint8_t *raw = (uint8_t *)buf.contents + off;
    if (((uintptr_t)raw & 7u) == 0u) {
        v->ptr = raw;
        return 1;
    }
    void *p = NULL;
    if (posix_memalign(&p, 64u, bytes > 64u ? bytes : 64u) != 0) return 0;
    v->ptr = p;
    v->dst_unaligned = raw;
    v->bytes = bytes;
    v->owned = 1;
    return 1;
}

static void hom_view_commit_and_free(hom_host_view *v, int do_copy_back)
{
    if (v->owned) {
        if (do_copy_back && v->dst_unaligned != NULL) {
            memcpy(v->dst_unaligned, v->ptr, v->bytes);
        }
        free(v->ptr);
    }
    memset(v, 0, sizeof *v);
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a != BM_OK) return a;
    return b;
}

// 1. Synchronous RNS-NTT / INTT
bm_status bm_gpu_hom_ntt_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                             bm_hom_buf in, bm_hom_buf out, uint32_t batch,
                             uint32_t limb_start, uint32_t limb_count,
                             int inverse, const bm_hom_params *params,
                             bm_hom_info *info)
{
    if (ctx == NULL || hom == NULL || batch == 0u || limb_count == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_NONE);
    if (pst != BM_OK) return pst;
    const uint32_t total_l =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    if (batch > BM_HOM_MAX_BATCH || limb_start >= total_l ||
        limb_count > total_l - limb_start) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    uint64_t flat = 0ull, bytes = 0ull;
    if (mul_u64_ovf((uint64_t)batch, limb_count, &flat) ||
        mul_u64_ovf(flat, (uint64_t)N * 8ull, &bytes) ||
        bytes > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)in.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        if (!check_range(bi, in.off, (size_t)bytes) ||
            !check_range(bo, out.off, (size_t)bytes)) {
            return BM_ERR_ARG;
        }
        const int in_place = (bi == bo && in.off == out.off);
        if (!in_place &&
            bufs_overlap(bi, in.off, (size_t)bytes, bo, out.off, (size_t)bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(bi) || is_private_buf(bo);
        if (any_priv && (ctx->mode == BM_HOM_CPU || ctx->mode == BM_HOM_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_hom_mode eff = resolve_mode(ctx, any_priv, flat * N, 32768ull);
        if (eff == BM_HOM_CPU) {
            hom_host_view vi, vo;
            if (!hom_view_read(bi, in.off, (size_t)bytes, &vi)) return BM_ERR_MEMORY;
            if (in_place) {
                vo = vi;
                vo.dst_unaligned = vi.owned ? ((uint8_t *)bo.contents + out.off) : NULL;
            } else if (!hom_view_write(bo, out.off, (size_t)bytes, &vo)) {
                hom_view_commit_and_free(&vi, 0);
                return BM_ERR_MEMORY;
            }
            bm_status st = bm_cpu_hom_ntt_u64(
                hom, (const uint64_t *)vi.ptr, (uint64_t *)vo.ptr, batch,
                limb_start, limb_count, inverse, params, info);
            if (in_place) {
                hom_view_commit_and_free(&vo, st == BM_OK);
            } else {
                hom_view_commit_and_free(&vi, 0);
                hom_view_commit_and_free(&vo, st == BM_OK);
            }
            return st;
        }
        if (!ntt_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;

        // BM_HOM_HETERO: split across flat = batch * limb_count polynomials!
        if (eff == BM_HOM_HETERO && flat > 1u && ((in.off & 7u) == 0u) &&
            ((out.off & 7u) == 0u)) {
            const int hop = inverse ? HOP_NTT_INV : HOP_NTT_FWD;
            const uint64_t key = shape_key(1u, (uint32_t)flat, N,
                                           (uint32_t)(inverse ? 1u : 0u));
            const uint64_t row_b = (uint64_t)N * 8ull;
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, hop, key);
            const double frac = hetero_choose_frac(ctx, hop, key,
                                                   (double)flat, 0.72);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, hop, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_hom_ntt_u64(
                    hom, (const uint64_t *)((const uint8_t *)bi.contents + in.off),
                    (uint64_t *)((uint8_t *)bo.contents + out.off), batch,
                    limb_start, limb_count, inverse, params, info);
            }
            const uint32_t g_cnt =
                align_hetero_split((uint32_t)flat, frac, out.off, row_b);
            if (g_cnt > 0u && g_cnt < (uint32_t)flat) {
                hom_need need;
                memset(&need, 0, sizeof need);
                ntt_scratch_need(&need, N, g_cnt);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    (cb != nil) ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                enc_ntt_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, bi,
                             (uint32_t)(in.off >> 2), bo,
                             (uint32_t)(out.off >> 2), g_cnt, limb_start,
                             limb_count, NULL, inverse, 0u);
                [enc endEncoding];
                const int need_ts = want_cal || info != NULL;
                uint64_t sig = 0ull;
                const uint64_t t_sub = bm_cpu_now_ns();
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t *pi_ptr =
                    (const uint64_t *)((const uint8_t *)bi.contents + in.off);
                uint64_t *po_ptr =
                    (uint64_t *)((uint8_t *)bo.contents + out.off);
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_hom_cpu_ntt_flat_range(
                    hom, pi_ptr, po_ptr, limb_start, limb_count, g_cnt,
                    (uint32_t)flat, inverse, bm_hom_resolve_threads(params));
                const uint64_t tc1 = bm_cpu_now_ns();
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, hop, key, (double)g_cnt,
                                  (double)((uint32_t)flat - g_cnt), gns,
                                  tc1 - tc0, lns, need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_cnt;
                    info->cpu_items = (uint32_t)flat - g_cnt;
                    info->out_level = limb_count;
                    info->ops = N;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = bytes;
                    info->bytes_out = bytes;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        // Pure GPU
        pthread_mutex_lock(&ctx->lock);
        hom_need need;
        memset(&need, 0, sizeof need);
        ntt_scratch_need(&need, N, (uint32_t)flat);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            (cb != nil) ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_ntt_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, bi,
                     (uint32_t)(in.off >> 2), bo, (uint32_t)(out.off >> 2),
                     (uint32_t)flat, limb_start, limb_count, NULL, inverse, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)flat;
            info->out_level = limb_count;
            info->ops = N;
            info->gpu_ns = gpu_ns;
            info->bytes_in = bytes;
            info->bytes_out = bytes;
        }
        return BM_OK;
    }
}

// 2A. Synchronous FastBConv
bm_status bm_gpu_hom_bconv_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                               bm_hom_buf in, bm_hom_buf out, uint32_t batch,
                               uint32_t src_start, uint32_t src_count,
                               uint32_t dst_start, uint32_t dst_count,
                               const bm_hom_params *params, bm_hom_info *info)
{
    if (ctx == NULL || hom == NULL || batch == 0u || src_count == 0u ||
        dst_count == 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = BM_HOM_FLAG_EXACT | BM_HOM_FLAG_CENTERED;
    bm_status pst = bm_hom_params_check(params, allowed);
    if (pst != BM_OK) return pst;
    const uint32_t flags = (params != NULL) ? params->flags : 0u;
    if ((flags & BM_HOM_FLAG_EXACT) != 0u &&
        (flags & BM_HOM_FLAG_CENTERED) != 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t total_l =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    if (batch > BM_HOM_MAX_BATCH || src_count > BM_HOM_MAX_Q_LIMBS ||
        dst_count > BM_HOM_MAX_Q_LIMBS || src_start >= total_l ||
        src_count > total_l - src_start || dst_start >= total_l ||
        dst_count > total_l - dst_start) {
        return BM_ERR_RANGE;
    }
    if (src_start < dst_start + dst_count && dst_start < src_start + src_count) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    uint64_t in_b = 0ull, out_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * src_count, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * dst_count, (uint64_t)N * 8ull, &out_b) ||
        in_b > BM_HOM_MAX_BYTES || out_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)in.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        if (!check_range(bi, in.off, (size_t)in_b) ||
            !check_range(bo, out.off, (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bi, in.off, (size_t)in_b, bo, out.off, (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(bi) || is_private_buf(bo);
        if (any_priv && (ctx->mode == BM_HOM_CPU || ctx->mode == BM_HOM_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_hom_mode eff = resolve_mode(
            ctx, any_priv, (uint64_t)batch * src_count * dst_count * N,
            65536ull);
        if (eff == BM_HOM_CPU) {
            hom_host_view vi, vo;
            if (!hom_view_read(bi, in.off, (size_t)in_b, &vi)) return BM_ERR_MEMORY;
            if (!hom_view_write(bo, out.off, (size_t)out_b, &vo)) {
                hom_view_commit_and_free(&vi, 0);
                return BM_ERR_MEMORY;
            }
            bm_status st = bm_cpu_hom_bconv_u64(
                hom, (const uint64_t *)vi.ptr, (uint64_t *)vo.ptr, batch,
                src_start, src_count, dst_start, dst_count, params, info);
            hom_view_commit_and_free(&vi, 0);
            hom_view_commit_and_free(&vo, st == BM_OK);
            return st;
        }
        if (!bconv_psos_ok(lazy_cache_get(ctx))) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;
        const uint32_t mode =
            ((flags & BM_HOM_FLAG_CENTERED) != 0u)
                ? 2u
                : (((flags & BM_HOM_FLAG_EXACT) != 0u) ? 1u : 0u);

        // BM_HOM_HETERO: split across batch (if batch > 1) OR across dst limbs (if batch == 1 && dst_count > 1)
        const uint32_t split_n = (batch > 1u) ? batch : dst_count;
        const uint64_t row_b =
            (batch > 1u) ? ((uint64_t)dst_count * N * 8ull) : ((uint64_t)N * 8ull);
        if (eff == BM_HOM_HETERO && split_n > 1u && ((in.off & 7u) == 0u) &&
            ((out.off & 7u) == 0u)) {
            const uint64_t key =
                shape_key(2u, batch, (src_count << 8) | dst_count, N | (mode << 24));
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_BCONV, key);
            const double frac = hetero_choose_frac(ctx, HOP_BCONV, key,
                                                   (double)split_n, 0.80);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_BCONV, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_hom_bconv_u64(
                    hom, (const uint64_t *)((const uint8_t *)bi.contents + in.off),
                    (uint64_t *)((uint8_t *)bo.contents + out.off), batch,
                    src_start, src_count, dst_start, dst_count, params, info);
            }
            const uint32_t g_cnt =
                align_hetero_split(split_n, frac, out.off, row_b);
            if (g_cnt > 0u && g_cnt < split_n) {
                hom_need need;
                memset(&need, 0, sizeof need);
                bconv_scratch_need(&need, 1u);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    (cb != nil) ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                uint32_t src_idx[32], dst_idx[32];
                for (uint32_t i = 0u; i < src_count; i++) src_idx[i] = src_start + i;
                const uint32_t g_batch = (batch > 1u) ? g_cnt : 1u;
                const uint32_t g_dst = (batch > 1u) ? dst_count : g_cnt;
                for (uint32_t i = 0u; i < g_dst; i++) dst_idx[i] = dst_start + i;
                uint32_t pcur = 0u;
                enc_bconv_indexed(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                  hom, bi, (uint32_t)(in.off >> 2), src_count,
                                  0u, bo, (uint32_t)(out.off >> 2), dst_count,
                                  g_batch, src_idx, src_count, dst_idx, NULL,
                                  g_dst, mode, &pcur);
                [enc endEncoding];
                const int need_ts = want_cal || info != NULL;
                uint64_t sig = 0ull;
                const uint64_t t_sub = bm_cpu_now_ns();
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t *pi_ptr =
                    (const uint64_t *)((const uint8_t *)bi.contents + in.off);
                uint64_t *po_ptr =
                    (uint64_t *)((uint8_t *)bo.contents + out.off);
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst;
                if (batch > 1u) {
                    cst = bm_hom_cpu_bconv_range(
                        hom, pi_ptr, po_ptr, src_start, src_count, dst_start,
                        dst_count, g_cnt, batch, flags,
                        bm_hom_resolve_threads(params));
                } else {
                    cst = bm_hom_cpu_bconv_range(
                        hom, pi_ptr, po_ptr + (size_t)g_cnt * N, src_start,
                        src_count, dst_start + g_cnt, dst_count - g_cnt, 0u, 1u,
                        flags, bm_hom_resolve_threads(params));
                }
                const uint64_t tc1 = bm_cpu_now_ns();
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, HOP_BCONV, key, (double)g_cnt,
                                  (double)(split_n - g_cnt), gns, tc1 - tc0,
                                  lns, need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_cnt;
                    info->cpu_items = split_n - g_cnt;
                    info->out_level = dst_count;
                    info->ops = N;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = in_b;
                    info->bytes_out = out_b;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        // Pure GPU
        pthread_mutex_lock(&ctx->lock);
        hom_need need;
        memset(&need, 0, sizeof need);
        bconv_scratch_need(&need, 1u);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            (cb != nil) ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        uint32_t src_idx[32], dst_idx[32];
        for (uint32_t i = 0u; i < src_count; i++) src_idx[i] = src_start + i;
        for (uint32_t i = 0u; i < dst_count; i++) dst_idx[i] = dst_start + i;
        uint32_t pcur = 0u;
        enc_bconv_indexed(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, bi,
                          (uint32_t)(in.off >> 2), src_count, 0u, bo,
                          (uint32_t)(out.off >> 2), dst_count, batch, src_idx,
                          src_count, dst_idx, NULL, dst_count, mode, &pcur);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->out_level = dst_count;
            info->ops = N;
            info->gpu_ns = gpu_ns;
            info->bytes_in = in_b;
            info->bytes_out = out_b;
        }
        return BM_OK;
    }
}

// 2B. Synchronous Rescale
bm_status bm_gpu_hom_rescale_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                 bm_hom_buf in, bm_hom_buf out, uint32_t batch,
                                 uint32_t level, const bm_hom_params *params,
                                 bm_hom_info *info)
{
    if (ctx == NULL || hom == NULL || batch == 0u) return BM_ERR_ARG;
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_CENTERED);
    if (pst != BM_OK) return pst;
    if (batch > BM_HOM_MAX_BATCH || level < 2u ||
        level > bm_hom_context_q_count(hom)) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t out_l = level - 1u;
    uint64_t in_b = 0ull, out_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * level, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * out_l, (uint64_t)N * 8ull, &out_b) ||
        in_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    const int centered =
        (params != NULL && (params->flags & BM_HOM_FLAG_CENTERED) != 0u) ? 1 : 0;
    @autoreleasepool {
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)in.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        if (!check_range(bi, in.off, (size_t)in_b) ||
            !check_range(bo, out.off, (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bi, in.off, (size_t)in_b, bo, out.off, (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(bi) || is_private_buf(bo);
        if (any_priv && (ctx->mode == BM_HOM_CPU || ctx->mode == BM_HOM_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_hom_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * level * N, 32768ull);
        if (eff == BM_HOM_CPU) {
            hom_host_view vi, vo;
            if (!hom_view_read(bi, in.off, (size_t)in_b, &vi)) return BM_ERR_MEMORY;
            if (!hom_view_write(bo, out.off, (size_t)out_b, &vo)) {
                hom_view_commit_and_free(&vi, 0);
                return BM_ERR_MEMORY;
            }
            bm_status st = bm_cpu_hom_rescale_u64(
                hom, (const uint64_t *)vi.ptr, (uint64_t *)vo.ptr, batch, level,
                params, info);
            hom_view_commit_and_free(&vi, 0);
            hom_view_commit_and_free(&vo, st == BM_OK);
            return st;
        }
        if (!rescale_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;

        if (eff == BM_HOM_HETERO && batch > 1u && ((in.off & 7u) == 0u) &&
            ((out.off & 7u) == 0u)) {
            const uint64_t key =
                shape_key(3u, batch, level, N | ((uint32_t)centered << 24));
            const uint64_t row_b = (uint64_t)out_l * N * 8ull;
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_RESCALE, key);
            const double frac = hetero_choose_frac(ctx, HOP_RESCALE, key,
                                                   (double)batch, 0.72);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_RESCALE, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_hom_rescale_u64(
                    hom, (const uint64_t *)((const uint8_t *)bi.contents + in.off),
                    (uint64_t *)((uint8_t *)bo.contents + out.off), batch, level,
                    params, info);
            }
            const uint32_t g_cnt =
                align_hetero_split(batch, frac, out.off, row_b);
            if (g_cnt > 0u && g_cnt < batch) {
                hom_need need;
                memset(&need, 0, sizeof need);
                rescale_scratch_need(&need, N, g_cnt, level);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    (cb != nil) ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                enc_rescale_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom,
                                 bi, (uint32_t)(in.off >> 2), bo,
                                 (uint32_t)(out.off >> 2), g_cnt, level,
                                 centered);
                [enc endEncoding];
                const int need_ts = want_cal || info != NULL;
                uint64_t sig = 0ull;
                const uint64_t t_sub = bm_cpu_now_ns();
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_hom_cpu_rescale_range(
                    hom, (const uint64_t *)((const uint8_t *)bi.contents + in.off),
                    (uint64_t *)((uint8_t *)bo.contents + out.off), level, g_cnt,
                    batch, centered, bm_hom_resolve_threads(params));
                const uint64_t tc1 = bm_cpu_now_ns();
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, HOP_RESCALE, key, (double)g_cnt,
                                  (double)(batch - g_cnt), gns, tc1 - tc0, lns,
                                  need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_cnt;
                    info->cpu_items = batch - g_cnt;
                    info->out_level = out_l;
                    info->ops = N;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = in_b;
                    info->bytes_out = out_b;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        pthread_mutex_lock(&ctx->lock);
        hom_need need;
        memset(&need, 0, sizeof need);
        rescale_scratch_need(&need, N, batch, level);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            (cb != nil) ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_rescale_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, bi,
                         (uint32_t)(in.off >> 2), bo, (uint32_t)(out.off >> 2),
                         batch, level, centered);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->out_level = out_l;
            info->ops = N;
            info->gpu_ns = gpu_ns;
            info->bytes_in = in_b;
            info->bytes_out = out_b;
        }
        return BM_OK;
    }
}

// 3A. Synchronous Fused Ciphertext Mul + Hybrid Relinearization (+ Rescale)
bm_status bm_gpu_hom_mul_relin_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                   bm_hom_buf ct_a, bm_hom_buf ct_b,
                                   bm_hom_buf evk_relin, bm_hom_buf ct_out,
                                   uint32_t batch, uint32_t level,
                                   const bm_hom_params *params,
                                   bm_hom_info *info)
{
    if (ctx == NULL || hom == NULL || batch == 0u) return BM_ERR_ARG;
    const uint32_t allowed = BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED;
    bm_status pst = bm_hom_params_check(params, allowed);
    if (pst != BM_OK) return pst;
    const uint32_t flags = (params != NULL) ? params->flags : 0u;
    const int do_res = (flags & BM_HOM_FLAG_RESCALE) != 0u;
    if ((flags & BM_HOM_FLAG_CENTERED) != 0u && !do_res) return BM_ERR_ARG;
    if (bm_hom_context_p_count(hom) == 0u || batch > BM_HOM_MAX_BATCH ||
        level == 0u || level > bm_hom_context_q_count(hom) ||
        (do_res && level < 2u)) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t out_l = do_res ? (level - 1u) : level;
    const uint32_t M_full =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    uint64_t in_b = 0ull, out_b = 0ull, evk_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 2ull * level, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * 2ull * out_l, (uint64_t)N * 8ull,
                    &out_b) ||
        mul_u64_ovf((uint64_t)bm_hom_context_dnum(hom) * 2ull * M_full,
                    (uint64_t)N * 8ull, &evk_b) ||
        in_b > BM_HOM_MAX_BYTES || evk_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)ct_a.buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)ct_b.buf;
        id<MTLBuffer> be = (__bridge id<MTLBuffer>)evk_relin.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)ct_out.buf;
        if (!check_range(ba, ct_a.off, (size_t)in_b) ||
            !check_range(bb, ct_b.off, (size_t)in_b) ||
            !check_range(be, evk_relin.off, (size_t)evk_b) ||
            !check_range(bo, ct_out.off, (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, ct_out.off, (size_t)out_b, ba, ct_a.off,
                         (size_t)in_b) ||
            bufs_overlap(bo, ct_out.off, (size_t)out_b, bb, ct_b.off,
                         (size_t)in_b) ||
            bufs_overlap(bo, ct_out.off, (size_t)out_b, be, evk_relin.off,
                         (size_t)evk_b)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ba) || is_private_buf(bb) ||
                             is_private_buf(be) || is_private_buf(bo);
        if (any_priv && (ctx->mode == BM_HOM_CPU || ctx->mode == BM_HOM_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_hom_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * level * N, 16384ull);
        if (eff == BM_HOM_CPU) {
            hom_host_view va, vb, ve, vo;
            if (!hom_view_read(ba, ct_a.off, (size_t)in_b, &va)) return BM_ERR_MEMORY;
            if (!hom_view_read(bb, ct_b.off, (size_t)in_b, &vb)) {
                hom_view_commit_and_free(&va, 0);
                return BM_ERR_MEMORY;
            }
            if (!hom_view_read(be, evk_relin.off, (size_t)evk_b, &ve)) {
                hom_view_commit_and_free(&va, 0);
                hom_view_commit_and_free(&vb, 0);
                return BM_ERR_MEMORY;
            }
            if (!hom_view_write(bo, ct_out.off, (size_t)out_b, &vo)) {
                hom_view_commit_and_free(&va, 0);
                hom_view_commit_and_free(&vb, 0);
                hom_view_commit_and_free(&ve, 0);
                return BM_ERR_MEMORY;
            }
            bm_status st = bm_cpu_hom_mul_relin_u64(
                hom, (const uint64_t *)va.ptr, (const uint64_t *)vb.ptr,
                (const uint64_t *)ve.ptr, (uint64_t *)vo.ptr, batch, level,
                params, info);
            hom_view_commit_and_free(&va, 0);
            hom_view_commit_and_free(&vb, 0);
            hom_view_commit_and_free(&ve, 0);
            hom_view_commit_and_free(&vo, st == BM_OK);
            return st;
        }
        if (!ks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;

        const uint32_t alpha = bm_hom_context_digit_size(hom);
        const uint32_t active_dnum = (level + alpha - 1u) / alpha;

        // BM_HOM_HETERO batch > 1: 128B-disjoint ciphertext batch split
        if (eff == BM_HOM_HETERO && batch > 1u && ((ct_a.off & 7u) == 0u) &&
            ((ct_b.off & 7u) == 0u) && ((evk_relin.off & 7u) == 0u) &&
            ((ct_out.off & 7u) == 0u)) {
            const uint64_t key =
                shape_key(4u, batch, level, N | (flags << 24));
            const uint64_t row_b = (uint64_t)2ull * out_l * N * 8ull;
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_MUL_RELIN, key);
            const double frac = hetero_choose_frac(ctx, HOP_MUL_RELIN, key,
                                                   (double)batch, 0.78);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_MUL_RELIN, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_hom_mul_relin_u64(
                    hom,
                    (const uint64_t *)((const uint8_t *)ba.contents + ct_a.off),
                    (const uint64_t *)((const uint8_t *)bb.contents + ct_b.off),
                    (const uint64_t *)((const uint8_t *)be.contents +
                                       evk_relin.off),
                    (uint64_t *)((uint8_t *)bo.contents + ct_out.off), batch,
                    level, params, info);
            }
            const uint32_t g_cnt =
                align_hetero_split(batch, frac, ct_out.off, row_b);
            if (g_cnt > 0u && g_cnt < batch) {
                hom_need need;
                memset(&need, 0, sizeof need);
                ks_scratch_need(&need, hom, g_cnt, level, active_dnum, 1u);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    (cb != nil) ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                uint32_t pcur = 0u;
                enc_mul_relin_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                   hom, ba, (uint32_t)(ct_a.off >> 2), bb,
                                   (uint32_t)(ct_b.off >> 2), be,
                                   (uint32_t)(evk_relin.off >> 2), bo,
                                   (uint32_t)(ct_out.off >> 2), g_cnt, level,
                                   flags, &pcur);
                [enc endEncoding];
                const int need_ts = want_cal || info != NULL;
                uint64_t sig = 0ull;
                const uint64_t t_sub = bm_cpu_now_ns();
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_hom_cpu_mul_relin_range(
                    hom,
                    (const uint64_t *)((const uint8_t *)ba.contents + ct_a.off),
                    (const uint64_t *)((const uint8_t *)bb.contents + ct_b.off),
                    (const uint64_t *)((const uint8_t *)be.contents +
                                       evk_relin.off),
                    (uint64_t *)((uint8_t *)bo.contents + ct_out.off), level,
                    g_cnt, batch, flags, bm_hom_resolve_threads(params));
                const uint64_t tc1 = bm_cpu_now_ns();
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, HOP_MUL_RELIN, key, (double)g_cnt,
                                  (double)(batch - g_cnt), gns, tc1 - tc0, lns,
                                  need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_cnt;
                    info->cpu_items = batch - g_cnt;
                    info->out_level = out_l;
                    info->ops = N;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = in_b * 2ull + evk_b;
                    info->bytes_out = out_b;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        // BM_HOM_HETERO batch == 1 && active_dnum >= 2: collaborative digit split
        // vs pure 1-CB GPU (adaptive wall-time selector + user_split_frac override)
        if (eff == BM_HOM_HETERO && batch == 1u && active_dnum >= 2u &&
            ((ct_a.off & 7u) == 0u) && ((ct_b.off & 7u) == 0u) &&
            ((evk_relin.off & 7u) == 0u) && ((ct_out.off & 7u) == 0u)) {
            const uint64_t key =
                shape_key(40u, active_dnum, level, N | (flags << 24));
            pthread_mutex_lock(&ctx->lock);
            hom_hetero_state *tr = &ctx->hetero[HOP_MUL_RELIN];
            if (tr->key != key) {
                memset(tr, 0, sizeof *tr);
                tr->key = key;
            }
            const int forced = ctx->user_split_frac > 0.0f;
            const int measure_split =
                !forced && (tr->calls < 4u || tr->recal == 2u);
            const int measure_gpu =
                !forced && ((tr->calls >= 4u && tr->calls < 8u) ||
                            tr->recal == 1u);
            const int do_split = forced || measure_split ||
                                 (!measure_gpu && tr->use_gpu_only == 0u &&
                                  tr->split_wall_ns > 0.0);
            if (do_split) {
                const double f = forced ? (double)ctx->user_split_frac : 0.75;
                int64_t gd = llround(f * (double)active_dnum);
                if (gd < 1) gd = 1;
                if (gd >= (int64_t)active_dnum) gd = (int64_t)active_dnum - 1;
                const uint32_t g_d = (uint32_t)gd;
                const uint32_t L_full = bm_hom_context_q_count(hom);
                const uint32_t K = bm_hom_context_p_count(hom);
                const uint32_t active_m = level + K;
                const size_t acc_b = (size_t)active_m * N * 8u;
                hom_need need;
                memset(&need, 0, sizeof need);
                ks_scratch_need(&need, hom, 1u, level, g_d, 2u);
                bump(&need.sh[SH_ACC0_CPU], acc_b);
                bump(&need.sh[SH_ACC1_CPU], acc_b);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                const uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 =
                    (cb1 != nil) ? [cb1 computeCommandEncoder] : nil;
                if (cb1 == nil || enc1 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                uint32_t pcur = 0u;
                // CB1: tensor + GPU digits [0, g_d) -> SC_ACC0, SC_ACC1
                {
                    HomTensorP tp = {N, 1u, level, (uint32_t)(ct_a.off >> 2),
                                     (uint32_t)(ct_b.off >> 2), 0u};
                    [enc1 setComputePipelineState:hom_pso(lazy_cache_get(ctx), K_TENSOR)];
                    [enc1 setBuffer:ba offset:0 atIndex:0];
                    [enc1 setBuffer:bb offset:0 atIndex:1];
                    [enc1 setBuffer:ctx->sync_scratch->_priv[SC_T0] offset:0 atIndex:2];
                    [enc1 setBuffer:ctx->sync_scratch->_priv[SC_T1] offset:0 atIndex:3];
                    [enc1 setBuffer:ctx->sync_scratch->_priv[SC_T2] offset:0 atIndex:4];
                    [enc1 setBuffer:cbufs.meta offset:0 atIndex:5];
                    [enc1 setBytes:&tp length:sizeof tp atIndex:6];
                    [enc1 dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), level, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                enc_modup_digits(enc1, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                 hom, ctx->sync_scratch->_priv[SC_T2], 0u,
                                 ctx->sync_scratch->_priv[SC_WDIGITS], 1u,
                                 level, 0u, g_d, &pcur);
                {
                    HomKsAccP kp;
                    memset(&kp, 0, sizeof kp);
                    kp.N = N;
                    kp.lg_n = bm_hom_ctx_lg_n(hom);
                    kp.batch = 1u;
                    kp.level = level;
                    kp.q_full = L_full;
                    kp.k_cnt = K;
                    kp.d_start = 0u;
                    kp.d_cnt = g_d;
                    kp.dnum_full = bm_hom_context_dnum(hom);
                    kp.evk_off_w = (uint32_t)(evk_relin.off >> 2);
                    [enc1 setComputePipelineState:hom_pso(lazy_cache_get(ctx), K_KS_ACC)];
                    [enc1 setBuffer:ctx->sync_scratch->_priv[SC_WDIGITS] offset:0 atIndex:0];
                    [enc1 setBuffer:be offset:0 atIndex:1];
                    [enc1 setBuffer:ctx->sync_scratch->_priv[SC_ACC0] offset:0 atIndex:2];
                    [enc1 setBuffer:ctx->sync_scratch->_priv[SC_ACC1] offset:0 atIndex:3];
                    [enc1 setBuffer:cbufs.meta offset:0 atIndex:4];
                    [enc1 setBytes:&kp length:sizeof kp atIndex:5];
                    [enc1 dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), active_m, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc1 endEncoding];
                uint64_t sig1 = 0ull;
                if (info == NULL) {
                    sig1 = ++ctx->signal;
                    [cb1 encodeSignalEvent:ctx->event value:sig1];
                }
                [cb1 commit];

                // Concurrently on 10-core CPU: compute t2 for limbs [g_d*alpha, level)
                // and run ModUp + KS for digits [g_d, active_dnum) into SH_ACC{0,1}_CPU
                uint64_t *t2_cpu =
                    (uint64_t *)malloc((size_t)level * N * sizeof(uint64_t));
                bm_status cst = (t2_cpu != NULL) ? BM_OK : BM_ERR_MEMORY;
                if (cst == BM_OK) {
                    const uint64_t *a1 =
                        (const uint64_t *)((const uint8_t *)ba.contents +
                                           ct_a.off) +
                        (size_t)level * N;
                    const uint64_t *b1 =
                        (const uint64_t *)((const uint8_t *)bb.contents +
                                           ct_b.off) +
                        (size_t)level * N;
                    const uint64_t *primes = bm_hom_ctx_primes(hom);
                    const uint32_t limb0 = g_d * alpha;
                    for (uint32_t j = limb0; j < level; j++) {
                        const uint64_t q = primes[j];
                        const size_t o = (size_t)j * N;
                        for (uint32_t i = 0u; i < N; i++) {
                            t2_cpu[o + i] =
                                (uint64_t)(((__uint128_t)(a1[o + i] % q) *
                                            (b1[o + i] % q)) %
                                           q);
                        }
                    }
                    cst = bm_hom_cpu_ks_digits(
                        hom, t2_cpu,
                        (const uint64_t *)((const uint8_t *)be.contents +
                                           evk_relin.off),
                        level, g_d, active_dnum, 1u,
                        (uint64_t *)ctx->sync_scratch->_sh[SH_ACC0_CPU].contents,
                        (uint64_t *)ctx->sync_scratch->_sh[SH_ACC1_CPU].contents,
                        bm_hom_resolve_threads(params));
                    free(t2_cpu);
                }

                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (info != NULL) {
                    [cb1 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb1.GPUEndTime > cb1.GPUStartTime &&
                               cb1.GPUStartTime > 0.0) {
                        gpu_ns += (cb1.GPUEndTime - cb1.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig1);
                    if (gst == BM_OK &&
                        cb1.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                if (gst == BM_OK && cst == BM_OK) {
                    // CB2: add CPU digits into SC_ACC{0,1} + ModDown (+ optional Rescale)
                    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 =
                        (cb2 != nil) ? [cb2 computeCommandEncoder] : nil;
                    if (cb2 == nil || enc2 == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    HomAddAccP ap = {N, level, L_full, K};
                    [enc2 setComputePipelineState:hom_pso(lazy_cache_get(ctx), K_ADD_ACC)];
                    [enc2 setBuffer:ctx->sync_scratch->_priv[SC_ACC0] offset:0 atIndex:0];
                    [enc2 setBuffer:ctx->sync_scratch->_sh[SH_ACC0_CPU] offset:0 atIndex:1];
                    [enc2 setBuffer:cbufs.meta offset:0 atIndex:2];
                    [enc2 setBytes:&ap length:sizeof ap atIndex:3];
                    [enc2 dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), active_m, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc2 setBuffer:ctx->sync_scratch->_priv[SC_ACC1] offset:0 atIndex:0];
                    [enc2 setBuffer:ctx->sync_scratch->_sh[SH_ACC1_CPU] offset:0 atIndex:1];
                    [enc2 dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), active_m, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    id<MTLBuffer> md_dst =
                        do_res ? ctx->sync_scratch->_priv[SC_TMP_CT] : bo;
                    const uint32_t md_off =
                        do_res ? 0u : (uint32_t)(ct_out.off >> 2);
                    enc_moddown_poly(enc2, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                     hom, ctx->sync_scratch->_priv[SC_ACC0],
                                     ctx->sync_scratch->_priv[SC_T0], 0u, 1,
                                     md_dst, md_off, 2u, 0u, 1u, level, &pcur);
                    enc_moddown_poly(enc2, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                     hom, ctx->sync_scratch->_priv[SC_ACC1],
                                     ctx->sync_scratch->_priv[SC_T1], 0u, 1,
                                     md_dst, md_off, 2u, 1u, 1u, level, &pcur);
                    if (do_res) {
                        const int cent =
                            ((flags & BM_HOM_FLAG_CENTERED) != 0u) ? 1 : 0;
                        enc_rescale_into(enc2, lazy_cache_get(ctx), cbufs,
                                         ctx->sync_scratch, hom,
                                         ctx->sync_scratch->_priv[SC_TMP_CT],
                                         0u, bo, (uint32_t)(ct_out.off >> 2),
                                         2u, level, cent);
                    }
                    [enc2 endEncoding];
                    gst = commit_and_wait_locked(ctx, cb2,
                                                 info != NULL ? &gpu_ns : NULL);
                }
                const uint64_t tw1 = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK && !forced) {
                    hetero_collab_tick(tr, (double)(tw1 - tw0), 1,
                                       measure_split);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_d;
                    info->cpu_items = active_dnum - g_d;
                    info->out_level = out_l;
                    info->ops = N;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = in_b * 2ull + evk_b;
                    info->bytes_out = out_b;
                }
                return BM_OK;
            }
            // Fall through to pure 1-CB GPU (recording gpu_wall_ns under lock)
            const uint64_t tg0 = bm_cpu_now_ns();
            hom_need need;
            memset(&need, 0, sizeof need);
            ks_scratch_need(&need, hom, 1u, level, active_dnum, 1u);
            if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                (cb != nil) ? [cb computeCommandEncoder] : nil;
            if (cb == nil || enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            uint32_t pcur = 0u;
            enc_mul_relin_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom,
                               ba, (uint32_t)(ct_a.off >> 2), bb,
                               (uint32_t)(ct_b.off >> 2), be,
                               (uint32_t)(evk_relin.off >> 2), bo,
                               (uint32_t)(ct_out.off >> 2), 1u, level, flags,
                               &pcur);
            [enc endEncoding];
            double gpu_ns = 0.0;
            bm_status gst =
                commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
            const uint64_t tg1 = bm_cpu_now_ns();
            if (gst == BM_OK && !forced) {
                hetero_collab_tick(tr, (double)(tg1 - tg0), 0, measure_gpu);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (gst != BM_OK) return gst;
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = 1u;
                info->out_level = out_l;
                info->ops = N;
                info->gpu_ns = gpu_ns;
                info->bytes_in = in_b * 2ull + evk_b;
                info->bytes_out = out_b;
            }
            return BM_OK;
        }

        // Pure GPU
        pthread_mutex_lock(&ctx->lock);
        hom_need need;
        memset(&need, 0, sizeof need);
        ks_scratch_need(&need, hom, batch, level, active_dnum, 1u);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            (cb != nil) ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        uint32_t pcur = 0u;
        enc_mul_relin_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, ba,
                           (uint32_t)(ct_a.off >> 2), bb,
                           (uint32_t)(ct_b.off >> 2), be,
                           (uint32_t)(evk_relin.off >> 2), bo,
                           (uint32_t)(ct_out.off >> 2), batch, level, flags,
                           &pcur);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->out_level = out_l;
            info->ops = N;
            info->gpu_ns = gpu_ns;
            info->bytes_in = in_b * 2ull + evk_b;
            info->bytes_out = out_b;
        }
        return BM_OK;
    }
}

// 3B. Synchronous Galois Automorphism + Hybrid Key-Switching Rotation
bm_status bm_gpu_hom_rotate_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                bm_hom_buf ct_in, bm_hom_buf evk_rot,
                                bm_hom_buf ct_out, uint32_t batch,
                                uint32_t level, uint32_t galois_elt,
                                const bm_hom_params *params, bm_hom_info *info)
{
    if (ctx == NULL || hom == NULL || batch == 0u) return BM_ERR_ARG;
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_NONE);
    if (pst != BM_OK) return pst;
    const uint32_t N = bm_hom_context_ring_dim(hom);
    if (bm_hom_context_p_count(hom) == 0u || batch > BM_HOM_MAX_BATCH ||
        level == 0u || level > bm_hom_context_q_count(hom) ||
        (galois_elt & 1u) == 0u || galois_elt >= (N << 1)) {
        return BM_ERR_RANGE;
    }
    const uint32_t M_full =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    uint64_t ct_b = 0ull, evk_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 2ull * level, (uint64_t)N * 8ull, &ct_b) ||
        mul_u64_ovf((uint64_t)bm_hom_context_dnum(hom) * 2ull * M_full,
                    (uint64_t)N * 8ull, &evk_b) ||
        ct_b > BM_HOM_MAX_BYTES || evk_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)ct_in.buf;
        id<MTLBuffer> be = (__bridge id<MTLBuffer>)evk_rot.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)ct_out.buf;
        if (!check_range(bi, ct_in.off, (size_t)ct_b) ||
            !check_range(be, evk_rot.off, (size_t)evk_b) ||
            !check_range(bo, ct_out.off, (size_t)ct_b)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, ct_out.off, (size_t)ct_b, bi, ct_in.off,
                         (size_t)ct_b) ||
            bufs_overlap(bo, ct_out.off, (size_t)ct_b, be, evk_rot.off,
                         (size_t)evk_b)) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(bi) || is_private_buf(be) || is_private_buf(bo);
        if (any_priv && (ctx->mode == BM_HOM_CPU || ctx->mode == BM_HOM_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_hom_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * level * N, 16384ull);
        if (eff == BM_HOM_CPU) {
            hom_host_view vi, ve, vo;
            if (!hom_view_read(bi, ct_in.off, (size_t)ct_b, &vi)) return BM_ERR_MEMORY;
            if (!hom_view_read(be, evk_rot.off, (size_t)evk_b, &ve)) {
                hom_view_commit_and_free(&vi, 0);
                return BM_ERR_MEMORY;
            }
            if (!hom_view_write(bo, ct_out.off, (size_t)ct_b, &vo)) {
                hom_view_commit_and_free(&vi, 0);
                hom_view_commit_and_free(&ve, 0);
                return BM_ERR_MEMORY;
            }
            bm_status st = bm_cpu_hom_rotate_u64(
                hom, (const uint64_t *)vi.ptr, (const uint64_t *)ve.ptr,
                (uint64_t *)vo.ptr, batch, level, galois_elt, params, info);
            hom_view_commit_and_free(&vi, 0);
            hom_view_commit_and_free(&ve, 0);
            hom_view_commit_and_free(&vo, st == BM_OK);
            return st;
        }
        if (!ks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;

        const uint32_t alpha = bm_hom_context_digit_size(hom);
        const uint32_t active_dnum = (level + alpha - 1u) / alpha;

        if (eff == BM_HOM_HETERO && batch > 1u && ((ct_in.off & 7u) == 0u) &&
            ((evk_rot.off & 7u) == 0u) && ((ct_out.off & 7u) == 0u)) {
            const uint64_t key =
                shape_key(5u, batch, level, N ^ (galois_elt == 1u ? 1u : 0u));
            const uint64_t row_b = (uint64_t)2ull * level * N * 8ull;
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_ROTATE, key);
            const double frac = hetero_choose_frac(ctx, HOP_ROTATE, key,
                                                   (double)batch, 0.78);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_ROTATE, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_hom_rotate_u64(
                    hom,
                    (const uint64_t *)((const uint8_t *)bi.contents + ct_in.off),
                    (const uint64_t *)((const uint8_t *)be.contents +
                                       evk_rot.off),
                    (uint64_t *)((uint8_t *)bo.contents + ct_out.off), batch,
                    level, galois_elt, params, info);
            }
            const uint32_t g_cnt =
                align_hetero_split(batch, frac, ct_out.off, row_b);
            if (g_cnt > 0u && g_cnt < batch) {
                hom_need need;
                memset(&need, 0, sizeof need);
                ks_scratch_need(&need, hom, g_cnt, level, active_dnum, 1u);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    (cb != nil) ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                uint32_t pcur = 0u;
                enc_rotate_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom,
                                bi, (uint32_t)(ct_in.off >> 2), be,
                                (uint32_t)(evk_rot.off >> 2), bo,
                                (uint32_t)(ct_out.off >> 2), g_cnt, level,
                                galois_elt, &pcur);
                [enc endEncoding];
                const int need_ts = want_cal || info != NULL;
                uint64_t sig = 0ull;
                const uint64_t t_sub = bm_cpu_now_ns();
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_hom_cpu_rotate_range(
                    hom,
                    (const uint64_t *)((const uint8_t *)bi.contents + ct_in.off),
                    (const uint64_t *)((const uint8_t *)be.contents +
                                       evk_rot.off),
                    (uint64_t *)((uint8_t *)bo.contents + ct_out.off), level,
                    galois_elt, g_cnt, batch, bm_hom_resolve_threads(params));
                const uint64_t tc1 = bm_cpu_now_ns();
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, HOP_ROTATE, key, (double)g_cnt,
                                  (double)(batch - g_cnt), gns, tc1 - tc0, lns,
                                  need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_cnt;
                    info->cpu_items = batch - g_cnt;
                    info->out_level = level;
                    info->ops = N;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = ct_b + evk_b;
                    info->bytes_out = ct_b;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        // BM_HOM_HETERO batch == 1 && active_dnum >= 2 && galois_elt != 1:
        // collaborative digit split vs pure 1-CB GPU
        if (eff == BM_HOM_HETERO && batch == 1u && active_dnum >= 2u &&
            galois_elt != 1u && ((ct_in.off & 7u) == 0u) &&
            ((evk_rot.off & 7u) == 0u) && ((ct_out.off & 7u) == 0u)) {
            const uint64_t key = shape_key(50u, active_dnum, level, N);
            pthread_mutex_lock(&ctx->lock);
            hom_hetero_state *tr = &ctx->hetero[HOP_ROTATE];
            if (tr->key != key) {
                memset(tr, 0, sizeof *tr);
                tr->key = key;
            }
            const int forced = ctx->user_split_frac > 0.0f;
            const int measure_split =
                !forced && (tr->calls < 4u || tr->recal == 2u);
            const int measure_gpu =
                !forced && ((tr->calls >= 4u && tr->calls < 8u) ||
                            tr->recal == 1u);
            const int do_split = forced || measure_split ||
                                 (!measure_gpu && tr->use_gpu_only == 0u &&
                                  tr->split_wall_ns > 0.0);
            if (do_split) {
                const double f = forced ? (double)ctx->user_split_frac : 0.75;
                int64_t gd = llround(f * (double)active_dnum);
                if (gd < 1) gd = 1;
                if (gd >= (int64_t)active_dnum) gd = (int64_t)active_dnum - 1;
                const uint32_t g_d = (uint32_t)gd;
                const uint32_t L_full = bm_hom_context_q_count(hom);
                const uint32_t K = bm_hom_context_p_count(hom);
                const uint32_t active_m = level + K;
                const size_t acc_b = (size_t)active_m * N * 8u;
                hom_need need;
                memset(&need, 0, sizeof need);
                ks_scratch_need(&need, hom, 1u, level, g_d, 2u);
                bump(&need.sh[SH_ACC0_CPU], acc_b);
                bump(&need.sh[SH_ACC1_CPU], acc_b);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                const uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 =
                    (cb1 != nil) ? [cb1 computeCommandEncoder] : nil;
                if (cb1 == nil || enc1 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                uint32_t pcur = 0u;
                // CB1: Galois perm + GPU digits [0, g_d)
                {
                    HomGaloisP gp;
                    memset(&gp, 0, sizeof gp);
                    gp.N = N;
                    gp.lg_n = bm_hom_ctx_lg_n(hom);
                    gp.batch = 1u;
                    gp.level = level;
                    gp.g = galois_elt;
                    gp.in_off_w = (uint32_t)(ct_in.off >> 2);
                    gp.poly_count = 1u;
                    gp.in_stride_p = 2u;
                    gp.out_stride_p = 1u;
                    [enc1 setComputePipelineState:hom_pso(lazy_cache_get(ctx),
                                                          K_GALOIS_PERM)];
                    [enc1 setBuffer:bi offset:0 atIndex:0];
                    [enc1 setBuffer:ctx->sync_scratch->_priv[SC_T0] offset:0 atIndex:1];
                    [enc1 setBuffer:cbufs.meta offset:0 atIndex:2];
                    [enc1 setBytes:&gp length:sizeof gp atIndex:3];
                    [enc1 dispatchThreadgroups:MTLSizeMake(div_up(N, 256u),
                                                           level, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    gp.in_p0 = 1u;
                    [enc1 setBuffer:ctx->sync_scratch->_priv[SC_T1] offset:0 atIndex:1];
                    [enc1 setBytes:&gp length:sizeof gp atIndex:3];
                    [enc1 dispatchThreadgroups:MTLSizeMake(div_up(N, 256u),
                                                           level, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                enc_modup_digits(enc1, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                 hom, ctx->sync_scratch->_priv[SC_T1], 0u,
                                 ctx->sync_scratch->_priv[SC_WDIGITS], 1u,
                                 level, 0u, g_d, &pcur);
                {
                    HomKsAccP kp;
                    memset(&kp, 0, sizeof kp);
                    kp.N = N;
                    kp.lg_n = bm_hom_ctx_lg_n(hom);
                    kp.batch = 1u;
                    kp.level = level;
                    kp.q_full = L_full;
                    kp.k_cnt = K;
                    kp.d_start = 0u;
                    kp.d_cnt = g_d;
                    kp.dnum_full = bm_hom_context_dnum(hom);
                    kp.evk_off_w = (uint32_t)(evk_rot.off >> 2);
                    [enc1 setComputePipelineState:hom_pso(lazy_cache_get(ctx), K_KS_ACC)];
                    [enc1 setBuffer:ctx->sync_scratch->_priv[SC_WDIGITS] offset:0 atIndex:0];
                    [enc1 setBuffer:be offset:0 atIndex:1];
                    [enc1 setBuffer:ctx->sync_scratch->_priv[SC_ACC0] offset:0 atIndex:2];
                    [enc1 setBuffer:ctx->sync_scratch->_priv[SC_ACC1] offset:0 atIndex:3];
                    [enc1 setBuffer:cbufs.meta offset:0 atIndex:4];
                    [enc1 setBytes:&kp length:sizeof kp atIndex:5];
                    [enc1 dispatchThreadgroups:MTLSizeMake(div_up(N, 256u),
                                                           active_m, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc1 endEncoding];
                uint64_t sig1 = 0ull;
                if (info == NULL) {
                    sig1 = ++ctx->signal;
                    [cb1 encodeSignalEvent:ctx->event value:sig1];
                }
                [cb1 commit];

                // Concurrently on 10-core CPU: ModUp + on-the-fly Galois KS for
                // digits [g_d, active_dnum) (zero extra buffer copy)
                const uint64_t *s1 =
                    (const uint64_t *)((const uint8_t *)bi.contents +
                                       ct_in.off) +
                    (size_t)level * N;
                bm_status cst = bm_hom_cpu_ks_digits(
                    hom, s1,
                    (const uint64_t *)((const uint8_t *)be.contents +
                                       evk_rot.off),
                    level, g_d, active_dnum, galois_elt,
                    (uint64_t *)ctx->sync_scratch->_sh[SH_ACC0_CPU].contents,
                    (uint64_t *)ctx->sync_scratch->_sh[SH_ACC1_CPU].contents,
                    bm_hom_resolve_threads(params));

                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (info != NULL) {
                    [cb1 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb1.GPUEndTime > cb1.GPUStartTime &&
                               cb1.GPUStartTime > 0.0) {
                        gpu_ns += (cb1.GPUEndTime - cb1.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig1);
                    if (gst == BM_OK &&
                        cb1.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                if (gst == BM_OK && cst == BM_OK) {
                    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 =
                        (cb2 != nil) ? [cb2 computeCommandEncoder] : nil;
                    if (cb2 == nil || enc2 == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    HomAddAccP ap = {N, level, L_full, K};
                    [enc2 setComputePipelineState:hom_pso(lazy_cache_get(ctx), K_ADD_ACC)];
                    [enc2 setBuffer:ctx->sync_scratch->_priv[SC_ACC0] offset:0 atIndex:0];
                    [enc2 setBuffer:ctx->sync_scratch->_sh[SH_ACC0_CPU] offset:0 atIndex:1];
                    [enc2 setBuffer:cbufs.meta offset:0 atIndex:2];
                    [enc2 setBytes:&ap length:sizeof ap atIndex:3];
                    [enc2 dispatchThreadgroups:MTLSizeMake(div_up(N, 256u),
                                                           active_m, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc2 setBuffer:ctx->sync_scratch->_priv[SC_ACC1] offset:0 atIndex:0];
                    [enc2 setBuffer:ctx->sync_scratch->_sh[SH_ACC1_CPU] offset:0 atIndex:1];
                    [enc2 dispatchThreadgroups:MTLSizeMake(div_up(N, 256u),
                                                           active_m, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_moddown_poly(enc2, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                     hom, ctx->sync_scratch->_priv[SC_ACC0],
                                     ctx->sync_scratch->_priv[SC_T0], 0u, 1, bo,
                                     (uint32_t)(ct_out.off >> 2), 2u, 0u, 1u,
                                     level, &pcur);
                    enc_moddown_poly(enc2, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                     hom, ctx->sync_scratch->_priv[SC_ACC1],
                                     nil, 0u, 0, bo, (uint32_t)(ct_out.off >> 2),
                                     2u, 1u, 1u, level, &pcur);
                    [enc2 endEncoding];
                    gst = commit_and_wait_locked(ctx, cb2,
                                                 info != NULL ? &gpu_ns : NULL);
                }
                const uint64_t tw1 = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK && !forced) {
                    hetero_collab_tick(tr, (double)(tw1 - tw0), 1,
                                       measure_split);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_d;
                    info->cpu_items = active_dnum - g_d;
                    info->out_level = level;
                    info->ops = N;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = ct_b + evk_b;
                    info->bytes_out = ct_b;
                }
                return BM_OK;
            }
            // Fall through to pure 1-CB GPU
            const uint64_t tg0 = bm_cpu_now_ns();
            hom_need need;
            memset(&need, 0, sizeof need);
            ks_scratch_need(&need, hom, 1u, level, active_dnum, 1u);
            if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                (cb != nil) ? [cb computeCommandEncoder] : nil;
            if (cb == nil || enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            uint32_t pcur = 0u;
            enc_rotate_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, bi,
                            (uint32_t)(ct_in.off >> 2), be,
                            (uint32_t)(evk_rot.off >> 2), bo,
                            (uint32_t)(ct_out.off >> 2), 1u, level, galois_elt,
                            &pcur);
            [enc endEncoding];
            double gpu_ns = 0.0;
            bm_status gst =
                commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
            const uint64_t tg1 = bm_cpu_now_ns();
            if (gst == BM_OK && !forced) {
                hetero_collab_tick(tr, (double)(tg1 - tg0), 0, measure_gpu);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (gst != BM_OK) return gst;
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = 1u;
                info->out_level = level;
                info->ops = N;
                info->gpu_ns = gpu_ns;
                info->bytes_in = ct_b + evk_b;
                info->bytes_out = ct_b;
            }
            return BM_OK;
        }

        // Pure GPU
        pthread_mutex_lock(&ctx->lock);
        hom_need need;
        memset(&need, 0, sizeof need);
        ks_scratch_need(&need, hom, batch, level, active_dnum, 1u);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            (cb != nil) ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        uint32_t pcur = 0u;
        enc_rotate_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, bi,
                        (uint32_t)(ct_in.off >> 2), be,
                        (uint32_t)(evk_rot.off >> 2), bo,
                        (uint32_t)(ct_out.off >> 2), batch, level, galois_elt,
                        &pcur);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->out_level = level;
            info->ops = N;
            info->gpu_ns = gpu_ns;
            info->bytes_in = ct_b + evk_b;
            info->bytes_out = ct_b;
        }
        return BM_OK;
    }
}

// 4A. Synchronous CKKS Canonical Embedding Encode
bm_status bm_gpu_hom_ckks_encode_f64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                     bm_hom_buf slots_re_im, bm_hom_buf pt_out,
                                     uint32_t batch, uint32_t level,
                                     double scale, const bm_hom_params *params,
                                     bm_hom_info *info)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || hom == NULL || batch == 0u) return BM_ERR_ARG;
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_NTT_OUT);
    if (pst != BM_OK) return pst;
    if (!isfinite(scale)) return BM_ERR_NONFINITE;
    if (scale <= 0.0 || batch > BM_HOM_MAX_BATCH || level == 0u ||
        level > bm_hom_context_q_count(hom)) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    uint64_t in_b = 0ull, out_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * level, (uint64_t)N * 8ull, &out_b) ||
        out_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    const int ntt_out =
        (params != NULL && (params->flags & BM_HOM_FLAG_NTT_OUT) != 0u) ? 1 : 0;
    @autoreleasepool {
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)slots_re_im.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)pt_out.buf;
        if (!check_range(bi, slots_re_im.off, (size_t)in_b) ||
            !check_range(bo, pt_out.off, (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bi, slots_re_im.off, (size_t)in_b, bo, pt_out.off,
                         (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(bi) || is_private_buf(bo);
        if (any_priv && (ctx->mode == BM_HOM_CPU || ctx->mode == BM_HOM_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_hom_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * level * N, 32768ull);
        if (eff == BM_HOM_CPU) {
            hom_host_view vi, vo;
            if (!hom_view_read(bi, slots_re_im.off, (size_t)in_b, &vi)) {
                return BM_ERR_MEMORY;
            }
            if (!hom_view_write(bo, pt_out.off, (size_t)out_b, &vo)) {
                hom_view_commit_and_free(&vi, 0);
                return BM_ERR_MEMORY;
            }
            bm_status st = bm_cpu_hom_ckks_encode_f64(
                hom, (const double *)vi.ptr, (uint64_t *)vo.ptr, batch, level,
                scale, params, info);
            hom_view_commit_and_free(&vi, 0);
            hom_view_commit_and_free(&vo, st == BM_OK);
            return st;
        }
        if (!ckks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;

        if (eff == BM_HOM_HETERO && batch > 1u &&
            ((slots_re_im.off & 7u) == 0u) && ((pt_out.off & 7u) == 0u)) {
            const uint64_t key =
                shape_key(6u, batch, level, N | ((uint32_t)ntt_out << 24));
            const uint64_t row_b = (uint64_t)level * N * 8ull;
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_CKKS_ENC, key);
            const double frac = hetero_choose_frac(ctx, HOP_CKKS_ENC, key,
                                                   (double)batch, 0.72);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_CKKS_ENC, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_hom_ckks_encode_f64(
                    hom,
                    (const double *)((const uint8_t *)bi.contents +
                                     slots_re_im.off),
                    (uint64_t *)((uint8_t *)bo.contents + pt_out.off), batch,
                    level, scale, params, info);
            }
            const uint32_t g_cnt =
                align_hetero_split(batch, frac, pt_out.off, row_b);
            if (g_cnt > 0u && g_cnt < batch) {
                hom_need need;
                memset(&need, 0, sizeof need);
                ckks_scratch_need(&need, N, g_cnt, level, 0);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    (cb != nil) ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                enc_ckks_encode_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                     hom, bi, (uint32_t)(slots_re_im.off >> 2),
                                     bo, (uint32_t)(pt_out.off >> 2), g_cnt,
                                     level, scale, ntt_out);
                enc_write_summary(enc, lazy_cache_get(ctx),
                                  ctx->sync_scratch->_priv[SC_CTL], nil, 0u,
                                  ctx->sync_scratch->_sh[SH_STAT], g_cnt, level,
                                  1u, N, 0u);
                [enc endEncoding];
                const int need_ts = want_cal || info != NULL;
                uint64_t sig = 0ull;
                const uint64_t t_sub = bm_cpu_now_ns();
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_hom_cpu_ckks_encode_range(
                    hom,
                    (const double *)((const uint8_t *)bi.contents +
                                     slots_re_im.off),
                    (uint64_t *)((uint8_t *)bo.contents + pt_out.off), level,
                    scale, g_cnt, batch, ntt_out,
                    bm_hom_resolve_threads(params));
                const uint64_t tc1 = bm_cpu_now_ns();
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                bm_status dev_st = BM_OK;
                if (gst == BM_OK) {
                    const uint32_t *sh =
                        (const uint32_t *)ctx->sync_scratch->_sh[SH_STAT]
                            .contents;
                    if (sh[2] == 1u) dev_st = BM_ERR_NONFINITE;
                    else if (sh[2] == 2u) dev_st = BM_ERR_RANGE;
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK && dev_st == BM_OK) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, HOP_CKKS_ENC, key, (double)g_cnt,
                                  (double)(batch - g_cnt), gns, tc1 - tc0, lns,
                                  need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                bm_status merged = merge_err(dev_st, cst);
                if (merged != BM_OK) return merged;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_cnt;
                    info->cpu_items = batch - g_cnt;
                    info->out_level = level;
                    info->ops = N;
                    info->gpu_ns = gpu_ns;
                    info->out_scale = scale;
                    info->bytes_in = in_b;
                    info->bytes_out = out_b;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        pthread_mutex_lock(&ctx->lock);
        hom_need need;
        memset(&need, 0, sizeof need);
        ckks_scratch_need(&need, N, batch, level, 0);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            (cb != nil) ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_ckks_encode_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, bi,
                             (uint32_t)(slots_re_im.off >> 2), bo,
                             (uint32_t)(pt_out.off >> 2), batch, level, scale,
                             ntt_out);
        enc_write_summary(enc, lazy_cache_get(ctx), ctx->sync_scratch->_priv[SC_CTL],
                          nil, 0u, ctx->sync_scratch->_sh[SH_STAT], batch,
                          level, 1u, N, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        bm_status dev_st = BM_OK;
        if (st == BM_OK) {
            const uint32_t *sh =
                (const uint32_t *)ctx->sync_scratch->_sh[SH_STAT].contents;
            if (sh[2] == 1u) dev_st = BM_ERR_NONFINITE;
            else if (sh[2] == 2u) dev_st = BM_ERR_RANGE;
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (dev_st != BM_OK) return dev_st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->out_level = level;
            info->ops = N;
            info->gpu_ns = gpu_ns;
            info->out_scale = scale;
            info->bytes_in = in_b;
            info->bytes_out = out_b;
        }
        return BM_OK;
    }
}

// 4B. Synchronous CKKS Canonical Embedding Decode
bm_status bm_gpu_hom_ckks_decode_f64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                     bm_hom_buf pt_in, bm_hom_buf slots_re_im,
                                     uint32_t batch, uint32_t level,
                                     double scale, const bm_hom_params *params,
                                     bm_hom_info *info)
{
    if (ctx == NULL || hom == NULL || batch == 0u) return BM_ERR_ARG;
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_NTT_IN);
    if (pst != BM_OK) return pst;
    if (!isfinite(scale)) return BM_ERR_NONFINITE;
    if (scale <= 0.0 || batch > BM_HOM_MAX_BATCH || level == 0u ||
        level > bm_hom_context_q_count(hom)) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    uint64_t in_b = 0ull, out_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * level, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch, (uint64_t)N * 8ull, &out_b) ||
        in_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    const int ntt_in =
        (params != NULL && (params->flags & BM_HOM_FLAG_NTT_IN) != 0u) ? 1 : 0;
    @autoreleasepool {
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)pt_in.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)slots_re_im.buf;
        if (!check_range(bi, pt_in.off, (size_t)in_b) ||
            !check_range(bo, slots_re_im.off, (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bi, pt_in.off, (size_t)in_b, bo, slots_re_im.off,
                         (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(bi) || is_private_buf(bo);
        if (any_priv && (ctx->mode == BM_HOM_CPU || ctx->mode == BM_HOM_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_hom_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * level * N, 32768ull);
        if (eff == BM_HOM_CPU) {
            hom_host_view vi, vo;
            if (!hom_view_read(bi, pt_in.off, (size_t)in_b, &vi)) return BM_ERR_MEMORY;
            if (!hom_view_write(bo, slots_re_im.off, (size_t)out_b, &vo)) {
                hom_view_commit_and_free(&vi, 0);
                return BM_ERR_MEMORY;
            }
            bm_status st = bm_cpu_hom_ckks_decode_f64(
                hom, (const uint64_t *)vi.ptr, (double *)vo.ptr, batch, level,
                scale, params, info);
            hom_view_commit_and_free(&vi, 0);
            hom_view_commit_and_free(&vo, st == BM_OK);
            return st;
        }
        if (!ckks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;

        if (eff == BM_HOM_HETERO && batch > 1u && ((pt_in.off & 7u) == 0u) &&
            ((slots_re_im.off & 7u) == 0u)) {
            const uint64_t key =
                shape_key(7u, batch, level, N | ((uint32_t)ntt_in << 24));
            const uint64_t row_b = (uint64_t)N * 8ull;
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_CKKS_DEC, key);
            const double frac = hetero_choose_frac(ctx, HOP_CKKS_DEC, key,
                                                   (double)batch, 0.72);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_CKKS_DEC, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_hom_ckks_decode_f64(
                    hom,
                    (const uint64_t *)((const uint8_t *)bi.contents + pt_in.off),
                    (double *)((uint8_t *)bo.contents + slots_re_im.off), batch,
                    level, scale, params, info);
            }
            const uint32_t g_cnt =
                align_hetero_split(batch, frac, slots_re_im.off, row_b);
            if (g_cnt > 0u && g_cnt < batch) {
                hom_need need;
                memset(&need, 0, sizeof need);
                ckks_scratch_need(&need, N, g_cnt, level, 1);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    (cb != nil) ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                enc_ckks_decode_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                     hom, bi, (uint32_t)(pt_in.off >> 2), bo,
                                     (uint32_t)(slots_re_im.off >> 2), g_cnt,
                                     level, scale, ntt_in);
                enc_write_summary(enc, lazy_cache_get(ctx),
                                  ctx->sync_scratch->_priv[SC_CTL], nil, 0u,
                                  ctx->sync_scratch->_sh[SH_STAT], g_cnt, level,
                                  1u, N, 0u);
                [enc endEncoding];
                const int need_ts = want_cal || info != NULL;
                uint64_t sig = 0ull;
                const uint64_t t_sub = bm_cpu_now_ns();
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_hom_cpu_ckks_decode_range(
                    hom,
                    (const uint64_t *)((const uint8_t *)bi.contents + pt_in.off),
                    (double *)((uint8_t *)bo.contents + slots_re_im.off), level,
                    scale, g_cnt, batch, ntt_in,
                    bm_hom_resolve_threads(params));
                const uint64_t tc1 = bm_cpu_now_ns();
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                bm_status dev_st = BM_OK;
                if (gst == BM_OK) {
                    const uint32_t *sh =
                        (const uint32_t *)ctx->sync_scratch->_sh[SH_STAT]
                            .contents;
                    if (sh[2] == 1u) dev_st = BM_ERR_NONFINITE;
                    else if (sh[2] == 2u) dev_st = BM_ERR_RANGE;
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK && dev_st == BM_OK) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, HOP_CKKS_DEC, key, (double)g_cnt,
                                  (double)(batch - g_cnt), gns, tc1 - tc0, lns,
                                  need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                bm_status merged = merge_err(dev_st, cst);
                if (merged != BM_OK) return merged;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_cnt;
                    info->cpu_items = batch - g_cnt;
                    info->out_level = level;
                    info->ops = N;
                    info->gpu_ns = gpu_ns;
                    info->out_scale = scale;
                    info->bytes_in = in_b;
                    info->bytes_out = out_b;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        pthread_mutex_lock(&ctx->lock);
        hom_need need;
        memset(&need, 0, sizeof need);
        ckks_scratch_need(&need, N, batch, level, 1);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            (cb != nil) ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        enc_ckks_decode_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, bi,
                             (uint32_t)(pt_in.off >> 2), bo,
                             (uint32_t)(slots_re_im.off >> 2), batch, level,
                             scale, ntt_in);
        enc_write_summary(enc, lazy_cache_get(ctx), ctx->sync_scratch->_priv[SC_CTL],
                          nil, 0u, ctx->sync_scratch->_sh[SH_STAT], batch,
                          level, 1u, N, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        bm_status dev_st = BM_OK;
        if (st == BM_OK) {
            const uint32_t *sh =
                (const uint32_t *)ctx->sync_scratch->_sh[SH_STAT].contents;
            if (sh[2] == 1u) dev_st = BM_ERR_NONFINITE;
            else if (sh[2] == 2u) dev_st = BM_ERR_RANGE;
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (dev_st != BM_OK) return dev_st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->out_level = level;
            info->ops = N;
            info->gpu_ns = gpu_ns;
            info->out_scale = scale;
            info->bytes_in = in_b;
            info->bytes_out = out_b;
        }
        return BM_OK;
    }
}

// 4C. Synchronous Encrypted Chebyshev Polynomial Evaluation
bm_status bm_gpu_hom_eval_poly_u64(bm_gpu_hom *ctx, const bm_hom_context *hom,
                                   bm_hom_buf ct_in, bm_hom_buf evk_relin,
                                   const double *cheb_coeffs, uint32_t degree,
                                   bm_hom_buf ct_out, uint32_t batch,
                                   uint32_t level, double in_scale,
                                   const bm_hom_params *params,
                                   bm_hom_info *info)
{
    if (ctx == NULL || hom == NULL || cheb_coeffs == NULL || batch == 0u) {
        return BM_ERR_ARG;
    }
    bm_status pst = bm_hom_params_check(params, BM_HOM_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (degree > BM_HOM_MAX_POLY_DEG || batch > BM_HOM_MAX_BATCH ||
        level == 0u || level > bm_hom_context_q_count(hom)) {
        return BM_ERR_RANGE;
    }
    if (in_scale != 0.0 && !isfinite(in_scale)) return BM_ERR_NONFINITE;
    if (in_scale < 0.0) return BM_ERR_RANGE;
    for (uint32_t i = 0u; i <= degree; i++) {
        if (!isfinite(cheb_coeffs[i])) return BM_ERR_NONFINITE;
    }
    const uint32_t out_l = bm_hom_eval_poly_out_level(level, degree);
    if (out_l == 0u || (degree >= 2u && bm_hom_context_p_count(hom) == 0u)) {
        return BM_ERR_RANGE;
    }
    hom_ps_plan plan_chk;
    bm_hom_build_ps_plan(hom, level, in_scale, cheb_coeffs, degree, &plan_chk);
    if (!bm_hom_ps_plan_valid(hom, level, &plan_chk)) {
        return BM_ERR_RANGE;
    }
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t M_full =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    uint64_t in_b = 0ull, out_b = 0ull, evk_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 2ull * level, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * 2ull * out_l, (uint64_t)N * 8ull,
                    &out_b) ||
        mul_u64_ovf((uint64_t)bm_hom_context_dnum(hom) * 2ull * M_full,
                    (uint64_t)N * 8ull, &evk_b) ||
        in_b > BM_HOM_MAX_BYTES || evk_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)ct_in.buf;
        id<MTLBuffer> be = (__bridge id<MTLBuffer>)evk_relin.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)ct_out.buf;
        if (!check_range(bi, ct_in.off, (size_t)in_b) ||
            !check_range(be, evk_relin.off, (size_t)evk_b) ||
            !check_range(bo, ct_out.off, (size_t)out_b)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, ct_out.off, (size_t)out_b, bi, ct_in.off,
                         (size_t)in_b) ||
            bufs_overlap(bo, ct_out.off, (size_t)out_b, be, evk_relin.off,
                         (size_t)evk_b)) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(bi) || is_private_buf(be) || is_private_buf(bo);
        if (any_priv && (ctx->mode == BM_HOM_CPU || ctx->mode == BM_HOM_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_hom_mode eff = resolve_mode(
            ctx, any_priv, (uint64_t)batch * level * N * (degree + 1u), 16384ull);
        if (eff == BM_HOM_CPU) {
            hom_host_view vi, ve, vo;
            if (!hom_view_read(bi, ct_in.off, (size_t)in_b, &vi)) return BM_ERR_MEMORY;
            if (!hom_view_read(be, evk_relin.off, (size_t)evk_b, &ve)) {
                hom_view_commit_and_free(&vi, 0);
                return BM_ERR_MEMORY;
            }
            if (!hom_view_write(bo, ct_out.off, (size_t)out_b, &vo)) {
                hom_view_commit_and_free(&vi, 0);
                hom_view_commit_and_free(&ve, 0);
                return BM_ERR_MEMORY;
            }
            bm_status st = bm_cpu_hom_eval_poly_u64(
                hom, (const uint64_t *)vi.ptr, (const uint64_t *)ve.ptr,
                cheb_coeffs, degree, (uint64_t *)vo.ptr, batch, level, in_scale,
                params, info);
            hom_view_commit_and_free(&vi, 0);
            hom_view_commit_and_free(&ve, 0);
            hom_view_commit_and_free(&vo, st == BM_OK);
            return st;
        }
        if (!ks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;

        if (eff == BM_HOM_HETERO && batch > 1u && ((ct_in.off & 7u) == 0u) &&
            ((evk_relin.off & 7u) == 0u) && ((ct_out.off & 7u) == 0u)) {
            const uint64_t key =
                shape_key(8u, batch, (level << 8) | degree, N);
            const uint64_t row_b = (uint64_t)2ull * out_l * N * 8ull;
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_EVAL_POLY, key);
            const double frac = hetero_choose_frac(ctx, HOP_EVAL_POLY, key,
                                                   (double)batch, 0.80);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_EVAL_POLY, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_hom_eval_poly_u64(
                    hom,
                    (const uint64_t *)((const uint8_t *)bi.contents + ct_in.off),
                    (const uint64_t *)((const uint8_t *)be.contents +
                                       evk_relin.off),
                    cheb_coeffs, degree,
                    (uint64_t *)((uint8_t *)bo.contents + ct_out.off), batch,
                    level, in_scale, params, info);
            }
            const uint32_t g_cnt =
                align_hetero_split(batch, frac, ct_out.off, row_b);
            if (g_cnt > 0u && g_cnt < batch) {
                hom_need need;
                memset(&need, 0, sizeof need);
                eval_poly_scratch_need(&need, hom, g_cnt, level, degree);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    (cb != nil) ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                uint32_t pcur = 0u;
                enc_eval_poly_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                   hom, bi, (uint32_t)(ct_in.off >> 2), be,
                                   (uint32_t)(evk_relin.off >> 2), cheb_coeffs,
                                   degree, bo, (uint32_t)(ct_out.off >> 2),
                                   g_cnt, level, in_scale, &pcur);
                [enc endEncoding];
                const int need_ts = want_cal || info != NULL;
                uint64_t sig = 0ull;
                const uint64_t t_sub = bm_cpu_now_ns();
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_hom_cpu_eval_poly_range(
                    hom,
                    (const uint64_t *)((const uint8_t *)bi.contents + ct_in.off),
                    (const uint64_t *)((const uint8_t *)be.contents +
                                       evk_relin.off),
                    cheb_coeffs, degree,
                    (uint64_t *)((uint8_t *)bo.contents + ct_out.off), level,
                    in_scale, g_cnt, batch, bm_hom_resolve_threads(params));
                const uint64_t tc1 = bm_cpu_now_ns();
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, HOP_EVAL_POLY, key, (double)g_cnt,
                                  (double)(batch - g_cnt), gns, tc1 - tc0, lns,
                                  need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_cnt;
                    info->cpu_items = batch - g_cnt;
                    info->out_level = out_l;
                    info->ops = degree;
                    info->gpu_ns = gpu_ns;
                    info->out_scale = bm_hom_eval_poly_out_scale(
                        hom, level, in_scale, degree);
                    info->bytes_in = in_b + evk_b;
                    info->bytes_out = out_b;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        pthread_mutex_lock(&ctx->lock);
        hom_need need;
        memset(&need, 0, sizeof need);
        eval_poly_scratch_need(&need, hom, batch, level, degree);
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            (cb != nil) ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        uint32_t pcur = 0u;
        enc_eval_poly_into(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, bi,
                           (uint32_t)(ct_in.off >> 2), be,
                           (uint32_t)(evk_relin.off >> 2), cheb_coeffs, degree,
                           bo, (uint32_t)(ct_out.off >> 2), batch, level,
                           in_scale, &pcur);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->out_level = out_l;
            info->ops = degree;
            info->gpu_ns = gpu_ns;
            info->out_scale =
                bm_hom_eval_poly_out_scale(hom, level, in_scale, degree);
            info->bytes_in = in_b + evk_b;
            info->bytes_out = out_b;
        }
        return BM_OK;
    }
}

// 5. Synchronous Hoisted BSGS Halevi-Shoup Encrypted MatVec
bm_status bm_gpu_hom_bsgs_matvec_u64(
    bm_gpu_hom *ctx, const bm_hom_context *hom, bm_hom_buf ct_in,
    bm_hom_buf pt_diags, bm_hom_buf evk_baby, bm_hom_buf evk_giant,
    bm_hom_buf ct_out, uint32_t batch, uint32_t level, uint32_t diag_count,
    uint32_t baby_steps, const bm_hom_params *params, bm_hom_info *info)
{
    if (ctx == NULL || hom == NULL || batch == 0u || diag_count == 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = BM_HOM_FLAG_RESCALE | BM_HOM_FLAG_CENTERED;
    bm_status pst = bm_hom_params_check(params, allowed);
    if (pst != BM_OK) return pst;
    const uint32_t flags = (params != NULL) ? params->flags : 0u;
    const int do_res = (flags & BM_HOM_FLAG_RESCALE) != 0u;
    if ((flags & BM_HOM_FLAG_CENTERED) != 0u && !do_res) return BM_ERR_ARG;
    const uint32_t N = bm_hom_context_ring_dim(hom);
    const uint32_t slots = N >> 1;
    if (batch > BM_HOM_MAX_BATCH || level == 0u ||
        level > bm_hom_context_q_count(hom) || (do_res && level < 2u) ||
        diag_count > slots || baby_steps > diag_count) {
        return BM_ERR_RANGE;
    }
    const uint32_t n1 = bm_hom_resolve_bsgs_n1(diag_count, baby_steps);
    const uint32_t n2 = (diag_count + n1 - 1u) / n1;
    if ((n1 > 1u || n2 > 1u) && bm_hom_context_p_count(hom) == 0u) {
        return BM_ERR_RANGE;
    }
    const uint32_t out_l = do_res ? (level - 1u) : level;
    const uint32_t M_full =
        bm_hom_context_q_count(hom) + bm_hom_context_p_count(hom);
    uint64_t in_b = 0ull, out_b = 0ull, diag_b = 0ull, evk_one = 0ull;
    uint64_t baby_b = 0ull, giant_b = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 2ull * level, (uint64_t)N * 8ull, &in_b) ||
        mul_u64_ovf((uint64_t)batch * 2ull * out_l, (uint64_t)N * 8ull,
                    &out_b) ||
        mul_u64_ovf((uint64_t)diag_count * level, (uint64_t)N * 8ull, &diag_b) ||
        mul_u64_ovf((uint64_t)bm_hom_context_dnum(hom) * 2ull * M_full,
                    (uint64_t)N * 8ull, &evk_one) ||
        mul_u64_ovf((uint64_t)(n1 > 1u ? n1 - 1u : 0u), evk_one, &baby_b) ||
        mul_u64_ovf((uint64_t)(n2 > 1u ? n2 - 1u : 0u), evk_one, &giant_b) ||
        in_b > BM_HOM_MAX_BYTES || diag_b > BM_HOM_MAX_BYTES ||
        baby_b > BM_HOM_MAX_BYTES || giant_b > BM_HOM_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)ct_in.buf;
        id<MTLBuffer> bd = (__bridge id<MTLBuffer>)pt_diags.buf;
        id<MTLBuffer> beb = (__bridge id<MTLBuffer>)evk_baby.buf;
        id<MTLBuffer> beg = (__bridge id<MTLBuffer>)evk_giant.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)ct_out.buf;
        if (!check_range(bi, ct_in.off, (size_t)in_b) ||
            !check_range(bd, pt_diags.off, (size_t)diag_b) ||
            !check_range(bo, ct_out.off, (size_t)out_b) ||
            (n1 > 1u && !check_range(beb, evk_baby.off, (size_t)baby_b)) ||
            (n2 > 1u && !check_range(beg, evk_giant.off, (size_t)giant_b))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, ct_out.off, (size_t)out_b, bi, ct_in.off,
                         (size_t)in_b) ||
            bufs_overlap(bo, ct_out.off, (size_t)out_b, bd, pt_diags.off,
                         (size_t)diag_b) ||
            (n1 > 1u && bufs_overlap(bo, ct_out.off, (size_t)out_b, beb,
                                     evk_baby.off, (size_t)baby_b)) ||
            (n2 > 1u && bufs_overlap(bo, ct_out.off, (size_t)out_b, beg,
                                     evk_giant.off, (size_t)giant_b))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(bi) || is_private_buf(bd) ||
                             is_private_buf(bo) ||
                             (n1 > 1u && is_private_buf(beb)) ||
                             (n2 > 1u && is_private_buf(beg));
        if (any_priv && (ctx->mode == BM_HOM_CPU || ctx->mode == BM_HOM_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_hom_mode eff = resolve_mode(
            ctx, any_priv, (uint64_t)batch * level * N * diag_count, 32768ull);
        if (eff == BM_HOM_CPU) {
            hom_host_view vi, vd, veb, veg, vo;
            memset(&veb, 0, sizeof veb);
            memset(&veg, 0, sizeof veg);
            if (!hom_view_read(bi, ct_in.off, (size_t)in_b, &vi)) return BM_ERR_MEMORY;
            if (!hom_view_read(bd, pt_diags.off, (size_t)diag_b, &vd)) {
                hom_view_commit_and_free(&vi, 0);
                return BM_ERR_MEMORY;
            }
            if (n1 > 1u && !hom_view_read(beb, evk_baby.off, (size_t)baby_b, &veb)) {
                hom_view_commit_and_free(&vi, 0);
                hom_view_commit_and_free(&vd, 0);
                return BM_ERR_MEMORY;
            }
            if (n2 > 1u && !hom_view_read(beg, evk_giant.off, (size_t)giant_b, &veg)) {
                hom_view_commit_and_free(&vi, 0);
                hom_view_commit_and_free(&vd, 0);
                hom_view_commit_and_free(&veb, 0);
                return BM_ERR_MEMORY;
            }
            if (!hom_view_write(bo, ct_out.off, (size_t)out_b, &vo)) {
                hom_view_commit_and_free(&vi, 0);
                hom_view_commit_and_free(&vd, 0);
                hom_view_commit_and_free(&veb, 0);
                hom_view_commit_and_free(&veg, 0);
                return BM_ERR_MEMORY;
            }
            bm_status st = bm_cpu_hom_bsgs_matvec_u64(
                hom, (const uint64_t *)vi.ptr, (const uint64_t *)vd.ptr,
                n1 > 1u ? (const uint64_t *)veb.ptr : NULL,
                n2 > 1u ? (const uint64_t *)veg.ptr : NULL, (uint64_t *)vo.ptr,
                batch, level, diag_count, baby_steps, params, info);
            hom_view_commit_and_free(&vi, 0);
            hom_view_commit_and_free(&vd, 0);
            hom_view_commit_and_free(&veb, 0);
            hom_view_commit_and_free(&veg, 0);
            hom_view_commit_and_free(&vo, st == BM_OK);
            return st;
        }
        if (!ks_psos_ok(lazy_cache_get(ctx), N)) return BM_ERR_METAL;
        BmHomCtxBufs *cbufs = get_ctx_bufs(lazy_cache_get(ctx), hom);
        if (cbufs == nil) return BM_ERR_MEMORY;

        // BM_HOM_HETERO batch > 1: 128B-disjoint ciphertext batch split
        if (eff == BM_HOM_HETERO && batch > 1u && ((ct_in.off & 7u) == 0u) &&
            ((pt_diags.off & 7u) == 0u) && ((ct_out.off & 7u) == 0u) &&
            (n1 <= 1u || (evk_baby.off & 7u) == 0u) &&
            (n2 <= 1u || (evk_giant.off & 7u) == 0u)) {
            const uint64_t key =
                shape_key(9u, batch, (level << 12) | diag_count, N ^ (n1 << 16));
            const uint64_t row_b = (uint64_t)2ull * out_l * N * 8ull;
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_BSGS, key);
            const double frac =
                hetero_choose_frac(ctx, HOP_BSGS, key, (double)batch, 0.80);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_BSGS, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_hom_bsgs_matvec_u64(
                    hom,
                    (const uint64_t *)((const uint8_t *)bi.contents + ct_in.off),
                    (const uint64_t *)((const uint8_t *)bd.contents +
                                       pt_diags.off),
                    n1 > 1u ? (const uint64_t *)((const uint8_t *)beb.contents +
                                                 evk_baby.off)
                            : NULL,
                    n2 > 1u ? (const uint64_t *)((const uint8_t *)beg.contents +
                                                 evk_giant.off)
                            : NULL,
                    (uint64_t *)((uint8_t *)bo.contents + ct_out.off), batch,
                    level, diag_count, baby_steps, params, info);
            }
            const uint32_t g_cnt =
                align_hetero_split(batch, frac, ct_out.off, row_b);
            if (g_cnt > 0u && g_cnt < batch) {
                hom_need need;
                memset(&need, 0, sizeof need);
                bsgs_scratch_need(&need, hom, level, diag_count, n1);
                bump(&need.sh[SH_PLANS],
                     (size_t)g_cnt * (div_up(n1, 64u) + div_up(n2, 64u) + 4u) *
                         (bm_hom_context_dnum(hom) + 2u) *
                         sizeof(HomBConvDevPlan));
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    (cb != nil) ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                uint32_t pcur = 0u;
                const uint32_t in_str_w = (uint32_t)((size_t)2u * level * N * 2u);
                const uint32_t out_str_w = (uint32_t)((size_t)2u * out_l * N * 2u);
                for (uint32_t b = 0u; b < g_cnt; b++) {
                    enc_bsgs_one(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom,
                                 bi, (uint32_t)(ct_in.off >> 2) + b * in_str_w,
                                 bd, (uint32_t)(pt_diags.off >> 2), beb,
                                 n1 > 1u ? (uint32_t)(evk_baby.off >> 2) : 0u,
                                 beg,
                                 n2 > 1u ? (uint32_t)(evk_giant.off >> 2) : 0u,
                                 bo, (uint32_t)(ct_out.off >> 2) + b * out_str_w,
                                 level, diag_count, n1, flags, &pcur);
                }
                [enc endEncoding];
                const int need_ts = want_cal || info != NULL;
                uint64_t sig = 0ull;
                const uint64_t t_sub = bm_cpu_now_ns();
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_hom_cpu_bsgs_range(
                    hom,
                    (const uint64_t *)((const uint8_t *)bi.contents + ct_in.off),
                    (const uint64_t *)((const uint8_t *)bd.contents +
                                       pt_diags.off),
                    n1 > 1u ? (const uint64_t *)((const uint8_t *)beb.contents +
                                                 evk_baby.off)
                            : NULL,
                    n2 > 1u ? (const uint64_t *)((const uint8_t *)beg.contents +
                                                 evk_giant.off)
                            : NULL,
                    (uint64_t *)((uint8_t *)bo.contents + ct_out.off), level,
                    diag_count, n1, g_cnt, batch, flags,
                    bm_hom_resolve_threads(params));
                const uint64_t tc1 = bm_cpu_now_ns();
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, HOP_BSGS, key, (double)g_cnt,
                                  (double)(batch - g_cnt), gns, tc1 - tc0, lns,
                                  need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_cnt;
                    info->cpu_items = batch - g_cnt;
                    info->out_level = out_l;
                    info->ops = diag_count;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = in_b + diag_b + baby_b + giant_b;
                    info->bytes_out = out_b;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        // BM_HOM_HETERO batch == 1 && n1 >= 4 && n2 >= 2: collaborative
        // GPU+CPU hoisted baby-step & giant-step split vs pure 1-CB GPU
        if (eff == BM_HOM_HETERO && batch == 1u && n1 >= 4u && n2 >= 2u &&
            ((ct_in.off & 7u) == 0u) && ((pt_diags.off & 7u) == 0u) &&
            ((ct_out.off & 7u) == 0u) && ((evk_baby.off & 7u) == 0u) &&
            ((evk_giant.off & 7u) == 0u)) {
            const uint64_t key =
                shape_key(90u, diag_count, (level << 10) | n1, N | (flags << 24));
            pthread_mutex_lock(&ctx->lock);
            hom_hetero_state *tr = &ctx->hetero[HOP_BSGS];
            if (tr->key != key) {
                memset(tr, 0, sizeof *tr);
                tr->key = key;
            }
            const int forced = ctx->user_split_frac > 0.0f;
            const int measure_split =
                !forced && (tr->calls < 4u || tr->recal == 2u);
            const int measure_gpu =
                !forced && ((tr->calls >= 4u && tr->calls < 8u) ||
                            tr->recal == 1u);
            const int do_split = forced || measure_split ||
                                 (!measure_gpu && tr->use_gpu_only == 0u &&
                                  tr->split_wall_ns > 0.0);
            if (do_split) {
                const double f = forced ? (double)ctx->user_split_frac : 0.78;
                const uint32_t baby_rem = n1 - 1u;
                int64_t gb = llround(f * (double)baby_rem);
                if (gb < 1) gb = 1;
                if (gb >= (int64_t)baby_rem) gb = (int64_t)baby_rem - 1;
                const uint32_t g_baby = (uint32_t)gb; // GPU baby [1..g_baby], CPU [g_baby+1..n1-1]

                const uint32_t L_full = bm_hom_context_q_count(hom);
                const uint32_t K = bm_hom_context_p_count(hom);
                const uint32_t alpha = bm_hom_context_digit_size(hom);
                const uint32_t active_dnum = (level + alpha - 1u) / alpha;
                const uint32_t active_m = level + K;
                const size_t ct_bytes = (size_t)2u * level * N * 8u;
                const size_t w_bytes =
                    (size_t)active_dnum * active_m * N * 8u;
                const uint32_t poly_w2 = (uint32_t)((size_t)level * N * 2u);
                const uint32_t ct_w2 = 2u * poly_w2;
                const uint32_t evk_w2 =
                    (uint32_t)((size_t)bm_hom_context_dnum(hom) * 2u *
                               (L_full + K) * N * 2u);

                hom_need need;
                memset(&need, 0, sizeof need);
                bsgs_scratch_need(&need, hom, level, diag_count, n1);
                bump(&need.sh[SH_HOISTED], w_bytes);
                bump(&need.sh[SH_BABY], (size_t)n1 * ct_bytes);
                bump(&need.sh[SH_GIANT], (size_t)n2 * ct_bytes);
                if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                const uint64_t tw0 = bm_cpu_now_ns();
                double gpu_ns = 0.0;
                uint32_t pcur = 0u;

                // CB1: copy ct_in -> SH_BABY[0] + hoisted ModUp ONCE -> SH_HOISTED
                id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 =
                    (cb1 != nil) ? [cb1 computeCommandEncoder] : nil;
                if (cb1 == nil || enc1 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                {
                    HomGaloisP gp;
                    memset(&gp, 0, sizeof gp);
                    gp.N = N;
                    gp.lg_n = bm_hom_ctx_lg_n(hom);
                    gp.batch = 1u;
                    gp.level = level;
                    gp.g = 1u;
                    gp.in_off_w = (uint32_t)(ct_in.off >> 2);
                    gp.poly_count = 2u;
                    gp.in_stride_p = 2u;
                    gp.out_stride_p = 2u;
                    [enc1 setComputePipelineState:hom_pso(lazy_cache_get(ctx),
                                                          K_GALOIS_PERM)];
                    [enc1 setBuffer:bi offset:0 atIndex:0];
                    [enc1 setBuffer:ctx->sync_scratch->_sh[SH_BABY] offset:0 atIndex:1];
                    [enc1 setBuffer:cbufs.meta offset:0 atIndex:2];
                    [enc1 setBytes:&gp length:sizeof gp atIndex:3];
                    [enc1 dispatchThreadgroups:MTLSizeMake(div_up(N, 256u),
                                                           2u * level, 1)
                         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                enc_modup_digits(enc1, lazy_cache_get(ctx), cbufs, ctx->sync_scratch,
                                 hom, ctx->sync_scratch->_sh[SH_BABY], poly_w2,
                                 ctx->sync_scratch->_sh[SH_HOISTED], 1u, level,
                                 0u, active_dnum, &pcur);
                [enc1 endEncoding];
                bm_status gst = commit_and_wait_locked(
                    ctx, cb1, info != NULL ? &gpu_ns : NULL);
                bm_status cst = BM_OK;

                // CB2: GPU runs baby steps [1..g_baby] into SH_BABY[1..g_baby]
                // WHILE CPU runs baby steps [g_baby+1..n1-1] into SH_BABY[g_baby+1..n1-1]!
                if (gst == BM_OK) {
                    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 =
                        (cb2 != nil) ? [cb2 computeCommandEncoder] : nil;
                    if (cb2 == nil || enc2 == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    for (uint32_t r0 = 1u; r0 <= g_baby; r0 += 64u) {
                        uint32_t chunk = (g_baby + 1u) - r0;
                        if (chunk > 64u) chunk = 64u;
                        {
                            HomGaloisP gp;
                            memset(&gp, 0, sizeof gp);
                            gp.N = N;
                            gp.lg_n = bm_hom_ctx_lg_n(hom);
                            gp.batch = chunk;
                            gp.level = level;
                            gp.poly_count = 1u;
                            gp.in_stride_p = 2u;
                            gp.out_stride_p = 1u;
                            gp.use_g_table = 1u;
                            gp.src_broadcast = 1u;
                            for (uint32_t t = 0u; t < chunk; t++) {
                                gp.g_table[t] = bm_hom_galois_elt_for_step(
                                    N, (int32_t)(r0 + t));
                            }
                            [enc2 setComputePipelineState:hom_pso(lazy_cache_get(ctx),
                                                                  K_GALOIS_PERM)];
                            [enc2 setBuffer:ctx->sync_scratch->_sh[SH_BABY] offset:0 atIndex:0];
                            [enc2 setBuffer:ctx->sync_scratch->_priv[SC_T0] offset:0 atIndex:1];
                            [enc2 setBuffer:cbufs.meta offset:0 atIndex:2];
                            [enc2 setBytes:&gp length:sizeof gp atIndex:3];
                            [enc2 dispatchThreadgroups:MTLSizeMake(
                                                           div_up(N, 256u),
                                                           level, chunk)
                                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        {
                            HomKsAccP kp;
                            memset(&kp, 0, sizeof kp);
                            kp.N = N;
                            kp.lg_n = bm_hom_ctx_lg_n(hom);
                            kp.batch = chunk;
                            kp.level = level;
                            kp.q_full = L_full;
                            kp.k_cnt = K;
                            kp.d_start = 0u;
                            kp.d_cnt = active_dnum;
                            kp.dnum_full = bm_hom_context_dnum(hom);
                            kp.evk_off_w =
                                (uint32_t)(evk_baby.off >> 2) + (r0 - 1u) * evk_w2;
                            kp.hoisted_mode = 1u;
                            for (uint32_t t = 0u; t < chunk; t++) {
                                kp.g_table[t] = bm_hom_galois_elt_for_step(
                                    N, (int32_t)(r0 + t));
                            }
                            [enc2 setComputePipelineState:hom_pso(lazy_cache_get(ctx),
                                                                  K_KS_ACC)];
                            [enc2 setBuffer:ctx->sync_scratch->_sh[SH_HOISTED] offset:0 atIndex:0];
                            [enc2 setBuffer:beb offset:0 atIndex:1];
                            [enc2 setBuffer:ctx->sync_scratch->_priv[SC_ACC0] offset:0 atIndex:2];
                            [enc2 setBuffer:ctx->sync_scratch->_priv[SC_ACC1] offset:0 atIndex:3];
                            [enc2 setBuffer:cbufs.meta offset:0 atIndex:4];
                            [enc2 setBytes:&kp length:sizeof kp atIndex:5];
                            [enc2 dispatchThreadgroups:MTLSizeMake(
                                                           div_up(N, 256u),
                                                           active_m, chunk)
                                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        enc_moddown_poly(
                            enc2, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom,
                            ctx->sync_scratch->_priv[SC_ACC0],
                            ctx->sync_scratch->_priv[SC_T0], 0u, 1,
                            ctx->sync_scratch->_sh[SH_BABY], r0 * ct_w2, 2u, 0u,
                            chunk, level, &pcur);
                        enc_moddown_poly(
                            enc2, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom,
                            ctx->sync_scratch->_priv[SC_ACC1], nil, 0u, 0,
                            ctx->sync_scratch->_sh[SH_BABY], r0 * ct_w2, 2u, 1u,
                            chunk, level, &pcur);
                    }
                    [enc2 endEncoding];
                    uint64_t sig2 = 0ull;
                    if (info == NULL) {
                        sig2 = ++ctx->signal;
                        [cb2 encodeSignalEvent:ctx->event value:sig2];
                    }
                    [cb2 commit];

                    // CPU baby steps [g_baby + 1 .. n1 - 1]
                    uint64_t *sh_baby =
                        (uint64_t *)ctx->sync_scratch->_sh[SH_BABY].contents;
                    const uint64_t *sh_hw =
                        (const uint64_t *)ctx->sync_scratch->_sh[SH_HOISTED]
                            .contents;
                    cst = bm_hom_cpu_bsgs_baby_range(
                        hom, sh_baby, sh_hw,
                        (const uint64_t *)((const uint8_t *)beb.contents +
                                           evk_baby.off),
                        sh_baby, level, g_baby + 1u, n1,
                        bm_hom_resolve_threads(params));

                    if (info != NULL) {
                        [cb2 waitUntilCompleted];
                        if (cb2.status != MTLCommandBufferStatusCompleted) {
                            gst = BM_ERR_GPU;
                        } else if (cb2.GPUEndTime > cb2.GPUStartTime &&
                                   cb2.GPUStartTime > 0.0) {
                            gpu_ns += (cb2.GPUEndTime - cb2.GPUStartTime) * 1e9;
                        }
                    } else {
                        gst = wait_event_spin(ctx, sig2);
                        if (gst == BM_OK &&
                            cb2.status == MTLCommandBufferStatusError) {
                            gst = BM_ERR_GPU;
                        }
                    }
                }

                // CB3: GPU runs giant steps [0..g_giant-1] WHILE CPU runs [g_giant..n2-1],
                // followed by final sum + optional Rescale!
                if (gst == BM_OK && cst == BM_OK) {
                    int64_t gg = llround(f * (double)n2);
                    if (gg < 1) gg = 1;
                    if (gg >= (int64_t)n2) gg = (int64_t)n2 - 1;
                    const uint32_t g_giant = (uint32_t)gg;

                    id<MTLCommandBuffer> cb3 = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc3 =
                        (cb3 != nil) ? [cb3 computeCommandEncoder] : nil;
                    if (cb3 == nil || enc3 == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    // Inner diagonal products for GPU giant steps [0..g_giant-1]
                    {
                        HomLinCombP lp;
                        memset(&lp, 0, sizeof lp);
                        lp.N = N;
                        lp.batch = g_giant;
                        lp.level = level;
                        lp.mode = 4u;
                        lp.dst_l = level;
                        lp.src1_off_w = (uint32_t)(pt_diags.off >> 2);
                        lp.n1 = n1;
                        lp.diag_count = diag_count;
                        lp.n2 = n2;
                        enc_lincomb(enc3, lazy_cache_get(ctx), cbufs,
                                    ctx->sync_scratch->_sh[SH_BABY], bd, nil,
                                    ctx->sync_scratch->_priv[SC_BSGS_INNER],
                                    &lp);
                    }
                    // Copy giant 0
                    {
                        HomLinCombP cp;
                        memset(&cp, 0, sizeof cp);
                        cp.N = N;
                        cp.batch = 1u;
                        cp.level = level;
                        cp.mode = 7u;
                        cp.src0_l = level;
                        cp.dst_l = level;
                        enc_lincomb(enc3, lazy_cache_get(ctx), cbufs,
                                    ctx->sync_scratch->_priv[SC_BSGS_INNER],
                                    nil, nil, ctx->sync_scratch->_sh[SH_GIANT],
                                    &cp);
                    }
                    // Batched giant rotations [1..g_giant-1]
                    if (g_giant > 1u) {
                        for (uint32_t g0 = 1u; g0 < g_giant; g0 += 64u) {
                            uint32_t chunk = g_giant - g0;
                            if (chunk > 64u) chunk = 64u;
                            HomGaloisP gp;
                            memset(&gp, 0, sizeof gp);
                            gp.N = N;
                            gp.lg_n = bm_hom_ctx_lg_n(hom);
                            gp.batch = chunk;
                            gp.level = level;
                            gp.in_off_w = g0 * ct_w2;
                            gp.poly_count = 1u;
                            gp.in_stride_p = 2u;
                            gp.out_stride_p = 1u;
                            gp.use_g_table = 1u;
                            for (uint32_t t = 0u; t < chunk; t++) {
                                gp.g_table[t] = bm_hom_galois_elt_for_step(
                                    N, (int32_t)((g0 + t) * n1));
                            }
                            [enc3 setComputePipelineState:hom_pso(lazy_cache_get(ctx),
                                                                  K_GALOIS_PERM)];
                            [enc3 setBuffer:ctx->sync_scratch->_priv[SC_BSGS_INNER]
                                    offset:0
                                   atIndex:0];
                            [enc3 setBuffer:ctx->sync_scratch->_priv[SC_T0]
                                    offset:0
                                   atIndex:1];
                            [enc3 setBuffer:cbufs.meta offset:0 atIndex:2];
                            [enc3 setBytes:&gp length:sizeof gp atIndex:3];
                            [enc3 dispatchThreadgroups:MTLSizeMake(
                                                           div_up(N, 256u),
                                                           level, chunk)
                                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            gp.in_p0 = 1u;
                            [enc3 setBuffer:ctx->sync_scratch->_priv[SC_T1]
                                    offset:0
                                   atIndex:1];
                            [enc3 setBytes:&gp length:sizeof gp atIndex:3];
                            [enc3 dispatchThreadgroups:MTLSizeMake(
                                                           div_up(N, 256u),
                                                           level, chunk)
                                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            enc_modup_digits(
                                enc3, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom,
                                ctx->sync_scratch->_priv[SC_T1], 0u,
                                ctx->sync_scratch->_priv[SC_WDIGITS], chunk,
                                level, 0u, active_dnum, &pcur);
                            HomKsAccP kp;
                            memset(&kp, 0, sizeof kp);
                            kp.N = N;
                            kp.lg_n = bm_hom_ctx_lg_n(hom);
                            kp.batch = chunk;
                            kp.level = level;
                            kp.q_full = L_full;
                            kp.k_cnt = K;
                            kp.d_start = 0u;
                            kp.d_cnt = active_dnum;
                            kp.dnum_full = bm_hom_context_dnum(hom);
                            kp.evk_off_w = (uint32_t)(evk_giant.off >> 2) +
                                           (g0 - 1u) * evk_w2;
                            kp.hoisted_mode = 2u;
                            [enc3 setComputePipelineState:hom_pso(lazy_cache_get(ctx),
                                                                  K_KS_ACC)];
                            [enc3 setBuffer:ctx->sync_scratch->_priv[SC_WDIGITS]
                                    offset:0
                                   atIndex:0];
                            [enc3 setBuffer:beg offset:0 atIndex:1];
                            [enc3 setBuffer:ctx->sync_scratch->_priv[SC_ACC0]
                                    offset:0
                                   atIndex:2];
                            [enc3 setBuffer:ctx->sync_scratch->_priv[SC_ACC1]
                                    offset:0
                                   atIndex:3];
                            [enc3 setBuffer:cbufs.meta offset:0 atIndex:4];
                            [enc3 setBytes:&kp length:sizeof kp atIndex:5];
                            [enc3 dispatchThreadgroups:MTLSizeMake(
                                                           div_up(N, 256u),
                                                           active_m, chunk)
                                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            enc_moddown_poly(
                                enc3, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom,
                                ctx->sync_scratch->_priv[SC_ACC0],
                                ctx->sync_scratch->_priv[SC_T0], 0u, 1,
                                ctx->sync_scratch->_sh[SH_GIANT], g0 * ct_w2,
                                2u, 0u, chunk, level, &pcur);
                            enc_moddown_poly(
                                enc3, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom,
                                ctx->sync_scratch->_priv[SC_ACC1], nil, 0u, 0,
                                ctx->sync_scratch->_sh[SH_GIANT], g0 * ct_w2,
                                2u, 1u, chunk, level, &pcur);
                        }
                    }
                    [enc3 endEncoding];
                    uint64_t sig3 = 0ull;
                    if (info == NULL) {
                        sig3 = ++ctx->signal;
                        [cb3 encodeSignalEvent:ctx->event value:sig3];
                    }
                    [cb3 commit];

                    // CPU giant steps [g_giant..n2-1] into SH_GIANT[g_giant..n2-1]
                    cst = bm_hom_cpu_bsgs_giant_range(
                        hom,
                        (const uint64_t *)ctx->sync_scratch->_sh[SH_BABY]
                            .contents,
                        (const uint64_t *)((const uint8_t *)bd.contents +
                                           pt_diags.off),
                        (const uint64_t *)((const uint8_t *)beg.contents +
                                           evk_giant.off),
                        (uint64_t *)ctx->sync_scratch->_sh[SH_GIANT].contents,
                        level, diag_count, n1, g_giant, n2,
                        bm_hom_resolve_threads(params));

                    if (info != NULL) {
                        [cb3 waitUntilCompleted];
                        if (cb3.status != MTLCommandBufferStatusCompleted) {
                            gst = BM_ERR_GPU;
                        } else if (cb3.GPUEndTime > cb3.GPUStartTime &&
                                   cb3.GPUStartTime > 0.0) {
                            gpu_ns += (cb3.GPUEndTime - cb3.GPUStartTime) * 1e9;
                        }
                    } else {
                        gst = wait_event_spin(ctx, sig3);
                        if (gst == BM_OK &&
                            cb3.status == MTLCommandBufferStatusError) {
                            gst = BM_ERR_GPU;
                        }
                    }
                    // Final sum (+ optional Rescale) on GPU CB4
                    if (gst == BM_OK && cst == BM_OK) {
                        id<MTLCommandBuffer> cb4 = [ctx->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc4 =
                            (cb4 != nil) ? [cb4 computeCommandEncoder] : nil;
                        if (cb4 == nil || enc4 == nil) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_METAL;
                        }
                        id<MTLBuffer> sum_dst =
                            do_res ? ctx->sync_scratch->_priv[SC_TMP_CT] : bo;
                        const uint32_t sum_off =
                            do_res ? 0u : (uint32_t)(ct_out.off >> 2);
                        HomLinCombP lp;
                        memset(&lp, 0, sizeof lp);
                        lp.N = N;
                        lp.batch = 1u;
                        lp.level = level;
                        lp.mode = 5u;
                        lp.dst_l = level;
                        lp.dst_off_w = sum_off;
                        lp.n2 = n2;
                        enc_lincomb(enc4, lazy_cache_get(ctx), cbufs,
                                    ctx->sync_scratch->_sh[SH_GIANT], nil, nil,
                                    sum_dst, &lp);
                        if (do_res) {
                            const int cent =
                                ((flags & BM_HOM_FLAG_CENTERED) != 0u) ? 1 : 0;
                            enc_rescale_into(
                                enc4, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom,
                                ctx->sync_scratch->_priv[SC_TMP_CT], 0u, bo,
                                (uint32_t)(ct_out.off >> 2), 2u, level, cent);
                        }
                        [enc4 endEncoding];
                        gst = commit_and_wait_locked(
                            ctx, cb4, info != NULL ? &gpu_ns : NULL);
                    }
                }
                const uint64_t tw1 = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK && !forced) {
                    hetero_collab_tick(tr, (double)(tw1 - tw0), 1,
                                       measure_split);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_baby;
                    info->cpu_items = baby_rem - g_baby;
                    info->out_level = out_l;
                    info->ops = diag_count;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = in_b + diag_b + baby_b + giant_b;
                    info->bytes_out = out_b;
                }
                return BM_OK;
            }
            // Fall through to pure 1-CB GPU
            const uint64_t tg0 = bm_cpu_now_ns();
            hom_need need;
            memset(&need, 0, sizeof need);
            bsgs_scratch_need(&need, hom, level, diag_count, n1);
            if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                (cb != nil) ? [cb computeCommandEncoder] : nil;
            if (cb == nil || enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            uint32_t pcur = 0u;
            enc_bsgs_one(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, bi,
                         (uint32_t)(ct_in.off >> 2), bd,
                         (uint32_t)(pt_diags.off >> 2), beb,
                         (uint32_t)(evk_baby.off >> 2), beg,
                         (uint32_t)(evk_giant.off >> 2), bo,
                         (uint32_t)(ct_out.off >> 2), level, diag_count, n1,
                         flags, &pcur);
            [enc endEncoding];
            double gpu_ns = 0.0;
            bm_status gst =
                commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
            const uint64_t tg1 = bm_cpu_now_ns();
            if (gst == BM_OK && !forced) {
                hetero_collab_tick(tr, (double)(tg1 - tg0), 0, measure_gpu);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (gst != BM_OK) return gst;
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = 1u;
                info->out_level = out_l;
                info->ops = diag_count;
                info->gpu_ns = gpu_ns;
                info->bytes_in = in_b + diag_b + baby_b + giant_b;
                info->bytes_out = out_b;
            }
            return BM_OK;
        }

        // Pure GPU
        pthread_mutex_lock(&ctx->lock);
        hom_need need;
        memset(&need, 0, sizeof need);
        bsgs_scratch_need(&need, hom, level, diag_count, n1);
        bump(&need.sh[SH_PLANS],
             (size_t)batch * (div_up(n1, 64u) + div_up(n2, 64u) + 4u) *
                 (bm_hom_context_dnum(hom) + 2u) * sizeof(HomBConvDevPlan));
        if (!sc_prepare(ctx->sync_scratch, ctx->dev, &need)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            (cb != nil) ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        uint32_t pcur = 0u;
        const uint32_t in_str_w = (uint32_t)((size_t)2u * level * N * 2u);
        const uint32_t out_str_w = (uint32_t)((size_t)2u * out_l * N * 2u);
        for (uint32_t b = 0u; b < batch; b++) {
            enc_bsgs_one(enc, lazy_cache_get(ctx), cbufs, ctx->sync_scratch, hom, bi,
                         (uint32_t)(ct_in.off >> 2) + b * in_str_w, bd,
                         (uint32_t)(pt_diags.off >> 2), beb,
                         n1 > 1u ? (uint32_t)(evk_baby.off >> 2) : 0u, beg,
                         n2 > 1u ? (uint32_t)(evk_giant.off >> 2) : 0u, bo,
                         (uint32_t)(ct_out.off >> 2) + b * out_str_w, level,
                         diag_count, n1, flags, &pcur);
        }
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->out_level = out_l;
            info->ops = diag_count;
            info->gpu_ns = gpu_ns;
            info->bytes_in = in_b + diag_b + baby_b + giant_b;
            info->bytes_out = out_b;
        }
        return BM_OK;
    }
}
