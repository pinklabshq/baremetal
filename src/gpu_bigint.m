// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/bigint.h>
#include <baremetal/timing.h>

// Library-internal helpers exported by src/cpu_bigint.c.
#define BG_HIDDEN __attribute__((visibility("hidden")))
BG_HIDDEN void bm_bigint_ntt_factor(uint32_t N, uint32_t *R_out,
                                    uint32_t *C_out);
BG_HIDDEN bm_status bm_bigint_cpu_ntt_prime_conv(const uint32_t *a,
                                                 uint32_t n_a,
                                                 const uint32_t *b,
                                                 uint32_t n_b, uint32_t *out_p,
                                                 uint32_t N, int pi,
                                                 int is_square,
                                                 uint32_t threads);
BG_HIDDEN void bm_bigint_cpu_crt_carry(const uint32_t *z0, const uint32_t *z1,
                                       const uint32_t *z2, uint32_t *out,
                                       uint32_t n_out, uint32_t threads);
BG_HIDDEN bm_status bm_bigint_cpu_mul_range(const uint32_t *a, uint32_t n_a,
                                            const uint32_t *b, uint32_t n_b,
                                            uint32_t *out, uint32_t i0,
                                            uint32_t i1, uint32_t threads);
BG_HIDDEN bm_status bm_bigint_cpu_modexp_range(
    const uint32_t *a, const uint32_t *e, const uint32_t *m, uint32_t *out,
    uint32_t n_limbs, uint32_t i0, uint32_t i1, uint32_t threads);
BG_HIDDEN bm_status bm_bigint_cpu_gcd_range(
    const uint32_t *a, const uint32_t *b, uint32_t *g_out, uint32_t *inv_out,
    uint32_t n_limbs, uint32_t i0, uint32_t i1, uint32_t threads,
    uint32_t *coprime_out);
BG_HIDDEN bm_status bm_bigint_cpu_is_prime_range(
    const uint32_t *a, uint8_t *out, uint32_t n_limbs, uint32_t witnesses,
    uint32_t flags, uint32_t i0, uint32_t i1, uint32_t threads,
    uint32_t *primes_out);

#define BG_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define BG_POOL_KEEP 8u
#define BG_NTT_MAX_LOCAL 4096u
#define BG_SUM_BYTES ((size_t)BM_BIGINT_SUMMARY_WORDS * sizeof(uint32_t))

// AUTO's CPU arm for mul_u32. The GPU engine pays for three-prime NTTs, so a
// product whose smaller operand fits the CPU engine's schoolbook window
// (src/cpu_bigint.c: BG_SCHOOLBOOK_MAX_MIN / n_out <= 128) is always cheaper on
// the CPU: 4096x2 limbs over batch 16 costs 2.5 ms on the GPU against 88 us on
// the CPU, and the all-zero-tail variant 3.7 ms against 59 us.
//
// Outside that window the CPU only wins where its NTT is the local one
// (bg_next_pow2(n_out) <= BG_NTT_MAX_LOCAL) and both operands are of comparable
// size, either measured band: 2048x2048 over batch 4..16 is 70-130x faster on
// the CPU, 1024x1024 and 512x512 over large batches 25-43x, while a lopsided
// product in the same batch*n_a*n_b range (49 or 96 or 512 by 4096) is within 7%
// either way, and 4096x4096 over batch 2..8 is 1.8-3.3x slower on the CPU.
// BG_AUTO_SUM_WORK keeps the previous cut's CPU arm untouched, so no shape that
// already ran on the CPU changes engine.
#define BG_AUTO_SCHOOLBOOK_MAX_MIN 48u
#define BG_AUTO_SCHOOLBOOK_MAX_N_OUT 128u
#define BG_AUTO_SUM_WORK 65536ull
#define BG_AUTO_SYMMETRY 4ull
#define BG_AUTO_MAX_CPU_PROD 536870912ull
// The symmetric band runs on the CPU arm's thread pool, which on a saturated
// machine waits on helpers that have been descheduled. Measured under 12
// spinners the band only holds where a single item is long enough to hide the
// pool dispatch and the call hands the pool few items: 512x512 over batch 64 is
// 4.2x and 2048x2048 over batch 8..16 is 11-14x faster on the CPU, while
// 512x512 over batch 256 and 200x200 over batch 4096 are 1.2x and 3.6x slower
// than the GPU and 256x256 over batch 256 is a tie. So the band asks for at
// least 2^18 products per item and at most 128 items.
#define BG_AUTO_BAND_MIN_ITEM 262144ull
#define BG_AUTO_BAND_MAX_BATCH 128u
// The schoolbook arm is one short multiply per item on the same pool, so it has
// the same failure mode at the far end of the batch axis. Measured over 28
// schoolbook shapes with both arms in the same window at load 5 and under 12
// spinners, every row that loses is a high-batch row of small items
// (8x8 and 16x16 over batch 4096 1.2-1.4x, 1x1 over batch 65536 3.0x, 64x64 over
// batch 4096 1.2x, 32x32 over batch 2048 1.7-2.3x in one pass and ahead in
// another, so it is left to the GPU), while items of 4096 products or more keep
// winning up to 2048 items and every row at or below 1024 items wins. So the arm
// keeps the CPU up to 1024 items, and up to 2048 when one item carries at least
// 2^12 products.
#define BG_AUTO_SCHOOLBOOK_MAX_ITEMS 1024u
#define BG_AUTO_SCHOOLBOOK_BIG_ITEM 4096ull
#define BG_AUTO_SCHOOLBOOK_MAX_ITEMS_BIG 2048u

#define BG_HETERO_CAL_CALLS 8u
#define BG_HETERO_WINDOW 64u
#define BG_HETERO_MIN_FRAC 0.05
#define BG_HETERO_MAX_FRAC 0.97
#define BG_HETERO_HYSTERESIS 0.02
#define BG_HETERO_RATE_ALPHA 0.5
#define BG_HETERO_SNAP_RATIO 1.25
#define BG_HETERO_OH_CAP_NS 80000ull

static const uint32_t kGpuNttP[3] = {2013265921u, 1811939329u, 2113929217u};
static const uint32_t kGpuNttG[3] = {31u, 13u, 5u};
static const uint32_t kGpuNttPinvNeg[3] = {0x77ffffffu, 0x6bffffffu,
                                           0x7dffffffu};
static const uint32_t kGpuNttR[3] = {268435454u, 671088638u, 67108862u};

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_bigint_mode m)
{
    return m >= BM_BIGINT_AUTO && m <= BM_BIGINT_HETERO;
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

static inline uint32_t next_pow2_u32(uint32_t x)
{
    uint32_t n = 1u;
    while (n < x) n <<= 1;
    return n;
}

static inline uint32_t log2_u32(uint32_t x)
{
    uint32_t k = 0u;
    while ((1u << k) < x) k++;
    return k;
}

// Strict 128-byte cache-line step for arbitrary row byte strides (including
// non-multiple strides >= 128 B).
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

static uint32_t gpu_pow_mod(uint32_t base, uint64_t exp, uint32_t p)
{
    uint64_t r = 1ull;
    uint64_t b = base % p;
    while (exp > 0ull) {
        if ((exp & 1ull) != 0ull) r = (r * b) % p;
        b = (b * b) % p;
        exp >>= 1;
    }
    return (uint32_t)r;
}

static inline uint32_t gpu_shoup(uint32_t w, uint32_t p)
{
    return (uint32_t)((((uint64_t)w) << 32) / (uint64_t)p);
}

// ---------------------------------------------------------------------------
// Metal Shader Source — Part 1: 3-Prime CRT NTT, Carry Scan, DivRem & ISqrt
// ---------------------------------------------------------------------------

static const char kBigIntMslPart1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "inline uint bg_ballot(bool p) {\n"
    "    return uint(simd_vote::vote_t(simd_ballot(p)));\n"
    "}\n"
    "\n"
    "#define BG_P0 2013265921u\n"
    "#define BG_P1 1811939329u\n"
    "#define BG_P2 2113929217u\n"
    "#define BG_INV_P0_P1 1811939320u\n"
    "#define BG_INV_P01_P2 147u\n"
    "#define BG_P01_LO 0xe4000001u\n"
    "#define BG_P01_HI 0x32a00000u\n"
    "\n"
    "inline uint red_u32(uint x, uint p) {\n"
    "    if (x >= p) x -= p;\n"
    "    if (x >= p) x -= p;\n"
    "    return x;\n"
    "}\n"
    "inline uint add_mod(uint a, uint b, uint p) {\n"
    "    uint s = a + b;\n"
    "    return s >= p ? (s - p) : s;\n"
    "}\n"
    "inline uint sub_mod(uint a, uint b, uint p) {\n"
    "    return a >= b ? (a - b) : (a + p - b);\n"
    "}\n"
    "inline uint mul_shoup(uint a, uint w, uint ws, uint p) {\n"
    "    uint q = mulhi(a, ws);\n"
    "    uint r = a * w - q * p;\n"
    "    return r >= p ? (r - p) : r;\n"
    "}\n"
    "inline uint mul_mont(uint a, uint b, uint p, uint pinv) {\n"
    "    ulong t = (ulong)a * (ulong)b;\n"
    "    uint m = (uint)t * pinv;\n"
    "    uint u = (uint)((t + (ulong)m * (ulong)p) >> 32);\n"
    "    return u >= p ? (u - p) : u;\n"
    "}\n"
    "inline uint swz(uint i) { return i ^ ((i >> 5) & 31u); }\n"
    "inline uint bitrev_u32(uint x, uint bits) {\n"
    "    uint r = 0u;\n"
    "    for (uint i = 0u; i < bits; i++) {\n"
    "        r = (r << 1) | (x & 1u);\n"
    "        x >>= 1;\n"
    "    }\n"
    "    return r;\n"
    "}\n"
    "inline uint tw_pow(constant uint2 *ptab, uint exp, uint p) {\n"
    "    uint acc = 1u;\n"
    "    uint k = 0u;\n"
    "    while (exp != 0u) {\n"
    "        if ((exp & 1u) != 0u) {\n"
    "            uint2 tw = ptab[k];\n"
    "            acc = mul_shoup(acc, tw.x, tw.y, p);\n"
    "        }\n"
    "        exp >>= 1;\n"
    "        k++;\n"
    "    }\n"
    "    return acc;\n"
    "}\n"
    "\n"
    "inline void ntt_dif_tg(threadgroup uint *sm, uint M, uint tid,\n"
    "                       constant uint2 *tw_fwd, uint p) {\n"
    "    uint log_m = 31u - clz(M);\n"
    "    for (int s = (int)log_m - 1; s >= 0; s--) {\n"
    "        uint hsz = 1u << (uint)s;\n"
    "        uint mask = hsz - 1u;\n"
    "        for (uint b = tid; b < (M >> 1); b += 256u) {\n"
    "            uint blk = b >> (uint)s;\n"
    "            uint j = b & mask;\n"
    "            uint i0 = (blk << ((uint)s + 1u)) + j;\n"
    "            uint i1 = i0 + hsz;\n"
    "            uint u = sm[swz(i0)];\n"
    "            uint v = sm[swz(i1)];\n"
    "            uint2 tw = tw_fwd[hsz + j];\n"
    "            sm[swz(i0)] = add_mod(u, v, p);\n"
    "            sm[swz(i1)] = mul_shoup(sub_mod(u, v, p), tw.x, tw.y, p);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void ntt_dit_tg(threadgroup uint *sm, uint M, uint tid,\n"
    "                       constant uint2 *tw_inv, uint p) {\n"
    "    uint log_m = 31u - clz(M);\n"
    "    for (uint s = 0u; s < log_m; s++) {\n"
    "        uint hsz = 1u << s;\n"
    "        uint mask = hsz - 1u;\n"
    "        for (uint b = tid; b < (M >> 1); b += 256u) {\n"
    "            uint blk = b >> s;\n"
    "            uint j = b & mask;\n"
    "            uint i0 = (blk << (s + 1u)) + j;\n"
    "            uint i1 = i0 + hsz;\n"
    "            uint u = sm[swz(i0)];\n"
    "            uint2 tw = tw_inv[hsz + j];\n"
    "            uint vm = mul_shoup(sm[swz(i1)], tw.x, tw.y, p);\n"
    "            sm[swz(i0)] = add_mod(u, vm, p);\n"
    "            sm[swz(i1)] = sub_mod(u, vm, p);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 1. Single-TG small/batched NTT convolution (N <= 4096, 1 TG per item)\n"
    "struct NttSmallP {\n"
    "    uint n_a; uint n_b; uint N; uint batch;\n"
    "    uint p; uint pinv; uint scale; uint scale_s;\n"
    "    uint is_sq; uint a_off_w; uint b_off_w; uint pad;\n"
    "};\n"
    "kernel void bg_ntt_small_conv(\n"
    "    device const uint *a [[buffer(0)]],\n"
    "    device const uint *b [[buffer(1)]],\n"
    "    device uint *z_out [[buffer(2)]],\n"
    "    constant uint2 *tw_fwd [[buffer(3)]],\n"
    "    constant uint2 *tw_inv [[buffer(4)]],\n"
    "    constant NttSmallP &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (tgid >= P.batch) return;\n"
    "    threadgroup uint sm[4096];\n"
    "    const uint N = P.N;\n"
    "    const uint p = P.p;\n"
    "    const uint a_base = P.a_off_w + tgid * P.n_a;\n"
    "    for (uint i = tid; i < N; i += 256u) {\n"
    "        sm[swz(i)] = (i < P.n_a) ? red_u32(a[a_base + i], p) : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    ntt_dif_tg(sm, N, tid, tw_fwd, p);\n"
    "    if (P.is_sq != 0u) {\n"
    "        for (uint i = tid; i < N; i += 256u) {\n"
    "            uint v = sm[swz(i)];\n"
    "            sm[swz(i)] = mul_mont(v, v, p, P.pinv);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    } else {\n"
    "        uint ar0=0,ar1=0,ar2=0,ar3=0,ar4=0,ar5=0,ar6=0,ar7=0;\n"
    "        uint ar8=0,ar9=0,ar10=0,ar11=0,ar12=0,ar13=0,ar14=0,ar15=0;\n"
    "        const uint E = (N + 255u) >> 8;\n"
    "        if (E > 0u && tid < N) ar0 = sm[swz(tid)];\n"
    "        if (E > 1u && tid + 256u < N) ar1 = sm[swz(tid + 256u)];\n"
    "        if (E > 2u && tid + 512u < N) ar2 = sm[swz(tid + 512u)];\n"
    "        if (E > 3u && tid + 768u < N) ar3 = sm[swz(tid + 768u)];\n"
    "        if (E > 4u && tid + 1024u < N) ar4 = sm[swz(tid + 1024u)];\n"
    "        if (E > 5u && tid + 1280u < N) ar5 = sm[swz(tid + 1280u)];\n"
    "        if (E > 6u && tid + 1536u < N) ar6 = sm[swz(tid + 1536u)];\n"
    "        if (E > 7u && tid + 1792u < N) ar7 = sm[swz(tid + 1792u)];\n"
    "        if (E > 8u && tid + 2048u < N) ar8 = sm[swz(tid + 2048u)];\n"
    "        if (E > 9u && tid + 2304u < N) ar9 = sm[swz(tid + 2304u)];\n"
    "        if (E > 10u && tid + 2560u < N) ar10 = sm[swz(tid + 2560u)];\n"
    "        if (E > 11u && tid + 2816u < N) ar11 = sm[swz(tid + 2816u)];\n"
    "        if (E > 12u && tid + 3072u < N) ar12 = sm[swz(tid + 3072u)];\n"
    "        if (E > 13u && tid + 3328u < N) ar13 = sm[swz(tid + 3328u)];\n"
    "        if (E > 14u && tid + 3584u < N) ar14 = sm[swz(tid + 3584u)];\n"
    "        if (E > 15u && tid + 3840u < N) ar15 = sm[swz(tid + 3840u)];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const uint b_base = P.b_off_w + tgid * P.n_b;\n"
    "        for (uint i = tid; i < N; i += 256u) {\n"
    "            sm[swz(i)] = (i < P.n_b) ? red_u32(b[b_base + i], p) : 0u;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ntt_dif_tg(sm, N, tid, tw_fwd, p);\n"
    "        if (E > 0u && tid < N) sm[swz(tid)] = mul_mont(ar0, sm[swz(tid)], p, P.pinv);\n"
    "        if (E > 1u && tid + 256u < N) sm[swz(tid + 256u)] = mul_mont(ar1, sm[swz(tid + 256u)], p, P.pinv);\n"
    "        if (E > 2u && tid + 512u < N) sm[swz(tid + 512u)] = mul_mont(ar2, sm[swz(tid + 512u)], p, P.pinv);\n"
    "        if (E > 3u && tid + 768u < N) sm[swz(tid + 768u)] = mul_mont(ar3, sm[swz(tid + 768u)], p, P.pinv);\n"
    "        if (E > 4u && tid + 1024u < N) sm[swz(tid + 1024u)] = mul_mont(ar4, sm[swz(tid + 1024u)], p, P.pinv);\n"
    "        if (E > 5u && tid + 1280u < N) sm[swz(tid + 1280u)] = mul_mont(ar5, sm[swz(tid + 1280u)], p, P.pinv);\n"
    "        if (E > 6u && tid + 1536u < N) sm[swz(tid + 1536u)] = mul_mont(ar6, sm[swz(tid + 1536u)], p, P.pinv);\n"
    "        if (E > 7u && tid + 1792u < N) sm[swz(tid + 1792u)] = mul_mont(ar7, sm[swz(tid + 1792u)], p, P.pinv);\n"
    "        if (E > 8u && tid + 2048u < N) sm[swz(tid + 2048u)] = mul_mont(ar8, sm[swz(tid + 2048u)], p, P.pinv);\n"
    "        if (E > 9u && tid + 2304u < N) sm[swz(tid + 2304u)] = mul_mont(ar9, sm[swz(tid + 2304u)], p, P.pinv);\n"
    "        if (E > 10u && tid + 2560u < N) sm[swz(tid + 2560u)] = mul_mont(ar10, sm[swz(tid + 2560u)], p, P.pinv);\n"
    "        if (E > 11u && tid + 2816u < N) sm[swz(tid + 2816u)] = mul_mont(ar11, sm[swz(tid + 2816u)], p, P.pinv);\n"
    "        if (E > 12u && tid + 3072u < N) sm[swz(tid + 3072u)] = mul_mont(ar12, sm[swz(tid + 3072u)], p, P.pinv);\n"
    "        if (E > 13u && tid + 3328u < N) sm[swz(tid + 3328u)] = mul_mont(ar13, sm[swz(tid + 3328u)], p, P.pinv);\n"
    "        if (E > 14u && tid + 3584u < N) sm[swz(tid + 3584u)] = mul_mont(ar14, sm[swz(tid + 3584u)], p, P.pinv);\n"
    "        if (E > 15u && tid + 3840u < N) sm[swz(tid + 3840u)] = mul_mont(ar15, sm[swz(tid + 3840u)], p, P.pinv);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    ntt_dit_tg(sm, N, tid, tw_inv, p);\n"
    "    const uint z_base = tgid * N;\n"
    "    for (uint i = tid; i < N; i += 256u) {\n"
    "        z_out[z_base + i] = mul_shoup(sm[swz(i)], P.scale, P.scale_s, p);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2. Four-Step NTT kernels for N > 4096 (N = R * C, R, C <= 4096)\n"
    "struct NttUnpackP { uint n_in; uint R; uint C; uint p; uint in_off_w; uint pad; };\n"
    "kernel void bg_ntt_unpack_transpose(\n"
    "    device const uint *src [[buffer(0)]],\n"
    "    device uint *dst_cxr [[buffer(1)]],\n"
    "    constant NttUnpackP &P [[buffer(2)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint2 ltid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tile[32][33];\n"
    "    uint c0 = tgid.x * 32u;\n"
    "    uint r0 = tgid.y * 32u;\n"
    "    for (uint dy = 0u; dy < 32u; dy += 8u) {\n"
    "        uint r = r0 + ltid.y + dy;\n"
    "        uint c = c0 + ltid.x;\n"
    "        uint v = 0u;\n"
    "        if (r < P.R && c < P.C) {\n"
    "            uint k = r * P.C + c;\n"
    "            if (k < P.n_in) v = red_u32(src[P.in_off_w + k], P.p);\n"
    "        }\n"
    "        tile[ltid.y + dy][ltid.x] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint dy = 0u; dy < 32u; dy += 8u) {\n"
    "        uint c = c0 + ltid.y + dy;\n"
    "        uint r = r0 + ltid.x;\n"
    "        if (c < P.C && r < P.R) {\n"
    "            dst_cxr[c * P.R + r] = tile[ltid.x][ltid.y + dy];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "struct NttTransP { uint rows; uint cols; };\n"
    "kernel void bg_ntt_transpose(\n"
    "    device const uint *src [[buffer(0)]],\n"
    "    device uint *dst [[buffer(1)]],\n"
    "    constant NttTransP &P [[buffer(2)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint2 ltid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tile[32][33];\n"
    "    uint c0 = tgid.x * 32u;\n"
    "    uint r0 = tgid.y * 32u;\n"
    "    for (uint dy = 0u; dy < 32u; dy += 8u) {\n"
    "        uint r = r0 + ltid.y + dy;\n"
    "        uint c = c0 + ltid.x;\n"
    "        tile[ltid.y + dy][ltid.x] = (r < P.rows && c < P.cols) ? src[r * P.cols + c] : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint dy = 0u; dy < 32u; dy += 8u) {\n"
    "        uint c = c0 + ltid.y + dy;\n"
    "        uint r = r0 + ltid.x;\n"
    "        if (c < P.cols && r < P.rows) dst[c * P.rows + r] = tile[ltid.x][ltid.y + dy];\n"
    "    }\n"
    "}\n"
    "\n"
    "struct NttColP {\n"
    "    uint R; uint C; uint lg_r; uint p; uint pinv; uint scale; uint scale_s; uint is_inv;\n"
    "};\n"
    "kernel void bg_ntt_col_step(\n"
    "    device uint *buf [[buffer(0)]],\n"
    "    constant uint2 *tw_tab [[buffer(1)]],\n"
    "    constant uint2 *pow2_tab [[buffer(2)]],\n"
    "    constant NttColP &P [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (tgid >= P.C) return;\n"
    "    threadgroup uint sm[4096];\n"
    "    const uint R = P.R;\n"
    "    const uint p = P.p;\n"
    "    const uint base = tgid * R;\n"
    "    for (uint r = tid; r < R; r += 256u) sm[swz(r)] = buf[base + r];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (P.is_inv == 0u) {\n"
    "        ntt_dif_tg(sm, R, tid, tw_tab, p);\n"
    "        for (uint r = tid; r < R; r += 256u) {\n"
    "            uint v = sm[swz(r)];\n"
    "            if (tgid != 0u) {\n"
    "                uint rt = bitrev_u32(r, P.lg_r);\n"
    "                if (rt != 0u) {\n"
    "                    uint w = tw_pow(pow2_tab, rt * tgid, p);\n"
    "                    v = (uint)(((ulong)v * (ulong)w) % (ulong)p);\n"
    "                }\n"
    "            }\n"
    "            buf[base + r] = v;\n"
    "        }\n"
    "    } else {\n"
    "        ntt_dit_tg(sm, R, tid, tw_tab, p);\n"
    "        for (uint r = tid; r < R; r += 256u) {\n"
    "            buf[base + r] = mul_shoup(sm[swz(r)], P.scale, P.scale_s, p);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "struct NttRowFusedP {\n"
    "    uint R; uint C; uint lg_r; uint p; uint pinv; uint scale; uint scale_s; uint is_sq;\n"
    "};\n"
    "kernel void bg_ntt_row_fused(\n"
    "    device uint *buf_a [[buffer(0)]],\n"
    "    device const uint *buf_b [[buffer(1)]],\n"
    "    constant uint2 *tw_fwd [[buffer(2)]],\n"
    "    constant uint2 *tw_inv [[buffer(3)]],\n"
    "    constant uint2 *pow2_inv [[buffer(4)]],\n"
    "    constant NttRowFusedP &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (tgid >= P.R) return;\n"
    "    threadgroup uint sm[4096];\n"
    "    const uint C = P.C;\n"
    "    const uint p = P.p;\n"
    "    const uint base = tgid * C;\n"
    "    for (uint c = tid; c < C; c += 256u) sm[swz(c)] = buf_a[base + c];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    ntt_dif_tg(sm, C, tid, tw_fwd, p);\n"
    "    if (P.is_sq != 0u) {\n"
    "        for (uint c = tid; c < C; c += 256u) {\n"
    "            uint v = sm[swz(c)];\n"
    "            sm[swz(c)] = mul_mont(v, v, p, P.pinv);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    } else {\n"
    "        uint ar0=0,ar1=0,ar2=0,ar3=0,ar4=0,ar5=0,ar6=0,ar7=0;\n"
    "        uint ar8=0,ar9=0,ar10=0,ar11=0,ar12=0,ar13=0,ar14=0,ar15=0;\n"
    "        const uint E = (C + 255u) >> 8;\n"
    "        if (E > 0u && tid < C) ar0 = sm[swz(tid)];\n"
    "        if (E > 1u && tid + 256u < C) ar1 = sm[swz(tid + 256u)];\n"
    "        if (E > 2u && tid + 512u < C) ar2 = sm[swz(tid + 512u)];\n"
    "        if (E > 3u && tid + 768u < C) ar3 = sm[swz(tid + 768u)];\n"
    "        if (E > 4u && tid + 1024u < C) ar4 = sm[swz(tid + 1024u)];\n"
    "        if (E > 5u && tid + 1280u < C) ar5 = sm[swz(tid + 1280u)];\n"
    "        if (E > 6u && tid + 1536u < C) ar6 = sm[swz(tid + 1536u)];\n"
    "        if (E > 7u && tid + 1792u < C) ar7 = sm[swz(tid + 1792u)];\n"
    "        if (E > 8u && tid + 2048u < C) ar8 = sm[swz(tid + 2048u)];\n"
    "        if (E > 9u && tid + 2304u < C) ar9 = sm[swz(tid + 2304u)];\n"
    "        if (E > 10u && tid + 2560u < C) ar10 = sm[swz(tid + 2560u)];\n"
    "        if (E > 11u && tid + 2816u < C) ar11 = sm[swz(tid + 2816u)];\n"
    "        if (E > 12u && tid + 3072u < C) ar12 = sm[swz(tid + 3072u)];\n"
    "        if (E > 13u && tid + 3328u < C) ar13 = sm[swz(tid + 3328u)];\n"
    "        if (E > 14u && tid + 3584u < C) ar14 = sm[swz(tid + 3584u)];\n"
    "        if (E > 15u && tid + 3840u < C) ar15 = sm[swz(tid + 3840u)];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint c = tid; c < C; c += 256u) sm[swz(c)] = buf_b[base + c];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ntt_dif_tg(sm, C, tid, tw_fwd, p);\n"
    "        if (E > 0u && tid < C) sm[swz(tid)] = mul_mont(ar0, sm[swz(tid)], p, P.pinv);\n"
    "        if (E > 1u && tid + 256u < C) sm[swz(tid + 256u)] = mul_mont(ar1, sm[swz(tid + 256u)], p, P.pinv);\n"
    "        if (E > 2u && tid + 512u < C) sm[swz(tid + 512u)] = mul_mont(ar2, sm[swz(tid + 512u)], p, P.pinv);\n"
    "        if (E > 3u && tid + 768u < C) sm[swz(tid + 768u)] = mul_mont(ar3, sm[swz(tid + 768u)], p, P.pinv);\n"
    "        if (E > 4u && tid + 1024u < C) sm[swz(tid + 1024u)] = mul_mont(ar4, sm[swz(tid + 1024u)], p, P.pinv);\n"
    "        if (E > 5u && tid + 1280u < C) sm[swz(tid + 1280u)] = mul_mont(ar5, sm[swz(tid + 1280u)], p, P.pinv);\n"
    "        if (E > 6u && tid + 1536u < C) sm[swz(tid + 1536u)] = mul_mont(ar6, sm[swz(tid + 1536u)], p, P.pinv);\n"
    "        if (E > 7u && tid + 1792u < C) sm[swz(tid + 1792u)] = mul_mont(ar7, sm[swz(tid + 1792u)], p, P.pinv);\n"
    "        if (E > 8u && tid + 2048u < C) sm[swz(tid + 2048u)] = mul_mont(ar8, sm[swz(tid + 2048u)], p, P.pinv);\n"
    "        if (E > 9u && tid + 2304u < C) sm[swz(tid + 2304u)] = mul_mont(ar9, sm[swz(tid + 2304u)], p, P.pinv);\n"
    "        if (E > 10u && tid + 2560u < C) sm[swz(tid + 2560u)] = mul_mont(ar10, sm[swz(tid + 2560u)], p, P.pinv);\n"
    "        if (E > 11u && tid + 2816u < C) sm[swz(tid + 2816u)] = mul_mont(ar11, sm[swz(tid + 2816u)], p, P.pinv);\n"
    "        if (E > 12u && tid + 3072u < C) sm[swz(tid + 3072u)] = mul_mont(ar12, sm[swz(tid + 3072u)], p, P.pinv);\n"
    "        if (E > 13u && tid + 3328u < C) sm[swz(tid + 3328u)] = mul_mont(ar13, sm[swz(tid + 3328u)], p, P.pinv);\n"
    "        if (E > 14u && tid + 3584u < C) sm[swz(tid + 3584u)] = mul_mont(ar14, sm[swz(tid + 3584u)], p, P.pinv);\n"
    "        if (E > 15u && tid + 3840u < C) sm[swz(tid + 3840u)] = mul_mont(ar15, sm[swz(tid + 3840u)], p, P.pinv);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    ntt_dit_tg(sm, C, tid, tw_inv, p);\n"
    "    const uint rt = bitrev_u32(tgid, P.lg_r);\n"
    "    for (uint c = tid; c < C; c += 256u) {\n"
    "        uint v = mul_shoup(sm[swz(c)], P.scale, P.scale_s, p);\n"
    "        if (rt != 0u && c != 0u) {\n"
    "            uint w = tw_pow(pow2_inv, rt * c, p);\n"
    "            v = (uint)(((ulong)v * (ulong)w) % (ulong)p);\n"
    "        }\n"
    "        buf_a[base + c] = v;\n"
    "    }\n"
    "}\n"
    "\n"
    "// 3. Garner CRT + 3-Pass Parallel Block Carry Propagation (1024 limbs/TG)\n"
    "inline void garner_u96(uint r0, uint r1, uint r2, thread uint &w0, thread uint &w1, thread uint &w2) {\n"
    "    uint x0 = r0;\n"
    "    uint x0_m1 = x0 >= BG_P1 ? (x0 - BG_P1) : x0;\n"
    "    uint d1 = sub_mod(r1, x0_m1, BG_P1);\n"
    "    uint x1 = (uint)(((ulong)d1 * (ulong)BG_INV_P0_P1) % (ulong)BG_P1);\n"
    "    ulong t01 = (ulong)x0 + (ulong)x1 * (ulong)BG_P0;\n"
    "    uint t01_m2 = (uint)(t01 % (ulong)BG_P2);\n"
    "    uint d2 = sub_mod(r2, t01_m2, BG_P2);\n"
    "    uint x2 = (uint)(((ulong)d2 * (ulong)BG_INV_P01_P2) % (ulong)BG_P2);\n"
    "    ulong lo = (ulong)x2 * (ulong)BG_P01_LO + (uint)t01;\n"
    "    ulong mid = (ulong)x2 * (ulong)BG_P01_HI + (t01 >> 32) + (lo >> 32);\n"
    "    w0 = (uint)lo; w1 = (uint)mid; w2 = (uint)(mid >> 32);\n"
    "}\n"
    "\n"
    "// Batched small CRT+carry (N <= 4096, 1 thread per batch item when small, or 1 TG per batch item)\n"
    "struct CrtBatchP { uint n_out; uint N; uint batch; uint out_off_w; };\n"
    "kernel void bg_crt_batch_small(\n"
    "    device const uint *z0 [[buffer(0)]],\n"
    "    device const uint *z1 [[buffer(1)]],\n"
    "    device const uint *z2 [[buffer(2)]],\n"
    "    device uint *out [[buffer(3)]],\n"
    "    constant CrtBatchP &P [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.batch) return;\n"
    "    const uint zb = gid * P.N;\n"
    "    const uint ob = P.out_off_w + gid * P.n_out;\n"
    "    ulong carry = 0ull;\n"
    "    for (uint k = 0u; k < P.n_out; k++) {\n"
    "        uint w0, w1, w2;\n"
    "        garner_u96(z0[zb + k], z1[zb + k], z2[zb + k], w0, w1, w2);\n"
    "        ulong lo = (ulong)w0 + (uint)carry;\n"
    "        out[ob + k] = (uint)lo;\n"
    "        carry = (lo >> 32) + (carry >> 32) + (ulong)w1 + ((ulong)w2 << 32);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Large single-product 3-pass parallel CRT + carry propagation (1024 limbs/TG)\n"
    "struct CrtLargeP { uint n_out; uint n_blocks; uint out_off_w; uint pad; };\n"
    "struct BlkCarry { ulong cout; ulong lo; uint hi_all1; uint pad; };\n"
    "kernel void bg_crt_pass1(\n"
    "    device const uint *z0 [[buffer(0)]],\n"
    "    device const uint *z1 [[buffer(1)]],\n"
    "    device const uint *z2 [[buffer(2)]],\n"
    "    device uint *out [[buffer(3)]],\n"
    "    device BlkCarry *blks [[buffer(4)]],\n"
    "    constant CrtLargeP &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (tgid >= P.n_blocks) return;\n"
    "    threadgroup ulong tg_c[256];\n"
    "    threadgroup uint sg_g[8];\n"
    "    threadgroup uint sg_p[8];\n"
    "    threadgroup uint sg_hi[8];\n"
    "    threadgroup ulong tg_lo0;\n"
    "    const uint base = tgid * 1024u + tid * 4u;\n"
    "    uint d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;\n"
    "    ulong c = 0ull;\n"
    "    for (uint j = 0u; j < 4u; j++) {\n"
    "        uint k = base + j;\n"
    "        uint w0 = 0u, w1 = 0u, w2 = 0u;\n"
    "        if (k < P.n_out) garner_u96(z0[k], z1[k], z2[k], w0, w1, w2);\n"
    "        ulong lo = (ulong)w0 + (uint)c;\n"
    "        uint dj = (uint)lo;\n"
    "        if (j == 0u) d0 = dj; else if (j == 1u) d1 = dj; else if (j == 2u) d2 = dj; else d3 = dj;\n"
    "        c = (lo >> 32) + (c >> 32) + (ulong)w1 + ((ulong)w2 << 32);\n"
    "    }\n"
    "    tg_c[tid] = c;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    ulong cin = (tid > 0u) ? tg_c[tid - 1u] : 0ull;\n"
    "    ulong s0 = (ulong)d0 + (uint)cin; d0 = (uint)s0;\n"
    "    ulong s1 = (ulong)d1 + (uint)(cin >> 32) + (s0 >> 32); d1 = (uint)s1;\n"
    "    ulong s2 = (ulong)d2 + (s1 >> 32); d2 = (uint)s2;\n"
    "    ulong s3 = (ulong)d3 + (s2 >> 32); d3 = (uint)s3;\n"
    "    uint g = (uint)(s3 >> 32);\n"
    "    uint p_all = ((d0 & d1 & d2 & d3) == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    // Within-simdgroup 1-bit carry scan\n"
    "    uint gm = bg_ballot(g != 0u);\n"
    "    uint pm = bg_ballot(p_all != 0u);\n"
    "    ulong cbits = (((ulong)gm << 1) + (ulong)pm) ^ (ulong)pm;\n"
    "    uint my_c_in = (uint)((cbits >> sgl) & 1ull);\n"
    "    if (sgl == 0u) {\n"
    "        sg_g[sgid] = (uint)((cbits >> 32) & 1ull);\n"
    "        sg_p[sgid] = (pm == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint sg_cin = 0u;\n"
    "    if (sgid > 0u) {\n"
    "        uint cc = 0u;\n"
    "        for (uint u = 0u; u < sgid; u++) cc = sg_g[u] | (sg_p[u] & cc);\n"
    "        sg_cin = cc;\n"
    "    }\n"
    "    // Combine sg_cin propagating through prior threads in this simdgroup\n"
    "    uint pre_p_mask = (sgl == 0u) ? 0u : ((1u << sgl) - 1u);\n"
    "    uint sg_prop_to_me = ((pm & pre_p_mask) == pre_p_mask) ? 1u : 0u;\n"
    "    uint tot_c = my_c_in | (sg_cin & sg_prop_to_me);\n"
    "    if (tot_c != 0u) {\n"
    "        ulong t0 = (ulong)d0 + 1ull; d0 = (uint)t0;\n"
    "        ulong t1 = (ulong)d1 + (t0 >> 32); d1 = (uint)t1;\n"
    "        ulong t2 = (ulong)d2 + (t1 >> 32); d2 = (uint)t2;\n"
    "        d3 = d3 + (uint)(t2 >> 32);\n"
    "    }\n"
    "    if (base + 0u < P.n_out) out[P.out_off_w + base + 0u] = d0;\n"
    "    if (base + 1u < P.n_out) out[P.out_off_w + base + 1u] = d1;\n"
    "    if (base + 2u < P.n_out) out[P.out_off_w + base + 2u] = d2;\n"
    "    if (base + 3u < P.n_out) out[P.out_off_w + base + 3u] = d3;\n"
    "    uint my_hi1 = (tid == 0u) ? (((d2 & d3) == 0xFFFFFFFFu) ? 1u : 0u)\n"
    "                              : (((d0 & d1 & d2 & d3) == 0xFFFFFFFFu) ? 1u : 0u);\n"
    "    uint sg_hi1 = simd_all(my_hi1 != 0u) ? 1u : 0u;\n"
    "    if (sgl == 0u) sg_hi[sgid] = sg_hi1;\n"
    "    if (tid == 0u) tg_lo0 = (ulong)d0 | ((ulong)d1 << 32);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint bg = 0u;\n"
    "        uint allh = 1u;\n"
    "        for (uint u = 0u; u < 8u; u++) {\n"
    "            bg = sg_g[u] | (sg_p[u] & bg);\n"
    "            allh &= sg_hi[u];\n"
    "        }\n"
    "        blks[tgid].cout = tg_c[255] + (ulong)bg;\n"
    "        blks[tgid].lo = tg_lo0;\n"
    "        blks[tgid].hi_all1 = allh;\n"
    "        blks[tgid].pad = 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bg_crt_pass2(\n"
    "    device const BlkCarry *blks [[buffer(0)]],\n"
    "    device ulong *tot_cin [[buffer(1)]],\n"
    "    constant CrtLargeP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint c_scan = 0u;\n"
    "    for (uint b = 0u; b < P.n_blocks; b++) {\n"
    "        ulong raw_cin = (b > 0u) ? blks[b - 1u].cout : 0ull;\n"
    "        ulong tc = raw_cin + (ulong)c_scan;\n"
    "        tot_cin[b] = tc;\n"
    "        ulong lo = blks[b].lo;\n"
    "        uint ovf = (lo > (0xFFFFFFFFFFFFFFFFull - tc)) ? 1u : 0u;\n"
    "        c_scan = (ovf != 0u && blks[b].hi_all1 != 0u) ? 1u : 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bg_crt_pass3(\n"
    "    device uint *out [[buffer(0)]],\n"
    "    device const ulong *tot_cin [[buffer(1)]],\n"
    "    constant CrtLargeP &P [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (tgid >= P.n_blocks) return;\n"
    "    ulong tc = tot_cin[tgid];\n"
    "    if (tc == 0ull) return;\n"
    "    threadgroup uint tg_c0;\n"
    "    threadgroup uint sg_p[8];\n"
    "    const uint base = tgid * 1024u + tid * 4u;\n"
    "    uint d0 = (base + 0u < P.n_out) ? out[P.out_off_w + base + 0u] : 0u;\n"
    "    uint d1 = (base + 1u < P.n_out) ? out[P.out_off_w + base + 1u] : 0u;\n"
    "    uint d2 = (base + 2u < P.n_out) ? out[P.out_off_w + base + 2u] : 0u;\n"
    "    uint d3 = (base + 3u < P.n_out) ? out[P.out_off_w + base + 3u] : 0u;\n"
    "    if (tid == 0u) {\n"
    "        ulong s0 = (ulong)d0 + (uint)tc; d0 = (uint)s0;\n"
    "        ulong s1 = (ulong)d1 + (uint)(tc >> 32) + (s0 >> 32); d1 = (uint)s1;\n"
    "        ulong s2 = (ulong)d2 + (s1 >> 32); d2 = (uint)s2;\n"
    "        ulong s3 = (ulong)d3 + (s2 >> 32); d3 = (uint)s3;\n"
    "        if (base + 0u < P.n_out) out[P.out_off_w + base + 0u] = d0;\n"
    "        if (base + 1u < P.n_out) out[P.out_off_w + base + 1u] = d1;\n"
    "        if (base + 2u < P.n_out) out[P.out_off_w + base + 2u] = d2;\n"
    "        if (base + 3u < P.n_out) out[P.out_off_w + base + 3u] = d3;\n"
    "        tg_c0 = (uint)(s3 >> 32);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_c0 == 0u) return;\n"
    "    uint p_all = (tid == 0u) ? 1u : (((d0 & d1 & d2 & d3) == 0xFFFFFFFFu) ? 1u : 0u);\n"
    "    uint pm = bg_ballot(p_all != 0u);\n"
    "    if (sgl == 0u) sg_p[sgid] = (pm == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) return;\n"
    "    uint pre_sg = 1u;\n"
    "    for (uint u = 0u; u < sgid; u++) pre_sg &= sg_p[u];\n"
    "    uint pre_m = (sgl == 0u) ? 0u : ((1u << sgl) - 1u);\n"
    "    uint c_in = (pre_sg != 0u && ((pm & pre_m) == pre_m)) ? 1u : 0u;\n"
    "    if (c_in != 0u) {\n"
    "        ulong t0 = (ulong)d0 + 1ull; d0 = (uint)t0;\n"
    "        ulong t1 = (ulong)d1 + (t0 >> 32); d1 = (uint)t1;\n"
    "        ulong t2 = (ulong)d2 + (t1 >> 32); d2 = (uint)t2;\n"
    "        d3 = d3 + (uint)(t2 >> 32);\n"
    "        if (base + 0u < P.n_out) out[P.out_off_w + base + 0u] = d0;\n"
    "        if (base + 1u < P.n_out) out[P.out_off_w + base + 1u] = d1;\n"
    "        if (base + 2u < P.n_out) out[P.out_off_w + base + 2u] = d2;\n"
    "        if (base + 3u < P.n_out) out[P.out_off_w + base + 3u] = d3;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct MulSmallP { uint n_a; uint n_b; uint batch; uint a_off; uint b_off; uint o_off; };\n"
    "kernel void bg_mul_schoolbook_k(\n"
    "    device const uint *a [[buffer(0)]],\n"
    "    device const uint *b [[buffer(1)]],\n"
    "    device uint *out [[buffer(2)]],\n"
    "    constant MulSmallP &P [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.batch) return;\n"
    "    const uint n_out = P.n_a + P.n_b;\n"
    "    const uint ab = P.a_off + gid * P.n_a;\n"
    "    const uint bb = P.b_off + gid * P.n_b;\n"
    "    const uint ob = P.o_off + gid * n_out;\n"
    "    for (uint i = 0u; i < n_out; i++) out[ob + i] = 0u;\n"
    "    for (uint i = 0u; i < P.n_a; i++) {\n"
    "        ulong ai = (ulong)a[ab + i];\n"
    "        if (ai == 0ull) continue;\n"
    "        ulong carry = 0ull;\n"
    "        for (uint j = 0u; j < P.n_b; j++) {\n"
    "            carry += ai * (ulong)b[bb + j] + (ulong)out[ob + i + j];\n"
    "            out[ob + i + j] = (uint)carry;\n"
    "            carry >>= 32;\n"
    "        }\n"
    "        uint k = i + P.n_b;\n"
    "        while (carry != 0ull && k < n_out) {\n"
    "            carry += (ulong)out[ob + k];\n"
    "            out[ob + k] = (uint)carry;\n"
    "            carry >>= 32;\n"
    "            k++;\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Shader Source — Part 1B: Single-CB Newton-Raphson DivRem & ISqrt
// ---------------------------------------------------------------------------

static const char kBigIntMslPart1B[] =
    "\n"
    "// 4. DivRem & ISqrt Single-CB Helpers\n"
    "struct TopP { uint n; uint m; uint off_w; uint mode; };\n"
    "kernel void bg_find_top_k(\n"
    "    device const uint *src [[buffer(0)]],\n"
    "    device uint *ctl [[buffer(1)]],\n"
    "    constant TopP &P [[buffer(2)]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup uint sg_mx[8];\n"
    "    uint mx = 0u;\n"
    "    for (uint i = tid; i < P.n; i += 256u) {\n"
    "        if (src[P.off_w + i] != 0u) mx = max(mx, i + 1u);\n"
    "    }\n"
    "    mx = simd_max(mx);\n"
    "    if (sgl == 0u) sg_mx[sgid] = mx;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint e = 0u;\n"
    "        for (uint u = 0u; u < 8u; u++) e = max(e, sg_mx[u]);\n"
    "        if (P.mode == 0u) {\n"
    "            // divrem: b == 0 -> ctl[0] = 2 (BM_ERR_RANGE)\n"
    "            if (e == 0u) {\n"
    "                ctl[0] = 2u; ctl[1] = 0u; ctl[5] = 0u;\n"
    "            } else {\n"
    "                uint sh = clz(src[P.off_w + e - 1u]);\n"
    "                ctl[0] = 0u;\n"
    "                ctl[1] = 32u * (P.m - e) + sh;\n"
    "                ctl[5] = e;\n"
    "            }\n"
    "        } else {\n"
    "            // isqrt: a == 0 -> ctl[0] = 1 (zero flag, NOT error)\n"
    "            if (e == 0u) {\n"
    "                ctl[0] = 1u; ctl[1] = 0u; ctl[5] = 0u;\n"
    "            } else {\n"
    "                uint abits = (e - 1u) * 32u + (32u - clz(src[P.off_w + e - 1u]));\n"
    "                ctl[0] = 0u;\n"
    "                ctl[1] = (64u * P.m - abits) >> 1;\n"
    "                ctl[5] = e;\n"
    "            }\n"
    "        }\n"
    "        ctl[2] = 0u; ctl[3] = 0u; ctl[4] = 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct ShiftCtlP {\n"
    "    uint n_src; uint n_dst; uint src_off; uint dst_off;\n"
    "    uint dir; uint mult; uint skip_nz_ctl0; uint extra_shr1;\n"
    "};\n"
    "kernel void bg_shift_bits_ctl(\n"
    "    device const uint *src [[buffer(0)]],\n"
    "    device uint *dst [[buffer(1)]],\n"
    "    device const uint *ctl [[buffer(2)]],\n"
    "    constant ShiftCtlP &P [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.n_dst) return;\n"
    "    if (P.skip_nz_ctl0 != 0u && ctl[0] != 0u) { dst[P.dst_off + gid] = 0u; return; }\n"
    "    uint bits = (P.mult == 0u) ? P.extra_shr1 : (ctl[1] * P.mult + P.extra_shr1);\n"
    "    uint wsh = bits >> 5;\n"
    "    uint bsh = bits & 31u;\n"
    "    uint out_v = 0u;\n"
    "    if (P.dir == 0u) {\n"
    "        // left shift\n"
    "        if (gid >= wsh) {\n"
    "            uint si = gid - wsh;\n"
    "            uint cur = (si < P.n_src) ? src[P.src_off + si] : 0u;\n"
    "            if (bsh == 0u) {\n"
    "                out_v = cur;\n"
    "            } else {\n"
    "                uint prev = (si > 0u && (si - 1u) < P.n_src) ? src[P.src_off + si - 1u] : 0u;\n"
    "                out_v = (cur << bsh) | (prev >> (32u - bsh));\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        // right shift\n"
    "        uint si = gid + wsh;\n"
    "        uint cur = (si < P.n_src) ? src[P.src_off + si] : 0u;\n"
    "        if (bsh == 0u) {\n"
    "            out_v = cur;\n"
    "        } else {\n"
    "            uint nxt = (si + 1u < P.n_src) ? src[P.src_off + si + 1u] : 0u;\n"
    "            out_v = (cur >> bsh) | (nxt << (32u - bsh));\n"
    "        }\n"
    "    }\n"
    "    dst[P.dst_off + gid] = out_v;\n"
    "}\n"
    "\n"
    "struct InitP { uint m; uint h0; };\n"
    "kernel void bg_init_inv2_k(\n"
    "    device const uint *B [[buffer(0)]],\n"
    "    device uint *X [[buffer(1)]],\n"
    "    device const uint *ctl [[buffer(2)]],\n"
    "    constant InitP &P [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    if (ctl[0] != 0u) { X[0] = 0u; X[1] = 0u; X[2] = 0u; return; }\n"
    "    threadgroup uint xl[132];\n"
    "    threadgroup uint tl[208];\n"
    "    threadgroup uint rl[208];\n"
    "    threadgroup uint sl[72];\n"
    "    threadgroup uint dl[144];\n"
    "    ulong bh = ((ulong)B[P.m - 1u] << 32) | (ulong)B[P.m - 2u];\n"
    "    ulong rem = 0ull - bh;\n"
    "    if (rem == bh) {\n"
    "        xl[0] = 0u; xl[1] = 0u; xl[2] = 2u;\n"
    "    } else {\n"
    "        ulong q = 0ull;\n"
    "        for (int bit = 63; bit >= 0; bit--) {\n"
    "            uint top = (uint)(rem >> 63);\n"
    "            rem <<= 1;\n"
    "            if (top != 0u || rem >= bh) { rem -= bh; q |= (1ull << (uint)bit); }\n"
    "        }\n"
    "        xl[0] = (uint)q; xl[1] = (uint)(q >> 32); xl[2] = 1u;\n"
    "    }\n"
    "    uint h0 = (P.h0 > 2u && P.h0 <= 128u) ? P.h0 : 2u;\n"
    "    uint sks[10]; uint snk = 0u;\n"
    "    sks[snk++] = h0;\n"
    "    while (sks[snk - 1u] > 2u) {\n"
    "        uint prev = (sks[snk - 1u] + 2u) >> 1;\n"
    "        if (prev < 2u) prev = 2u;\n"
    "        sks[snk++] = prev;\n"
    "    }\n"
    "    uint h = 2u;\n"
    "    for (int si = (int)snk - 2; si >= 0; si--) {\n"
    "        uint k = sks[si];\n"
    "        uint sh1 = h - 1u, sh2 = h + 1u, tgt = k + h;\n"
    "        uint t_len = k + h + 1u, s_len = k - h + 2u;\n"
    "        uint b_off = P.m - k;\n"
    "        for (uint i = 0u; i < t_len; i++) tl[i] = 0u;\n"
    "        for (uint i = 0u; i < k; i++) {\n"
    "            ulong bi = (ulong)B[b_off + i], c = 0ull;\n"
    "            for (uint j = 0u; j <= h; j++) {\n"
    "                c += bi * (ulong)xl[j] + (ulong)tl[i + j];\n"
    "                tl[i + j] = (uint)c; c >>= 32;\n"
    "            }\n"
    "            tl[i + h + 1u] += (uint)c;\n"
    "        }\n"
    "        uint hi_nz = 0u, lo_nz = 0u, sh_nz = 0u;\n"
    "        for (uint i = 0u; i < t_len; i++) {\n"
    "            if (tl[i] != 0u) {\n"
    "                if (i > tgt) hi_nz = 1u;\n"
    "                if (i < tgt) lo_nz = 1u;\n"
    "                if (i < sh1) sh_nz = 1u;\n"
    "            }\n"
    "        }\n"
    "        uint tv = tl[tgt];\n"
    "        uint gt = (hi_nz != 0u || tv > 1u || (tv == 1u && lo_nz != 0u)) ? 1u : 0u;\n"
    "        if (gt == 0u) {\n"
    "            ulong br = 0ull;\n"
    "            for (uint i = 0u; i <= tgt; i++) {\n"
    "                ulong tv2 = (i == tgt) ? 1ull : 0ull;\n"
    "                ulong sb = (ulong)tl[i] + br;\n"
    "                rl[i] = (uint)(tv2 - sb);\n"
    "                br = (tv2 < sb) ? 1ull : 0ull;\n"
    "            }\n"
    "        } else {\n"
    "            ulong br = 0ull;\n"
    "            for (uint i = 0u; i <= tgt; i++) {\n"
    "                ulong av = (ulong)tl[i];\n"
    "                ulong sb = ((i == tgt) ? 1ull : 0ull) + br;\n"
    "                rl[i] = (uint)(av - sb);\n"
    "                br = (av < sb) ? 1ull : 0ull;\n"
    "            }\n"
    "        }\n"
    "        ulong sc = (gt != 0u && sh_nz != 0u) ? 1ull : 0ull;\n"
    "        for (uint i = 0u; i < s_len; i++) {\n"
    "            uint idx = sh1 + i;\n"
    "            sc += (idx <= tgt) ? (ulong)rl[idx] : 0ull;\n"
    "            sl[i] = (uint)sc; sc >>= 32;\n"
    "        }\n"
    "        uint d_tot = h + 1u + s_len;\n"
    "        for (uint i = 0u; i < d_tot; i++) dl[i] = 0u;\n"
    "        for (uint i = 0u; i <= h; i++) {\n"
    "            ulong xi = (ulong)xl[i], c = 0ull;\n"
    "            for (uint j = 0u; j < s_len; j++) {\n"
    "                c += xi * (ulong)sl[j] + (ulong)dl[i + j];\n"
    "                dl[i + j] = (uint)c; c >>= 32;\n"
    "            }\n"
    "            dl[i + s_len] += (uint)c;\n"
    "        }\n"
    "        uint dlo_nz = 0u;\n"
    "        for (uint i = 0u; i < sh2 && i < d_tot; i++) if (dl[i] != 0u) dlo_nz = 1u;\n"
    "        ulong dc = (gt != 0u && dlo_nz != 0u) ? 1ull : 0ull;\n"
    "        for (uint i = 0u; i <= k; i++) {\n"
    "            uint idx = sh2 + i;\n"
    "            dc += (idx < d_tot) ? (ulong)dl[idx] : 0ull;\n"
    "            tl[i] = (uint)dc; dc >>= 32;\n"
    "        }\n"
    "        uint shx = k - h;\n"
    "        if (gt == 0u) {\n"
    "            ulong c = 0ull;\n"
    "            for (uint i = 0u; i <= k; i++) {\n"
    "                ulong xv = (i >= shx) ? (ulong)xl[i - shx] : 0ull;\n"
    "                c += xv + (ulong)tl[i];\n"
    "                rl[i] = (uint)c; c >>= 32;\n"
    "            }\n"
    "        } else {\n"
    "            ulong br = 0ull;\n"
    "            for (uint i = 0u; i <= k; i++) {\n"
    "                ulong xv = (i >= shx) ? (ulong)xl[i - shx] : 0ull;\n"
    "                ulong sb = (ulong)tl[i] + br;\n"
    "                rl[i] = (uint)(xv - sb);\n"
    "                br = (xv < sb) ? 1ull : 0ull;\n"
    "            }\n"
    "        }\n"
    "        for (uint i = 0u; i <= k; i++) xl[i] = rl[i];\n"
    "        h = k;\n"
    "    }\n"
    "    for (uint i = 0u; i <= h; i++) X[i] = xl[i];\n"
    "}\n"
    "\n"
    "kernel void bg_init_invsqrt2_k(\n"
    "    device const uint *A [[buffer(0)]],\n"
    "    device uint *Y [[buffer(1)]],\n"
    "    device const uint *ctl [[buffer(2)]],\n"
    "    constant InitP &P [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    if (ctl[0] != 0u) { Y[0] = 0u; Y[1] = 0u; Y[2] = 0u; return; }\n"
    "    uint a4[4];\n"
    "    for (uint i = 0u; i < 4u; i++) a4[i] = A[2u * P.m - 4u + i];\n"
    "    uint y[3] = {0u, 0u, 0u};\n"
    "    uint y2[6];\n"
    "    uint prod[10];\n"
    "    for (int bit = 64; bit >= 0; bit--) {\n"
    "        y[(uint)bit >> 5] |= (1u << ((uint)bit & 31u));\n"
    "        for (uint i = 0u; i < 6u; i++) y2[i] = 0u;\n"
    "        for (uint i = 0u; i < 3u; i++) {\n"
    "            ulong c = 0ull;\n"
    "            for (uint j = 0u; j < 3u; j++) {\n"
    "                c += (ulong)y[i] * (ulong)y[j] + (ulong)y2[i + j];\n"
    "                y2[i + j] = (uint)c; c >>= 32;\n"
    "            }\n"
    "            y2[i + 3u] += (uint)c;\n"
    "        }\n"
    "        for (uint i = 0u; i < 10u; i++) prod[i] = 0u;\n"
    "        for (uint i = 0u; i < 6u; i++) {\n"
    "            ulong c = 0ull;\n"
    "            for (uint j = 0u; j < 4u; j++) {\n"
    "                c += (ulong)y2[i] * (ulong)a4[j] + (ulong)prod[i + j];\n"
    "                prod[i + j] = (uint)c; c >>= 32;\n"
    "            }\n"
    "            uint k = i + 4u;\n"
    "            while (c != 0ull && k < 10u) { c += (ulong)prod[k]; prod[k] = (uint)c; c >>= 32; k++; }\n"
    "        }\n"
    "        bool ok = true;\n"
    "        if (prod[9] != 0u || prod[8] > 1u) ok = false;\n"
    "        else if (prod[8] == 1u) {\n"
    "            for (uint i = 0u; i < 8u; i++) if (prod[i] != 0u) ok = false;\n"
    "        }\n"
    "        if (!ok) y[(uint)bit >> 5] &= ~(1u << ((uint)bit & 31u));\n"
    "    }\n"
    "    Y[0] = y[0]; Y[1] = y[1]; Y[2] = y[2];\n"
    "}\n"
    "\n"
    "struct ChkTgtP { uint t_len; uint tgt; uint sh1; uint pad; };\n"
    "kernel void bg_check_target_k(\n"
    "    device const uint *T [[buffer(0)]],\n"
    "    device uint *ctl [[buffer(1)]],\n"
    "    constant ChkTgtP &P [[buffer(2)]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup uint sg_hi[8];\n"
    "    threadgroup uint sg_lo[8];\n"
    "    threadgroup uint sg_sh[8];\n"
    "    uint hi_nz = 0u, lo_nz = 0u, sh_nz = 0u;\n"
    "    for (uint i = tid; i < P.t_len; i += 256u) {\n"
    "        uint v = T[i];\n"
    "        if (v != 0u) {\n"
    "            if (i > P.tgt) hi_nz = 1u;\n"
    "            if (i < P.tgt) lo_nz = 1u;\n"
    "            if (i < P.sh1) sh_nz = 1u;\n"
    "        }\n"
    "    }\n"
    "    hi_nz = simd_any(hi_nz != 0u) ? 1u : 0u;\n"
    "    lo_nz = simd_any(lo_nz != 0u) ? 1u : 0u;\n"
    "    sh_nz = simd_any(sh_nz != 0u) ? 1u : 0u;\n"
    "    if (sgl == 0u) { sg_hi[sgid] = hi_nz; sg_lo[sgid] = lo_nz; sg_sh[sgid] = sh_nz; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint ah = 0u, al = 0u, ash = 0u;\n"
    "        for (uint u = 0u; u < 8u; u++) { ah |= sg_hi[u]; al |= sg_lo[u]; ash |= sg_sh[u]; }\n"
    "        uint tv = (P.tgt < P.t_len) ? T[P.tgt] : 0u;\n"
    "        uint gt = (ah != 0u || tv > 1u || (tv == 1u && al != 0u)) ? 1u : 0u;\n"
    "        ctl[2] = gt;\n"
    "        ctl[3] = ash;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct ChkLoP { uint d_len; uint sh2; uint extra_bit1; uint pad; };\n"
    "kernel void bg_check_any_lo_k(\n"
    "    device const uint *D [[buffer(0)]],\n"
    "    device uint *ctl [[buffer(1)]],\n"
    "    constant ChkLoP &P [[buffer(2)]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup uint sg_nz[8];\n"
    "    uint nz = 0u;\n"
    "    uint lim = min(P.sh2, P.d_len);\n"
    "    for (uint i = tid; i < lim; i += 256u) if (D[i] != 0u) nz = 1u;\n"
    "    if (tid == 0u && P.extra_bit1 != 0u && P.sh2 < P.d_len && ((D[P.sh2] & 1u) != 0u)) nz = 1u;\n"
    "    nz = simd_any(nz != 0u) ? 1u : 0u;\n"
    "    if (sgl == 0u) sg_nz[sgid] = nz;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint a = 0u;\n"
    "        for (uint u = 0u; u < 8u; u++) a |= sg_nz[u];\n"
    "        ctl[3] = a;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Compare a[a_off..a_off+n_a-1] vs b (b_mode=0: b[b_off..b_off+n_b-1]; b_mode=1: 2*b + 1)\n"
    "// Writes ctl[4]: 0 (<), 1 (==), 2 (>)\n"
    "struct CmpP { uint n_a; uint n_b; uint a_off; uint b_off; uint b_mode; uint pad; };\n"
    "inline uint get_b_limb(device const uint *b, uint i, constant CmpP &P) {\n"
    "    if (P.b_mode == 0u) return (i < P.n_b) ? b[P.b_off + i] : 0u;\n"
    "    uint cur = (i < P.n_b) ? b[P.b_off + i] : 0u;\n"
    "    uint prev = (i > 0u && (i - 1u) < P.n_b) ? b[P.b_off + i - 1u] : 0u;\n"
    "    return (cur << 1) | ((i == 0u) ? 1u : (prev >> 31));\n"
    "}\n"
    "kernel void bg_cmp_limbs_k(\n"
    "    device const uint *a [[buffer(0)]],\n"
    "    device const uint *b [[buffer(1)]],\n"
    "    device uint *ctl [[buffer(2)]],\n"
    "    constant CmpP &P [[buffer(3)]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup uint sg_mx[8];\n"
    "    uint n = max(P.n_a, P.n_b + P.b_mode);\n"
    "    uint mx = 0u;\n"
    "    for (uint i = tid; i < n; i += 256u) {\n"
    "        uint av = (i < P.n_a) ? a[P.a_off + i] : 0u;\n"
    "        uint bv = get_b_limb(b, i, P);\n"
    "        if (av != bv) mx = max(mx, i + 1u);\n"
    "    }\n"
    "    mx = simd_max(mx);\n"
    "    if (sgl == 0u) sg_mx[sgid] = mx;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint hi = 0u;\n"
    "        for (uint u = 0u; u < 8u; u++) hi = max(hi, sg_mx[u]);\n"
    "        if (hi == 0u) {\n"
    "            ctl[4] = 1u;\n"
    "        } else {\n"
    "            uint idx = hi - 1u;\n"
    "            uint av = (idx < P.n_a) ? a[P.a_off + idx] : 0u;\n"
    "            uint bv = get_b_limb(b, idx, P);\n"
    "            ctl[4] = (av > bv) ? 2u : 0u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Universal 3-pass parallel multi-limb add/sub/2s-comp/cond-adjust (1024 limbs/TG)\n"
    "// op: 0=add (a+b), 1=sub (a-b), 2=neg_tgt (beta^tgt - a), 3=sub_tgt (a - beta^tgt),\n"
    "//     4=add_from_ctl3 (a + ctl[3]), 5=add_or_sub_ctl2 (a + b if ctl[2]==0 else a - b),\n"
    "//     6=add_1 (a + 1), 7=sub_1 (a - 1), 8=sub_2b1 (a - (2*b+1))\n"
    "// gate_mode: 0=always, 1=run if ctl[gate_slot]==gate_val, 2=run if ctl[gate_slot]>=gate_val\n"
    "struct AddSubP {\n"
    "    uint n_dst; uint n_a; uint n_b; uint n_blocks;\n"
    "    uint dst_off; uint a_off; uint b_off; uint a_shl_w;\n"
    "    uint op; uint tgt; uint gate_mode; uint gate_slot;\n"
    "    uint gate_val; uint skip_ctl0; uint pad0; uint pad1;\n"
    "};\n"
    "inline bool addsub_active(device const uint *ctl, constant AddSubP &P) {\n"
    "    if (P.skip_ctl0 != 0u && ctl[0] != 0u) return false;\n"
    "    if (P.gate_mode == 1u) return ctl[P.gate_slot] == P.gate_val;\n"
    "    if (P.gate_mode == 2u) return ctl[P.gate_slot] >= P.gate_val;\n"
    "    return true;\n"
    "}\n"
    "inline uint addsub_is_sub(device const uint *ctl, constant AddSubP &P) {\n"
    "    if (P.op == 1u || P.op == 2u || P.op == 3u || P.op == 7u || P.op == 8u) return 1u;\n"
    "    if (P.op == 5u) return ctl[2] != 0u ? 1u : 0u;\n"
    "    return 0u;\n"
    "}\n"
    "inline uint load_a_w(device const uint *a, uint i, constant AddSubP &P) {\n"
    "    if (i < P.a_shl_w) return 0u;\n"
    "    uint si = i - P.a_shl_w;\n"
    "    return (si < P.n_a) ? a[P.a_off + si] : 0u;\n"
    "}\n"
    "inline uint load_b_w(device const uint *b, uint i, device const uint *ctl, constant AddSubP &P) {\n"
    "    if (P.op == 4u) return (i == 0u) ? (ctl[3] != 0u ? 1u : 0u) : 0u;\n"
    "    if (P.op == 6u || P.op == 7u) return (i == 0u) ? 1u : 0u;\n"
    "    if (P.op == 3u) return (i == P.tgt) ? 1u : 0u;\n"
    "    if (P.op == 8u) {\n"
    "        uint cur = (i < P.n_b) ? b[P.b_off + i] : 0u;\n"
    "        uint prev = (i > 0u && (i - 1u) < P.n_b) ? b[P.b_off + i - 1u] : 0u;\n"
    "        return (cur << 1) | ((i == 0u) ? 1u : (prev >> 31));\n"
    "    }\n"
    "    return (i < P.n_b) ? b[P.b_off + i] : 0u;\n"
    "}\n"
    "kernel void bg_addsub_pass1(\n"
    "    device const uint *a [[buffer(0)]],\n"
    "    device const uint *b [[buffer(1)]],\n"
    "    device uint *dst [[buffer(2)]],\n"
    "    device uint2 *blk_gp [[buffer(3)]],\n"
    "    device const uint *ctl [[buffer(4)]],\n"
    "    constant AddSubP &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (tgid >= P.n_blocks) return;\n"
    "    if (!addsub_active(ctl, P)) {\n"
    "        if (tid == 0u) blk_gp[tgid] = uint2(0u, 0u);\n"
    "        return;\n"
    "    }\n"
    "    threadgroup uint sg_g[8];\n"
    "    threadgroup uint sg_p[8];\n"
    "    const uint is_sub = addsub_is_sub(ctl, P);\n"
    "    const uint base = tgid * 1024u + tid * 4u;\n"
    "    uint d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;\n"
    "    uint c = 0u;\n"
    "    for (uint j = 0u; j < 4u; j++) {\n"
    "        uint k = base + j;\n"
    "        uint av = load_a_w(a, k, P);\n"
    "        uint bv = load_b_w(b, k, ctl, P);\n"
    "        if (P.op == 2u) {\n"
    "            // beta^tgt - a\n"
    "            uint tv = (k == P.tgt) ? 1u : 0u;\n"
    "            ulong sub = (ulong)av + (ulong)c;\n"
    "            uint dj = (uint)((ulong)tv - sub);\n"
    "            c = ((ulong)tv < sub) ? 1u : 0u;\n"
    "            if (j == 0u) d0 = dj; else if (j == 1u) d1 = dj; else if (j == 2u) d2 = dj; else d3 = dj;\n"
    "        } else if (is_sub == 0u) {\n"
    "            ulong s = (ulong)av + (ulong)bv + (ulong)c;\n"
    "            uint dj = (uint)s;\n"
    "            c = (uint)(s >> 32);\n"
    "            if (j == 0u) d0 = dj; else if (j == 1u) d1 = dj; else if (j == 2u) d2 = dj; else d3 = dj;\n"
    "        } else {\n"
    "            ulong sub = (ulong)bv + (ulong)c;\n"
    "            uint dj = (uint)((ulong)av - sub);\n"
    "            c = ((ulong)av < sub) ? 1u : 0u;\n"
    "            if (j == 0u) d0 = dj; else if (j == 1u) d1 = dj; else if (j == 2u) d2 = dj; else d3 = dj;\n"
    "        }\n"
    "    }\n"
    "    uint p_all = (is_sub == 0u) ? (((d0 & d1 & d2 & d3) == 0xFFFFFFFFu) ? 1u : 0u)\n"
    "                                : (((d0 | d1 | d2 | d3) == 0u) ? 1u : 0u);\n"
    "    uint gm = bg_ballot(c != 0u);\n"
    "    uint pm = bg_ballot(p_all != 0u);\n"
    "    ulong cbits = (((ulong)gm << 1) + (ulong)pm) ^ (ulong)pm;\n"
    "    uint my_c = (uint)((cbits >> sgl) & 1ull);\n"
    "    if (sgl == 0u) {\n"
    "        sg_g[sgid] = (uint)((cbits >> 32) & 1ull);\n"
    "        sg_p[sgid] = (pm == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint sg_cin = 0u;\n"
    "    for (uint u = 0u; u < sgid; u++) sg_cin = sg_g[u] | (sg_p[u] & sg_cin);\n"
    "    uint pre_m = (sgl == 0u) ? 0u : ((1u << sgl) - 1u);\n"
    "    uint tot_c = my_c | (sg_cin & (((pm & pre_m) == pre_m) ? 1u : 0u));\n"
    "    if (tot_c != 0u) {\n"
    "        if (is_sub == 0u) {\n"
    "            ulong t0 = (ulong)d0 + 1ull; d0 = (uint)t0;\n"
    "            ulong t1 = (ulong)d1 + (t0 >> 32); d1 = (uint)t1;\n"
    "            ulong t2 = (ulong)d2 + (t1 >> 32); d2 = (uint)t2;\n"
    "            d3 += (uint)(t2 >> 32);\n"
    "        } else {\n"
    "            uint b0 = (d0 == 0u) ? 1u : 0u; d0 -= 1u;\n"
    "            uint b1 = (b0 != 0u && d1 == 0u) ? 1u : 0u; d1 -= b0;\n"
    "            uint b2 = (b1 != 0u && d2 == 0u) ? 1u : 0u; d2 -= b1;\n"
    "            d3 -= b2;\n"
    "        }\n"
    "    }\n"
    "    if (base + 0u < P.n_dst) dst[P.dst_off + base + 0u] = d0;\n"
    "    if (base + 1u < P.n_dst) dst[P.dst_off + base + 1u] = d1;\n"
    "    if (base + 2u < P.n_dst) dst[P.dst_off + base + 2u] = d2;\n"
    "    if (base + 3u < P.n_dst) dst[P.dst_off + base + 3u] = d3;\n"
    "    if (tid == 0u) {\n"
    "        uint bg = 0u, bp = 1u;\n"
    "        for (uint u = 0u; u < 8u; u++) {\n"
    "            bg = sg_g[u] | (sg_p[u] & bg);\n"
    "            bp &= sg_p[u];\n"
    "        }\n"
    "        blk_gp[tgid] = uint2(bg, bp);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bg_addsub_pass2(\n"
    "    device const uint2 *blk_gp [[buffer(0)]],\n"
    "    device uint *blk_cin [[buffer(1)]],\n"
    "    constant AddSubP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint c = 0u;\n"
    "    for (uint b = 0u; b < P.n_blocks; b++) {\n"
    "        blk_cin[b] = c;\n"
    "        uint2 gp = blk_gp[b];\n"
    "        c = gp.x | (gp.y & c);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bg_addsub_pass3(\n"
    "    device uint *dst [[buffer(0)]],\n"
    "    device const uint *blk_cin [[buffer(1)]],\n"
    "    device const uint *ctl [[buffer(2)]],\n"
    "    constant AddSubP &P [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (tgid >= P.n_blocks || !addsub_active(ctl, P)) return;\n"
    "    if (blk_cin[tgid] == 0u) return;\n"
    "    threadgroup uint sg_p[8];\n"
    "    const uint is_sub = addsub_is_sub(ctl, P);\n"
    "    const uint base = tgid * 1024u + tid * 4u;\n"
    "    uint d0 = (base + 0u < P.n_dst) ? dst[P.dst_off + base + 0u] : 0u;\n"
    "    uint d1 = (base + 1u < P.n_dst) ? dst[P.dst_off + base + 1u] : 0u;\n"
    "    uint d2 = (base + 2u < P.n_dst) ? dst[P.dst_off + base + 2u] : 0u;\n"
    "    uint d3 = (base + 3u < P.n_dst) ? dst[P.dst_off + base + 3u] : 0u;\n"
    "    uint p_all = (is_sub == 0u) ? (((d0 & d1 & d2 & d3) == 0xFFFFFFFFu) ? 1u : 0u)\n"
    "                                : (((d0 | d1 | d2 | d3) == 0u) ? 1u : 0u);\n"
    "    uint pm = bg_ballot(p_all != 0u);\n"
    "    if (sgl == 0u) sg_p[sgid] = (pm == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint pre_sg = 1u;\n"
    "    for (uint u = 0u; u < sgid; u++) pre_sg &= sg_p[u];\n"
    "    uint pre_m = (sgl == 0u) ? 0u : ((1u << sgl) - 1u);\n"
    "    uint c_in = (pre_sg != 0u && ((pm & pre_m) == pre_m)) ? 1u : 0u;\n"
    "    if (c_in != 0u) {\n"
    "        if (is_sub == 0u) {\n"
    "            ulong t0 = (ulong)d0 + 1ull; d0 = (uint)t0;\n"
    "            ulong t1 = (ulong)d1 + (t0 >> 32); d1 = (uint)t1;\n"
    "            ulong t2 = (ulong)d2 + (t1 >> 32); d2 = (uint)t2;\n"
    "            d3 += (uint)(t2 >> 32);\n"
    "        } else {\n"
    "            uint b0 = (d0 == 0u) ? 1u : 0u; d0 -= 1u;\n"
    "            uint b1 = (b0 != 0u && d1 == 0u) ? 1u : 0u; d1 -= b0;\n"
    "            uint b2 = (b1 != 0u && d2 == 0u) ? 1u : 0u; d2 -= b1;\n"
    "            d3 -= b2;\n"
    "        }\n"
    "        if (base + 0u < P.n_dst) dst[P.dst_off + base + 0u] = d0;\n"
    "        if (base + 1u < P.n_dst) dst[P.dst_off + base + 1u] = d1;\n"
    "        if (base + 2u < P.n_dst) dst[P.dst_off + base + 2u] = d2;\n"
    "        if (base + 3u < P.n_dst) dst[P.dst_off + base + 3u] = d3;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct CopyP { uint n; uint src_off; uint dst_off; uint src_len; };\n"
    "kernel void bg_copy_pad_k(\n"
    "    device const uint *src [[buffer(0)]],\n"
    "    device uint *dst [[buffer(1)]],\n"
    "    constant CopyP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.n) return;\n"
    "    dst[P.dst_off + gid] = (gid < P.src_len) ? src[P.src_off + gid] : 0u;\n"
    "}\n"
    "\n"
    "struct WindowP { uint m; uint a_off; uint a_len; uint c_idx; uint is_top; uint pad; };\n"
    "kernel void bg_div_build_window_k(\n"
    "    device const uint *A [[buffer(0)]],\n"
    "    device const uint *rem [[buffer(1)]],\n"
    "    device uint *W [[buffer(2)]],\n"
    "    constant WindowP &P [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= 2u * P.m) return;\n"
    "    uint v = 0u;\n"
    "    if (P.is_top != 0u) {\n"
    "        uint ai = P.c_idx * P.m + gid;\n"
    "        if (ai < P.a_len) v = A[P.a_off + ai];\n"
    "    } else {\n"
    "        if (gid < P.m) {\n"
    "            uint ai = P.c_idx * P.m + gid;\n"
    "            if (ai < P.a_len) v = A[P.a_off + ai];\n"
    "        } else {\n"
    "            v = rem[gid - P.m];\n"
    "        }\n"
    "    }\n"
    "    W[gid] = v;\n"
    "}\n"
    "\n"
    "// Exact small-size single-thread Knuth D (n_a <= 128, n_b <= 64) & ISqrt (n_a <= 64)\n"
    "struct DivSmallP { uint n_a; uint n_b; uint a_off; uint b_off; uint q_off; uint r_off; };\n"
    "kernel void bg_divrem_knuth_small(\n"
    "    device const uint *a [[buffer(0)]],\n"
    "    device const uint *b [[buffer(1)]],\n"
    "    device uint *q_out [[buffer(2)]],\n"
    "    device uint *r_out [[buffer(3)]],\n"
    "    device uint *ctl [[buffer(4)]],\n"
    "    constant DivSmallP &P [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint eb = P.n_b;\n"
    "    while (eb > 0u && b[P.b_off + eb - 1u] == 0u) eb--;\n"
    "    if (eb == 0u) { ctl[0] = 2u; return; }\n"
    "    ctl[0] = 0u;\n"
    "    for (uint i = 0u; i < P.n_a; i++) q_out[P.q_off + i] = 0u;\n"
    "    for (uint i = 0u; i < P.n_b; i++) r_out[P.r_off + i] = 0u;\n"
    "    uint ea = P.n_a;\n"
    "    while (ea > 0u && a[P.a_off + ea - 1u] == 0u) ea--;\n"
    "    if (ea == 0u) return;\n"
    "    bool a_lt_b = (ea < eb);\n"
    "    if (ea == eb) {\n"
    "        for (uint i = ea; i > 0u; i--) {\n"
    "            uint av = a[P.a_off + i - 1u], bv = b[P.b_off + i - 1u];\n"
    "            if (av != bv) { a_lt_b = (av < bv); break; }\n"
    "        }\n"
    "    }\n"
    "    if (a_lt_b) {\n"
    "        for (uint i = 0u; i < ea; i++) r_out[P.r_off + i] = a[P.a_off + i];\n"
    "        return;\n"
    "    }\n"
    "    if (eb == 1u) {\n"
    "        ulong dv = (ulong)b[P.b_off];\n"
    "        ulong rem = 0ull;\n"
    "        for (uint i = ea; i > 0u; i--) {\n"
    "            ulong cur = (rem << 32) | (ulong)a[P.a_off + i - 1u];\n"
    "            q_out[P.q_off + i - 1u] = (uint)(cur / dv);\n"
    "            rem = cur % dv;\n"
    "        }\n"
    "        r_out[P.r_off] = (uint)rem;\n"
    "        return;\n"
    "    }\n"
    "    uint un[130];\n"
    "    uint vn[66];\n"
    "    uint sh = clz(b[P.b_off + eb - 1u]);\n"
    "    uint carry = 0u;\n"
    "    for (uint i = 0u; i < ea; i++) {\n"
    "        uint v = a[P.a_off + i];\n"
    "        un[i] = (sh == 0u) ? v : ((v << sh) | carry);\n"
    "        carry = (sh == 0u) ? 0u : (v >> (32u - sh));\n"
    "    }\n"
    "    un[ea] = carry;\n"
    "    carry = 0u;\n"
    "    for (uint i = 0u; i < eb; i++) {\n"
    "        uint v = b[P.b_off + i];\n"
    "        vn[i] = (sh == 0u) ? v : ((v << sh) | carry);\n"
    "        carry = (sh == 0u) ? 0u : (v >> (32u - sh));\n"
    "    }\n"
    "    ulong v_hi = (ulong)vn[eb - 1u];\n"
    "    ulong v_lo = (ulong)vn[eb - 2u];\n"
    "    for (int j = (int)(ea - eb); j >= 0; j--) {\n"
    "        uint ju = (uint)j;\n"
    "        ulong u2 = (ulong)un[ju + eb];\n"
    "        ulong u1 = (ulong)un[ju + eb - 1u];\n"
    "        ulong u0 = (ulong)un[ju + eb - 2u];\n"
    "        ulong qhat, rhat;\n"
    "        if (u2 >= v_hi) { qhat = 0xFFFFFFFFull; rhat = u1 + v_hi; }\n"
    "        else { ulong num = (u2 << 32) | u1; qhat = num / v_hi; rhat = num % v_hi; }\n"
    "        while (rhat < 0x100000000ull) {\n"
    "            ulong p_lo = qhat * v_lo;\n"
    "            ulong p_hi = mulhi(qhat, v_lo);\n"
    "            ulong rh_hi = rhat >> 32;\n"
    "            ulong rh_lo = (rhat << 32) | u0;\n"
    "            if (p_hi > rh_hi || (p_hi == rh_hi && p_lo > rh_lo)) { qhat--; rhat += v_hi; }\n"
    "            else break;\n"
    "        }\n"
    "        long br = 0;\n"
    "        ulong cr = 0ull;\n"
    "        for (uint i = 0u; i < eb; i++) {\n"
    "            ulong prod = qhat * (ulong)vn[i] + cr;\n"
    "            cr = prod >> 32;\n"
    "            long diff = (long)un[ju + i] - (long)(uint)prod - br;\n"
    "            un[ju + i] = (uint)diff;\n"
    "            br = (diff < 0) ? 1 : 0;\n"
    "        }\n"
    "        long td = (long)un[ju + eb] - (long)cr - br;\n"
    "        un[ju + eb] = (uint)td;\n"
    "        if (td < 0) {\n"
    "            qhat--;\n"
    "            ulong c = 0ull;\n"
    "            for (uint i = 0u; i < eb; i++) {\n"
    "                c += (ulong)un[ju + i] + (ulong)vn[i];\n"
    "                un[ju + i] = (uint)c; c >>= 32;\n"
    "            }\n"
    "            un[ju + eb] += (uint)c;\n"
    "        }\n"
    "        q_out[P.q_off + ju] = (uint)qhat;\n"
    "    }\n"
    "    for (uint i = 0u; i < eb; i++) {\n"
    "        uint lo = un[i] >> sh;\n"
    "        uint hi = (sh > 0u && i + 1u < eb) ? (un[i + 1u] << (32u - sh)) : 0u;\n"
    "        r_out[P.r_off + i] = lo | hi;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct IsqrtSmallP { uint n_a; uint n_s; uint a_off; uint s_off; uint r_off; uint has_r; };\n"
    "kernel void bg_isqrt_small_k(\n"
    "    device const uint *a [[buffer(0)]],\n"
    "    device uint *s_out [[buffer(1)]],\n"
    "    device uint *r_out [[buffer(2)]],\n"
    "    constant IsqrtSmallP &P [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint s[34];\n"
    "    uint rem[35];\n"
    "    uint cand[35];\n"
    "    for (uint i = 0u; i < P.n_s; i++) s[i] = 0u;\n"
    "    for (uint i = 0u; i <= P.n_s; i++) rem[i] = 0u;\n"
    "    uint ea = P.n_a;\n"
    "    while (ea > 0u && a[P.a_off + ea - 1u] == 0u) ea--;\n"
    "    if (ea > 0u) {\n"
    "        uint bits = (ea - 1u) * 32u + (32u - clz(a[P.a_off + ea - 1u]));\n"
    "        uint s_bits = (bits + 1u) >> 1;\n"
    "        for (int b = (int)s_bits - 1; b >= 0; b--) {\n"
    "            uint bp = (uint)b * 2u;\n"
    "            uint w = bp >> 5;\n"
    "            uint sh = bp & 31u;\n"
    "            uint tb = (w < ea) ? ((a[P.a_off + w] >> sh) & 3u) : 0u;\n"
    "            uint c = tb;\n"
    "            for (uint i = 0u; i <= P.n_s; i++) { uint v = rem[i]; rem[i] = (v << 2) | c; c = v >> 30; }\n"
    "            c = 1u;\n"
    "            for (uint i = 0u; i < P.n_s; i++) { uint v = s[i]; cand[i] = (v << 2) | c; c = v >> 30; }\n"
    "            cand[P.n_s] = c;\n"
    "            uint sc = 0u;\n"
    "            for (uint i = 0u; i < P.n_s; i++) { uint v = s[i]; s[i] = (v << 1) | sc; sc = v >> 31; }\n"
    "            bool ge = true;\n"
    "            for (int i = (int)P.n_s; i >= 0; i--) {\n"
    "                if (rem[i] != cand[i]) { ge = (rem[i] > cand[i]); break; }\n"
    "            }\n"
    "            if (ge) {\n"
    "                ulong br = 0ull;\n"
    "                for (uint i = 0u; i <= P.n_s; i++) {\n"
    "                    ulong sub = (ulong)cand[i] + br;\n"
    "                    ulong rv = (ulong)rem[i];\n"
    "                    rem[i] = (uint)(rv - sub);\n"
    "                    br = (rv < sub) ? 1ull : 0ull;\n"
    "                }\n"
    "                s[0] |= 1u;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint i = 0u; i < P.n_s; i++) s_out[P.s_off + i] = s[i];\n"
    "    if (P.has_r != 0u) for (uint i = 0u; i <= P.n_s; i++) r_out[P.r_off + i] = rem[i];\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Shader Source — Part 2A: Carry-Save Simdgroup Montgomery ModExp
// ---------------------------------------------------------------------------

static const char kBigIntMslPart2A[] =
    "\n"
    "// 5. Batched 512/1024/2048/4096-Bit Carry-Save Simdgroup CIOS ModExp\n"
    "inline uint mont_inv32(uint m0) {\n"
    "    uint inv = 1u;\n"
    "    inv *= 2u - m0 * inv;\n"
    "    inv *= 2u - m0 * inv;\n"
    "    inv *= 2u - m0 * inv;\n"
    "    inv *= 2u - m0 * inv;\n"
    "    inv *= 2u - m0 * inv;\n"
    "    return 0u - inv;\n"
    "}\n"
    "\n"
    "// 16-thread sub-simdgroup (K = 16 limbs = 512-bit, 2 items/simdgroup)\n"
    "inline uint sg16_add_mod(uint a, uint b, uint m, uint base_l, uint ll) {\n"
    "    ulong s = (ulong)a + (ulong)b;\n"
    "    uint d = (uint)s;\n"
    "    uint g = (uint)(s >> 32);\n"
    "    uint p = (d == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    uint gm = (bg_ballot(g != 0u) >> base_l) & 0xFFFFu;\n"
    "    uint pm = (bg_ballot(p != 0u) >> base_l) & 0xFFFFu;\n"
    "    uint cb = ((gm << 1) + pm) ^ pm;\n"
    "    d += (cb >> ll) & 1u;\n"
    "    uint fc = (cb >> 16) & 1u;\n"
    "    uint gtm = (bg_ballot(d > m) >> base_l) & 0xFFFFu;\n"
    "    uint ltm = (bg_ballot(d < m) >> base_l) & 0xFFFFu;\n"
    "    bool ge = (fc != 0u) || (gtm >= ltm);\n"
    "    uint bg = (bg_ballot(d < m) >> base_l) & 0xFFFFu;\n"
    "    uint bp = (bg_ballot(d == m) >> base_l) & 0xFFFFu;\n"
    "    uint bb = ((bg << 1) + bp) ^ bp;\n"
    "    uint sub_d = d - m - ((bb >> ll) & 1u);\n"
    "    return ge ? sub_d : d;\n"
    "}\n"
    "\n"
    "inline uint sg16_cios_mul(uint a, uint b, uint m, uint m_inv, uint base_l, uint ll) {\n"
    "    uint t_lo = 0u, t_hi = 0u;\n"
    "    for (uint i = 0u; i < 16u; i++) {\n"
    "        uint bi = simd_shuffle(b, base_l + i);\n"
    "        ulong p1 = (ulong)a * (ulong)bi + (ulong)t_lo;\n"
    "        uint u_lo = (uint)p1;\n"
    "        uint c1 = (uint)(p1 >> 32);\n"
    "        uint q = simd_shuffle(u_lo * m_inv, base_l);\n"
    "        ulong p2 = (ulong)q * (ulong)m + (ulong)u_lo;\n"
    "        uint v_lo = (uint)p2;\n"
    "        uint c2 = (uint)(p2 >> 32);\n"
    "        uint vn_raw = simd_shuffle_down(v_lo, 1u);\n"
    "        uint v_next = (ll < 15u) ? vn_raw : 0u;\n"
    "        ulong s = (ulong)v_next + (ulong)t_hi + (ulong)c1 + (ulong)c2;\n"
    "        t_lo = (uint)s;\n"
    "        t_hi = (uint)(s >> 32);\n"
    "    }\n"
    "    uint th_up = simd_shuffle_up(t_hi, 1u);\n"
    "    uint c_in = (ll > 0u) ? th_up : 0u;\n"
    "    uint top_c = simd_shuffle(t_hi, base_l + 15u);\n"
    "    ulong s = (ulong)t_lo + (ulong)c_in;\n"
    "    uint d = (uint)s;\n"
    "    uint g = (uint)(s >> 32);\n"
    "    uint p = (d == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    uint gm = (bg_ballot(g != 0u) >> base_l) & 0xFFFFu;\n"
    "    uint pm = (bg_ballot(p != 0u) >> base_l) & 0xFFFFu;\n"
    "    uint cb = ((gm << 1) + pm) ^ pm;\n"
    "    d += (cb >> ll) & 1u;\n"
    "    uint fc = top_c + ((cb >> 16) & 1u);\n"
    "    uint gtm = (bg_ballot(d > m) >> base_l) & 0xFFFFu;\n"
    "    uint ltm = (bg_ballot(d < m) >> base_l) & 0xFFFFu;\n"
    "    bool ge = (fc != 0u) || (gtm >= ltm);\n"
    "    uint bg = (bg_ballot(d < m) >> base_l) & 0xFFFFu;\n"
    "    uint bp = (bg_ballot(d == m) >> base_l) & 0xFFFFu;\n"
    "    uint bb = ((bg << 1) + bp) ^ bp;\n"
    "    uint sub_d = d - m - ((bb >> ll) & 1u);\n"
    "    return ge ? sub_d : d;\n"
    "}\n"
    "\n"
    "struct ModExpP {\n"
    "    uint batch; uint n_limbs; uint a_off; uint e_off; uint m_off; uint o_off;\n"
    "};\n"
    "kernel void bg_modexp_512_k(\n"
    "    device const uint *a_buf [[buffer(0)]],\n"
    "    device const uint *e_buf [[buffer(1)]],\n"
    "    device const uint *m_buf [[buffer(2)]],\n"
    "    device uint *o_buf [[buffer(3)]],\n"
    "    device atomic_uint *err_buf [[buffer(4)]],\n"
    "    constant ModExpP &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    // TG = 128 -> 8 items per TG, 16 threads per item (2 items per simdgroup)\n"
    "    threadgroup uint tab[8 * 16 * 16]; // 8 KiB\n"
    "    const uint local_item = tid >> 4;\n"
    "    const uint item = tgid * 8u + local_item;\n"
    "    const uint base_l = sgl & 16u;\n"
    "    const uint ll = sgl & 15u;\n"
    "    const bool in_bounds = (item < P.batch);\n"
    "    uint a_w = in_bounds ? a_buf[P.a_off + item * 16u + ll] : 0u;\n"
    "    uint e_w = in_bounds ? e_buf[P.e_off + item * 16u + ll] : 0u;\n"
    "    uint m_w = in_bounds ? m_buf[P.m_off + item * 16u + ll] : ((ll == 0u) ? 3u : 0u);\n"
    "    uint m0 = simd_shuffle(m_w, base_l);\n"
    "    const bool bad_m = in_bounds && ((m0 & 1u) == 0u);\n"
    "    if (bad_m && ll == 0u) atomic_fetch_or_explicit(err_buf, 2u, memory_order_relaxed);\n"
    "    if (bad_m) { m_w = (ll == 0u) ? 3u : 0u; a_w = 0u; e_w = 0u; m0 = 3u; }\n"
    "    uint nz_m = (bg_ballot(m_w != 0u) >> base_l) & 0xFFFFu;\n"
    "    const bool is_m1 = (nz_m == 1u && m0 == 1u);\n"
    "    if (is_m1) { m_w = (ll == 0u) ? 3u : 0u; m0 = 3u; }\n"
    "    const uint m_inv = mont_inv32(m0);\n"
    "    // Compute R mod m = 2^512 mod m uniformly across both sub-groups\n"
    "    uint top_l = 31u - clz(nz_m);\n"
    "    uint m_hi = simd_shuffle(m_w, base_l + top_l);\n"
    "    uint m_bits = top_l * 32u + (32u - clz(m_hi));\n"
    "    // r_mod = (2^m_bits - m) mod 2^512\n"
    "    uint bg0 = (bg_ballot(m_w != 0u) >> base_l) & 0xFFFFu;\n"
    "    uint bp0 = (bg_ballot(m_w == 0u) >> base_l) & 0xFFFFu;\n"
    "    uint bb0 = ((bg0 << 1) + bp0) ^ bp0;\n"
    "    uint r_mod = 0u - m_w - ((bb0 >> ll) & 1u);\n"
    "    if (ll > top_l) r_mod = 0u;\n"
    "    uint tb = m_bits & 31u;\n"
    "    if (ll == top_l && tb != 0u) r_mod &= ((1u << tb) - 1u);\n"
    "    uint my_steps = 512u - m_bits;\n"
    "    uint max_steps = simd_max(my_steps);\n"
    "    for (uint s = 0u; s < max_steps; s++) {\n"
    "        uint dbl = sg16_add_mod(r_mod, r_mod, m_w, base_l, ll);\n"
    "        if (s < my_steps) r_mod = dbl;\n"
    "    }\n"
    "    // R^2 mod m = 32 doublings + 4 Mont-squarings\n"
    "    uint r2 = r_mod;\n"
    "    for (uint s = 0u; s < 32u; s++) r2 = sg16_add_mod(r2, r2, m_w, base_l, ll);\n"
    "    for (uint s = 0u; s < 4u; s++) r2 = sg16_cios_mul(r2, r2, m_w, m_inv, base_l, ll);\n"
    "    uint a_mont = sg16_cios_mul(a_w, r2, m_w, m_inv, base_l, ll);\n"
    "    // Fixed 4-bit window table tab[0..15]\n"
    "    const uint tbase = local_item * 256u;\n"
    "    tab[tbase + ll] = r_mod;\n"
    "    uint cur = a_mont;\n"
    "    for (uint t = 1u; t < 16u; t++) {\n"
    "        tab[tbase + t * 16u + ll] = cur;\n"
    "        if (t < 15u) cur = sg16_cios_mul(cur, a_mont, m_w, m_inv, base_l, ll);\n"
    "    }\n"
    "    uint acc = r_mod;\n"
    "    for (int wi = 15; wi >= 0; wi--) {\n"
    "        uint ew = simd_shuffle(e_w, base_l + (uint)wi);\n"
    "        for (int nib = 7; nib >= 0; nib--) {\n"
    "            acc = sg16_cios_mul(acc, acc, m_w, m_inv, base_l, ll);\n"
    "            acc = sg16_cios_mul(acc, acc, m_w, m_inv, base_l, ll);\n"
    "            acc = sg16_cios_mul(acc, acc, m_w, m_inv, base_l, ll);\n"
    "            acc = sg16_cios_mul(acc, acc, m_w, m_inv, base_l, ll);\n"
    "            uint idx = (ew >> ((uint)nib * 4u)) & 15u;\n"
    "            uint tv = tab[tbase + idx * 16u + ll];\n"
    "            acc = sg16_cios_mul(acc, tv, m_w, m_inv, base_l, ll);\n"
    "        }\n"
    "    }\n"
    "    uint one_w = (ll == 0u) ? 1u : 0u;\n"
    "    acc = sg16_cios_mul(acc, one_w, m_w, m_inv, base_l, ll);\n"
    "    if (in_bounds && !bad_m) {\n"
    "        o_buf[P.o_off + item * 16u + ll] = is_m1 ? 0u : acc;\n"
    "    }\n"
    "}\n"
    "\n"
    "// 32-thread simdgroup helpers for K = 32 (1024-bit, 1 limb/thread)\n"
    "inline uint sg32_add_mod(uint a, uint b, uint m, uint sgl) {\n"
    "    ulong s = (ulong)a + (ulong)b;\n"
    "    uint d = (uint)s;\n"
    "    uint g = (uint)(s >> 32);\n"
    "    uint p = (d == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    uint gm = bg_ballot(g != 0u);\n"
    "    uint pm = bg_ballot(p != 0u);\n"
    "    ulong cb = (((ulong)gm << 1) + (ulong)pm) ^ (ulong)pm;\n"
    "    d += (uint)((cb >> sgl) & 1ull);\n"
    "    uint fc = (uint)((cb >> 32) & 1ull);\n"
    "    uint gtm = bg_ballot(d > m);\n"
    "    uint ltm = bg_ballot(d < m);\n"
    "    bool ge = (fc != 0u) || (gtm >= ltm);\n"
    "    uint bg = bg_ballot(d < m);\n"
    "    uint bp = bg_ballot(d == m);\n"
    "    ulong bb = (((ulong)bg << 1) + (ulong)bp) ^ (ulong)bp;\n"
    "    uint sub_d = d - m - (uint)((bb >> sgl) & 1ull);\n"
    "    return ge ? sub_d : d;\n"
    "}\n"
    "\n"
    "inline uint sg32_cios_mul(uint a, uint b, uint m, uint m_inv, uint sgl) {\n"
    "    uint t_lo = 0u, t_hi = 0u;\n"
    "    for (uint i = 0u; i < 32u; i++) {\n"
    "        uint bi = simd_shuffle(b, i);\n"
    "        ulong p1 = (ulong)a * (ulong)bi + (ulong)t_lo;\n"
    "        uint u_lo = (uint)p1;\n"
    "        uint c1 = (uint)(p1 >> 32);\n"
    "        uint q = simd_shuffle(u_lo * m_inv, 0u);\n"
    "        ulong p2 = (ulong)q * (ulong)m + (ulong)u_lo;\n"
    "        uint v_lo = (uint)p2;\n"
    "        uint c2 = (uint)(p2 >> 32);\n"
    "        uint vn_raw = simd_shuffle_down(v_lo, 1u);\n"
    "        uint v_next = (sgl < 31u) ? vn_raw : 0u;\n"
    "        ulong s = (ulong)v_next + (ulong)t_hi + (ulong)c1 + (ulong)c2;\n"
    "        t_lo = (uint)s; t_hi = (uint)(s >> 32);\n"
    "    }\n"
    "    uint th_up = simd_shuffle_up(t_hi, 1u);\n"
    "    uint c_in = (sgl > 0u) ? th_up : 0u;\n"
    "    uint top_c = simd_shuffle(t_hi, 31u);\n"
    "    ulong s = (ulong)t_lo + (ulong)c_in;\n"
    "    uint d = (uint)s;\n"
    "    uint g = (uint)(s >> 32);\n"
    "    uint p = (d == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    uint gm = bg_ballot(g != 0u);\n"
    "    uint pm = bg_ballot(p != 0u);\n"
    "    ulong cb = (((ulong)gm << 1) + (ulong)pm) ^ (ulong)pm;\n"
    "    d += (uint)((cb >> sgl) & 1ull);\n"
    "    uint fc = top_c + (uint)((cb >> 32) & 1ull);\n"
    "    uint gtm = bg_ballot(d > m);\n"
    "    uint ltm = bg_ballot(d < m);\n"
    "    bool ge = (fc != 0u) || (gtm >= ltm);\n"
    "    uint bg = bg_ballot(d < m);\n"
    "    uint bp = bg_ballot(d == m);\n"
    "    ulong bb = (((ulong)bg << 1) + (ulong)bp) ^ (ulong)bp;\n"
    "    uint sub_d = d - m - (uint)((bb >> sgl) & 1ull);\n"
    "    return ge ? sub_d : d;\n"
    "}\n"
    "\n"
    "kernel void bg_modexp_1024_k(\n"
    "    device const uint *a_buf [[buffer(0)]],\n"
    "    device const uint *e_buf [[buffer(1)]],\n"
    "    device const uint *m_buf [[buffer(2)]],\n"
    "    device uint *o_buf [[buffer(3)]],\n"
    "    device atomic_uint *err_buf [[buffer(4)]],\n"
    "    constant ModExpP &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tab[4 * 8 * 32]; // 4 KiB (4 items/TG, 8 odd powers)\n"
    "    const uint item = tgid * 4u + sgid;\n"
    "    if (item >= P.batch) return;\n"
    "    uint m_w = m_buf[P.m_off + item * 32u + sgl];\n"
    "    uint m0 = simd_shuffle(m_w, 0u);\n"
    "    if ((m0 & 1u) == 0u) {\n"
    "        if (sgl == 0u) atomic_fetch_or_explicit(err_buf, 2u, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    uint nz_m = bg_ballot(m_w != 0u);\n"
    "    if (nz_m == 1u && m0 == 1u) { o_buf[P.o_off + item * 32u + sgl] = 0u; return; }\n"
    "    uint a_w = a_buf[P.a_off + item * 32u + sgl];\n"
    "    uint e_w = e_buf[P.e_off + item * 32u + sgl];\n"
    "    const uint m_inv = mont_inv32(m0);\n"
    "    uint top_l = 31u - clz(nz_m);\n"
    "    uint m_hi = simd_shuffle(m_w, top_l);\n"
    "    uint m_bits = top_l * 32u + (32u - clz(m_hi));\n"
    "    uint bg0 = bg_ballot(m_w != 0u);\n"
    "    uint bp0 = bg_ballot(m_w == 0u);\n"
    "    ulong bb0 = (((ulong)bg0 << 1) + (ulong)bp0) ^ (ulong)bp0;\n"
    "    uint r_mod = 0u - m_w - (uint)((bb0 >> sgl) & 1ull);\n"
    "    if (sgl > top_l) r_mod = 0u;\n"
    "    uint tb = m_bits & 31u;\n"
    "    if (sgl == top_l && tb != 0u) r_mod &= ((1u << tb) - 1u);\n"
    "    for (uint s = m_bits; s < 1024u; s++) r_mod = sg32_add_mod(r_mod, r_mod, m_w, sgl);\n"
    "    uint r2 = r_mod;\n"
    "    for (uint s = 0u; s < 32u; s++) r2 = sg32_add_mod(r2, r2, m_w, sgl);\n"
    "    for (uint s = 0u; s < 5u; s++) r2 = sg32_cios_mul(r2, r2, m_w, m_inv, sgl);\n"
    "    uint a_mont = sg32_cios_mul(a_w, r2, m_w, m_inv, sgl);\n"
    "    uint a2 = sg32_cios_mul(a_mont, a_mont, m_w, m_inv, sgl);\n"
    "    const uint tbase = sgid * 256u;\n"
    "    uint cur = a_mont;\n"
    "    for (uint t = 0u; t < 8u; t++) {\n"
    "        tab[tbase + t * 32u + sgl] = cur;\n"
    "        if (t < 7u) cur = sg32_cios_mul(cur, a2, m_w, m_inv, sgl);\n"
    "    }\n"
    "    // Uniform 4-bit sliding window over exponent e\n"
    "    uint nz_e = bg_ballot(e_w != 0u);\n"
    "    uint acc = r_mod;\n"
    "    if (nz_e != 0u) {\n"
    "        uint top_ew_l = 31u - clz(nz_e);\n"
    "        uint top_ew = simd_shuffle(e_w, top_ew_l);\n"
    "        int bit = (int)(top_ew_l * 32u + (31u - clz(top_ew)));\n"
    "        bool started = false;\n"
    "        while (bit >= 0) {\n"
    "            uint wv = simd_shuffle(e_w, (uint)bit >> 5);\n"
    "            if (((wv >> ((uint)bit & 31u)) & 1u) == 0u) {\n"
    "                if (started) acc = sg32_cios_mul(acc, acc, m_w, m_inv, sgl);\n"
    "                bit--;\n"
    "            } else {\n"
    "                int lo = max(0, bit - 3);\n"
    "                uint wval = 0u;\n"
    "                for (int b = bit; b >= lo; b--) {\n"
    "                    uint wb = simd_shuffle(e_w, (uint)b >> 5);\n"
    "                    wval = (wval << 1) | ((wb >> ((uint)b & 31u)) & 1u);\n"
    "                }\n"
    "                while ((wval & 1u) == 0u) { wval >>= 1; lo++; }\n"
    "                uint wlen = (uint)(bit - lo + 1);\n"
    "                uint tv = tab[tbase + (wval >> 1) * 32u + sgl];\n"
    "                if (!started) { acc = tv; started = true; }\n"
    "                else {\n"
    "                    for (uint s = 0u; s < wlen; s++) acc = sg32_cios_mul(acc, acc, m_w, m_inv, sgl);\n"
    "                    acc = sg32_cios_mul(acc, tv, m_w, m_inv, sgl);\n"
    "                }\n"
    "                bit = lo - 1;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    uint one_w = (sgl == 0u) ? 1u : 0u;\n"
    "    acc = sg32_cios_mul(acc, one_w, m_w, m_inv, sgl);\n"
    "    o_buf[P.o_off + item * 32u + sgl] = acc;\n"
    "}\n"
    "\n"
    "// 2048-bit (K = 64 limbs: 2 named limbs/thread across 32-thread simdgroup)\n"
    "inline void sg64_sub_if_ge(thread uint &d0, thread uint &d1, uint m0, uint m1, uint fc, uint sgl) {\n"
    "    bool gt = (d1 > m1) || (d1 == m1 && d0 > m0);\n"
    "    bool lt = (d1 < m1) || (d1 == m1 && d0 < m0);\n"
    "    uint gtm = bg_ballot(gt);\n"
    "    uint ltm = bg_ballot(lt);\n"
    "    bool ge = (fc != 0u) || (gtm >= ltm);\n"
    "    // Borrow generate/propagate across 2 local limbs\n"
    "    bool bg = lt;\n"
    "    bool bp = (d0 == m0 && d1 == m1);\n"
    "    uint bgm = bg_ballot(bg);\n"
    "    uint bpm = bg_ballot(bp);\n"
    "    ulong bb = (((ulong)bgm << 1) + (ulong)bpm) ^ (ulong)bpm;\n"
    "    uint bin = (uint)((bb >> sgl) & 1ull);\n"
    "    if (ge) {\n"
    "        ulong s0 = (ulong)m0 + (ulong)bin;\n"
    "        uint br0 = ((ulong)d0 < s0) ? 1u : 0u;\n"
    "        d0 = (uint)((ulong)d0 - s0);\n"
    "        d1 = d1 - m1 - br0;\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void sg64_add_mod(thread uint &a0, thread uint &a1, uint b0, uint b1, uint m0, uint m1, uint sgl) {\n"
    "    ulong s0 = (ulong)a0 + (ulong)b0; uint d0 = (uint)s0;\n"
    "    ulong s1 = (ulong)a1 + (ulong)b1 + (s0 >> 32); uint d1 = (uint)s1;\n"
    "    uint g = (uint)(s1 >> 32);\n"
    "    uint p = ((d0 & d1) == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    uint gm = bg_ballot(g != 0u);\n"
    "    uint pm = bg_ballot(p != 0u);\n"
    "    ulong cb = (((ulong)gm << 1) + (ulong)pm) ^ (ulong)pm;\n"
    "    uint cin = (uint)((cb >> sgl) & 1ull);\n"
    "    ulong t0 = (ulong)d0 + (ulong)cin; d0 = (uint)t0;\n"
    "    d1 += (uint)(t0 >> 32);\n"
    "    uint fc = (uint)((cb >> 32) & 1ull);\n"
    "    sg64_sub_if_ge(d0, d1, m0, m1, fc, sgl);\n"
    "    a0 = d0; a1 = d1;\n"
    "}\n"
    "\n"
    "inline void sg64_cios_mul(uint a0, uint a1, uint b0, uint b1, uint m0, uint m1,\n"
    "                          uint m_inv, uint sgl, thread uint &r0, thread uint &r1) {\n"
    "    uint tl0 = 0u, th0 = 0u, tl1 = 0u, th1 = 0u;\n"
    "    for (uint i = 0u; i < 64u; i++) {\n"
    "        uint bsrc = ((i & 1u) == 0u) ? b0 : b1;\n"
    "        uint bi = simd_shuffle(bsrc, i >> 1);\n"
    "        ulong p10 = (ulong)a0 * (ulong)bi + (ulong)tl0;\n"
    "        ulong p11 = (ulong)a1 * (ulong)bi + (ulong)tl1;\n"
    "        uint u0 = (uint)p10, c10 = (uint)(p10 >> 32);\n"
    "        uint u1 = (uint)p11, c11 = (uint)(p11 >> 32);\n"
    "        uint q = simd_shuffle(u0 * m_inv, 0u);\n"
    "        ulong p20 = (ulong)q * (ulong)m0 + (ulong)u0;\n"
    "        ulong p21 = (ulong)q * (ulong)m1 + (ulong)u1;\n"
    "        uint v0 = (uint)p20, c20 = (uint)(p20 >> 32);\n"
    "        uint v1 = (uint)p21, c21 = (uint)(p21 >> 32);\n"
    "        uint v0_raw = simd_shuffle_down(v0, 1u);\n"
    "        uint v0_nxt = (sgl < 31u) ? v0_raw : 0u;\n"
    "        ulong s0 = (ulong)v1 + (ulong)th0 + (ulong)c10 + (ulong)c20;\n"
    "        ulong s1 = (ulong)v0_nxt + (ulong)th1 + (ulong)c11 + (ulong)c21;\n"
    "        tl0 = (uint)s0; th0 = (uint)(s0 >> 32);\n"
    "        tl1 = (uint)s1; th1 = (uint)(s1 >> 32);\n"
    "    }\n"
    "    uint th_up = simd_shuffle_up(th1, 1u);\n"
    "    uint c_in = (sgl > 0u) ? th_up : 0u;\n"
    "    uint top_c = simd_shuffle(th1, 31u);\n"
    "    ulong s0 = (ulong)tl0 + (ulong)c_in; uint d0 = (uint)s0;\n"
    "    ulong s1 = (ulong)tl1 + (ulong)th0 + (s0 >> 32); uint d1 = (uint)s1;\n"
    "    uint g = (uint)(s1 >> 32);\n"
    "    uint p = ((d0 & d1) == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    uint gm = bg_ballot(g != 0u);\n"
    "    uint pm = bg_ballot(p != 0u);\n"
    "    ulong cb = (((ulong)gm << 1) + (ulong)pm) ^ (ulong)pm;\n"
    "    uint cin = (uint)((cb >> sgl) & 1ull);\n"
    "    ulong t0 = (ulong)d0 + (ulong)cin; d0 = (uint)t0;\n"
    "    d1 += (uint)(t0 >> 32);\n"
    "    uint fc = top_c + (uint)((cb >> 32) & 1ull);\n"
    "    sg64_sub_if_ge(d0, d1, m0, m1, fc, sgl);\n"
    "    r0 = d0; r1 = d1;\n"
    "}\n"
    "\n"
    "kernel void bg_modexp_2048_k(\n"
    "    device const uint *a_buf [[buffer(0)]],\n"
    "    device const uint *e_buf [[buffer(1)]],\n"
    "    device const uint *m_buf [[buffer(2)]],\n"
    "    device uint *o_buf [[buffer(3)]],\n"
    "    device atomic_uint *err_buf [[buffer(4)]],\n"
    "    constant ModExpP &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tab[4 * 8 * 64]; // 8 KiB\n"
    "    const uint item = tgid * 4u + sgid;\n"
    "    if (item >= P.batch) return;\n"
    "    const uint ib = item * 64u + sgl * 2u;\n"
    "    uint m0 = m_buf[P.m_off + ib], m1 = m_buf[P.m_off + ib + 1u];\n"
    "    uint m_low = simd_shuffle(m0, 0u);\n"
    "    if ((m_low & 1u) == 0u) {\n"
    "        if (sgl == 0u) atomic_fetch_or_explicit(err_buf, 2u, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    uint nz_m = bg_ballot((m0 | m1) != 0u);\n"
    "    uint m1_0 = simd_shuffle(m1, 0u);\n"
    "    if (nz_m == 1u && m_low == 1u && m1_0 == 0u) {\n"
    "        o_buf[P.o_off + ib] = 0u; o_buf[P.o_off + ib + 1u] = 0u; return;\n"
    "    }\n"
    "    uint a0 = a_buf[P.a_off + ib], a1 = a_buf[P.a_off + ib + 1u];\n"
    "    uint e0 = e_buf[P.e_off + ib], e1 = e_buf[P.e_off + ib + 1u];\n"
    "    const uint m_inv = mont_inv32(m_low);\n"
    "    uint top_l = 31u - clz(nz_m);\n"
    "    uint mh0 = simd_shuffle(m0, top_l), mh1 = simd_shuffle(m1, top_l);\n"
    "    uint top_w = (mh1 != 0u) ? (top_l * 2u + 1u) : (top_l * 2u);\n"
    "    uint m_bits = top_w * 32u + (32u - clz(mh1 != 0u ? mh1 : mh0));\n"
    "    uint bg0 = bg_ballot((m0 | m1) != 0u);\n"
    "    uint bp0 = bg_ballot((m0 | m1) == 0u);\n"
    "    ulong bb0 = (((ulong)bg0 << 1) + (ulong)bp0) ^ (ulong)bp0;\n"
    "    uint bin0 = (uint)((bb0 >> sgl) & 1ull);\n"
    "    ulong sub0 = (ulong)m0 + (ulong)bin0;\n"
    "    uint r0 = (uint)(0ull - sub0);\n"
    "    uint r1 = 0u - m1 - ((sub0 > 0ull) ? 1u : 0u);\n"
    "    uint tb = m_bits & 31u;\n"
    "    if (sgl * 2u > top_w) r0 = 0u;\n"
    "    else if (sgl * 2u == top_w && tb != 0u) r0 &= ((1u << tb) - 1u);\n"
    "    if (sgl * 2u + 1u > top_w) r1 = 0u;\n"
    "    else if (sgl * 2u + 1u == top_w && tb != 0u) r1 &= ((1u << tb) - 1u);\n"
    "    for (uint s = m_bits; s < 2048u; s++) sg64_add_mod(r0, r1, r0, r1, m0, m1, sgl);\n"
    "    uint r20 = r0, r21 = r1;\n"
    "    for (uint s = 0u; s < 32u; s++) sg64_add_mod(r20, r21, r20, r21, m0, m1, sgl);\n"
    "    for (uint s = 0u; s < 6u; s++) sg64_cios_mul(r20, r21, r20, r21, m0, m1, m_inv, sgl, r20, r21);\n"
    "    uint am0, am1, a20, a21;\n"
    "    sg64_cios_mul(a0, a1, r20, r21, m0, m1, m_inv, sgl, am0, am1);\n"
    "    sg64_cios_mul(am0, am1, am0, am1, m0, m1, m_inv, sgl, a20, a21);\n"
    "    const uint tbase = sgid * 512u;\n"
    "    uint c0 = am0, c1 = am1;\n"
    "    for (uint t = 0u; t < 8u; t++) {\n"
    "        tab[tbase + t * 64u + sgl * 2u] = c0;\n"
    "        tab[tbase + t * 64u + sgl * 2u + 1u] = c1;\n"
    "        if (t < 7u) sg64_cios_mul(c0, c1, a20, a21, m0, m1, m_inv, sgl, c0, c1);\n"
    "    }\n"
    "    uint nz_e = bg_ballot((e0 | e1) != 0u);\n"
    "    uint acc0 = r0, acc1 = r1;\n"
    "    if (nz_e != 0u) {\n"
    "        uint tel = 31u - clz(nz_e);\n"
    "        uint eh0 = simd_shuffle(e0, tel), eh1 = simd_shuffle(e1, tel);\n"
    "        uint tew = (eh1 != 0u) ? (tel * 2u + 1u) : (tel * 2u);\n"
    "        int bit = (int)(tew * 32u + (31u - clz(eh1 != 0u ? eh1 : eh0)));\n"
    "        bool started = false;\n"
    "        while (bit >= 0) {\n"
    "            uint wi = (uint)bit >> 5;\n"
    "            uint wv = simd_shuffle(((wi & 1u) == 0u) ? e0 : e1, wi >> 1);\n"
    "            if (((wv >> ((uint)bit & 31u)) & 1u) == 0u) {\n"
    "                if (started) sg64_cios_mul(acc0, acc1, acc0, acc1, m0, m1, m_inv, sgl, acc0, acc1);\n"
    "                bit--;\n"
    "            } else {\n"
    "                int lo = max(0, bit - 3);\n"
    "                uint wval = 0u;\n"
    "                for (int b = bit; b >= lo; b--) {\n"
    "                    uint wbi = (uint)b >> 5;\n"
    "                    uint wb = simd_shuffle(((wbi & 1u) == 0u) ? e0 : e1, wbi >> 1);\n"
    "                    wval = (wval << 1) | ((wb >> ((uint)b & 31u)) & 1u);\n"
    "                }\n"
    "                while ((wval & 1u) == 0u) { wval >>= 1; lo++; }\n"
    "                uint wlen = (uint)(bit - lo + 1);\n"
    "                uint tv0 = tab[tbase + (wval >> 1) * 64u + sgl * 2u];\n"
    "                uint tv1 = tab[tbase + (wval >> 1) * 64u + sgl * 2u + 1u];\n"
    "                if (!started) { acc0 = tv0; acc1 = tv1; started = true; }\n"
    "                else {\n"
    "                    for (uint s = 0u; s < wlen; s++) sg64_cios_mul(acc0, acc1, acc0, acc1, m0, m1, m_inv, sgl, acc0, acc1);\n"
    "                    sg64_cios_mul(acc0, acc1, tv0, tv1, m0, m1, m_inv, sgl, acc0, acc1);\n"
    "                }\n"
    "                bit = lo - 1;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    sg64_cios_mul(acc0, acc1, (sgl == 0u) ? 1u : 0u, 0u, m0, m1, m_inv, sgl, acc0, acc1);\n"
    "    o_buf[P.o_off + ib] = acc0; o_buf[P.o_off + ib + 1u] = acc1;\n"
    "}\n"
    "\n"
    "// 4096-bit (K = 128 limbs: 4 named limbs/thread across 32-thread simdgroup)\n"
    "inline void sg128_sub_if_ge(thread uint &d0, thread uint &d1, thread uint &d2, thread uint &d3,\n"
    "                            uint m0, uint m1, uint m2, uint m3, uint fc, uint sgl) {\n"
    "    bool gt = (d3 > m3) || (d3 == m3 && ((d2 > m2) || (d2 == m2 && ((d1 > m1) || (d1 == m1 && d0 > m0)))));\n"
    "    bool lt = (d3 < m3) || (d3 == m3 && ((d2 < m2) || (d2 == m2 && ((d1 < m1) || (d1 == m1 && d0 < m0)))));\n"
    "    uint gtm = bg_ballot(gt);\n"
    "    uint ltm = bg_ballot(lt);\n"
    "    bool ge = (fc != 0u) || (gtm >= ltm);\n"
    "    bool bp = (d0 == m0 && d1 == m1 && d2 == m2 && d3 == m3);\n"
    "    uint bgm = bg_ballot(lt);\n"
    "    uint bpm = bg_ballot(bp);\n"
    "    ulong bb = (((ulong)bgm << 1) + (ulong)bpm) ^ (ulong)bpm;\n"
    "    uint bin = (uint)((bb >> sgl) & 1ull);\n"
    "    if (ge) {\n"
    "        ulong s0 = (ulong)m0 + (ulong)bin; uint br0 = ((ulong)d0 < s0) ? 1u : 0u; d0 = (uint)((ulong)d0 - s0);\n"
    "        ulong s1 = (ulong)m1 + (ulong)br0; uint br1 = ((ulong)d1 < s1) ? 1u : 0u; d1 = (uint)((ulong)d1 - s1);\n"
    "        ulong s2 = (ulong)m2 + (ulong)br1; uint br2 = ((ulong)d2 < s2) ? 1u : 0u; d2 = (uint)((ulong)d2 - s2);\n"
    "        d3 = d3 - m3 - br2;\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void sg128_add_mod(thread uint &a0, thread uint &a1, thread uint &a2, thread uint &a3,\n"
    "                          uint b0, uint b1, uint b2, uint b3,\n"
    "                          uint m0, uint m1, uint m2, uint m3, uint sgl) {\n"
    "    ulong s0 = (ulong)a0 + (ulong)b0; uint d0 = (uint)s0;\n"
    "    ulong s1 = (ulong)a1 + (ulong)b1 + (s0 >> 32); uint d1 = (uint)s1;\n"
    "    ulong s2 = (ulong)a2 + (ulong)b2 + (s1 >> 32); uint d2 = (uint)s2;\n"
    "    ulong s3 = (ulong)a3 + (ulong)b3 + (s2 >> 32); uint d3 = (uint)s3;\n"
    "    uint g = (uint)(s3 >> 32);\n"
    "    uint p = ((d0 & d1 & d2 & d3) == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    uint gm = bg_ballot(g != 0u);\n"
    "    uint pm = bg_ballot(p != 0u);\n"
    "    ulong cb = (((ulong)gm << 1) + (ulong)pm) ^ (ulong)pm;\n"
    "    uint cin = (uint)((cb >> sgl) & 1ull);\n"
    "    ulong t0 = (ulong)d0 + (ulong)cin; d0 = (uint)t0;\n"
    "    ulong t1 = (ulong)d1 + (t0 >> 32); d1 = (uint)t1;\n"
    "    ulong t2 = (ulong)d2 + (t1 >> 32); d2 = (uint)t2;\n"
    "    d3 += (uint)(t2 >> 32);\n"
    "    uint fc = (uint)((cb >> 32) & 1ull);\n"
    "    sg128_sub_if_ge(d0, d1, d2, d3, m0, m1, m2, m3, fc, sgl);\n"
    "    a0 = d0; a1 = d1; a2 = d2; a3 = d3;\n"
    "}\n"
    "\n"
    "inline void sg128_cios_mul(uint a0, uint a1, uint a2, uint a3,\n"
    "                           uint b0, uint b1, uint b2, uint b3,\n"
    "                           uint m0, uint m1, uint m2, uint m3, uint m_inv, uint sgl,\n"
    "                           thread uint &r0, thread uint &r1, thread uint &r2, thread uint &r3) {\n"
    "    uint tl0=0u, th0=0u, tl1=0u, th1=0u, tl2=0u, th2=0u, tl3=0u, th3=0u;\n"
    "    for (uint i = 0u; i < 128u; i++) {\n"
    "        uint rem = i & 3u;\n"
    "        uint bsrc = (rem == 0u) ? b0 : ((rem == 1u) ? b1 : ((rem == 2u) ? b2 : b3));\n"
    "        uint bi = simd_shuffle(bsrc, i >> 2);\n"
    "        ulong p10 = (ulong)a0 * (ulong)bi + (ulong)tl0;\n"
    "        ulong p11 = (ulong)a1 * (ulong)bi + (ulong)tl1;\n"
    "        ulong p12 = (ulong)a2 * (ulong)bi + (ulong)tl2;\n"
    "        ulong p13 = (ulong)a3 * (ulong)bi + (ulong)tl3;\n"
    "        uint u0=(uint)p10, c10=(uint)(p10>>32), u1=(uint)p11, c11=(uint)(p11>>32);\n"
    "        uint u2=(uint)p12, c12=(uint)(p12>>32), u3=(uint)p13, c13=(uint)(p13>>32);\n"
    "        uint q = simd_shuffle(u0 * m_inv, 0u);\n"
    "        ulong p20 = (ulong)q * (ulong)m0 + (ulong)u0;\n"
    "        ulong p21 = (ulong)q * (ulong)m1 + (ulong)u1;\n"
    "        ulong p22 = (ulong)q * (ulong)m2 + (ulong)u2;\n"
    "        ulong p23 = (ulong)q * (ulong)m3 + (ulong)u3;\n"
    "        uint v0=(uint)p20, c20=(uint)(p20>>32), v1=(uint)p21, c21=(uint)(p21>>32);\n"
    "        uint v2=(uint)p22, c22=(uint)(p22>>32), v3=(uint)p23, c23=(uint)(p23>>32);\n"
    "        uint v0_raw = simd_shuffle_down(v0, 1u);\n"
    "        uint v0_nxt = (sgl < 31u) ? v0_raw : 0u;\n"
    "        ulong s0 = (ulong)v1 + (ulong)th0 + (ulong)c10 + (ulong)c20;\n"
    "        ulong s1 = (ulong)v2 + (ulong)th1 + (ulong)c11 + (ulong)c21;\n"
    "        ulong s2 = (ulong)v3 + (ulong)th2 + (ulong)c12 + (ulong)c22;\n"
    "        ulong s3 = (ulong)v0_nxt + (ulong)th3 + (ulong)c13 + (ulong)c23;\n"
    "        tl0=(uint)s0; th0=(uint)(s0>>32); tl1=(uint)s1; th1=(uint)(s1>>32);\n"
    "        tl2=(uint)s2; th2=(uint)(s2>>32); tl3=(uint)s3; th3=(uint)(s3>>32);\n"
    "    }\n"
    "    uint th_up = simd_shuffle_up(th3, 1u);\n"
    "    uint c_in = (sgl > 0u) ? th_up : 0u;\n"
    "    uint top_c = simd_shuffle(th3, 31u);\n"
    "    ulong s0 = (ulong)tl0 + (ulong)c_in; uint d0 = (uint)s0;\n"
    "    ulong s1 = (ulong)tl1 + (ulong)th0 + (s0 >> 32); uint d1 = (uint)s1;\n"
    "    ulong s2 = (ulong)tl2 + (ulong)th1 + (s1 >> 32); uint d2 = (uint)s2;\n"
    "    ulong s3 = (ulong)tl3 + (ulong)th2 + (s2 >> 32); uint d3 = (uint)s3;\n"
    "    uint g = (uint)(s3 >> 32);\n"
    "    uint p = ((d0 & d1 & d2 & d3) == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    uint gm = bg_ballot(g != 0u);\n"
    "    uint pm = bg_ballot(p != 0u);\n"
    "    ulong cb = (((ulong)gm << 1) + (ulong)pm) ^ (ulong)pm;\n"
    "    uint cin = (uint)((cb >> sgl) & 1ull);\n"
    "    ulong t0 = (ulong)d0 + (ulong)cin; d0 = (uint)t0;\n"
    "    ulong t1 = (ulong)d1 + (t0 >> 32); d1 = (uint)t1;\n"
    "    ulong t2 = (ulong)d2 + (t1 >> 32); d2 = (uint)t2;\n"
    "    d3 += (uint)(t2 >> 32);\n"
    "    uint fc = top_c + (uint)((cb >> 32) & 1ull);\n"
    "    sg128_sub_if_ge(d0, d1, d2, d3, m0, m1, m2, m3, fc, sgl);\n"
    "    r0 = d0; r1 = d1; r2 = d2; r3 = d3;\n"
    "}\n"
    "\n"
    "kernel void bg_modexp_4096_k(\n"
    "    device const uint *a_buf [[buffer(0)]],\n"
    "    device const uint *e_buf [[buffer(1)]],\n"
    "    device const uint *m_buf [[buffer(2)]],\n"
    "    device uint *o_buf [[buffer(3)]],\n"
    "    device atomic_uint *err_buf [[buffer(4)]],\n"
    "    constant ModExpP &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tab[4 * 8 * 128]; // 16 KiB\n"
    "    const uint item = tgid * 4u + sgid;\n"
    "    if (item >= P.batch) return;\n"
    "    const uint ib = item * 128u + sgl * 4u;\n"
    "    uint m0 = m_buf[P.m_off + ib], m1 = m_buf[P.m_off + ib + 1u];\n"
    "    uint m2 = m_buf[P.m_off + ib + 2u], m3 = m_buf[P.m_off + ib + 3u];\n"
    "    uint m_low = simd_shuffle(m0, 0u);\n"
    "    if ((m_low & 1u) == 0u) {\n"
    "        if (sgl == 0u) atomic_fetch_or_explicit(err_buf, 2u, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    uint nz_m = bg_ballot((m0 | m1 | m2 | m3) != 0u);\n"
    "    uint mhi0 = simd_shuffle(m1 | m2 | m3, 0u);\n"
    "    if (nz_m == 1u && m_low == 1u && mhi0 == 0u) {\n"
    "        o_buf[P.o_off + ib] = 0u; o_buf[P.o_off + ib + 1u] = 0u;\n"
    "        o_buf[P.o_off + ib + 2u] = 0u; o_buf[P.o_off + ib + 3u] = 0u; return;\n"
    "    }\n"
    "    uint a0 = a_buf[P.a_off + ib], a1 = a_buf[P.a_off + ib + 1u];\n"
    "    uint a2 = a_buf[P.a_off + ib + 2u], a3 = a_buf[P.a_off + ib + 3u];\n"
    "    uint e0 = e_buf[P.e_off + ib], e1 = e_buf[P.e_off + ib + 1u];\n"
    "    uint e2 = e_buf[P.e_off + ib + 2u], e3 = e_buf[P.e_off + ib + 3u];\n"
    "    const uint m_inv = mont_inv32(m_low);\n"
    "    uint top_l = 31u - clz(nz_m);\n"
    "    uint mh0 = simd_shuffle(m0, top_l), mh1 = simd_shuffle(m1, top_l);\n"
    "    uint mh2 = simd_shuffle(m2, top_l), mh3 = simd_shuffle(m3, top_l);\n"
    "    uint sub_w = (mh3 != 0u) ? 3u : ((mh2 != 0u) ? 2u : ((mh1 != 0u) ? 1u : 0u));\n"
    "    uint mhv = (sub_w == 3u) ? mh3 : ((sub_w == 2u) ? mh2 : ((sub_w == 1u) ? mh1 : mh0));\n"
    "    uint top_w = top_l * 4u + sub_w;\n"
    "    uint m_bits = top_w * 32u + (32u - clz(mhv));\n"
    "    uint bg0 = bg_ballot((m0 | m1 | m2 | m3) != 0u);\n"
    "    uint bp0 = bg_ballot((m0 | m1 | m2 | m3) == 0u);\n"
    "    ulong bb0 = (((ulong)bg0 << 1) + (ulong)bp0) ^ (ulong)bp0;\n"
    "    uint bin0 = (uint)((bb0 >> sgl) & 1ull);\n"
    "    ulong sb0 = (ulong)m0 + (ulong)bin0; uint r0 = (uint)(0ull - sb0); uint br0 = (sb0 > 0ull) ? 1u : 0u;\n"
    "    ulong sb1 = (ulong)m1 + (ulong)br0; uint r1 = (uint)(0ull - sb1); uint br1 = (sb1 > 0ull) ? 1u : 0u;\n"
    "    ulong sb2 = (ulong)m2 + (ulong)br1; uint r2 = (uint)(0ull - sb2); uint br2 = (sb2 > 0ull) ? 1u : 0u;\n"
    "    uint r3 = 0u - m3 - br2;\n"
    "    uint tb = m_bits & 31u;\n"
    "    uint w0 = sgl * 4u;\n"
    "    if (w0 > top_w) r0 = 0u; else if (w0 == top_w && tb != 0u) r0 &= ((1u << tb) - 1u);\n"
    "    if (w0 + 1u > top_w) r1 = 0u; else if (w0 + 1u == top_w && tb != 0u) r1 &= ((1u << tb) - 1u);\n"
    "    if (w0 + 2u > top_w) r2 = 0u; else if (w0 + 2u == top_w && tb != 0u) r2 &= ((1u << tb) - 1u);\n"
    "    if (w0 + 3u > top_w) r3 = 0u; else if (w0 + 3u == top_w && tb != 0u) r3 &= ((1u << tb) - 1u);\n"
    "    for (uint s = m_bits; s < 4096u; s++) sg128_add_mod(r0,r1,r2,r3, r0,r1,r2,r3, m0,m1,m2,m3, sgl);\n"
    "    uint r20=r0, r21=r1, r22=r2, r23=r3;\n"
    "    for (uint s = 0u; s < 32u; s++) sg128_add_mod(r20,r21,r22,r23, r20,r21,r22,r23, m0,m1,m2,m3, sgl);\n"
    "    for (uint s = 0u; s < 7u; s++) sg128_cios_mul(r20,r21,r22,r23, r20,r21,r22,r23, m0,m1,m2,m3, m_inv, sgl, r20,r21,r22,r23);\n"
    "    uint am0,am1,am2,am3, a20,a21,a22,a23;\n"
    "    sg128_cios_mul(a0,a1,a2,a3, r20,r21,r22,r23, m0,m1,m2,m3, m_inv, sgl, am0,am1,am2,am3);\n"
    "    sg128_cios_mul(am0,am1,am2,am3, am0,am1,am2,am3, m0,m1,m2,m3, m_inv, sgl, a20,a21,a22,a23);\n"
    "    const uint tbase = sgid * 1024u;\n"
    "    uint c0=am0, c1=am1, c2=am2, c3=am3;\n"
    "    for (uint t = 0u; t < 8u; t++) {\n"
    "        uint tb2 = tbase + t * 128u + sgl * 4u;\n"
    "        tab[tb2]=c0; tab[tb2+1u]=c1; tab[tb2+2u]=c2; tab[tb2+3u]=c3;\n"
    "        if (t < 7u) sg128_cios_mul(c0,c1,c2,c3, a20,a21,a22,a23, m0,m1,m2,m3, m_inv, sgl, c0,c1,c2,c3);\n"
    "    }\n"
    "    uint nz_e = bg_ballot((e0 | e1 | e2 | e3) != 0u);\n"
    "    uint acc0=r0, acc1=r1, acc2=r2, acc3=r3;\n"
    "    if (nz_e != 0u) {\n"
    "        uint tel = 31u - clz(nz_e);\n"
    "        uint eh0=simd_shuffle(e0,tel), eh1=simd_shuffle(e1,tel), eh2=simd_shuffle(e2,tel), eh3=simd_shuffle(e3,tel);\n"
    "        uint esw = (eh3!=0u)?3u:((eh2!=0u)?2u:((eh1!=0u)?1u:0u));\n"
    "        uint ehv = (esw==3u)?eh3:((esw==2u)?eh2:((esw==1u)?eh1:eh0));\n"
    "        int bit = (int)((tel * 4u + esw) * 32u + (31u - clz(ehv)));\n"
    "        bool started = false;\n"
    "        while (bit >= 0) {\n"
    "            uint wi = (uint)bit >> 5; uint rem = wi & 3u;\n"
    "            uint wsrc = (rem==0u)?e0:((rem==1u)?e1:((rem==2u)?e2:e3));\n"
    "            uint wv = simd_shuffle(wsrc, wi >> 2);\n"
    "            if (((wv >> ((uint)bit & 31u)) & 1u) == 0u) {\n"
    "                if (started) sg128_cios_mul(acc0,acc1,acc2,acc3, acc0,acc1,acc2,acc3, m0,m1,m2,m3, m_inv, sgl, acc0,acc1,acc2,acc3);\n"
    "                bit--;\n"
    "            } else {\n"
    "                int lo = max(0, bit - 3);\n"
    "                uint wval = 0u;\n"
    "                for (int b = bit; b >= lo; b--) {\n"
    "                    uint wbi = (uint)b >> 5; uint r2b = wbi & 3u;\n"
    "                    uint ws2 = (r2b==0u)?e0:((r2b==1u)?e1:((r2b==2u)?e2:e3));\n"
    "                    uint wb = simd_shuffle(ws2, wbi >> 2);\n"
    "                    wval = (wval << 1) | ((wb >> ((uint)b & 31u)) & 1u);\n"
    "                }\n"
    "                while ((wval & 1u) == 0u) { wval >>= 1; lo++; }\n"
    "                uint wlen = (uint)(bit - lo + 1);\n"
    "                uint tb2 = tbase + (wval >> 1) * 128u + sgl * 4u;\n"
    "                uint tv0=tab[tb2], tv1=tab[tb2+1u], tv2=tab[tb2+2u], tv3=tab[tb2+3u];\n"
    "                if (!started) { acc0=tv0; acc1=tv1; acc2=tv2; acc3=tv3; started = true; }\n"
    "                else {\n"
    "                    for (uint s = 0u; s < wlen; s++) sg128_cios_mul(acc0,acc1,acc2,acc3, acc0,acc1,acc2,acc3, m0,m1,m2,m3, m_inv, sgl, acc0,acc1,acc2,acc3);\n"
    "                    sg128_cios_mul(acc0,acc1,acc2,acc3, tv0,tv1,tv2,tv3, m0,m1,m2,m3, m_inv, sgl, acc0,acc1,acc2,acc3);\n"
    "                }\n"
    "                bit = lo - 1;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    sg128_cios_mul(acc0,acc1,acc2,acc3, (sgl==0u)?1u:0u,0u,0u,0u, m0,m1,m2,m3, m_inv, sgl, acc0,acc1,acc2,acc3);\n"
    "    o_buf[P.o_off + ib]=acc0; o_buf[P.o_off + ib + 1u]=acc1;\n"
    "    o_buf[P.o_off + ib + 2u]=acc2; o_buf[P.o_off + ib + 3u]=acc3;\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Shader Source — Part 2B: Pornin GCD/ModInv, Miller-Rabin/BPSW, Summary
// ---------------------------------------------------------------------------

static const char kBigIntMslPart2B[] =
    "\n"
    "// 6. Batched 128..1024-Bit Pornin Binary-Matrix GCD & Modular Inverse\n"
    "inline uint tg_bitlen(threadgroup const uint *a, uint W) {\n"
    "    for (int i = (int)W - 1; i >= 0; i--) {\n"
    "        uint v = a[i];\n"
    "        if (v != 0u) return (uint)i * 32u + (32u - clz(v));\n"
    "    }\n"
    "    return 0u;\n"
    "}\n"
    "inline uint tg_ctz(threadgroup const uint *a, uint W) {\n"
    "    for (uint i = 0u; i < W; i++) {\n"
    "        uint v = a[i];\n"
    "        if (v != 0u) return i * 32u + ctz(v);\n"
    "    }\n"
    "    return W * 32u;\n"
    "}\n"
    "inline bool tg_is_zero(threadgroup const uint *a, uint W) {\n"
    "    uint x = 0u; for (uint i = 0u; i < W; i++) x |= a[i]; return x == 0u;\n"
    "}\n"
    "inline bool tg_is_one(threadgroup const uint *a, uint W) {\n"
    "    if (a[0] != 1u) return false;\n"
    "    uint x = 0u; for (uint i = 1u; i < W; i++) x |= a[i]; return x == 0u;\n"
    "}\n"
    "inline int tg_cmp(threadgroup const uint *a, threadgroup const uint *b, uint W) {\n"
    "    for (int i = (int)W - 1; i >= 0; i--) {\n"
    "        uint av = a[i], bv = b[i];\n"
    "        if (av != bv) return (av > bv) ? 1 : -1;\n"
    "    }\n"
    "    return 0;\n"
    "}\n"
    "inline void tg_shr(threadgroup uint *a, uint W, uint bits) {\n"
    "    uint w = bits >> 5, b = bits & 31u;\n"
    "    if (w >= W) { for (uint i = 0u; i < W; i++) a[i] = 0u; return; }\n"
    "    if (b == 0u) {\n"
    "        for (uint i = 0u; i < W - w; i++) a[i] = a[i + w];\n"
    "    } else {\n"
    "        for (uint i = 0u; i < W - w; i++) {\n"
    "            uint lo = a[i + w] >> b;\n"
    "            uint hi = (i + w + 1u < W) ? (a[i + w + 1u] << (32u - b)) : 0u;\n"
    "            a[i] = lo | hi;\n"
    "        }\n"
    "    }\n"
    "    for (uint i = W - w; i < W; i++) a[i] = 0u;\n"
    "}\n"
    "inline void tg_shl(threadgroup uint *a, uint W, uint bits) {\n"
    "    uint w = bits >> 5, b = bits & 31u;\n"
    "    if (w >= W) { for (uint i = 0u; i < W; i++) a[i] = 0u; return; }\n"
    "    if (b == 0u) {\n"
    "        for (int i = (int)W - 1; i >= (int)w; i--) a[i] = a[i - (int)w];\n"
    "    } else {\n"
    "        for (int i = (int)W - 1; i >= (int)w; i--) {\n"
    "            uint hi = a[i - (int)w] << b;\n"
    "            uint lo = (i > (int)w) ? (a[i - (int)w - 1] >> (32u - b)) : 0u;\n"
    "            a[i] = hi | lo;\n"
    "        }\n"
    "    }\n"
    "    for (uint i = 0u; i < w; i++) a[i] = 0u;\n"
    "}\n"
    "inline ulong tg_top34(threadgroup const uint *a, uint W, uint sh) {\n"
    "    uint w = sh >> 5, b = sh & 31u;\n"
    "    ulong v0 = (w < W) ? (ulong)a[w] : 0ull;\n"
    "    ulong v1 = (w + 1u < W) ? (ulong)a[w + 1u] : 0ull;\n"
    "    ulong v2 = (w + 2u < W) ? (ulong)a[w + 2u] : 0ull;\n"
    "    ulong lo = (b == 0u) ? v0 : ((v0 >> b) | (v1 << (32u - b)));\n"
    "    ulong hi = (b == 0u) ? v1 : ((v1 >> b) | (v2 << (32u - b)));\n"
    "    return (lo & 0xFFFFFFFFull) | ((hi & 0x3ull) << 32);\n"
    "}\n"
    "inline void pornin_inner30(ulong xa, ulong xb, thread int &f0, thread int &g0,\n"
    "                           thread int &f1, thread int &g1) {\n"
    "    f0 = 1; g0 = 0; f1 = 0; g1 = 1;\n"
    "    for (int step = 0; step < 30; step++) {\n"
    "        if ((xb & 1ull) == 0ull) {\n"
    "            xb >>= 1;\n"
    "            f0 *= 2; g0 *= 2;\n"
    "        } else {\n"
    "            if (xb < xa) {\n"
    "                ulong t = xa; xa = xb; xb = t;\n"
    "                int tf = f0; f0 = f1; f1 = tf;\n"
    "                int tg = g0; g0 = g1; g1 = tg;\n"
    "            }\n"
    "            xb = (xb - xa) >> 1;\n"
    "            f1 -= f0; g1 -= g0;\n"
    "            f0 *= 2; g0 *= 2;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// Apply (f0,g0; f1,g1) to (u,v) in-place with >> 30 and abs; returns bitmask of signs\n"
    "inline uint tg_apply_uv30(threadgroup uint *u, threadgroup uint *v, uint W,\n"
    "                          int f0, int g0, int f1, int g1) {\n"
    "    long acc0 = 0, acc1 = 0;\n"
    "    uint prev0 = 0u, prev1 = 0u;\n"
    "    // Pass 1: compute raw (tmp0, top0) and (tmp1, top1); write shifted result directly?\n"
    "    // Since we may need negation, store tmp0 in u and tmp1 in v (with prev buffered 1 word)\n"
    "    // Wait: we read u[i], v[i] simultaneously, so write u[i-1], v[i-1] after computing i!\n"
    "    for (uint i = 0u; i < W; i++) {\n"
    "        long ui = (long)(ulong)u[i];\n"
    "        long vi = (long)(ulong)v[i];\n"
    "        acc0 += (long)f0 * ui + (long)g0 * vi;\n"
    "        acc1 += (long)f1 * ui + (long)g1 * vi;\n"
    "        uint w0 = (uint)(ulong)acc0;\n"
    "        uint w1 = (uint)(ulong)acc1;\n"
    "        acc0 >>= 32;\n"
    "        acc1 >>= 32;\n"
    "        if (i > 0u) {\n"
    "            u[i - 1u] = (prev0 >> 30) | (w0 << 2);\n"
    "            v[i - 1u] = (prev1 >> 30) | (w1 << 2);\n"
    "        }\n"
    "        prev0 = w0; prev1 = w1;\n"
    "    }\n"
    "    uint top0 = (uint)(ulong)acc0;\n"
    "    uint top1 = (uint)(ulong)acc1;\n"
    "    u[W - 1u] = (prev0 >> 30) | (top0 << 2);\n"
    "    v[W - 1u] = (prev1 >> 30) | (top1 << 2);\n"
    "    uint negs = 0u;\n"
    "    if (acc0 < 0) {\n"
    "        negs |= 1u;\n"
    "        ulong c = 1ull;\n"
    "        for (uint i = 0u; i < W; i++) { c += (ulong)(~u[i]); u[i] = (uint)c; c >>= 32; }\n"
    "    }\n"
    "    if (acc1 < 0) {\n"
    "        negs |= 2u;\n"
    "        ulong c = 1ull;\n"
    "        for (uint i = 0u; i < W; i++) { c += (ulong)(~v[i]); v[i] = (uint)c; c >>= 32; }\n"
    "    }\n"
    "    return negs;\n"
    "}\n"
    "\n"
    "inline void tg_gcd_only(threadgroup uint *u, threadgroup uint *v, uint W) {\n"
    "    if (tg_is_zero(u, W)) { for (uint i = 0u; i < W; i++) u[i] = v[i]; return; }\n"
    "    if (tg_is_zero(v, W)) return;\n"
    "    uint tza = tg_ctz(u, W), tzb = tg_ctz(v, W);\n"
    "    uint kcom = min(tza, tzb);\n"
    "    if (tza > 0u) tg_shr(u, W, tza);\n"
    "    if (tzb > 0u) tg_shr(v, W, tzb);\n"
    "    while (!tg_is_zero(v, W)) {\n"
    "        if (tg_is_zero(u, W)) { for (uint i = 0u; i < W; i++) u[i] = v[i]; break; }\n"
    "        if ((u[0] & 1u) == 0u) tg_shr(u, W, tg_ctz(u, W));\n"
    "        if ((v[0] & 1u) == 0u) tg_shr(v, W, tg_ctz(v, W));\n"
    "        int cmp = tg_cmp(u, v, W);\n"
    "        if (cmp == 0) break;\n"
    "        if (cmp < 0) { for (uint i = 0u; i < W; i++) { uint t = u[i]; u[i] = v[i]; v[i] = t; } }\n"
    "        uint bl = tg_bitlen(u, W);\n"
    "        if (bl <= 64u) {\n"
    "            ulong us = (ulong)u[0] | ((W > 1u ? (ulong)u[1] : 0ull) << 32);\n"
    "            ulong vs = (ulong)v[0] | ((W > 1u ? (ulong)v[1] : 0ull) << 32);\n"
    "            while (vs != 0ull) {\n"
    "                us -= vs;\n"
    "                if (us == 0ull) { us = vs; break; }\n"
    "                us >>= ctz(us);\n"
    "                if (us < vs) { ulong t = us; us = vs; vs = t; }\n"
    "            }\n"
    "            for (uint i = 0u; i < W; i++) u[i] = 0u;\n"
    "            u[0] = (uint)us; if (W > 1u) u[1] = (uint)(us >> 32);\n"
    "            break;\n"
    "        }\n"
    "        uint sh = bl - 34u;\n"
    "        ulong xa = (tg_top34(u, W, sh) << 30) | (ulong)(u[0] & 0x3FFFFFFFu);\n"
    "        ulong xb = (tg_top34(v, W, sh) << 30) | (ulong)(v[0] & 0x3FFFFFFFu);\n"
    "        int f0, g0, f1, g1;\n"
    "        pornin_inner30(xa, xb, f0, g0, f1, g1);\n"
    "        tg_apply_uv30(u, v, W, f0, g0, f1, g1);\n"
    "    }\n"
    "    if (kcom > 0u) tg_shl(u, W, kcom);\n"
    "}\n"
    "\n"
    "struct GcdP {\n"
    "    uint batch; uint W; uint a_off; uint b_off; uint g_off; uint inv_off; uint has_inv; uint pad;\n"
    "};\n"
    "kernel void bg_gcd_w8_tg_k(\n"
    "    device const uint *a_buf [[buffer(0)]],\n"
    "    device const uint *b_buf [[buffer(1)]],\n"
    "    device uint *g_buf [[buffer(2)]],\n"
    "    device atomic_uint *cp_cnt [[buffer(3)]],\n"
    "    constant GcdP &P [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint uv[256 * 16]; // 16 KiB (TG = 256, W <= 8)\n"
    "    uint cp = 0u;\n"
    "    if (gid < P.batch) {\n"
    "        threadgroup uint *u = uv + tid * 16u;\n"
    "        threadgroup uint *v = u + 8u;\n"
    "        uint W = P.W;\n"
    "        uint ab = P.a_off + gid * W, bb = P.b_off + gid * W;\n"
    "        for (uint i = 0u; i < W; i++) { u[i] = a_buf[ab + i]; v[i] = b_buf[bb + i]; }\n"
    "        tg_gcd_only(u, v, W);\n"
    "        uint gb = P.g_off + gid * W;\n"
    "        for (uint i = 0u; i < W; i++) g_buf[gb + i] = u[i];\n"
    "        cp = tg_is_one(u, W) ? 1u : 0u;\n"
    "    }\n"
    "    uint s = simd_sum(cp);\n"
    "    if (simd_is_first() && s != 0u) atomic_fetch_add_explicit(cp_cnt, s, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void bg_gcd_w16_tg_k(\n"
    "    device const uint *a_buf [[buffer(0)]],\n"
    "    device const uint *b_buf [[buffer(1)]],\n"
    "    device uint *g_buf [[buffer(2)]],\n"
    "    device atomic_uint *cp_cnt [[buffer(3)]],\n"
    "    constant GcdP &P [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint uv[128 * 32]; // 16 KiB (TG = 128, W <= 16)\n"
    "    uint cp = 0u;\n"
    "    if (gid < P.batch) {\n"
    "        threadgroup uint *u = uv + tid * 32u;\n"
    "        threadgroup uint *v = u + 16u;\n"
    "        uint W = P.W;\n"
    "        uint ab = P.a_off + gid * W, bb = P.b_off + gid * W;\n"
    "        for (uint i = 0u; i < W; i++) { u[i] = a_buf[ab + i]; v[i] = b_buf[bb + i]; }\n"
    "        tg_gcd_only(u, v, W);\n"
    "        uint gb = P.g_off + gid * W;\n"
    "        for (uint i = 0u; i < W; i++) g_buf[gb + i] = u[i];\n"
    "        cp = tg_is_one(u, W) ? 1u : 0u;\n"
    "    }\n"
    "    uint s = simd_sum(cp);\n"
    "    if (simd_is_first() && s != 0u) atomic_fetch_add_explicit(cp_cnt, s, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// General W <= 32 GCD + optional Modular Inverse (TG = 32, 16 KiB TG SRAM)\n"
    "inline void tg_half_mod(threadgroup uint *x, device const uint *M, uint W) {\n"
    "    uint c = 0u;\n"
    "    if ((x[0] & 1u) != 0u) {\n"
    "        ulong s = 0ull;\n"
    "        for (uint i = 0u; i < W; i++) { s += (ulong)x[i] + (ulong)M[i]; x[i] = (uint)s; s >>= 32; }\n"
    "        c = (uint)s;\n"
    "    }\n"
    "    for (uint i = 0u; i + 1u < W; i++) x[i] = (x[i] >> 1) | (x[i + 1u] << 31);\n"
    "    x[W - 1u] = (x[W - 1u] >> 1) | (c << 31);\n"
    "}\n"
    "inline void tg_sub_mod(threadgroup uint *x, threadgroup const uint *y, device const uint *M, uint W) {\n"
    "    ulong br = 0ull;\n"
    "    for (uint i = 0u; i < W; i++) {\n"
    "        ulong xi = (ulong)x[i], sub = (ulong)y[i] + br;\n"
    "        x[i] = (uint)(xi - sub); br = (xi < sub) ? 1ull : 0ull;\n"
    "    }\n"
    "    if (br != 0ull) {\n"
    "        ulong c = 0ull;\n"
    "        for (uint i = 0u; i < W; i++) { c += (ulong)x[i] + (ulong)M[i]; x[i] = (uint)c; c >>= 32; }\n"
    "    }\n"
    "}\n"
    "inline void tg_apply_xy_mod30(threadgroup uint *x, threadgroup uint *y,\n"
    "                              device const uint *M, uint m_inv30, uint W,\n"
    "                              int f0, int g0, int f1, int g1) {\n"
    "    uint zx0 = (uint)((long)f0 * (long)(x[0] & 0x3FFFFFFFu) + (long)g0 * (long)(y[0] & 0x3FFFFFFFu));\n"
    "    uint zy0 = (uint)((long)f1 * (long)(x[0] & 0x3FFFFFFFu) + (long)g1 * (long)(y[0] & 0x3FFFFFFFu));\n"
    "    uint kx = ((0u - zx0) * m_inv30) & 0x3FFFFFFFu;\n"
    "    uint ky = ((0u - zy0) * m_inv30) & 0x3FFFFFFFu;\n"
    "    long a0 = 0, a1 = 0;\n"
    "    uint p0 = 0u, p1 = 0u;\n"
    "    for (uint i = 0u; i < W; i++) {\n"
    "        long xi = (long)(ulong)x[i], yi = (long)(ulong)y[i], mi = (long)(ulong)M[i];\n"
    "        a0 += (long)f0 * xi + (long)g0 * yi + (long)(ulong)kx * mi;\n"
    "        a1 += (long)f1 * xi + (long)g1 * yi + (long)(ulong)ky * mi;\n"
    "        uint w0 = (uint)(ulong)a0, w1 = (uint)(ulong)a1;\n"
    "        a0 >>= 32; a1 >>= 32;\n"
    "        if (i > 0u) {\n"
    "            x[i - 1u] = (p0 >> 30) | (w0 << 2);\n"
    "            y[i - 1u] = (p1 >> 30) | (w1 << 2);\n"
    "        }\n"
    "        p0 = w0; p1 = w1;\n"
    "    }\n"
    "    x[W - 1u] = (p0 >> 30) | ((uint)(ulong)a0 << 2);\n"
    "    y[W - 1u] = (p1 >> 30) | ((uint)(ulong)a1 << 2);\n"
    "    // Normalize x into [0, M)\n"
    "    if (a0 < 0) {\n"
    "        ulong c = 0ull;\n"
    "        for (uint i = 0u; i < W; i++) { c += (ulong)x[i] + (ulong)M[i]; x[i] = (uint)c; c >>= 32; }\n"
    "    } else {\n"
    "        bool ge = (((ulong)a0 >> 30) != 0ull);\n"
    "        if (!ge) {\n"
    "            ge = true;\n"
    "            for (int i = (int)W - 1; i >= 0; i--) {\n"
    "                if (x[i] != M[i]) { ge = (x[i] > M[i]); break; }\n"
    "            }\n"
    "        }\n"
    "        if (ge) {\n"
    "            ulong br = 0ull;\n"
    "            for (uint i = 0u; i < W; i++) {\n"
    "                ulong xi = (ulong)x[i], sub = (ulong)M[i] + br;\n"
    "                x[i] = (uint)(xi - sub); br = (xi < sub) ? 1ull : 0ull;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (a1 < 0) {\n"
    "        ulong c = 0ull;\n"
    "        for (uint i = 0u; i < W; i++) { c += (ulong)y[i] + (ulong)M[i]; y[i] = (uint)c; c >>= 32; }\n"
    "    } else {\n"
    "        bool ge = (((ulong)a1 >> 30) != 0ull);\n"
    "        if (!ge) {\n"
    "            ge = true;\n"
    "            for (int i = (int)W - 1; i >= 0; i--) {\n"
    "                if (y[i] != M[i]) { ge = (y[i] > M[i]); break; }\n"
    "            }\n"
    "        }\n"
    "        if (ge) {\n"
    "            ulong br = 0ull;\n"
    "            for (uint i = 0u; i < W; i++) {\n"
    "                ulong yi = (ulong)y[i], sub = (ulong)M[i] + br;\n"
    "                y[i] = (uint)(yi - sub); br = (yi < sub) ? 1ull : 0ull;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "inline void tg_extgcd_odd_dev(threadgroup uint *u, threadgroup uint *v,\n"
    "                              threadgroup uint *x, threadgroup uint *y,\n"
    "                              device const uint *M, uint W) {\n"
    "    uint m_inv30 = 1u;\n"
    "    uint m0 = M[0];\n"
    "    m_inv30 *= 2u - m0 * m_inv30; m_inv30 *= 2u - m0 * m_inv30;\n"
    "    m_inv30 *= 2u - m0 * m_inv30; m_inv30 *= 2u - m0 * m_inv30;\n"
    "    m_inv30 *= 2u - m0 * m_inv30;\n"
    "    for (uint i = 0u; i < W; i++) { u[i] = M[i]; x[i] = 0u; y[i] = (i == 0u) ? 1u : 0u; }\n"
    "    while (!tg_is_zero(v, W)) {\n"
    "        if (tg_is_zero(u, W)) {\n"
    "            for (uint i = 0u; i < W; i++) { u[i] = v[i]; x[i] = y[i]; }\n"
    "            break;\n"
    "        }\n"
    "        while ((u[0] & 1u) == 0u) { tg_shr(u, W, 1u); tg_half_mod(x, M, W); }\n"
    "        uint bl = max(tg_bitlen(u, W), tg_bitlen(v, W));\n"
    "        if (bl <= 62u) {\n"
    "            ulong us = (ulong)u[0] | ((W > 1u ? (ulong)u[1] : 0ull) << 32);\n"
    "            ulong vs = (ulong)v[0] | ((W > 1u ? (ulong)v[1] : 0ull) << 32);\n"
    "            while (vs != 0ull) {\n"
    "                if ((vs & 1ull) == 0ull) { vs >>= 1; tg_half_mod(y, M, W); }\n"
    "                else {\n"
    "                    if (vs < us) {\n"
    "                        ulong t = us; us = vs; vs = t;\n"
    "                        for (uint i = 0u; i < W; i++) { uint tx = x[i]; x[i] = y[i]; y[i] = tx; }\n"
    "                    }\n"
    "                    vs = (vs - us) >> 1;\n"
    "                    tg_sub_mod(y, x, M, W);\n"
    "                    tg_half_mod(y, M, W);\n"
    "                }\n"
    "            }\n"
    "            for (uint i = 0u; i < W; i++) u[i] = 0u;\n"
    "            u[0] = (uint)us; if (W > 1u) u[1] = (uint)(us >> 32);\n"
    "            break;\n"
    "        }\n"
    "        uint sh = bl - 34u;\n"
    "        ulong xa = (tg_top34(u, W, sh) << 30) | (ulong)(u[0] & 0x3FFFFFFFu);\n"
    "        ulong xb = (tg_top34(v, W, sh) << 30) | (ulong)(v[0] & 0x3FFFFFFFu);\n"
    "        int f0, g0, f1, g1;\n"
    "        pornin_inner30(xa, xb, f0, g0, f1, g1);\n"
    "        uint negs = tg_apply_uv30(u, v, W, f0, g0, f1, g1);\n"
    "        if ((negs & 1u) != 0u) { f0 = -f0; g0 = -g0; }\n"
    "        if ((negs & 2u) != 0u) { f1 = -f1; g1 = -g1; }\n"
    "        tg_apply_xy_mod30(x, y, M, m_inv30, W, f0, g0, f1, g1);\n"
    "    }\n"
    "    while (!tg_is_zero(u, W) && (u[0] & 1u) == 0u) { tg_shr(u, W, 1u); tg_half_mod(x, M, W); }\n"
    "}\n"
    "// Clean 2-scratch Newton inverse mod 2^e (zero private array!)\n"
    "inline void tg_mul_mod_pow2(threadgroup uint *out, threadgroup const uint *a,\n"
    "                            threadgroup const uint *b, uint W, uint e_bits) {\n"
    "    uint ew = min(W, (e_bits + 31u) >> 5);\n"
    "    for (uint i = 0u; i < W; i++) out[i] = 0u;\n"
    "    for (uint i = 0u; i < ew; i++) {\n"
    "        ulong ai = (ulong)a[i]; if (ai == 0ull) continue;\n"
    "        ulong c = 0ull;\n"
    "        for (uint j = 0u; i + j < ew; j++) {\n"
    "            c += ai * (ulong)b[j] + (ulong)out[i + j]; out[i + j] = (uint)c; c >>= 32;\n"
    "        }\n"
    "    }\n"
    "    uint rb = e_bits & 31u;\n"
    "    if (rb != 0u && ew > 0u) out[ew - 1u] &= ((1u << rb) - 1u);\n"
    "}\n"
    "inline void tg_inv_pow2_2s(threadgroup uint *x, threadgroup const uint *a, uint W, uint e_bits,\n"
    "                           threadgroup uint *s1, threadgroup uint *s2) {\n"
    "    for (uint i = 0u; i < W; i++) x[i] = 0u;\n"
    "    uint inv32 = 1u; uint a0 = a[0];\n"
    "    inv32 *= 2u - a0 * inv32; inv32 *= 2u - a0 * inv32;\n"
    "    inv32 *= 2u - a0 * inv32; inv32 *= 2u - a0 * inv32; inv32 *= 2u - a0 * inv32;\n"
    "    x[0] = inv32;\n"
    "    uint bits = 32u;\n"
    "    while (bits < e_bits) {\n"
    "        bits <<= 1;\n"
    "        uint cur = min(bits, e_bits);\n"
    "        tg_mul_mod_pow2(s1, a, x, W, cur);\n"
    "        ulong br = 0ull;\n"
    "        for (uint i = 0u; i < W; i++) {\n"
    "            ulong tv = (i == 0u) ? 2ull : 0ull;\n"
    "            ulong sub = (ulong)s1[i] + br;\n"
    "            s1[i] = (uint)(tv - sub); br = (tv < sub) ? 1ull : 0ull;\n"
    "        }\n"
    "        tg_mul_mod_pow2(s2, x, s1, W, cur);\n"
    "        for (uint i = 0u; i < W; i++) x[i] = s2[i];\n"
    "    }\n"
    "    uint ew = min(W, (e_bits + 31u) >> 5);\n"
    "    for (uint i = ew; i < W; i++) x[i] = 0u;\n"
    "    uint rb = e_bits & 31u;\n"
    "    if (rb != 0u && ew > 0u) x[ew - 1u] &= ((1u << rb) - 1u);\n"
    "}\n"
    "kernel void bg_gcd_ext_tg_k(\n"
    "    device const uint *a_buf [[buffer(0)]],\n"
    "    device const uint *b_buf [[buffer(1)]],\n"
    "    device uint *g_buf [[buffer(2)]],\n"
    "    device uint *inv_buf [[buffer(3)]],\n"
    "    device atomic_uint *cp_cnt [[buffer(4)]],\n"
    "    constant GcdP &P [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    // TG = 32, 4 * 32 uints per thread = 16 KiB TG SRAM (ZERO stack spills!)\n"
    "    threadgroup uint mem[32 * 128];\n"
    "    uint cp = 0u;\n"
    "    if (gid < P.batch) {\n"
    "        const uint W = P.W;\n"
    "        const uint ab = P.a_off + gid * W, bb = P.b_off + gid * W;\n"
    "        const uint gb = P.g_off + gid * W, ib = P.inv_off + gid * W;\n"
    "        threadgroup uint *u = mem + tid * 128u;\n"
    "        threadgroup uint *v = u + 32u;\n"
    "        threadgroup uint *x = u + 64u;\n"
    "        threadgroup uint *y = u + 96u;\n"
    "        for (uint i = 0u; i < W; i++) { u[i] = a_buf[ab + i]; v[i] = b_buf[bb + i]; }\n"
    "        if (P.has_inv == 0u) {\n"
    "            tg_gcd_only(u, v, W);\n"
    "            for (uint i = 0u; i < W; i++) g_buf[gb + i] = u[i];\n"
    "            cp = tg_is_one(u, W) ? 1u : 0u;\n"
    "        } else if (tg_is_zero(v, W)) {\n"
    "            for (uint i = 0u; i < W; i++) { g_buf[gb + i] = u[i]; inv_buf[ib + i] = 0u; }\n"
    "            cp = tg_is_one(u, W) ? 1u : 0u;\n"
    "        } else if (tg_is_one(v, W)) {\n"
    "            for (uint i = 0u; i < W; i++) { g_buf[gb + i] = (i == 0u) ? 1u : 0u; inv_buf[ib + i] = 0u; }\n"
    "            cp = 1u;\n"
    "        } else if ((v[0] & 1u) != 0u) {\n"
    "            // Odd b >= 3: single-pass Pornin GCD + modinv!\n"
    "            for (uint i = 0u; i < W; i++) v[i] = a_buf[ab + i];\n"
    "            tg_extgcd_odd_dev(u, v, x, y, b_buf + bb, W);\n"
    "            cp = tg_is_one(u, W) ? 1u : 0u;\n"
    "            for (uint i = 0u; i < W; i++) {\n"
    "                g_buf[gb + i] = u[i];\n"
    "                inv_buf[ib + i] = (cp != 0u) ? x[i] : 0u;\n"
    "            }\n"
    "        } else {\n"
    "            // Even b >= 2: compute gcd first\n"
    "            tg_gcd_only(u, v, W);\n"
    "            cp = tg_is_one(u, W) ? 1u : 0u;\n"
    "            for (uint i = 0u; i < W; i++) g_buf[gb + i] = u[i];\n"
    "            if (cp == 0u) {\n"
    "                for (uint i = 0u; i < W; i++) inv_buf[ib + i] = 0u;\n"
    "            } else {\n"
    "                // b = 2^e * b_odd; compute x2 = a^-1 mod 2^e, x1 = a^-1 mod b_odd, CRT!\n"
    "                for (uint i = 0u; i < W; i++) { u[i] = b_buf[bb + i]; v[i] = a_buf[ab + i]; }\n"
    "                uint e = tg_ctz(u, W);\n"
    "                tg_shr(u, W, e); // u = b_odd\n"
    "                // Temporarily store b_odd in inv_buf[ib..ib+W-1] (already ours!)\n"
    "                for (uint i = 0u; i < W; i++) inv_buf[ib + i] = u[i];\n"
    "                if (tg_is_one(u, W)) {\n"
    "                    // Pure power of 2: inv = a^-1 mod 2^e\n"
    "                    tg_inv_pow2_2s(x, v, W, e, u, y);\n"
    "                    for (uint i = 0u; i < W; i++) inv_buf[ib + i] = x[i];\n"
    "                } else {\n"
    "                    // Odd b_odd > 1 lives in inv_buf + ib!\n"
    "                    tg_extgcd_odd_dev(u, v, x, y, inv_buf + ib, W); // x = x1 = a^-1 mod b_odd\n"
    "                    // Save x1 in g_buf? NO! g_buf must stay 1! Keep x1 in x, compute x2 into u using v, y!\n"
    "                    // Actually: load a into v, compute x2 = a^-1 mod 2^e -> need 2 scratches; overwrite inv_buf after!\n"
    "                    // Wait: we need x1, x2, b_odd. Store x1 in x, b_odd in inv_buf[ib..], compute x2 into y? Need 2 scratches!\n"
    "                    // Compute inv_bo = b_odd^-1 mod 2^e FIRST? Still need 2 scratches.\n"
    "                    // Save x1 into inv_buf? No, b_odd is in inv_buf! Wait: b_odd can ALWAYS be recomputed in 1 line (b_buf >> e)!\n"
    "                    // YES!! Save x1 into inv_buf[ib..], then we have ALL 4 TG buffers (u,v,x,y) free!\n"
    "                    for (uint i = 0u; i < W; i++) inv_buf[ib + i] = x[i]; // inv_buf = x1\n"
    "                    for (uint i = 0u; i < W; i++) u[i] = a_buf[ab + i];\n"
    "                    tg_inv_pow2_2s(x, u, W, e, v, y); // x = x2 = a^-1 mod 2^e\n"
    "                    // diff = (x2 - x1) mod 2^e into x\n"
    "                    ulong br = 0ull;\n"
    "                    for (uint i = 0u; i < W; i++) {\n"
    "                        ulong xi = (ulong)x[i], sub = (ulong)inv_buf[ib + i] + br;\n"
    "                        x[i] = (uint)(xi - sub); br = (xi < sub) ? 1ull : 0ull;\n"
    "                    }\n"
    "                    // Recompute b_odd in u, compute inv_bo = b_odd^-1 mod 2^e into v using y and... wait: put diff in u? No!\n"
    "                    // Recompute b_odd in u, use g_buf temporarily? No, NEVER touch g_buf! Wait: we have 4 TG slots: x=diff, u=b_odd -> need 2 scratches for inv_pow2!\n"
    "                    // Even simpler: compute (x2 - x1) AFTER inv_bo! First save x2 into u, no:\n"
    "                    // Order: (1) inv_buf = x1; (2) u = b_odd -> y = b_odd^-1 mod 2^e (scratches v, x); (3) u = a -> v = a^-1 mod 2^e? Only 1 scratch x left!\n"
    "                    // Trick: inv_pow2_2s only needs ONE scratch if we write the outer loop with a = device const uint *? Still needs s1, s2.\n"
    "                    // Even better: x = (x2 - x1) is ALREADY in x, and we only need t = x * b_odd^-1 mod 2^e:\n"
    "                    // Compute inv_bo = b_odd^-1 mod 2^e into y using ONLY ONE scratch `v` by doing direct bit-by-bit / word-by-word Hensel lifting!\n"
    "                    // Look! Word-by-word Hensel lifting (1 word = 32 bits per step!) needs ZERO extra buffers!!\n"
    "                    for (uint i = 0u; i < W; i++) u[i] = b_buf[bb + i];\n"
    "                    tg_shr(u, W, e); // u = b_odd\n"
    "                    uint ew = min(W, (e + 31u) >> 5);\n"
    "                    uint bo_inv0 = 1u; uint b0 = u[0];\n"
    "                    bo_inv0 *= 2u - b0 * bo_inv0; bo_inv0 *= 2u - b0 * bo_inv0;\n"
    "                    bo_inv0 *= 2u - b0 * bo_inv0; bo_inv0 *= 2u - b0 * bo_inv0; bo_inv0 *= 2u - b0 * bo_inv0;\n"
    "                    // Compute t = x * b_odd^-1 mod 2^e directly into v (word-by-word Hensel division!):\n"
    "                    // At word i: t[i] = (x[i] * bo_inv0) mod 2^32, then x -= t[i] * (b_odd << 32*i)!\n"
    "                    // ZERO EXTRA BUFFERS AND 2x FASTER THAN NEWTON + MUL!!\n"
    "                    for (uint i = 0u; i < W; i++) v[i] = 0u;\n"
    "                    for (uint i = 0u; i < ew; i++) {\n"
    "                        uint ti = x[i] * bo_inv0;\n"
    "                        v[i] = ti;\n"
    "                        ulong cr = 0ull, sbr = 0ull;\n"
    "                        for (uint j = 0u; i + j < ew; j++) {\n"
    "                            ulong pr = (ulong)ti * (ulong)u[j] + cr;\n"
    "                            cr = pr >> 32;\n"
    "                            ulong xi = (ulong)x[i + j], sub = (ulong)(uint)pr + sbr;\n"
    "                            x[i + j] = (uint)(xi - sub); sbr = (xi < sub) ? 1ull : 0ull;\n"
    "                        }\n"
    "                    }\n"
    "                    uint rb = e & 31u;\n"
    "                    if (rb != 0u && ew > 0u) v[ew - 1u] &= ((1u << rb) - 1u);\n"
    "                    // Finally inv = x1 + v * b_odd (inv_buf holds x1, u holds b_odd, v holds t)!\n"
    "                    for (uint i = 0u; i < W; i++) y[i] = inv_buf[ib + i];\n"
    "                    for (uint i = 0u; i < ew; i++) {\n"
    "                        ulong vi = (ulong)v[i]; if (vi == 0ull) continue;\n"
    "                        ulong c = 0ull;\n"
    "                        for (uint j = 0u; i + j < W; j++) {\n"
    "                            c += vi * (ulong)u[j] + (ulong)y[i + j]; y[i + j] = (uint)c; c >>= 32;\n"
    "                        }\n"
    "                    }\n"
    "                    for (uint i = 0u; i < W; i++) inv_buf[ib + i] = y[i];\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    uint s = simd_sum(cp);\n"
    "    if (simd_is_first() && s != 0u) atomic_fetch_add_explicit(cp_cnt, s, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// 7. Batched 64..1024-Bit 3-Stage Compacted Miller-Rabin & Baillie-PSW\n"
    "constant uint kPrimes64[64] = {\n"
    "    2u,3u,5u,7u,11u,13u,17u,19u,23u,29u,31u,37u,41u,43u,47u,53u,\n"
    "    59u,61u,67u,71u,73u,79u,83u,89u,97u,101u,103u,107u,109u,113u,127u,131u,\n"
    "    137u,139u,149u,151u,157u,163u,167u,173u,179u,181u,191u,193u,197u,199u,211u,223u,\n"
    "    227u,229u,233u,239u,241u,251u,257u,263u,269u,271u,277u,281u,283u,293u,307u,311u\n"
    "};\n"
    "constant uint kSinclair7[7] = {2u, 325u, 9375u, 28178u, 450775u, 9780504u, 1795265022u};\n"
    "constant uint kWheelM[10] = {\n"
    "    111546435u, 58642669u, 600662303u, 33984931u, 89809099u,\n"
    "    167375713u, 371700317u, 645328247u, 1070560157u, 1596463769u\n"
    "};\n"
    "constant ulong kWheelMu[10] = {\n"
    "    165372780167ull, 314561809485ull, 30710673837ull, 542791864832ull, 205399500486ull,\n"
    "    110211593683ull, 49628001995ull, 28585055991ull, 17230927148ull, 11554752717ull\n"
    "};\n"
    "constant uint kWheelOff[11] = {0u, 8u, 13u, 18u, 22u, 26u, 30u, 34u, 38u, 42u, 46u};\n"
    "constant uint kOddInv[46] = {\n"
    "    2863311531u, 3435973837u, 3067833783u, 3123612579u, 3303820997u, 4042322161u, 678152731u, 3921491879u,\n"
    "    1332920885u, 3186588639u, 2437684141u, 3247414297u, 799063683u,\n"
    "    1736263375u, 2350076445u, 2693454067u, 3238827797u, 128207979u,\n"
    "    3811027319u, 3353604601u, 1631000239u, 724452315u,\n"
    "    4198451177u, 1594008481u, 2083697005u, 3544390487u,\n"
    "    2368252995u, 3664513381u, 266059921u, 4024418175u,\n"
    "    3376959019u, 125400505u, 1884841763u, 2363673277u,\n"
    "    3214114599u, 738624949u, 1159377675u, 3677726487u,\n"
    "    223437605u, 3647123067u, 284749213u, 4002639679u,\n"
    "    2425655105u, 1024687629u, 4014391543u, 1852331867u\n"
    "};\n"
    "constant uint kOddLim[46] = {\n"
    "    1431655765u, 858993459u, 613566756u, 390451572u, 330382099u, 252645135u, 226050910u, 186737708u,\n"
    "    148102320u, 138547332u, 116080197u, 104755299u, 99882960u,\n"
    "    91382282u, 81037118u, 72796055u, 70409299u, 64103989u,\n"
    "    60492497u, 58835168u, 54366674u, 51746593u,\n"
    "    48258059u, 44278013u, 42524428u, 41698711u,\n"
    "    40139881u, 39403369u, 38008560u, 33818640u,\n"
    "    32786009u, 31350126u, 30899045u, 28825283u,\n"
    "    28443492u, 27356479u, 26349492u, 25718367u,\n"
    "    24826400u, 23994230u, 23729101u, 22486739u,\n"
    "    22253716u, 21801864u, 21582750u, 20355295u\n"
    "};\n"
    "\n"
    "inline ulong mont_inv64(ulong n) {\n"
    "    ulong inv = 1ull;\n"
    "    inv *= 2ull - n * inv; inv *= 2ull - n * inv; inv *= 2ull - n * inv;\n"
    "    inv *= 2ull - n * inv; inv *= 2ull - n * inv; inv *= 2ull - n * inv;\n"
    "    return 0ull - inv;\n"
    "}\n"
    "inline ulong mont_mul64(ulong a, ulong b, ulong n, ulong n_inv) {\n"
    "    ulong lo = a * b, hi = mulhi(a, b);\n"
    "    ulong q = lo * n_inv;\n"
    "    ulong qn_lo = q * n, qn_hi = mulhi(q, n);\n"
    "    ulong c0 = ((lo + qn_lo) < lo) ? 1ull : 0ull;\n"
    "    ulong s1 = hi + qn_hi;\n"
    "    uint ovf = (s1 < hi) ? 1u : 0u;\n"
    "    ulong u = s1 + c0;\n"
    "    if (u < s1) ovf++;\n"
    "    if (ovf != 0u || u >= n) u -= n;\n"
    "    return u;\n"
    "}\n"
    "inline ulong dbl_mod64(ulong a, ulong n) {\n"
    "    uint top = (uint)(a >> 63);\n"
    "    ulong r = a << 1;\n"
    "    if (top != 0u || r >= n) r -= n;\n"
    "    return r;\n"
    "}\n"
    "inline bool mr64_run(ulong n, uint witnesses) {\n"
    "    ulong n_inv = mont_inv64(n);\n"
    "    // R mod n = (2^64) mod n = (-n) % n\n"
    "    ulong r_mod = (0ull - n) % n;\n"
    "    ulong r2 = r_mod;\n"
    "    for (uint i = 0u; i < 64u; i++) r2 = dbl_mod64(r2, n);\n"
    "    ulong nm1_m = n - r_mod;\n"
    "    ulong d = n - 1ull;\n"
    "    uint s = (uint)ctz(d);\n"
    "    d >>= s;\n"
    "    uint dbits = 64u - (uint)clz(d);\n"
    "    uint nw = (witnesses == 0u) ? 7u : witnesses;\n"
    "    for (uint wi = 0u; wi < nw; wi++) {\n"
    "        ulong w = (witnesses == 0u) ? (ulong)kSinclair7[wi] : (ulong)kPrimes64[wi];\n"
    "        w %= n;\n"
    "        if (w == 0ull) continue;\n"
    "        ulong bm = mont_mul64(w, r2, n, n_inv);\n"
    "        ulong acc = bm;\n"
    "        for (int bi = (int)dbits - 2; bi >= 0; bi--) {\n"
    "            acc = mont_mul64(acc, acc, n, n_inv);\n"
    "            if (((d >> (uint)bi) & 1ull) != 0ull) acc = mont_mul64(acc, bm, n, n_inv);\n"
    "        }\n"
    "        if (acc == r_mod || acc == nm1_m) continue;\n"
    "        bool ok = false;\n"
    "        for (uint r = 1u; r < s; r++) {\n"
    "            acc = mont_mul64(acc, acc, n, n_inv);\n"
    "            if (acc == nm1_m) { ok = true; break; }\n"
    "        }\n"
    "        if (!ok) return false;\n"
    "    }\n"
    "    return true;\n"
    "}\n"
    "\n"
    "inline uint dev_mod_small(device const uint *a, uint eff, uint m) {\n"
    "    ulong rem = 0ull;\n"
    "    for (int i = (int)eff - 1; i >= 0; i--) rem = ((rem << 32) | (ulong)a[i]) % (ulong)m;\n"
    "    return (uint)rem;\n"
    "}\n"
    "inline uint dev_mod_barrett(device const uint *a, uint eff, uint M, ulong mu) {\n"
    "    uint rem = 0u;\n"
    "    for (int i = (int)eff - 1; i >= 0; i--) {\n"
    "        ulong x = ((ulong)rem << 32) | (ulong)a[i];\n"
    "        ulong q = mulhi(x, mu);\n"
    "        uint r = (uint)x - (uint)q * M;\n"
    "        if (r >= M) r -= M;\n"
    "        rem = r;\n"
    "    }\n"
    "    return rem;\n"
    "}\n"
    "\n"
    "struct PrimeP {\n"
    "    uint batch; uint W; uint witnesses; uint flags;\n"
    "    uint a_off; uint o_off; uint pass_id; uint sg_width;\n"
    "};\n"
    "// Stage 1: Trial division wheel + direct 64-bit MR + compaction of >64-bit survivors\n"
    "// ctl[0] = surv1_cnt, ctl[1] = surv2_cnt, ctl[2] = bpsw_cnt, ctl[3] = prime_cnt\n"
    "kernel void bg_prime_trial_k(\n"
    "    device const uint *a_buf [[buffer(0)]],\n"
    "    device uchar *o_buf [[buffer(1)]],\n"
    "    device uint *surv1 [[buffer(2)]],\n"
    "    device uint *bpsw_q [[buffer(3)]],\n"
    "    device atomic_uint *ctl [[buffer(4)]],\n"
    "    constant PrimeP &P [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    uint need_s1 = 0u, need_bp = 0u, is_p = 0u;\n"
    "    if (gid < P.batch) {\n"
    "        device const uint *n = a_buf + P.a_off + gid * P.W;\n"
    "        uint eff = P.W;\n"
    "        while (eff > 0u && n[eff - 1u] == 0u) eff--;\n"
    "        int decided = -1;\n"
    "        if (eff == 0u) decided = 0;\n"
    "        else if (eff == 1u) {\n"
    "            uint v = n[0];\n"
    "            if (v < 2u) decided = 0;\n"
    "            else if (v == 2u) decided = 1;\n"
    "            else if ((v & 1u) == 0u) decided = 0;\n"
    "            else {\n"
    "                for (uint i = 1u; i < 25u; i++) {\n"
    "                    if (v == kPrimes64[i]) { decided = 1; break; }\n"
    "                    if (v % kPrimes64[i] == 0u) { decided = 0; break; }\n"
    "                }\n"
    "                if (decided < 0 && v < 10201u) decided = 1;\n"
    "            }\n"
    "        } else if ((n[0] & 1u) == 0u) {\n"
    "            decided = 0;\n"
    "        } else {\n"
    "            for (uint wi = 0u; wi < 10u && decided < 0; wi++) {\n"
    "                uint rw = dev_mod_barrett(n, eff, kWheelM[wi], kWheelMu[wi]);\n"
    "                uint j0 = kWheelOff[wi], j1 = kWheelOff[wi + 1u];\n"
    "                for (uint j = j0; j < j1; j++) {\n"
    "                    if (rw * kOddInv[j] <= kOddLim[j]) { decided = 0; break; }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (decided >= 0) {\n"
    "            o_buf[P.o_off + gid] = (uchar)decided;\n"
    "            is_p = (uint)decided;\n"
    "        } else if (eff <= 2u) {\n"
    "            ulong n64 = (ulong)n[0] | ((eff == 2u ? (ulong)n[1] : 0ull) << 32);\n"
    "            bool ok = mr64_run(n64, P.witnesses);\n"
    "            if (ok && (P.flags & 1u) != 0u) {\n"
    "                o_buf[P.o_off + gid] = 0;\n"
    "                need_bp = 1u;\n"
    "            } else {\n"
    "                o_buf[P.o_off + gid] = ok ? 1 : 0;\n"
    "                is_p = ok ? 1u : 0u;\n"
    "            }\n"
    "        } else {\n"
    "            o_buf[P.o_off + gid] = 0;\n"
    "            need_s1 = 1u;\n"
    "        }\n"
    "    }\n"
    "    uint psum = simd_sum(is_p);\n"
    "    if (simd_is_first() && psum != 0u) atomic_fetch_add_explicit(&ctl[3], psum, memory_order_relaxed);\n"
    "    uint s1_tot = simd_sum(need_s1);\n"
    "    uint s1_pre = simd_prefix_exclusive_sum(need_s1);\n"
    "    uint s1_base = 0u;\n"
    "    if (simd_is_first() && s1_tot != 0u) s1_base = atomic_fetch_add_explicit(&ctl[0], s1_tot, memory_order_relaxed);\n"
    "    s1_base = simd_broadcast_first(s1_base);\n"
    "    if (need_s1 != 0u) surv1[s1_base + s1_pre] = gid;\n"
    "    uint bp_tot = simd_sum(need_bp);\n"
    "    uint bp_pre = simd_prefix_exclusive_sum(need_bp);\n"
    "    uint bp_base = 0u;\n"
    "    if (simd_is_first() && bp_tot != 0u) bp_base = atomic_fetch_add_explicit(&ctl[2], bp_tot, memory_order_relaxed);\n"
    "    bp_base = simd_broadcast_first(bp_base);\n"
    "    if (need_bp != 0u) bpsw_q[bp_base + bp_pre] = gid;\n"
    "}\n"
    "\n"
    "struct MakeArgsP { uint ctl_slot; uint items_per_tg; uint arg_slot; uint pad; };\n"
    "kernel void bg_prime_make_args_k(\n"
    "    device const uint *ctl [[buffer(0)]],\n"
    "    device uint *args [[buffer(1)]],\n"
    "    constant MakeArgsP &P [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint cnt = ctl[P.ctl_slot];\n"
    "    uint ntg = (cnt > 0u) ? ((cnt + P.items_per_tg - 1u) / P.items_per_tg) : 0u;\n"
    "    uint base = P.arg_slot * 3u;\n"
    "    args[base + 0u] = ntg;\n"
    "    args[base + 1u] = (ntg > 0u) ? 1u : 0u;\n"
    "    args[base + 2u] = (ntg > 0u) ? 1u : 0u;\n"
    "}\n"
    "\n"
    "// 4-limb (128-bit) named-scalar zero-spill CIOS Miller-Rabin (1 thread/survivor)\n"
    "inline void cios4_sub_ge(thread uint &d0, thread uint &d1, thread uint &d2, thread uint &d3,\n"
    "                         uint m0, uint m1, uint m2, uint m3, uint fc) {\n"
    "    bool ge = (fc != 0u) || (d3 > m3) || (d3 == m3 && ((d2 > m2) || (d2 == m2 && ((d1 > m1) || (d1 == m1 && d0 >= m0)))));\n"
    "    if (ge) {\n"
    "        ulong s0 = (ulong)m0; uint b0 = ((ulong)d0 < s0) ? 1u : 0u; d0 -= m0;\n"
    "        ulong s1 = (ulong)m1 + b0; uint b1 = ((ulong)d1 < s1) ? 1u : 0u; d1 = (uint)((ulong)d1 - s1);\n"
    "        ulong s2 = (ulong)m2 + b1; uint b2 = ((ulong)d2 < s2) ? 1u : 0u; d2 = (uint)((ulong)d2 - s2);\n"
    "        d3 = d3 - m3 - b2;\n"
    "    }\n"
    "}\n"
    "inline void cios4_dbl(thread uint &a0, thread uint &a1, thread uint &a2, thread uint &a3,\n"
    "                      uint m0, uint m1, uint m2, uint m3) {\n"
    "    uint c = a3 >> 31;\n"
    "    a3 = (a3 << 1) | (a2 >> 31); a2 = (a2 << 1) | (a1 >> 31);\n"
    "    a1 = (a1 << 1) | (a0 >> 31); a0 <<= 1;\n"
    "    cios4_sub_ge(a0, a1, a2, a3, m0, m1, m2, m3, c);\n"
    "}\n"
    "inline void cios4_mul(uint a0, uint a1, uint a2, uint a3,\n"
    "                      uint b0, uint b1, uint b2, uint b3,\n"
    "                      uint m0, uint m1, uint m2, uint m3, uint minv,\n"
    "                      thread uint &r0, thread uint &r1, thread uint &r2, thread uint &r3) {\n"
    "    uint t0=0u, t1=0u, t2=0u, t3=0u, t4=0u, t5=0u;\n"
    "    for (uint i = 0u; i < 4u; i++) {\n"
    "        uint bi = (i == 0u) ? b0 : ((i == 1u) ? b1 : ((i == 2u) ? b2 : b3));\n"
    "        ulong c = (ulong)a0 * bi + t0; t0 = (uint)c; c >>= 32;\n"
    "        c += (ulong)a1 * bi + t1; t1 = (uint)c; c >>= 32;\n"
    "        c += (ulong)a2 * bi + t2; t2 = (uint)c; c >>= 32;\n"
    "        c += (ulong)a3 * bi + t3; t3 = (uint)c; c >>= 32;\n"
    "        c += t4; t4 = (uint)c; t5 = (uint)(c >> 32);\n"
    "        uint q = t0 * minv;\n"
    "        c = ((ulong)q * m0 + t0) >> 32;\n"
    "        c += (ulong)q * m1 + t1; t0 = (uint)c; c >>= 32;\n"
    "        c += (ulong)q * m2 + t2; t1 = (uint)c; c >>= 32;\n"
    "        c += (ulong)q * m3 + t3; t2 = (uint)c; c >>= 32;\n"
    "        c += t4; t3 = (uint)c; t4 = t5 + (uint)(c >> 32); t5 = 0u;\n"
    "    }\n"
    "    cios4_sub_ge(t0, t1, t2, t3, m0, m1, m2, m3, t4);\n"
    "    r0 = t0; r1 = t1; r2 = t2; r3 = t3;\n"
    "}\n"
    "inline void cios4_sqr(uint a0, uint a1, uint a2, uint a3,\n"
    "                      uint m0, uint m1, uint m2, uint m3, uint minv,\n"
    "                      thread uint &r0, thread uint &r1, thread uint &r2, thread uint &r3) {\n"
    "    ulong c = (ulong)a0 * a1; uint p1 = (uint)c; c >>= 32;\n"
    "    c += (ulong)a0 * a2; uint p2 = (uint)c; c >>= 32;\n"
    "    c += (ulong)a0 * a3; uint p3 = (uint)c; uint p4 = (uint)(c >> 32);\n"
    "    c = (ulong)a1 * a2 + p3; p3 = (uint)c; c >>= 32;\n"
    "    c += (ulong)a1 * a3 + p4; p4 = (uint)c; uint p5 = (uint)(c >> 32);\n"
    "    c = (ulong)a2 * a3 + p5; p5 = (uint)c; uint p6 = (uint)(c >> 32);\n"
    "    uint p7 = p6 >> 31;\n"
    "    p6 = (p6 << 1) | (p5 >> 31); p5 = (p5 << 1) | (p4 >> 31);\n"
    "    p4 = (p4 << 1) | (p3 >> 31); p3 = (p3 << 1) | (p2 >> 31);\n"
    "    p2 = (p2 << 1) | (p1 >> 31); p1 = p1 << 1;\n"
    "    ulong d0 = (ulong)a0 * a0; uint t0 = (uint)d0; c = (d0 >> 32) + (ulong)p1; uint t1 = (uint)c; c >>= 32;\n"
    "    ulong d1 = (ulong)a1 * a1; c += (ulong)(uint)d1 + (ulong)p2; uint t2 = (uint)c; c >>= 32;\n"
    "    c += (d1 >> 32) + (ulong)p3; uint t3 = (uint)c; c >>= 32;\n"
    "    ulong d2 = (ulong)a2 * a2; c += (ulong)(uint)d2 + (ulong)p4; uint t4 = (uint)c; c >>= 32;\n"
    "    c += (d2 >> 32) + (ulong)p5; uint t5 = (uint)c; c >>= 32;\n"
    "    ulong d3 = (ulong)a3 * a3; c += (ulong)(uint)d3 + (ulong)p6; uint t6 = (uint)c; c >>= 32;\n"
    "    c += (d3 >> 32) + (ulong)p7; uint t7 = (uint)c; uint t8 = 0u;\n"
    "    { uint q = t0 * minv; c = ((ulong)q * m0 + t0) >> 32;\n"
    "      c += (ulong)q * m1 + t1; t1 = (uint)c; c >>= 32;\n"
    "      c += (ulong)q * m2 + t2; t2 = (uint)c; c >>= 32;\n"
    "      c += (ulong)q * m3 + t3; t3 = (uint)c; c >>= 32;\n"
    "      c += t4; t4 = (uint)c; c >>= 32;\n"
    "      c += t5; t5 = (uint)c; c >>= 32;\n"
    "      c += t6; t6 = (uint)c; c >>= 32;\n"
    "      c += t7; t7 = (uint)c; t8 += (uint)(c >> 32); }\n"
    "    { uint q = t1 * minv; c = ((ulong)q * m0 + t1) >> 32;\n"
    "      c += (ulong)q * m1 + t2; t2 = (uint)c; c >>= 32;\n"
    "      c += (ulong)q * m2 + t3; t3 = (uint)c; c >>= 32;\n"
    "      c += (ulong)q * m3 + t4; t4 = (uint)c; c >>= 32;\n"
    "      c += t5; t5 = (uint)c; c >>= 32;\n"
    "      c += t6; t6 = (uint)c; c >>= 32;\n"
    "      c += t7; t7 = (uint)c; t8 += (uint)(c >> 32); }\n"
    "    { uint q = t2 * minv; c = ((ulong)q * m0 + t2) >> 32;\n"
    "      c += (ulong)q * m1 + t3; t3 = (uint)c; c >>= 32;\n"
    "      c += (ulong)q * m2 + t4; t4 = (uint)c; c >>= 32;\n"
    "      c += (ulong)q * m3 + t5; t5 = (uint)c; c >>= 32;\n"
    "      c += t6; t6 = (uint)c; c >>= 32;\n"
    "      c += t7; t7 = (uint)c; t8 += (uint)(c >> 32); }\n"
    "    { uint q = t3 * minv; c = ((ulong)q * m0 + t3) >> 32;\n"
    "      c += (ulong)q * m1 + t4; t4 = (uint)c; c >>= 32;\n"
    "      c += (ulong)q * m2 + t5; t5 = (uint)c; c >>= 32;\n"
    "      c += (ulong)q * m3 + t6; t6 = (uint)c; c >>= 32;\n"
    "      c += t7; t7 = (uint)c; t8 += (uint)(c >> 32); }\n"
    "    cios4_sub_ge(t4, t5, t6, t7, m0, m1, m2, m3, t8);\n"
    "    r0 = t4; r1 = t5; r2 = t6; r3 = t7;\n"
    "}\n"
    "kernel void bg_prime_mr_w4_k(\n"
    "    device const uint *a_buf [[buffer(0)]],\n"
    "    device uchar *o_buf [[buffer(1)]],\n"
    "    device const uint *in_q [[buffer(2)]],\n"
    "    device uint *out_q [[buffer(3)]],\n"
    "    device atomic_uint *ctl [[buffer(4)]],\n"
    "    constant PrimeP &P [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    const uint q_cnt = atomic_load_explicit(&ctl[P.pass_id], memory_order_relaxed);\n"
    "    uint push_next = 0u, is_p = 0u, cand_id = 0u;\n"
    "    if (gid < q_cnt) {\n"
    "        cand_id = in_q[gid];\n"
    "        device const uint *n = a_buf + P.a_off + cand_id * P.W;\n"
    "        uint m0 = n[0], m1 = n[1], m2 = (P.W > 2u) ? n[2] : 0u, m3 = (P.W > 3u) ? n[3] : 0u;\n"
    "        uint minv = mont_inv32(m0);\n"
    "        uint top_w = (m3 != 0u) ? 3u : ((m2 != 0u) ? 2u : 1u);\n"
    "        uint mhv = (top_w == 3u) ? m3 : ((top_w == 2u) ? m2 : m1);\n"
    "        uint mbits = top_w * 32u + (32u - clz(mhv));\n"
    "        // r_mod = (2^mbits - m) then double (128 - mbits) times\n"
    "        ulong sb0 = (ulong)m0; uint r0 = (uint)(0ull - sb0); uint br = (sb0 > 0ull) ? 1u : 0u;\n"
    "        ulong sb1 = (ulong)m1 + br; uint r1 = (uint)(0ull - sb1); br = (sb1 > 0ull) ? 1u : 0u;\n"
    "        ulong sb2 = (ulong)m2 + br; uint r2 = (uint)(0ull - sb2); br = (sb2 > 0ull) ? 1u : 0u;\n"
    "        uint r3 = 0u - m3 - br;\n"
    "        uint tb = mbits & 31u;\n"
    "        if (top_w < 3u) r3 = 0u; else if (tb != 0u) r3 &= ((1u << tb) - 1u);\n"
    "        if (top_w < 2u) r2 = 0u; else if (top_w == 2u && tb != 0u) r2 &= ((1u << tb) - 1u);\n"
    "        if (top_w == 1u && tb != 0u) r1 &= ((1u << tb) - 1u);\n"
    "        for (uint i = mbits; i < 128u; i++) cios4_dbl(r0, r1, r2, r3, m0, m1, m2, m3);\n"
    "        uint r20=0u, r21=0u, r22=0u, r23=0u;\n"
    "        if (P.pass_id != 0u) {\n"
    "            r20=r0; r21=r1; r22=r2; r23=r3;\n"
    "            for (uint i = 0u; i < 32u; i++) cios4_dbl(r20, r21, r22, r23, m0, m1, m2, m3);\n"
    "            for (uint i = 0u; i < 2u; i++) cios4_sqr(r20,r21,r22,r23, m0,m1,m2,m3, minv, r20,r21,r22,r23);\n"
    "        }\n"
    "        // nm1_m = m - r_mod\n"
    "        uint nm0=m0, nm1=m1, nm2=m2, nm3=m3;\n"
    "        cios4_sub_ge(nm0, nm1, nm2, nm3, r0, r1, r2, r3, 1u);\n"
    "        // d = (m - 1) >> s\n"
    "        uint d0 = m0 - 1u, d1 = m1, d2 = m2, d3 = m3;\n"
    "        uint s = (d0 != 0u) ? ctz(d0) : ((d1 != 0u) ? (32u + ctz(d1)) : ((d2 != 0u) ? (64u + ctz(d2)) : (96u + ctz(d3))));\n"
    "        uint sw = s >> 5, sb = s & 31u;\n"
    "        for (uint sh = 0u; sh < sw; sh++) { d0 = d1; d1 = d2; d2 = d3; d3 = 0u; }\n"
    "        if (sb != 0u) {\n"
    "            d0 = (d0 >> sb) | (d1 << (32u - sb)); d1 = (d1 >> sb) | (d2 << (32u - sb));\n"
    "            d2 = (d2 >> sb) | (d3 << (32u - sb)); d3 >>= sb;\n"
    "        }\n"
    "        uint dw = (d3 != 0u) ? 3u : ((d2 != 0u) ? 2u : ((d1 != 0u) ? 1u : 0u));\n"
    "        uint dhv = (dw == 3u) ? d3 : ((dw == 2u) ? d2 : ((dw == 1u) ? d1 : d0));\n"
    "        uint dbits = dw * 32u + (32u - clz(dhv));\n"
    "        uint n_wit = (P.witnesses == 0u) ? 12u : P.witnesses;\n"
    "        uint w_lo = (P.pass_id == 0u) ? 0u : 1u;\n"
    "        uint w_hi = (P.pass_id == 0u) ? 1u : n_wit;\n"
    "        bool passed_all = true;\n"
    "        for (uint wi = w_lo; wi < w_hi && passed_all; wi++) {\n"
    "            uint w = kPrimes64[wi];\n"
    "            uint bm0, bm1, bm2, bm3;\n"
    "            if (w == 2u) {\n"
    "                bm0 = r0; bm1 = r1; bm2 = r2; bm3 = r3;\n"
    "                cios4_dbl(bm0, bm1, bm2, bm3, m0, m1, m2, m3);\n"
    "            } else {\n"
    "                cios4_mul(w, 0u, 0u, 0u, r20, r21, r22, r23, m0, m1, m2, m3, minv, bm0, bm1, bm2, bm3);\n"
    "            }\n"
    "            if ((bm0 | bm1 | bm2 | bm3) == 0u) continue;\n"
    "            uint a0=bm0, a1=bm1, a2=bm2, a3=bm3;\n"
    "            for (int bi = (int)dbits - 2; bi >= 0; bi--) {\n"
    "                cios4_sqr(a0,a1,a2,a3, m0,m1,m2,m3, minv, a0,a1,a2,a3);\n"
    "                uint bwi = (uint)bi >> 5;\n"
    "                uint bword = (bwi == 0u) ? d0 : ((bwi == 1u) ? d1 : ((bwi == 2u) ? d2 : d3));\n"
    "                if (((bword >> ((uint)bi & 31u)) & 1u) != 0u) {\n"
    "                    if (w == 2u) cios4_dbl(a0, a1, a2, a3, m0, m1, m2, m3);\n"
    "                    else cios4_mul(a0,a1,a2,a3, bm0,bm1,bm2,bm3, m0,m1,m2,m3, minv, a0,a1,a2,a3);\n"
    "                }\n"
    "            }\n"
    "            bool ok = (a0==r0 && a1==r1 && a2==r2 && a3==r3) || (a0==nm0 && a1==nm1 && a2==nm2 && a3==nm3);\n"
    "            for (uint r = 1u; r < s && !ok; r++) {\n"
    "                cios4_sqr(a0,a1,a2,a3, m0,m1,m2,m3, minv, a0,a1,a2,a3);\n"
    "                if (a0==nm0 && a1==nm1 && a2==nm2 && a3==nm3) ok = true;\n"
    "            }\n"
    "            if (!ok) passed_all = false;\n"
    "        }\n"
    "        if (passed_all) {\n"
    "            if (P.pass_id == 0u && n_wit > 1u) {\n"
    "                push_next = 1u;\n"
    "            } else if ((P.flags & 1u) != 0u) {\n"
    "                push_next = 1u; // push to bpsw_q!\n"
    "            } else {\n"
    "                o_buf[P.o_off + cand_id] = 1;\n"
    "                is_p = 1u;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    uint psum = simd_sum(is_p);\n"
    "    if (simd_is_first() && psum != 0u) atomic_fetch_add_explicit(&ctl[3], psum, memory_order_relaxed);\n"
    "    uint n_tot = simd_sum(push_next);\n"
    "    uint n_pre = simd_prefix_exclusive_sum(push_next);\n"
    "    uint n_base = 0u;\n"
    "    uint out_slot = (P.pass_id == 0u && ((P.witnesses == 0u ? 12u : P.witnesses) > 1u)) ? 1u : 2u;\n"
    "    if (simd_is_first() && n_tot != 0u) n_base = atomic_fetch_add_explicit(&ctl[out_slot], n_tot, memory_order_relaxed);\n"
    "    n_base = simd_broadcast_first(n_base);\n"
    "    if (push_next != 0u) out_q[n_base + n_pre] = cand_id;\n"
    "}\n"
    "\n"
    "// 8/16/32-thread sub-simdgroup carry-save CIOS Miller-Rabin for W = 5..32 (1 limb/thread!)\n"
    "inline uint sgN_add_mod(uint a, uint b, uint m, uint base_l, uint ll, uint K, uint maskK) {\n"
    "    ulong s = (ulong)a + (ulong)b;\n"
    "    uint d = (uint)s; uint g = (uint)(s >> 32); uint p = (d == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    uint gm = (bg_ballot(g != 0u) >> base_l) & maskK;\n"
    "    uint pm = (bg_ballot(p != 0u) >> base_l) & maskK;\n"
    "    ulong cb = (((ulong)gm << 1) + (ulong)pm) ^ (ulong)pm;\n"
    "    d += (uint)((cb >> ll) & 1ull);\n"
    "    uint fc = (uint)((cb >> K) & 1ull);\n"
    "    uint gtm = (bg_ballot(d > m) >> base_l) & maskK;\n"
    "    uint ltm = (bg_ballot(d < m) >> base_l) & maskK;\n"
    "    bool ge = (fc != 0u) || (gtm >= ltm);\n"
    "    uint bg = (bg_ballot(d < m) >> base_l) & maskK;\n"
    "    uint bp = (bg_ballot(d == m) >> base_l) & maskK;\n"
    "    ulong bb = (((ulong)bg << 1) + (ulong)bp) ^ (ulong)bp;\n"
    "    uint sub_d = d - m - (uint)((bb >> ll) & 1ull);\n"
    "    return ge ? sub_d : d;\n"
    "}\n"
    "inline uint sgN_cios_mul(uint a, uint b, uint m, uint minv, uint base_l, uint ll, uint K, uint maskK) {\n"
    "    uint t_lo = 0u, t_hi = 0u;\n"
    "    for (uint i = 0u; i < K; i++) {\n"
    "        uint bi = simd_shuffle(b, base_l + i);\n"
    "        ulong p1 = (ulong)a * (ulong)bi + (ulong)t_lo;\n"
    "        uint u_lo = (uint)p1, c1 = (uint)(p1 >> 32);\n"
    "        uint q = simd_shuffle(u_lo * minv, base_l);\n"
    "        ulong p2 = (ulong)q * (ulong)m + (ulong)u_lo;\n"
    "        uint v_lo = (uint)p2, c2 = (uint)(p2 >> 32);\n"
    "        uint vn_raw = simd_shuffle_down(v_lo, 1u);\n"
    "        uint v_next = (ll + 1u < K) ? vn_raw : 0u;\n"
    "        ulong s = (ulong)v_next + (ulong)t_hi + (ulong)c1 + (ulong)c2;\n"
    "        t_lo = (uint)s; t_hi = (uint)(s >> 32);\n"
    "    }\n"
    "    uint th_up = simd_shuffle_up(t_hi, 1u);\n"
    "    uint c_in = (ll > 0u) ? th_up : 0u;\n"
    "    uint top_c = simd_shuffle(t_hi, base_l + K - 1u);\n"
    "    ulong s = (ulong)t_lo + (ulong)c_in;\n"
    "    uint d = (uint)s; uint g = (uint)(s >> 32); uint p = (d == 0xFFFFFFFFu) ? 1u : 0u;\n"
    "    uint gm = (bg_ballot(g != 0u) >> base_l) & maskK;\n"
    "    uint pm = (bg_ballot(p != 0u) >> base_l) & maskK;\n"
    "    ulong cb = (((ulong)gm << 1) + (ulong)pm) ^ (ulong)pm;\n"
    "    d += (uint)((cb >> ll) & 1ull);\n"
    "    uint fc = top_c + (uint)((cb >> K) & 1ull);\n"
    "    uint gtm = (bg_ballot(d > m) >> base_l) & maskK;\n"
    "    uint ltm = (bg_ballot(d < m) >> base_l) & maskK;\n"
    "    bool ge = (fc != 0u) || (gtm >= ltm);\n"
    "    uint bg = (bg_ballot(d < m) >> base_l) & maskK;\n"
    "    uint bp = (bg_ballot(d == m) >> base_l) & maskK;\n"
    "    ulong bb = (((ulong)bg << 1) + (ulong)bp) ^ (ulong)bp;\n"
    "    uint sub_d = d - m - (uint)((bb >> ll) & 1ull);\n"
    "    return ge ? sub_d : d;\n"
    "}\n"
    "\n"
    "kernel void bg_prime_mr_sg_k(\n"
    "    device const uint *a_buf [[buffer(0)]],\n"
    "    device uchar *o_buf [[buffer(1)]],\n"
    "    device const uint *in_q [[buffer(2)]],\n"
    "    device uint *out_q [[buffer(3)]],\n"
    "    device atomic_uint *ctl [[buffer(4)]],\n"
    "    constant PrimeP &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    // TG = 32; P.sg_width in {8, 16, 32}; items_per_tg = 32 / sg_width\n"
    "    const uint K = P.sg_width;\n"
    "    const uint maskK = (K == 32u) ? 0xFFFFFFFFu : ((1u << K) - 1u);\n"
    "    const uint logK = 31u - clz(K);\n"
    "    const uint items_per_tg = 32u >> logK;\n"
    "    const uint q_cnt = atomic_load_explicit(&ctl[P.pass_id], memory_order_relaxed);\n"
    "    const uint item_idx = tgid * items_per_tg + (tid >> logK);\n"
    "    const uint ll = sgl & (K - 1u);\n"
    "    const uint base_l = sgl - ll;\n"
    "    const bool active = (item_idx < q_cnt);\n"
    "    const uint cand_id = active ? in_q[item_idx] : 0u;\n"
    "    uint m_w = (active && ll < P.W) ? a_buf[P.a_off + cand_id * P.W + ll] : ((ll == 0u) ? 3u : 0u);\n"
    "    if (!active) m_w = (ll == 0u) ? 3u : 0u;\n"
    "    uint m0 = simd_shuffle(m_w, base_l);\n"
    "    uint minv = mont_inv32(m0);\n"
    "    uint nz_m = (bg_ballot(m_w != 0u) >> base_l) & maskK;\n"
    "    uint top_l = 31u - clz(nz_m);\n"
    "    uint m_hi = simd_shuffle(m_w, base_l + top_l);\n"
    "    uint m_bits = top_l * 32u + (32u - clz(m_hi));\n"
    "    // r_mod = 2^(32*K) mod m\n"
    "    uint bg0 = (bg_ballot(m_w != 0u) >> base_l) & maskK;\n"
    "    uint bp0 = (bg_ballot(m_w == 0u) >> base_l) & maskK;\n"
    "    ulong bb0 = (((ulong)bg0 << 1) + (ulong)bp0) ^ (ulong)bp0;\n"
    "    uint r_mod = 0u - m_w - (uint)((bb0 >> ll) & 1ull);\n"
    "    if (ll > top_l) r_mod = 0u;\n"
    "    uint tb = m_bits & 31u;\n"
    "    if (ll == top_l && tb != 0u) r_mod &= ((1u << tb) - 1u);\n"
    "    uint my_dbl = 32u * K - m_bits;\n"
    "    uint max_dbl = simd_max(my_dbl);\n"
    "    for (uint s = 0u; s < max_dbl; s++) {\n"
    "        uint dbl = sgN_add_mod(r_mod, r_mod, m_w, base_l, ll, K, maskK);\n"
    "        if (s < my_dbl) r_mod = dbl;\n"
    "    }\n"
    "    uint r2 = 0u;\n"
    "    if (P.pass_id != 0u) {\n"
    "        r2 = r_mod;\n"
    "        for (uint s = 0u; s < 32u; s++) r2 = sgN_add_mod(r2, r2, m_w, base_l, ll, K, maskK);\n"
    "        for (uint s = 0u; s < logK; s++) r2 = sgN_cios_mul(r2, r2, m_w, minv, base_l, ll, K, maskK);\n"
    "    }\n"
    "    // nm1_m = m - r_mod\n"
    "    uint bgn = (bg_ballot(m_w < r_mod) >> base_l) & maskK;\n"
    "    uint bpn = (bg_ballot(m_w == r_mod) >> base_l) & maskK;\n"
    "    ulong bbn = (((ulong)bgn << 1) + (ulong)bpn) ^ (ulong)bpn;\n"
    "    uint nm1_m = m_w - r_mod - (uint)((bbn >> ll) & 1ull);\n"
    "    // d = (m - 1) >> s_tz\n"
    "    uint dm_w = (ll == 0u) ? (m_w - 1u) : m_w;\n"
    "    uint nz_d = (bg_ballot(dm_w != 0u) >> base_l) & maskK;\n"
    "    uint lo_l = ctz(nz_d);\n"
    "    uint d_lo = simd_shuffle(dm_w, base_l + lo_l);\n"
    "    uint s_tz = lo_l * 32u + ctz(d_lo);\n"
    "    uint sw = s_tz >> 5, sb = s_tz & 31u;\n"
    "    uint src0 = (ll + sw < K) ? (base_l + ll + sw) : base_l;\n"
    "    uint src1 = (ll + sw + 1u < K) ? (base_l + ll + sw + 1u) : base_l;\n"
    "    uint sh0 = simd_shuffle(dm_w, src0);\n"
    "    uint sh1 = simd_shuffle(dm_w, src1);\n"
    "    uint d_w = (ll + sw < K) ? sh0 : 0u;\n"
    "    if (sb != 0u) {\n"
    "        uint hi_v = (ll + sw + 1u < K) ? sh1 : 0u;\n"
    "        d_w = (d_w >> sb) | (hi_v << (32u - sb));\n"
    "    }\n"
    "    uint nz_ds = (bg_ballot(d_w != 0u) >> base_l) & maskK;\n"
    "    uint d_top_l = 31u - clz(nz_ds);\n"
    "    uint d_hi = simd_shuffle(d_w, base_l + d_top_l);\n"
    "    uint d_bits = d_top_l * 32u + (32u - clz(d_hi));\n"
    "    uint max_dbits = simd_max(d_bits);\n"
    "    uint max_stz = simd_max(s_tz);\n"
    "    uint n_wit = (P.witnesses == 0u) ? 12u : P.witnesses;\n"
    "    uint w_lo = (P.pass_id == 0u) ? 0u : 1u;\n"
    "    uint w_hi = (P.pass_id == 0u) ? 1u : n_wit;\n"
    "    bool alive = active;\n"
    "    for (uint wi = w_lo; wi < w_hi; wi++) {\n"
    "        if (!simd_any(alive)) break;\n"
    "        uint w = kPrimes64[wi];\n"
    "        uint bm = (w == 2u) ? sgN_add_mod(r_mod, r_mod, m_w, base_l, ll, K, maskK)\n"
    "                            : sgN_cios_mul((ll == 0u) ? w : 0u, r2, m_w, minv, base_l, ll, K, maskK);\n"
    "        uint bm_nz = (bg_ballot(bm != 0u) >> base_l) & maskK;\n"
    "        uint acc = r_mod;\n"
    "        for (int bi = (int)max_dbits - 1; bi >= 0; bi--) {\n"
    "            uint sq = sgN_cios_mul(acc, acc, m_w, minv, base_l, ll, K, maskK);\n"
    "            bool in_d = ((uint)bi < d_bits);\n"
    "            if (in_d) acc = ((uint)bi + 1u == d_bits) ? bm : sq;\n"
    "            uint b_slot = (uint)bi >> 5;\n"
    "            uint b_word = simd_shuffle(d_w, base_l + min(b_slot, K - 1u));\n"
    "            bool bit1 = in_d && ((uint)bi + 1u < d_bits) && (((b_word >> ((uint)bi & 31u)) & 1u) != 0u);\n"
    "            if (w == 2u) {\n"
    "                uint mulv = sgN_add_mod(acc, acc, m_w, base_l, ll, K, maskK);\n"
    "                if (bit1) acc = mulv;\n"
    "            } else if (simd_any(bit1)) {\n"
    "                uint mulv = sgN_cios_mul(acc, bm, m_w, minv, base_l, ll, K, maskK);\n"
    "                if (bit1) acc = mulv;\n"
    "            }\n"
    "        }\n"
    "        uint eq1 = (bg_ballot(acc == r_mod) >> base_l) & maskK;\n"
    "        uint eqm = (bg_ballot(acc == nm1_m) >> base_l) & maskK;\n"
    "        bool ok = (bm_nz == 0u) || (eq1 == maskK) || (eqm == maskK);\n"
    "        for (uint r = 1u; r < max_stz; r++) {\n"
    "            acc = sgN_cios_mul(acc, acc, m_w, minv, base_l, ll, K, maskK);\n"
    "            uint eqm2 = (bg_ballot(acc == nm1_m) >> base_l) & maskK;\n"
    "            if (r < s_tz && eqm2 == maskK) ok = true;\n"
    "        }\n"
    "        if (!ok) alive = false;\n"
    "    }\n"
    "    uint push_next = 0u, is_p = 0u;\n"
    "    if (ll == 0u && alive) {\n"
    "        if (P.pass_id == 0u && n_wit > 1u) {\n"
    "            push_next = 1u;\n"
    "        } else if ((P.flags & 1u) != 0u) {\n"
    "            push_next = 1u;\n"
    "        } else {\n"
    "            o_buf[P.o_off + cand_id] = 1;\n"
    "            is_p = 1u;\n"
    "        }\n"
    "    }\n"
    "    uint psum = simd_sum(is_p);\n"
    "    if (simd_is_first() && psum != 0u) atomic_fetch_add_explicit(&ctl[3], psum, memory_order_relaxed);\n"
    "    uint n_tot = simd_sum(push_next);\n"
    "    uint n_pre = simd_prefix_exclusive_sum(push_next);\n"
    "    uint n_base = 0u;\n"
    "    uint out_slot = (P.pass_id == 0u && n_wit > 1u) ? 1u : 2u;\n"
    "    if (simd_is_first() && n_tot != 0u) n_base = atomic_fetch_add_explicit(&ctl[out_slot], n_tot, memory_order_relaxed);\n"
    "    n_base = simd_broadcast_first(n_base);\n"
    "    if (push_next != 0u) out_q[n_base + n_pre] = cand_id;\n"
    "}\n"
    "\n"
    "// Stage 4 (optional, only when flags & BM_BIGINT_FLAG_BPSW): Strong Lucas Selfridge A\n"
    "// TG = 32, 16 KiB TG SRAM (only runs on the ~1% Miller-Rabin survivors!)\n"
    "inline int dev_jacobi_D(int D, device const uint *n, uint eff) {\n"
    "    int res = 1;\n"
    "    uint a = 0u;\n"
    "    if (D < 0) { if ((n[0] & 3u) == 3u) res = -res; a = (uint)(-D); }\n"
    "    else a = (uint)D;\n"
    "    if (a == 0u) return 0;\n"
    "    while ((a & 1u) == 0u) { a >>= 1; uint r8 = n[0] & 7u; if (r8 == 3u || r8 == 5u) res = -res; }\n"
    "    if (a == 1u) return res;\n"
    "    if ((a & 3u) == 3u && (n[0] & 3u) == 3u) res = -res;\n"
    "    uint b = a;\n"
    "    a = dev_mod_small(n, eff, b);\n"
    "    while (a != 0u) {\n"
    "        while ((a & 1u) == 0u) { a >>= 1; uint r8 = b & 7u; if (r8 == 3u || r8 == 5u) res = -res; }\n"
    "        uint t = a; a = b; b = t;\n"
    "        if ((a & 3u) == 3u && (b & 3u) == 3u) res = -res;\n"
    "        a %= b;\n"
    "    }\n"
    "    return (b == 1u) ? res : 0;\n"
    "}\n"
    "inline void tg_cios_mul_var(threadgroup const uint *a, threadgroup const uint *b,\n"
    "                            device const uint *m, uint minv, uint W,\n"
    "                            threadgroup uint *out, threadgroup uint *t) {\n"
    "    for (uint i = 0u; i <= W + 1u; i++) t[i] = 0u;\n"
    "    for (uint i = 0u; i < W; i++) {\n"
    "        ulong bi = (ulong)b[i], c = 0ull;\n"
    "        for (uint j = 0u; j < W; j++) { c += (ulong)a[j] * bi + (ulong)t[j]; t[j] = (uint)c; c >>= 32; }\n"
    "        c += (ulong)t[W]; t[W] = (uint)c; t[W + 1u] = (uint)(c >> 32);\n"
    "        uint q = t[0] * minv;\n"
    "        c = ((ulong)q * (ulong)m[0] + (ulong)t[0]) >> 32;\n"
    "        for (uint j = 1u; j < W; j++) { c += (ulong)q * (ulong)m[j] + (ulong)t[j]; t[j - 1u] = (uint)c; c >>= 32; }\n"
    "        c += (ulong)t[W]; t[W - 1u] = (uint)c; t[W] = t[W + 1u] + (uint)(c >> 32); t[W + 1u] = 0u;\n"
    "    }\n"
    "    bool ge = (t[W] != 0u);\n"
    "    if (!ge) {\n"
    "        ge = true;\n"
    "        for (int i = (int)W - 1; i >= 0; i--) if (t[i] != m[i]) { ge = (t[i] > m[i]); break; }\n"
    "    }\n"
    "    if (ge) {\n"
    "        ulong br = 0ull;\n"
    "        for (uint i = 0u; i < W; i++) { ulong ti = (ulong)t[i], sub = (ulong)m[i] + br; out[i] = (uint)(ti - sub); br = (ti < sub) ? 1ull : 0ull; }\n"
    "    } else {\n"
    "        for (uint i = 0u; i < W; i++) out[i] = t[i];\n"
    "    }\n"
    "}\n"
    "inline void tg_add_mod_dev(threadgroup uint *dst, threadgroup const uint *a, threadgroup const uint *b,\n"
    "                           device const uint *m, uint W) {\n"
    "    ulong c = 0ull;\n"
    "    for (uint i = 0u; i < W; i++) { c += (ulong)a[i] + (ulong)b[i]; dst[i] = (uint)c; c >>= 32; }\n"
    "    bool ge = (c != 0ull);\n"
    "    if (!ge) {\n"
    "        ge = true;\n"
    "        for (int i = (int)W - 1; i >= 0; i--) if (dst[i] != m[i]) { ge = (dst[i] > m[i]); break; }\n"
    "    }\n"
    "    if (ge) {\n"
    "        ulong br = 0ull;\n"
    "        for (uint i = 0u; i < W; i++) { ulong di = (ulong)dst[i], sub = (ulong)m[i] + br; dst[i] = (uint)(di - sub); br = (di < sub) ? 1ull : 0ull; }\n"
    "    }\n"
    "}\n"
    "kernel void bg_prime_bpsw_k(\n"
    "    device const uint *a_buf [[buffer(0)]],\n"
    "    device uchar *o_buf [[buffer(1)]],\n"
    "    device const uint *bpsw_q [[buffer(2)]],\n"
    "    device atomic_uint *ctl [[buffer(3)]],\n"
    "    constant PrimeP &P [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]]) {\n"
    "    // TG = 16 -> 16 * 8 * 36 uints = 18 KiB TG SRAM (ZERO stack spills)\n"
    "    threadgroup uint mem[16 * 288];\n"
    "    const uint q_cnt = atomic_load_explicit(&ctl[2], memory_order_relaxed);\n"
    "    uint is_p = 0u;\n"
    "    if (gid < q_cnt) {\n"
    "        const uint cid = bpsw_q[gid];\n"
    "        device const uint *m = a_buf + P.a_off + cid * P.W;\n"
    "        uint eff = P.W; while (eff > 0u && m[eff - 1u] == 0u) eff--;\n"
    "        threadgroup uint *U = mem + tid * 288u;\n"
    "        threadgroup uint *V = U + 36u;\n"
    "        threadgroup uint *Qk = U + 72u;\n"
    "        threadgroup uint *Qm = U + 108u;\n"
    "        threadgroup uint *D_arr = U + 144u;\n"
    "        threadgroup uint *T1 = U + 180u;\n"
    "        threadgroup uint *T2 = U + 216u;\n"
    "        threadgroup uint *CT = U + 252u;\n"
    "        int D_sel = 0, D_abs = 5, sign = 1;\n"
    "        bool comp = false;\n"
    "        for (int st = 0; st < 256; st++) {\n"
    "            int Ds = D_abs * sign;\n"
    "            int j = dev_jacobi_D(Ds, m, eff);\n"
    "            if (j == -1) { D_sel = Ds; break; }\n"
    "            if (j == 0 && (eff > 1u || (uint)D_abs < m[0])) { comp = true; break; }\n"
    "            if (st == 8) {\n"
    "                // Exact restoring integer square root check in TG SRAM (U=s, V=rem, T1=cand)\n"
    "                uint ns = (eff + 1u) >> 1;\n"
    "                for (uint i = 0u; i <= ns; i++) { U[i] = 0u; V[i] = 0u; }\n"
    "                uint bits = (eff - 1u) * 32u + (32u - clz(m[eff - 1u]));\n"
    "                uint sbits = (bits + 1u) >> 1;\n"
    "                for (int b = (int)sbits - 1; b >= 0; b--) {\n"
    "                    uint bp = (uint)b * 2u, w = bp >> 5, sh = bp & 31u;\n"
    "                    uint c = (w < eff) ? ((m[w] >> sh) & 3u) : 0u;\n"
    "                    for (uint i = 0u; i <= ns; i++) { uint vv = V[i]; V[i] = (vv << 2) | c; c = vv >> 30; }\n"
    "                    c = 1u;\n"
    "                    for (uint i = 0u; i < ns; i++) { uint vv = U[i]; T1[i] = (vv << 2) | c; c = vv >> 30; }\n"
    "                    T1[ns] = c;\n"
    "                    uint sc = 0u;\n"
    "                    for (uint i = 0u; i < ns; i++) { uint vv = U[i]; U[i] = (vv << 1) | sc; sc = vv >> 31; }\n"
    "                    if (tg_cmp(V, T1, ns + 1u) >= 0) {\n"
    "                        ulong br = 0ull;\n"
    "                        for (uint i = 0u; i <= ns; i++) { ulong vi = (ulong)V[i], sb = (ulong)T1[i] + br; V[i] = (uint)(vi - sb); br = (vi < sb) ? 1ull : 0ull; }\n"
    "                        U[0] |= 1u;\n"
    "                    }\n"
    "                }\n"
    "                if (tg_is_zero(V, ns + 1u)) { comp = true; break; }\n"
    "            }\n"
    "            D_abs += 2; sign = -sign;\n"
    "        }\n"
    "        if (!comp && D_sel != 0) {\n"
    "            uint minv = mont_inv32(m[0]);\n"
    "            // R mod m into U, R^2 mod m into V\n"
    "            uint mbits = (eff - 1u) * 32u + (32u - clz(m[eff - 1u]));\n"
    "            ulong br = 0ull;\n"
    "            for (uint i = 0u; i < eff; i++) { ulong sb = (ulong)m[i] + br; U[i] = (uint)(0ull - sb); br = (sb > 0ull) ? 1ull : 0ull; }\n"
    "            uint tb = mbits & 31u;\n"
    "            if (tb != 0u) U[eff - 1u] &= ((1u << tb) - 1u);\n"
    "            for (uint i = mbits; i < 32u * eff; i++) tg_add_mod_dev(U, U, U, m, eff);\n"
    "            for (uint i = 0u; i < eff; i++) V[i] = U[i];\n"
    "            for (uint i = 0u; i < 32u * eff; i++) tg_add_mod_dev(V, V, V, m, eff);\n"
    "            // Q_mont into Qm\n"
    "            int Qs = (1 - D_sel) / 4;\n"
    "            for (uint i = 0u; i < eff; i++) T1[i] = 0u;\n"
    "            if (Qs >= 0) T1[0] = (uint)Qs;\n"
    "            else {\n"
    "                ulong qb = (ulong)(uint)(-Qs);\n"
    "                ulong sb = 0ull;\n"
    "                for (uint i = 0u; i < eff; i++) { ulong mi = (ulong)m[i], sub = ((i == 0u) ? qb : 0ull) + sb; T1[i] = (uint)(mi - sub); sb = (mi < sub) ? 1ull : 0ull; }\n"
    "            }\n"
    "            tg_cios_mul_var(T1, V, m, minv, eff, Qm, CT);\n"
    "            // d = (m + 1) >> s into D_arr (eff + 1 words)\n"
    "            ulong dc = 1ull;\n"
    "            for (uint i = 0u; i < eff; i++) { dc += (ulong)m[i]; D_arr[i] = (uint)dc; dc >>= 32; }\n"
    "            D_arr[eff] = (uint)dc;\n"
    "            uint s = tg_ctz(D_arr, eff + 1u);\n"
    "            tg_shr(D_arr, eff + 1u, s);\n"
    "            uint dbits = tg_bitlen(D_arr, eff + 1u);\n"
    "            // Lucas chain: U = R, V = R, Qk = Qm\n"
    "            for (uint i = 0u; i < eff; i++) { V[i] = U[i]; Qk[i] = Qm[i]; }\n"
    "            for (int bi = (int)dbits - 2; bi >= 0; bi--) {\n"
    "                tg_cios_mul_var(U, V, m, minv, eff, U, CT);\n"
    "                tg_cios_mul_var(V, V, m, minv, eff, V, CT);\n"
    "                tg_add_mod_dev(T1, Qk, Qk, m, eff);\n"
    "                tg_sub_mod(V, T1, m, eff);\n"
    "                tg_cios_mul_var(Qk, Qk, m, minv, eff, Qk, CT);\n"
    "                if (((D_arr[(uint)bi >> 5] >> ((uint)bi & 31u)) & 1u) != 0u) {\n"
    "                    tg_add_mod_dev(T1, U, V, m, eff);\n"
    "                    tg_half_mod(T1, m, eff);\n"
    "                    // T2 = (D_sel * U + V) / 2 mod m\n"
    "                    for (uint i = 0u; i < eff; i++) { T2[i] = 0u; CT[i] = U[i]; }\n"
    "                    uint mag = (uint)(D_sel < 0 ? -D_sel : D_sel);\n"
    "                    while (mag != 0u) {\n"
    "                        if ((mag & 1u) != 0u) tg_add_mod_dev(T2, T2, CT, m, eff);\n"
    "                        mag >>= 1;\n"
    "                        if (mag != 0u) tg_add_mod_dev(CT, CT, CT, m, eff);\n"
    "                    }\n"
    "                    if (D_sel < 0 && !tg_is_zero(T2, eff)) {\n"
    "                        ulong br2 = 0ull;\n"
    "                        for (uint i = 0u; i < eff; i++) { ulong mi = (ulong)m[i], sub = (ulong)T2[i] + br2; T2[i] = (uint)(mi - sub); br2 = (mi < sub) ? 1ull : 0ull; }\n"
    "                    }\n"
    "                    tg_add_mod_dev(T2, T2, V, m, eff);\n"
    "                    tg_half_mod(T2, m, eff);\n"
    "                    for (uint i = 0u; i < eff; i++) { U[i] = T1[i]; V[i] = T2[i]; }\n"
    "                    tg_cios_mul_var(Qk, Qm, m, minv, eff, Qk, CT);\n"
    "                }\n"
    "            }\n"
    "            bool ok = tg_is_zero(U, eff) || tg_is_zero(V, eff);\n"
    "            for (uint r = 1u; r < s && !ok; r++) {\n"
    "                tg_cios_mul_var(V, V, m, minv, eff, V, CT);\n"
    "                tg_add_mod_dev(T1, Qk, Qk, m, eff);\n"
    "                tg_sub_mod(V, T1, m, eff);\n"
    "                if (tg_is_zero(V, eff)) ok = true;\n"
    "                else tg_cios_mul_var(Qk, Qk, m, minv, eff, Qk, CT);\n"
    "            }\n"
    "            if (ok) { o_buf[P.o_off + cid] = 1; is_p = 1u; }\n"
    "        }\n"
    "    }\n"
    "    uint psum = simd_sum(is_p);\n"
    "    if (simd_is_first() && psum != 0u) atomic_fetch_add_explicit(&ctl[3], psum, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// 8. Zero & Exact 8-Word (32-Byte) Summary Writer\n"
    "struct ZeroP { uint n; uint off; };\n"
    "kernel void bg_zero_u32_k(device uint *buf [[buffer(0)]], constant ZeroP &P [[buffer(1)]],\n"
    "                          uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < P.n) buf[P.off + gid] = 0u;\n"
    "}\n"
    "struct SumP {\n"
    "    uint items; uint limbs; uint status_from_ctl0; uint event_val;\n"
    "    uint event_from_ctl; uint event_slot; uint sum_off; uint has_sum;\n"
    "};\n"
    "kernel void bg_write_summary_k(\n"
    "    device const uint *ctl [[buffer(0)]],\n"
    "    device uint *sum_out [[buffer(1)]],\n"
    "    device uint *sh_stat [[buffer(2)]],\n"
    "    constant SumP &P [[buffer(3)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint st = (P.status_from_ctl0 != 0u) ? ctl[0] : 0u;\n"
    "    uint ev = (P.event_from_ctl != 0u) ? ctl[P.event_slot] : P.event_val;\n"
    "    sh_stat[0] = P.items; sh_stat[1] = P.limbs; sh_stat[2] = st; sh_stat[3] = ev;\n"
    "    sh_stat[4] = 0u; sh_stat[5] = 0u; sh_stat[6] = 0u; sh_stat[7] = 0u;\n"
    "    if (P.has_sum != 0u) {\n"
    "        for (uint i = 0u; i < 8u; i++) sum_out[P.sum_off + i] = sh_stat[i];\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary, Pipelines, & Precomputed Twiddle Buffers
// ---------------------------------------------------------------------------

enum {
    K_NTT_SMALL = 0,
    K_NTT_UNPACK,
    K_NTT_TRANS,
    K_NTT_COL,
    K_NTT_ROW_FUSED,
    K_CRT_BATCH,
    K_CRT_P1,
    K_CRT_P2,
    K_CRT_P3,
    K_MUL_SB,
    K_FIND_TOP,
    K_SHIFT_CTL,
    K_INIT_INV2,
    K_INIT_INVSQRT2,
    K_CHK_TGT,
    K_CHK_LO,
    K_CMP_LIMBS,
    K_ADDSUB_P1,
    K_ADDSUB_P2,
    K_ADDSUB_P3,
    K_COPY_PAD,
    K_DIV_WINDOW,
    K_DIV_KNUTH,
    K_ISQRT_SMALL,
    K_MODEXP_512,
    K_MODEXP_1024,
    K_MODEXP_2048,
    K_MODEXP_4096,
    K_GCD_W8,
    K_GCD_W16,
    K_GCD_EXT,
    K_PRIME_TRIAL,
    K_PRIME_ARGS,
    K_PRIME_MR_W4,
    K_PRIME_MR_SG,
    K_PRIME_BPSW,
    K_ZERO_U32,
    K_WRITE_SUM,
    K_NUM
};

static const char *const kBgKernelNames[K_NUM] = {
    "bg_ntt_small_conv",
    "bg_ntt_unpack_transpose",
    "bg_ntt_transpose",
    "bg_ntt_col_step",
    "bg_ntt_row_fused",
    "bg_crt_batch_small",
    "bg_crt_pass1",
    "bg_crt_pass2",
    "bg_crt_pass3",
    "bg_mul_schoolbook_k",
    "bg_find_top_k",
    "bg_shift_bits_ctl",
    "bg_init_inv2_k",
    "bg_init_invsqrt2_k",
    "bg_check_target_k",
    "bg_check_any_lo_k",
    "bg_cmp_limbs_k",
    "bg_addsub_pass1",
    "bg_addsub_pass2",
    "bg_addsub_pass3",
    "bg_copy_pad_k",
    "bg_div_build_window_k",
    "bg_divrem_knuth_small",
    "bg_isqrt_small_k",
    "bg_modexp_512_k",
    "bg_modexp_1024_k",
    "bg_modexp_2048_k",
    "bg_modexp_4096_k",
    "bg_gcd_w8_tg_k",
    "bg_gcd_w16_tg_k",
    "bg_gcd_ext_tg_k",
    "bg_prime_trial_k",
    "bg_prime_make_args_k",
    "bg_prime_mr_w4_k",
    "bg_prime_mr_sg_k",
    "bg_prime_bpsw_k",
    "bg_zero_u32_k",
    "bg_write_summary_k",
};

typedef struct bg_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_NUM];
    id<MTLBuffer> tw_fwd[3];
    id<MTLBuffer> tw_inv[3];
    id<MTLBuffer> pow2_fwd[3];
    id<MTLBuffer> pow2_inv[3];
    struct bg_gpu_cache *next;
} bg_gpu_cache;

static pthread_mutex_t g_bg_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static bg_gpu_cache *g_bg_cache_head = NULL;

static void free_bg_gpu_cache(bg_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_NUM; i++) c->pso[i] = nil;
    for (int p = 0; p < 3; p++) {
        c->tw_fwd[p] = nil;
        c->tw_inv[p] = nil;
        c->pow2_fwd[p] = nil;
        c->pow2_inv[p] = nil;
    }
    c->lib = nil;
    c->dev = nil;
    free(c);
}

static int build_twiddle_bufs(bg_gpu_cache *c)
{
    const size_t tw_bytes = (size_t)BG_NTT_MAX_LOCAL * 2u * sizeof(uint32_t);
    const size_t p2_bytes = 26u * 25u * 2u * sizeof(uint32_t);
    for (int pi = 0; pi < 3; pi++) {
        c->tw_fwd[pi] =
            [c->dev newBufferWithLength:tw_bytes
                                options:MTLResourceStorageModeShared];
        c->tw_inv[pi] =
            [c->dev newBufferWithLength:tw_bytes
                                options:MTLResourceStorageModeShared];
        c->pow2_fwd[pi] =
            [c->dev newBufferWithLength:p2_bytes
                                options:MTLResourceStorageModeShared];
        c->pow2_inv[pi] =
            [c->dev newBufferWithLength:p2_bytes
                                options:MTLResourceStorageModeShared];
        if (c->tw_fwd[pi] == nil || c->tw_inv[pi] == nil ||
            c->pow2_fwd[pi] == nil || c->pow2_inv[pi] == nil) {
            return 0;
        }
        uint32_t *tf = (uint32_t *)c->tw_fwd[pi].contents;
        uint32_t *ti = (uint32_t *)c->tw_inv[pi].contents;
        uint32_t *pf = (uint32_t *)c->pow2_fwd[pi].contents;
        uint32_t *pv = (uint32_t *)c->pow2_inv[pi].contents;
        memset(tf, 0, tw_bytes);
        memset(ti, 0, tw_bytes);
        memset(pf, 0, p2_bytes);
        memset(pv, 0, p2_bytes);
        const uint32_t p = kGpuNttP[pi];
        const uint32_t g = kGpuNttG[pi];
        for (uint32_t len = 2u; len <= BG_NTT_MAX_LOCAL; len <<= 1) {
            const uint32_t hsz = len >> 1;
            const uint32_t wlf = gpu_pow_mod(g, (p - 1u) / len, p);
            const uint32_t wli = gpu_pow_mod(wlf, p - 2u, p);
            uint32_t wf = 1u, wi = 1u;
            for (uint32_t j = 0u; j < hsz; j++) {
                const uint32_t idx = (hsz + j) * 2u;
                tf[idx] = wf;
                tf[idx + 1u] = gpu_shoup(wf, p);
                ti[idx] = wi;
                ti[idx + 1u] = gpu_shoup(wi, p);
                wf = (uint32_t)(((uint64_t)wf * wlf) % p);
                wi = (uint32_t)(((uint64_t)wi * wli) % p);
            }
        }
        for (uint32_t lg = 1u; lg <= 25u; lg++) {
            const uint32_t N = 1u << lg;
            uint32_t wf = gpu_pow_mod(g, (p - 1u) / N, p);
            uint32_t wi = gpu_pow_mod(wf, p - 2u, p);
            for (uint32_t k = 0u; k < 25u; k++) {
                const uint32_t idx = (lg * 25u + k) * 2u;
                pf[idx] = wf;
                pf[idx + 1u] = gpu_shoup(wf, p);
                pv[idx] = wi;
                pv[idx + 1u] = gpu_shoup(wi, p);
                wf = (uint32_t)(((uint64_t)wf * wf) % p);
                wi = (uint32_t)(((uint64_t)wi * wi) % p);
            }
        }
    }
    return 1;
}

static bg_gpu_cache *get_bg_gpu_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_bg_cache_lock);
    for (bg_gpu_cache *c = g_bg_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_bg_cache_lock);
            return c;
        }
    }
    NSMutableString *src = [[NSMutableString alloc] init];
    [src appendFormat:@"%s%s%s%s", kBigIntMslPart1, kBigIntMslPart1B,
                      kBigIntMslPart2A, kBigIntMslPart2B];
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
        pthread_mutex_unlock(&g_bg_cache_lock);
        return NULL;
    }
    bg_gpu_cache *c = (bg_gpu_cache *)calloc(1u, sizeof(bg_gpu_cache));
    if (c == NULL) {
        set_msg(msg, msz, "out of memory allocating BigInt GPU cache");
        pthread_mutex_unlock(&g_bg_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    if (!build_twiddle_bufs(c)) {
        free_bg_gpu_cache(c);
        set_msg(msg, msz, "failed to allocate NTT twiddle constant buffers");
        pthread_mutex_unlock(&g_bg_cache_lock);
        return NULL;
    }
    c->next = g_bg_cache_head;
    g_bg_cache_head = c;
    pthread_mutex_unlock(&g_bg_cache_lock);
    return c;
}

static id<MTLComputePipelineState> bg_pso(bg_gpu_cache *c, int k)
{
    pthread_mutex_lock(&g_bg_cache_lock);
    id<MTLComputePipelineState> pso = c->pso[k];
    if (pso == nil) {
        id<MTLFunction> fn = [c->lib newFunctionWithName:@(kBgKernelNames[k])];
        if (fn != nil) {
            NSError *err = nil;
            pso = [c->dev newComputePipelineStateWithFunction:fn error:&err];
            c->pso[k] = pso;
        }
    }
    pthread_mutex_unlock(&g_bg_cache_lock);
    return pso;
}

static inline int pso_fits(bg_gpu_cache *c, int k, uint32_t tg)
{
    id<MTLComputePipelineState> pso = bg_pso(c, k);
    return pso != nil && pso.maxTotalThreadsPerThreadgroup >= tg &&
           pso.threadExecutionWidth == 32u;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

enum {
    SC_Z0 = 0,
    SC_Z1,
    SC_Z2,
    SC_TA,
    SC_TB,
    SC_BA,
    SC_BB,
    SC_BLK,
    SC_CIN,
    SC_CTL,
    SC_ARGS,
    SC_DIV_A,
    SC_DIV_B,
    SC_DIV_X,
    SC_DIV_XN,
    SC_DIV_W,
    SC_DIV_T,
    SC_DIV_S,
    SC_DIV_D,
    SC_DIV_REM,
    SC_DIV_QC,
    SC_SURV1,
    SC_SURV2,
    SC_BPSW,
    SC_PRIV_COUNT
};

enum { SH_STAT = 0, SH_Z2 = 1, SH_COUNT = 2 };

typedef struct bg_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} bg_need;

@interface BmBgScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmBgScratch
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

static int sc_prepare(BmBgScratch *sc, id<MTLDevice> dev, const bg_need *need)
{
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

@interface BmBgScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmBgScratch *> *_slots;
}
- (BmBgScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmBgScratch *)sc;
@end

@implementation BmBgScratchPool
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
- (BmBgScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmBgScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmBgScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmBgScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0ull;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmBgScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    [_slots addObject:sc];
    NSUInteger i = 0u;
    while (_slots.count > BG_POOL_KEEP && i < _slots.count) {
        BmBgScratch *cand = _slots[i];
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
    HOP_MUL_BATCH = 0,
    HOP_MODEXP = 1,
    HOP_GCD = 2,
    HOP_PRIME = 3,
    HOP_MUL_LARGE = 4,
    HOP_COUNT = 5
};

typedef struct bg_hetero_state {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    // For HOP_MUL_LARGE (3-prime split vs pure GPU)
    double split_wall_ns;
    double gpu_wall_ns;
    uint32_t use_gpu_only;
} bg_hetero_state;

struct bm_gpu_bigint {
    bm_bigint_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    bg_gpu_cache *cache;
    BmBgScratch *sync_scratch;
    BmBgScratchPool *encode_pool;
    float user_split_frac;
    bg_hetero_state hetero[HOP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_bigint *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + BG_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_bigint *eng,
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

static void bg_update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * BG_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = BG_HETERO_RATE_ALPHA * cur +
                (1.0 - BG_HETERO_RATE_ALPHA) * (*slot);
    }
}

static void bg_update_launch(double *slot, uint64_t ns)
{
    if (ns > BG_HETERO_OH_CAP_NS) ns = BG_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_bigint *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const bg_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < BG_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_bigint *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    bg_hetero_state *tr = &eng->hetero[op];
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
                tr->gpu_frac = BG_HETERO_MIN_FRAC;
                return BG_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < BG_HETERO_MIN_FRAC) f = BG_HETERO_MIN_FRAC;
        if (f > BG_HETERO_MAX_FRAC) f = BG_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= BG_HETERO_HYSTERESIS) tr->gpu_frac = f;
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static void hetero_record(bm_gpu_bigint *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    bg_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        bg_update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        bg_update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) bg_update_launch(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = ((tr->calls & (BG_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
}

static void hetero_tick_cpu_fallback(bm_gpu_bigint *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return;
    bg_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->recal = ((tr->calls & (BG_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
}

// The schoolbook window is one multiply per item on the thread pool: with many
// small items the pool dispatch, not the arithmetic, is what the call pays for.
static int schoolbook_prefers_cpu(uint32_t n_a, uint32_t n_b, uint32_t batch)
{
    if (batch <= BG_AUTO_SCHOOLBOOK_MAX_ITEMS) {
        return 1;
    }
    const uint64_t item = (uint64_t)n_a * (uint64_t)n_b;
    return item >= BG_AUTO_SCHOOLBOOK_BIG_ITEM &&
           batch <= BG_AUTO_SCHOOLBOOK_MAX_ITEMS_BIG;
}

// 1 when AUTO should run mul_u32 on the CPU instead of the GPU. Keyed on the
// smaller operand (the CPU engine trims to it), on the total limb count (the old
// cut) and on the shape of a symmetric product in the CPU's local-NTT band.
static int mul_auto_prefers_cpu(uint32_t n_a, uint32_t n_b, uint32_t batch)
{
    const uint32_t min_n = n_a < n_b ? n_a : n_b;
    const uint32_t max_n = n_a < n_b ? n_b : n_a;
    const uint64_t n_out = (uint64_t)n_a + (uint64_t)n_b;
    if (min_n <= BG_AUTO_SCHOOLBOOK_MAX_MIN ||
        n_out <= BG_AUTO_SCHOOLBOOK_MAX_N_OUT) {
        return schoolbook_prefers_cpu(n_a, n_b, batch);
    }
    if ((uint64_t)batch * n_out < BG_AUTO_SUM_WORK) {
        return 1;
    }
    if ((uint64_t)min_n * BG_AUTO_SYMMETRY < (uint64_t)max_n) {
        return 0;
    }
    if (n_out > (uint64_t)BG_NTT_MAX_LOCAL) {
        return 0;
    }
    if (batch > BG_AUTO_BAND_MAX_BATCH) {
        return 0;
    }
    if ((uint64_t)min_n * (uint64_t)max_n < BG_AUTO_BAND_MIN_ITEM) {
        return 0;
    }
    uint64_t prod = 0ull;
    if (mul_u64_ovf((uint64_t)batch * (uint64_t)n_a, (uint64_t)n_b, &prod)) {
        return 0;
    }
    return prod < BG_AUTO_MAX_CPU_PROD;
}

static bm_bigint_mode resolve_mode(bm_gpu_bigint *eng, int any_priv,
                                   uint64_t work, uint64_t min_gpu_work)
{
    if (eng->mode == BM_BIGINT_CPU) return BM_BIGINT_CPU;
    if (eng->mode == BM_BIGINT_GPU) return BM_BIGINT_GPU;
    if (eng->mode == BM_BIGINT_HETERO) return BM_BIGINT_HETERO;
    if (any_priv) return BM_BIGINT_GPU;
    if (work < min_gpu_work) return BM_BIGINT_CPU;
    return BM_BIGINT_GPU;
}

bm_status bm_gpu_bigint_create(void *device, void *queue, bm_bigint_mode mode,
                               bm_gpu_bigint **out, char *message,
                               size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_bigint_create args");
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
        bg_gpu_cache *cache = get_bg_gpu_cache(dev, message, message_size);
        if (cache == NULL) return BM_ERR_METAL;
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmBgScratch *sync_sc = [[BmBgScratch alloc] init];
        BmBgScratchPool *pool = [[BmBgScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_bigint *eng = (bm_gpu_bigint *)calloc(1u, sizeof(bm_gpu_bigint));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->cache = cache;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_bigint_free(bm_gpu_bigint *ctx)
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

bm_status bm_gpu_bigint_set_split(bm_gpu_bigint *ctx, float gpu_frac)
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

typedef struct BgNttSmallP {
    uint32_t n_a, n_b, N, batch;
    uint32_t p, pinv, scale, scale_s;
    uint32_t is_sq, a_off_w, b_off_w, pad;
} BgNttSmallP;

typedef struct BgNttUnpackP {
    uint32_t n_in, R, C, p, in_off_w, pad;
} BgNttUnpackP;

typedef struct BgNttTransP {
    uint32_t rows, cols;
} BgNttTransP;

typedef struct BgNttColP {
    uint32_t R, C, lg_r, p, pinv, scale, scale_s, is_inv;
} BgNttColP;

typedef struct BgNttRowFusedP {
    uint32_t R, C, lg_r, p, pinv, scale, scale_s, is_sq;
} BgNttRowFusedP;

typedef struct BgCrtBatchP {
    uint32_t n_out, N, batch, out_off_w;
} BgCrtBatchP;

typedef struct BgCrtLargeP {
    uint32_t n_out, n_blocks, out_off_w, pad;
} BgCrtLargeP;

typedef struct BgMulSmallP {
    uint32_t n_a, n_b, batch, a_off, b_off, o_off;
} BgMulSmallP;

typedef struct BgTopP {
    uint32_t n, m, off_w, mode;
} BgTopP;

typedef struct BgShiftCtlP {
    uint32_t n_src, n_dst, src_off, dst_off;
    uint32_t dir, mult, skip_nz_ctl0, extra_shr1;
} BgShiftCtlP;

typedef struct BgInitP {
    uint32_t m, pad;
} BgInitP;

typedef struct BgChkTgtP {
    uint32_t t_len, tgt, sh1, pad;
} BgChkTgtP;

typedef struct BgChkLoP {
    uint32_t d_len, sh2, extra_bit1, pad;
} BgChkLoP;

typedef struct BgCmpP {
    uint32_t n_a, n_b, a_off, b_off, b_mode, pad;
} BgCmpP;

typedef struct BgAddSubP {
    uint32_t n_dst, n_a, n_b, n_blocks;
    uint32_t dst_off, a_off, b_off, a_shl_w;
    uint32_t op, tgt, gate_mode, gate_slot;
    uint32_t gate_val, skip_ctl0, pad0, pad1;
} BgAddSubP;

typedef struct BgCopyP {
    uint32_t n, src_off, dst_off, src_len;
} BgCopyP;

typedef struct BgWindowP {
    uint32_t m, a_off, a_len, c_idx, is_top, pad;
} BgWindowP;

typedef struct BgDivSmallP {
    uint32_t n_a, n_b, a_off, b_off, q_off, r_off;
} BgDivSmallP;

typedef struct BgIsqrtSmallP {
    uint32_t n_a, n_s, a_off, s_off, r_off, has_r;
} BgIsqrtSmallP;

typedef struct BgModExpP {
    uint32_t batch, n_limbs, a_off, e_off, m_off, o_off;
} BgModExpP;

typedef struct BgGcdP {
    uint32_t batch, W, a_off, b_off, g_off, inv_off, has_inv, pad;
} BgGcdP;

typedef struct BgPrimeP {
    uint32_t batch, W, witnesses, flags;
    uint32_t a_off, o_off, pass_id, sg_width;
} BgPrimeP;

typedef struct BgMakeArgsP {
    uint32_t ctl_slot, items_per_tg, arg_slot, pad;
} BgMakeArgsP;

typedef struct BgZeroP {
    uint32_t n, off;
} BgZeroP;

typedef struct BgSumP {
    uint32_t items, limbs, status_from_ctl0, event_val;
    uint32_t event_from_ctl, event_slot, sum_off, has_sum;
} BgSumP;

// ---------------------------------------------------------------------------
// Internal Single-CB Metal Encoders
// ---------------------------------------------------------------------------

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                         id<MTLBuffer> buf, uint32_t off_w, uint32_t n)
{
    if (n == 0u) return;
    BgZeroP p = {n, off_w};
    const uint32_t tg = n < 256u ? n : 256u;
    [enc setComputePipelineState:bg_pso(c, K_ZERO_U32)];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBytes:&p length:sizeof p atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, tg), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static void enc_write_summary(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                              id<MTLBuffer> ctl, id<MTLBuffer> sum_buf,
                              uint32_t sum_off_w, id<MTLBuffer> sh_stat,
                              uint32_t items, uint32_t limbs,
                              uint32_t status_from_ctl0, uint32_t event_val,
                              uint32_t event_from_ctl, uint32_t event_slot,
                              uint32_t has_sum)
{
    BgSumP p = {items,      limbs,          status_from_ctl0, event_val,
                event_from_ctl, event_slot, sum_off_w,        has_sum};
    [enc setComputePipelineState:bg_pso(c, K_WRITE_SUM)];
    [enc setBuffer:ctl offset:0 atIndex:0];
    [enc setBuffer:(has_sum != 0u ? sum_buf : sh_stat) offset:0 atIndex:1];
    [enc setBuffer:sh_stat offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

static void enc_copy_pad(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                         id<MTLBuffer> src, uint32_t src_off, uint32_t src_len,
                         id<MTLBuffer> dst, uint32_t dst_off, uint32_t n)
{
    if (n == 0u) return;
    BgCopyP p = {n, src_off, dst_off, src_len};
    const uint32_t tg = n < 256u ? n : 256u;
    [enc setComputePipelineState:bg_pso(c, K_COPY_PAD)];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, tg), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static void enc_shift_ctl(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                          id<MTLBuffer> src, uint32_t src_off, uint32_t n_src,
                          id<MTLBuffer> dst, uint32_t dst_off, uint32_t n_dst,
                          id<MTLBuffer> ctl, uint32_t dir, uint32_t mult,
                          uint32_t skip_nz_ctl0, uint32_t extra_shr1)
{
    if (n_dst == 0u) return;
    BgShiftCtlP p = {n_src, n_dst, src_off,      dst_off,
                     dir,   mult,  skip_nz_ctl0, extra_shr1};
    const uint32_t tg = n_dst < 256u ? n_dst : 256u;
    [enc setComputePipelineState:bg_pso(c, K_SHIFT_CTL)];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBuffer:ctl offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_dst, tg), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static void enc_addsub(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                       BmBgScratch *sc, id<MTLBuffer> a, uint32_t a_off,
                       uint32_t n_a, id<MTLBuffer> b, uint32_t b_off,
                       uint32_t n_b, id<MTLBuffer> dst, uint32_t dst_off,
                       uint32_t n_dst, uint32_t a_shl_w, uint32_t op,
                       uint32_t tgt, uint32_t gate_mode, uint32_t gate_slot,
                       uint32_t gate_val, uint32_t skip_ctl0)
{
    if (n_dst == 0u) return;
    const uint32_t n_blocks = div_up(n_dst, 1024u);
    BgAddSubP p = {n_dst,    n_a,       n_b,       n_blocks, dst_off, a_off,
                   b_off,    a_shl_w,   op,        tgt,      gate_mode,
                   gate_slot, gate_val, skip_ctl0, 0u,       0u};
    id<MTLBuffer> b_bind = (b != nil) ? b : a;
    [enc setComputePipelineState:bg_pso(c, K_ADDSUB_P1)];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b_bind offset:0 atIndex:1];
    [enc setBuffer:dst offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_BLK] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (n_blocks > 1u) {
        [enc setComputePipelineState:bg_pso(c, K_ADDSUB_P2)];
        [enc setBuffer:sc->_priv[SC_BLK] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_CIN] offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        [enc setComputePipelineState:bg_pso(c, K_ADDSUB_P3)];
        [enc setBuffer:dst offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_CIN] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void enc_ntt_prime_large(id<MTLComputeCommandEncoder> enc,
                                bg_gpu_cache *c, BmBgScratch *sc,
                                id<MTLBuffer> a, uint32_t a_off_w, uint32_t n_a,
                                id<MTLBuffer> b, uint32_t b_off_w, uint32_t n_b,
                                id<MTLBuffer> dst_z, uint32_t N, int pi,
                                int is_sq)
{
    uint32_t R = 0u, C = 0u;
    bm_bigint_ntt_factor(N, &R, &C);
    const uint32_t lg_r = log2_u32(R);
    const uint32_t lg_n = log2_u32(N);
    const size_t p2_off = (size_t)lg_n * 25u * 2u * sizeof(uint32_t);
    const uint32_t p = kGpuNttP[pi];
    const uint32_t pinv = kGpuNttPinvNeg[pi];
    const uint32_t scale_row =
        (uint32_t)(((uint64_t)kGpuNttR[pi] *
                    (uint64_t)gpu_pow_mod(C, p - 2u, p)) %
                   (uint64_t)p);
    const uint32_t scale_col = gpu_pow_mod(R, p - 2u, p);

    // 1. Unpack+transpose A (R x C -> C x R into SC_TA)
    {
        BgNttUnpackP up = {n_a, R, C, p, a_off_w, 0u};
        [enc setComputePipelineState:bg_pso(c, K_NTT_UNPACK)];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_TA] offset:0 atIndex:1];
        [enc setBytes:&up length:sizeof up atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(C, 32u), div_up(R, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
    // 2. Column DIF + twiddle on SC_TA
    {
        BgNttColP cp = {R, C, lg_r, p, pinv, 1u, gpu_shoup(1u, p), 0u};
        [enc setComputePipelineState:bg_pso(c, K_NTT_COL)];
        [enc setBuffer:sc->_priv[SC_TA] offset:0 atIndex:0];
        [enc setBuffer:c->tw_fwd[pi] offset:0 atIndex:1];
        [enc setBuffer:c->pow2_fwd[pi] offset:p2_off atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(C, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 3. Transpose SC_TA (C x R) -> SC_BA (R x C)
    {
        BgNttTransP tp = {C, R};
        [enc setComputePipelineState:bg_pso(c, K_NTT_TRANS)];
        [enc setBuffer:sc->_priv[SC_TA] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_BA] offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof tp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(R, 32u), div_up(C, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
    if (!is_sq) {
        BgNttUnpackP up = {n_b, R, C, p, b_off_w, 0u};
        [enc setComputePipelineState:bg_pso(c, K_NTT_UNPACK)];
        [enc setBuffer:b offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_TB] offset:0 atIndex:1];
        [enc setBytes:&up length:sizeof up atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(C, 32u), div_up(R, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        BgNttColP cp = {R, C, lg_r, p, pinv, 1u, gpu_shoup(1u, p), 0u};
        [enc setComputePipelineState:bg_pso(c, K_NTT_COL)];
        [enc setBuffer:sc->_priv[SC_TB] offset:0 atIndex:0];
        [enc setBuffer:c->tw_fwd[pi] offset:0 atIndex:1];
        [enc setBuffer:c->pow2_fwd[pi] offset:p2_off atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(C, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        BgNttTransP tp = {C, R};
        [enc setComputePipelineState:bg_pso(c, K_NTT_TRANS)];
        [enc setBuffer:sc->_priv[SC_TB] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_BB] offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof tp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(R, 32u), div_up(C, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
    // 4. Fused Row DIF + Pointwise + Row DIT + Inv Twiddle (SC_BA in-place)
    {
        BgNttRowFusedP rp = {R,
                             C,
                             lg_r,
                             p,
                             pinv,
                             scale_row,
                             gpu_shoup(scale_row, p),
                             is_sq ? 1u : 0u};
        [enc setComputePipelineState:bg_pso(c, K_NTT_ROW_FUSED)];
        [enc setBuffer:sc->_priv[SC_BA] offset:0 atIndex:0];
        [enc setBuffer:(is_sq ? sc->_priv[SC_BA] : sc->_priv[SC_BB])
                offset:0
               atIndex:1];
        [enc setBuffer:c->tw_fwd[pi] offset:0 atIndex:2];
        [enc setBuffer:c->tw_inv[pi] offset:0 atIndex:3];
        [enc setBuffer:c->pow2_inv[pi] offset:p2_off atIndex:4];
        [enc setBytes:&rp length:sizeof rp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(R, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 5. Transpose SC_BA (R x C) -> SC_TA (C x R)
    {
        BgNttTransP tp = {R, C};
        [enc setComputePipelineState:bg_pso(c, K_NTT_TRANS)];
        [enc setBuffer:sc->_priv[SC_BA] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_TA] offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof tp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(C, 32u), div_up(R, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
    // 6. Column DIT + scale_col on SC_TA
    {
        BgNttColP cp = {R,        C,         lg_r,
                        p,        pinv,      scale_col,
                        gpu_shoup(scale_col, p), 1u};
        [enc setComputePipelineState:bg_pso(c, K_NTT_COL)];
        [enc setBuffer:sc->_priv[SC_TA] offset:0 atIndex:0];
        [enc setBuffer:c->tw_inv[pi] offset:0 atIndex:1];
        [enc setBuffer:c->pow2_inv[pi] offset:p2_off atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(C, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 7. Transpose SC_TA (C x R) -> dst_z (R x C)
    {
        BgNttTransP tp = {C, R};
        [enc setComputePipelineState:bg_pso(c, K_NTT_TRANS)];
        [enc setBuffer:sc->_priv[SC_TA] offset:0 atIndex:0];
        [enc setBuffer:dst_z offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof tp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(R, 32u), div_up(C, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
}

static void enc_crt_large(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                          BmBgScratch *sc, id<MTLBuffer> z0, id<MTLBuffer> z1,
                          id<MTLBuffer> z2, id<MTLBuffer> out,
                          uint32_t out_off_w, uint32_t n_out)
{
    const uint32_t n_blocks = div_up(n_out, 1024u);
    BgCrtLargeP p = {n_out, n_blocks, out_off_w, 0u};
    [enc setComputePipelineState:bg_pso(c, K_CRT_P1)];
    [enc setBuffer:z0 offset:0 atIndex:0];
    [enc setBuffer:z1 offset:0 atIndex:1];
    [enc setBuffer:z2 offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_BLK] offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (n_blocks > 1u) {
        [enc setComputePipelineState:bg_pso(c, K_CRT_P2)];
        [enc setBuffer:sc->_priv[SC_BLK] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_CIN] offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        [enc setComputePipelineState:bg_pso(c, K_CRT_P3)];
        [enc setBuffer:out offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_CIN] offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void mul_scratch_need(bg_need *need, uint32_t n_a, uint32_t n_b,
                             uint32_t batch, int is_sq, int hetero_3p)
{
    const uint32_t n_out = n_a + n_b;
    need->priv[SC_CTL] =
        need->priv[SC_CTL] < 64u ? 64u : need->priv[SC_CTL];
    need->sh[SH_STAT] =
        need->sh[SH_STAT] < BG_SUM_BYTES ? BG_SUM_BYTES : need->sh[SH_STAT];
    if (n_out <= 64u) return;
    const uint32_t N = next_pow2_u32(n_out);
    if (N <= BG_NTT_MAX_LOCAL) {
        const size_t zb = (size_t)batch * (size_t)N * sizeof(uint32_t);
        if (need->priv[SC_Z0] < zb) need->priv[SC_Z0] = zb;
        if (need->priv[SC_Z1] < zb) need->priv[SC_Z1] = zb;
        if (need->priv[SC_Z2] < zb) need->priv[SC_Z2] = zb;
        if (batch == 1u && n_out > 256u) {
            const uint32_t nb = div_up(n_out, 1024u);
            const size_t blkb = (size_t)nb * 24u;
            const size_t cinb = (size_t)nb * sizeof(uint64_t);
            if (need->priv[SC_BLK] < blkb) need->priv[SC_BLK] = blkb;
            if (need->priv[SC_CIN] < cinb) need->priv[SC_CIN] = cinb;
        }
    } else {
        const size_t zb = (size_t)N * sizeof(uint32_t);
        if (need->priv[SC_Z0] < zb) need->priv[SC_Z0] = zb;
        if (need->priv[SC_Z1] < zb) need->priv[SC_Z1] = zb;
        if (hetero_3p) {
            if (need->sh[SH_Z2] < zb) need->sh[SH_Z2] = zb;
        } else {
            if (need->priv[SC_Z2] < zb) need->priv[SC_Z2] = zb;
        }
        if (need->priv[SC_TA] < zb) need->priv[SC_TA] = zb;
        if (need->priv[SC_BA] < zb) need->priv[SC_BA] = zb;
        if (!is_sq) {
            if (need->priv[SC_TB] < zb) need->priv[SC_TB] = zb;
            if (need->priv[SC_BB] < zb) need->priv[SC_BB] = zb;
        }
        const uint32_t nb = div_up(n_out, 1024u);
        const size_t blkb = (size_t)nb * 24u;
        const size_t cinb = (size_t)nb * sizeof(uint64_t);
        if (need->priv[SC_BLK] < blkb) need->priv[SC_BLK] = blkb;
        if (need->priv[SC_CIN] < cinb) need->priv[SC_CIN] = cinb;
    }
}

static void enc_mul_into(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                         BmBgScratch *sc, id<MTLBuffer> a, uint32_t a_off_w,
                         uint32_t n_a, id<MTLBuffer> b, uint32_t b_off_w,
                         uint32_t n_b, id<MTLBuffer> out, uint32_t out_off_w,
                         uint32_t batch, int is_sq, uint32_t *ntt_n_out)
{
    const uint32_t n_out = n_a + n_b;
    if (n_out <= 64u) {
        if (ntt_n_out != NULL) *ntt_n_out = 0u;
        BgMulSmallP p = {n_a, n_b, batch, a_off_w, b_off_w, out_off_w};
        const uint32_t tg = batch < 64u ? batch : 64u;
        [enc setComputePipelineState:bg_pso(c, K_MUL_SB)];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(batch, tg), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        return;
    }
    const uint32_t N = next_pow2_u32(n_out);
    if (ntt_n_out != NULL) *ntt_n_out = N;
    if (N <= BG_NTT_MAX_LOCAL) {
        id<MTLBuffer> zs[3] = {sc->_priv[SC_Z0], sc->_priv[SC_Z1],
                               sc->_priv[SC_Z2]};
        for (int pi = 0; pi < 3; pi++) {
            const uint32_t p = kGpuNttP[pi];
            const uint32_t scale =
                (uint32_t)(((uint64_t)kGpuNttR[pi] *
                            (uint64_t)gpu_pow_mod(N, p - 2u, p)) %
                           (uint64_t)p);
            BgNttSmallP sp = {n_a,
                              n_b,
                              N,
                              batch,
                              p,
                              kGpuNttPinvNeg[pi],
                              scale,
                              gpu_shoup(scale, p),
                              is_sq ? 1u : 0u,
                              a_off_w,
                              b_off_w,
                              0u};
            [enc setComputePipelineState:bg_pso(c, K_NTT_SMALL)];
            [enc setBuffer:a offset:0 atIndex:0];
            [enc setBuffer:b offset:0 atIndex:1];
            [enc setBuffer:zs[pi] offset:0 atIndex:2];
            [enc setBuffer:c->tw_fwd[pi] offset:0 atIndex:3];
            [enc setBuffer:c->tw_inv[pi] offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof sp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (batch == 1u && n_out > 256u) {
            enc_crt_large(enc, c, sc, zs[0], zs[1], zs[2], out, out_off_w,
                          n_out);
        } else {
            BgCrtBatchP cp = {n_out, N, batch, out_off_w};
            const uint32_t tg = batch < 64u ? batch : 64u;
            [enc setComputePipelineState:bg_pso(c, K_CRT_BATCH)];
            [enc setBuffer:zs[0] offset:0 atIndex:0];
            [enc setBuffer:zs[1] offset:0 atIndex:1];
            [enc setBuffer:zs[2] offset:0 atIndex:2];
            [enc setBuffer:out offset:0 atIndex:3];
            [enc setBytes:&cp length:sizeof cp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(batch, tg), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        return;
    }
    id<MTLBuffer> zs[3] = {sc->_priv[SC_Z0], sc->_priv[SC_Z1],
                           sc->_priv[SC_Z2]};
    for (uint32_t bi = 0u; bi < batch; bi++) {
        for (int pi = 0; pi < 3; pi++) {
            enc_ntt_prime_large(enc, c, sc, a, a_off_w + bi * n_a, n_a, b,
                                b_off_w + bi * n_b, n_b, zs[pi], N, pi, is_sq);
        }
        enc_crt_large(enc, c, sc, zs[0], zs[1], zs[2], out,
                      out_off_w + bi * n_out, n_out);
    }
}

static uint32_t divrem_m_for(uint32_t n_a, uint32_t n_b)
{
    uint32_t m = n_b;
    const uint32_t min_m = (n_a + 15u) / 16u;
    if (m < min_m) m = min_m;
    if (m < 2u) m = 2u;
    return m;
}

static void divrem_scratch_need(bg_need *need, uint32_t n_a, uint32_t n_b)
{
    need->priv[SC_CTL] = 64u;
    need->sh[SH_STAT] = BG_SUM_BYTES;
    if (n_a <= 128u && n_b <= 64u) return;
    const uint32_t m = divrem_m_for(n_a, n_b);
    const uint32_t a_len = n_a + m;
    need->priv[SC_DIV_A] = (size_t)(a_len + 4u) * 4u;
    need->priv[SC_DIV_B] = (size_t)(m + 4u) * 4u;
    need->priv[SC_DIV_X] = (size_t)(m + 4u) * 4u;
    need->priv[SC_DIV_XN] = (size_t)(m + 4u) * 4u;
    need->priv[SC_DIV_W] = (size_t)(2u * m + 4u) * 4u;
    need->priv[SC_DIV_T] = (size_t)(2u * m + 8u) * 4u;
    need->priv[SC_DIV_S] = (size_t)(m + 8u) * 4u;
    need->priv[SC_DIV_D] = (size_t)(2u * m + 8u) * 4u;
    need->priv[SC_DIV_REM] = (size_t)(2u * m + 8u) * 4u;
    need->priv[SC_DIV_QC] = (size_t)(m + 4u) * 4u;
    // Max multiply inside Newton/chunk loop is (m+1) x (m+1) -> 2*m + 2 limbs
    mul_scratch_need(need, m + 1u, m + 1u, 1u, 0, 0);
    const uint32_t nb = div_up(2u * m + 8u, 1024u);
    if (need->priv[SC_BLK] < (size_t)nb * 24u) {
        need->priv[SC_BLK] = (size_t)nb * 24u;
    }
    if (need->priv[SC_CIN] < (size_t)nb * sizeof(uint64_t)) {
        need->priv[SC_CIN] = (size_t)nb * sizeof(uint64_t);
    }
}

static void enc_divrem_into(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                            BmBgScratch *sc, id<MTLBuffer> a, uint32_t a_off_w,
                            uint32_t n_a, id<MTLBuffer> b, uint32_t b_off_w,
                            uint32_t n_b, id<MTLBuffer> q_out, uint32_t q_off_w,
                            id<MTLBuffer> r_out, uint32_t r_off_w,
                            uint32_t *steps_out)
{
    if (n_a <= 128u && n_b <= 64u) {
        if (steps_out != NULL) *steps_out = 1u;
        BgDivSmallP p = {n_a, n_b, a_off_w, b_off_w, q_off_w, r_off_w};
        [enc setComputePipelineState:bg_pso(c, K_DIV_KNUTH)];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:q_out offset:0 atIndex:2];
        [enc setBuffer:r_out offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        return;
    }

    const uint32_t m = divrem_m_for(n_a, n_b);
    const uint32_t a_len = n_a + m;
    const uint32_t n_chunks = div_up(n_a, m);

    uint32_t ks[32];
    uint32_t nk = 0u;
    ks[nk++] = m;
    while (ks[nk - 1u] > 128u) {
        uint32_t prev = (ks[nk - 1u] + 2u) >> 1;
        if (prev < 2u) prev = 2u;
        ks[nk++] = prev;
    }
    for (uint32_t i = 0u; i < nk / 2u; i++) {
        uint32_t t = ks[i];
        ks[i] = ks[nk - 1u - i];
        ks[nk - 1u - i] = t;
    }
    if (steps_out != NULL) *steps_out = nk;

    // 1. Find top limb & shift of b (mode = 0)
    {
        BgTopP tp = {n_b, m, b_off_w, 0u};
        [enc setComputePipelineState:bg_pso(c, K_FIND_TOP)];
        [enc setBuffer:b offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof tp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 2. Shift B and A left by S = ctl[1]
    enc_shift_ctl(enc, c, b, b_off_w, n_b, sc->_priv[SC_DIV_B], 0u, m,
                  sc->_priv[SC_CTL], 0u, 1u, 1u, 0u);
    enc_shift_ctl(enc, c, a, a_off_w, n_a, sc->_priv[SC_DIV_A], 0u, a_len,
                  sc->_priv[SC_CTL], 0u, 1u, 1u, 0u);
    // 3. Initial reciprocal X0 lifted to ks[0] <= 128 limbs in 1 dispatch
    {
        BgInitP ip = {m, ks[0]};
        [enc setComputePipelineState:bg_pso(c, K_INIT_INV2)];
        [enc setBuffer:sc->_priv[SC_DIV_B] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_DIV_X] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:2];
        [enc setBytes:&ip length:sizeof ip atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    // 4. Precision-doubling Newton-Raphson loop
    uint32_t h = ks[0];
    for (uint32_t si = 1u; si < nk; si++) {
        const uint32_t k = ks[si];
        const uint32_t sh1 = h - 1u;
        const uint32_t sh2 = h + 1u;
        const uint32_t tgt = k + h;
        const uint32_t t_len = k + h + 1u;
        const uint32_t s_len = k - h + 2u;
        // T = Bk * X
        enc_mul_into(enc, c, sc, sc->_priv[SC_DIV_B], m - k, k,
                     sc->_priv[SC_DIV_X], 0u, h + 1u, sc->_priv[SC_DIV_T], 0u,
                     1u, 0, NULL);
        // Check T vs beta^tgt and low sh1 limbs
        {
            BgChkTgtP cp = {t_len, tgt, sh1, 0u};
            [enc setComputePipelineState:bg_pso(c, K_CHK_TGT)];
            [enc setBuffer:sc->_priv[SC_DIV_T] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:1];
            [enc setBytes:&cp length:sizeof cp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // R = |beta^tgt - T| into SC_DIV_REM[0..tgt]
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_T], 0u, t_len, nil, 0u, 0u,
                   sc->_priv[SC_DIV_REM], 0u, tgt + 1u, 0u, 2u, tgt, 1u, 2u, 0u,
                   1u);
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_T], 0u, t_len, nil, 0u, 0u,
                   sc->_priv[SC_DIV_REM], 0u, tgt + 1u, 0u, 3u, tgt, 1u, 2u, 1u,
                   1u);
        // S = R[sh1..] (+ ctl[3] when ctl[2] == 1)
        const uint32_t r_rem_len = (tgt + 1u > sh1) ? (tgt + 1u - sh1) : 0u;
        enc_copy_pad(enc, c, sc->_priv[SC_DIV_REM], sh1, r_rem_len,
                     sc->_priv[SC_DIV_S], 0u, s_len);
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_S], 0u, s_len, nil, 0u, 0u,
                   sc->_priv[SC_DIV_S], 0u, s_len, 0u, 4u, 0u, 1u, 2u, 1u, 1u);
        // D = X * S
        const uint32_t d_tot = h + 1u + s_len;
        enc_mul_into(enc, c, sc, sc->_priv[SC_DIV_X], 0u, h + 1u,
                     sc->_priv[SC_DIV_S], 0u, s_len, sc->_priv[SC_DIV_D], 0u,
                     1u, 0, NULL);
        // Check low sh2 limbs of D for ceil when ctl[2] == 1
        {
            BgChkLoP lp = {d_tot, sh2, 0u, 0u};
            [enc setComputePipelineState:bg_pso(c, K_CHK_LO)];
            [enc setBuffer:sc->_priv[SC_DIV_D] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:1];
            [enc setBytes:&lp length:sizeof lp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        const uint32_t d_hi_len = d_tot > sh2 ? d_tot - sh2 : 0u;
        enc_copy_pad(enc, c, sc->_priv[SC_DIV_D], sh2, d_hi_len,
                     sc->_priv[SC_DIV_T], 0u, k + 1u);
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_T], 0u, k + 1u, nil, 0u, 0u,
                   sc->_priv[SC_DIV_T], 0u, k + 1u, 0u, 4u, 0u, 1u, 2u, 1u, 1u);
        // X_new = (X << (k - h)) +/- D_hi
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_X], 0u, h + 1u,
                   sc->_priv[SC_DIV_T], 0u, k + 1u, sc->_priv[SC_DIV_XN], 0u,
                   k + 1u, k - h, 5u, 0u, 0u, 0u, 0u, 1u);
        enc_copy_pad(enc, c, sc->_priv[SC_DIV_XN], 0u, k + 1u,
                     sc->_priv[SC_DIV_X], 0u, k + 1u);
        h = k;
    }

    // 5. Chunked division loop (c = n_chunks - 1 .. 0)
    enc_zero_u32(enc, c, sc->_priv[SC_DIV_REM], 0u, m + 1u);
    for (int32_t ci = (int32_t)n_chunks - 1; ci >= 0; ci--) {
        const uint32_t ch = (uint32_t)ci;
        // Build 2m-limb window W
        {
            BgWindowP wp = {m, 0u, a_len, ch, (ch == n_chunks - 1u) ? 1u : 0u,
                            0u};
            const uint32_t w_n = 2u * m;
            const uint32_t tg = w_n < 256u ? w_n : 256u;
            [enc setComputePipelineState:bg_pso(c, K_DIV_WINDOW)];
            [enc setBuffer:sc->_priv[SC_DIV_A] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_DIV_REM] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_DIV_W] offset:0 atIndex:2];
            [enc setBytes:&wp length:sizeof wp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(w_n, tg), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        // qc = (W[m-1..2m-1] * X) >> (m + 1)
        enc_mul_into(enc, c, sc, sc->_priv[SC_DIV_W], m - 1u, m + 1u,
                     sc->_priv[SC_DIV_X], 0u, m + 1u, sc->_priv[SC_DIV_T], 0u,
                     1u, 0, NULL);
        enc_copy_pad(enc, c, sc->_priv[SC_DIV_T], m + 1u, m,
                     sc->_priv[SC_DIV_QC], 0u, m);
        // P = qc * B into SC_DIV_T (2m limbs)
        enc_mul_into(enc, c, sc, sc->_priv[SC_DIV_QC], 0u, m,
                     sc->_priv[SC_DIV_B], 0u, m, sc->_priv[SC_DIV_T], 0u, 1u, 0,
                     NULL);
        // rem = W - P (m + 1 limbs suffice since 0 <= W - P < 4*B < beta^(m+1))
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_W], 0u, 2u * m,
                   sc->_priv[SC_DIV_T], 0u, 2u * m, sc->_priv[SC_DIV_REM], 0u,
                   m + 1u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
        // 3 unrolled conditional corrections: if rem >= B -> rem -= B, qc += 1
        for (int u = 0; u < 3; u++) {
            BgCmpP cp = {m + 1u, m, 0u, 0u, 0u, 0u};
            [enc setComputePipelineState:bg_pso(c, K_CMP_LIMBS)];
            [enc setBuffer:sc->_priv[SC_DIV_REM] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_DIV_B] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:2];
            [enc setBytes:&cp length:sizeof cp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_addsub(enc, c, sc, sc->_priv[SC_DIV_REM], 0u, m + 1u,
                       sc->_priv[SC_DIV_B], 0u, m, sc->_priv[SC_DIV_REM], 0u,
                       m + 1u, 0u, 1u, 0u, 2u, 4u, 1u, 1u);
            enc_addsub(enc, c, sc, sc->_priv[SC_DIV_QC], 0u, m, nil, 0u, 0u,
                       sc->_priv[SC_DIV_QC], 0u, m, 0u, 6u, 0u, 2u, 4u, 1u, 1u);
        }
        const uint32_t dst_off = ch * m;
        const uint32_t dst_n = (n_a - dst_off < m) ? (n_a - dst_off) : m;
        enc_shift_ctl(enc, c, sc->_priv[SC_DIV_QC], 0u, dst_n, q_out,
                      q_off_w + dst_off, dst_n, sc->_priv[SC_CTL], 1u, 0u, 1u,
                      0u);
    }
    // 6. Final unshift remainder r_out = rem >> S
    enc_shift_ctl(enc, c, sc->_priv[SC_DIV_REM], 0u, m, r_out, r_off_w, n_b,
                  sc->_priv[SC_CTL], 1u, 1u, 1u, 0u);
}

static void isqrt_scratch_need(bg_need *need, uint32_t n_a)
{
    need->priv[SC_CTL] = 64u;
    need->sh[SH_STAT] = BG_SUM_BYTES;
    if (n_a <= 64u) return;
    const uint32_t m = (n_a + 1u) >> 1;
    need->priv[SC_DIV_A] = (size_t)(2u * m + 4u) * 4u;
    need->priv[SC_DIV_X] = (size_t)(m + 4u) * 4u;
    need->priv[SC_DIV_XN] = (size_t)(m + 4u) * 4u;
    need->priv[SC_DIV_W] = (size_t)(2u * m + 8u) * 4u;
    need->priv[SC_DIV_T] = (size_t)(3u * m + 12u) * 4u;
    need->priv[SC_DIV_S] = (size_t)(m + 8u) * 4u;
    need->priv[SC_DIV_D] = (size_t)(2u * m + 12u) * 4u;
    need->priv[SC_DIV_REM] = (size_t)(3u * m + 12u) * 4u;
    // Max multiply inside Newton: a_hi_len = m+2, y2_len = m+4 (at h~m/2) ->
    // 2*m + 6 limbs!
    mul_scratch_need(need, m + 3u, m + 4u, 1u, 0, 0);
    const uint32_t nb = div_up(3u * m + 12u, 1024u);
    if (need->priv[SC_BLK] < (size_t)nb * 24u) {
        need->priv[SC_BLK] = (size_t)nb * 24u;
    }
    if (need->priv[SC_CIN] < (size_t)nb * sizeof(uint64_t)) {
        need->priv[SC_CIN] = (size_t)nb * sizeof(uint64_t);
    }
}

static void enc_isqrt_into(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                           BmBgScratch *sc, id<MTLBuffer> a, uint32_t a_off_w,
                           uint32_t n_a, id<MTLBuffer> s_out, uint32_t s_off_w,
                           id<MTLBuffer> r_out, uint32_t r_off_w,
                           uint32_t *steps_out)
{
    const uint32_t n_s = bm_bigint_isqrt_s_limbs(n_a);
    const uint32_t n_r = bm_bigint_isqrt_r_limbs(n_a);
    if (n_a <= 64u) {
        if (steps_out != NULL) *steps_out = 1u;
        BgIsqrtSmallP p = {n_a,     n_s,
                           a_off_w, s_off_w,
                           r_off_w, (r_out != nil) ? 1u : 0u};
        [enc setComputePipelineState:bg_pso(c, K_ISQRT_SMALL)];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:s_out offset:0 atIndex:1];
        [enc setBuffer:(r_out != nil ? r_out : s_out) offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        return;
    }

    const uint32_t m = n_s; // == (n_a + 1) / 2 >= 33
    uint32_t ks[32];
    uint32_t nk = 0u;
    ks[nk++] = m;
    while (ks[nk - 1u] > 2u) {
        uint32_t prev = (ks[nk - 1u] + 2u) >> 1;
        if (prev < 2u) prev = 2u;
        ks[nk++] = prev;
    }
    for (uint32_t i = 0u; i < nk / 2u; i++) {
        uint32_t t = ks[i];
        ks[i] = ks[nk - 1u - i];
        ks[nk - 1u - i] = t;
    }
    if (steps_out != NULL) *steps_out = nk - 1u;

    // 1. Find top limb & half-shift S_half (mode = 1; ctl[0] = 1 iff a == 0)
    {
        BgTopP tp = {n_a, m, a_off_w, 1u};
        [enc setComputePipelineState:bg_pso(c, K_FIND_TOP)];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof tp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 2. A = a << (2 * S_half)
    enc_shift_ctl(enc, c, a, a_off_w, n_a, sc->_priv[SC_DIV_A], 0u, 2u * m,
                  sc->_priv[SC_CTL], 0u, 2u, 1u, 0u);
    // 3. Initial 65-bit inverse sqrt Y0
    {
        BgInitP ip = {m, 0u};
        [enc setComputePipelineState:bg_pso(c, K_INIT_INVSQRT2)];
        [enc setBuffer:sc->_priv[SC_DIV_A] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_DIV_X] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:2];
        [enc setBytes:&ip length:sizeof ip atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    // 4. Division-free Newton inverse-sqrt loop
    uint32_t h = ks[0];
    for (uint32_t si = 1u; si < nk; si++) {
        const uint32_t k = ks[si];
        const uint32_t drop_a = (k > 2u) ? (k - 2u) : 0u;
        const uint32_t a_hi_off = 2u * m - 2u * k + drop_a;
        const uint32_t a_hi_len = 2u * k - drop_a;
        const uint32_t y2_len = 2u * h + 2u;
        const uint32_t t_len = a_hi_len + y2_len;
        const uint32_t tgt = 2u * k + 2u * h - drop_a;
        const uint32_t sh1 = k + 2u * h - drop_a - 1u;
        const uint32_t sh2 = h + 1u;
        const uint32_t s_len = (tgt >= sh1 ? tgt - sh1 : 0u) + 2u;

        // Y2 = Y^2 into SC_DIV_W
        enc_mul_into(enc, c, sc, sc->_priv[SC_DIV_X], 0u, h + 1u,
                     sc->_priv[SC_DIV_X], 0u, h + 1u, sc->_priv[SC_DIV_W], 0u,
                     1u, 1, NULL);
        // T = A_hi * Y2 into SC_DIV_T
        enc_mul_into(enc, c, sc, sc->_priv[SC_DIV_A], a_hi_off, a_hi_len,
                     sc->_priv[SC_DIV_W], 0u, y2_len, sc->_priv[SC_DIV_T], 0u,
                     1u, 0, NULL);
        // Check T vs beta^tgt and low sh1 limbs
        {
            BgChkTgtP cp = {t_len, tgt, sh1, 0u};
            [enc setComputePipelineState:bg_pso(c, K_CHK_TGT)];
            [enc setBuffer:sc->_priv[SC_DIV_T] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:1];
            [enc setBytes:&cp length:sizeof cp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // R = |beta^tgt - T| into SC_DIV_REM[0..t_len-1]
        const uint32_t r_len = (t_len > tgt + 1u) ? t_len : (tgt + 1u);
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_T], 0u, t_len, nil, 0u, 0u,
                   sc->_priv[SC_DIV_REM], 0u, r_len, 0u, 2u, tgt, 1u, 2u, 0u,
                   1u);
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_T], 0u, t_len, nil, 0u, 0u,
                   sc->_priv[SC_DIV_REM], 0u, r_len, 0u, 3u, tgt, 1u, 2u, 1u,
                   1u);
        // S = R[sh1..] (+ ctl[3] if ctl[2] == 1)
        const uint32_t rem_tail = (r_len > sh1) ? (r_len - sh1) : 0u;
        enc_copy_pad(enc, c, sc->_priv[SC_DIV_REM], sh1, rem_tail,
                     sc->_priv[SC_DIV_S], 0u, s_len);
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_S], 0u, s_len, nil, 0u, 0u,
                   sc->_priv[SC_DIV_S], 0u, s_len, 0u, 4u, 0u, 1u, 2u, 1u, 1u);
        // D = Y * S into SC_DIV_D
        const uint32_t d_tot = h + 1u + s_len;
        enc_mul_into(enc, c, sc, sc->_priv[SC_DIV_X], 0u, h + 1u,
                     sc->_priv[SC_DIV_S], 0u, s_len, sc->_priv[SC_DIV_D], 0u,
                     1u, 0, NULL);
        // Check D low (32*sh2 + 1) bits
        {
            BgChkLoP lp = {d_tot, sh2, 1u, 0u};
            [enc setComputePipelineState:bg_pso(c, K_CHK_LO)];
            [enc setBuffer:sc->_priv[SC_DIV_D] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:1];
            [enc setBytes:&lp length:sizeof lp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // Shift D right by (32*sh2 + 1) bits into SC_DIV_T[0..k+1]
        enc_shift_ctl(enc, c, sc->_priv[SC_DIV_D], 0u, d_tot,
                      sc->_priv[SC_DIV_T], 0u, k + 2u, sc->_priv[SC_CTL], 1u,
                      0u, 1u, 32u * sh2 + 1u);
        // Add ctl[3] when ctl[2] == 1
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_T], 0u, k + 2u, nil, 0u, 0u,
                   sc->_priv[SC_DIV_T], 0u, k + 2u, 0u, 4u, 0u, 1u, 2u, 1u, 1u);
        // Y_new = (Y << (k - h)) +/- SC_DIV_T
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_X], 0u, h + 1u,
                   sc->_priv[SC_DIV_T], 0u, k + 2u, sc->_priv[SC_DIV_XN], 0u,
                   k + 1u, k - h, 5u, 0u, 0u, 0u, 0u, 1u);
        enc_copy_pad(enc, c, sc->_priv[SC_DIV_XN], 0u, k + 1u,
                     sc->_priv[SC_DIV_X], 0u, k + 1u);
        h = k;
    }

    // 5. S0 = (A[m-1..2m-1] * Y) >> (m + 1), s_out = S0 >> S_half
    enc_mul_into(enc, c, sc, sc->_priv[SC_DIV_A], m - 1u, m + 1u,
                 sc->_priv[SC_DIV_X], 0u, m + 1u, sc->_priv[SC_DIV_T], 0u, 1u,
                 0, NULL);
    enc_shift_ctl(enc, c, sc->_priv[SC_DIV_T], m + 1u, m + 1u, s_out, s_off_w,
                  n_s, sc->_priv[SC_CTL], 1u, 1u, 1u, 0u);
    // 6. P = s_out^2 into SC_DIV_W (2 * n_s limbs)
    enc_mul_into(enc, c, sc, s_out, s_off_w, n_s, s_out, s_off_w, n_s,
                 sc->_priv[SC_DIV_W], 0u, 1u, 1, NULL);
    const uint32_t p_len = 2u * n_s;
    // 7. 3 unrolled down-adjustments: if P > a -> s -= 1, P -= 2*s + 1
    for (int u = 0; u < 3; u++) {
        BgCmpP cp = {p_len, n_a, 0u, a_off_w, 0u, 0u};
        [enc setComputePipelineState:bg_pso(c, K_CMP_LIMBS)];
        [enc setBuffer:sc->_priv[SC_DIV_W] offset:0 atIndex:0];
        [enc setBuffer:a offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_addsub(enc, c, sc, s_out, s_off_w, n_s, nil, 0u, 0u, s_out, s_off_w,
                   n_s, 0u, 7u, 0u, 1u, 4u, 2u, 1u);
        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_W], 0u, p_len, s_out, s_off_w,
                   n_s, sc->_priv[SC_DIV_W], 0u, p_len, 0u, 8u, 0u, 1u, 4u, 2u,
                   1u);
    }
    // 8. rem = a - P into SC_DIV_REM (n_a limbs)
    enc_addsub(enc, c, sc, a, a_off_w, n_a, sc->_priv[SC_DIV_W], 0u, p_len,
               sc->_priv[SC_DIV_REM], 0u, n_a, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
    // 9. 3 unrolled up-adjustments: if rem >= 2*s + 1 -> rem -= 2*s + 1, s += 1
    for (int u = 0; u < 3; u++) {
        BgCmpP cp = {n_a, n_s, 0u, s_off_w, 1u, 0u};
        [enc setComputePipelineState:bg_pso(c, K_CMP_LIMBS)];
        [enc setBuffer:sc->_priv[SC_DIV_REM] offset:0 atIndex:0];
        [enc setBuffer:s_out offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_addsub(enc, c, sc, sc->_priv[SC_DIV_REM], 0u, n_a, s_out, s_off_w,
                   n_s, sc->_priv[SC_DIV_REM], 0u, n_a, 0u, 8u, 0u, 2u, 4u, 1u,
                   1u);
        enc_addsub(enc, c, sc, s_out, s_off_w, n_s, nil, 0u, 0u, s_out, s_off_w,
                   n_s, 0u, 6u, 0u, 2u, 4u, 1u, 1u);
    }
    if (r_out != nil) {
        const uint32_t copy_n = n_a < n_r ? n_a : n_r;
        enc_shift_ctl(enc, c, sc->_priv[SC_DIV_REM], 0u, copy_n, r_out, r_off_w,
                      n_r, sc->_priv[SC_CTL], 1u, 0u, 1u, 0u);
    }
}

static int modexp_kernel_for(uint32_t n_limbs, uint32_t *items_per_tg)
{
    if (n_limbs == 16u) {
        *items_per_tg = 8u;
        return K_MODEXP_512;
    }
    if (n_limbs == 32u) {
        *items_per_tg = 4u;
        return K_MODEXP_1024;
    }
    if (n_limbs == 64u) {
        *items_per_tg = 4u;
        return K_MODEXP_2048;
    }
    *items_per_tg = 4u;
    return K_MODEXP_4096;
}

static void enc_modexp_into(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                            BmBgScratch *sc, id<MTLBuffer> a, uint32_t a_off_w,
                            id<MTLBuffer> e, uint32_t e_off_w, id<MTLBuffer> m,
                            uint32_t m_off_w, id<MTLBuffer> out,
                            uint32_t o_off_w, uint32_t batch, uint32_t n_limbs)
{
    enc_zero_u32(enc, c, sc->_priv[SC_CTL], 0u, 4u);
    uint32_t iptg = 4u;
    const int k = modexp_kernel_for(n_limbs, &iptg);
    BgModExpP p = {batch, n_limbs, a_off_w, e_off_w, m_off_w, o_off_w};
    [enc setComputePipelineState:bg_pso(c, k)];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:e offset:0 atIndex:1];
    [enc setBuffer:m offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(batch, iptg), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_gcd_into(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                         BmBgScratch *sc, id<MTLBuffer> a, uint32_t a_off_w,
                         id<MTLBuffer> b, uint32_t b_off_w, id<MTLBuffer> g_out,
                         uint32_t g_off_w, id<MTLBuffer> inv_out,
                         uint32_t inv_off_w, uint32_t batch, uint32_t n_limbs)
{
    enc_zero_u32(enc, c, sc->_priv[SC_CTL], 0u, 4u);
    BgGcdP p = {batch,   n_limbs,   a_off_w,
                b_off_w, g_off_w,   inv_off_w,
                (inv_out != nil) ? 1u : 0u, 0u};
    if (inv_out == nil && n_limbs <= 8u) {
        [enc setComputePipelineState:bg_pso(c, K_GCD_W8)];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:g_out offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(batch, 256u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (inv_out == nil && n_limbs <= 16u) {
        [enc setComputePipelineState:bg_pso(c, K_GCD_W16)];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:g_out offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(batch, 128u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:bg_pso(c, K_GCD_EXT)];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:g_out offset:0 atIndex:2];
        [enc setBuffer:(inv_out != nil ? inv_out : g_out) offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(batch, 32u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

static void enc_is_prime_into(id<MTLComputeCommandEncoder> enc, bg_gpu_cache *c,
                              BmBgScratch *sc, id<MTLBuffer> a,
                              uint32_t a_off_w, id<MTLBuffer> out,
                              uint32_t o_off_b, uint32_t batch,
                              uint32_t n_limbs, uint32_t witnesses,
                              uint32_t flags)
{
    enc_zero_u32(enc, c, sc->_priv[SC_CTL], 0u, 8u);
    enc_zero_u32(enc, c, sc->_priv[SC_ARGS], 0u, 12u);

    const uint32_t n_wit = (witnesses == 0u) ? 12u : witnesses;
    const uint32_t sg_w = (n_limbs <= 4u)
                              ? 4u
                              : ((n_limbs <= 8u) ? 8u
                                                 : ((n_limbs <= 16u) ? 16u : 32u));
    const uint32_t mr_tg = 32u;
    const uint32_t mr_iptg = (n_limbs <= 4u) ? 32u : (32u / sg_w);
    const int mr_k = (n_limbs <= 4u) ? K_PRIME_MR_W4 : K_PRIME_MR_SG;

    // Stage 1: Trial division wheel + direct 64-bit MR + compaction
    {
        BgPrimeP p = {batch, n_limbs, witnesses, flags, a_off_w, o_off_b, 0u,
                      sg_w};
        const uint32_t tg = batch < 256u ? batch : 256u;
        [enc setComputePipelineState:bg_pso(c, K_PRIME_TRIAL)];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_SURV1] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_BPSW] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(batch, tg), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    if (n_limbs > 2u) {
        // Build indirect dispatch args for Stage 2 (surv1 -> ctl[0])
        {
            BgMakeArgsP mp = {0u, mr_iptg, 0u, 0u};
            [enc setComputePipelineState:bg_pso(c, K_PRIME_ARGS)];
            [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_ARGS] offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof mp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
        // Stage 2: Base-2 strong Miller-Rabin on surv1
        {
            BgPrimeP p = {batch, n_limbs, witnesses, flags, a_off_w, o_off_b,
                          0u,    sg_w};
            id<MTLBuffer> out_q =
                (n_wit > 1u) ? sc->_priv[SC_SURV2] : sc->_priv[SC_BPSW];
            [enc setComputePipelineState:bg_pso(c, mr_k)];
            [enc setBuffer:a offset:0 atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_SURV1] offset:0 atIndex:2];
            [enc setBuffer:out_q offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof p atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(mr_tg, 1,
                                                                    1)];
        }
        if (n_wit > 1u) {
            // Build indirect args for Stage 3 (surv2 -> ctl[1])
            {
                BgMakeArgsP mp = {1u, mr_iptg, 1u, 0u};
                [enc setComputePipelineState:bg_pso(c, K_PRIME_ARGS)];
                [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:0];
                [enc setBuffer:sc->_priv[SC_ARGS] offset:0 atIndex:1];
                [enc setBytes:&mp length:sizeof mp atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
            // Stage 3: Remaining witnesses on surv2
            {
                BgPrimeP p = {batch,   n_limbs, witnesses, flags,
                              a_off_w, o_off_b, 1u,        sg_w};
                [enc setComputePipelineState:bg_pso(c, mr_k)];
                [enc setBuffer:a offset:0 atIndex:0];
                [enc setBuffer:out offset:0 atIndex:1];
                [enc setBuffer:sc->_priv[SC_SURV2] offset:0 atIndex:2];
                [enc setBuffer:sc->_priv[SC_BPSW] offset:0 atIndex:3];
                [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof p atIndex:5];
                [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                                       indirectBufferOffset:3u *
                                                            sizeof(uint32_t)
                                      threadsPerThreadgroup:MTLSizeMake(mr_tg,
                                                                        1, 1)];
            }
        }
    }

    if ((flags & BM_BIGINT_FLAG_BPSW) != 0u) {
        {
            BgMakeArgsP mp = {2u, 16u, 2u, 0u};
            [enc setComputePipelineState:bg_pso(c, K_PRIME_ARGS)];
            [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_ARGS] offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof mp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
        {
            BgPrimeP p = {batch,   n_limbs, witnesses, flags,
                          a_off_w, o_off_b, 2u,        sg_w};
            [enc setComputePipelineState:bg_pso(c, K_PRIME_BPSW)];
            [enc setBuffer:a offset:0 atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_BPSW] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[SC_CTL] offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof p atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_ARGS]
                                   indirectBufferOffset:6u * sizeof(uint32_t)
                                  threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        }
    }
}

// ---------------------------------------------------------------------------
// Public Single-Command-Buffer Zero-Wait _encode APIs
// ---------------------------------------------------------------------------

static int mul_psos_ok(bg_gpu_cache *c, uint32_t n_out)
{
    if (!pso_fits(c, K_WRITE_SUM, 1u) || !pso_fits(c, K_ZERO_U32, 64u)) return 0;
    if (n_out <= 64u) return pso_fits(c, K_MUL_SB, 64u);
    const uint32_t N = next_pow2_u32(n_out);
    if (N <= BG_NTT_MAX_LOCAL) {
        return pso_fits(c, K_NTT_SMALL, 256u) &&
               pso_fits(c, K_CRT_BATCH, 64u) && pso_fits(c, K_CRT_P1, 256u) &&
               pso_fits(c, K_CRT_P2, 1u) && pso_fits(c, K_CRT_P3, 256u);
    }
    return pso_fits(c, K_NTT_UNPACK, 256u) && pso_fits(c, K_NTT_TRANS, 256u) &&
           pso_fits(c, K_NTT_COL, 256u) && pso_fits(c, K_NTT_ROW_FUSED, 256u) &&
           pso_fits(c, K_CRT_P1, 256u) && pso_fits(c, K_CRT_P2, 1u) &&
           pso_fits(c, K_CRT_P3, 256u);
}

static int divrem_psos_ok(bg_gpu_cache *c, uint32_t n_a, uint32_t n_b)
{
    if (!pso_fits(c, K_WRITE_SUM, 1u) || !pso_fits(c, K_ZERO_U32, 64u)) return 0;
    if (n_a <= 128u && n_b <= 64u) return pso_fits(c, K_DIV_KNUTH, 1u);
    const uint32_t m = divrem_m_for(n_a, n_b);
    return mul_psos_ok(c, 2u * m + 2u) && pso_fits(c, K_FIND_TOP, 256u) &&
           pso_fits(c, K_SHIFT_CTL, 256u) && pso_fits(c, K_INIT_INV2, 1u) &&
           pso_fits(c, K_CHK_TGT, 256u) && pso_fits(c, K_CHK_LO, 256u) &&
           pso_fits(c, K_CMP_LIMBS, 256u) && pso_fits(c, K_ADDSUB_P1, 256u) &&
           pso_fits(c, K_ADDSUB_P2, 1u) && pso_fits(c, K_ADDSUB_P3, 256u) &&
           pso_fits(c, K_COPY_PAD, 256u) && pso_fits(c, K_DIV_WINDOW, 256u);
}

static int isqrt_psos_ok(bg_gpu_cache *c, uint32_t n_a)
{
    if (!pso_fits(c, K_WRITE_SUM, 1u) || !pso_fits(c, K_ZERO_U32, 64u)) return 0;
    if (n_a <= 64u) return pso_fits(c, K_ISQRT_SMALL, 1u);
    const uint32_t m = bm_bigint_isqrt_s_limbs(n_a);
    return mul_psos_ok(c, 2u * m + 7u) && pso_fits(c, K_FIND_TOP, 256u) &&
           pso_fits(c, K_SHIFT_CTL, 256u) && pso_fits(c, K_INIT_INVSQRT2, 1u) &&
           pso_fits(c, K_CHK_TGT, 256u) && pso_fits(c, K_CHK_LO, 256u) &&
           pso_fits(c, K_CMP_LIMBS, 256u) && pso_fits(c, K_ADDSUB_P1, 256u) &&
           pso_fits(c, K_ADDSUB_P2, 1u) && pso_fits(c, K_ADDSUB_P3, 256u) &&
           pso_fits(c, K_COPY_PAD, 256u);
}

static int prime_psos_ok(bg_gpu_cache *c, uint32_t n_limbs, uint32_t flags)
{
    if (!pso_fits(c, K_PRIME_TRIAL, 256u) || !pso_fits(c, K_ZERO_U32, 16u) ||
        !pso_fits(c, K_WRITE_SUM, 1u)) {
        return 0;
    }
    if (n_limbs > 2u) {
        if (!pso_fits(c, K_PRIME_ARGS, 1u)) return 0;
        if (n_limbs <= 4u) {
            if (!pso_fits(c, K_PRIME_MR_W4, 32u)) return 0;
        } else {
            if (!pso_fits(c, K_PRIME_MR_SG, 32u)) return 0;
        }
    }
    if ((flags & BM_BIGINT_FLAG_BPSW) != 0u &&
        (!pso_fits(c, K_PRIME_ARGS, 1u) || !pso_fits(c, K_PRIME_BPSW, 16u))) {
        return 0;
    }
    return 1;
}

static int check_summary_buf(bm_bigint_buf summary, id<MTLBuffer> *out_b)
{
    if (summary.buf == NULL) {
        *out_b = nil;
        return 1;
    }
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary.buf;
    if (!check_range(sb, summary.off, BG_SUM_BYTES)) return 0;
    *out_b = sb;
    return 1;
}

bm_status bm_gpu_bigint_mul_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                       bm_bigint_buf a, uint32_t n_a,
                                       bm_bigint_buf b, uint32_t n_b,
                                       bm_bigint_buf out, uint32_t batch,
                                       bm_bigint_buf summary)
{
    if (ctx == NULL || cb == NULL || n_a == 0u || n_b == 0u || batch == 0u) {
        return BM_ERR_ARG;
    }
    if (n_a > BM_BIGINT_MAX_MUL_LIMBS || n_b > BM_BIGINT_MAX_MUL_LIMBS ||
        batch > BM_BIGINT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    const uint64_t n_out = (uint64_t)n_a + (uint64_t)n_b;
    uint64_t ab = 0ull, bb = 0ull, ob = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 4ull, n_a, &ab) ||
        mul_u64_ovf((uint64_t)batch * 4ull, n_b, &bb) ||
        mul_u64_ovf((uint64_t)batch * 4ull, n_out, &ob) ||
        ob > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> bb_buf = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        id<MTLBuffer> bs = nil;
        if (!check_range(ba, a.off, (size_t)ab) ||
            !check_range(bb_buf, b.off, (size_t)bb) ||
            !check_range(bo, out.off, (size_t)ob) ||
            !check_summary_buf(summary, &bs)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, out.off, (size_t)ob, ba, a.off, (size_t)ab) ||
            bufs_overlap(bo, out.off, (size_t)ob, bb_buf, b.off, (size_t)bb)) {
            return BM_ERR_ARG;
        }
        if (bs != nil &&
            (bufs_overlap(bs, summary.off, BG_SUM_BYTES, bo, out.off,
                          (size_t)ob) ||
             bufs_overlap(bs, summary.off, BG_SUM_BYTES, ba, a.off,
                          (size_t)ab) ||
             bufs_overlap(bs, summary.off, BG_SUM_BYTES, bb_buf, b.off,
                          (size_t)bb))) {
            return BM_ERR_ARG;
        }
        if (!mul_psos_ok(ctx->cache, (uint32_t)n_out)) return BM_ERR_METAL;
        const int is_sq = (ba == bb_buf && a.off == b.off && n_a == n_b);
        bg_need need;
        memset(&need, 0, sizeof need);
        mul_scratch_need(&need, n_a, n_b, batch, is_sq, 0);
        BmBgScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        uint32_t ntt_n = 0u;
        enc_mul_into(enc, ctx->cache, sc, ba, (uint32_t)(a.off >> 2), n_a,
                     bb_buf, (uint32_t)(b.off >> 2), n_b, bo,
                     (uint32_t)(out.off >> 2), batch, is_sq, &ntt_n);
        if (bs != nil) {
            enc_write_summary(enc, ctx->cache, sc->_priv[SC_CTL], bs,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, (uint32_t)n_out, 0u, ntt_n, 0u, 0u, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_bigint_divrem_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                          bm_bigint_buf a, uint32_t n_a,
                                          bm_bigint_buf b, uint32_t n_b,
                                          bm_bigint_buf q_out,
                                          bm_bigint_buf r_out,
                                          bm_bigint_buf summary)
{
    if (ctx == NULL || cb == NULL || n_a == 0u || n_b == 0u) return BM_ERR_ARG;
    if (n_a > BM_BIGINT_MAX_DIV_LIMBS || n_b > BM_BIGINT_MAX_DIV_LIMBS) {
        return BM_ERR_RANGE;
    }
    const size_t ab = (size_t)n_a * 4u;
    const size_t bb = (size_t)n_b * 4u;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> bb_buf = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> bq = (__bridge id<MTLBuffer>)q_out.buf;
        id<MTLBuffer> br = (__bridge id<MTLBuffer>)r_out.buf;
        id<MTLBuffer> bs = nil;
        if (!check_range(ba, a.off, ab) || !check_range(bb_buf, b.off, bb) ||
            !check_range(bq, q_out.off, ab) ||
            !check_range(br, r_out.off, bb) ||
            !check_summary_buf(summary, &bs)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bq, q_out.off, ab, ba, a.off, ab) ||
            bufs_overlap(bq, q_out.off, ab, bb_buf, b.off, bb) ||
            bufs_overlap(br, r_out.off, bb, ba, a.off, ab) ||
            bufs_overlap(br, r_out.off, bb, bb_buf, b.off, bb) ||
            bufs_overlap(bq, q_out.off, ab, br, r_out.off, bb)) {
            return BM_ERR_ARG;
        }
        if (bs != nil &&
            (bufs_overlap(bs, summary.off, BG_SUM_BYTES, bq, q_out.off, ab) ||
             bufs_overlap(bs, summary.off, BG_SUM_BYTES, br, r_out.off, bb) ||
             bufs_overlap(bs, summary.off, BG_SUM_BYTES, ba, a.off, ab) ||
             bufs_overlap(bs, summary.off, BG_SUM_BYTES, bb_buf, b.off, bb))) {
            return BM_ERR_ARG;
        }
        if (!divrem_psos_ok(ctx->cache, n_a, n_b)) return BM_ERR_METAL;
        bg_need need;
        memset(&need, 0, sizeof need);
        divrem_scratch_need(&need, n_a, n_b);
        BmBgScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        uint32_t steps = 0u;
        enc_divrem_into(enc, ctx->cache, sc, ba, (uint32_t)(a.off >> 2), n_a,
                        bb_buf, (uint32_t)(b.off >> 2), n_b, bq,
                        (uint32_t)(q_out.off >> 2), br,
                        (uint32_t)(r_out.off >> 2), &steps);
        if (bs != nil) {
            enc_write_summary(enc, ctx->cache, sc->_priv[SC_CTL], bs,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              1u, n_a, 1u, steps, 0u, 0u, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_bigint_isqrt_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                         bm_bigint_buf a, uint32_t n_a,
                                         bm_bigint_buf s_out,
                                         bm_bigint_buf r_out,
                                         bm_bigint_buf summary)
{
    if (ctx == NULL || cb == NULL || n_a == 0u) return BM_ERR_ARG;
    if (n_a > BM_BIGINT_MAX_ISQRT_LIMBS) return BM_ERR_RANGE;
    const uint32_t n_s = bm_bigint_isqrt_s_limbs(n_a);
    const uint32_t n_r = bm_bigint_isqrt_r_limbs(n_a);
    const size_t ab = (size_t)n_a * 4u;
    const size_t sb = (size_t)n_s * 4u;
    const size_t rb = (size_t)n_r * 4u;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> bs_out = (__bridge id<MTLBuffer>)s_out.buf;
        id<MTLBuffer> br_out = (__bridge id<MTLBuffer>)r_out.buf;
        id<MTLBuffer> bsum = nil;
        if (!check_range(ba, a.off, ab) || !check_range(bs_out, s_out.off, sb) ||
            (br_out != nil && !check_range(br_out, r_out.off, rb)) ||
            !check_summary_buf(summary, &bsum)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bs_out, s_out.off, sb, ba, a.off, ab) ||
            (br_out != nil &&
             (bufs_overlap(br_out, r_out.off, rb, ba, a.off, ab) ||
              bufs_overlap(br_out, r_out.off, rb, bs_out, s_out.off, sb)))) {
            return BM_ERR_ARG;
        }
        if (bsum != nil &&
            (bufs_overlap(bsum, summary.off, BG_SUM_BYTES, bs_out, s_out.off,
                          sb) ||
             bufs_overlap(bsum, summary.off, BG_SUM_BYTES, ba, a.off, ab) ||
             (br_out != nil && bufs_overlap(bsum, summary.off, BG_SUM_BYTES,
                                            br_out, r_out.off, rb)))) {
            return BM_ERR_ARG;
        }
        if (!isqrt_psos_ok(ctx->cache, n_a)) return BM_ERR_METAL;
        bg_need need;
        memset(&need, 0, sizeof need);
        isqrt_scratch_need(&need, n_a);
        BmBgScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        uint32_t steps = 0u;
        enc_isqrt_into(enc, ctx->cache, sc, ba, (uint32_t)(a.off >> 2), n_a,
                       bs_out, (uint32_t)(s_out.off >> 2), br_out,
                       br_out != nil ? (uint32_t)(r_out.off >> 2) : 0u, &steps);
        if (bsum != nil) {
            enc_write_summary(enc, ctx->cache, sc->_priv[SC_CTL], bsum,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              1u, n_s, 0u, steps, 0u, 0u, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_bigint_modexp_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                          bm_bigint_buf a, bm_bigint_buf e,
                                          bm_bigint_buf m, bm_bigint_buf out,
                                          uint32_t batch, uint32_t n_limbs,
                                          bm_bigint_buf summary)
{
    if (ctx == NULL || cb == NULL || batch == 0u) return BM_ERR_ARG;
    if ((n_limbs != 16u && n_limbs != 32u && n_limbs != 64u &&
         n_limbs != 128u) ||
        batch > BM_BIGINT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 4ull, n_limbs, &bytes) ||
        bytes > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> be = (__bridge id<MTLBuffer>)e.buf;
        id<MTLBuffer> bm = (__bridge id<MTLBuffer>)m.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        id<MTLBuffer> bsum = nil;
        if (!check_range(ba, a.off, (size_t)bytes) ||
            !check_range(be, e.off, (size_t)bytes) ||
            !check_range(bm, m.off, (size_t)bytes) ||
            !check_range(bo, out.off, (size_t)bytes) ||
            !check_summary_buf(summary, &bsum)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, out.off, (size_t)bytes, ba, a.off, (size_t)bytes) ||
            bufs_overlap(bo, out.off, (size_t)bytes, be, e.off, (size_t)bytes) ||
            bufs_overlap(bo, out.off, (size_t)bytes, bm, m.off, (size_t)bytes)) {
            return BM_ERR_ARG;
        }
        if (bsum != nil &&
            (bufs_overlap(bsum, summary.off, BG_SUM_BYTES, bo, out.off,
                          (size_t)bytes) ||
             bufs_overlap(bsum, summary.off, BG_SUM_BYTES, ba, a.off,
                          (size_t)bytes) ||
             bufs_overlap(bsum, summary.off, BG_SUM_BYTES, be, e.off,
                          (size_t)bytes) ||
             bufs_overlap(bsum, summary.off, BG_SUM_BYTES, bm, m.off,
                          (size_t)bytes))) {
            return BM_ERR_ARG;
        }
        uint32_t iptg = 4u;
        const int mk = modexp_kernel_for(n_limbs, &iptg);
        if (!pso_fits(ctx->cache, mk, 128u) ||
            !pso_fits(ctx->cache, K_ZERO_U32, 4u) ||
            !pso_fits(ctx->cache, K_WRITE_SUM, 1u)) {
            return BM_ERR_METAL;
        }
        bg_need need;
        memset(&need, 0, sizeof need);
        need.priv[SC_CTL] = 64u;
        need.sh[SH_STAT] = BG_SUM_BYTES;
        BmBgScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_modexp_into(enc, ctx->cache, sc, ba, (uint32_t)(a.off >> 2), be,
                        (uint32_t)(e.off >> 2), bm, (uint32_t)(m.off >> 2), bo,
                        (uint32_t)(out.off >> 2), batch, n_limbs);
        if (bsum != nil) {
            enc_write_summary(enc, ctx->cache, sc->_priv[SC_CTL], bsum,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, n_limbs, 1u, 4u, 0u, 0u, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_bigint_gcd_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                       bm_bigint_buf a, bm_bigint_buf b,
                                       bm_bigint_buf g_out,
                                       bm_bigint_buf inv_out, uint32_t batch,
                                       uint32_t n_limbs, bm_bigint_buf summary)
{
    if (ctx == NULL || cb == NULL || batch == 0u) return BM_ERR_ARG;
    if (n_limbs < BM_BIGINT_GCD_MIN_LIMBS ||
        n_limbs > BM_BIGINT_GCD_MAX_LIMBS || batch > BM_BIGINT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 4ull, n_limbs, &bytes) ||
        bytes > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> bg = (__bridge id<MTLBuffer>)g_out.buf;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)inv_out.buf;
        id<MTLBuffer> bsum = nil;
        if (!check_range(ba, a.off, (size_t)bytes) ||
            !check_range(bb, b.off, (size_t)bytes) ||
            !check_range(bg, g_out.off, (size_t)bytes) ||
            (bi != nil && !check_range(bi, inv_out.off, (size_t)bytes)) ||
            !check_summary_buf(summary, &bsum)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bg, g_out.off, (size_t)bytes, ba, a.off,
                         (size_t)bytes) ||
            bufs_overlap(bg, g_out.off, (size_t)bytes, bb, b.off,
                         (size_t)bytes) ||
            (bi != nil &&
             (bufs_overlap(bi, inv_out.off, (size_t)bytes, ba, a.off,
                           (size_t)bytes) ||
              bufs_overlap(bi, inv_out.off, (size_t)bytes, bb, b.off,
                           (size_t)bytes) ||
              bufs_overlap(bi, inv_out.off, (size_t)bytes, bg, g_out.off,
                           (size_t)bytes)))) {
            return BM_ERR_ARG;
        }
        if (bsum != nil &&
            (bufs_overlap(bsum, summary.off, BG_SUM_BYTES, bg, g_out.off,
                          (size_t)bytes) ||
             bufs_overlap(bsum, summary.off, BG_SUM_BYTES, ba, a.off,
                          (size_t)bytes) ||
             bufs_overlap(bsum, summary.off, BG_SUM_BYTES, bb, b.off,
                          (size_t)bytes) ||
             (bi != nil && bufs_overlap(bsum, summary.off, BG_SUM_BYTES, bi,
                                        inv_out.off, (size_t)bytes)))) {
            return BM_ERR_ARG;
        }
        const int gk = (bi == nil && n_limbs <= 8u)
                           ? K_GCD_W8
                           : ((bi == nil && n_limbs <= 16u) ? K_GCD_W16
                                                            : K_GCD_EXT);
        const uint32_t tg =
            (gk == K_GCD_W8) ? 256u : ((gk == K_GCD_W16) ? 128u : 32u);
        if (!pso_fits(ctx->cache, gk, tg) ||
            !pso_fits(ctx->cache, K_ZERO_U32, 4u) ||
            !pso_fits(ctx->cache, K_WRITE_SUM, 1u)) {
            return BM_ERR_METAL;
        }
        bg_need need;
        memset(&need, 0, sizeof need);
        need.priv[SC_CTL] = 64u;
        need.sh[SH_STAT] = BG_SUM_BYTES;
        BmBgScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_gcd_into(enc, ctx->cache, sc, ba, (uint32_t)(a.off >> 2), bb,
                     (uint32_t)(b.off >> 2), bg, (uint32_t)(g_out.off >> 2), bi,
                     bi != nil ? (uint32_t)(inv_out.off >> 2) : 0u, batch,
                     n_limbs);
        if (bsum != nil) {
            enc_write_summary(enc, ctx->cache, sc->_priv[SC_CTL], bsum,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, n_limbs, 0u, 0u, 1u, 0u, 1u);
        }
        [enc endEncoding];
        sc.doneSig += 1ull;
        [mcb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_bigint_is_prime_u32_encode(bm_gpu_bigint *ctx, void *cb,
                                            bm_bigint_buf a, bm_bigint_buf out,
                                            uint32_t batch, uint32_t n_limbs,
                                            uint32_t witnesses, uint32_t flags,
                                            bm_bigint_buf summary)
{
    if (ctx == NULL || cb == NULL || batch == 0u) return BM_ERR_ARG;
    if (n_limbs < BM_BIGINT_PRIME_MIN_LIMBS ||
        n_limbs > BM_BIGINT_PRIME_MAX_LIMBS ||
        witnesses > BM_BIGINT_PRIME_MAX_WITNESSES ||
        (flags & ~BM_BIGINT_FLAG_BPSW) != 0u || batch > BM_BIGINT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    uint64_t a_bytes = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 4ull, n_limbs, &a_bytes) ||
        a_bytes > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    const size_t o_bytes = (size_t)batch;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        id<MTLBuffer> bsum = nil;
        if (!check_range(ba, a.off, (size_t)a_bytes) ||
            !check_range(bo, out.off, o_bytes) ||
            !check_summary_buf(summary, &bsum)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, out.off, o_bytes, ba, a.off, (size_t)a_bytes)) {
            return BM_ERR_ARG;
        }
        if (bsum != nil &&
            (bufs_overlap(bsum, summary.off, BG_SUM_BYTES, bo, out.off,
                          o_bytes) ||
             bufs_overlap(bsum, summary.off, BG_SUM_BYTES, ba, a.off,
                          (size_t)a_bytes))) {
            return BM_ERR_ARG;
        }
        if (!prime_psos_ok(ctx->cache, n_limbs, flags)) return BM_ERR_METAL;
        bg_need need;
        memset(&need, 0, sizeof need);
        need.priv[SC_CTL] = 64u;
        need.priv[SC_ARGS] = 64u;
        const size_t qb = (size_t)batch * sizeof(uint32_t);
        need.priv[SC_SURV1] = qb;
        need.priv[SC_SURV2] = qb;
        need.priv[SC_BPSW] = qb;
        need.sh[SH_STAT] = BG_SUM_BYTES;
        BmBgScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        if (!sc_prepare(sc, ctx->dev, &need)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        enc_is_prime_into(enc, ctx->cache, sc, ba, (uint32_t)(a.off >> 2), bo,
                          (uint32_t)out.off, batch, n_limbs, witnesses, flags);
        if (bsum != nil) {
            enc_write_summary(enc, ctx->cache, sc->_priv[SC_CTL], bsum,
                              (uint32_t)(summary.off >> 2), sc->_sh[SH_STAT],
                              batch, n_limbs, 0u, 0u, 1u, 3u, 1u);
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

// Strict 128-byte cache-line-disjoint split count in [1, batch - 1].
// Returns 0 if no cache-line-clean split exists (caller runs single backend).
static uint32_t align_hetero_split(uint32_t batch, double frac, size_t off0,
                                   size_t off1, uint64_t row_bytes,
                                   int has_off1)
{
    if (batch < 2u || row_bytes == 0ull) return 0u;
    const uint64_t step = cacheline_step_u64(row_bytes);
    uint64_t rem = UINT64_MAX;
    for (uint64_t r = 0ull; r < step; r++) {
        if (((off0 + r * row_bytes) & 127ull) == 0ull &&
            (!has_off1 || ((off1 + r * row_bytes) & 127ull) == 0ull)) {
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

static inline uint32_t resolve_threads_param(const bm_bigint_params *params)
{
    return (params != NULL) ? params->threads : 0u;
}

bm_status bm_gpu_bigint_mul_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                uint32_t n_a, bm_bigint_buf b, uint32_t n_b,
                                bm_bigint_buf out, uint32_t batch,
                                const bm_bigint_params *params,
                                bm_bigint_info *info)
{
    if (ctx == NULL || n_a == 0u || n_b == 0u || batch == 0u) return BM_ERR_ARG;
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (n_a > BM_BIGINT_MAX_MUL_LIMBS || n_b > BM_BIGINT_MAX_MUL_LIMBS ||
        batch > BM_BIGINT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    const uint64_t n_out = (uint64_t)n_a + (uint64_t)n_b;
    uint64_t ab = 0ull, bb = 0ull, ob = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 4ull, n_a, &ab) ||
        mul_u64_ovf((uint64_t)batch * 4ull, n_b, &bb) ||
        mul_u64_ovf((uint64_t)batch * 4ull, n_out, &ob) ||
        ob > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> bb_buf = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        if (!check_range(ba, a.off, (size_t)ab) ||
            !check_range(bb_buf, b.off, (size_t)bb) ||
            !check_range(bo, out.off, (size_t)ob)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, out.off, (size_t)ob, ba, a.off, (size_t)ab) ||
            bufs_overlap(bo, out.off, (size_t)ob, bb_buf, b.off, (size_t)bb)) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(ba) || is_private_buf(bb_buf) || is_private_buf(bo);
        if (any_priv &&
            (ctx->mode == BM_BIGINT_CPU || ctx->mode == BM_BIGINT_HETERO)) {
            return BM_ERR_ARG;
        }
        const int is_sq = (ba == bb_buf && a.off == b.off && n_a == n_b);
        // The cut used to be batch*(n_a+n_b), so a 4096x2 product was charged as
        // if it were symmetric and paid 2.5 ms of GPU NTT.
        bm_bigint_mode eff = ctx->mode;
        if (eff == BM_BIGINT_AUTO) {
            eff = (!any_priv && mul_auto_prefers_cpu(n_a, n_b, batch))
                      ? BM_BIGINT_CPU
                      : BM_BIGINT_GPU;
        }
        if (eff == BM_BIGINT_CPU) {
            const uint32_t *pa =
                (const uint32_t *)((const uint8_t *)ba.contents + a.off);
            const uint32_t *pb =
                (const uint32_t *)((const uint8_t *)bb_buf.contents + b.off);
            uint32_t *po = (uint32_t *)((uint8_t *)bo.contents + out.off);
            return bm_cpu_bigint_mul_u32(pa, n_a, pb, n_b, po, batch, params,
                                         info);
        }
        if (!mul_psos_ok(ctx->cache, (uint32_t)n_out)) return BM_ERR_METAL;

        // BM_BIGINT_HETERO: batched split OR large single-product 3-prime split
        if (eff == BM_BIGINT_HETERO && batch > 1u) {
            const uint64_t key = shape_key(1u, batch, n_a, n_b);
            const uint64_t row_o = n_out * 4ull;
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_MUL_BATCH, key);
            const double frac = hetero_choose_frac(ctx, HOP_MUL_BATCH, key,
                                                   (double)batch, 0.70);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_MUL_BATCH, key);
                pthread_mutex_unlock(&ctx->lock);
                const uint32_t *pa =
                    (const uint32_t *)((const uint8_t *)ba.contents + a.off);
                const uint32_t *pb =
                    (const uint32_t *)((const uint8_t *)bb_buf.contents + b.off);
                uint32_t *po = (uint32_t *)((uint8_t *)bo.contents + out.off);
                return bm_cpu_bigint_mul_u32(pa, n_a, pb, n_b, po, batch,
                                             params, info);
            }
            const uint32_t g_cnt =
                align_hetero_split(batch, frac, out.off, 0u, row_o, 0);
            if (g_cnt > 0u && g_cnt < batch) {
                bg_need need;
                memset(&need, 0, sizeof need);
                mul_scratch_need(&need, n_a, n_b, g_cnt, is_sq, 0);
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
                uint32_t ntt_n = 0u;
                enc_mul_into(enc, ctx->cache, ctx->sync_scratch, ba,
                             (uint32_t)(a.off >> 2), n_a, bb_buf,
                             (uint32_t)(b.off >> 2), n_b, bo,
                             (uint32_t)(out.off >> 2), g_cnt, is_sq, &ntt_n);
                [enc endEncoding];
                const int need_ts = want_cal || info != NULL;
                uint64_t sig = 0ull;
                const uint64_t t_sub = bm_cpu_now_ns();
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint32_t *pa =
                    (const uint32_t *)((const uint8_t *)ba.contents + a.off);
                const uint32_t *pb =
                    (const uint32_t *)((const uint8_t *)bb_buf.contents + b.off);
                uint32_t *po = (uint32_t *)((uint8_t *)bo.contents + out.off);
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_bigint_cpu_mul_range(
                    pa, n_a, pb, n_b, po, g_cnt, batch,
                    resolve_threads_param(params));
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
                    if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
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
                    hetero_record(ctx, HOP_MUL_BATCH, key, (double)g_cnt,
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
                    info->events = ntt_n;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = ab + (is_sq ? 0ull : bb);
                    info->bytes_out = ob;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        // BM_BIGINT_HETERO for large single product: GPU primes 0 & 1 || CPU
        // prime 2 -> GPU CRT+carry (with adaptive fallback to 1-CB pure GPU)
        const uint32_t N =
            (n_out > 64ull) ? next_pow2_u32((uint32_t)n_out) : 0u;
        if (eff == BM_BIGINT_HETERO && batch == 1u && N >= 65536u) {
            const uint64_t key = shape_key(10u, N, n_a, n_b);
            pthread_mutex_lock(&ctx->lock);
            bg_hetero_state *tr = &ctx->hetero[HOP_MUL_LARGE];
            if (tr->key != key) {
                memset(tr, 0, sizeof *tr);
                tr->key = key;
            }
            int do_split = 1;
            int measure_split = 0;
            int measure_gpu = 0;
            if (ctx->user_split_frac > 0.0f) {
                do_split = 1;
            } else if (tr->calls < 2u || (tr->recal != 0u && tr->use_gpu_only)) {
                do_split = 1;
                measure_split = 1;
            } else if (tr->calls < 4u || (tr->recal != 0u && !tr->use_gpu_only)) {
                do_split = 0;
                measure_gpu = 1;
            } else {
                do_split = (tr->use_gpu_only == 0u) ? 1 : 0;
            }
            if (do_split) {
                bg_need need;
                memset(&need, 0, sizeof need);
                mul_scratch_need(&need, n_a, n_b, 1u, is_sq, 1);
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
                enc_ntt_prime_large(enc1, ctx->cache, ctx->sync_scratch, ba,
                                    (uint32_t)(a.off >> 2), n_a, bb_buf,
                                    (uint32_t)(b.off >> 2), n_b,
                                    ctx->sync_scratch->_priv[SC_Z0], N, 0,
                                    is_sq);
                enc_ntt_prime_large(enc1, ctx->cache, ctx->sync_scratch, ba,
                                    (uint32_t)(a.off >> 2), n_a, bb_buf,
                                    (uint32_t)(b.off >> 2), n_b,
                                    ctx->sync_scratch->_priv[SC_Z1], N, 1,
                                    is_sq);
                [enc1 endEncoding];
                uint64_t sig1 = 0ull;
                if (info == NULL) {
                    sig1 = ++ctx->signal;
                    [cb1 encodeSignalEvent:ctx->event value:sig1];
                }
                [cb1 commit];

                const uint32_t *pa =
                    (const uint32_t *)((const uint8_t *)ba.contents + a.off);
                const uint32_t *pb =
                    (const uint32_t *)((const uint8_t *)bb_buf.contents + b.off);
                uint32_t *sh_z2 =
                    (uint32_t *)ctx->sync_scratch->_sh[SH_Z2].contents;
                bm_status cst = bm_bigint_cpu_ntt_prime_conv(
                    pa, n_a, pb, n_b, sh_z2, N, 2, is_sq,
                    resolve_threads_param(params));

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
                    enc_crt_large(enc2, ctx->cache, ctx->sync_scratch,
                                  ctx->sync_scratch->_priv[SC_Z0],
                                  ctx->sync_scratch->_priv[SC_Z1],
                                  ctx->sync_scratch->_sh[SH_Z2], bo,
                                  (uint32_t)(out.off >> 2), (uint32_t)n_out);
                    [enc2 endEncoding];
                    gst = commit_and_wait_locked(ctx, cb2,
                                                 info != NULL ? &gpu_ns : NULL);
                }
                const uint64_t tw1 = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK && ctx->user_split_frac == 0.0f) {
                    const double dt = (double)(tw1 - tw0);
                    if (measure_split) {
                        tr->split_wall_ns =
                            (tr->split_wall_ns <= 0.0)
                                ? dt
                                : 0.5 * dt + 0.5 * tr->split_wall_ns;
                    }
                    tr->calls++;
                    tr->recal =
                        ((tr->calls & (BG_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
                    if (tr->split_wall_ns > 0.0 && tr->gpu_wall_ns > 0.0) {
                        tr->use_gpu_only =
                            (tr->gpu_wall_ns < tr->split_wall_ns * 0.98) ? 1u
                                                                         : 0u;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = 1u;
                    info->cpu_items = 1u;
                    info->events = N;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = ab + (is_sq ? 0ull : bb);
                    info->bytes_out = ob;
                }
                return BM_OK;
            }
            // Fall through to pure GPU 1-CB (and record gpu_wall_ns if
            // measure_gpu)
            const uint64_t tg0 = bm_cpu_now_ns();
            bg_need need;
            memset(&need, 0, sizeof need);
            mul_scratch_need(&need, n_a, n_b, 1u, is_sq, 0);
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
            uint32_t ntt_n = 0u;
            enc_mul_into(enc, ctx->cache, ctx->sync_scratch, ba,
                         (uint32_t)(a.off >> 2), n_a, bb_buf,
                         (uint32_t)(b.off >> 2), n_b, bo,
                         (uint32_t)(out.off >> 2), 1u, is_sq, &ntt_n);
            [enc endEncoding];
            double gpu_ns = 0.0;
            bm_status gst =
                commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
            const uint64_t tg1 = bm_cpu_now_ns();
            if (gst == BM_OK && ctx->user_split_frac == 0.0f) {
                const double dt = (double)(tg1 - tg0);
                if (measure_gpu) {
                    tr->gpu_wall_ns = (tr->gpu_wall_ns <= 0.0)
                                          ? dt
                                          : 0.5 * dt + 0.5 * tr->gpu_wall_ns;
                }
                tr->calls++;
                tr->recal =
                    ((tr->calls & (BG_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
                if (tr->split_wall_ns > 0.0 && tr->gpu_wall_ns > 0.0) {
                    tr->use_gpu_only =
                        (tr->gpu_wall_ns < tr->split_wall_ns * 0.98) ? 1u : 0u;
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            if (gst != BM_OK) return gst;
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = 1u;
                info->events = ntt_n;
                info->gpu_ns = gpu_ns;
                info->bytes_in = ab + (is_sq ? 0ull : bb);
                info->bytes_out = ob;
            }
            return BM_OK;
        }

        // Pure GPU 1-CB execution
        pthread_mutex_lock(&ctx->lock);
        bg_need need;
        memset(&need, 0, sizeof need);
        mul_scratch_need(&need, n_a, n_b, batch, is_sq, 0);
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
        uint32_t ntt_n = 0u;
        enc_mul_into(enc, ctx->cache, ctx->sync_scratch, ba,
                     (uint32_t)(a.off >> 2), n_a, bb_buf,
                     (uint32_t)(b.off >> 2), n_b, bo, (uint32_t)(out.off >> 2),
                     batch, is_sq, &ntt_n);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->events = ntt_n;
            info->gpu_ns = gpu_ns;
            info->bytes_in = ab + (is_sq ? 0ull : bb);
            info->bytes_out = ob;
        }
        return BM_OK;
    }
}

bm_status bm_gpu_bigint_divrem_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                   uint32_t n_a, bm_bigint_buf b, uint32_t n_b,
                                   bm_bigint_buf q_out, bm_bigint_buf r_out,
                                   const bm_bigint_params *params,
                                   bm_bigint_info *info)
{
    if (ctx == NULL || n_a == 0u || n_b == 0u) return BM_ERR_ARG;
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (n_a > BM_BIGINT_MAX_DIV_LIMBS || n_b > BM_BIGINT_MAX_DIV_LIMBS) {
        return BM_ERR_RANGE;
    }
    const size_t ab = (size_t)n_a * 4u;
    const size_t bb = (size_t)n_b * 4u;
    @autoreleasepool {
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> bb_buf = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> bq = (__bridge id<MTLBuffer>)q_out.buf;
        id<MTLBuffer> br = (__bridge id<MTLBuffer>)r_out.buf;
        if (!check_range(ba, a.off, ab) || !check_range(bb_buf, b.off, bb) ||
            !check_range(bq, q_out.off, ab) || !check_range(br, r_out.off, bb)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bq, q_out.off, ab, ba, a.off, ab) ||
            bufs_overlap(bq, q_out.off, ab, bb_buf, b.off, bb) ||
            bufs_overlap(br, r_out.off, bb, ba, a.off, ab) ||
            bufs_overlap(br, r_out.off, bb, bb_buf, b.off, bb) ||
            bufs_overlap(bq, q_out.off, ab, br, r_out.off, bb)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ba) || is_private_buf(bb_buf) ||
                             is_private_buf(bq) || is_private_buf(br);
        if (any_priv &&
            (ctx->mode == BM_BIGINT_CPU || ctx->mode == BM_BIGINT_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_bigint_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)n_a + (uint64_t)n_b, 32768ull);
        if (eff == BM_BIGINT_CPU) {
            const uint32_t *pa =
                (const uint32_t *)((const uint8_t *)ba.contents + a.off);
            const uint32_t *pb =
                (const uint32_t *)((const uint8_t *)bb_buf.contents + b.off);
            uint32_t *pq = (uint32_t *)((uint8_t *)bq.contents + q_out.off);
            uint32_t *pr = (uint32_t *)((uint8_t *)br.contents + r_out.off);
            return bm_cpu_bigint_divrem_u32(pa, n_a, pb, n_b, pq, pr, params,
                                            info);
        }
        if (!divrem_psos_ok(ctx->cache, n_a, n_b)) return BM_ERR_METAL;

        pthread_mutex_lock(&ctx->lock);
        bg_need need;
        memset(&need, 0, sizeof need);
        divrem_scratch_need(&need, n_a, n_b);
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
        uint32_t steps = 0u;
        enc_divrem_into(enc, ctx->cache, ctx->sync_scratch, ba,
                        (uint32_t)(a.off >> 2), n_a, bb_buf,
                        (uint32_t)(b.off >> 2), n_b, bq,
                        (uint32_t)(q_out.off >> 2), br,
                        (uint32_t)(r_out.off >> 2), &steps);
        enc_write_summary(enc, ctx->cache, ctx->sync_scratch->_priv[SC_CTL],
                          nil, 0u, ctx->sync_scratch->_sh[SH_STAT], 1u, n_a, 1u,
                          steps, 0u, 0u, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        uint32_t dev_st = 0u;
        if (st == BM_OK) {
            const uint32_t *sh =
                (const uint32_t *)ctx->sync_scratch->_sh[SH_STAT].contents;
            dev_st = sh[2];
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (dev_st == 2u) return BM_ERR_RANGE;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = 1u;
            info->steps = steps;
            info->gpu_ns = gpu_ns;
            info->bytes_in = (uint64_t)ab + (uint64_t)bb;
            info->bytes_out = (uint64_t)ab + (uint64_t)bb;
        }
        return BM_OK;
    }
}

bm_status bm_gpu_bigint_isqrt_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                  uint32_t n_a, bm_bigint_buf s_out,
                                  bm_bigint_buf r_out,
                                  const bm_bigint_params *params,
                                  bm_bigint_info *info)
{
    if (ctx == NULL || n_a == 0u) return BM_ERR_ARG;
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (n_a > BM_BIGINT_MAX_ISQRT_LIMBS) return BM_ERR_RANGE;
    const uint32_t n_s = bm_bigint_isqrt_s_limbs(n_a);
    const uint32_t n_r = bm_bigint_isqrt_r_limbs(n_a);
    const size_t ab = (size_t)n_a * 4u;
    const size_t sb = (size_t)n_s * 4u;
    const size_t rb = (size_t)n_r * 4u;
    @autoreleasepool {
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> bs_out = (__bridge id<MTLBuffer>)s_out.buf;
        id<MTLBuffer> br_out = (__bridge id<MTLBuffer>)r_out.buf;
        if (!check_range(ba, a.off, ab) || !check_range(bs_out, s_out.off, sb) ||
            (br_out != nil && !check_range(br_out, r_out.off, rb))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bs_out, s_out.off, sb, ba, a.off, ab) ||
            (br_out != nil &&
             (bufs_overlap(br_out, r_out.off, rb, ba, a.off, ab) ||
              bufs_overlap(br_out, r_out.off, rb, bs_out, s_out.off, sb)))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ba) || is_private_buf(bs_out) ||
                             is_private_buf(br_out);
        if (any_priv &&
            (ctx->mode == BM_BIGINT_CPU || ctx->mode == BM_BIGINT_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_bigint_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)n_a, 32768ull);
        if (eff == BM_BIGINT_CPU) {
            const uint32_t *pa =
                (const uint32_t *)((const uint8_t *)ba.contents + a.off);
            uint32_t *ps = (uint32_t *)((uint8_t *)bs_out.contents + s_out.off);
            uint32_t *pr =
                (br_out != nil)
                    ? (uint32_t *)((uint8_t *)br_out.contents + r_out.off)
                    : NULL;
            return bm_cpu_bigint_isqrt_u32(pa, n_a, ps, pr, params, info);
        }
        if (!isqrt_psos_ok(ctx->cache, n_a)) return BM_ERR_METAL;

        pthread_mutex_lock(&ctx->lock);
        bg_need need;
        memset(&need, 0, sizeof need);
        isqrt_scratch_need(&need, n_a);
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
        uint32_t steps = 0u;
        enc_isqrt_into(enc, ctx->cache, ctx->sync_scratch, ba,
                       (uint32_t)(a.off >> 2), n_a, bs_out,
                       (uint32_t)(s_out.off >> 2), br_out,
                       br_out != nil ? (uint32_t)(r_out.off >> 2) : 0u, &steps);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = 1u;
            info->steps = steps;
            info->gpu_ns = gpu_ns;
            info->bytes_in = (uint64_t)ab;
            info->bytes_out = (uint64_t)sb + (br_out != nil ? (uint64_t)rb : 0ull);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_bigint_modexp_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                   bm_bigint_buf e, bm_bigint_buf m,
                                   bm_bigint_buf out, uint32_t batch,
                                   uint32_t n_limbs,
                                   const bm_bigint_params *params,
                                   bm_bigint_info *info)
{
    if (ctx == NULL || batch == 0u) return BM_ERR_ARG;
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if ((n_limbs != 16u && n_limbs != 32u && n_limbs != 64u &&
         n_limbs != 128u) ||
        batch > BM_BIGINT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 4ull, n_limbs, &bytes) ||
        bytes > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> be = (__bridge id<MTLBuffer>)e.buf;
        id<MTLBuffer> bm = (__bridge id<MTLBuffer>)m.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        if (!check_range(ba, a.off, (size_t)bytes) ||
            !check_range(be, e.off, (size_t)bytes) ||
            !check_range(bm, m.off, (size_t)bytes) ||
            !check_range(bo, out.off, (size_t)bytes)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, out.off, (size_t)bytes, ba, a.off, (size_t)bytes) ||
            bufs_overlap(bo, out.off, (size_t)bytes, be, e.off, (size_t)bytes) ||
            bufs_overlap(bo, out.off, (size_t)bytes, bm, m.off, (size_t)bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ba) || is_private_buf(be) ||
                             is_private_buf(bm) || is_private_buf(bo);
        if (any_priv &&
            (ctx->mode == BM_BIGINT_CPU || ctx->mode == BM_BIGINT_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_bigint_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * n_limbs, 4096ull);
        if (eff == BM_BIGINT_CPU) {
            const uint32_t *pa =
                (const uint32_t *)((const uint8_t *)ba.contents + a.off);
            const uint32_t *pe =
                (const uint32_t *)((const uint8_t *)be.contents + e.off);
            const uint32_t *pm =
                (const uint32_t *)((const uint8_t *)bm.contents + m.off);
            uint32_t *po = (uint32_t *)((uint8_t *)bo.contents + out.off);
            return bm_cpu_bigint_modexp_u32(pa, pe, pm, po, batch, n_limbs,
                                            params, info);
        }
        uint32_t iptg = 4u;
        const int mk = modexp_kernel_for(n_limbs, &iptg);
        if (!pso_fits(ctx->cache, mk, 128u) ||
            !pso_fits(ctx->cache, K_ZERO_U32, 4u) ||
            !pso_fits(ctx->cache, K_WRITE_SUM, 1u)) {
            return BM_ERR_METAL;
        }

        if (eff == BM_BIGINT_HETERO && batch > 1u) {
            const uint64_t key = shape_key(2u, batch, n_limbs, 0u);
            const uint64_t row_b = (uint64_t)n_limbs * 4ull;
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_MODEXP, key);
            const double frac = hetero_choose_frac(ctx, HOP_MODEXP, key,
                                                   (double)batch, 0.72);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_MODEXP, key);
                pthread_mutex_unlock(&ctx->lock);
                const uint32_t *pa =
                    (const uint32_t *)((const uint8_t *)ba.contents + a.off);
                const uint32_t *pe =
                    (const uint32_t *)((const uint8_t *)be.contents + e.off);
                const uint32_t *pm =
                    (const uint32_t *)((const uint8_t *)bm.contents + m.off);
                uint32_t *po = (uint32_t *)((uint8_t *)bo.contents + out.off);
                return bm_cpu_bigint_modexp_u32(pa, pe, pm, po, batch, n_limbs,
                                                params, info);
            }
            const uint32_t g_cnt =
                align_hetero_split(batch, frac, out.off, 0u, row_b, 0);
            if (g_cnt > 0u && g_cnt < batch) {
                bg_need need;
                memset(&need, 0, sizeof need);
                need.priv[SC_CTL] = 64u;
                need.sh[SH_STAT] = BG_SUM_BYTES;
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
                enc_modexp_into(enc, ctx->cache, ctx->sync_scratch, ba,
                                (uint32_t)(a.off >> 2), be,
                                (uint32_t)(e.off >> 2), bm,
                                (uint32_t)(m.off >> 2), bo,
                                (uint32_t)(out.off >> 2), g_cnt, n_limbs);
                enc_write_summary(enc, ctx->cache,
                                  ctx->sync_scratch->_priv[SC_CTL], nil, 0u,
                                  ctx->sync_scratch->_sh[SH_STAT], g_cnt,
                                  n_limbs, 1u, 4u, 0u, 0u, 0u);
                [enc endEncoding];
                const int need_ts = want_cal || info != NULL;
                uint64_t sig = 0ull;
                const uint64_t t_sub = bm_cpu_now_ns();
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint32_t *pa =
                    (const uint32_t *)((const uint8_t *)ba.contents + a.off);
                const uint32_t *pe =
                    (const uint32_t *)((const uint8_t *)be.contents + e.off);
                const uint32_t *pm =
                    (const uint32_t *)((const uint8_t *)bm.contents + m.off);
                uint32_t *po = (uint32_t *)((uint8_t *)bo.contents + out.off);
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_bigint_cpu_modexp_range(
                    pa, pe, pm, po, n_limbs, g_cnt, batch,
                    resolve_threads_param(params));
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
                    if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                uint32_t dev_st = 0u;
                if (gst == BM_OK) {
                    const uint32_t *sh = (const uint32_t *)
                                             ctx->sync_scratch->_sh[SH_STAT]
                                                 .contents;
                    dev_st = sh[2];
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK && dev_st == 0u) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, HOP_MODEXP, key, (double)g_cnt,
                                  (double)(batch - g_cnt), gns, tc1 - tc0, lns,
                                  need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (gst != BM_OK) return gst;
                if (dev_st == 2u) return BM_ERR_RANGE;
                if (cst != BM_OK) return cst;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = g_cnt;
                    info->cpu_items = batch - g_cnt;
                    info->events = 4u;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = bytes * 3ull;
                    info->bytes_out = bytes;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        // Pure GPU
        pthread_mutex_lock(&ctx->lock);
        bg_need need;
        memset(&need, 0, sizeof need);
        need.priv[SC_CTL] = 64u;
        need.sh[SH_STAT] = BG_SUM_BYTES;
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
        enc_modexp_into(enc, ctx->cache, ctx->sync_scratch, ba,
                        (uint32_t)(a.off >> 2), be, (uint32_t)(e.off >> 2), bm,
                        (uint32_t)(m.off >> 2), bo, (uint32_t)(out.off >> 2),
                        batch, n_limbs);
        enc_write_summary(enc, ctx->cache, ctx->sync_scratch->_priv[SC_CTL],
                          nil, 0u, ctx->sync_scratch->_sh[SH_STAT], batch,
                          n_limbs, 1u, 4u, 0u, 0u, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        uint32_t dev_st = 0u;
        if (st == BM_OK) {
            const uint32_t *sh =
                (const uint32_t *)ctx->sync_scratch->_sh[SH_STAT].contents;
            dev_st = sh[2];
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (dev_st == 2u) return BM_ERR_RANGE;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->events = 4u;
            info->gpu_ns = gpu_ns;
            info->bytes_in = bytes * 3ull;
            info->bytes_out = bytes;
        }
        return BM_OK;
    }
}

bm_status bm_gpu_bigint_gcd_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                bm_bigint_buf b, bm_bigint_buf g_out,
                                bm_bigint_buf inv_out, uint32_t batch,
                                uint32_t n_limbs,
                                const bm_bigint_params *params,
                                bm_bigint_info *info)
{
    if (ctx == NULL || batch == 0u) return BM_ERR_ARG;
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_NONE);
    if (pst != BM_OK) return pst;
    if (n_limbs < BM_BIGINT_GCD_MIN_LIMBS ||
        n_limbs > BM_BIGINT_GCD_MAX_LIMBS || batch > BM_BIGINT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 4ull, n_limbs, &bytes) ||
        bytes > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b.buf;
        id<MTLBuffer> bg = (__bridge id<MTLBuffer>)g_out.buf;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)inv_out.buf;
        if (!check_range(ba, a.off, (size_t)bytes) ||
            !check_range(bb, b.off, (size_t)bytes) ||
            !check_range(bg, g_out.off, (size_t)bytes) ||
            (bi != nil && !check_range(bi, inv_out.off, (size_t)bytes))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bg, g_out.off, (size_t)bytes, ba, a.off,
                         (size_t)bytes) ||
            bufs_overlap(bg, g_out.off, (size_t)bytes, bb, b.off,
                         (size_t)bytes) ||
            (bi != nil &&
             (bufs_overlap(bi, inv_out.off, (size_t)bytes, ba, a.off,
                           (size_t)bytes) ||
              bufs_overlap(bi, inv_out.off, (size_t)bytes, bb, b.off,
                           (size_t)bytes) ||
              bufs_overlap(bi, inv_out.off, (size_t)bytes, bg, g_out.off,
                           (size_t)bytes)))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ba) || is_private_buf(bb) ||
                             is_private_buf(bg) || is_private_buf(bi);
        if (any_priv &&
            (ctx->mode == BM_BIGINT_CPU || ctx->mode == BM_BIGINT_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_bigint_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * n_limbs, 8192ull);
        if (eff == BM_BIGINT_CPU) {
            const uint32_t *pa =
                (const uint32_t *)((const uint8_t *)ba.contents + a.off);
            const uint32_t *pb =
                (const uint32_t *)((const uint8_t *)bb.contents + b.off);
            uint32_t *pg = (uint32_t *)((uint8_t *)bg.contents + g_out.off);
            uint32_t *pi =
                (bi != nil) ? (uint32_t *)((uint8_t *)bi.contents + inv_out.off)
                            : NULL;
            return bm_cpu_bigint_gcd_u32(pa, pb, pg, pi, batch, n_limbs, params,
                                         info);
        }
        const int gk = (bi == nil && n_limbs <= 8u)
                           ? K_GCD_W8
                           : ((bi == nil && n_limbs <= 16u) ? K_GCD_W16
                                                            : K_GCD_EXT);
        const uint32_t gtg =
            (gk == K_GCD_W8) ? 256u : ((gk == K_GCD_W16) ? 128u : 32u);
        if (!pso_fits(ctx->cache, gk, gtg) ||
            !pso_fits(ctx->cache, K_ZERO_U32, 4u) ||
            !pso_fits(ctx->cache, K_WRITE_SUM, 1u)) {
            return BM_ERR_METAL;
        }

        if (eff == BM_BIGINT_HETERO && batch > 1u) {
            const uint64_t key =
                shape_key(3u, batch, n_limbs, bi != nil ? 1u : 0u);
            const uint64_t row_b = (uint64_t)n_limbs * 4ull;
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_GCD, key);
            const double frac =
                hetero_choose_frac(ctx, HOP_GCD, key, (double)batch, 0.72);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_GCD, key);
                pthread_mutex_unlock(&ctx->lock);
                const uint32_t *pa =
                    (const uint32_t *)((const uint8_t *)ba.contents + a.off);
                const uint32_t *pb =
                    (const uint32_t *)((const uint8_t *)bb.contents + b.off);
                uint32_t *pg = (uint32_t *)((uint8_t *)bg.contents + g_out.off);
                uint32_t *pi =
                    (bi != nil)
                        ? (uint32_t *)((uint8_t *)bi.contents + inv_out.off)
                        : NULL;
                return bm_cpu_bigint_gcd_u32(pa, pb, pg, pi, batch, n_limbs,
                                             params, info);
            }
            const uint32_t g_cnt = align_hetero_split(
                batch, frac, g_out.off, inv_out.off, row_b, bi != nil ? 1 : 0);
            if (g_cnt > 0u && g_cnt < batch) {
                bg_need need;
                memset(&need, 0, sizeof need);
                need.priv[SC_CTL] = 64u;
                need.sh[SH_STAT] = BG_SUM_BYTES;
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
                enc_gcd_into(enc, ctx->cache, ctx->sync_scratch, ba,
                             (uint32_t)(a.off >> 2), bb, (uint32_t)(b.off >> 2),
                             bg, (uint32_t)(g_out.off >> 2), bi,
                             bi != nil ? (uint32_t)(inv_out.off >> 2) : 0u,
                             g_cnt, n_limbs);
                if (info != NULL) {
                    enc_write_summary(enc, ctx->cache,
                                      ctx->sync_scratch->_priv[SC_CTL], nil, 0u,
                                      ctx->sync_scratch->_sh[SH_STAT], g_cnt,
                                      n_limbs, 0u, 0u, 1u, 0u, 0u);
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
                const uint32_t *pa =
                    (const uint32_t *)((const uint8_t *)ba.contents + a.off);
                const uint32_t *pb =
                    (const uint32_t *)((const uint8_t *)bb.contents + b.off);
                uint32_t *pg = (uint32_t *)((uint8_t *)bg.contents + g_out.off);
                uint32_t *pi =
                    (bi != nil)
                        ? (uint32_t *)((uint8_t *)bi.contents + inv_out.off)
                        : NULL;
                uint32_t cpu_cp = 0u;
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_bigint_cpu_gcd_range(
                    pa, pb, pg, pi, n_limbs, g_cnt, batch,
                    resolve_threads_param(params), &cpu_cp);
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
                    if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                uint32_t gpu_cp = 0u;
                if (gst == BM_OK && info != NULL) {
                    const uint32_t *sh = (const uint32_t *)
                                             ctx->sync_scratch->_sh[SH_STAT]
                                                 .contents;
                    gpu_cp = sh[3];
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, HOP_GCD, key, (double)g_cnt,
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
                    info->events = gpu_cp + cpu_cp;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = bytes * 2ull;
                    info->bytes_out = bytes * (bi != nil ? 2ull : 1ull);
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        // Pure GPU
        pthread_mutex_lock(&ctx->lock);
        bg_need need;
        memset(&need, 0, sizeof need);
        need.priv[SC_CTL] = 64u;
        need.sh[SH_STAT] = BG_SUM_BYTES;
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
        enc_gcd_into(enc, ctx->cache, ctx->sync_scratch, ba,
                     (uint32_t)(a.off >> 2), bb, (uint32_t)(b.off >> 2), bg,
                     (uint32_t)(g_out.off >> 2), bi,
                     bi != nil ? (uint32_t)(inv_out.off >> 2) : 0u, batch,
                     n_limbs);
        if (info != NULL) {
            enc_write_summary(enc, ctx->cache, ctx->sync_scratch->_priv[SC_CTL],
                              nil, 0u, ctx->sync_scratch->_sh[SH_STAT], batch,
                              n_limbs, 0u, 0u, 1u, 0u, 0u);
        }
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        uint32_t gpu_cp = 0u;
        if (st == BM_OK && info != NULL) {
            const uint32_t *sh =
                (const uint32_t *)ctx->sync_scratch->_sh[SH_STAT].contents;
            gpu_cp = sh[3];
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->events = gpu_cp;
            info->gpu_ns = gpu_ns;
            info->bytes_in = bytes * 2ull;
            info->bytes_out = bytes * (bi != nil ? 2ull : 1ull);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_bigint_is_prime_u32(bm_gpu_bigint *ctx, bm_bigint_buf a,
                                     bm_bigint_buf out, uint32_t batch,
                                     uint32_t n_limbs, uint32_t witnesses,
                                     const bm_bigint_params *params,
                                     bm_bigint_info *info)
{
    if (ctx == NULL || batch == 0u) return BM_ERR_ARG;
    bm_status pst = bm_bigint_params_check(params, BM_BIGINT_FLAG_BPSW);
    if (pst != BM_OK) return pst;
    if (n_limbs < BM_BIGINT_PRIME_MIN_LIMBS ||
        n_limbs > BM_BIGINT_PRIME_MAX_LIMBS ||
        witnesses > BM_BIGINT_PRIME_MAX_WITNESSES ||
        batch > BM_BIGINT_MAX_BATCH) {
        return BM_ERR_RANGE;
    }
    uint64_t a_bytes = 0ull;
    if (mul_u64_ovf((uint64_t)batch * 4ull, n_limbs, &a_bytes) ||
        a_bytes > BM_BIGINT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    const size_t o_bytes = (size_t)batch;
    const uint32_t flags = (params != NULL) ? params->flags : 0u;
    @autoreleasepool {
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a.buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out.buf;
        if (!check_range(ba, a.off, (size_t)a_bytes) ||
            !check_range(bo, out.off, o_bytes)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(bo, out.off, o_bytes, ba, a.off, (size_t)a_bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(ba) || is_private_buf(bo);
        if (any_priv &&
            (ctx->mode == BM_BIGINT_CPU || ctx->mode == BM_BIGINT_HETERO)) {
            return BM_ERR_ARG;
        }
        const bm_bigint_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)batch * n_limbs, 8192ull);
        if (eff == BM_BIGINT_CPU) {
            const uint32_t *pa =
                (const uint32_t *)((const uint8_t *)ba.contents + a.off);
            uint8_t *po = (uint8_t *)bo.contents + out.off;
            return bm_cpu_bigint_is_prime_u32(pa, po, batch, n_limbs, witnesses,
                                              params, info);
        }
        if (!prime_psos_ok(ctx->cache, n_limbs, flags)) return BM_ERR_METAL;

        if (eff == BM_BIGINT_HETERO && batch > 128u) {
            const uint64_t key =
                shape_key(4u, batch, n_limbs, (witnesses << 8) | flags);
            pthread_mutex_lock(&ctx->lock);
            const int want_cal = want_hetero_cal_wait(ctx, HOP_PRIME, key);
            const double frac =
                hetero_choose_frac(ctx, HOP_PRIME, key, (double)batch, 0.72);
            if (frac <= 0.0) {
                hetero_tick_cpu_fallback(ctx, HOP_PRIME, key);
                pthread_mutex_unlock(&ctx->lock);
                const uint32_t *pa =
                    (const uint32_t *)((const uint8_t *)ba.contents + a.off);
                uint8_t *po = (uint8_t *)bo.contents + out.off;
                return bm_cpu_bigint_is_prime_u32(pa, po, batch, n_limbs,
                                                  witnesses, params, info);
            }
            // uint8_t output -> 1-byte stride -> 128-byte aligned split index
            const uint32_t g_cnt =
                align_hetero_split(batch, frac, out.off, 0u, 1ull, 0);
            if (g_cnt > 0u && g_cnt < batch) {
                bg_need need;
                memset(&need, 0, sizeof need);
                need.priv[SC_CTL] = 64u;
                need.priv[SC_ARGS] = 64u;
                const size_t qb = (size_t)g_cnt * sizeof(uint32_t);
                need.priv[SC_SURV1] = qb;
                need.priv[SC_SURV2] = qb;
                need.priv[SC_BPSW] = qb;
                need.sh[SH_STAT] = BG_SUM_BYTES;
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
                enc_is_prime_into(enc, ctx->cache, ctx->sync_scratch, ba,
                                  (uint32_t)(a.off >> 2), bo, (uint32_t)out.off,
                                  g_cnt, n_limbs, witnesses, flags);
                if (info != NULL) {
                    enc_write_summary(enc, ctx->cache,
                                      ctx->sync_scratch->_priv[SC_CTL], nil, 0u,
                                      ctx->sync_scratch->_sh[SH_STAT], g_cnt,
                                      n_limbs, 0u, 0u, 1u, 3u, 0u);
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
                const uint32_t *pa =
                    (const uint32_t *)((const uint8_t *)ba.contents + a.off);
                uint8_t *po = (uint8_t *)bo.contents + out.off;
                uint32_t cpu_p = 0u;
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_bigint_cpu_is_prime_range(
                    pa, po, n_limbs, witnesses, flags, g_cnt, batch,
                    resolve_threads_param(params), &cpu_p);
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
                    if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                uint32_t gpu_p = 0u;
                if (gst == BM_OK && info != NULL) {
                    const uint32_t *sh = (const uint32_t *)
                                             ctx->sync_scratch->_sh[SH_STAT]
                                                 .contents;
                    gpu_p = sh[3];
                }
                const uint64_t t_end = bm_cpu_now_ns();
                if (gst == BM_OK && cst == BM_OK) {
                    const uint64_t wall = t_end > t_sub ? (t_end - t_sub) : 0ull;
                    const uint64_t gns = (uint64_t)gpu_ns;
                    const uint64_t lns =
                        (t_end > tc1 + 10000ull && wall > gns) ? (wall - gns)
                                                               : 0ull;
                    hetero_record(ctx, HOP_PRIME, key, (double)g_cnt,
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
                    info->events = gpu_p + cpu_p;
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = a_bytes;
                    info->bytes_out = (uint64_t)o_bytes;
                }
                return BM_OK;
            }
            pthread_mutex_unlock(&ctx->lock);
        }

        // Pure GPU
        pthread_mutex_lock(&ctx->lock);
        bg_need need;
        memset(&need, 0, sizeof need);
        need.priv[SC_CTL] = 64u;
        need.priv[SC_ARGS] = 64u;
        const size_t qb = (size_t)batch * sizeof(uint32_t);
        need.priv[SC_SURV1] = qb;
        need.priv[SC_SURV2] = qb;
        need.priv[SC_BPSW] = qb;
        need.sh[SH_STAT] = BG_SUM_BYTES;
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
        enc_is_prime_into(enc, ctx->cache, ctx->sync_scratch, ba,
                          (uint32_t)(a.off >> 2), bo, (uint32_t)out.off, batch,
                          n_limbs, witnesses, flags);
        if (info != NULL) {
            enc_write_summary(enc, ctx->cache, ctx->sync_scratch->_priv[SC_CTL],
                              nil, 0u, ctx->sync_scratch->_sh[SH_STAT], batch,
                              n_limbs, 0u, 0u, 1u, 3u, 0u);
        }
        [enc endEncoding];
        double gpu_ns = 0.0;
        bm_status st =
            commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
        uint32_t gpu_p = 0u;
        if (st == BM_OK && info != NULL) {
            const uint32_t *sh =
                (const uint32_t *)ctx->sync_scratch->_sh[SH_STAT].contents;
            gpu_p = sh[3];
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = batch;
            info->events = gpu_p;
            info->gpu_ns = gpu_ns;
            info->bytes_in = a_bytes;
            info->bytes_out = (uint64_t)o_bytes;
        }
        return BM_OK;
    }
}
